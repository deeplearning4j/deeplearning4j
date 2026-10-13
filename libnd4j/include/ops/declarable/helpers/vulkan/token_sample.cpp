/* ******************************************************************************
 *
 * Copyright (c) 2026 Eclipse Foundation
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

// Device-side token sampling for the Vulkan backend.
//
// Two entry families live here:
//
// 1. The sampling_penalties.h / token_sample.h helper exports. Each one
//    dispatches one of the four descriptor-hash catalog ops
//    (sampling_penalties, typical_p_filter, xtc_filter, token_sample,
//    VulkanLoweringContract::TOKEN_SAMPLER) through VulkanEagerExecutor, which
//    routes them straight to VulkanSegmentRecorder::recordTokenSamplerStages():
//    a fixed sequence of chunked device stages whose every numeric knob lives
//    in the runtime-params buffer (VulkanTokenSampleParamWords), so a new
//    seed/temperature/top-k/... never recompiles a pipeline. Chained filters
//    ping-pong between two cached device scratch buffers; nothing here
//    synchronizes the stream or reads a logits row back to the host.
//    tokenSamplePolicy never writes the caller's logits: stop-token
//    suppression travels as the optional decode-policy IArg tail
//    [minNewTokens, generatedOffset, stopCount, stopIds...] on the FIRST op of
//    the chain and is applied on device inside that op's kPrepare (or the
//    greedy argmax), for every float storage dtype the backend admits
//    (every SD_FLOAT_TYPES member: FLOAT32/DOUBLE/HALF/BFLOAT16 -- BF16
//    logits are bf16 memrefs, stored as i16 bits by VulkanBf16StoragePass and
//    extended to f32 by the sampler stages, the Triton contract).
//    The in-place exports (applyLogitPenalties, applyMinPFilter,
//    applyTypicalPFilter, applyXtcFilter) accept rank 1/2/3 logits with any
//    sequence length and write back only the filtered rows (the last
//    position of [B, S, V]); suppressStopTokens needs no catalog op at all --
//    it is one stream-ordered multi-region copy of a cached device sentinel
//    element into the rows x stop-id targets (CUDA suppressStopTokensKernel).
//    Any number of stop ids is supported everywhere.
//
// 2. VulkanDecodeTokenSampler (decode_token_step.h's DecodeTokenSampler): the
//    autoregressive_decode session. It records the fused sampler pipeline
//    ONCE per decode (VulkanSegmentRecorder::recordTokenSamplerSession) and
//    each step only rewrites the runtime-param words, replays the recorded
//    command buffer and reads back the 16-byte result record.
//
// Argument layout (must match the generic CUSTOM_OP_IMPL T_ARG/INT_ARG reads
// in generic/nn/token_sample.cpp and generic/nn/sampling_penalties.cpp, and
// the packer in VulkanSegmentRecorder.cpp's vulkanPackTokenSamplerWords):
//   sampling_penalties : tArgs = [repPenalty, freqPenalty, presPenalty, minP]
//   typical_p_filter   : tArgs = [typicalP]
//   xtc_filter         : tArgs = [xtcProbability, xtcThreshold], iArgs = [seed]
//   token_sample       : tArgs = [temperature, topP], iArgs = [topK, seed]
// each optionally followed by the decode-policy IArg tail above.
//
// Seed handling: every entry point resolves its seed with
// resolveTokenSampleSeed() (idempotent by token_sample_semantics.h's
// contract) and passes it as an IArg; the packer splits it into the
// seedLow/seedHigh param words.

#include <config.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <array/DataTypeUtils.h>
#include <array/NDArrayFactory.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <execution/vulkan/VulkanLaunchContext.h>
#include <graph/Context.h>
#include <graph/DspDeviceDispatch.h>
#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanEagerExecutor.h>
#include <graph/vulkan/VulkanKernelEmitterCatalog.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <graph/vulkan/VulkanReplayHandle.h>
#include <graph/vulkan/VulkanSegmentRecorder.h>
#include <graph/vulkan/VulkanSpirvDiskCache.h>
#include <legacy/vulkan/NativeOpsVulkan.h>
#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/decode_token_step.h>
#include <ops/declarable/helpers/sampling_penalties.h>
#include <ops/declarable/helpers/token_sample.h>
#include <ops/declarable/helpers/token_sample_semantics.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {
namespace {

// ---------------------------------------------------------------------------
// Stream / device-pointer plumbing, mirroring kv_scatter.cpp / choose.cpp.
// ---------------------------------------------------------------------------

graph::VulkanExecutionStream* resolveStream(LaunchContext* context,
                                            int deviceId) {
  const auto contextStream =
      context == nullptr ? nullptr : graph::vulkanExecutionStream(context);
  auto* stream = contextStream == nullptr
                     ? graph::VulkanExecutionStream::defaultExecution(deviceId)
                     : graph::VulkanExecutionStream::fromOpaque(contextStream,
                                                                false);
  if (stream == nullptr || !stream->isActive() ||
      stream->deviceId() != deviceId) {
    THROW_EXCEPTION("Vulkan token sampler received an invalid execution stream");
  }
  return stream;
}

VkDeviceSize checkedByteCount(LongType elements, size_t elementSize,
                              const char* description) {
  if (elements < 0) {
    std::ostringstream message;
    message << "Vulkan token sampler received a negative " << description;
    THROW_EXCEPTION(message.str().c_str());
  }
  const auto unsignedElements = static_cast<uint64_t>(elements);
  const auto unsignedElementSize = static_cast<uint64_t>(elementSize);
  if (unsignedElementSize != 0 &&
      unsignedElements >
          std::numeric_limits<uint64_t>::max() / unsignedElementSize) {
    std::ostringstream message;
    message << "Vulkan token sampler overflowed " << description;
    THROW_EXCEPTION(message.str().c_str());
  }
  return static_cast<VkDeviceSize>(unsignedElements * unsignedElementSize);
}

int arrayDeviceId(NDArray* array, LaunchContext* context) {
  if (array != nullptr && array->getDataBuffer() != nullptr) {
    return array->getDataBuffer()->deviceId();
  }
  return context == nullptr ? -1 : context->getDeviceID();
}

// Stream-ordered device-to-device copy of the contiguous [rows, V] scratch
// result into the caller's [rows, V] logits view (direction code 3). Used ONLY
// by the five in-place helper exports (applyLogitPenalties, applyMinPFilter,
// applyTypicalPFilter, applyXtcFilter, suppressStopTokens), whose documented
// contract is to modify their `logits` argument in place; the catalog ops
// themselves write only their declared outputs. The destination only needs
// unit-stride rows: asRank2's view of the LAST position of a rank-3 [B, S, V]
// array (row pitch S * V) or a row-strided rank-2 view is written with one
// region per row in ONE submission (enqueueDeviceCopyRegions), so positions
// 0..S-2 are never touched -- the CPU/CUDA in-place contract for S > 1. The
// copy is queued on the execution stream behind the sampler dispatch -- no
// synchronize: every later consumer on the stream (or a host read through
// syncToHost) is ordered after it.
void copyDeviceToDevice(NDArray* dst, NDArray* src, LaunchContext* context) {
  if (dst == nullptr || src == nullptr) {
    THROW_EXCEPTION("Vulkan token sampler received a null scratch buffer");
  }
  if (dst->lengthOf() != src->lengthOf() || dst->dataType() != src->dataType() ||
      dst->rankOf() != 2 || src->rankOf() != 2 || dst->sizeAt(0) != src->sizeAt(0) ||
      dst->sizeAt(1) != src->sizeAt(1)) {
    THROW_EXCEPTION(
        "Vulkan token sampler scratch copyback shape/dtype mismatch");
  }
  // The scratch is the helper's own 'c' allocation; prove it rather than
  // trusting ews().
  const LongType rows = dst->sizeAt(0);
  const LongType vocab = dst->sizeAt(1);
  const LongType* srcStrides = src->stridesOf();
  const LongType* dstStrides = dst->stridesOf();
  if (src->ordering() != 'c' || srcStrides[1] != 1 || (rows > 1 && srcStrides[0] != vocab)) {
    THROW_EXCEPTION("Vulkan token sampler scratch must be a contiguous c-order [rows, vocab]");
  }
  if (vocab > 1 && dstStrides[1] != 1) {
    THROW_EXCEPTION(
        "Vulkan token sampler in-place helpers require unit-stride logits rows (any row "
        "pitch, including the last position of [B, S, V], is supported)");
  }
  if (rows > 1 && dstStrides[0] < vocab) {
    THROW_EXCEPTION("Vulkan token sampler in-place helpers received overlapping logits rows");
  }
  auto* stream = resolveStream(context, arrayDeviceId(dst, context));

  NDArray::prepareSpecialUse({dst}, {src});
  void* dstPtr = sd::graph::dspBuffer(dst);
  void* srcPtr = sd::graph::dspBuffer(src);

  auto& pool = graph::VulkanMemoryPool::getInstance();
  graph::VulkanAllocRecord dstRecord;
  graph::VulkanAllocRecord srcRecord;
  if (!pool.queryRecord(dstPtr, dstRecord) || !pool.queryRecord(srcPtr, srcRecord)) {
    THROW_EXCEPTION(
        "Vulkan token sampler scratch copyback requires Vulkan-owned device "
        "allocations");
  }

  const size_t elementSize = DataTypeUtils::sizeOfElement(src->dataType());
  const VkDeviceSize bytes =
      checkedByteCount(src->lengthOf(), elementSize, "scratch copyback byte count");
  // A Vulkan special buffer is the allocation identity; a view's element
  // offset travels as an explicit byte offset.
  const VkDeviceSize dstOffset =
      checkedByteCount(dst->offset(), elementSize, "scratch copyback destination offset");
  const VkDeviceSize srcOffset =
      checkedByteCount(src->offset(), elementSize, "scratch copyback source offset");
  const bool dstContiguous = rows == 1 || dstStrides[0] == vocab;
  bool queued = false;
  if (dstContiguous) {
    queued = stream->enqueueCopy(dstPtr, srcPtr, bytes, 3, dstOffset, srcOffset);
  } else {
    const VkDeviceSize rowBytes =
        checkedByteCount(vocab, elementSize, "scratch copyback row bytes");
    const VkDeviceSize dstPitch =
        checkedByteCount(dstStrides[0], elementSize, "scratch copyback destination row pitch");
    // One region per row; dstPitch >= rowBytes (checked above) keeps the
    // destination regions disjoint, and the scratch never aliases the logits.
    std::vector<VkBufferCopy> regions(static_cast<size_t>(rows));
    for (LongType r = 0; r < rows; ++r) {
      VkBufferCopy& region = regions[static_cast<size_t>(r)];
      const auto row = static_cast<VkDeviceSize>(r);
      region.srcOffset = srcOffset + row * rowBytes;
      region.dstOffset = dstOffset + row * dstPitch;
      region.size = rowBytes;
    }
    queued = stream->enqueueDeviceCopyRegions(dstPtr, srcPtr, regions);
  }
  if (!queued) {
    THROW_EXCEPTION("Vulkan token sampler scratch copyback submission failed");
  }
  NDArray::registerSpecialUse({dst}, {src});
}

// Ping-pong scratch slot: a reusable device buffer, reallocated only when the
// caller's logits shape/dtype/device changes. The catalog ops are declared
// inplaceable=false and never write their input, so a chain of filters
// alternates between two slots; without them every call would allocate a
// brand-new [rows, vocab] device buffer for every one of up to three
// penalty/filter stages.
struct ScratchSlot {
  NDArray* array = nullptr;
  std::vector<LongType> shape;
  DataType dtype = DataType::UNKNOWN;
  int deviceId = -1;

  NDArray* acquire(const std::vector<LongType>& wantShape, DataType wantDtype,
                   int wantDeviceId, LaunchContext* context) {
    if (array == nullptr || shape != wantShape || dtype != wantDtype ||
        deviceId != wantDeviceId) {
      release();
      array = NDArrayFactory::create('c', wantShape, wantDtype, context);
      shape = wantShape;
      dtype = wantDtype;
      deviceId = wantDeviceId;
    }
    return array;
  }

  void release() {
    delete array;
    array = nullptr;
    shape.clear();
    dtype = DataType::UNKNOWN;
    deviceId = -1;
  }
};

// One cached device element holding the dtype stop sentinel, per (dtype,
// device): written once on the host and uploaded once by the first
// prepareSpecialUse that reads it; every later suppression only copies from
// it on device.
struct StopSentinel {
  NDArray* array = nullptr;
  DataType dtype = DataType::UNKNOWN;
  int deviceId = -2;

  void release() {
    delete array;
    array = nullptr;
    dtype = DataType::UNKNOWN;
    deviceId = -2;
  }
};

// Cached [rows, 1] INT64 array of -1 (see noHistoryIds below).
struct NoHistoryIds {
  NDArray* array = nullptr;
  LongType rows = -1;
  int deviceId = -2;

  void release() {
    delete array;
    array = nullptr;
    rows = -1;
    deviceId = -2;
  }
};

// Every device-resident array the helper exports cache for one thread. They
// are OWNED: released at thread exit, by vulkanShutdown()/destroyAll()
// (VulkanDeviceContext::releaseResidentCaches, while the pool and contexts
// that own the memory are alive), and whenever the device-context generation
// changed since they were allocated -- a deviceId match alone cannot tell a
// re-created logical device from the one the arrays were allocated on.
struct SamplerThreadCaches {
  std::mutex mutex;  // a shutdown release may come from another thread
  ScratchSlot scratchA;
  ScratchSlot scratchB;
  StopSentinel sentinel;
  NoHistoryIds noHistory;
  uint64_t generation = 0;

  void releaseLocked() {
    scratchA.release();
    scratchB.release();
    sentinel.release();
    noHistory.release();
  }
};

// Process-wide view of every live thread's caches, for the shutdown releaser.
class SamplerCacheRegistry {
 public:
  static SamplerCacheRegistry& instance() {
    static SamplerCacheRegistry registry;
    return registry;
  }

  void add(SamplerThreadCaches* caches) {
    std::lock_guard<std::mutex> lock(mutex_);
    threads_.push_back(caches);
  }

  void remove(SamplerThreadCaches* caches) {
    std::lock_guard<std::mutex> lock(mutex_);
    threads_.erase(std::remove(threads_.begin(), threads_.end(), caches), threads_.end());
  }

  void releaseAll() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (SamplerThreadCaches* caches : threads_) {
      std::lock_guard<std::mutex> cacheLock(caches->mutex);
      caches->releaseLocked();
    }
  }

 private:
  std::mutex mutex_;
  std::vector<SamplerThreadCaches*> threads_;
};

void releaseAllSamplerCaches() { SamplerCacheRegistry::instance().releaseAll(); }

struct SamplerThreadCacheOwner {
  SamplerThreadCaches caches;

  SamplerThreadCacheOwner() {
    caches.generation = graph::VulkanDeviceContext::generation();
    SamplerCacheRegistry::instance().add(&caches);
    graph::VulkanDeviceContext::addResidentCacheReleaser(&releaseAllSamplerCaches);
  }

  ~SamplerThreadCacheOwner() {
    SamplerCacheRegistry::instance().remove(&caches);
    std::lock_guard<std::mutex> lock(caches.mutex);
    caches.releaseLocked();
  }

  SamplerThreadCacheOwner(const SamplerThreadCacheOwner&) = delete;
  SamplerThreadCacheOwner& operator=(const SamplerThreadCacheOwner&) = delete;
};

thread_local SamplerThreadCacheOwner gSamplerCaches;

// The calling thread's caches, emptied first when the device contexts were
// re-created since they were filled. Callers hold the returned lock while
// they read or (re)fill a slot.
SamplerThreadCaches& samplerCaches(std::unique_lock<std::mutex>& lock) {
  SamplerThreadCaches& caches = gSamplerCaches.caches;
  lock = std::unique_lock<std::mutex>(caches.mutex);
  const uint64_t generation = graph::VulkanDeviceContext::generation();
  if (caches.generation != generation) {
    caches.releaseLocked();
    caches.generation = generation;
  }
  return caches;
}

NDArray* acquireScratch(bool useSecondSlot, NDArray* logits,
                        LaunchContext* context) {
  std::unique_lock<std::mutex> lock;
  SamplerThreadCaches& caches = samplerCaches(lock);
  ScratchSlot& slot = useSecondSlot ? caches.scratchB : caches.scratchA;
  // getShapeAsVector() heap-allocates an owning std::vector<LongType>* that
  // the caller must delete; use the non-allocating shapeOf()+rankOf()
  // two-iterator idiom instead (same pattern as NativeDynamicShapePlan.cpp
  // and prelu.cpp), so no leak/double-free risk is introduced here.
  std::vector<LongType> wantShape(logits->shapeOf(),
                                  logits->shapeOf() + logits->rankOf());
  return slot.acquire(wantShape, logits->dataType(),
                      arrayDeviceId(logits, context), context);
}

// ---------------------------------------------------------------------------
// Generic eager dispatch for the four descriptor-hash catalog ops. Mirrors
// choose.cpp's executeChoose exactly; none of these four ops need a
// RandomGenerator threaded through Context (see the file banner comment --
// seed is a frozen IArg instead), so this helper never touches
// context.randomGenerator().
// ---------------------------------------------------------------------------

template <typename Op>
void dispatchEager(LaunchContext* launchContext,
                   const std::vector<NDArray*>& inputs,
                   const std::vector<NDArray*>& outputs,
                   const std::vector<LongType>& iArgs,
                   const std::vector<double>& tArgs,
                   const graph::GraphCompilationPolicy& compilationPolicy) {
  if (outputs.empty() || outputs.front() == nullptr) {
    THROW_EXCEPTION("Vulkan token sampler requires a non-null output array");
  }

  NDArray::prepareSpecialUse(outputs, inputs);

  graph::Context opContext(0);
  opContext.setInputArrays(static_cast<int>(inputs.size()),
                           const_cast<NDArray**>(inputs.data()), false);
  opContext.setOutputArrays(static_cast<int>(outputs.size()),
                            const_cast<NDArray**>(outputs.data()), false);
  if (!iArgs.empty()) opContext.setIArguments(iArgs);
  if (!tArgs.empty()) opContext.setTArguments(tArgs);

  const int deviceId = inputs.front()->getDataBuffer()->deviceId();
  auto* stream = resolveStream(launchContext, deviceId);

  Op descriptor;
  std::string error;
  const Status status = graph::VulkanEagerExecutor::execute(
      descriptor.getOpHash(), opContext, *stream, compilationPolicy, &error);
  if (status != Status::OK) {
    if (error.empty()) error = "Vulkan token sampler descriptor execution failed";
    THROW_EXCEPTION(error.c_str());
  }

  NDArray::registerSpecialUse(outputs, inputs);
}

// Rank-2 [rows, vocab] view of a logits / history array, so every caller
// shape cpu/token_sample.cpp accepts rides the rank-2-only catalog
// registrations: rank 1 [V] -> [1, V]; rank 3 [B, S, V] -> [B, V] of the LAST
// sequence position (the CPU's logitsRowOffset = (S - 1) * stride(1)). Both
// are strided views of the caller's buffer -- the recorder bakes strides and
// the view offset into the stage module, so no copy is made.
NDArray* asRank2(NDArray* array, std::vector<NDArray*>& owned) {
  if (array == nullptr) return array;
  // NDArray::reshape (lvalue overload) returns a caller-owned heap view over
  // the same DataBuffer whenever the strides allow it.
  if (array->rankOf() == 1) {
    std::vector<LongType> shape{1, array->lengthOf()};
    owned.push_back(array->reshape(array->ordering(), shape, false));
    return owned.back();
  }
  if (array->rankOf() == 3) {
    const LongType batch = array->sizeAt(0);
    const LongType seqLen = array->sizeAt(1);
    const LongType vocab = array->sizeAt(2);
    if (seqLen <= 0) {
      THROW_EXCEPTION("Vulkan token sampler received rank-3 logits with no sequence positions");
    }
    std::vector<LongType> lastPosition{0, batch, seqLen - 1, seqLen, 0, vocab};
    NDArray* last = (*array)(lastPosition, true);
    owned.push_back(last);
    std::vector<LongType> shape{batch, vocab};
    owned.push_back(last->reshape(last->ordering(), shape, false));
    return owned.back();
  }
  return array;
}

// asRank2 for the in-place helper exports, whose copyback must land in the
// CALLER's buffer: the [rows, V] view (rank 3: the last position) has to
// alias the logits' DataBuffer, never a reshape copy.
NDArray* inPlaceRows(NDArray* logits, std::vector<NDArray*>& owned) {
  if (logits == nullptr || logits->rankOf() < 1 || logits->rankOf() > 3) {
    THROW_EXCEPTION("Vulkan token sampler in-place helpers need rank-1, rank-2 or rank-3 logits");
  }
  NDArray* rows = asRank2(logits, owned);
  if (rows->getDataBuffer() != logits->getDataBuffer()) {
    THROW_EXCEPTION("Vulkan token sampler in-place helpers could not view the logits rows in place");
  }
  return rows;
}

// Owner of the heap views asRank2 / inPlaceRows / asRank1Output hand out;
// released on every exit path, a THROW_EXCEPTION included.
struct OwnedViews {
  std::vector<NDArray*> arrays;
  OwnedViews() = default;
  OwnedViews(const OwnedViews&) = delete;
  OwnedViews& operator=(const OwnedViews&) = delete;
  ~OwnedViews() {
    for (NDArray* array : arrays) delete array;
  }
};

// The dtype mask sentinel -infOrMax<T> (CPU suppressStopTokens_, CUDA
// suppressStopTokensKernel, Vulkan samplerStopSentinel): -inf for
// FLOAT32/DOUBLE, -max for HALF/BFLOAT16 -- exactly representable in double,
// so NDArray::p stores the identical bits for every SD_FLOAT_TYPES member.
double stopSentinelValue(DataType dtype) {
  // Same selective-type guards as DataTypeUtils' infOrMax specializations.
  switch (dtype) {
#ifdef HAS_FLOAT32
    case DataType::FLOAT32:
      return static_cast<double>(-DataTypeUtils::infOrMax<float>());
#endif
#ifdef HAS_DOUBLE
    case DataType::DOUBLE:
      return -DataTypeUtils::infOrMax<double>();
#endif
#ifdef HAS_FLOAT16
    case DataType::HALF:
      return -static_cast<double>(static_cast<float>(DataTypeUtils::infOrMax<float16>()));
#endif
#ifdef HAS_BFLOAT16
    case DataType::BFLOAT16:
      return -static_cast<double>(static_cast<float>(DataTypeUtils::infOrMax<bfloat16>()));
#endif
    default:
      THROW_EXCEPTION("suppressStopTokens: Vulkan logits must be a floating-point dtype");
  }
  return 0.0;
}

// The calling thread's cached sentinel element (StopSentinel above).
NDArray* stopSentinel(DataType dtype, int deviceId, LaunchContext* context) {
  std::unique_lock<std::mutex> lock;
  StopSentinel& cache = samplerCaches(lock).sentinel;
  if (cache.array == nullptr || cache.dtype != dtype || cache.deviceId != deviceId) {
    const double value = stopSentinelValue(dtype);
    cache.release();
    cache.array = NDArrayFactory::create('c', std::vector<LongType>{1}, dtype, context);
    cache.array->p(static_cast<LongType>(0), value);
    cache.dtype = dtype;
    cache.deviceId = deviceId;
  }
  return cache.array;
}

// token_sample's declared output is rank-1 INT64 [rows]; decode callers hold
// a [1] or [1, 1] buffer. Same-buffer view, never a copy.
NDArray* asRank1Output(NDArray* output, std::vector<NDArray*>& owned) {
  if (output == nullptr || output->rankOf() == 1) return output;
  std::vector<LongType> shape{output->lengthOf()};
  owned.push_back(output->reshape(output->ordering(), shape, false));
  return owned.back();
}

// sampling_penalties always takes (logits, inputIds). When the caller has no
// history (applyMinPFilter, or tokenSampleWithPenalties with inputIds ==
// nullptr) the penalties are passed as their off values -- the CPU's
// `inputIds != nullptr && penalties configured` gate -- so the recorder never
// binds this operand; it only satisfies the op's arity and admission. A
// cached [rows, 1] INT64 array of -1 (an id the counts stage ignores anyway),
// allocated once per (rows, device) per thread. The -1 fill is a
// stream-ordered device fill (seedPromptIds' enqueueFill pattern) -- never a
// host write that would force a host->device upload/wait on a cache miss.
NDArray* noHistoryIds(LongType rows, int deviceId, LaunchContext* context) {
  std::unique_lock<std::mutex> lock;
  NoHistoryIds& cache = samplerCaches(lock).noHistory;
  if (cache.array == nullptr || cache.rows != rows || cache.deviceId != deviceId) {
    cache.release();
    cache.array = NDArrayFactory::create('c', std::vector<LongType>{rows, 1},
                                         DataType::INT64, context);
    auto* stream = resolveStream(context, deviceId);
    NDArray::prepareSpecialUse({cache.array}, {});
    const VkDeviceSize bytes =
        checkedByteCount(rows, sizeof(LongType), "no-history ids bytes");
    if (!stream->enqueueFill(sd::graph::dspBuffer(cache.array), 0xFF, bytes)) {
      THROW_EXCEPTION("Vulkan token sampler could not fill the no-history ids buffer");
    }
    NDArray::registerSpecialUse({cache.array}, {});
    cache.rows = rows;
    cache.deviceId = deviceId;
  }
  return cache.array;
}

// Every configured stop id that can name a column: ids outside [0,
// vocabSize) are skipped exactly like the CPU loop. Independent of the
// suppression gate, so it sizes the decode session's stop-id block once for
// the whole decode.
std::vector<LongType> configuredStopIds(const TokenSampleConfig& config, LongType vocabSize) {
  std::vector<LongType> ids;
  if (config.stopTokenIds == nullptr || config.stopTokenCount <= 0) return ids;
  ids.reserve(static_cast<size_t>(config.stopTokenCount));
  for (int i = 0; i < config.stopTokenCount; ++i) {
    const LongType id = config.stopTokenIds[i];
    if (id < 0 || id >= vocabSize) continue;
    ids.push_back(id);
  }
  return ids;
}

// Stop ids that cpu/token_sample.cpp's suppressStopTokens_ would actually
// mask for this step: empty unless its shouldSuppressStopTokens gate holds
// (minNewTokens > 0, generatedTokenOffset < minNewTokens, ids configured).
// Any number of ids, like CUDA: they travel in the runtime params buffer's
// device-resident stop-id block (vulkanPackTokenSampleParamWords), which
// grows in powers of two. The device applies the mask (CUDA's -infOrMax<T>:
// -inf for FLOAT32/DOUBLE, -max for HALF/BFLOAT16) inside the first kernel of
// the chain (a filter stage or the greedy / select kernel), so it is exact
// for every float dtype and never touches the caller's logits.
bool stopSuppressionActive(const TokenSampleConfig& config) {
  return config.minNewTokens > 0 && config.generatedTokenOffset < config.minNewTokens &&
         config.stopTokenIds != nullptr && config.stopTokenCount > 0;
}

std::vector<LongType> activeStopIds(const TokenSampleConfig& config, LongType vocabSize) {
  return stopSuppressionActive(config) ? configuredStopIds(config, vocabSize)
                                       : std::vector<LongType>{};
}

// Decode-policy IArg tail [minNewTokens, generatedOffset, stopCount,
// stopIds...] (VulkanSegmentRecorder.cpp vulkanTokenSamplerPolicyTailValid)
// for the FIRST op of a tokenSamplePolicy chain; empty when no stop id is
// masked this step, so an unsuppressed step keeps the plain op arity.
std::vector<LongType> stopPolicyTail(const TokenSampleConfig& config, LongType vocabSize) {
  std::vector<LongType> tail;
  const std::vector<LongType> ids = activeStopIds(config, vocabSize);
  if (ids.empty()) return tail;
  tail.reserve(3 + ids.size());
  tail.push_back(config.minNewTokens);
  tail.push_back(std::max<LongType>(0, config.generatedTokenOffset));
  tail.push_back(static_cast<LongType>(ids.size()));
  tail.insert(tail.end(), ids.begin(), ids.end());
  return tail;
}

// The shared eager chain behind tokenSample / tokenSampleWithPenalties /
// tokenSamplePolicy, in the CPU's order: penalties (+ fused min-p) ->
// typical-p -> xtc -> token_sample. Every filter writes the next ping-pong
// scratch slot and token_sample reads the last one, so the caller's logits
// are only ever READ. `policyTail` and the optional INT32 `tokenMask`
// (token_sample.h resolveTokenSampleMask) ride on the first op recorded: the
// mask is that op's extra input, applied inside its kernel (kPenalties /
// kTypicalP / kXtc / kGreedy / kSampleSelect) -- no separate mask dispatch.
void sampleChain(NDArray* logits, NDArray* output, NDArray* inputIds, double temperature,
                 int topK, double topP, double minP, double repPenalty, double freqPenalty,
                 double presPenalty, double typicalP, double xtcProbability,
                 double xtcThreshold, LongType resolvedSeed,
                 const std::vector<LongType>& policyTail, LaunchContext* context,
                 const graph::GraphCompilationPolicy& compilationPolicy,
                 NDArray* tokenMask = nullptr) {
  OwnedViews views;
  std::vector<NDArray*>& owned = views.arrays;

  NDArray* x = asRank2(logits, owned);
  NDArray* out = asRank1Output(output, owned);
  if (x == nullptr || x->rankOf() != 2) {
    THROW_EXCEPTION("Vulkan token sampler needs rank-1, rank-2 or rank-3 logits");
  }
  const int deviceId = arrayDeviceId(x, context);
  if (tokenMask != nullptr) {
    TokenSampleMaskLayout layout;
    const char* error = "";
    if (!resolveTokenSampleMask(tokenMask, x->sizeAt(0), x->sizeAt(1), layout, &error)) {
      THROW_EXCEPTION(error);
    }
  }

  bool tailPending = !policyTail.empty();
  auto withTail = [&](std::vector<LongType> iArgs) {
    if (tailPending) {
      iArgs.insert(iArgs.end(), policyTail.begin(), policyTail.end());
      tailPending = false;
    }
    return iArgs;
  };
  // The first op's inputs gain the mask; every later op reads an already
  // masked scratch.
  bool maskPending = tokenMask != nullptr;
  auto withMask = [&](std::vector<NDArray*> inputs) {
    if (maskPending) {
      inputs.push_back(tokenMask);
      maskPending = false;
    }
    return inputs;
  };

  // An empty history penalizes nothing on the CPU either.
  const bool penalties = inputIds != nullptr && !inputIds->isEmpty() &&
                         inputIds->lengthOf() > 0 &&
                         (repPenalty != 1.0 || freqPenalty != 0.0 || presPenalty != 0.0);
  NDArray* stage = x;
  bool nextSlotIsB = false;
  auto nextScratch = [&]() {
    NDArray* scratch = acquireScratch(nextSlotIsB, x, context);
    nextSlotIsB = !nextSlotIsB;
    return scratch;
  };

  if (penalties || minP > 0.0) {
    // One fused dispatch sequence: counts pre-pass + penalized kPrepare +
    // min-p mask (the CPU's applyLogitPenalties then applyMinPFilter).
    NDArray* ids = penalties ? asRank2(inputIds, owned) : noHistoryIds(x->sizeAt(0), deviceId, context);
    NDArray* scratch = nextScratch();
    dispatchEager<sd::ops::sampling_penalties>(
        context, withMask({stage, ids}), {scratch}, withTail({}),
        {penalties ? repPenalty : 1.0, penalties ? freqPenalty : 0.0,
         penalties ? presPenalty : 0.0, minP > 0.0 ? minP : 0.0},
        compilationPolicy);
    stage = scratch;
  }
  if (typicalP > 0.0 && typicalP < 1.0) {
    NDArray* scratch = nextScratch();
    dispatchEager<sd::ops::typical_p_filter>(context, withMask({stage}), {scratch}, withTail({}),
                                             {typicalP}, compilationPolicy);
    stage = scratch;
  }
  if (xtcProbability > 0.0) {
    NDArray* scratch = nextScratch();
    dispatchEager<sd::ops::xtc_filter>(context, withMask({stage}), {scratch}, withTail({resolvedSeed}),
                                       {xtcProbability, xtcThreshold}, compilationPolicy);
    stage = scratch;
  }
  dispatchEager<sd::ops::token_sample>(
      context, withMask({stage}), {out}, withTail({static_cast<LongType>(topK), resolvedSeed}),
      {temperature, topP}, compilationPolicy);
}

// Mirrors cpu/token_sample.cpp's resolveScalarStrategy exactly: AUTO resolves
// to GREEDY whenever the configured values would make tokenSample_'s own
// `greedy` predicate true (temperature<=0, or no real top-k/top-p), else to
// SAMPLE. Every other configured strategy passes through unchanged (and is
// rejected by the caller's scalar/strategy gate below, matching CPU).
int resolveScalarStrategyVulkan(const TokenSampleConfig& config) {
  if (config.strategy == TOKEN_SAMPLE_AUTO) {
    return (config.temperature <= 0.0 ||
            (config.topK <= 1 && config.topP <= 0.0))
               ? TOKEN_SAMPLE_GREEDY
               : TOKEN_SAMPLE_SAMPLE;
  }
  return config.strategy;
}

}  // namespace

// ---------------------------------------------------------------------------
// sampling_penalties.h exports
// ---------------------------------------------------------------------------

// These four keep their header contract (modify `logits` in place, like the
// CPU/CUDA helpers): the catalog op writes a cached scratch buffer and a
// stream-ordered device copy lands it back in `logits` -- no synchronize.
// Each is a no-op for its documented off value, exactly like the CPU.
// Rank 1 [V], rank 2 [B, V] and rank 3 [B, S, V] (any S: only the last
// position is filtered and written back; positions 0..S-2 are untouched,
// the CPU/CUDA logitsRowOffset contract) are all admitted: inPlaceRows views
// the rows in the caller's buffer and copyDeviceToDevice writes them back
// with one region per row when the rows are not contiguous.

void applyLogitPenalties(NDArray* logits, NDArray* inputIds, double repPenalty,
                         double freqPenalty, double presPenalty,
                         LaunchContext* context) {
  if (inputIds == nullptr || inputIds->isEmpty() || inputIds->lengthOf() == 0 ||
      (repPenalty == 1.0 && freqPenalty == 0.0 && presPenalty == 0.0)) {
    return;
  }
  OwnedViews views;
  NDArray* x = inPlaceRows(logits, views.arrays);
  NDArray* ids = asRank2(inputIds, views.arrays);
  NDArray* scratch = acquireScratch(false, x, context);

  dispatchEager<sd::ops::sampling_penalties>(
      context, {x, ids}, {scratch}, {},
      {repPenalty, freqPenalty, presPenalty, /*minP=*/0.0},
      graph::GraphCompilationPolicy::standaloneEagerOp());
  copyDeviceToDevice(x, scratch, context);
}

void applyMinPFilter(NDArray* logits, double minP, LaunchContext* context) {
  if (minP <= 0.0) return;
  OwnedViews views;
  NDArray* x = inPlaceRows(logits, views.arrays);
  NDArray* ids = noHistoryIds(x->sizeAt(0), arrayDeviceId(x, context), context);
  NDArray* scratch = acquireScratch(false, x, context);

  dispatchEager<sd::ops::sampling_penalties>(
      context, {x, ids}, {scratch}, {},
      {/*repPenalty=*/1.0, /*freqPenalty=*/0.0, /*presPenalty=*/0.0, minP},
      graph::GraphCompilationPolicy::standaloneEagerOp());
  copyDeviceToDevice(x, scratch, context);
}

void applyTypicalPFilter(NDArray* logits, double typicalP, LaunchContext* context) {
  if (typicalP <= 0.0 || typicalP >= 1.0) return;  // documented no-op range.
  OwnedViews views;
  NDArray* x = inPlaceRows(logits, views.arrays);
  NDArray* scratch = acquireScratch(false, x, context);

  dispatchEager<sd::ops::typical_p_filter>(context, {x}, {scratch}, {},
                                           {typicalP},
                                           graph::GraphCompilationPolicy::standaloneEagerOp());
  copyDeviceToDevice(x, scratch, context);
}

void applyXtcFilter(NDArray* logits, double xtcProbability, double xtcThreshold,
                    LongType seed, LaunchContext* context) {
  if (xtcProbability <= 0.0) return;  // 0.0 is a documented no-op.
  const LongType resolvedSeed = resolveTokenSampleSeed(seed);

  OwnedViews views;
  NDArray* x = inPlaceRows(logits, views.arrays);
  NDArray* scratch = acquireScratch(false, x, context);

  dispatchEager<sd::ops::xtc_filter>(context, {x}, {scratch},
                                     {resolvedSeed}, {xtcProbability, xtcThreshold},
                                     graph::GraphCompilationPolicy::standaloneEagerOp());
  copyDeviceToDevice(x, scratch, context);
}

// ---------------------------------------------------------------------------
// token_sample.h exports
// ---------------------------------------------------------------------------

// Stop-token suppression in place on `logits` (the CPU suppressStopTokens_ /
// CUDA suppressStopTokensKernel contract): rank 1 [V], rank 2 [B, V] or rank 3
// [B, S, V] with any S (the LAST position of every row, CUDA's rowOffset =
// (S - 1) * stride(1)), any number of stop ids, ids outside [0, V) skipped.
// CUDA writes the sentinel into rows x stop-id elements; here the same rows x
// stop-id element writes are ONE stream-ordered vkCmdCopyBuffer whose regions
// all read the cached device sentinel element -- no kernel, no scratch, no
// full-row copyback, no host round trip, no synchronize. Every destination is
// addressed through the caller's own offset and strides, so any view layout
// works; destinations are deduplicated so the regions are disjoint even for
// repeated ids or aliased (stride-0) rows. A closed gate writes nothing.
void suppressStopTokens(NDArray* logits, const TokenSampleConfig& config, LaunchContext* context) {
  if (logits == nullptr || logits->rankOf() < 1 || logits->rankOf() > 3) {
    THROW_EXCEPTION("suppressStopTokens: Vulkan logits must be rank 1, 2 or 3");
  }
  const int rank = logits->rankOf();
  const LongType vocab = logits->sizeAt(rank - 1);
  const std::vector<LongType> ids = activeStopIds(config, vocab);
  if (ids.empty() || logits->lengthOf() == 0) return;

  const LongType* strides = logits->stridesOf();
  const LongType rows = rank == 1 ? 1 : logits->sizeAt(0);
  const LongType rowStride = rank == 1 ? 0 : strides[0];
  const LongType elemStride = strides[rank - 1];
  const LongType rowOffset = rank == 3 ? (logits->sizeAt(1) - 1) * strides[1] : 0;

  // Element offsets (relative to the view base) of every rows x ids target.
  std::vector<LongType> targets;
  targets.reserve(static_cast<size_t>(rows) * ids.size());
  for (LongType r = 0; r < rows; ++r) {
    const LongType base = r * rowStride + rowOffset;
    for (const LongType id : ids) targets.push_back(base + id * elemStride);
  }
  std::sort(targets.begin(), targets.end());
  targets.erase(std::unique(targets.begin(), targets.end()), targets.end());

  const int deviceId = arrayDeviceId(logits, context);
  auto* stream = resolveStream(context, deviceId);
  NDArray* sentinel = stopSentinel(logits->dataType(), deviceId, context);

  const size_t elementSize = DataTypeUtils::sizeOfElement(logits->dataType());
  const LongType viewOffset = logits->offset();
  std::vector<VkBufferCopy> regions;
  regions.reserve(targets.size());
  for (const LongType target : targets) {
    VkBufferCopy region{};
    region.srcOffset = 0;
    region.dstOffset =
        checkedByteCount(viewOffset + target, elementSize, "stop-token destination offset");
    region.size = static_cast<VkDeviceSize>(elementSize);
    regions.push_back(region);
  }

  NDArray::prepareSpecialUse({logits}, {sentinel});
  graph::VulkanAllocRecord record;
  void* dstPtr = sd::graph::dspBuffer(logits);
  void* srcPtr = sd::graph::dspBuffer(sentinel);
  auto& pool = graph::VulkanMemoryPool::getInstance();
  if (!pool.queryRecord(dstPtr, record) || !pool.queryRecord(srcPtr, record)) {
    THROW_EXCEPTION("suppressStopTokens: Vulkan logits and sentinel must be Vulkan-owned device "
                    "allocations");
  }
  if (!stream->enqueueDeviceCopyRegions(dstPtr, srcPtr, regions)) {
    THROW_EXCEPTION("suppressStopTokens: Vulkan stop-token sentinel scatter submission failed");
  }
  NDArray::registerSpecialUse({logits}, {sentinel});
}

void tokenSample(NDArray* logits, NDArray* output, double temperature, int topK,
                 double topP, LongType seed, LaunchContext* context) {
  const LongType resolvedSeed = resolveTokenSampleSeed(seed);
  sampleChain(logits, output, /*inputIds=*/nullptr, temperature, topK, topP, /*minP=*/0.0,
              /*repPenalty=*/1.0, /*freqPenalty=*/0.0, /*presPenalty=*/0.0,
              /*typicalP=*/1.0, /*xtcProbability=*/0.0, /*xtcThreshold=*/0.0, resolvedSeed,
              {}, context, graph::GraphCompilationPolicy::standaloneEagerOp());
}

// token_sample with the INT32 token mask bound as the select stage's second
// operand: kGreedy / kSampleSelect read the mask bit with the logit, so the
// pick equals sampling a sentinel-masked copy without making one.
void tokenSampleMasked(NDArray* logits, NDArray* output, NDArray* mask, double temperature,
                       int topK, double topP, LongType seed, LaunchContext* context) {
  const LongType resolvedSeed = resolveTokenSampleSeed(seed);
  sampleChain(logits, output, /*inputIds=*/nullptr, temperature, topK, topP, /*minP=*/0.0,
              /*repPenalty=*/1.0, /*freqPenalty=*/0.0, /*presPenalty=*/0.0,
              /*typicalP=*/1.0, /*xtcProbability=*/0.0, /*xtcThreshold=*/0.0, resolvedSeed,
              {}, context, graph::GraphCompilationPolicy::standaloneEagerOp(), mask);
}

// Fused copy + token mask on device: ONE kPenalties dispatch with every
// penalty and min-p off and the mask as its operand writes the masked rows.
// Out of place with rank-1/2 c-order rows the dispatch writes `target`
// directly; rank 3 out of place first copies the whole array (positions
// 0..S-2 pass through) and then masks the last position in place; in place
// the masked rows land in the ping-pong scratch and one stream-ordered device
// copy writes them back. Never a host round trip, never a synchronize.
void applyTokenSampleMask(NDArray* source, NDArray* target, NDArray* mask, LaunchContext* context) {
  if (mask == nullptr) {
    if (source != target) target->assign(source);
    return;
  }
  if (source == nullptr || target == nullptr || source->rankOf() < 1 || source->rankOf() > 3) {
    THROW_EXCEPTION("applyTokenSampleMask: Vulkan logits must be rank 1, 2 or 3");
  }
  const int rank = source->rankOf();
  if (source != target) {
    bool sameShape = target->rankOf() == rank && target->dataType() == source->dataType();
    for (int d = 0; sameShape && d < rank; d++) sameShape = target->sizeAt(d) == source->sizeAt(d);
    if (!sameShape) {
      THROW_EXCEPTION("applyTokenSampleMask: source and target must have the same shape and dtype");
    }
  }
  {
    TokenSampleMaskLayout layout;
    const char* error = "";
    LongType rows = 1;
    LongType vocab = 0;
    tokenSampleRowsAndVocab(source, rows, vocab);
    if (!resolveTokenSampleMask(mask, rows, vocab, layout, &error)) THROW_EXCEPTION(error);
  }
  const bool directRows = source != target && rank <= 2 && target->ordering() == 'c' &&
                          target->stridesOf()[rank - 1] == 1 &&
                          (rank == 1 || target->stridesOf()[0] == target->sizeAt(1));
  OwnedViews views;
  if (directRows) {
    NDArray* x = asRank2(source, views.arrays);
    NDArray* y = asRank2(target, views.arrays);
    NDArray* ids = noHistoryIds(x->sizeAt(0), arrayDeviceId(x, context), context);
    dispatchEager<sd::ops::sampling_penalties>(context, {x, ids, mask}, {y}, {},
                                               {/*repPenalty=*/1.0, 0.0, 0.0, /*minP=*/0.0},
                                               graph::GraphCompilationPolicy::standaloneEagerOp());
    return;
  }
  if (source != target) target->assign(source);
  NDArray* x = inPlaceRows(target, views.arrays);
  NDArray* ids = noHistoryIds(x->sizeAt(0), arrayDeviceId(x, context), context);
  NDArray* scratch = acquireScratch(false, x, context);
  dispatchEager<sd::ops::sampling_penalties>(context, {x, ids, mask}, {scratch}, {},
                                             {/*repPenalty=*/1.0, 0.0, 0.0, /*minP=*/0.0},
                                             graph::GraphCompilationPolicy::standaloneEagerOp());
  copyDeviceToDevice(x, scratch, context);
}

void tokenSampleWithPenalties(NDArray* logits, NDArray* output, NDArray* inputIds,
                              double temperature, int topK, double topP,
                              double minP, double repPenalty, double freqPenalty,
                              double presPenalty, double typicalP,
                              double xtcProbability, double xtcThreshold,
                              LongType seed, LaunchContext* context) {
  // Same stage gates and order as cpu/token_sample.cpp. Unlike the CPU, the
  // caller's logits are never written: each filter lands in a ping-pong
  // scratch buffer and token_sample reads the last one.
  const LongType resolvedSeed = resolveTokenSampleSeed(seed);
  sampleChain(logits, output, inputIds, temperature, topK, topP, minP, repPenalty,
              freqPenalty, presPenalty, typicalP, xtcProbability, xtcThreshold, resolvedSeed,
              {}, context, graph::GraphCompilationPolicy::standaloneEagerOp());
}

void tokenSamplePolicy(NDArray* logits, NDArray* output, NDArray* inputIds,
                       const TokenSampleConfig& config, TokenSampleResult* result,
                       LaunchContext* context,
                       const graph::GraphCompilationPolicy& compilationPolicy) {
  // Mirror cpu/token_sample.cpp's tokenSamplePolicy gate exactly: only the
  // scalar (batchMax==1, windowMax==1, activeBatch==1, activeWindow==1)
  // GREEDY/SAMPLE policies execute; everything else fails fast, matching
  // CPU's error exactly (not merely a similarly-worded message) so a caller
  // that switches backends sees the identical rejection.
  const int strategy = resolveScalarStrategyVulkan(config);
  const bool scalar = config.batchMax == 1 && config.windowMax == 1
                      && config.activeBatch == 1 && config.activeWindow == 1;
  if (!scalar || (strategy != TOKEN_SAMPLE_GREEDY && strategy != TOKEN_SAMPLE_SAMPLE)) {
    THROW_EXCEPTION("tokenSamplePolicy: only scalar GREEDY/SAMPLE is implemented until "
                    "autoregressive_decode exposes the ADR 0106 B/W substrate");
  }

  const LongType resolvedSeed = resolveTokenSampleSeed(config.seed);
  if (logits == nullptr || logits->rankOf() < 1) {
    THROW_EXCEPTION("tokenSamplePolicy: Vulkan token sampler received null or scalar logits");
  }

  // Stop-token suppression runs BEFORE every strategy, exactly like the
  // CPU's suppressStopTokens ahead of its strategy switch -- but on device:
  // the policy tail rides on the first op of the chain, whose kernel masks
  // the stop columns to -infOrMax<T> in the working buffer before anything
  // else reads them (CUDA's suppressStopTokensKernel order). The caller's
  // logits are never written.
  const std::vector<LongType> tail =
      stopPolicyTail(config, logits->sizeAt(logits->rankOf() - 1));

  if (strategy == TOKEN_SAMPLE_GREEDY) {
    // GREEDY bypasses penalties/min-p/typical-p/xtc entirely -- the CPU's
    // `tokenSample(logits, output, 0.0, 0, 0.0, seed, ctx)` branch: one
    // argmax pair on the raw logits.
    sampleChain(logits, output, /*inputIds=*/nullptr, /*temperature=*/0.0, /*topK=*/0,
                /*topP=*/0.0, /*minP=*/0.0, 1.0, 0.0, 0.0, /*typicalP=*/1.0,
                /*xtcProbability=*/0.0, /*xtcThreshold=*/0.0, resolvedSeed, tail, context,
                compilationPolicy);
  } else {
    // SAMPLE (including AUTO resolved to SAMPLE): the CPU's hasPenalties /
    // hasExtendedSamplers gate, so every penalty/filter at its off value
    // takes the plain token_sample path on both backends.
    const bool hasPenalties = inputIds != nullptr
        && (config.repPenalty != 1.0 || config.freqPenalty != 0.0 || config.presPenalty != 0.0);
    const bool hasExtendedSamplers = config.minP > 0.0
        || (config.typicalP > 0.0 && config.typicalP < 1.0)
        || config.xtcProbability > 0.0;
    if (hasPenalties || hasExtendedSamplers) {
      sampleChain(logits, output, inputIds, config.temperature, config.topK, config.topP,
                  config.minP, config.repPenalty, config.freqPenalty, config.presPenalty,
                  config.typicalP, config.xtcProbability, config.xtcThreshold, resolvedSeed,
                  tail, context, compilationPolicy);
    } else {
      sampleChain(logits, output, /*inputIds=*/nullptr, config.temperature, config.topK,
                  config.topP, /*minP=*/0.0, 1.0, 0.0, 0.0, /*typicalP=*/1.0,
                  /*xtcProbability=*/0.0, /*xtcThreshold=*/0.0, resolvedSeed, tail, context,
                  compilationPolicy);
    }
  }

  if (result != nullptr) {
    result->selectedBatch = 0;
    result->selectedWindow = 0;
    result->acceptedCount = 1;
    result->parentBeam = 0;
    result->score = 0.0;
    // result->selectedToken is intentionally left at its caller-supplied
    // default: reading it back would be the exact full-row-avoiding host
    // sync this change exists to eliminate. Callers that need the sampled
    // id read it via decode_token_step.h's readSampledTokenId(output, ...),
    // the one documented 8-byte readback.
  }
}

// ---------------------------------------------------------------------------
// decode_token_step.h: the autoregressive_decode session sampler
// ---------------------------------------------------------------------------

namespace {

using SessionPlan = graph::VulkanSegmentRecorder::TokenSamplerSessionPlan;

// True when `array`'s lengthOf() elements form ONE contiguous C-order run
// starting at offset(): the innermost non-unit dimension has stride 1 and
// every outer non-unit dimension's stride is the product of the sizes inside
// it. Unit dimensions may carry any stride (they are never stepped). This is
// the explicit layout test the one-region device copy needs.
bool isDenseCOrder(NDArray* array) {
  const LongType* strides = array->stridesOf();
  LongType expected = 1;
  for (int d = array->rankOf() - 1; d >= 0; --d) {
    const LongType size = array->sizeAt(d);
    if (size != 1 && strides[d] != expected) return false;
    expected *= size;
  }
  return true;
}

// configuredStopIds(config, vocabSize).size() without materialising the list:
// the decode session sizes its stop-id block (and recording key) from it on
// every step.
uint64_t configuredStopIdCount(const TokenSampleConfig& config, LongType vocabSize) {
  if (config.stopTokenIds == nullptr || config.stopTokenCount <= 0) return 0;
  uint64_t count = 0;
  for (int i = 0; i < config.stopTokenCount; ++i) {
    const LongType id = config.stopTokenIds[i];
    if (id >= 0 && id < vocabSize) ++count;
  }
  return count;
}

/**
 * VulkanDecodeTokenSampler -- design §3.3's decode session.
 *
 * Records the fused sampler pipeline ONCE (recordTokenSamplerSession) into a
 * private VulkanReplayHandle keyed on (stage plan, logits layout, device,
 * stop-id block size). A penalty plan binds ONE fixed-capacity
 * [1, kVulkanDecodeSamplerHistoryCapacity] INT64 prompt buffer and passes the
 * live history length in the runtime historyLength word, so the recorded
 * kernels -- and therefore the precompiled bundle -- never depend on the
 * prompt length or on where a reseed happens. Every step then:
 *   1. re-resolves the logits row as external input 0,
 *   2. rewrites the runtime-param words (step seed, generated offset, stop
 *      ids, countsReset, ...) through updateRuntimeParamsWords(0, ...),
 *   3. prepareReplayInputs (async word upload on the replay stream) + replay,
 *   4. reads the 16-byte [token, f64 score bits] record back -- the one host
 *      sync of the step, replacing readSampledTokenId's 8-byte read.
 * No pipeline compile and no command recording happen after the first step
 * unless the plan or the logits layout changes.
 *
 * Penalty counts stay device-resident: they are seeded from the history the
 * CPU would pass (step 0: the prompt ids) on a countsReset step and then
 * extended by the in-pipeline append of each sampled token, which yields
 * exactly the CPU's step k+1 history generatedTokenIds[0, k+1) when the
 * session seeded at step 0. Any other seeding point (a re-record, or
 * invalidateHistory() after a speculative step) reseeds from `history` on
 * every later step instead, so the counts always equal the CPU's history.
 */
class VulkanDecodeTokenSampler final : public DecodeTokenSampler {
 public:
  VulkanDecodeTokenSampler(LaunchContext* context,
                           const graph::GraphCompilationPolicy& compilationPolicy)
      : context_(context), compilationPolicy_(compilationPolicy) {
    sd::ops::token_sample descriptor;
    opHash_ = descriptor.getOpHash();
  }

  ~VulkanDecodeTokenSampler() override {
    // The handle's destructor waits for its last replay before the prompt
    // buffer it references is released.
    releaseRecording();
    releaseRowViews();
    delete promptIds_;
  }

  LongType sample(NDArray* logits, NDArray* history, const TokenSampleConfig& config,
                  LongType step, TokenSampleResult* result) override;

  void invalidateHistory() override { countsLive_ = false; }

  // JNI transport scratch (vulkanDecodeTokenSamplerStep): the int stop-id
  // list handed to TokenSampleConfig, reused across steps so the transport
  // allocates nothing once it has reached the decode's stop-id count.
  std::vector<int>& transportStopIds() { return transportStopIds_; }

 private:
  // (deviceId, dtype, vocab, stride0, stride1, offset, stopIdCapacity, planBits)
  using RecordingKey = std::array<LongType, 8>;

  void releaseRecording() {
    handle_.reset();
    recordIndex_ = -1;
    countsLive_ = false;
    hasKey_ = false;
  }

  void releaseRowViews() {
    row_ = nullptr;
    viewSource_ = nullptr;
    viewBuffer_ = nullptr;
    viewShape_ = nullptr;
    viewOffset_ = 0;
    for (NDArray* view : rowViews_) delete view;
    rowViews_.clear();
  }

  // Row 0 of the (last-position) logits as a rank-2 [1, V] view. The views
  // are rebuilt only when the caller's array, its buffer, its shape
  // descriptor or its offset change -- the decode loop hands the same logits
  // array every step, so steady-state steps allocate no view. A view never
  // owns its DataBuffer, so a matching (array, buffer, shape, offset) tuple
  // means the cached view is exactly the one asRank2 would rebuild.
  NDArray* rowFor(NDArray* logits) {
    if (row_ != nullptr && logits == viewSource_ && logits->getDataBuffer() == viewBuffer_ &&
        logits->shapeInfo() == viewShape_ && logits->offset() == viewOffset_) {
      return row_;
    }
    releaseRowViews();
    NDArray* rows = asRank2(logits, rowViews_);
    NDArray* row = rows;
    if (rows->sizeAt(0) != 1) {
      std::vector<LongType> firstRow{0, 1, 0, rows->sizeAt(1)};
      row = (*rows)(firstRow, true);
      rowViews_.push_back(row);
    }
    viewSource_ = logits;
    viewBuffer_ = logits->getDataBuffer();
    viewShape_ = logits->shapeInfo();
    viewOffset_ = logits->offset();
    row_ = row;
    return row_;
  }

  // The session-owned fixed-capacity [1, kVulkanDecodeSamplerHistoryCapacity]
  // INT64 prompt buffer, allocated once per device. Its shape is part of the
  // recorded penalty module, so it never changes with the history length;
  // moving to another device changes the recording key (deviceId) too.
  void ensurePromptBuffer(int deviceId, LaunchContext* allocationContext) {
    if (promptIds_ != nullptr && promptDeviceId_ == deviceId) return;
    releaseRecording();
    delete promptIds_;
    promptIds_ = nullptr;
    promptIds_ = NDArrayFactory::create(
        'c', std::vector<LongType>{1, graph::kVulkanDecodeSamplerHistoryCapacity},
        DataType::INT64, allocationContext);
    promptDeviceId_ = deviceId;
  }

  // Stream-ordered (re)seed of the prompt buffer with the history ids. The
  // kernel reads only [0, historyLength word), so no fill of the tail is
  // needed. No synchronize.
  void seedPromptIds(NDArray* history, LongType length, graph::VulkanExecutionStream* stream) {
    if (length > graph::kVulkanDecodeSamplerHistoryCapacity) {
      std::ostringstream message;
      message << "Vulkan decode sampler history of " << length
              << " ids exceeds the fixed session capacity of "
              << graph::kVulkanDecodeSamplerHistoryCapacity << " ids";
      THROW_EXCEPTION(message.str().c_str());
    }
    if (history == nullptr || length <= 0) return;
    NDArray::prepareSpecialUse({promptIds_}, {history});
    void* dst = sd::graph::dspBuffer(promptIds_);
    const VkDeviceSize bytes =
        checkedByteCount(length, sizeof(LongType), "decode sampler history bytes");
    bool copied = false;
    if (history->dataType() == DataType::INT64 && isDenseCOrder(history)) {
      const VkDeviceSize srcOffset =
          checkedByteCount(history->offset(), sizeof(LongType), "decode sampler history offset");
      copied = stream->enqueueCopy(dst, sd::graph::dspBuffer(history), bytes, 3, 0, srcOffset);
    } else {
      // Non-INT64 or non-contiguous history (never the decode loop's own
      // arrays): widen the ids on the host once per seed. hostHistory_ is a
      // member, so the staging source outlives the step's readback sync.
      hostHistory_.resize(static_cast<size_t>(length));
      for (LongType i = 0; i < length; ++i) {
        hostHistory_[static_cast<size_t>(i)] = history->e<LongType>(i);
      }
      copied = stream->enqueueCopy(dst, hostHistory_.data(), bytes, 1);
    }
    if (!copied) {
      THROW_EXCEPTION("Vulkan decode sampler could not seed the prompt-id buffer");
    }
    NDArray::registerSpecialUse({promptIds_}, {history});
  }

  // The session's VulkanTokenSampleParamWords into words_, with exactly the
  // host arithmetic VulkanSegmentRecorder.cpp's eager packer uses
  // (tokenSampleInverseTemperature, tokenSampleMinPLogThreshold, float casts
  // of every double knob). Reuses stopWords_/words_ storage.
  void packParamWords(const TokenSampleConfig& config, const SessionPlan& plan,
                      LongType resolvedSeed, LongType vocabSize, uint64_t configuredStops,
                      bool countsReset, LongType historyLength);

  void record(NDArray* row, const SessionPlan& plan, const std::vector<uint32_t>& words,
              graph::VulkanExecutionStream* stream) {
    releaseRecording();
    auto handle = std::make_unique<graph::VulkanReplayHandle>(stream->deviceId());
    if (!handle->beginCapture(stream)) {
      const std::string message = "Vulkan decode sampler capture could not begin: " +
                                  handle->lastReplayFailureReason();
      THROW_EXCEPTION(message.c_str());
    }
    auto recorder = std::make_unique<graph::VulkanSegmentRecorder>(handle.get(), compilationPolicy_);
    int recordIndex = -1;
    if (!recorder->recordTokenSamplerSession(opHash_, row,
                                             plan.penalties ? promptIds_ : nullptr, plan,
                                             words, recordIndex)) {
      const std::string message =
          "Vulkan decode sampler recording failed: " + recorder->lastRecordFailureReason();
      THROW_EXCEPTION(message.c_str());
    }
    if (!handle->endCapture(stream) || !handle->finalize()) {
      const std::string message = "Vulkan decode sampler capture could not be finalized: " +
                                  handle->lastReplayFailureReason();
      THROW_EXCEPTION(message.c_str());
    }
    handle->setRecorder(std::move(recorder));
    handle_ = std::move(handle);
    recordIndex_ = recordIndex;
  }

  LaunchContext* context_;
  const graph::GraphCompilationPolicy compilationPolicy_;
  LongType opHash_ = 0;
  std::unique_ptr<graph::VulkanReplayHandle> handle_;
  int recordIndex_ = -1;
  RecordingKey key_{};
  bool hasKey_ = false;
  NDArray* promptIds_ = nullptr;
  int promptDeviceId_ = -1;
  std::vector<LongType> hostHistory_;
  // Cached row view of the caller's logits (rowFor).
  std::vector<NDArray*> rowViews_;
  NDArray* row_ = nullptr;
  NDArray* viewSource_ = nullptr;
  DataBuffer* viewBuffer_ = nullptr;
  const LongType* viewShape_ = nullptr;
  LongType viewOffset_ = 0;
  // Per-step packing scratch, reused across steps.
  std::vector<uint32_t> stopWords_;
  std::vector<uint32_t> words_;
  std::vector<int> transportStopIds_;
  // True when the device counts equal the history of the NEXT step.
  bool countsLive_ = false;
};

SessionPlan sessionPlanFor(const TokenSampleConfig& config, int strategy, NDArray* history) {
  SessionPlan plan;
  if (strategy == TOKEN_SAMPLE_GREEDY) {
    plan.greedy = true;
    return plan;
  }
  // tokenSamplePolicy's SAMPLE branch: penalties/filters only through
  // tokenSampleWithPenalties (hasPenalties || hasExtendedSamplers), whose
  // own stage gates follow.
  // (sampleChain's own `inputIds non-empty` gate folded in: an empty history
  // applies no penalty on either backend.)
  const bool hasPenalties = history != nullptr && !history->isEmpty() &&
      history->lengthOf() > 0 &&
      (config.repPenalty != 1.0 || config.freqPenalty != 0.0 || config.presPenalty != 0.0);
  const bool hasExtended = config.minP > 0.0 ||
      (config.typicalP > 0.0 && config.typicalP < 1.0) || config.xtcProbability > 0.0;
  if (hasPenalties || hasExtended) {
    plan.penalties = hasPenalties;
    plan.minP = config.minP > 0.0;
    plan.typicalP = config.typicalP > 0.0 && config.typicalP < 1.0;
    plan.xtc = config.xtcProbability > 0.0;
  }
  // tokenSample_'s own `greedy` predicate.
  plan.selectGreedy = config.temperature <= 0.0 && config.topK <= 0 && config.topP <= 0.0;
  if (!plan.selectGreedy) {
    plan.temperature = config.temperature > 0.0;
    plan.topK = config.topK > 0;
    plan.topP = config.topP > 0.0 && config.topP < 1.0;
  }
  return plan;
}

void VulkanDecodeTokenSampler::packParamWords(const TokenSampleConfig& config,
                                              const SessionPlan& plan, LongType resolvedSeed,
                                              LongType vocabSize, uint64_t configuredStops,
                                              bool countsReset, LongType historyLength) {
  graph::VulkanTokenSampleParamWords words{};
  words.invTemp = 1.0f;
  const uint64_t seedBits = static_cast<uint64_t>(resolvedSeed);
  words.seedLow = static_cast<uint32_t>(seedBits);
  words.seedHigh = static_cast<uint32_t>(seedBits >> 32);
  if (plan.greedy) {
    words.strategy = static_cast<uint32_t>(TOKEN_SAMPLE_GREEDY);
    words.temperatureIsGreedy = 1u;
  } else {
    words.strategy = static_cast<uint32_t>(TOKEN_SAMPLE_SAMPLE);
    words.temperatureIsGreedy = config.temperature <= 0.0 ? 1u : 0u;
    words.invTemp = tokenSampleInverseTemperature(config.temperature);
    words.topK = config.topK > 0 ? static_cast<uint32_t>(config.topK) : 0u;
    words.topP = static_cast<float>(config.topP);
    if (plan.minP) {
      words.minPEnabled = 1u;
      // CUDA minPFilterLauncher: tokenSampleMinPLogThreshold(double minP).
      words.logMinP = tokenSampleMinPLogThreshold(config.minP);
    }
    if (plan.penalties) {
      words.penaltiesEnabled = 1u;
      words.repPenalty = static_cast<float>(config.repPenalty);
      words.freqPenalty = static_cast<float>(config.freqPenalty);
      words.presPenalty = static_cast<float>(config.presPenalty);
    }
    if (plan.typicalP) {
      words.typicalPEnabled = 1u;
      words.typicalP = static_cast<float>(config.typicalP);
    }
    if (plan.xtc) {
      words.xtcEnabled = 1u;
      words.xtcProbability = static_cast<float>(config.xtcProbability);
      words.xtcThreshold = static_cast<float>(config.xtcThreshold);
    }
  }
  // activeStopIds(config, vocabSize), written straight into stopWords_.
  stopWords_.clear();
  if (stopSuppressionActive(config)) {
    for (int i = 0; i < config.stopTokenCount; ++i) {
      const LongType id = config.stopTokenIds[i];
      if (id >= 0 && id < vocabSize) stopWords_.push_back(static_cast<uint32_t>(id));
    }
  }
  if (!stopWords_.empty()) {
    words.minNewTokens = static_cast<uint32_t>(config.minNewTokens);
    words.generatedOffset =
        static_cast<uint32_t>(std::max<LongType>(0, config.generatedTokenOffset));
  }
  words.countsReset = countsReset ? 1u : 0u;
  // Ids the reset reads from the fixed-capacity prompt buffer; sample() has
  // already rejected a seeding history above kVulkanDecodeSamplerHistoryCapacity,
  // so the length fits the 32-bit word.
  words.historyLength = countsReset ? static_cast<uint32_t>(historyLength) : 0u;
  // The stop-id block is sized from EVERY configured id, not only this
  // step's active ones, so the word count (and the recorded kernels) stay
  // fixed for the whole decode even after the suppression gate closes.
  graph::vulkanPackTokenSampleParamWordsInto(words, stopWords_, configuredStops, words_);
}

LongType VulkanDecodeTokenSampler::sample(NDArray* logits, NDArray* history,
                                          const TokenSampleConfig& config, LongType step,
                                          TokenSampleResult* result) {
  // tokenSamplePolicy's scalar/strategy gate, same message as the CPU.
  const int strategy = resolveScalarStrategyVulkan(config);
  const bool scalar = config.batchMax == 1 && config.windowMax == 1 &&
                      config.activeBatch == 1 && config.activeWindow == 1;
  if (!scalar || (strategy != TOKEN_SAMPLE_GREEDY && strategy != TOKEN_SAMPLE_SAMPLE)) {
    THROW_EXCEPTION("tokenSamplePolicy: only scalar GREEDY/SAMPLE is implemented until "
                    "autoregressive_decode exposes the ADR 0106 B/W substrate");
  }
  if (logits == nullptr || logits->rankOf() < 1) {
    THROW_EXCEPTION("Vulkan decode sampler received null or scalar logits");
  }

  // The CPU's policy reads output[0]: the session samples row 0 of the
  // (last-position) logits. The view is cached across steps (rowFor).
  NDArray* row = rowFor(logits);
  const LongType vocabSize = row->sizeAt(1);

  const int deviceId = arrayDeviceId(row, context_);
  auto* stream = resolveStream(context_, deviceId);
  graph::VulkanExecutionStreamGuard streamGuard(stream);

  const SessionPlan plan = sessionPlanFor(config, strategy, history);
  const LongType resolvedSeed = plan.greedy ? 0 : resolveTokenSampleSeed(config.seed);
  const LongType historyLength = history == nullptr ? 0 : history->lengthOf();
  const uint64_t configuredStops = configuredStopIdCount(config, vocabSize);

  // Recording key: stage plan + the logits row layout the stage modules bake
  // in (dtype, vocab, strides, view offset) + device + the stop-id block size
  // (the params memref shape the kernels bake). The prompt buffer has ONE
  // fixed shape, so the history length is never part of the key.
  const RecordingKey key{deviceId,
                         static_cast<LongType>(row->dataType()),
                         vocabSize,
                         row->stridesOf()[0],
                         row->stridesOf()[1],
                         row->offset(),
                         static_cast<LongType>(graph::vulkanTokenSampleStopIdCapacity(configuredStops)),
                         (plan.greedy ? 1 : 0) | (plan.penalties ? 2 : 0) |
                             (plan.minP ? 4 : 0) | (plan.typicalP ? 8 : 0) |
                             (plan.xtc ? 16 : 0) | (plan.temperature ? 32 : 0) |
                             (plan.topK ? 64 : 0) | (plan.topP ? 128 : 0) |
                             (plan.selectGreedy ? 256 : 0)};

  for (int attempt = 0; attempt < 2; ++attempt) {
    if (handle_ != nullptr && (!hasKey_ || key != key_)) releaseRecording();
    if (plan.penalties) ensurePromptBuffer(deviceId, row->getContext());
    if (handle_ == nullptr) countsLive_ = false;
    const bool seedCounts = plan.penalties && !countsLive_;
    if (seedCounts && historyLength > graph::kVulkanDecodeSamplerHistoryCapacity) {
      std::ostringstream message;
      message << "Vulkan decode sampler history of " << historyLength
              << " ids exceeds the fixed session capacity of "
              << graph::kVulkanDecodeSamplerHistoryCapacity << " ids";
      THROW_EXCEPTION(message.str().c_str());
    }

    packParamWords(config, plan, resolvedSeed, vocabSize, configuredStops, seedCounts,
                   historyLength);
    if (handle_ == nullptr) {
      record(row, plan, words_, stream);
      key_ = key;
      hasKey_ = true;
    }
    if (seedCounts) seedPromptIds(history, historyLength, stream);

    graph::VulkanSegmentRecorder* recorder = handle_->getRecorder();
    NDArray* externalInputs[1] = {row};
    recorder->refreshExternalInputBindings(externalInputs, 1, nullptr, 0);
    if (!recorder->updateRuntimeParamsWords(0, words_.data(), words_.size())) {
      THROW_EXCEPTION("Vulkan decode sampler could not stage its runtime parameters");
    }
    if (!recorder->prepareReplayInputs(stream)) {
      if (attempt == 0 && recorder->needsRecaptureAfterFailedPrepare()) {
        releaseRecording();
        continue;
      }
      const std::string message = "Vulkan decode sampler prepareReplayInputs failed: " +
                                  recorder->lastPrepareReplayInputsFailureReason();
      THROW_EXCEPTION(message.c_str());
    }
    if (!handle_->replay(stream)) {
      const std::string message =
          "Vulkan decode sampler replay failed: " + handle_->lastReplayFailureReason();
      releaseRecording();
      THROW_EXCEPTION(message.c_str());
    }
    recorder->markReplayOutputs();

    const auto* recordBinding = recorder->tokenSamplerScratchBinding(recordIndex_);
    if (recordBinding == nullptr || recordBinding->specialToken == nullptr) {
      THROW_EXCEPTION("Vulkan decode sampler lost its result record buffer");
    }
    LongType record[2] = {0, 0};
    if (!stream->enqueueCopy(record, recordBinding->specialToken, sizeof(record),
                             /*direction=*/2) ||
        !stream->synchronize()) {
      THROW_EXCEPTION("Vulkan decode sampler could not read the sampled token back");
    }

    // Counts after a reseeded step hold {token}: the next history only when
    // the reseed was the step-0 prompt (generatedTokenIds[0, 1)).
    if (plan.penalties && seedCounts) countsLive_ = step == 0;

    const LongType token = record[0];
    // NO-CANDIDATE TERMINAL (token_sample_semantics.h): kGreedy/kSampleSelect
    // write V when every logit of the row is masked. Same terminal error as the
    // CPU/CUDA autoregressive_decode readback check, raised before the decode
    // loop hands the id to any consumer.
    if (token < 0 || token >= vocabSize) {
      std::ostringstream message;
      message << "autoregressive_decode: token_sample returned token " << token << " at step "
              << step << ", outside [0," << vocabSize << "). "
              << (token == vocabSize
                      ? "Every logit in the row is masked (stop suppression or filters left no "
                        "valid candidate); generation cannot continue."
                      : "The Vulkan decode sampler produced an invalid token id.");
      THROW_EXCEPTION(message.str().c_str());
    }
    if (result != nullptr) {
      result->selectedToken = token;
      result->selectedBatch = 0;
      result->selectedWindow = 0;
      result->acceptedCount = 1;
      result->parentBeam = 0;
      result->score = 0.0;
    }
    return token;
  }
  THROW_EXCEPTION("Vulkan decode sampler could not re-record after a stale binding");
  return -1;
}

}  // namespace

std::unique_ptr<DecodeTokenSampler> createDecodeTokenSampler(
    LaunchContext* context, const graph::GraphCompilationPolicy& compilationPolicy) {
  return std::make_unique<VulkanDecodeTokenSampler>(context, compilationPolicy);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

// JavaCPP transport only: all stages still use the production sampler/recorder.
namespace {

// vulkanDecodeTokenSamplerStep's `values` ABI: temperature, topP, minP,
// repPenalty, freqPenalty, presPenalty, typicalP, xtcProbability,
// xtcThreshold, lengthPenalty. The caller passes the array length and any
// other length is rejected before a single value is read.
constexpr int kVulkanSamplerTransportValueCount = 10;

// Each entry resolves its LaunchContext INSIDE its try. When resolving the
// context is itself what failed there is no error reference to publish to:
// the failure is reported on stderr and the entry still returns its failure
// value, which the Java caller turns into an exception.
void publishTransportError(sd::LaunchContext* context, const char* what) {
  if (context != nullptr) {
    context->errorReference()->setErrorCode(1);
    context->errorReference()->setErrorMessage(what);
    return;
  }
  sd_printf("Vulkan sampler transport failed before a LaunchContext was available: %s\n", what);
}

}  // namespace

// The capabilities the generated sampler SPIR-V depends on. The API version is
// the VulkanSpirvDiskCache band (normalizeApiVersion) the artifact keys and
// .meta use, so a driver patch/minor update inside a band never changes the
// key while a band change (different SPIR-V target) does.
const char* vulkanTokenSamplerTargetKey(int deviceId) {
  static thread_local std::string key;
  auto* device = sd::graph::VulkanDeviceContext::getContext(deviceId);
  if (device == nullptr || device->isLost()) { key.clear(); return key.c_str(); }
  const auto& caps = device->caps();
  std::ostringstream out;
  out << sd::graph::VulkanSpirvDiskCache::normalizeApiVersion(caps.apiVersion) << ':'
      << caps.fp16 << ':' << caps.storage16 << ':'
      << caps.fp64 << ':' << caps.int64 << ':' << caps.int8 << ':' << caps.int16 << ':'
      << caps.bufferDeviceAddress << ':' << caps.maxComputeWorkGroupInvocations << ':'
      << caps.maxComputeWorkGroupSizeX << ':' << caps.maxComputeSharedMemorySize << ':'
      << caps.maxStorageBufferRange << ':' << caps.maxPerStageDescriptorStorageBuffers << ':'
      << caps.maxDescriptorSetStorageBuffers;
  key = out.str();
  return key.c_str();
}

sd::Pointer vulkanCreateDecodeTokenSampler(const char* directory, bool compilationAllowed) {
  sd::LaunchContext* context = nullptr;
  try {
    context = sd::LaunchContext::defaultContext();
    context->errorReference()->setErrorCode(0);
    if (directory == nullptr || *directory == '\0')
      THROW_EXCEPTION("Vulkan sampler bundle directory must be explicit");
    return sd::ops::helpers::createDecodeTokenSampler(
        context, {compilationAllowed, directory, compilationAllowed ? directory : ""}).release();
  } catch (const std::exception& error) {
    publishTransportError(context, error.what());
    return nullptr;
  }
}

void vulkanDeleteDecodeTokenSampler(sd::Pointer sampler) {
  delete static_cast<sd::ops::helpers::DecodeTokenSampler*>(sampler);
}

sd::LongType vulkanDecodeTokenSamplerStep(
    sd::Pointer sampler, OpaqueNDArray logits, sd::Pointer history,
    const double* values, int valueCount, const sd::LongType* integers, int integerCount,
    sd::LongType step) {
  sd::LaunchContext* context = nullptr;
  try {
    context = sd::LaunchContext::defaultContext();
    context->errorReference()->setErrorCode(0);
    if (sampler == nullptr || logits == nullptr || values == nullptr || integers == nullptr ||
        integerCount < 6 || integers[5] < 0 || integers[5] != integerCount - 6 || step < 0)
      THROW_EXCEPTION("Vulkan sampler session received invalid transport arguments");
    if (valueCount != kVulkanSamplerTransportValueCount) {
      std::ostringstream message;
      message << "Vulkan sampler session expects exactly " << kVulkanSamplerTransportValueCount
              << " double values (temperature, topP, minP, repPenalty, freqPenalty, "
                 "presPenalty, typicalP, xtcProbability, xtcThreshold, lengthPenalty), got "
              << valueCount;
      THROW_EXCEPTION(message.str().c_str());
    }
    for (int i : {0, 1, 3, 4}) {
      if (integers[i] < 0 || integers[i] > std::numeric_limits<int>::max())
        THROW_EXCEPTION("Vulkan sampler session integer argument is outside its int ABI");
    }
    sd::ops::helpers::TokenSampleConfig config;
    config.strategy = static_cast<int>(integers[0]);
    config.topK = static_cast<int>(integers[1]);
    config.seed = integers[2];
    config.minNewTokens = static_cast<int>(integers[3]);
    config.generatedTokenOffset = static_cast<int>(integers[4]);
    config.temperature = values[0]; config.topP = values[1]; config.minP = values[2];
    config.repPenalty = values[3]; config.freqPenalty = values[4]; config.presPenalty = values[5];
    config.typicalP = values[6]; config.xtcProbability = values[7]; config.xtcThreshold = values[8];
    config.lengthPenalty = values[9];
    // vulkanCreateDecodeTokenSampler only ever hands out this backend's
    // session, whose transport scratch holds the int stop ids across steps
    // (no per-step allocation once it has reached the decode's stop count).
    auto* session = static_cast<sd::ops::helpers::VulkanDecodeTokenSampler*>(
        static_cast<sd::ops::helpers::DecodeTokenSampler*>(sampler));
    std::vector<int>& stops = session->transportStopIds();
    stops.clear();
    for (int i = 6; i < integerCount; ++i)
      stops.push_back(integers[i] < 0 || integers[i] > std::numeric_limits<int>::max()
                          ? -1 : static_cast<int>(integers[i]));
    config.stopTokenIds = stops.empty() ? nullptr : stops.data();
    config.stopTokenCount = static_cast<int>(stops.size());
    sd::ops::helpers::TokenSampleResult result;
    // CUDA parity: the parameter upload, prompt seed, replay and the 16-byte
    // readback join ONE queue submission, flushed by the readback's single
    // wait inside sample(); the scope closes after it with nothing pending.
    sd::ops::helpers::DecodeSubmissionScope submissionScope(context);
    return session->sample(logits, static_cast<sd::NDArray*>(history), config, step, &result);
  } catch (const std::exception& error) {
    publishTransportError(context, error.what());
    return -2;
  }
}

bool vulkanExecuteTokenSamplerStage(
    int stage, OpaqueNDArray logits, sd::Pointer historyPointer, sd::Pointer maskPointer,
    OpaqueNDArray output, const double* tArgs, int numTArgs,
    const sd::LongType* iArgs, int numIArgs, const char* directory, bool compilationAllowed) {
  sd::LaunchContext* context = nullptr;
  try {
    context = sd::LaunchContext::defaultContext();
    context->errorReference()->setErrorCode(0);
    // Optional operands travel as raw pointers (null = absent): JavaCPP
    // passes OpaqueNDArray by value and cannot express null for it.
    auto* history = static_cast<sd::NDArray*>(historyPointer);
    auto* mask = static_cast<sd::NDArray*>(maskPointer);
    if (directory == nullptr || *directory == '\0' || logits == nullptr || output == nullptr ||
        numTArgs < 0 || numIArgs < 0 || (numTArgs > 0 && tArgs == nullptr) ||
        (numIArgs > 0 && iArgs == nullptr) || stage < 0 || stage > 3)
      THROW_EXCEPTION("Vulkan sampler stage received invalid transport arguments");
    std::vector<double> floats;
    std::vector<sd::LongType> integers;
    if (numTArgs > 0) floats.assign(tArgs, tArgs + numTArgs);
    if (numIArgs > 0) integers.assign(iArgs, iArgs + numIArgs);
    std::vector<sd::NDArray*> inputs{logits};
    if (stage == 1) {
      if (history == nullptr) THROW_EXCEPTION("Vulkan penalty stage requires history");
      inputs.push_back(history);
    }
    if (mask != nullptr) inputs.push_back(mask);
    const sd::graph::GraphCompilationPolicy policy{
        compilationAllowed, directory, compilationAllowed ? directory : ""};
    using namespace sd::ops;
    switch (stage) {
      case 0: helpers::dispatchEager<token_sample>(context, inputs, {output}, integers, floats, policy); break;
      case 1: helpers::dispatchEager<sampling_penalties>(context, inputs, {output}, integers, floats, policy); break;
      case 2: helpers::dispatchEager<typical_p_filter>(context, inputs, {output}, integers, floats, policy); break;
      case 3: helpers::dispatchEager<xtc_filter>(context, inputs, {output}, integers, floats, policy); break;
    }
    return true;
  } catch (const std::exception& error) {
    publishTransportError(context, error.what());
    return false;
  }
}

#endif  // SD_VULKAN && HAVE_VULKAN
