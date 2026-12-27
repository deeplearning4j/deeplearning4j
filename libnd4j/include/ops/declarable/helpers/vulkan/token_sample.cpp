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
//    dispatches the descriptor-hash ops (sampling_penalties, typical_p_filter,
//    xtc_filter, token_sample) through VulkanEagerExecutor, which records the
//    central dispatcher's program for each op on Vulkan's lane tables.
//    Chained filters ping-pong between two cached device scratch buffers;
//    nothing here synchronizes the stream or reads a logits row back to the
//    host. tokenSamplePolicy never writes the caller's logits: stop-token
//    suppression travels as the optional decode-policy IArg tail
//    [minNewTokens, generatedOffset, stopCount, stopIds...] on the FIRST op of
//    the chain and is applied on device inside that op's program, for every
//    float storage dtype the backend admits.
//    The in-place exports (applyLogitPenalties, applyMinPFilter,
//    applyTypicalPFilter, applyXtcFilter) accept rank 1/2/3 logits with any
//    sequence length and write back only the filtered rows (the last
//    position of [B, S, V]); suppressStopTokens needs no sampler op at all --
//    it is one stream-ordered multi-region copy of a cached device sentinel
//    element into the rows x stop-id targets (CUDA suppressStopTokensKernel).
//    Any number of stop ids is supported everywhere.
//
// 2. VulkanDecodeTokenSampler (decode_token_step.h's DecodeTokenSampler): the
//    autoregressive_decode session. Each step runs tokenSamplePolicy's chain
//    over a fixed-capacity session history buffer and reads the sampled id
//    back.
//
// Argument layout (must match the generic CUSTOM_OP_IMPL T_ARG/INT_ARG reads
// in generic/nn/token_sample.cpp and generic/nn/sampling_penalties.cpp):
//   sampling_penalties : tArgs = [repPenalty, freqPenalty, presPenalty, minP]
//   typical_p_filter   : tArgs = [typicalP]
//   xtc_filter         : tArgs = [xtcProbability, xtcThreshold], iArgs = [seed]
//   token_sample       : tArgs = [temperature, topP], iArgs = [topK, seed]
// each optionally followed by the decode-policy IArg tail above.
//
// Seed handling: every entry point here is a helper without a generator, so
// it resolves its seed with resolveTokenSampleSeed() (idempotent by
// token_sample_semantics.h's contract) and passes the positive result as an
// IArg. An op call with a seed <= 0 instead takes its root from the op
// context's generator, the dispatch's RUNTIME_STATE operand (ADR 0126).

#include <config.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <array/DataTypeUtils.h>
#include <array/NDArrayFactory.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <execution/vulkan/VulkanLaunchContext.h>
#include <graph/Context.h>
#include <graph/kernelspec/TokenSamplerContract.h>
#include <graph/DspDeviceDispatch.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanEagerExecutor.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <graph/vulkan/VulkanPipelineCache.h>
#include <graph/vulkan/VulkanReplayHandle.h>
#include <graph/vulkan/VulkanSpirvDiskCache.h>
#include <legacy/vulkan/NativeOpsVulkan.h>
#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/decode_token_step.h>
#include <ops/declarable/helpers/sampling_penalties.h>
#include <ops/declarable/helpers/token_sample.h>
#include <ops/declarable/helpers/token_sample_semantics.h>

#include <algorithm>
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
// contract is to modify their `logits` argument in place; the sampler ops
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
// caller's logits shape/dtype/device changes. The sampler ops are declared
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
// Generic eager dispatch for the four descriptor-hash sampler ops. Mirrors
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
  // Every sampler operand -- the logits row or a stage's scratch, the session's
  // history-id buffer, the mask -- is runtime data. Without this loan the eager
  // executor binds its standalone SOURCE_CONSTANT default and the operand VALUES
  // enter the carrier text, so the pipeline/SPIR-V identity (and a bundle's
  // artifact key) would change with every logits vector: a precompiled-only
  // session would miss on any input but the one it was generated with, and a
  // JIT session would lower a new module per step. The loan outlives the
  // execute call below; opContext is local, so nothing needs restoring.
  const std::vector<int8_t> runtimeSources(inputs.size(), static_cast<int8_t>(graph::SOURCE_PLACEHOLDER));
  opContext.setInputSourceTypes(runtimeSources.empty() ? nullptr : runtimeSources.data(),
                                static_cast<int>(runtimeSources.size()));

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
// shape cpu/token_sample.cpp accepts reaches the ops as [rows, vocab]: rank 1
// [V] -> [1, V]; rank 3 [B, S, V] -> [B, V] of the LAST sequence position (the
// CPU's logitsRowOffset = (S - 1) * stride(1)). Both are strided views of the
// caller's buffer -- the recorded kernel binds strides and the view offset,
// so no copy is made.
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
// Any number of ids, like CUDA: they travel in the first op's decode-policy
// IArg tail (stopPolicyTail below). The device applies the mask (CUDA's -infOrMax<T>:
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
// stopIds...] (token_sample.h's parseTokenSamplePolicyTail) for the
// FIRST op of a tokenSamplePolicy chain; empty when no stop id is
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
// CPU/CUDA helpers): the sampler op writes a cached scratch buffer and a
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

/**
 * VulkanDecodeTokenSampler -- the autoregressive_decode session.
 *
 * Every step runs tokenSamplePolicy's own eager chain (the central dispatcher
 * through VulkanEagerExecutor, the same stage gates, seed rule and stop-token
 * tail) and reads the sampled id back: the one host sync of the step.
 *
 * The penalty history rides in ONE session-owned fixed-capacity
 * [1, kernelspec::kDecodeSamplerHistoryCapacity] INT64 buffer: the history
 * ids fill its prefix and every other entry holds -1, an id the penalty
 * count ignores (sampling_penalties counts only ids in [0, V)). The ids
 * operand therefore has one shape for the whole session, so the recorded
 * kernels -- and the precompiled bundle -- never depend on the history length.
 */
class VulkanDecodeTokenSampler final : public DecodeTokenSampler {
 public:
  VulkanDecodeTokenSampler(LaunchContext* context,
                           const graph::GraphCompilationPolicy& compilationPolicy)
      : context_(context), compilationPolicy_(compilationPolicy) {}

  ~VulkanDecodeTokenSampler() override {
    releaseCachedGreedy();
    releaseCachedSampled();
    releaseRowViews();
    delete promptIds_;
    delete token_;
  }

  LongType sample(NDArray* logits, NDArray* history, const TokenSampleConfig& config,
                  LongType step, TokenSampleResult* result) override;

  // The penalty counts are recounted from the session buffer on every step,
  // which sample() reseeds from that step's history: no device state outlives
  // a step, so a history that bypassed sample() needs no reseed marker.
  void invalidateHistory() override {}

  // JNI transport scratch (vulkanDecodeTokenSamplerStep): the int stop-id
  // list handed to TokenSampleConfig, reused across steps so the transport
  // allocates nothing once it has reached the decode's stop-id count.
  std::vector<int>& transportStopIds() { return transportStopIds_; }

 private:
  static constexpr uint32_t kGreedyBlockThreads = 256;
  static constexpr uint32_t kGreedyMaxGroups = 256;

  void releaseCachedGreedy() {
    if (greedyHandle_ != nullptr) {
      greedyHandle_->waitForReplayIdle();
    }
    if (greedyDescPool_ != VK_NULL_HANDLE && greedyDevice_ != VK_NULL_HANDLE) {
      vkDestroyDescriptorPool(greedyDevice_, greedyDescPool_, nullptr);
    }
    greedyDescPool_ = VK_NULL_HANDLE;
    greedyDevice_ = VK_NULL_HANDLE;
    delete greedyHandle_;
    greedyHandle_ = nullptr;
    delete greedyPartialVal_;
    greedyPartialVal_ = nullptr;
    delete greedyPartialIdx_;
    greedyPartialIdx_ = nullptr;
    greedyDeviceId_ = -1;
    greedyDtype_ = DataType::UNKNOWN;
    greedyVocabSize_ = 0;
    greedyLogitsBuf_ = VK_NULL_HANDLE;
    greedyLogitsOffset_ = 0;
    greedyTokenBuf_ = VK_NULL_HANDLE;
  }

  static std::string buildGreedyStage1Mlir(DataType dtype, LongType vocabSize, uint32_t numGroups) {
    const bool isF16 = dtype == DataType::HALF;
    const bool isF64 = dtype == DataType::DOUBLE;
    const char* inTy = isF16 ? "f16" : (isF64 ? "f64" : "f32");
    const char* accTy = isF64 ? "f64" : "f32";
    const int64_t totalStride = static_cast<int64_t>(numGroups) * kGreedyBlockThreads;
    std::ostringstream os;
    os << "module {\n"
       << "  func.func @main(%logits: memref<" << vocabSize << "x" << inTy << ">, "
       << "%outVal: memref<" << numGroups << "x" << accTy << ">, "
       << "%outIdx: memref<" << numGroups << "xi64>) {\n"
       << "    %c1 = arith.constant 1 : index\n"
       << "    %gx = arith.constant " << numGroups << " : index\n"
       << "    %lx = arith.constant " << kGreedyBlockThreads << " : index\n"
       << "    gpu.launch blocks(%bx, %by, %bz) in (%g0 = %gx, %g1 = %c1, %g2 = %c1)\n"
       << "               threads(%tx, %ty, %tz) in (%l0 = %lx, %l1 = %c1, %l2 = %c1) function(@main) {\n"
       << "      %sVal = memref.alloc() : memref<" << kGreedyBlockThreads << "x" << accTy << ", 3>\n"
       << "      %sIdx = memref.alloc() : memref<" << kGreedyBlockThreads << "xi64, 3>\n"
       << "      %vocabIdx = arith.constant " << vocabSize << " : index\n"
       << "      %vocabI64 = arith.constant " << vocabSize << " : i64\n"
       << "      %stride = arith.constant " << totalStride << " : index\n"
       << "      %blockSz = arith.constant " << kGreedyBlockThreads << " : index\n";
    if (isF16) {
      os << "      %sentinel = arith.constant -65504.0 : f32\n";
    } else {
      os << "      %negOne = arith.constant -1.0 : " << accTy << "\n"
         << "      %zeroF = arith.constant 0.0 : " << accTy << "\n"
         << "      %sentinel = arith.divf %negOne, %zeroF : " << accTy << "\n";
    }
    os << "      %blkOff = arith.muli %bx, %blockSz : index\n"
       << "      %start = arith.addi %blkOff, %tx : index\n"
       << "      %res:2 = scf.for %i = %start to %vocabIdx step %stride "
       << "iter_args(%bVal = %sentinel, %bIdx = %vocabI64) -> (" << accTy << ", i64) {\n";
    if (isF16) {
      os << "        %raw = memref.load %logits[%i] : memref<" << vocabSize << "x" << inTy << ">\n"
         << "        %v = arith.extf %raw : f16 to f32\n";
    } else {
      os << "        %v = memref.load %logits[%i] : memref<" << vocabSize << "x" << inTy << ">\n";
    }
    os << "        %i64 = arith.index_cast %i : index to i64\n"
       << "        %unmasked = arith.cmpf ogt, %v, %sentinel : " << accTy << "\n"
       << "        %noBest = arith.cmpi sge, %bIdx, %vocabI64 : i64\n"
       << "        %gt = arith.cmpf ogt, %v, %bVal : " << accTy << "\n"
       << "        %eq = arith.cmpf oeq, %v, %bVal : " << accTy << "\n"
       << "        %ltIdx = arith.cmpi slt, %i64, %bIdx : i64\n"
       << "        %tieWin = arith.andi %eq, %ltIdx : i1\n"
       << "        %cmpWin = arith.ori %gt, %tieWin : i1\n"
       << "        %better = arith.ori %noBest, %cmpWin : i1\n"
       << "        %take = arith.andi %unmasked, %better : i1\n"
       << "        %nVal = arith.select %take, %v, %bVal : " << accTy << "\n"
       << "        %nIdx = arith.select %take, %i64, %bIdx : i64\n"
       << "        scf.yield %nVal, %nIdx : " << accTy << ", i64\n"
       << "      }\n"
       << "      memref.store %res#0, %sVal[%tx] : memref<" << kGreedyBlockThreads << "x" << accTy << ", 3>\n"
       << "      memref.store %res#1, %sIdx[%tx] : memref<" << kGreedyBlockThreads << "xi64, 3>\n"
       << "      gpu.barrier\n";
    for (uint32_t step = kGreedyBlockThreads / 2; step >= 1; step >>= 1) {
      os << "      %st" << step << " = arith.constant " << step << " : index\n"
         << "      %act" << step << " = arith.cmpi ult, %tx, %st" << step << " : index\n"
         << "      scf.if %act" << step << " {\n"
         << "        %peer" << step << " = arith.addi %tx, %st" << step << " : index\n"
         << "        %aV = memref.load %sVal[%tx] : memref<" << kGreedyBlockThreads << "x" << accTy << ", 3>\n"
         << "        %aI = memref.load %sIdx[%tx] : memref<" << kGreedyBlockThreads << "xi64, 3>\n"
         << "        %bV = memref.load %sVal[%peer" << step << "] : memref<" << kGreedyBlockThreads << "x" << accTy << ", 3>\n"
         << "        %bI = memref.load %sIdx[%peer" << step << "] : memref<" << kGreedyBlockThreads << "xi64, 3>\n"
         << "        %bValid = arith.cmpi slt, %bI, %vocabI64 : i64\n"
         << "        %aInvalid = arith.cmpi sge, %aI, %vocabI64 : i64\n"
         << "        %gt2 = arith.cmpf ogt, %bV, %aV : " << accTy << "\n"
         << "        %eq2 = arith.cmpf oeq, %bV, %aV : " << accTy << "\n"
         << "        %lt2 = arith.cmpi slt, %bI, %aI : i64\n"
         << "        %tie2 = arith.andi %eq2, %lt2 : i1\n"
         << "        %cmp2 = arith.ori %gt2, %tie2 : i1\n"
         << "        %bet2 = arith.ori %aInvalid, %cmp2 : i1\n"
         << "        %tk2 = arith.andi %bValid, %bet2 : i1\n"
         << "        %mV = arith.select %tk2, %bV, %aV : " << accTy << "\n"
         << "        %mI = arith.select %tk2, %bI, %aI : i64\n"
         << "        memref.store %mV, %sVal[%tx] : memref<" << kGreedyBlockThreads << "x" << accTy << ", 3>\n"
         << "        memref.store %mI, %sIdx[%tx] : memref<" << kGreedyBlockThreads << "xi64, 3>\n"
         << "      }\n"
         << "      gpu.barrier\n";
    }
    os << "      %c0 = arith.constant 0 : index\n"
       << "      %is0 = arith.cmpi eq, %tx, %c0 : index\n"
       << "      scf.if %is0 {\n"
       << "        %fV = memref.load %sVal[%c0] : memref<" << kGreedyBlockThreads << "x" << accTy << ", 3>\n"
       << "        %fI = memref.load %sIdx[%c0] : memref<" << kGreedyBlockThreads << "xi64, 3>\n"
       << "        memref.store %fV, %outVal[%bx] : memref<" << numGroups << "x" << accTy << ">\n"
       << "        memref.store %fI, %outIdx[%bx] : memref<" << numGroups << "xi64>\n"
       << "      }\n"
       << "      gpu.terminator\n"
       << "    }\n"
       << "    return\n"
       << "  }\n"
       << "}\n";
    return os.str();
  }

  static std::string buildGreedyStage2Mlir(DataType dtype, LongType vocabSize, uint32_t numGroups) {
    const bool isF16 = dtype == DataType::HALF;
    const bool isF64 = dtype == DataType::DOUBLE;
    const char* accTy = isF64 ? "f64" : "f32";
    std::ostringstream os;
    os << "module {\n"
       << "  func.func @main(%inVal: memref<" << numGroups << "x" << accTy << ">, "
       << "%inIdx: memref<" << numGroups << "xi64>, "
       << "%outTok: memref<1xi64>) {\n"
       << "    %c1 = arith.constant 1 : index\n"
       << "    %lx = arith.constant " << kGreedyBlockThreads << " : index\n"
       << "    gpu.launch blocks(%bx, %by, %bz) in (%g0 = %c1, %g1 = %c1, %g2 = %c1)\n"
       << "               threads(%tx, %ty, %tz) in (%l0 = %lx, %l1 = %c1, %l2 = %c1) function(@main) {\n"
       << "      %sVal = memref.alloc() : memref<" << kGreedyBlockThreads << "x" << accTy << ", 3>\n"
       << "      %sIdx = memref.alloc() : memref<" << kGreedyBlockThreads << "xi64, 3>\n"
       << "      %nGrp = arith.constant " << numGroups << " : index\n"
       << "      %vocabI64 = arith.constant " << vocabSize << " : i64\n";
    if (isF16) {
      os << "      %sentinel = arith.constant -65504.0 : f32\n";
    } else {
      os << "      %negOne = arith.constant -1.0 : " << accTy << "\n"
         << "      %zeroF = arith.constant 0.0 : " << accTy << "\n"
         << "      %sentinel = arith.divf %negOne, %zeroF : " << accTy << "\n";
    }
    os << "      %inRng = arith.cmpi ult, %tx, %nGrp : index\n"
       << "      %init:2 = scf.if %inRng -> (" << accTy << ", i64) {\n"
       << "        %v0 = memref.load %inVal[%tx] : memref<" << numGroups << "x" << accTy << ">\n"
       << "        %i0 = memref.load %inIdx[%tx] : memref<" << numGroups << "xi64>\n"
       << "        scf.yield %v0, %i0 : " << accTy << ", i64\n"
       << "      } else {\n"
       << "        scf.yield %sentinel, %vocabI64 : " << accTy << ", i64\n"
       << "      }\n"
       << "      memref.store %init#0, %sVal[%tx] : memref<" << kGreedyBlockThreads << "x" << accTy << ", 3>\n"
       << "      memref.store %init#1, %sIdx[%tx] : memref<" << kGreedyBlockThreads << "xi64, 3>\n"
       << "      gpu.barrier\n";
    for (uint32_t step = kGreedyBlockThreads / 2; step >= 1; step >>= 1) {
      os << "      %st" << step << " = arith.constant " << step << " : index\n"
         << "      %act" << step << " = arith.cmpi ult, %tx, %st" << step << " : index\n"
         << "      scf.if %act" << step << " {\n"
         << "        %peer" << step << " = arith.addi %tx, %st" << step << " : index\n"
         << "        %aV = memref.load %sVal[%tx] : memref<" << kGreedyBlockThreads << "x" << accTy << ", 3>\n"
         << "        %aI = memref.load %sIdx[%tx] : memref<" << kGreedyBlockThreads << "xi64, 3>\n"
         << "        %bV = memref.load %sVal[%peer" << step << "] : memref<" << kGreedyBlockThreads << "x" << accTy << ", 3>\n"
         << "        %bI = memref.load %sIdx[%peer" << step << "] : memref<" << kGreedyBlockThreads << "xi64, 3>\n"
         << "        %bValid = arith.cmpi slt, %bI, %vocabI64 : i64\n"
         << "        %aInvalid = arith.cmpi sge, %aI, %vocabI64 : i64\n"
         << "        %gt2 = arith.cmpf ogt, %bV, %aV : " << accTy << "\n"
         << "        %eq2 = arith.cmpf oeq, %bV, %aV : " << accTy << "\n"
         << "        %lt2 = arith.cmpi slt, %bI, %aI : i64\n"
         << "        %tie2 = arith.andi %eq2, %lt2 : i1\n"
         << "        %cmp2 = arith.ori %gt2, %tie2 : i1\n"
         << "        %bet2 = arith.ori %aInvalid, %cmp2 : i1\n"
         << "        %tk2 = arith.andi %bValid, %bet2 : i1\n"
         << "        %mV = arith.select %tk2, %bV, %aV : " << accTy << "\n"
         << "        %mI = arith.select %tk2, %bI, %aI : i64\n"
         << "        memref.store %mV, %sVal[%tx] : memref<" << kGreedyBlockThreads << "x" << accTy << ", 3>\n"
         << "        memref.store %mI, %sIdx[%tx] : memref<" << kGreedyBlockThreads << "xi64, 3>\n"
         << "      }\n"
         << "      gpu.barrier\n";
    }
    os << "      %c0 = arith.constant 0 : index\n"
       << "      %is0 = arith.cmpi eq, %tx, %c0 : index\n"
       << "      scf.if %is0 {\n"
       << "        %fI = memref.load %sIdx[%c0] : memref<" << kGreedyBlockThreads << "xi64, 3>\n"
       << "        memref.store %fI, %outTok[%c0] : memref<1xi64>\n"
       << "      }\n"
       << "      gpu.terminator\n"
       << "    }\n"
       << "    return\n"
       << "  }\n"
       << "}\n";
    return os.str();
  }

  bool tryReplayCachedGreedy(NDArray* row, NDArray* token, int deviceId,
                             graph::VulkanExecutionStream* stream,
                             const TokenSampleConfig& config,
                             TokenSampleResult* result) {
    // Only accelerate pure scalar GREEDY with live JIT enabled, descriptor addressing
    // (not physical buffer-device-address mode or explicit artifact-bundle emission),
    // zero offset, unit-stride [1, V] logits and no active stop-token suppression.
    if (!compilationPolicy_.runtimeCompilationAllowed) return false;
    if (graph::VulkanSegmentRecorder::bufferAddressPreference()) return false;
    if (!compilationPolicy_.artifactOutputDirectory.empty()) return false;
    if (greedyCompileFailed_ && greedyFailedDeviceId_ == deviceId &&
        greedyFailedDtype_ == row->dataType() && greedyFailedVocabSize_ == row->sizeAt(1)) {
      return false;
    }
    const bool scalar = config.batchMax == 1 && config.windowMax == 1 &&
                        config.activeBatch == 1 && config.activeWindow == 1;
    if (!scalar) return false;
    if (row == nullptr || token == nullptr || row->rankOf() != 2 || row->sizeAt(0) != 1 ||
        row->offset() < 0 || token->offset() != 0 || token->dataType() != DataType::INT64) {
      return false;
    }
    const LongType vocabSize = row->sizeAt(1);
    if (vocabSize <= 0 || (vocabSize > 1 && row->stridesOf()[1] != 1)) return false;
    const DataType dtype = row->dataType();
    if (dtype != DataType::FLOAT32 && dtype != DataType::HALF && dtype != DataType::DOUBLE) {
      return false;
    }
    if (!stopPolicyTail(config, vocabSize).empty()) return false;

    auto* devCtx = graph::VulkanDeviceContext::getContext(deviceId);
    if (devCtx == nullptr || devCtx->isLost()) return false;
    const auto& caps = devCtx->caps();
    if (!caps.int64 || caps.maxComputeWorkGroupInvocations < kGreedyBlockThreads ||
        caps.maxComputeSharedMemorySize < kGreedyBlockThreads * 16) {
      return false;
    }
    if (dtype == DataType::HALF && (!caps.fp16 || !caps.storage16)) return false;
    if (dtype == DataType::DOUBLE && !caps.fp64) return false;

    NDArray::prepareSpecialUse({token}, {row});
    auto& pool = graph::VulkanMemoryPool::getInstance();
    graph::VulkanAllocRecord logitsRec;
    graph::VulkanAllocRecord tokenRec;
    VkDeviceSize logitsInterior = 0;
    if (!pool.resolveRecord(sd::graph::dspBuffer(row), logitsRec, logitsInterior) ||
        !pool.queryRecord(sd::graph::dspBuffer(token), tokenRec) ||
        logitsRec.buffer == VK_NULL_HANDLE || tokenRec.buffer == VK_NULL_HANDLE) {
      return false;
    }
    const VkDeviceSize elemBytes = static_cast<VkDeviceSize>(DataTypeUtils::sizeOfElement(dtype));
    const VkDeviceSize rowByteOffset = static_cast<VkDeviceSize>(row->offset()) * elemBytes;
    const VkDeviceSize totalLogitsOffset = logitsInterior + rowByteOffset;
    const VkDeviceSize rowByteSpan = static_cast<VkDeviceSize>(vocabSize) * elemBytes;
    const VkDeviceSize minAlign =
        caps.minStorageBufferOffsetAlignment > 0u
            ? std::max<VkDeviceSize>(4u, caps.minStorageBufferOffsetAlignment)
            : 256u;
    if ((totalLogitsOffset % minAlign) != 0) return false;
    const VkDeviceSize logitsBufTotal =
        logitsRec.bufferSize > 0 ? logitsRec.bufferSize
                                 : ((logitsRec.logicalSize + 3u) & ~static_cast<VkDeviceSize>(3u));
    if (totalLogitsOffset > logitsBufTotal || rowByteSpan > logitsBufTotal - totalLogitsOffset) {
      return false;
    }
    const VkDeviceSize alignedRowSpan = (rowByteSpan + 3u) & ~static_cast<VkDeviceSize>(3u);
    const VkDeviceSize logitsRange = std::min(logitsBufTotal - totalLogitsOffset, alignedRowSpan);
    if (caps.maxStorageBufferRange != 0 &&
        (logitsRange > caps.maxStorageBufferRange ||
         tokenRec.bufferSize > caps.maxStorageBufferRange)) {
      return false;
    }

    const bool cacheHit = greedyHandle_ != nullptr && greedyDeviceId_ == deviceId &&
                          greedyDtype_ == dtype && greedyVocabSize_ == vocabSize &&
                          greedyLogitsBuf_ == logitsRec.buffer &&
                          greedyLogitsOffset_ == totalLogitsOffset &&
                          greedyTokenBuf_ == tokenRec.buffer;

    if (!cacheHit) {
      const DataType accDtype = dtype == DataType::DOUBLE ? DataType::DOUBLE : DataType::FLOAT32;
      const uint32_t numGroups = static_cast<uint32_t>(
          std::min<LongType>(kGreedyMaxGroups, (vocabSize + kGreedyBlockThreads - 1) / kGreedyBlockThreads));
      const bool needPartialRealloc = greedyPartialVal_ == nullptr || greedyPartialIdx_ == nullptr ||
                                      greedyDeviceId_ != deviceId || greedyDtype_ != dtype;
      if (greedyHandle_ != nullptr) {
        greedyHandle_->waitForReplayIdle();
      }
      if (greedyDescPool_ != VK_NULL_HANDLE && greedyDevice_ != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(greedyDevice_, greedyDescPool_, nullptr);
        greedyDescPool_ = VK_NULL_HANDLE;
      }
      if (needPartialRealloc) {
        delete greedyPartialVal_;
        greedyPartialVal_ = nullptr;
        delete greedyPartialIdx_;
        greedyPartialIdx_ = nullptr;
        greedyPartialVal_ = NDArrayFactory::create(
            'c', std::vector<LongType>{kGreedyMaxGroups}, accDtype, row->getContext());
        greedyPartialIdx_ = NDArrayFactory::create(
            'c', std::vector<LongType>{kGreedyMaxGroups}, DataType::INT64, row->getContext());
      }
      NDArray::prepareSpecialUse({greedyPartialVal_, greedyPartialIdx_}, {});
      graph::VulkanAllocRecord partValRec;
      graph::VulkanAllocRecord partIdxRec;
      if (!pool.queryRecord(sd::graph::dspBuffer(greedyPartialVal_), partValRec) ||
          !pool.queryRecord(sd::graph::dspBuffer(greedyPartialIdx_), partIdxRec) ||
          partValRec.buffer == VK_NULL_HANDLE || partIdxRec.buffer == VK_NULL_HANDLE) {
        releaseCachedGreedy();
        return false;
      }

      if (greedyHandle_ == nullptr || greedyDeviceId_ != deviceId) {
        delete greedyHandle_;
        greedyHandle_ = new graph::VulkanReplayHandle(deviceId);
      }
      if (!greedyHandle_->beginCapture(stream)) {
        releaseCachedGreedy();
        return false;
      }

      const std::string mlir1 = buildGreedyStage1Mlir(dtype, vocabSize, numGroups);
      const std::string mlir2 = buildGreedyStage2Mlir(dtype, vocabSize, numGroups);
      graph::VulkanResolvedPipeline p1;
      graph::VulkanResolvedPipeline p2;
      if (!greedyHandle_->acquirePipeline("token_sample_greedy_stage1", mlir1, compilationPolicy_, 0, p1) ||
          !greedyHandle_->acquirePipeline("token_sample_greedy_stage2", mlir2, compilationPolicy_, 0, p2) ||
          p1.bufferAddresses || p2.bufferAddresses ||
          p1.descriptorBindings.size() != 3 || p2.descriptorBindings.size() != 3) {
        greedyHandle_->endCapture(stream);
        releaseCachedGreedy();
        greedyCompileFailed_ = true;
        greedyFailedDeviceId_ = deviceId;
        greedyFailedDtype_ = dtype;
        greedyFailedVocabSize_ = vocabSize;
        return false;
      }

      VkDevice dev = greedyHandle_->getDevice();
      VkDescriptorPoolSize poolSize = {};
      poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      poolSize.descriptorCount = 6;
      VkDescriptorPoolCreateInfo poolInfo = {};
      poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
      poolInfo.maxSets = 2;
      poolInfo.poolSizeCount = 1;
      poolInfo.pPoolSizes = &poolSize;
      if (vkCreateDescriptorPool(dev, &poolInfo, nullptr, &greedyDescPool_) != VK_SUCCESS) {
        greedyHandle_->endCapture(stream);
        releaseCachedGreedy();
        return false;
      }
      greedyDevice_ = dev;

      VkDescriptorSetLayout layouts[2] = {p1.descSetLayout, p2.descSetLayout};
      VkDescriptorSetAllocateInfo dsAlloc = {};
      dsAlloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
      dsAlloc.descriptorPool = greedyDescPool_;
      dsAlloc.descriptorSetCount = 2;
      dsAlloc.pSetLayouts = layouts;
      VkDescriptorSet sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
      if (vkAllocateDescriptorSets(dev, &dsAlloc, sets) != VK_SUCCESS) {
        greedyHandle_->endCapture(stream);
        releaseCachedGreedy();
        return false;
      }

      auto makeBufInfo = [](const graph::VulkanAllocRecord& rec) -> VkDescriptorBufferInfo {
        VkDescriptorBufferInfo info = {};
        info.buffer = rec.buffer;
        info.offset = 0;
        info.range = rec.bufferSize > 0 ? rec.bufferSize : ((rec.logicalSize + 3u) & ~static_cast<VkDeviceSize>(3u));
        return info;
      };
      VkDescriptorBufferInfo logitsBufInfo = {};
      logitsBufInfo.buffer = logitsRec.buffer;
      logitsBufInfo.offset = totalLogitsOffset;
      logitsBufInfo.range = logitsRange;
      VkDescriptorBufferInfo b1[3] = {logitsBufInfo, makeBufInfo(partValRec), makeBufInfo(partIdxRec)};
      VkDescriptorBufferInfo b2[3] = {makeBufInfo(partValRec), makeBufInfo(partIdxRec), makeBufInfo(tokenRec)};
      VkWriteDescriptorSet writes[6] = {};
      for (int i = 0; i < 3; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = sets[0];
        writes[i].dstBinding = p1.descriptorBindings[static_cast<size_t>(i)];
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &b1[i];

        writes[3 + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[3 + i].dstSet = sets[1];
        writes[3 + i].dstBinding = p2.descriptorBindings[static_cast<size_t>(i)];
        writes[3 + i].descriptorCount = 1;
        writes[3 + i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[3 + i].pBufferInfo = &b2[i];
      }
      vkUpdateDescriptorSets(dev, 6, writes, 0, nullptr);

      greedyHandle_->setNextDispatchLabel("token_sample_greedy:0");
      greedyHandle_->recordDispatch(p1.pipeline, p1.layout, sets[0], numGroups, 1, 1);
      greedyHandle_->recordComputeBarrier();
      greedyHandle_->setNextDispatchLabel("token_sample_greedy:1");
      greedyHandle_->recordDispatch(p2.pipeline, p2.layout, sets[1], 1, 1, 1);
      if (!greedyHandle_->endCapture(stream) || !greedyHandle_->finalize()) {
        releaseCachedGreedy();
        return false;
      }

      greedyDeviceId_ = deviceId;
      greedyDtype_ = dtype;
      greedyVocabSize_ = vocabSize;
      greedyLogitsBuf_ = logitsRec.buffer;
      greedyLogitsOffset_ = totalLogitsOffset;
      greedyTokenBuf_ = tokenRec.buffer;
    }

    if (!greedyHandle_->replay(stream)) {
      releaseCachedGreedy();
      return false;
    }
    NDArray::registerSpecialUse({token}, {row});
    if (result != nullptr) {
      result->selectedBatch = 0;
      result->selectedWindow = 0;
      result->acceptedCount = 1;
      result->parentBeam = 0;
      result->score = 0.0;
    }
    return true;
  }

  static constexpr uint32_t kSampledBlockThreads = 128;
  static constexpr uint32_t kSampledCopyThreads = 256;
  static constexpr uint32_t kSampledCopyMaxGroups = 256;
  static constexpr uint32_t kSampledMaxStops = 60;
  static constexpr uint32_t kSampledSmemSurvCap = 256;
  static constexpr uint32_t kSampledPartGroups = 64;
  static constexpr uint32_t kSampledPartMetaStride = 5;
  static constexpr LongType kSampledPartMinVocab = 2048;
  static constexpr LongType kSampledFallbackSentinel = -2;

  void releaseCachedSampled() {
    if (sampledHandle_ != nullptr) {
      sampledHandle_->waitForReplayIdle();
    }
    if (sampledDescPool_ != VK_NULL_HANDLE && sampledDevice_ != VK_NULL_HANDLE) {
      vkDestroyDescriptorPool(sampledDevice_, sampledDescPool_, nullptr);
    }
    sampledDescPool_ = VK_NULL_HANDLE;
    sampledDevice_ = VK_NULL_HANDLE;
    delete sampledHandle_;
    sampledHandle_ = nullptr;
    delete sampledScratch_;
    sampledScratch_ = nullptr;
    delete sampledFParams_;
    sampledFParams_ = nullptr;
    delete sampledIParams_;
    sampledIParams_ = nullptr;
    delete sampledPartMeta_;
    sampledPartMeta_ = nullptr;
    delete sampledPartIdx_;
    sampledPartIdx_ = nullptr;
    delete sampledPartVal_;
    sampledPartVal_ = nullptr;
    sampledDeviceId_ = -1;
    sampledDtype_ = DataType::UNKNOWN;
    sampledVocabSize_ = 0;
    sampledLogitsBuf_ = VK_NULL_HANDLE;
    sampledLogitsOffset_ = 0;
    sampledTokenBuf_ = VK_NULL_HANDLE;
    sampledPromptBuf_ = VK_NULL_HANDLE;
  }

  // Stage 0: parallel copy logits -> scratch (converting NaN to dtype mask sentinel).
  static std::string buildSampledCopyMlir(DataType dtype, LongType vocabSize, uint32_t numGroups) {
    const bool isF16 = dtype == DataType::HALF;
    const char* ty = isF16 ? "f16" : "f32";
    const int64_t totalStride = static_cast<int64_t>(numGroups) * kSampledCopyThreads;
    std::ostringstream os;
    os << "module {\n"
       << "  func.func @main(%logits: memref<" << vocabSize << "x" << ty << ">, "
       << "%scratch: memref<" << vocabSize << "x" << ty << ">) {\n"
       << "    %c1 = arith.constant 1 : index\n"
       << "    %gx = arith.constant " << numGroups << " : index\n"
       << "    %lx = arith.constant " << kSampledCopyThreads << " : index\n"
       << "    gpu.launch blocks(%bx, %by, %bz) in (%g0 = %gx, %g1 = %c1, %g2 = %c1)\n"
       << "               threads(%tx, %ty, %tz) in (%l0 = %lx, %l1 = %c1, %l2 = %c1) function(@main) {\n"
       << "      %vocabIdx = arith.constant " << vocabSize << " : index\n"
       << "      %stride = arith.constant " << totalStride << " : index\n"
       << "      %blockSz = arith.constant " << kSampledCopyThreads << " : index\n";
    if (isF16) {
      os << "      %sentF32 = arith.constant -65504.0 : f32\n"
         << "      %sentStore = arith.truncf %sentF32 : f32 to f16\n";
    } else {
      os << "      %negOne = arith.constant -1.0 : f32\n"
         << "      %zeroF = arith.constant 0.0 : f32\n"
         << "      %sentStore = arith.divf %negOne, %zeroF : f32\n";
    }
    os << "      %blkOff = arith.muli %bx, %blockSz : index\n"
       << "      %start = arith.addi %blkOff, %tx : index\n"
       << "      scf.for %i = %start to %vocabIdx step %stride {\n"
       << "        %raw = memref.load %logits[%i] : memref<" << vocabSize << "x" << ty << ">\n";
    if (isF16) {
      os << "        %vf = arith.extf %raw : f16 to f32\n"
         << "        %notNan = arith.cmpf oeq, %vf, %vf : f32\n"
         << "        %outV = arith.select %notNan, %raw, %sentStore : f16\n";
    } else {
      os << "        %notNan = arith.cmpf oeq, %raw, %raw : f32\n"
         << "        %outV = arith.select %notNan, %raw, %sentStore : f32\n";
    }
    os << "        memref.store %outV, %scratch[%i] : memref<" << vocabSize << "x" << ty << ">\n"
       << "      }\n"
       << "      gpu.terminator\n"
       << "    }\n"
       << "    return\n"
       << "  }\n"
       << "}\n";
    return os.str();
  }

  // Stage 1: O(stopCount + historyLen) stop-token suppression + repetition/frequency/presence
  // penalties applied in-place on `scratch`, matching token_sample_semantics.h bit-for-bit.
  static std::string buildSampledPenaltiesMlir(DataType dtype, LongType vocabSize, LongType promptCap) {
    const bool isF16 = dtype == DataType::HALF;
    const char* ty = isF16 ? "f16" : "f32";
    const char* sentStore = isF16 ? "%sentStore" : "%sentF32";
    const char* storeLo = isF16 ? "%storeLo" : "%negFltMax";
    const char* storeHi = isF16 ? "%storeHi" : "%fltMax";
    const char* v0Name = isF16 ? "%v0" : "%raw0";
    const char* stVName = isF16 ? "%stV" : "%sC2";
    std::ostringstream os;
    os << "module {\n"
       << "  func.func @main(%scratch: memref<" << vocabSize << "x" << ty << ">, "
       << "%promptIds: memref<" << promptCap << "xi64>, "
       << "%fParams: memref<16xf32>, "
       << "%iParams: memref<64xi64>) {\n"
       << "    %c1 = arith.constant 1 : index\n"
       << "    %lx = arith.constant " << kSampledBlockThreads << " : index\n"
       << "    gpu.launch blocks(%bx, %by, %bz) in (%g0 = %c1, %g1 = %c1, %g2 = %c1)\n"
       << "               threads(%tx, %ty, %tz) in (%l0 = %lx, %l1 = %c1, %l2 = %c1) function(@main) {\n"
       << "      %c0 = arith.constant 0 : index\n"
       << "      %c1_idx = arith.constant 1 : index\n"
       << "      %c2_idx = arith.constant 2 : index\n"
       << "      %c3_idx = arith.constant 3 : index\n"
       << "      %c4_idx = arith.constant 4 : index\n"
       << "      %c5_idx = arith.constant 5 : index\n"
       << "      %c0_i64 = arith.constant 0 : i64\n"
       << "      %vocabI64 = arith.constant " << vocabSize << " : i64\n"
       << "      %zeroF = arith.constant 0.0 : f32\n"
       << "      %oneF = arith.constant 1.0 : f32\n"
       << "      %fltMax = arith.constant 3.4028234663852886e+38 : f32\n"
       << "      %negFltMax = arith.constant -3.4028234663852886e+38 : f32\n";
    if (isF16) {
      os << "      %sentF32 = arith.constant -65504.0 : f32\n"
         << "      %sentStore = arith.truncf %sentF32 : f32 to f16\n"
         << "      %storeLo = arith.constant -65472.0 : f32\n"
         << "      %storeHi = arith.constant 65504.0 : f32\n";
    } else {
      os << "      %negOne = arith.constant -1.0 : f32\n"
         << "      %sentF32 = arith.divf %negOne, %zeroF : f32\n";
    }
    os << "      %stopCntI64 = memref.load %iParams[%c2_idx] : memref<64xi64>\n"
       << "      %stopCnt = arith.index_cast %stopCntI64 : i64 to index\n"
       << "      %txStop = arith.cmpi ult, %tx, %stopCnt : index\n"
       << "      scf.if %txStop {\n"
       << "        %sSlot = arith.addi %c4_idx, %tx : index\n"
       << "        %sid = memref.load %iParams[%sSlot] : memref<64xi64>\n"
       << "        %ge0 = arith.cmpi sge, %sid, %c0_i64 : i64\n"
       << "        %ltV = arith.cmpi slt, %sid, %vocabI64 : i64\n"
       << "        %inRng = arith.andi %ge0, %ltV : i1\n"
       << "        scf.if %inRng {\n"
       << "          %sIdx = arith.index_cast %sid : i64 to index\n"
       << "          memref.store " << sentStore << ", %scratch[%sIdx] : memref<" << vocabSize << "x" << ty << ">\n"
       << "        }\n"
       << "      }\n"
       << "      gpu.barrier\n"
       << "      %histLenI64 = memref.load %iParams[%c1_idx] : memref<64xi64>\n"
       << "      %histLen = arith.index_cast %histLenI64 : i64 to index\n"
       << "      %hasHist = arith.cmpi sgt, %histLenI64, %c0_i64 : i64\n"
       << "      scf.if %hasHist {\n"
       << "        %repP = memref.load %fParams[%c3_idx] : memref<16xf32>\n"
       << "        %freqP = memref.load %fParams[%c4_idx] : memref<16xf32>\n"
       << "        %presP = memref.load %fParams[%c5_idx] : memref<16xf32>\n"
       << "        %hasRep = arith.cmpf one, %repP, %oneF : f32\n"
       << "        %hasFreq = arith.cmpf one, %freqP, %zeroF : f32\n"
       << "        %hasPres = arith.cmpf one, %presP, %zeroF : f32\n"
       << "        %c1_i32 = arith.constant 1 : i32\n"
       << "        %c0_i32 = arith.constant 0 : i32\n"
       << "        %stepIdx = arith.constant " << kSampledBlockThreads << " : index\n"
       << "        scf.for %i = %tx to %histLen step %stepIdx {\n"
       << "          %id = memref.load %promptIds[%i] : memref<" << promptCap << "xi64>\n"
       << "          %ge0 = arith.cmpi sge, %id, %c0_i64 : i64\n"
       << "          %ltV = arith.cmpi slt, %id, %vocabI64 : i64\n"
       << "          %valid = arith.andi %ge0, %ltV : i1\n"
       << "          scf.if %valid {\n"
       << "            %c:2 = scf.for %j = %c0 to %histLen step %c1_idx iter_args(%cnt = %c0_i32, %dup = %c0_i32) -> (i32, i32) {\n"
       << "              %other = memref.load %promptIds[%j] : memref<" << promptCap << "xi64>\n"
       << "              %same = arith.cmpi eq, %other, %id : i64\n"
       << "              %cnt1 = arith.addi %cnt, %c1_i32 : i32\n"
       << "              %nCnt = arith.select %same, %cnt1, %cnt : i32\n"
       << "              %earlier = arith.cmpi ult, %j, %i : index\n"
       << "              %seenEarlier = arith.andi %same, %earlier : i1\n"
       << "              %nDup = arith.select %seenEarlier, %c1_i32, %dup : i32\n"
       << "              scf.yield %nCnt, %nDup : i32, i32\n"
       << "            }\n"
       << "            %isFirst = arith.cmpi eq, %c#1, %c0_i32 : i32\n"
       << "            scf.if %isFirst {\n"
       << "              %tokIdx = arith.index_cast %id : i64 to index\n"
       << "              %raw0 = memref.load %scratch[%tokIdx] : memref<" << vocabSize << "x" << ty << ">\n";
    if (isF16) {
      os << "              %v0 = arith.extf %raw0 : f16 to f32\n";
    }
    os << "              %unmasked = arith.cmpf ogt, " << v0Name << ", %sentF32 : f32\n"
       << "              scf.if %unmasked {\n"
       << "                %v1 = scf.if %hasRep -> (f32) {\n"
       << "                  %gt0 = arith.cmpf ogt, " << v0Name << ", %zeroF : f32\n"
       << "                  %divR = arith.divf " << v0Name << ", %repP : f32\n"
       << "                  %mulR = arith.mulf " << v0Name << ", %repP : f32\n"
       << "                  %rRaw = arith.select %gt0, %divR, %mulR : f32\n"
       << "                  %rHi = arith.cmpf ogt, %rRaw, %fltMax : f32\n"
       << "                  %rLo = arith.cmpf olt, %rRaw, %negFltMax : f32\n"
       << "                  %rC1 = arith.select %rHi, %fltMax, %rRaw : f32\n"
       << "                  %rC2 = arith.select %rLo, %negFltMax, %rC1 : f32\n"
       << "                  scf.yield %rC2 : f32\n"
       << "                } else {\n"
       << "                  scf.yield " << v0Name << " : f32\n"
       << "                }\n"
       << "                %v2 = scf.if %hasFreq -> (f32) {\n"
       << "                  %cntF = arith.sitofp %c#0 : i32 to f32\n"
       << "                  %fp = arith.mulf %cntF, %freqP : f32\n"
       << "                  %fRaw = arith.subf %v1, %fp : f32\n"
       << "                  %fHi = arith.cmpf ogt, %fRaw, %fltMax : f32\n"
       << "                  %fLo = arith.cmpf olt, %fRaw, %negFltMax : f32\n"
       << "                  %fC1 = arith.select %fHi, %fltMax, %fRaw : f32\n"
       << "                  %fC2 = arith.select %fLo, %negFltMax, %fC1 : f32\n"
       << "                  scf.yield %fC2 : f32\n"
       << "                } else {\n"
       << "                  scf.yield %v1 : f32\n"
       << "                }\n"
       << "                %v3 = scf.if %hasPres -> (f32) {\n"
       << "                  %pRaw = arith.subf %v2, %presP : f32\n"
       << "                  %pHi = arith.cmpf ogt, %pRaw, %fltMax : f32\n"
       << "                  %pLo = arith.cmpf olt, %pRaw, %negFltMax : f32\n"
       << "                  %pC1 = arith.select %pHi, %fltMax, %pRaw : f32\n"
       << "                  %pC2 = arith.select %pLo, %negFltMax, %pC1 : f32\n"
       << "                  scf.yield %pC2 : f32\n"
       << "                } else {\n"
       << "                  scf.yield %v2 : f32\n"
       << "                }\n"
       << "                %sHi = arith.cmpf ogt, %v3, " << storeHi << " : f32\n"
       << "                %sLo = arith.cmpf olt, %v3, " << storeLo << " : f32\n"
       << "                %sC1 = arith.select %sHi, " << storeHi << ", %v3 : f32\n"
       << "                %sC2 = arith.select %sLo, " << storeLo << ", %sC1 : f32\n";
    if (isF16) {
      os << "                %stV = arith.truncf %sC2 : f32 to f16\n";
    }
    os << "                memref.store " << stVName << ", %scratch[%tokIdx] : memref<" << vocabSize << "x" << ty << ">\n"
       << "              }\n"
       << "            }\n"
       << "          }\n"
       << "        }\n"
       << "      }\n"
       << "      gpu.terminator\n"
       << "    }\n"
       << "    return\n"
       << "  }\n"
       << "}\n";
    return os.str();
  }

  // Stage 2: 128-thread parallel min-p + temperature + 8-pass 4-bit radix top-K +
  // shared-memory survivor compaction (<= 256 survivors) + exact top-P + multinomial draw,
  // mirroring cuda/token_sample.cu lines 465-690 bit-for-bit.
  static std::string buildSampledSelectMlir(DataType dtype, LongType vocabSize) {
    const bool isF16 = dtype == DataType::HALF;
    const char* ty = isF16 ? "f16" : "f32";
    const char* vfName = isF16 ? "%vf" : "%raw";
    const char* vf0Name = isF16 ? "%vf0" : "%raw";
    const LongType chunk = (vocabSize + kSampledBlockThreads - 1) / kSampledBlockThreads;
    std::ostringstream os;
    os << "module {\n"
       << "  func.func @main(%scratch: memref<" << vocabSize << "x" << ty << ">, "
       << "%fParams: memref<16xf32>, "
       << "%iParams: memref<64xi64>, "
       << "%outTok: memref<1xi64>) {\n"
       << "    %c1 = arith.constant 1 : index\n"
       << "    %lx = arith.constant " << kSampledBlockThreads << " : index\n"
       << "    gpu.launch blocks(%bx, %by, %bz) in (%g0 = %c1, %g1 = %c1, %g2 = %c1)\n"
       << "               threads(%tx, %ty, %tz) in (%l0 = %lx, %l1 = %c1, %l2 = %c1) function(@main) {\n"
       << "      %sMax = memref.alloc() : memref<" << kSampledBlockThreads << "xf32, 3>\n"
       << "      %sAny = memref.alloc() : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "      %sHist = memref.alloc() : memref<" << (kSampledBlockThreads * 16) << "xi32, 3>\n"
       << "      %sRadix = memref.alloc() : memref<16xi32, 3>\n"
       << "      %sScalarI32 = memref.alloc() : memref<4xi32, 3>\n"
       << "      %sSurvOff = memref.alloc() : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "      %sSurvIdx = memref.alloc() : memref<" << kSampledSmemSurvCap << "xi64, 3>\n"
       << "      %sSurvW = memref.alloc() : memref<" << kSampledSmemSurvCap << "xf32, 3>\n"
       << "      %c0 = arith.constant 0 : index\n"
       << "      %c1_idx = arith.constant 1 : index\n"
       << "      %c2_idx = arith.constant 2 : index\n"
       << "      %c3_idx = arith.constant 3 : index\n"
       << "      %c6_idx = arith.constant 6 : index\n"
       << "      %c16_idx = arith.constant 16 : index\n"
       << "      %c32_idx = arith.constant 32 : index\n"
       << "      %blockSz = arith.constant " << kSampledBlockThreads << " : index\n"
       << "      %vocabIdx = arith.constant " << vocabSize << " : index\n"
       << "      %vocabI64 = arith.constant " << vocabSize << " : i64\n"
       << "      %fallbackI64 = arith.constant " << kSampledFallbackSentinel << " : i64\n"
       << "      %c0_i32 = arith.constant 0 : i32\n"
       << "      %c1_i32 = arith.constant 1 : i32\n"
       << "      %c4_i32 = arith.constant 4 : i32\n"
       << "      %c15_i32 = arith.constant 15 : i32\n"
       << "      %c256_i32 = arith.constant " << kSampledSmemSurvCap << " : i32\n"
       << "      %signI32 = arith.constant -2147483648 : i32\n"
       << "      %neg1I32 = arith.constant -1 : i32\n"
       << "      %zeroF = arith.constant 0.0 : f32\n"
       << "      %halfF = arith.constant 0.5 : f32\n"
       << "      %oneF = arith.constant 1.0 : f32\n"
       << "      %expFloor = arith.constant -88.0 : f32\n"
       << "      %fltMax = arith.constant 3.4028234663852886e+38 : f32\n"
       << "      %negFltMax = arith.constant -3.4028234663852886e+38 : f32\n";
    if (isF16) {
      os << "      %sentF32 = arith.constant -65504.0 : f32\n";
    } else {
      os << "      %negOne = arith.constant -1.0 : f32\n"
         << "      %sentF32 = arith.divf %negOne, %zeroF : f32\n";
    }
    os << "      %invTemp = memref.load %fParams[%c0] : memref<16xf32>\n"
       << "      %topP = memref.load %fParams[%c1_idx] : memref<16xf32>\n"
       << "      %logMinP = memref.load %fParams[%c2_idx] : memref<16xf32>\n"
       << "      %uDraw = memref.load %fParams[%c6_idx] : memref<16xf32>\n"
       << "      %topKI64 = memref.load %iParams[%c0] : memref<64xi64>\n"
       << "      %topKI32 = arith.trunci %topKI64 : i64 to i32\n"
       << "      %minPActI64 = memref.load %iParams[%c3_idx] : memref<64xi64>\n"
       << "      %c0_i64 = arith.constant 0 : i64\n"
       << "      %minPAct = arith.cmpi ne, %minPActI64, %c0_i64 : i64\n"
       << "      %p1:2 = scf.for %i = %tx to %vocabIdx step %blockSz iter_args(%lMax = %sentF32, %lAny = %c0_i32) -> (f32, i32) {\n"
       << "        %raw = memref.load %scratch[%i] : memref<" << vocabSize << "x" << ty << ">\n";
    if (isF16) {
      os << "        %vf = arith.extf %raw : f16 to f32\n";
    }
    os << "        %unm = arith.cmpf ogt, " << vfName << ", %sentF32 : f32\n"
       << "        %noAny = arith.cmpi eq, %lAny, %c0_i32 : i32\n"
       << "        %gt = arith.cmpf ogt, " << vfName << ", %lMax : f32\n"
       << "        %bet = arith.ori %noAny, %gt : i1\n"
       << "        %tk = arith.andi %unm, %bet : i1\n"
       << "        %nMax = arith.select %tk, " << vfName << ", %lMax : f32\n"
       << "        %nAny = arith.select %unm, %c1_i32, %lAny : i32\n"
       << "        scf.yield %nMax, %nAny : f32, i32\n"
       << "      }\n"
       << "      memref.store %p1#0, %sMax[%tx] : memref<" << kSampledBlockThreads << "xf32, 3>\n"
       << "      memref.store %p1#1, %sAny[%tx] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "      gpu.barrier\n";
    for (uint32_t st = kSampledBlockThreads / 2; st >= 1; st >>= 1) {
      os << "      %mSt" << st << " = arith.constant " << st << " : index\n"
         << "      %mAct" << st << " = arith.cmpi ult, %tx, %mSt" << st << " : index\n"
         << "      scf.if %mAct" << st << " {\n"
         << "        %pIdx = arith.addi %tx, %mSt" << st << " : index\n"
         << "        %aV = memref.load %sMax[%tx] : memref<" << kSampledBlockThreads << "xf32, 3>\n"
         << "        %aA = memref.load %sAny[%tx] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
         << "        %bV = memref.load %sMax[%pIdx] : memref<" << kSampledBlockThreads << "xf32, 3>\n"
         << "        %bA = memref.load %sAny[%pIdx] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
         << "        %bHas = arith.cmpi ne, %bA, %c0_i32 : i32\n"
         << "        %aNo = arith.cmpi eq, %aA, %c0_i32 : i32\n"
         << "        %bGt = arith.cmpf ogt, %bV, %aV : f32\n"
         << "        %takeB = arith.andi %bHas, %aNo : i1\n"
         << "        %takeB2 = arith.andi %bHas, %bGt : i1\n"
         << "        %pickB = arith.ori %takeB, %takeB2 : i1\n"
         << "        %mV = arith.select %pickB, %bV, %aV : f32\n"
         << "        %mA = arith.ori %aA, %bA : i32\n"
         << "        memref.store %mV, %sMax[%tx] : memref<" << kSampledBlockThreads << "xf32, 3>\n"
         << "        memref.store %mA, %sAny[%tx] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
         << "      }\n"
         << "      gpu.barrier\n";
    }
    os << "      %rawMax = memref.load %sMax[%c0] : memref<" << kSampledBlockThreads << "xf32, 3>\n"
       << "      %anyGlobal = memref.load %sAny[%c0] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "      %hasAnyGlobal = arith.cmpi ne, %anyGlobal, %c0_i32 : i32\n"
       << "      %isT0 = arith.cmpi eq, %tx, %c0 : index\n"
       << "      scf.if %hasAnyGlobal {\n"
       << "        %rmRaw = arith.mulf %rawMax, %invTemp : f32\n"
       << "        %rmHi = arith.cmpf ogt, %rmRaw, %fltMax : f32\n"
       << "        %rmLo = arith.cmpf olt, %rmRaw, %negFltMax : f32\n"
       << "        %rm1 = arith.select %rmHi, %fltMax, %rmRaw : f32\n"
       << "        %rowMax = arith.select %rmLo, %negFltMax, %rm1 : f32\n"
       << "        %histBase = arith.muli %tx, %c16_idx : index\n"
       << "        %c8_idx = arith.constant 8 : index\n"
       << "        %c28_i32 = arith.constant 28 : i32\n"
       << "        %radRes:3 = scf.for %pass = %c0 to %c8_idx step %c1_idx "
       << "iter_args(%kThr = %c0_i32, %rem = %topKI32, %pMask = %c0_i32) -> (i32, i32, i32) {\n"
       << "          %passI32 = arith.index_cast %pass : index to i32\n"
       << "          %pass4 = arith.muli %passI32, %c4_i32 : i32\n"
       << "          %shift = arith.subi %c28_i32, %pass4 : i32\n"
       << "          scf.for %b = %c0 to %c16_idx step %c1_idx {\n"
       << "            %hSlot = arith.addi %histBase, %b : index\n"
       << "            memref.store %c0_i32, %sHist[%hSlot] : memref<" << (kSampledBlockThreads * 16) << "xi32, 3>\n"
       << "          }\n"
       << "          scf.for %i = %tx to %vocabIdx step %blockSz {\n"
       << "            %raw = memref.load %scratch[%i] : memref<" << vocabSize << "x" << ty << ">\n";
    if (isF16) {
      os << "            %vf0 = arith.extf %raw : f16 to f32\n";
    }
    os << "            %unm0 = arith.cmpf ogt, " << vf0Name << ", %sentF32 : f32\n"
       << "            %diffMin = arith.subf " << vf0Name << ", %rawMax : f32\n"
       << "            %keepMin = arith.cmpf oge, %diffMin, %logMinP : f32\n"
       << "            %passMin = arith.select %minPAct, %keepMin, %unm0 : i1\n"
       << "            %isUnm = arith.andi %unm0, %passMin : i1\n"
       << "            %effV = arith.select %isUnm, " << vf0Name << ", %sentF32 : f32\n"
       << "            %tv0 = arith.mulf %effV, %invTemp : f32\n"
       << "            %tHi = arith.cmpf ogt, %tv0, %fltMax : f32\n"
       << "            %tLo = arith.cmpf olt, %tv0, %negFltMax : f32\n"
       << "            %t1 = arith.select %tHi, %fltMax, %tv0 : f32\n"
       << "            %tv = arith.select %tLo, %negFltMax, %t1 : f32\n"
       << "            %bits = arith.bitcast %tv : f32 to i32\n"
       << "            %isNeg = arith.cmpi slt, %bits, %c0_i32 : i32\n"
       << "            %xMask = arith.select %isNeg, %neg1I32, %signI32 : i32\n"
       << "            %pk = arith.xori %bits, %xMask : i32\n"
       << "            %pref = arith.andi %pk, %pMask : i32\n"
       << "            %pmatch = arith.cmpi eq, %pref, %kThr : i32\n"
       << "            scf.if %pmatch {\n"
       << "              %sh = arith.shrui %pk, %shift : i32\n"
       << "              %nib = arith.andi %sh, %c15_i32 : i32\n"
       << "              %nibIdx = arith.index_cast %nib : i32 to index\n"
       << "              %hSlot = arith.addi %histBase, %nibIdx : index\n"
       << "              %oldC = memref.load %sHist[%hSlot] : memref<" << (kSampledBlockThreads * 16) << "xi32, 3>\n"
       << "              %newC = arith.addi %oldC, %c1_i32 : i32\n"
       << "              memref.store %newC, %sHist[%hSlot] : memref<" << (kSampledBlockThreads * 16) << "xi32, 3>\n"
       << "            }\n"
       << "          }\n"
       << "          gpu.barrier\n"
       << "          %isBinLane = arith.cmpi ult, %tx, %c16_idx : index\n"
       << "          scf.if %isBinLane {\n"
       << "            %binSum = scf.for %t = %c0 to %blockSz step %c1_idx iter_args(%acc = %c0_i32) -> (i32) {\n"
       << "              %tOff = arith.muli %t, %c16_idx : index\n"
       << "              %hSlot = arith.addi %tOff, %tx : index\n"
       << "              %cVal = memref.load %sHist[%hSlot] : memref<" << (kSampledBlockThreads * 16) << "xi32, 3>\n"
       << "              %s2 = arith.addi %acc, %cVal : i32\n"
       << "              scf.yield %s2 : i32\n"
       << "            }\n"
       << "            memref.store %binSum, %sRadix[%tx] : memref<16xi32, 3>\n"
       << "          }\n"
       << "          gpu.barrier\n"
       << "          scf.if %isT0 {\n"
       << "            %pick:3 = scf.for %bi = %c0 to %c16_idx step %c1_idx "
       << "iter_args(%ch = %c0_i32, %rm = %rem, %done = %c0_i32) -> (i32, i32, i32) {\n"
       << "              %revIdx = arith.subi %c16_idx, %c1_idx : index\n"
       << "              %bIdx = arith.subi %revIdx, %bi : index\n"
       << "              %bI32 = arith.index_cast %bIdx : index to i32\n"
       << "              %notDone = arith.cmpi eq, %done, %c0_i32 : i32\n"
       << "              %bCnt = memref.load %sRadix[%bIdx] : memref<16xi32, 3>\n"
       << "              %geRem = arith.cmpi sge, %bCnt, %rm : i32\n"
       << "              %takeNow = arith.andi %notDone, %geRem : i1\n"
       << "              %nCh = arith.select %takeNow, %bI32, %ch : i32\n"
       << "              %nDone = arith.select %takeNow, %c1_i32, %done : i32\n"
       << "              %rmSub = arith.subi %rm, %bCnt : i32\n"
       << "              %doSub = arith.xori %takeNow, %notDone : i1\n"
       << "              %nRm = arith.select %doSub, %rmSub, %rm : i32\n"
       << "              scf.yield %nCh, %nRm, %nDone : i32, i32, i32\n"
       << "            }\n"
       << "            %chSh = arith.shli %pick#0, %shift : i32\n"
       << "            %nKey = arith.ori %kThr, %chSh : i32\n"
       << "            memref.store %nKey, %sScalarI32[%c0] : memref<4xi32, 3>\n"
       << "            memref.store %pick#1, %sScalarI32[%c1_idx] : memref<4xi32, 3>\n"
       << "          }\n"
       << "          gpu.barrier\n"
       << "          %kNext = memref.load %sScalarI32[%c0] : memref<4xi32, 3>\n"
       << "          %rNext = memref.load %sScalarI32[%c1_idx] : memref<4xi32, 3>\n"
       << "          %mBit = arith.shli %c15_i32, %shift : i32\n"
       << "          %mNext = arith.ori %pMask, %mBit : i32\n"
       << "          scf.yield %kNext, %rNext, %mNext : i32, i32, i32\n"
       << "        }\n"
       << "        %chunkIdx = arith.constant " << chunk << " : index\n"
       << "        %orig = arith.muli %tx, %chunkIdx : index\n"
       << "        %oLtV = arith.cmpi ult, %orig, %vocabIdx : index\n"
       << "        %cStart = arith.select %oLtV, %orig, %vocabIdx : index\n"
       << "        %cEnd0 = arith.addi %cStart, %chunkIdx : index\n"
       << "        %eLtV = arith.cmpi ult, %cEnd0, %vocabIdx : index\n"
       << "        %cEnd = arith.select %eLtV, %cEnd0, %vocabIdx : index\n"
       << "        %localSurv = scf.for %v = %cStart to %cEnd step %c1_idx iter_args(%cnt = %c0_i32) -> (i32) {\n"
       << "          %raw = memref.load %scratch[%v] : memref<" << vocabSize << "x" << ty << ">\n";
    if (isF16) {
      os << "          %vf0 = arith.extf %raw : f16 to f32\n";
    }
    os << "          %unm0 = arith.cmpf ogt, " << vf0Name << ", %sentF32 : f32\n"
       << "          %diffMin = arith.subf " << vf0Name << ", %rawMax : f32\n"
       << "          %keepMin = arith.cmpf oge, %diffMin, %logMinP : f32\n"
       << "          %passMin = arith.select %minPAct, %keepMin, %unm0 : i1\n"
       << "          %isUnm = arith.andi %unm0, %passMin : i1\n"
       << "          %effV = arith.select %isUnm, " << vf0Name << ", %sentF32 : f32\n"
       << "          %tv0 = arith.mulf %effV, %invTemp : f32\n"
       << "          %tHi = arith.cmpf ogt, %tv0, %fltMax : f32\n"
       << "          %tLo = arith.cmpf olt, %tv0, %negFltMax : f32\n"
       << "          %t1 = arith.select %tHi, %fltMax, %tv0 : f32\n"
       << "          %tv = arith.select %tLo, %negFltMax, %t1 : f32\n"
       << "          %bits = arith.bitcast %tv : f32 to i32\n"
       << "          %isNeg = arith.cmpi slt, %bits, %c0_i32 : i32\n"
       << "          %xMask = arith.select %isNeg, %neg1I32, %signI32 : i32\n"
       << "          %pk = arith.xori %bits, %xMask : i32\n"
       << "          %kOk = arith.cmpi uge, %pk, %radRes#0 : i32\n"
       << "          %surv = arith.andi %isUnm, %kOk : i1\n"
       << "          %cPlus = arith.addi %cnt, %c1_i32 : i32\n"
       << "          %nCnt = arith.select %surv, %cPlus, %cnt : i32\n"
       << "          scf.yield %nCnt : i32\n"
       << "        }\n"
       << "        memref.store %localSurv, %sSurvOff[%tx] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "        gpu.barrier\n"
       << "        scf.if %isT0 {\n"
       << "          %tot = scf.for %t = %c0 to %blockSz step %c1_idx iter_args(%run = %c0_i32) -> (i32) {\n"
       << "            %cT = memref.load %sSurvOff[%t] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "            memref.store %run, %sSurvOff[%t] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "            %nRun = arith.addi %run, %cT : i32\n"
       << "            scf.yield %nRun : i32\n"
       << "          }\n"
       << "          memref.store %tot, %sScalarI32[%c2_idx] : memref<4xi32, 3>\n"
       << "        }\n"
       << "        gpu.barrier\n"
       << "        %totalSurv = memref.load %sScalarI32[%c2_idx] : memref<4xi32, 3>\n"
       << "        %isZeroSurv = arith.cmpi sle, %totalSurv, %c0_i32 : i32\n"
       << "        %fitsCap = arith.cmpi sle, %totalSurv, %c256_i32 : i32\n"
       << "        scf.if %isZeroSurv {\n"
       << "          scf.if %isT0 {\n"
       << "            memref.store %vocabI64, %outTok[%c0] : memref<1xi64>\n"
       << "          }\n"
       << "        } else {\n"
       << "          scf.if %fitsCap {\n"
       << "            %hasLocal = arith.cmpi sgt, %localSurv, %c0_i32 : i32\n"
       << "            scf.if %hasLocal {\n"
       << "              %baseOffI32 = memref.load %sSurvOff[%tx] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "              %baseOff = arith.index_cast %baseOffI32 : i32 to index\n"
       << "              %endDst = scf.for %v = %cStart to %cEnd step %c1_idx iter_args(%dst = %baseOff) -> (index) {\n"
       << "                %raw = memref.load %scratch[%v] : memref<" << vocabSize << "x" << ty << ">\n";
    if (isF16) {
      os << "                %vf0 = arith.extf %raw : f16 to f32\n";
    }
    os << "                %unm0 = arith.cmpf ogt, " << vf0Name << ", %sentF32 : f32\n"
       << "                %diffMin = arith.subf " << vf0Name << ", %rawMax : f32\n"
       << "                %keepMin = arith.cmpf oge, %diffMin, %logMinP : f32\n"
       << "                %passMin = arith.select %minPAct, %keepMin, %unm0 : i1\n"
       << "                %isUnm = arith.andi %unm0, %passMin : i1\n"
       << "                %effV = arith.select %isUnm, " << vf0Name << ", %sentF32 : f32\n"
       << "                %tv0 = arith.mulf %effV, %invTemp : f32\n"
       << "                %tHi = arith.cmpf ogt, %tv0, %fltMax : f32\n"
       << "                %tLo = arith.cmpf olt, %tv0, %negFltMax : f32\n"
       << "                %t1 = arith.select %tHi, %fltMax, %tv0 : f32\n"
       << "                %tv = arith.select %tLo, %negFltMax, %t1 : f32\n"
       << "                %bits = arith.bitcast %tv : f32 to i32\n"
       << "                %isNeg = arith.cmpi slt, %bits, %c0_i32 : i32\n"
       << "                %xMask = arith.select %isNeg, %neg1I32, %signI32 : i32\n"
       << "                %pk = arith.xori %bits, %xMask : i32\n"
       << "                %kOk = arith.cmpi uge, %pk, %radRes#0 : i32\n"
       << "                %surv = arith.andi %isUnm, %kOk : i1\n"
       << "                %nDst = scf.if %surv -> (index) {\n"
       << "                  %vI64 = arith.index_cast %v : index to i64\n"
       << "                  %dExp = arith.subf %tv, %rowMax : f32\n"
       << "                  %ltFl = arith.cmpf olt, %dExp, %expFloor : f32\n"
       << "                  %clExp = arith.select %ltFl, %expFloor, %dExp : f32\n"
       << "                  %w = math.exp %clExp : f32\n"
       << "                  memref.store %vI64, %sSurvIdx[%dst] : memref<" << kSampledSmemSurvCap << "xi64, 3>\n"
       << "                  memref.store %w, %sSurvW[%dst] : memref<" << kSampledSmemSurvCap << "xf32, 3>\n"
       << "                  %d1 = arith.addi %dst, %c1_idx : index\n"
       << "                  scf.yield %d1 : index\n"
       << "                } else {\n"
       << "                  scf.yield %dst : index\n"
       << "                }\n"
       << "                scf.yield %nDst : index\n"
       << "              }\n"
       << "            }\n"
       << "            gpu.barrier\n"
       << "            scf.if %isT0 {\n"
       << "              %totIdx = arith.index_cast %totalSurv : i32 to index\n"
       << "              %sumK = scf.for %si = %c0 to %totIdx step %c1_idx iter_args(%s = %zeroF) -> (f32) {\n"
       << "                %sw = memref.load %sSurvW[%si] : memref<" << kSampledSmemSurvCap << "xf32, 3>\n"
       << "                %ns = arith.addf %s, %sw : f32\n"
       << "                scf.yield %ns : f32\n"
       << "              }\n"
       << "              %tpGt0 = arith.cmpf ogt, %topP, %zeroF : f32\n"
       << "              %tpLt1 = arith.cmpf olt, %topP, %oneF : f32\n"
       << "              %skGt0 = arith.cmpf ogt, %sumK, %zeroF : f32\n"
       << "              %doTopP0 = arith.andi %tpGt0, %tpLt1 : i1\n"
       << "              %doTopP = arith.andi %doTopP0, %skGt0 : i1\n"
       << "              %pThr = scf.if %doTopP -> (f32) {\n"
       << "                %tpTarget = arith.mulf %topP, %sumK : f32\n"
       << "                %bs:3 = scf.for %it = %c0 to %c32_idx step %c1_idx "
       << "iter_args(%lo = %zeroF, %hi = %oneF, %pt = %zeroF) -> (f32, f32, f32) {\n"
       << "                  %lh = arith.addf %lo, %hi : f32\n"
       << "                  %mid = arith.mulf %lh, %halfF : f32\n"
       << "                  %kept = scf.for %si = %c0 to %totIdx step %c1_idx iter_args(%ks = %zeroF) -> (f32) {\n"
       << "                    %sw = memref.load %sSurvW[%si] : memref<" << kSampledSmemSurvCap << "xf32, 3>\n"
       << "                    %ge = arith.cmpf oge, %sw, %mid : f32\n"
       << "                    %add = arith.addf %ks, %sw : f32\n"
       << "                    %nk = arith.select %ge, %add, %ks : f32\n"
       << "                    scf.yield %nk : f32\n"
       << "                  }\n"
       << "                  %ok = arith.cmpf oge, %kept, %tpTarget : f32\n"
       << "                  %nLo = arith.select %ok, %mid, %lo : f32\n"
       << "                  %nHi = arith.select %ok, %hi, %mid : f32\n"
       << "                  %nPt = arith.select %ok, %mid, %pt : f32\n"
       << "                  scf.yield %nLo, %nHi, %nPt : f32, f32, f32\n"
       << "                }\n"
       << "                scf.yield %bs#2 : f32\n"
       << "              } else {\n"
       << "                scf.yield %zeroF : f32\n"
       << "              }\n"
       << "              %sumFinal = scf.for %si = %c0 to %totIdx step %c1_idx iter_args(%sf = %zeroF) -> (f32) {\n"
       << "                %sw = memref.load %sSurvW[%si] : memref<" << kSampledSmemSurvCap << "xf32, 3>\n"
       << "                %ge = arith.cmpf oge, %sw, %pThr : f32\n"
       << "                %add = arith.addf %sf, %sw : f32\n"
       << "                %nsf = arith.select %ge, %add, %sf : f32\n"
       << "                scf.yield %nsf : f32\n"
       << "              }\n"
       << "              %target = arith.mulf %uDraw, %sumFinal : f32\n"
       << "              %draw:4 = scf.for %si = %c0 to %totIdx step %c1_idx "
       << "iter_args(%cum = %zeroF, %picked = %vocabI64, %bestW = %sentF32, %bestI = %vocabI64) -> (f32, i64, f32, i64) {\n"
       << "                %sw = memref.load %sSurvW[%si] : memref<" << kSampledSmemSurvCap << "xf32, 3>\n"
       << "                %sIdx = memref.load %sSurvIdx[%si] : memref<" << kSampledSmemSurvCap << "xi64, 3>\n"
       << "                %ge = arith.cmpf oge, %sw, %pThr : f32\n"
       << "                %cumAdd = arith.addf %cum, %sw : f32\n"
       << "                %nCum = arith.select %ge, %cumAdd, %cum : f32\n"
       << "                %notPicked = arith.cmpi sge, %picked, %vocabI64 : i64\n"
       << "                %hit = arith.cmpf oge, %nCum, %target : f32\n"
       << "                %takeDraw0 = arith.andi %ge, %notPicked : i1\n"
       << "                %takeDraw = arith.andi %takeDraw0, %hit : i1\n"
       << "                %nPicked = arith.select %takeDraw, %sIdx, %picked : i64\n"
       << "                %noBest = arith.cmpi sge, %bestI, %vocabI64 : i64\n"
       << "                %gtB = arith.cmpf ogt, %sw, %bestW : f32\n"
       << "                %eqB = arith.cmpf oeq, %sw, %bestW : f32\n"
       << "                %ltI = arith.cmpi slt, %sIdx, %bestI : i64\n"
       << "                %tieB = arith.andi %eqB, %ltI : i1\n"
       << "                %cmpB = arith.ori %gtB, %tieB : i1\n"
       << "                %betB = arith.ori %noBest, %cmpB : i1\n"
       << "                %takeB = arith.andi %ge, %betB : i1\n"
       << "                %nBestW = arith.select %takeB, %sw, %bestW : f32\n"
       << "                %nBestI = arith.select %takeB, %sIdx, %bestI : i64\n"
       << "                scf.yield %nCum, %nPicked, %nBestW, %nBestI : f32, i64, f32, i64\n"
       << "              }\n"
       << "              %stillNone = arith.cmpi sge, %draw#1, %vocabI64 : i64\n"
       << "              %finalTok = arith.select %stillNone, %draw#3, %draw#1 : i64\n"
       << "              memref.store %finalTok, %outTok[%c0] : memref<1xi64>\n"
       << "            }\n"
       << "          } else {\n"
       << "            scf.if %isT0 {\n"
       << "              memref.store %fallbackI64, %outTok[%c0] : memref<1xi64>\n"
       << "            }\n"
       << "          }\n"
       << "        }\n"
       << "      } else {\n"
       << "        scf.if %isT0 {\n"
       << "          memref.store %vocabI64, %outTok[%c0] : memref<1xi64>\n"
       << "        }\n"
       << "      }\n"
       << "      gpu.terminator\n"
       << "    }\n"
       << "    return\n"
       << "  }\n"
       << "}\n";
    return os.str();
  }

  // Stage 2a (large vocabs >= kSampledPartMinVocab): 64-workgroup parallel local top-K
  // partitioner. Each workgroup owns a contiguous vocab slice (~3,880 elems for Qwen3.5,
  // fitting in Mali-G715 L1 cache) and emits its exact local max + ascending-vocab top-K
  // survivors (<= 256 per WG; if a slice has >256 ties at kThr_g, emits strictly-greater
  // elems plus overflow flag/key so Stage 2b stays 100% bit-exact).
  static std::string buildSampledSelectPartMlir(DataType dtype, LongType vocabSize,
                                                bool useF16Radix = false) {
    const bool isF16 = dtype == DataType::HALF;
    const bool f16Radix = isF16 && useF16Radix;
    const char* ty = isF16 ? "f16" : "f32";
    const char* vfName = isF16 ? "%vf" : "%raw";
    const char* vf0Name = isF16 ? "%vf0" : "%raw";
    const LongType partChunk = (vocabSize + kSampledPartGroups - 1) / kSampledPartGroups;
    const LongType subChunk = (partChunk + kSampledBlockThreads - 1) / kSampledBlockThreads;
    const uint32_t metaTotal = kSampledPartGroups * kSampledPartMetaStride;
    const uint32_t candTotal = kSampledPartGroups * kSampledSmemSurvCap;
    auto emitOrderKey = [&](std::ostringstream& s, const char* ind) {
      if (f16Radix) {
        s << ind << "%rawBits16 = arith.bitcast %raw : f16 to i16\n"
          << ind << "%isNeg16 = arith.cmpi slt, %rawBits16, %c0_i16 : i16\n"
          << ind << "%xMask16 = arith.select %isNeg16, %neg1_i16, %sign_i16 : i16\n"
          << ind << "%pk16 = arith.xori %rawBits16, %xMask16 : i16\n"
          << ind << "%pk = arith.extui %pk16 : i16 to i32\n";
      } else {
        s << ind << "%tv0 = arith.mulf " << vf0Name << ", %invTemp : f32\n"
          << ind << "%tHi = arith.cmpf ogt, %tv0, %fltMax : f32\n"
          << ind << "%tLo = arith.cmpf olt, %tv0, %negFltMax : f32\n"
          << ind << "%t1 = arith.select %tHi, %fltMax, %tv0 : f32\n"
          << ind << "%tv = arith.select %tLo, %negFltMax, %t1 : f32\n"
          << ind << "%bits = arith.bitcast %tv : f32 to i32\n"
          << ind << "%isNeg = arith.cmpi slt, %bits, %c0_i32 : i32\n"
          << ind << "%xMask = arith.select %isNeg, %neg1I32, %signI32 : i32\n"
          << ind << "%pk = arith.xori %bits, %xMask : i32\n";
      }
    };
    std::ostringstream os;
    os << "module {\n"
       << "  func.func @main(%scratch: memref<" << vocabSize << "x" << ty << ">, "
       << "%fParams: memref<16xf32>, "
       << "%iParams: memref<64xi64>, "
       << "%partMeta: memref<" << metaTotal << "xi32>, "
       << "%partIdx: memref<" << candTotal << "xi64>, "
       << "%partVal: memref<" << candTotal << "xf32>) {\n"
       << "    %c1 = arith.constant 1 : index\n"
       << "    %gx = arith.constant " << kSampledPartGroups << " : index\n"
       << "    %lx = arith.constant " << kSampledBlockThreads << " : index\n"
       << "    gpu.launch blocks(%bx, %by, %bz) in (%g0 = %gx, %g1 = %c1, %g2 = %c1)\n"
       << "               threads(%tx, %ty, %tz) in (%l0 = %lx, %l1 = %c1, %l2 = %c1) function(@main) {\n"
       << "      %sMax = memref.alloc() : memref<" << kSampledBlockThreads << "xf32, 3>\n"
       << "      %sAny = memref.alloc() : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "      %sHist = memref.alloc() : memref<" << (kSampledBlockThreads * 16) << "xi32, 3>\n"
       << "      %sRadix = memref.alloc() : memref<16xi32, 3>\n"
       << "      %sScalarI32 = memref.alloc() : memref<4xi32, 3>\n"
       << "      %sSurvOff = memref.alloc() : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "      %c0 = arith.constant 0 : index\n"
       << "      %c1_idx = arith.constant 1 : index\n"
       << "      %c2_idx = arith.constant 2 : index\n"
       << "      %c3_idx = arith.constant 3 : index\n"
       << "      %c4_idx = arith.constant 4 : index\n"
       << "      %c5_idx = arith.constant " << kSampledPartMetaStride << " : index\n"
       << "      %c16_idx = arith.constant 16 : index\n"
       << "      %c256_idx = arith.constant " << kSampledSmemSurvCap << " : index\n"
       << "      %blockSz = arith.constant " << kSampledBlockThreads << " : index\n"
       << "      %vocabIdx = arith.constant " << vocabSize << " : index\n"
       << "      %partChunkIdx = arith.constant " << partChunk << " : index\n"
       << "      %subChunkIdx = arith.constant " << subChunk << " : index\n"
       << "      %c0_i32 = arith.constant 0 : i32\n"
       << "      %c1_i32 = arith.constant 1 : i32\n"
       << "      %c4_i32 = arith.constant 4 : i32\n"
       << "      %c15_i32 = arith.constant 15 : i32\n"
       << "      %c256_i32 = arith.constant " << kSampledSmemSurvCap << " : i32\n"
       << "      %signI32 = arith.constant -2147483648 : i32\n"
       << "      %neg1I32 = arith.constant -1 : i32\n"
       << "      %zeroF = arith.constant 0.0 : f32\n"
       << "      %fltMax = arith.constant 3.4028234663852886e+38 : f32\n"
       << "      %negFltMax = arith.constant -3.4028234663852886e+38 : f32\n";
    if (isF16) {
      os << "      %sentF32 = arith.constant -65504.0 : f32\n";
      if (f16Radix) {
        os << "      %c0_i16 = arith.constant 0 : i16\n"
           << "      %sign_i16 = arith.constant -32768 : i16\n"
           << "      %neg1_i16 = arith.constant -1 : i16\n"
           << "      %c32768_i32 = arith.constant 32768 : i32\n";
      }
    } else {
      os << "      %negOne = arith.constant -1.0 : f32\n"
         << "      %sentF32 = arith.divf %negOne, %zeroF : f32\n";
    }
    os << "      %invTemp = memref.load %fParams[%c0] : memref<16xf32>\n"
       << "      %logMinP = memref.load %fParams[%c2_idx] : memref<16xf32>\n"
       << "      %topKI64 = memref.load %iParams[%c0] : memref<64xi64>\n"
       << "      %topKI32 = arith.trunci %topKI64 : i64 to i32\n"
       << "      %minPActI64 = memref.load %iParams[%c3_idx] : memref<64xi64>\n"
       << "      %c0_i64 = arith.constant 0 : i64\n"
       << "      %minPAct = arith.cmpi ne, %minPActI64, %c0_i64 : i64\n"
       << "      %pOrig = arith.muli %bx, %partChunkIdx : index\n"
       << "      %pOrigLtV = arith.cmpi ult, %pOrig, %vocabIdx : index\n"
       << "      %pStart = arith.select %pOrigLtV, %pOrig, %vocabIdx : index\n"
       << "      %pEnd0 = arith.addi %pStart, %partChunkIdx : index\n"
       << "      %pEndLtV = arith.cmpi ult, %pEnd0, %vocabIdx : index\n"
       << "      %pEnd = arith.select %pEndLtV, %pEnd0, %vocabIdx : index\n"
       << "      %mBase = arith.muli %bx, %c5_idx : index\n"
       << "      %mOff1 = arith.addi %mBase, %c1_idx : index\n"
       << "      %mOff2 = arith.addi %mBase, %c2_idx : index\n"
       << "      %mOff3 = arith.addi %mBase, %c3_idx : index\n"
       << "      %mOff4 = arith.addi %mBase, %c4_idx : index\n"
       << "      %outBase = arith.muli %bx, %c256_idx : index\n"
       << "      %pStartTx = arith.addi %pStart, %tx : index\n"
       << "      %p1:2 = scf.for %i = %pStartTx to %pEnd step %blockSz iter_args(%lMax = %sentF32, %lAny = %c0_i32) -> (f32, i32) {\n"
       << "        %raw = memref.load %scratch[%i] : memref<" << vocabSize << "x" << ty << ">\n";
    if (isF16) {
      os << "        %vf = arith.extf %raw : f16 to f32\n";
    }
    os << "        %unm = arith.cmpf ogt, " << vfName << ", %sentF32 : f32\n"
       << "        %noAny = arith.cmpi eq, %lAny, %c0_i32 : i32\n"
       << "        %gt = arith.cmpf ogt, " << vfName << ", %lMax : f32\n"
       << "        %bet = arith.ori %noAny, %gt : i1\n"
       << "        %tk = arith.andi %unm, %bet : i1\n"
       << "        %nMax = arith.select %tk, " << vfName << ", %lMax : f32\n"
       << "        %nAny = arith.select %unm, %c1_i32, %lAny : i32\n"
       << "        scf.yield %nMax, %nAny : f32, i32\n"
       << "      }\n"
       << "      memref.store %p1#0, %sMax[%tx] : memref<" << kSampledBlockThreads << "xf32, 3>\n"
       << "      memref.store %p1#1, %sAny[%tx] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "      gpu.barrier\n";
    for (uint32_t st = kSampledBlockThreads / 2; st >= 1; st >>= 1) {
      os << "      %mSt" << st << " = arith.constant " << st << " : index\n"
         << "      %mAct" << st << " = arith.cmpi ult, %tx, %mSt" << st << " : index\n"
         << "      scf.if %mAct" << st << " {\n"
         << "        %pIdx = arith.addi %tx, %mSt" << st << " : index\n"
         << "        %aV = memref.load %sMax[%tx] : memref<" << kSampledBlockThreads << "xf32, 3>\n"
         << "        %aA = memref.load %sAny[%tx] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
         << "        %bV = memref.load %sMax[%pIdx] : memref<" << kSampledBlockThreads << "xf32, 3>\n"
         << "        %bA = memref.load %sAny[%pIdx] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
         << "        %bHas = arith.cmpi ne, %bA, %c0_i32 : i32\n"
         << "        %aNo = arith.cmpi eq, %aA, %c0_i32 : i32\n"
         << "        %bGt = arith.cmpf ogt, %bV, %aV : f32\n"
         << "        %takeB = arith.andi %bHas, %aNo : i1\n"
         << "        %takeB2 = arith.andi %bHas, %bGt : i1\n"
         << "        %pickB = arith.ori %takeB, %takeB2 : i1\n"
         << "        %mV = arith.select %pickB, %bV, %aV : f32\n"
         << "        %mA = arith.ori %aA, %bA : i32\n"
         << "        memref.store %mV, %sMax[%tx] : memref<" << kSampledBlockThreads << "xf32, 3>\n"
         << "        memref.store %mA, %sAny[%tx] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
         << "      }\n"
         << "      gpu.barrier\n";
    }
    os << "      %wgMax = memref.load %sMax[%c0] : memref<" << kSampledBlockThreads << "xf32, 3>\n"
       << "      %wgAny = memref.load %sAny[%c0] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "      %hasWgAny = arith.cmpi ne, %wgAny, %c0_i32 : i32\n"
       << "      %isT0 = arith.cmpi eq, %tx, %c0 : index\n"
       << "      scf.if %hasWgAny {\n"
       << "        %histBase = arith.muli %tx, %c16_idx : index\n"
       << "        %cRadPasses = arith.constant " << (f16Radix ? 4 : 8) << " : index\n"
       << "        %cRadTopShift = arith.constant " << (f16Radix ? 12 : 28) << " : i32\n"
       << "        %cIntMax = arith.constant 2147483647 : i32\n"
       << "        %radRes:3 = scf.for %pass = %c0 to %cRadPasses step %c1_idx "
       << "iter_args(%kThr = %c0_i32, %rem = %topKI32, %pMask = %c0_i32) -> (i32, i32, i32) {\n"
       << "          %passI32 = arith.index_cast %pass : index to i32\n"
       << "          %pass4 = arith.muli %passI32, %c4_i32 : i32\n"
       << "          %shift = arith.subi %cRadTopShift, %pass4 : i32\n"
       << "          scf.for %b = %c0 to %c16_idx step %c1_idx {\n"
       << "            %hSlot = arith.addi %histBase, %b : index\n"
       << "            memref.store %c0_i32, %sHist[%hSlot] : memref<" << (kSampledBlockThreads * 16) << "xi32, 3>\n"
       << "          }\n"
       << "          scf.for %i = %pStartTx to %pEnd step %blockSz {\n"
       << "            %raw = memref.load %scratch[%i] : memref<" << vocabSize << "x" << ty << ">\n";
    if (isF16) {
      os << "            %vf0 = arith.extf %raw : f16 to f32\n";
    }
    os << "            %unm0 = arith.cmpf ogt, " << vf0Name << ", %sentF32 : f32\n"
       << "            %diffMin = arith.subf " << vf0Name << ", %wgMax : f32\n"
       << "            %keepMin = arith.cmpf oge, %diffMin, %logMinP : f32\n"
       << "            %passMin = arith.select %minPAct, %keepMin, %unm0 : i1\n"
       << "            %isUnm = arith.andi %unm0, %passMin : i1\n"
       << "            scf.if %isUnm {\n";
    emitOrderKey(os, "              ");
    os << "              %pref = arith.andi %pk, %pMask : i32\n"
       << "              %pmatch = arith.cmpi eq, %pref, %kThr : i32\n"
       << "              scf.if %pmatch {\n"
       << "                %sh = arith.shrui %pk, %shift : i32\n"
       << "                %nib = arith.andi %sh, %c15_i32 : i32\n"
       << "                %nibIdx = arith.index_cast %nib : i32 to index\n"
       << "                %hSlot = arith.addi %histBase, %nibIdx : index\n"
       << "                %oldC = memref.load %sHist[%hSlot] : memref<" << (kSampledBlockThreads * 16) << "xi32, 3>\n"
       << "                %newC = arith.addi %oldC, %c1_i32 : i32\n"
       << "                memref.store %newC, %sHist[%hSlot] : memref<" << (kSampledBlockThreads * 16) << "xi32, 3>\n"
       << "              }\n"
       << "            }\n"
       << "          }\n"
       << "          gpu.barrier\n"
       << "          %isBinLane = arith.cmpi ult, %tx, %c16_idx : index\n"
       << "          scf.if %isBinLane {\n"
       << "            %binSum = scf.for %t = %c0 to %blockSz step %c1_idx iter_args(%acc = %c0_i32) -> (i32) {\n"
       << "              %tOff = arith.muli %t, %c16_idx : index\n"
       << "              %hSlot = arith.addi %tOff, %tx : index\n"
       << "              %cVal = memref.load %sHist[%hSlot] : memref<" << (kSampledBlockThreads * 16) << "xi32, 3>\n"
       << "              %s2 = arith.addi %acc, %cVal : i32\n"
       << "              scf.yield %s2 : i32\n"
       << "            }\n"
       << "            memref.store %binSum, %sRadix[%tx] : memref<16xi32, 3>\n"
       << "          }\n"
       << "          gpu.barrier\n"
       << "          scf.if %isT0 {\n"
       << "            %pick:3 = scf.for %bi = %c0 to %c16_idx step %c1_idx "
       << "iter_args(%ch = %c0_i32, %rm = %rem, %done = %c0_i32) -> (i32, i32, i32) {\n"
       << "              %revIdx = arith.subi %c16_idx, %c1_idx : index\n"
       << "              %bIdx = arith.subi %revIdx, %bi : index\n"
       << "              %bI32 = arith.index_cast %bIdx : index to i32\n"
       << "              %notDone = arith.cmpi eq, %done, %c0_i32 : i32\n"
       << "              %bCnt = memref.load %sRadix[%bIdx] : memref<16xi32, 3>\n"
       << "              %geRem = arith.cmpi sge, %bCnt, %rm : i32\n"
       << "              %takeNow = arith.andi %notDone, %geRem : i1\n"
       << "              %nCh = arith.select %takeNow, %bI32, %ch : i32\n"
       << "              %nDone = arith.select %takeNow, %c1_i32, %done : i32\n"
       << "              %rmSub = arith.subi %rm, %bCnt : i32\n"
       << "              %doSub = arith.xori %takeNow, %notDone : i1\n"
       << "              %nRm = arith.select %doSub, %rmSub, %rm : i32\n"
       << "              scf.yield %nCh, %nRm, %nDone : i32, i32, i32\n"
       << "            }\n"
       << "            %foundBin = arith.cmpi ne, %pick#2, %c0_i32 : i32\n"
       << "            %chSh = arith.shli %pick#0, %shift : i32\n"
       << "            %nKey0 = arith.ori %kThr, %chSh : i32\n"
       << "            %nKey = arith.select %foundBin, %nKey0, %c0_i32 : i32\n"
       << "            %nRmF = arith.select %foundBin, %pick#1, %cIntMax : i32\n"
       << "            memref.store %nKey, %sScalarI32[%c0] : memref<4xi32, 3>\n"
       << "            memref.store %nRmF, %sScalarI32[%c1_idx] : memref<4xi32, 3>\n"
       << "          }\n"
       << "          gpu.barrier\n"
       << "          %kNext = memref.load %sScalarI32[%c0] : memref<4xi32, 3>\n"
       << "          %rNext = memref.load %sScalarI32[%c1_idx] : memref<4xi32, 3>\n"
       << "          %mBit = arith.shli %c15_i32, %shift : i32\n"
       << "          %mNext = arith.ori %pMask, %mBit : i32\n"
       << "          scf.yield %kNext, %rNext, %mNext : i32, i32, i32\n"
       << "        }\n"
       << "        %txOff = arith.muli %tx, %subChunkIdx : index\n"
       << "        %orig = arith.addi %pStart, %txOff : index\n"
       << "        %oLtE = arith.cmpi ult, %orig, %pEnd : index\n"
       << "        %cStart = arith.select %oLtE, %orig, %pEnd : index\n"
       << "        %cEnd0 = arith.addi %cStart, %subChunkIdx : index\n"
       << "        %eLtE = arith.cmpi ult, %cEnd0, %pEnd : index\n"
       << "        %cEnd = arith.select %eLtE, %cEnd0, %pEnd : index\n"
       << "        %localSurv = scf.for %v = %cStart to %cEnd step %c1_idx iter_args(%cnt = %c0_i32) -> (i32) {\n"
       << "          %raw = memref.load %scratch[%v] : memref<" << vocabSize << "x" << ty << ">\n";
    if (isF16) {
      os << "          %vf0 = arith.extf %raw : f16 to f32\n";
    }
    os << "          %unm0 = arith.cmpf ogt, " << vf0Name << ", %sentF32 : f32\n"
       << "          %diffMin = arith.subf " << vf0Name << ", %wgMax : f32\n"
       << "          %keepMin = arith.cmpf oge, %diffMin, %logMinP : f32\n"
       << "          %passMin = arith.select %minPAct, %keepMin, %unm0 : i1\n"
       << "          %isUnm = arith.andi %unm0, %passMin : i1\n";
    emitOrderKey(os, "          ");
    os << "          %kOk = arith.cmpi uge, %pk, %radRes#0 : i32\n"
       << "          %surv = arith.andi %isUnm, %kOk : i1\n"
       << "          %cPlus = arith.addi %cnt, %c1_i32 : i32\n"
       << "          %nCnt = arith.select %surv, %cPlus, %cnt : i32\n"
       << "          scf.yield %nCnt : i32\n"
       << "        }\n"
       << "        memref.store %localSurv, %sSurvOff[%tx] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "        gpu.barrier\n"
       << "        scf.if %isT0 {\n"
       << "          %tot = scf.for %t = %c0 to %blockSz step %c1_idx iter_args(%run = %c0_i32) -> (i32) {\n"
       << "            %cT = memref.load %sSurvOff[%t] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "            memref.store %run, %sSurvOff[%t] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "            %nRun = arith.addi %run, %cT : i32\n"
       << "            scf.yield %nRun : i32\n"
       << "          }\n"
       << "          memref.store %tot, %sScalarI32[%c2_idx] : memref<4xi32, 3>\n"
       << "        }\n"
       << "        gpu.barrier\n"
       << "        %totalSurv = memref.load %sScalarI32[%c2_idx] : memref<4xi32, 3>\n"
       << "        %fitsCap = arith.cmpi sle, %totalSurv, %c256_i32 : i32\n"
       << "        %wgMaxBits = arith.bitcast %wgMax : f32 to i32\n"
       << "        scf.if %fitsCap {\n"
       << "          %hasLocal = arith.cmpi sgt, %localSurv, %c0_i32 : i32\n"
       << "          scf.if %hasLocal {\n"
       << "            %baseOffI32 = memref.load %sSurvOff[%tx] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "            %baseOff = arith.index_cast %baseOffI32 : i32 to index\n"
       << "            %endDst = scf.for %v = %cStart to %cEnd step %c1_idx iter_args(%dst = %baseOff) -> (index) {\n"
       << "              %raw = memref.load %scratch[%v] : memref<" << vocabSize << "x" << ty << ">\n";
    if (isF16) {
      os << "              %vf0 = arith.extf %raw : f16 to f32\n";
    }
    os << "              %unm0 = arith.cmpf ogt, " << vf0Name << ", %sentF32 : f32\n"
       << "              %diffMin = arith.subf " << vf0Name << ", %wgMax : f32\n"
       << "              %keepMin = arith.cmpf oge, %diffMin, %logMinP : f32\n"
       << "              %passMin = arith.select %minPAct, %keepMin, %unm0 : i1\n"
       << "              %isUnm = arith.andi %unm0, %passMin : i1\n";
    emitOrderKey(os, "              ");
    os << "              %kOk = arith.cmpi uge, %pk, %radRes#0 : i32\n"
       << "              %surv = arith.andi %isUnm, %kOk : i1\n"
       << "              %nDst = scf.if %surv -> (index) {\n"
       << "                %vI64 = arith.index_cast %v : index to i64\n"
       << "                %slot = arith.addi %outBase, %dst : index\n"
       << "                memref.store %vI64, %partIdx[%slot] : memref<" << candTotal << "xi64>\n"
       << "                memref.store " << vf0Name << ", %partVal[%slot] : memref<" << candTotal << "xf32>\n"
       << "                %d1 = arith.addi %dst, %c1_idx : index\n"
       << "                scf.yield %d1 : index\n"
       << "              } else {\n"
       << "                scf.yield %dst : index\n"
       << "              }\n"
       << "              scf.yield %nDst : index\n"
       << "            }\n"
       << "          }\n"
       << "          scf.if %isT0 {\n"
       << "            memref.store %c1_i32, %partMeta[%mBase] : memref<" << metaTotal << "xi32>\n"
       << "            memref.store %wgMaxBits, %partMeta[%mOff1] : memref<" << metaTotal << "xi32>\n"
       << "            memref.store %totalSurv, %partMeta[%mOff2] : memref<" << metaTotal << "xi32>\n"
       << "            memref.store %c0_i32, %partMeta[%mOff3] : memref<" << metaTotal << "xi32>\n"
       << "            memref.store %c0_i32, %partMeta[%mOff4] : memref<" << metaTotal << "xi32>\n"
       << "          }\n"
       << "        } else {\n"
       << "          %strictLocal = scf.for %v = %cStart to %cEnd step %c1_idx iter_args(%cnt = %c0_i32) -> (i32) {\n"
       << "            %raw = memref.load %scratch[%v] : memref<" << vocabSize << "x" << ty << ">\n";
    if (isF16) {
      os << "            %vf0 = arith.extf %raw : f16 to f32\n";
    }
    os << "            %unm0 = arith.cmpf ogt, " << vf0Name << ", %sentF32 : f32\n"
       << "            %diffMin = arith.subf " << vf0Name << ", %wgMax : f32\n"
       << "            %keepMin = arith.cmpf oge, %diffMin, %logMinP : f32\n"
       << "            %passMin = arith.select %minPAct, %keepMin, %unm0 : i1\n"
       << "            %isUnm = arith.andi %unm0, %passMin : i1\n";
    emitOrderKey(os, "            ");
    os << "            %kGt = arith.cmpi ugt, %pk, %radRes#0 : i32\n"
       << "            %surv = arith.andi %isUnm, %kGt : i1\n"
       << "            %cPlus = arith.addi %cnt, %c1_i32 : i32\n"
       << "            %nCnt = arith.select %surv, %cPlus, %cnt : i32\n"
       << "            scf.yield %nCnt : i32\n"
       << "          }\n"
       << "          memref.store %strictLocal, %sSurvOff[%tx] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "          gpu.barrier\n"
       << "          scf.if %isT0 {\n"
       << "            %totS = scf.for %t = %c0 to %blockSz step %c1_idx iter_args(%run = %c0_i32) -> (i32) {\n"
       << "              %cT = memref.load %sSurvOff[%t] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "              memref.store %run, %sSurvOff[%t] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "              %nRun = arith.addi %run, %cT : i32\n"
       << "              scf.yield %nRun : i32\n"
       << "            }\n"
       << "            memref.store %totS, %sScalarI32[%c3_idx] : memref<4xi32, 3>\n"
       << "          }\n"
       << "          gpu.barrier\n"
       << "          %strictTot = memref.load %sScalarI32[%c3_idx] : memref<4xi32, 3>\n"
       << "          %hasStrict = arith.cmpi sgt, %strictLocal, %c0_i32 : i32\n"
       << "          scf.if %hasStrict {\n"
       << "            %baseOffI32 = memref.load %sSurvOff[%tx] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "            %baseOff = arith.index_cast %baseOffI32 : i32 to index\n"
       << "            %endDst = scf.for %v = %cStart to %cEnd step %c1_idx iter_args(%dst = %baseOff) -> (index) {\n"
       << "              %raw = memref.load %scratch[%v] : memref<" << vocabSize << "x" << ty << ">\n";
    if (isF16) {
      os << "              %vf0 = arith.extf %raw : f16 to f32\n";
    }
    os << "              %unm0 = arith.cmpf ogt, " << vf0Name << ", %sentF32 : f32\n"
       << "              %diffMin = arith.subf " << vf0Name << ", %wgMax : f32\n"
       << "              %keepMin = arith.cmpf oge, %diffMin, %logMinP : f32\n"
       << "              %passMin = arith.select %minPAct, %keepMin, %unm0 : i1\n"
       << "              %isUnm = arith.andi %unm0, %passMin : i1\n";
    emitOrderKey(os, "              ");
    os << "              %kGt = arith.cmpi ugt, %pk, %radRes#0 : i32\n"
       << "              %surv = arith.andi %isUnm, %kGt : i1\n"
       << "              %nDst = scf.if %surv -> (index) {\n"
       << "                %vI64 = arith.index_cast %v : index to i64\n"
       << "                %slot = arith.addi %outBase, %dst : index\n"
       << "                memref.store %vI64, %partIdx[%slot] : memref<" << candTotal << "xi64>\n"
       << "                memref.store " << vf0Name << ", %partVal[%slot] : memref<" << candTotal << "xf32>\n"
       << "                %d1 = arith.addi %dst, %c1_idx : index\n"
       << "                scf.yield %d1 : index\n"
       << "              } else {\n"
       << "                scf.yield %dst : index\n"
       << "              }\n"
       << "              scf.yield %nDst : index\n"
       << "            }\n"
       << "          }\n"
       << "          scf.if %isT0 {\n"
       << "            memref.store %c1_i32, %partMeta[%mBase] : memref<" << metaTotal << "xi32>\n"
       << "            memref.store %wgMaxBits, %partMeta[%mOff1] : memref<" << metaTotal << "xi32>\n"
       << "            memref.store %strictTot, %partMeta[%mOff2] : memref<" << metaTotal << "xi32>\n"
       << "            memref.store %c1_i32, %partMeta[%mOff3] : memref<" << metaTotal << "xi32>\n";
    if (f16Radix) {
      os << "            %thrIsZero = arith.cmpi eq, %radRes#0, %c0_i32 : i32\n"
         << "            %thr16 = arith.trunci %radRes#0 : i32 to i16\n"
         << "            %thrPos = arith.cmpi uge, %radRes#0, %c32768_i32 : i32\n"
         << "            %thrXor16 = arith.select %thrPos, %sign_i16, %neg1_i16 : i16\n"
         << "            %thrF16Bits = arith.xori %thr16, %thrXor16 : i16\n"
         << "            %thrF16 = arith.bitcast %thrF16Bits : i16 to f16\n"
         << "            %thrVf = arith.extf %thrF16 : f16 to f32\n"
         << "            %thrTv0 = arith.mulf %thrVf, %invTemp : f32\n"
         << "            %thrHi = arith.cmpf ogt, %thrTv0, %fltMax : f32\n"
         << "            %thrLo = arith.cmpf olt, %thrTv0, %negFltMax : f32\n"
         << "            %thrT1 = arith.select %thrHi, %fltMax, %thrTv0 : f32\n"
         << "            %thrTv = arith.select %thrLo, %negFltMax, %thrT1 : f32\n"
         << "            %thrBits32 = arith.bitcast %thrTv : f32 to i32\n"
         << "            %thrNeg32 = arith.cmpi slt, %thrBits32, %c0_i32 : i32\n"
         << "            %thrMask32 = arith.select %thrNeg32, %neg1I32, %signI32 : i32\n"
         << "            %thrKey32Raw = arith.xori %thrBits32, %thrMask32 : i32\n"
         << "            %thrKey32 = arith.select %thrIsZero, %c0_i32, %thrKey32Raw : i32\n"
         << "            memref.store %thrKey32, %partMeta[%mOff4] : memref<" << metaTotal << "xi32>\n";
    } else {
      os << "            memref.store %radRes#0, %partMeta[%mOff4] : memref<" << metaTotal << "xi32>\n";
    }
    os << "          }\n"
       << "        }\n"
       << "      } else {\n"
       << "        scf.if %isT0 {\n"
       << "          memref.store %c0_i32, %partMeta[%mBase] : memref<" << metaTotal << "xi32>\n"
       << "          memref.store %c0_i32, %partMeta[%mOff1] : memref<" << metaTotal << "xi32>\n"
       << "          memref.store %c0_i32, %partMeta[%mOff2] : memref<" << metaTotal << "xi32>\n"
       << "          memref.store %c0_i32, %partMeta[%mOff3] : memref<" << metaTotal << "xi32>\n"
       << "          memref.store %c0_i32, %partMeta[%mOff4] : memref<" << metaTotal << "xi32>\n"
       << "        }\n"
       << "      }\n"
       << "      gpu.terminator\n"
       << "    }\n"
       << "    return\n"
       << "  }\n"
       << "}\n";
    return os.str();
  }

  // Stage 2b (large vocabs >= kSampledPartMinVocab): 1-workgroup exact merge over the
  // <= 64*256 (typically ~1,280) pre-filtered ascending-vocab candidates from Stage 2a.
  // Applies exact global min-p, 8-pass radix top-K, tie-overflow verification, softmax,
  // top-P binary search, and Philox multinomial draw — 100% bit-exact with Stage 2.
  static std::string buildSampledSelectMergeMlir(LongType vocabSize) {
    const uint32_t metaTotal = kSampledPartGroups * kSampledPartMetaStride;
    const uint32_t candTotal = kSampledPartGroups * kSampledSmemSurvCap;
    std::ostringstream os;
    os << "module {\n"
       << "  func.func @main(%partMeta: memref<" << metaTotal << "xi32>, "
       << "%partIdx: memref<" << candTotal << "xi64>, "
       << "%partVal: memref<" << candTotal << "xf32>, "
       << "%fParams: memref<16xf32>, "
       << "%iParams: memref<64xi64>, "
       << "%outTok: memref<1xi64>) {\n"
       << "    %c1 = arith.constant 1 : index\n"
       << "    %lx = arith.constant " << kSampledBlockThreads << " : index\n"
       << "    gpu.launch blocks(%bx, %by, %bz) in (%g0 = %c1, %g1 = %c1, %g2 = %c1)\n"
       << "               threads(%tx, %ty, %tz) in (%l0 = %lx, %l1 = %c1, %l2 = %c1) function(@main) {\n"
       << "      %sMax = memref.alloc() : memref<" << kSampledPartGroups << "xf32, 3>\n"
       << "      %sAny = memref.alloc() : memref<" << kSampledPartGroups << "xi32, 3>\n"
       << "      %sCnt = memref.alloc() : memref<" << kSampledPartGroups << "xi32, 3>\n"
       << "      %sOvF = memref.alloc() : memref<" << kSampledPartGroups << "xi32, 3>\n"
       << "      %sOvK = memref.alloc() : memref<" << kSampledPartGroups << "xi32, 3>\n"
       << "      %sHist = memref.alloc() : memref<" << (kSampledBlockThreads * 16) << "xi32, 3>\n"
       << "      %sRadix = memref.alloc() : memref<16xi32, 3>\n"
       << "      %sScalarI32 = memref.alloc() : memref<4xi32, 3>\n"
       << "      %sSurvOff = memref.alloc() : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "      %sSurvIdx = memref.alloc() : memref<" << kSampledSmemSurvCap << "xi64, 3>\n"
       << "      %sSurvW = memref.alloc() : memref<" << kSampledSmemSurvCap << "xf32, 3>\n"
       << "      %c0 = arith.constant 0 : index\n"
       << "      %c1_idx = arith.constant 1 : index\n"
       << "      %c2_idx = arith.constant 2 : index\n"
       << "      %c3_idx = arith.constant 3 : index\n"
       << "      %c4_idx = arith.constant 4 : index\n"
       << "      %c5_idx = arith.constant " << kSampledPartMetaStride << " : index\n"
       << "      %c6_idx = arith.constant 6 : index\n"
       << "      %c16_idx = arith.constant 16 : index\n"
       << "      %c32_idx = arith.constant 32 : index\n"
       << "      %c64_idx = arith.constant " << kSampledPartGroups << " : index\n"
       << "      %c256_idx = arith.constant " << kSampledSmemSurvCap << " : index\n"
       << "      %blockSz = arith.constant " << kSampledBlockThreads << " : index\n"
       << "      %vocabI64 = arith.constant " << vocabSize << " : i64\n"
       << "      %fallbackI64 = arith.constant " << kSampledFallbackSentinel << " : i64\n"
       << "      %c0_i32 = arith.constant 0 : i32\n"
       << "      %c1_i32 = arith.constant 1 : i32\n"
       << "      %c4_i32 = arith.constant 4 : i32\n"
       << "      %c15_i32 = arith.constant 15 : i32\n"
       << "      %c256_i32 = arith.constant " << kSampledSmemSurvCap << " : i32\n"
       << "      %cIntMax = arith.constant 2147483647 : i32\n"
       << "      %signI32 = arith.constant -2147483648 : i32\n"
       << "      %neg1I32 = arith.constant -1 : i32\n"
       << "      %zeroF = arith.constant 0.0 : f32\n"
       << "      %halfF = arith.constant 0.5 : f32\n"
       << "      %oneF = arith.constant 1.0 : f32\n"
       << "      %expFloor = arith.constant -88.0 : f32\n"
       << "      %fltMax = arith.constant 3.4028234663852886e+38 : f32\n"
       << "      %negFltMax = arith.constant -3.4028234663852886e+38 : f32\n"
       << "      %negOne = arith.constant -1.0 : f32\n"
       << "      %sentF32 = arith.divf %negOne, %zeroF : f32\n"
       << "      %invTemp = memref.load %fParams[%c0] : memref<16xf32>\n"
       << "      %topP = memref.load %fParams[%c1_idx] : memref<16xf32>\n"
       << "      %logMinP = memref.load %fParams[%c2_idx] : memref<16xf32>\n"
       << "      %uDraw = memref.load %fParams[%c6_idx] : memref<16xf32>\n"
       << "      %topKI64 = memref.load %iParams[%c0] : memref<64xi64>\n"
       << "      %topKI32 = arith.trunci %topKI64 : i64 to i32\n"
       << "      %minPActI64 = memref.load %iParams[%c3_idx] : memref<64xi64>\n"
       << "      %c0_i64 = arith.constant 0 : i64\n"
       << "      %minPAct = arith.cmpi ne, %minPActI64, %c0_i64 : i64\n"
       << "      %isGrpLane = arith.cmpi ult, %tx, %c64_idx : index\n"
       << "      scf.if %isGrpLane {\n"
       << "        %mBase = arith.muli %tx, %c5_idx : index\n"
       << "        %m1 = arith.addi %mBase, %c1_idx : index\n"
       << "        %m2 = arith.addi %mBase, %c2_idx : index\n"
       << "        %m3 = arith.addi %mBase, %c3_idx : index\n"
       << "        %m4 = arith.addi %mBase, %c4_idx : index\n"
       << "        %gAny = memref.load %partMeta[%mBase] : memref<" << metaTotal << "xi32>\n"
       << "        %gMaxBits = memref.load %partMeta[%m1] : memref<" << metaTotal << "xi32>\n"
       << "        %gMaxF = arith.bitcast %gMaxBits : i32 to f32\n"
       << "        %gCnt = memref.load %partMeta[%m2] : memref<" << metaTotal << "xi32>\n"
       << "        %gOvF = memref.load %partMeta[%m3] : memref<" << metaTotal << "xi32>\n"
       << "        %gOvK = memref.load %partMeta[%m4] : memref<" << metaTotal << "xi32>\n"
       << "        memref.store %gAny, %sAny[%tx] : memref<" << kSampledPartGroups << "xi32, 3>\n"
       << "        memref.store %gMaxF, %sMax[%tx] : memref<" << kSampledPartGroups << "xf32, 3>\n"
       << "        memref.store %gCnt, %sCnt[%tx] : memref<" << kSampledPartGroups << "xi32, 3>\n"
       << "        memref.store %gOvF, %sOvF[%tx] : memref<" << kSampledPartGroups << "xi32, 3>\n"
       << "        memref.store %gOvK, %sOvK[%tx] : memref<" << kSampledPartGroups << "xi32, 3>\n"
       << "      }\n"
       << "      gpu.barrier\n"
       << "      %isT0 = arith.cmpi eq, %tx, %c0 : index\n"
       << "      scf.if %isT0 {\n"
       << "        %gRed:2 = scf.for %g = %c0 to %c64_idx step %c1_idx iter_args(%rMax = %sentF32, %rAny = %c0_i32) -> (f32, i32) {\n"
       << "          %ga = memref.load %sAny[%g] : memref<" << kSampledPartGroups << "xi32, 3>\n"
       << "          %gm = memref.load %sMax[%g] : memref<" << kSampledPartGroups << "xf32, 3>\n"
       << "          %gHas = arith.cmpi ne, %ga, %c0_i32 : i32\n"
       << "          %rNo = arith.cmpi eq, %rAny, %c0_i32 : i32\n"
       << "          %gGt = arith.cmpf ogt, %gm, %rMax : f32\n"
       << "          %tk0 = arith.andi %gHas, %rNo : i1\n"
       << "          %tk1 = arith.andi %gHas, %gGt : i1\n"
       << "          %tk = arith.ori %tk0, %tk1 : i1\n"
       << "          %nMax = arith.select %tk, %gm, %rMax : f32\n"
       << "          %nAny = arith.ori %rAny, %ga : i32\n"
       << "          scf.yield %nMax, %nAny : f32, i32\n"
       << "        }\n"
       << "        %rMaxBits = arith.bitcast %gRed#0 : f32 to i32\n"
       << "        memref.store %rMaxBits, %sScalarI32[%c0] : memref<4xi32, 3>\n"
       << "        memref.store %gRed#1, %sScalarI32[%c1_idx] : memref<4xi32, 3>\n"
       << "      }\n"
       << "      gpu.barrier\n"
       << "      %rawMaxBits = memref.load %sScalarI32[%c0] : memref<4xi32, 3>\n"
       << "      %rawMax = arith.bitcast %rawMaxBits : i32 to f32\n"
       << "      %anyGlobal = memref.load %sScalarI32[%c1_idx] : memref<4xi32, 3>\n"
       << "      %hasAnyGlobal = arith.cmpi ne, %anyGlobal, %c0_i32 : i32\n"
       << "      scf.if %hasAnyGlobal {\n"
       << "        %rmRaw = arith.mulf %rawMax, %invTemp : f32\n"
       << "        %rmHi = arith.cmpf ogt, %rmRaw, %fltMax : f32\n"
       << "        %rmLo = arith.cmpf olt, %rmRaw, %negFltMax : f32\n"
       << "        %rm1 = arith.select %rmHi, %fltMax, %rmRaw : f32\n"
       << "        %rowMax = arith.select %rmLo, %negFltMax, %rm1 : f32\n"
       << "        %histBase = arith.muli %tx, %c16_idx : index\n"
       << "        %gIdxRad = arith.divui %tx, %c2_idx : index\n"
       << "        %halfIdxRad = arith.remui %tx, %c2_idx : index\n"
       << "        %gCntRadI32 = memref.load %sCnt[%gIdxRad] : memref<" << kSampledPartGroups << "xi32, 3>\n"
       << "        %gCntRad = arith.index_cast %gCntRadI32 : i32 to index\n"
       << "        %gBaseRad = arith.muli %gIdxRad, %c256_idx : index\n"
       << "        %c8_idx = arith.constant 8 : index\n"
       << "        %c28_i32 = arith.constant 28 : i32\n"
       << "        %radRes:3 = scf.for %pass = %c0 to %c8_idx step %c1_idx "
       << "iter_args(%kThr = %c0_i32, %rem = %topKI32, %pMask = %c0_i32) -> (i32, i32, i32) {\n"
       << "          %passI32 = arith.index_cast %pass : index to i32\n"
       << "          %pass4 = arith.muli %passI32, %c4_i32 : i32\n"
       << "          %shift = arith.subi %c28_i32, %pass4 : i32\n"
       << "          scf.for %b = %c0 to %c16_idx step %c1_idx {\n"
       << "            %hSlot = arith.addi %histBase, %b : index\n"
       << "            memref.store %c0_i32, %sHist[%hSlot] : memref<" << (kSampledBlockThreads * 16) << "xi32, 3>\n"
       << "          }\n"
       << "          scf.for %k = %halfIdxRad to %gCntRad step %c2_idx {\n"
       << "            %slot = arith.addi %gBaseRad, %k : index\n"
       << "            %vf0 = memref.load %partVal[%slot] : memref<" << candTotal << "xf32>\n"
       << "            %diffMin = arith.subf %vf0, %rawMax : f32\n"
       << "            %keepMin = arith.cmpf oge, %diffMin, %logMinP : f32\n"
       << "            %cTrue = arith.constant true\n"
       << "            %isUnm = arith.select %minPAct, %keepMin, %cTrue : i1\n"
       << "            scf.if %isUnm {\n"
       << "              %tv0 = arith.mulf %vf0, %invTemp : f32\n"
       << "              %tHi = arith.cmpf ogt, %tv0, %fltMax : f32\n"
       << "              %tLo = arith.cmpf olt, %tv0, %negFltMax : f32\n"
       << "              %t1 = arith.select %tHi, %fltMax, %tv0 : f32\n"
       << "              %tv = arith.select %tLo, %negFltMax, %t1 : f32\n"
       << "              %bits = arith.bitcast %tv : f32 to i32\n"
       << "              %isNeg = arith.cmpi slt, %bits, %c0_i32 : i32\n"
       << "              %xMask = arith.select %isNeg, %neg1I32, %signI32 : i32\n"
       << "              %pk = arith.xori %bits, %xMask : i32\n"
       << "              %pref = arith.andi %pk, %pMask : i32\n"
       << "              %pmatch = arith.cmpi eq, %pref, %kThr : i32\n"
       << "              scf.if %pmatch {\n"
       << "                %sh = arith.shrui %pk, %shift : i32\n"
       << "                %nib = arith.andi %sh, %c15_i32 : i32\n"
       << "                %nibIdx = arith.index_cast %nib : i32 to index\n"
       << "                %hSlot = arith.addi %histBase, %nibIdx : index\n"
       << "                %oldC = memref.load %sHist[%hSlot] : memref<" << (kSampledBlockThreads * 16) << "xi32, 3>\n"
       << "                %newC = arith.addi %oldC, %c1_i32 : i32\n"
       << "                memref.store %newC, %sHist[%hSlot] : memref<" << (kSampledBlockThreads * 16) << "xi32, 3>\n"
       << "              }\n"
       << "            }\n"
       << "          }\n"
       << "          gpu.barrier\n"
       << "          %isBinLane = arith.cmpi ult, %tx, %c16_idx : index\n"
       << "          scf.if %isBinLane {\n"
       << "            %binSum = scf.for %t = %c0 to %blockSz step %c1_idx iter_args(%acc = %c0_i32) -> (i32) {\n"
       << "              %tOff = arith.muli %t, %c16_idx : index\n"
       << "              %hSlot = arith.addi %tOff, %tx : index\n"
       << "              %cVal = memref.load %sHist[%hSlot] : memref<" << (kSampledBlockThreads * 16) << "xi32, 3>\n"
       << "              %s2 = arith.addi %acc, %cVal : i32\n"
       << "              scf.yield %s2 : i32\n"
       << "            }\n"
       << "            memref.store %binSum, %sRadix[%tx] : memref<16xi32, 3>\n"
       << "          }\n"
       << "          gpu.barrier\n"
       << "          scf.if %isT0 {\n"
       << "            %pick:3 = scf.for %bi = %c0 to %c16_idx step %c1_idx "
       << "iter_args(%ch = %c0_i32, %rm = %rem, %done = %c0_i32) -> (i32, i32, i32) {\n"
       << "              %revIdx = arith.subi %c16_idx, %c1_idx : index\n"
       << "              %bIdx = arith.subi %revIdx, %bi : index\n"
       << "              %bI32 = arith.index_cast %bIdx : index to i32\n"
       << "              %notDone = arith.cmpi eq, %done, %c0_i32 : i32\n"
       << "              %bCnt = memref.load %sRadix[%bIdx] : memref<16xi32, 3>\n"
       << "              %geRem = arith.cmpi sge, %bCnt, %rm : i32\n"
       << "              %takeNow = arith.andi %notDone, %geRem : i1\n"
       << "              %nCh = arith.select %takeNow, %bI32, %ch : i32\n"
       << "              %nDone = arith.select %takeNow, %c1_i32, %done : i32\n"
       << "              %rmSub = arith.subi %rm, %bCnt : i32\n"
       << "              %doSub = arith.xori %takeNow, %notDone : i1\n"
       << "              %nRm = arith.select %doSub, %rmSub, %rm : i32\n"
       << "              scf.yield %nCh, %nRm, %nDone : i32, i32, i32\n"
       << "            }\n"
       << "            %foundBin = arith.cmpi ne, %pick#2, %c0_i32 : i32\n"
       << "            %chSh = arith.shli %pick#0, %shift : i32\n"
       << "            %nKey0 = arith.ori %kThr, %chSh : i32\n"
       << "            %nKey = arith.select %foundBin, %nKey0, %c0_i32 : i32\n"
       << "            %nRmF = arith.select %foundBin, %pick#1, %cIntMax : i32\n"
       << "            memref.store %nKey, %sScalarI32[%c0] : memref<4xi32, 3>\n"
       << "            memref.store %nRmF, %sScalarI32[%c1_idx] : memref<4xi32, 3>\n"
       << "          }\n"
       << "          gpu.barrier\n"
       << "          %kNext = memref.load %sScalarI32[%c0] : memref<4xi32, 3>\n"
       << "          %rNext = memref.load %sScalarI32[%c1_idx] : memref<4xi32, 3>\n"
       << "          %mBit = arith.shli %c15_i32, %shift : i32\n"
       << "          %mNext = arith.ori %pMask, %mBit : i32\n"
       << "          scf.yield %kNext, %rNext, %mNext : i32, i32, i32\n"
       << "        }\n"
       << "        scf.if %isT0 {\n"
       << "          %minPKey = scf.if %minPAct -> (i32) {\n"
       << "            %mc0 = arith.addf %rawMax, %logMinP : f32\n"
       << "            %mcHi = arith.cmpf ogt, %mc0, %fltMax : f32\n"
       << "            %mcLo = arith.cmpf olt, %mc0, %negFltMax : f32\n"
       << "            %mc1 = arith.select %mcHi, %fltMax, %mc0 : f32\n"
       << "            %mc = arith.select %mcLo, %negFltMax, %mc1 : f32\n"
       << "            %mt0 = arith.mulf %mc, %invTemp : f32\n"
       << "            %mtHi = arith.cmpf ogt, %mt0, %fltMax : f32\n"
       << "            %mtLo = arith.cmpf olt, %mt0, %negFltMax : f32\n"
       << "            %mt1 = arith.select %mtHi, %fltMax, %mt0 : f32\n"
       << "            %mt = arith.select %mtLo, %negFltMax, %mt1 : f32\n"
       << "            %mb = arith.bitcast %mt : f32 to i32\n"
       << "            %mNeg = arith.cmpi slt, %mb, %c0_i32 : i32\n"
       << "            %mXm = arith.select %mNeg, %neg1I32, %signI32 : i32\n"
       << "            %mpk = arith.xori %mb, %mXm : i32\n"
       << "            scf.yield %mpk : i32\n"
       << "          } else {\n"
       << "            scf.yield %c0_i32 : i32\n"
       << "          }\n"
       << "          %anyOv = scf.for %g = %c0 to %c64_idx step %c1_idx iter_args(%ov = %c0_i32) -> (i32) {\n"
       << "            %of = memref.load %sOvF[%g] : memref<" << kSampledPartGroups << "xi32, 3>\n"
       << "            %ok = memref.load %sOvK[%g] : memref<" << kSampledPartGroups << "xi32, 3>\n"
       << "            %hasOf = arith.cmpi ne, %of, %c0_i32 : i32\n"
       << "            %geK = arith.cmpi uge, %ok, %radRes#0 : i32\n"
       << "            %geMin = arith.cmpi uge, %ok, %minPKey : i32\n"
       << "            %cTrueO = arith.constant true\n"
       << "            %minOk = arith.select %minPAct, %geMin, %cTrueO : i1\n"
       << "            %hit0 = arith.andi %hasOf, %geK : i1\n"
       << "            %hit = arith.andi %hit0, %minOk : i1\n"
       << "            %nOv = arith.select %hit, %c1_i32, %ov : i32\n"
       << "            scf.yield %nOv : i32\n"
       << "          }\n"
       << "          memref.store %anyOv, %sScalarI32[%c3_idx] : memref<4xi32, 3>\n"
       << "        }\n"
       << "        gpu.barrier\n"
       << "        %ovGlobal = memref.load %sScalarI32[%c3_idx] : memref<4xi32, 3>\n"
       << "        %hasOvGlobal = arith.cmpi ne, %ovGlobal, %c0_i32 : i32\n"
       << "        scf.if %hasOvGlobal {\n"
       << "          scf.if %isT0 {\n"
       << "            memref.store %fallbackI64, %outTok[%c0] : memref<1xi64>\n"
       << "          }\n"
       << "        } else {\n"
       << "          %gIdx = arith.divui %tx, %c2_idx : index\n"
       << "          %halfIdx = arith.remui %tx, %c2_idx : index\n"
       << "          %gCntI32 = memref.load %sCnt[%gIdx] : memref<" << kSampledPartGroups << "xi32, 3>\n"
       << "          %gCnt = arith.index_cast %gCntI32 : i32 to index\n"
       << "          %kStart0 = arith.muli %halfIdx, %blockSz : index\n"
       << "          %sLtC = arith.cmpi ult, %kStart0, %gCnt : index\n"
       << "          %kStart = arith.select %sLtC, %kStart0, %gCnt : index\n"
       << "          %kEnd0 = arith.addi %kStart0, %blockSz : index\n"
       << "          %eLtC = arith.cmpi ult, %kEnd0, %gCnt : index\n"
       << "          %kEnd = arith.select %eLtC, %kEnd0, %gCnt : index\n"
       << "          %gBase = arith.muli %gIdx, %c256_idx : index\n"
       << "          %localSurv = scf.for %k = %kStart to %kEnd step %c1_idx iter_args(%cnt = %c0_i32) -> (i32) {\n"
       << "            %slot = arith.addi %gBase, %k : index\n"
       << "            %vf0 = memref.load %partVal[%slot] : memref<" << candTotal << "xf32>\n"
       << "            %diffMin = arith.subf %vf0, %rawMax : f32\n"
       << "            %keepMin = arith.cmpf oge, %diffMin, %logMinP : f32\n"
       << "            %cTrueC = arith.constant true\n"
       << "            %isUnm = arith.select %minPAct, %keepMin, %cTrueC : i1\n"
       << "            %tv0 = arith.mulf %vf0, %invTemp : f32\n"
       << "            %tHi = arith.cmpf ogt, %tv0, %fltMax : f32\n"
       << "            %tLo = arith.cmpf olt, %tv0, %negFltMax : f32\n"
       << "            %t1 = arith.select %tHi, %fltMax, %tv0 : f32\n"
       << "            %tv = arith.select %tLo, %negFltMax, %t1 : f32\n"
       << "            %bits = arith.bitcast %tv : f32 to i32\n"
       << "            %isNeg = arith.cmpi slt, %bits, %c0_i32 : i32\n"
       << "            %xMask = arith.select %isNeg, %neg1I32, %signI32 : i32\n"
       << "            %pk = arith.xori %bits, %xMask : i32\n"
       << "            %kOk = arith.cmpi uge, %pk, %radRes#0 : i32\n"
       << "            %surv = arith.andi %isUnm, %kOk : i1\n"
       << "            %cPlus = arith.addi %cnt, %c1_i32 : i32\n"
       << "            %nCnt = arith.select %surv, %cPlus, %cnt : i32\n"
       << "            scf.yield %nCnt : i32\n"
       << "          }\n"
       << "          memref.store %localSurv, %sSurvOff[%tx] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "          gpu.barrier\n"
       << "          scf.if %isT0 {\n"
       << "            %tot = scf.for %t = %c0 to %blockSz step %c1_idx iter_args(%run = %c0_i32) -> (i32) {\n"
       << "              %cT = memref.load %sSurvOff[%t] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "              memref.store %run, %sSurvOff[%t] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "              %nRun = arith.addi %run, %cT : i32\n"
       << "              scf.yield %nRun : i32\n"
       << "            }\n"
       << "            memref.store %tot, %sScalarI32[%c2_idx] : memref<4xi32, 3>\n"
       << "          }\n"
       << "          gpu.barrier\n"
       << "          %totalSurv = memref.load %sScalarI32[%c2_idx] : memref<4xi32, 3>\n"
       << "          %isZeroSurv = arith.cmpi sle, %totalSurv, %c0_i32 : i32\n"
       << "          %fitsCap = arith.cmpi sle, %totalSurv, %c256_i32 : i32\n"
       << "          scf.if %isZeroSurv {\n"
       << "            scf.if %isT0 {\n"
       << "              memref.store %vocabI64, %outTok[%c0] : memref<1xi64>\n"
       << "            }\n"
       << "          } else {\n"
       << "            scf.if %fitsCap {\n"
       << "              %hasLocal = arith.cmpi sgt, %localSurv, %c0_i32 : i32\n"
       << "              scf.if %hasLocal {\n"
       << "                %baseOffI32 = memref.load %sSurvOff[%tx] : memref<" << kSampledBlockThreads << "xi32, 3>\n"
       << "                %baseOff = arith.index_cast %baseOffI32 : i32 to index\n"
       << "                %endDst = scf.for %k = %kStart to %kEnd step %c1_idx iter_args(%dst = %baseOff) -> (index) {\n"
       << "                  %slot = arith.addi %gBase, %k : index\n"
       << "                  %vf0 = memref.load %partVal[%slot] : memref<" << candTotal << "xf32>\n"
       << "                  %diffMin = arith.subf %vf0, %rawMax : f32\n"
       << "                  %keepMin = arith.cmpf oge, %diffMin, %logMinP : f32\n"
       << "                  %cTrueW = arith.constant true\n"
       << "                  %isUnm = arith.select %minPAct, %keepMin, %cTrueW : i1\n"
       << "                  %tv0 = arith.mulf %vf0, %invTemp : f32\n"
       << "                  %tHi = arith.cmpf ogt, %tv0, %fltMax : f32\n"
       << "                  %tLo = arith.cmpf olt, %tv0, %negFltMax : f32\n"
       << "                  %t1 = arith.select %tHi, %fltMax, %tv0 : f32\n"
       << "                  %tv = arith.select %tLo, %negFltMax, %t1 : f32\n"
       << "                  %bits = arith.bitcast %tv : f32 to i32\n"
       << "                  %isNeg = arith.cmpi slt, %bits, %c0_i32 : i32\n"
       << "                  %xMask = arith.select %isNeg, %neg1I32, %signI32 : i32\n"
       << "                  %pk = arith.xori %bits, %xMask : i32\n"
       << "                  %kOk = arith.cmpi uge, %pk, %radRes#0 : i32\n"
       << "                  %surv = arith.andi %isUnm, %kOk : i1\n"
       << "                  %nDst = scf.if %surv -> (index) {\n"
       << "                    %vI64 = memref.load %partIdx[%slot] : memref<" << candTotal << "xi64>\n"
       << "                    %dExp = arith.subf %tv, %rowMax : f32\n"
       << "                    %ltFl = arith.cmpf olt, %dExp, %expFloor : f32\n"
       << "                    %clExp = arith.select %ltFl, %expFloor, %dExp : f32\n"
       << "                    %w = math.exp %clExp : f32\n"
       << "                    memref.store %vI64, %sSurvIdx[%dst] : memref<" << kSampledSmemSurvCap << "xi64, 3>\n"
       << "                    memref.store %w, %sSurvW[%dst] : memref<" << kSampledSmemSurvCap << "xf32, 3>\n"
       << "                    %d1 = arith.addi %dst, %c1_idx : index\n"
       << "                    scf.yield %d1 : index\n"
       << "                  } else {\n"
       << "                    scf.yield %dst : index\n"
       << "                  }\n"
       << "                  scf.yield %nDst : index\n"
       << "                }\n"
       << "              }\n"
       << "              gpu.barrier\n"
       << "              scf.if %isT0 {\n"
       << "                %totIdx = arith.index_cast %totalSurv : i32 to index\n"
       << "                %sumK = scf.for %si = %c0 to %totIdx step %c1_idx iter_args(%s = %zeroF) -> (f32) {\n"
       << "                  %sw = memref.load %sSurvW[%si] : memref<" << kSampledSmemSurvCap << "xf32, 3>\n"
       << "                  %ns = arith.addf %s, %sw : f32\n"
       << "                  scf.yield %ns : f32\n"
       << "                }\n"
       << "                %tpGt0 = arith.cmpf ogt, %topP, %zeroF : f32\n"
       << "                %tpLt1 = arith.cmpf olt, %topP, %oneF : f32\n"
       << "                %skGt0 = arith.cmpf ogt, %sumK, %zeroF : f32\n"
       << "                %doTopP0 = arith.andi %tpGt0, %tpLt1 : i1\n"
       << "                %doTopP = arith.andi %doTopP0, %skGt0 : i1\n"
       << "                %pThr = scf.if %doTopP -> (f32) {\n"
       << "                  %tpTarget = arith.mulf %topP, %sumK : f32\n"
       << "                  %bs:3 = scf.for %it = %c0 to %c32_idx step %c1_idx "
       << "iter_args(%lo = %zeroF, %hi = %oneF, %pt = %zeroF) -> (f32, f32, f32) {\n"
       << "                    %lh = arith.addf %lo, %hi : f32\n"
       << "                    %mid = arith.mulf %lh, %halfF : f32\n"
       << "                    %kept = scf.for %si = %c0 to %totIdx step %c1_idx iter_args(%ks = %zeroF) -> (f32) {\n"
       << "                      %sw = memref.load %sSurvW[%si] : memref<" << kSampledSmemSurvCap << "xf32, 3>\n"
       << "                      %ge = arith.cmpf oge, %sw, %mid : f32\n"
       << "                      %add = arith.addf %ks, %sw : f32\n"
       << "                      %nk = arith.select %ge, %add, %ks : f32\n"
       << "                      scf.yield %nk : f32\n"
       << "                    }\n"
       << "                    %ok = arith.cmpf oge, %kept, %tpTarget : f32\n"
       << "                    %nLo = arith.select %ok, %mid, %lo : f32\n"
       << "                    %nHi = arith.select %ok, %hi, %mid : f32\n"
       << "                    %nPt = arith.select %ok, %mid, %pt : f32\n"
       << "                    scf.yield %nLo, %nHi, %nPt : f32, f32, f32\n"
       << "                  }\n"
       << "                  scf.yield %bs#2 : f32\n"
       << "                } else {\n"
       << "                  scf.yield %zeroF : f32\n"
       << "                }\n"
       << "                %sumFinal = scf.for %si = %c0 to %totIdx step %c1_idx iter_args(%sf = %zeroF) -> (f32) {\n"
       << "                  %sw = memref.load %sSurvW[%si] : memref<" << kSampledSmemSurvCap << "xf32, 3>\n"
       << "                  %ge = arith.cmpf oge, %sw, %pThr : f32\n"
       << "                  %add = arith.addf %sf, %sw : f32\n"
       << "                  %nsf = arith.select %ge, %add, %sf : f32\n"
       << "                  scf.yield %nsf : f32\n"
       << "                }\n"
       << "                %target = arith.mulf %uDraw, %sumFinal : f32\n"
       << "                %draw:4 = scf.for %si = %c0 to %totIdx step %c1_idx "
       << "iter_args(%cum = %zeroF, %picked = %vocabI64, %bestW = %sentF32, %bestI = %vocabI64) -> (f32, i64, f32, i64) {\n"
       << "                  %sw = memref.load %sSurvW[%si] : memref<" << kSampledSmemSurvCap << "xf32, 3>\n"
       << "                  %sIdx = memref.load %sSurvIdx[%si] : memref<" << kSampledSmemSurvCap << "xi64, 3>\n"
       << "                  %ge = arith.cmpf oge, %sw, %pThr : f32\n"
       << "                  %cumAdd = arith.addf %cum, %sw : f32\n"
       << "                  %nCum = arith.select %ge, %cumAdd, %cum : f32\n"
       << "                  %notPicked = arith.cmpi sge, %picked, %vocabI64 : i64\n"
       << "                  %hit = arith.cmpf oge, %nCum, %target : f32\n"
       << "                  %takeDraw0 = arith.andi %ge, %notPicked : i1\n"
       << "                  %takeDraw = arith.andi %takeDraw0, %hit : i1\n"
       << "                  %nPicked = arith.select %takeDraw, %sIdx, %picked : i64\n"
       << "                  %noBest = arith.cmpi sge, %bestI, %vocabI64 : i64\n"
       << "                  %gtB = arith.cmpf ogt, %sw, %bestW : f32\n"
       << "                  %eqB = arith.cmpf oeq, %sw, %bestW : f32\n"
       << "                  %ltI = arith.cmpi slt, %sIdx, %bestI : i64\n"
       << "                  %tieB = arith.andi %eqB, %ltI : i1\n"
       << "                  %cmpB = arith.ori %gtB, %tieB : i1\n"
       << "                  %betB = arith.ori %noBest, %cmpB : i1\n"
       << "                  %takeB = arith.andi %ge, %betB : i1\n"
       << "                  %nBestW = arith.select %takeB, %sw, %bestW : f32\n"
       << "                  %nBestI = arith.select %takeB, %sIdx, %bestI : i64\n"
       << "                  scf.yield %nCum, %nPicked, %nBestW, %nBestI : f32, i64, f32, i64\n"
       << "                }\n"
       << "                %stillNone = arith.cmpi sge, %draw#1, %vocabI64 : i64\n"
       << "                %finalTok = arith.select %stillNone, %draw#3, %draw#1 : i64\n"
       << "                memref.store %finalTok, %outTok[%c0] : memref<1xi64>\n"
       << "              }\n"
       << "            } else {\n"
       << "              scf.if %isT0 {\n"
       << "                memref.store %fallbackI64, %outTok[%c0] : memref<1xi64>\n"
       << "              }\n"
       << "            }\n"
       << "          }\n"
       << "        }\n"
       << "      } else {\n"
       << "        scf.if %isT0 {\n"
       << "          memref.store %vocabI64, %outTok[%c0] : memref<1xi64>\n"
       << "        }\n"
       << "      }\n"
       << "      gpu.terminator\n"
       << "    }\n"
       << "    return\n"
       << "  }\n"
       << "}\n";
    return os.str();
  }

  // Fast 3/4-stage parallel sampled decode path for topK in [1, 256], no typical-p/xtc.
  // Returns true if the replay produced a valid token (or no-candidate V); returns false
  // to fall back cleanly to tokenSamplePolicy (e.g. >256 ties or offline bundle miss).
  bool tryReplayCachedSampled(NDArray* row, NDArray* token, NDArray* history, LongType historyLength,
                              int deviceId, graph::VulkanExecutionStream* stream,
                              const TokenSampleConfig& config, TokenSampleResult* result,
                              LongType& outSampled) {
    const DataType dtype = row->dataType();
    if (dtype != DataType::HALF && dtype != DataType::FLOAT32) return false;
    const LongType vocabSize = row->sizeAt(1);
    if (vocabSize < static_cast<LongType>(kSampledBlockThreads)) return false;
    if (config.temperature <= 0.0) return false;
    if (config.topK <= 0 || config.topK > static_cast<int>(kSampledSmemSurvCap) ||
        config.topK >= vocabSize) {
      return false;
    }
    if ((config.typicalP > 0.0 && config.typicalP < 1.0) || config.xtcProbability > 0.0) return false;
    if (!isDenseCOrder(row) || row->offset() < 0) return false;
    auto* devCtx = graph::VulkanDeviceContext::getContext(deviceId);
    if (devCtx == nullptr || devCtx->isLost()) return false;
    const auto& caps = devCtx->caps();

    const std::vector<LongType> stops = activeStopIds(config, vocabSize);
    if (stops.size() > kSampledMaxStops) return false;

    if (sampledCompileFailed_ && sampledFailedDeviceId_ == deviceId &&
        sampledFailedDtype_ == dtype && sampledFailedVocabSize_ == vocabSize) {
      return false;
    }

    const bool readsHistory =
        historyLength > 0 &&
        (config.repPenalty != 1.0 || config.freqPenalty != 0.0 || config.presPenalty != 0.0);
    ensurePromptBuffer(deviceId, row->getContext(), stream);
    if (readsHistory) {
      seedPromptIds(history, historyLength, stream);
    }

    NDArray::prepareSpecialUse({token}, {row, promptIds_});
    auto& pool = graph::VulkanMemoryPool::getInstance();
    graph::VulkanAllocRecord logitsRec;
    graph::VulkanAllocRecord tokenRec;
    graph::VulkanAllocRecord promptRec;
    VkDeviceSize logitsInterior = 0;
    if (!pool.resolveRecord(sd::graph::dspBuffer(row), logitsRec, logitsInterior) ||
        !pool.queryRecord(sd::graph::dspBuffer(token), tokenRec) ||
        !pool.queryRecord(sd::graph::dspBuffer(promptIds_), promptRec) ||
        logitsRec.buffer == VK_NULL_HANDLE || tokenRec.buffer == VK_NULL_HANDLE ||
        promptRec.buffer == VK_NULL_HANDLE) {
      return false;
    }
    const VkDeviceSize elemBytes = static_cast<VkDeviceSize>(DataTypeUtils::sizeOfElement(dtype));
    const VkDeviceSize rowByteOffset = static_cast<VkDeviceSize>(row->offset()) * elemBytes;
    const VkDeviceSize totalLogitsOffset = logitsInterior + rowByteOffset;
    const VkDeviceSize rowByteSpan = static_cast<VkDeviceSize>(vocabSize) * elemBytes;
    const VkDeviceSize minAlign =
        caps.minStorageBufferOffsetAlignment > 0u
            ? std::max<VkDeviceSize>(4u, caps.minStorageBufferOffsetAlignment)
            : 256u;
    if ((totalLogitsOffset % minAlign) != 0) return false;
    const VkDeviceSize logitsBufTotal =
        logitsRec.bufferSize > 0 ? logitsRec.bufferSize
                                 : ((logitsRec.logicalSize + 3u) & ~static_cast<VkDeviceSize>(3u));
    if (totalLogitsOffset > logitsBufTotal || rowByteSpan > logitsBufTotal - totalLogitsOffset) {
      return false;
    }
    const VkDeviceSize alignedRowSpan = (rowByteSpan + 3u) & ~static_cast<VkDeviceSize>(3u);
    const VkDeviceSize logitsRange = std::min(logitsBufTotal - totalLogitsOffset, alignedRowSpan);
    if (caps.maxStorageBufferRange != 0 && logitsRange > caps.maxStorageBufferRange) {
      return false;
    }

    const bool useF16Radix =
        dtype == DataType::HALF && config.temperature >= 1e-20 && config.temperature <= 1e20;
    const bool needsRebuild =
        sampledHandle_ == nullptr ||
        sampledDeviceId_ != deviceId || sampledDtype_ != dtype ||
        sampledVocabSize_ != vocabSize || sampledF16Radix_ != useF16Radix ||
        sampledLogitsBuf_ != logitsRec.buffer ||
        sampledLogitsOffset_ != totalLogitsOffset ||
        sampledTokenBuf_ != tokenRec.buffer || sampledPromptBuf_ != promptRec.buffer;

    if (needsRebuild) {
      const bool useTwoStageSelect = vocabSize >= kSampledPartMinVocab;
      const uint32_t copyGroups = static_cast<uint32_t>(
          std::min<LongType>(kSampledCopyMaxGroups,
                             (vocabSize + kSampledCopyThreads - 1) / kSampledCopyThreads));
      const bool needScratchRealloc =
          sampledScratch_ == nullptr || sampledFParams_ == nullptr || sampledIParams_ == nullptr ||
          (useTwoStageSelect && (sampledPartMeta_ == nullptr || sampledPartIdx_ == nullptr ||
                                 sampledPartVal_ == nullptr)) ||
          sampledDeviceId_ != deviceId || sampledDtype_ != dtype || sampledVocabSize_ != vocabSize;
      if (sampledHandle_ != nullptr) {
        sampledHandle_->waitForReplayIdle();
      }
      if (sampledDescPool_ != VK_NULL_HANDLE && sampledDevice_ != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(sampledDevice_, sampledDescPool_, nullptr);
        sampledDescPool_ = VK_NULL_HANDLE;
      }
      if (needScratchRealloc) {
        delete sampledScratch_;
        sampledScratch_ = nullptr;
        delete sampledFParams_;
        sampledFParams_ = nullptr;
        delete sampledIParams_;
        sampledIParams_ = nullptr;
        delete sampledPartMeta_;
        sampledPartMeta_ = nullptr;
        delete sampledPartIdx_;
        sampledPartIdx_ = nullptr;
        delete sampledPartVal_;
        sampledPartVal_ = nullptr;
        sampledScratch_ = NDArrayFactory::create(
            'c', std::vector<LongType>{vocabSize}, dtype, row->getContext());
        sampledFParams_ = NDArrayFactory::create(
            'c', std::vector<LongType>{16}, DataType::FLOAT32, row->getContext());
        sampledIParams_ = NDArrayFactory::create(
            'c', std::vector<LongType>{64}, DataType::INT64, row->getContext());
        if (useTwoStageSelect) {
          sampledPartMeta_ = NDArrayFactory::create(
              'c', std::vector<LongType>{static_cast<LongType>(kSampledPartGroups * kSampledPartMetaStride)},
              DataType::INT32, row->getContext());
          sampledPartIdx_ = NDArrayFactory::create(
              'c', std::vector<LongType>{static_cast<LongType>(kSampledPartGroups * kSampledSmemSurvCap)},
              DataType::INT64, row->getContext());
          sampledPartVal_ = NDArrayFactory::create(
              'c', std::vector<LongType>{static_cast<LongType>(kSampledPartGroups * kSampledSmemSurvCap)},
              DataType::FLOAT32, row->getContext());
        }
      }
      if (useTwoStageSelect) {
        NDArray::prepareSpecialUse({sampledScratch_, sampledFParams_, sampledIParams_,
                                    sampledPartMeta_, sampledPartIdx_, sampledPartVal_}, {});
      } else {
        NDArray::prepareSpecialUse({sampledScratch_, sampledFParams_, sampledIParams_}, {});
      }
      graph::VulkanAllocRecord scratchRec;
      graph::VulkanAllocRecord fParamsRec;
      graph::VulkanAllocRecord iParamsRec;
      graph::VulkanAllocRecord partMetaRec;
      graph::VulkanAllocRecord partIdxRec;
      graph::VulkanAllocRecord partValRec;
      if (!pool.queryRecord(sd::graph::dspBuffer(sampledScratch_), scratchRec) ||
          !pool.queryRecord(sd::graph::dspBuffer(sampledFParams_), fParamsRec) ||
          !pool.queryRecord(sd::graph::dspBuffer(sampledIParams_), iParamsRec) ||
          scratchRec.buffer == VK_NULL_HANDLE || fParamsRec.buffer == VK_NULL_HANDLE ||
          iParamsRec.buffer == VK_NULL_HANDLE ||
          (useTwoStageSelect &&
           (!pool.queryRecord(sd::graph::dspBuffer(sampledPartMeta_), partMetaRec) ||
            !pool.queryRecord(sd::graph::dspBuffer(sampledPartIdx_), partIdxRec) ||
            !pool.queryRecord(sd::graph::dspBuffer(sampledPartVal_), partValRec) ||
            partMetaRec.buffer == VK_NULL_HANDLE || partIdxRec.buffer == VK_NULL_HANDLE ||
            partValRec.buffer == VK_NULL_HANDLE))) {
        releaseCachedSampled();
        return false;
      }

      if (sampledHandle_ == nullptr || sampledDeviceId_ != deviceId) {
        delete sampledHandle_;
        sampledHandle_ = new graph::VulkanReplayHandle(deviceId);
      }
      if (!sampledHandle_->beginCapture(stream)) {
        releaseCachedSampled();
        return false;
      }

      const std::string mlirCopy = buildSampledCopyMlir(dtype, vocabSize, copyGroups);
      const std::string mlirPen =
          buildSampledPenaltiesMlir(dtype, vocabSize, kernelspec::kDecodeSamplerHistoryCapacity);
      graph::VulkanResolvedPipeline pCopy;
      graph::VulkanResolvedPipeline pPen;
      graph::VulkanResolvedPipeline pSel;
      graph::VulkanResolvedPipeline pPart;
      graph::VulkanResolvedPipeline pMerge;
      bool pipelinesOk =
          sampledHandle_->acquirePipeline("token_sample_fast_copy", mlirCopy, compilationPolicy_, 0, pCopy) &&
          sampledHandle_->acquirePipeline("token_sample_fast_penalties", mlirPen, compilationPolicy_, 0, pPen) &&
          !pCopy.bufferAddresses && !pPen.bufferAddresses &&
          pCopy.descriptorBindings.size() == 2 && pPen.descriptorBindings.size() == 4;
      if (pipelinesOk) {
        if (useTwoStageSelect) {
          const std::string mlirPart = buildSampledSelectPartMlir(dtype, vocabSize, useF16Radix);
          const std::string mlirMerge = buildSampledSelectMergeMlir(vocabSize);
          const char* partKey = useF16Radix ? "token_sample_fast_select_part_f16r4_v2"
                                            : "token_sample_fast_select_part_v3";
          pipelinesOk =
              sampledHandle_->acquirePipeline(partKey, mlirPart, compilationPolicy_, 0, pPart) &&
              sampledHandle_->acquirePipeline("token_sample_fast_select_merge", mlirMerge, compilationPolicy_, 0, pMerge) &&
              !pPart.bufferAddresses && !pMerge.bufferAddresses &&
              pPart.descriptorBindings.size() == 6 && pMerge.descriptorBindings.size() == 6;
        } else {
          const std::string mlirSel = buildSampledSelectMlir(dtype, vocabSize);
          pipelinesOk =
              sampledHandle_->acquirePipeline("token_sample_fast_select", mlirSel, compilationPolicy_, 0, pSel) &&
              !pSel.bufferAddresses && pSel.descriptorBindings.size() == 4;
        }
      }
      if (!pipelinesOk) {
        sampledHandle_->endCapture(stream);
        releaseCachedSampled();
        sampledCompileFailed_ = true;
        sampledFailedDeviceId_ = deviceId;
        sampledFailedDtype_ = dtype;
        sampledFailedVocabSize_ = vocabSize;
        return false;
      }

      VkDevice dev = sampledHandle_->getDevice();
      VkDescriptorPoolSize poolSize = {};
      poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      poolSize.descriptorCount = useTwoStageSelect ? 18 : 10;
      VkDescriptorPoolCreateInfo poolInfo = {};
      poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
      poolInfo.maxSets = useTwoStageSelect ? 4 : 3;
      poolInfo.poolSizeCount = 1;
      poolInfo.pPoolSizes = &poolSize;
      if (vkCreateDescriptorPool(dev, &poolInfo, nullptr, &sampledDescPool_) != VK_SUCCESS) {
        sampledHandle_->endCapture(stream);
        releaseCachedSampled();
        return false;
      }
      sampledDevice_ = dev;

      VkDescriptorSetLayout layouts[4] = {
          pCopy.descSetLayout, pPen.descSetLayout,
          useTwoStageSelect ? pPart.descSetLayout : pSel.descSetLayout,
          useTwoStageSelect ? pMerge.descSetLayout : VK_NULL_HANDLE};
      VkDescriptorSetAllocateInfo dsAlloc = {};
      dsAlloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
      dsAlloc.descriptorPool = sampledDescPool_;
      dsAlloc.descriptorSetCount = useTwoStageSelect ? 4 : 3;
      dsAlloc.pSetLayouts = layouts;
      VkDescriptorSet sets[4] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
      if (vkAllocateDescriptorSets(dev, &dsAlloc, sets) != VK_SUCCESS) {
        sampledHandle_->endCapture(stream);
        releaseCachedSampled();
        return false;
      }

      auto makeBufInfo = [](const graph::VulkanAllocRecord& rec) -> VkDescriptorBufferInfo {
        VkDescriptorBufferInfo info = {};
        info.buffer = rec.buffer;
        info.offset = 0;
        info.range = rec.bufferSize > 0 ? rec.bufferSize : ((rec.logicalSize + 3u) & ~static_cast<VkDeviceSize>(3u));
        return info;
      };
      VkDescriptorBufferInfo logitsBufInfo = {};
      logitsBufInfo.buffer = logitsRec.buffer;
      logitsBufInfo.offset = totalLogitsOffset;
      logitsBufInfo.range = logitsRange;
      VkDescriptorBufferInfo bCopy[2] = {logitsBufInfo, makeBufInfo(scratchRec)};
      VkDescriptorBufferInfo bPen[4] = {
          makeBufInfo(scratchRec), makeBufInfo(promptRec), makeBufInfo(fParamsRec), makeBufInfo(iParamsRec)};
      VkDescriptorBufferInfo bSel[4] = {
          makeBufInfo(scratchRec), makeBufInfo(fParamsRec), makeBufInfo(iParamsRec), makeBufInfo(tokenRec)};
      VkDescriptorBufferInfo bPart[6] = {
          makeBufInfo(scratchRec), makeBufInfo(fParamsRec), makeBufInfo(iParamsRec),
          makeBufInfo(partMetaRec), makeBufInfo(partIdxRec), makeBufInfo(partValRec)};
      VkDescriptorBufferInfo bMerge[6] = {
          makeBufInfo(partMetaRec), makeBufInfo(partIdxRec), makeBufInfo(partValRec),
          makeBufInfo(fParamsRec), makeBufInfo(iParamsRec), makeBufInfo(tokenRec)};
      VkWriteDescriptorSet writes[18] = {};
      uint32_t wIdx = 0;
      auto pushWrites = [&](VkDescriptorSet dstSet, const std::vector<uint32_t>& bindings,
                            VkDescriptorBufferInfo* infos, uint32_t count) {
        for (uint32_t i = 0; i < count; ++i) {
          writes[wIdx].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
          writes[wIdx].dstSet = dstSet;
          writes[wIdx].dstBinding = bindings[static_cast<size_t>(i)];
          writes[wIdx].descriptorCount = 1;
          writes[wIdx].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
          writes[wIdx].pBufferInfo = &infos[i];
          ++wIdx;
        }
      };
      pushWrites(sets[0], pCopy.descriptorBindings, bCopy, 2);
      pushWrites(sets[1], pPen.descriptorBindings, bPen, 4);
      if (useTwoStageSelect) {
        pushWrites(sets[2], pPart.descriptorBindings, bPart, 6);
        pushWrites(sets[3], pMerge.descriptorBindings, bMerge, 6);
      } else {
        pushWrites(sets[2], pSel.descriptorBindings, bSel, 4);
      }
      vkUpdateDescriptorSets(dev, wIdx, writes, 0, nullptr);

      sampledHandle_->setNextDispatchLabel("token_sample_fast:copy");
      sampledHandle_->recordDispatch(pCopy.pipeline, pCopy.layout, sets[0], copyGroups, 1, 1);
      sampledHandle_->recordComputeBarrier();
      sampledHandle_->setNextDispatchLabel("token_sample_fast:penalties");
      sampledHandle_->recordDispatch(pPen.pipeline, pPen.layout, sets[1], 1, 1, 1);
      sampledHandle_->recordComputeBarrier();
      if (useTwoStageSelect) {
        sampledHandle_->setNextDispatchLabel("token_sample_fast:select_part");
        sampledHandle_->recordDispatch(pPart.pipeline, pPart.layout, sets[2], kSampledPartGroups, 1, 1);
        sampledHandle_->recordComputeBarrier();
        sampledHandle_->setNextDispatchLabel("token_sample_fast:select_merge");
        sampledHandle_->recordDispatch(pMerge.pipeline, pMerge.layout, sets[3], 1, 1, 1);
      } else {
        sampledHandle_->setNextDispatchLabel("token_sample_fast:select");
        sampledHandle_->recordDispatch(pSel.pipeline, pSel.layout, sets[2], 1, 1, 1);
      }
      if (!sampledHandle_->endCapture(stream) || !sampledHandle_->finalize()) {
        releaseCachedSampled();
        return false;
      }

      sampledDeviceId_ = deviceId;
      sampledDtype_ = dtype;
      sampledVocabSize_ = vocabSize;
      sampledF16Radix_ = useF16Radix;
      sampledLogitsBuf_ = logitsRec.buffer;
      sampledLogitsOffset_ = totalLogitsOffset;
      sampledTokenBuf_ = tokenRec.buffer;
      sampledPromptBuf_ = promptRec.buffer;
    }

    // Upload per-step dynamic parameters (bit-exact host Philox draw + penalties/topK/topP/stops).
    const LongType resolvedSeed = resolveTokenSampleSeed(config.seed);
    std::memset(sampledHostFParams_, 0, sizeof(sampledHostFParams_));
    std::memset(sampledHostIParams_, 0, sizeof(sampledHostIParams_));
    sampledHostFParams_[0] = tokenSampleInverseTemperature<float>(config.temperature);
    sampledHostFParams_[1] = static_cast<float>(config.topP);
    sampledHostFParams_[2] =
        config.minP > 0.0 ? std::log(static_cast<float>(config.minP)) : -std::numeric_limits<float>::max();
    sampledHostFParams_[3] = static_cast<float>(readsHistory ? config.repPenalty : 1.0);
    sampledHostFParams_[4] = static_cast<float>(readsHistory ? config.freqPenalty : 0.0);
    sampledHostFParams_[5] = static_cast<float>(readsHistory ? config.presPenalty : 0.0);
    sampledHostFParams_[6] = tokenSampleUniform(resolvedSeed, 0, kTokenSampleDrawTarget);
    sampledHostIParams_[0] = static_cast<LongType>(config.topK);
    sampledHostIParams_[1] = readsHistory ? historyLength : 0;
    sampledHostIParams_[2] = static_cast<LongType>(stops.size());
    sampledHostIParams_[3] = config.minP > 0.0 ? 1 : 0;
    for (size_t i = 0; i < stops.size(); ++i) {
      sampledHostIParams_[4 + i] = stops[i];
    }

    NDArray::prepareSpecialUse({sampledFParams_, sampledIParams_}, {});
    if (!stream->enqueueCopy(sd::graph::dspBuffer(sampledFParams_), sampledHostFParams_,
                             sizeof(sampledHostFParams_), 1) ||
        !stream->enqueueCopy(sd::graph::dspBuffer(sampledIParams_), sampledHostIParams_,
                             sizeof(sampledHostIParams_), 1)) {
      return false;
    }
    NDArray::registerSpecialUse({sampledFParams_, sampledIParams_}, {});

    if (!sampledHandle_->replay(stream)) {
      releaseCachedSampled();
      return false;
    }
    NDArray::registerSpecialUse({token}, {row, promptIds_});

    const LongType candidate = readSampledTokenId(token, context_);
    if (candidate == kSampledFallbackSentinel) {
      return false;
    }
    outSampled = candidate;
    if (result != nullptr) {
      result->selectedBatch = 0;
      result->selectedWindow = 0;
      result->acceptedCount = 1;
      result->parentBeam = 0;
      result->score = 0.0;
    }
    return true;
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

  // The session's [1] INT64 sampled-token output on `deviceId`.
  NDArray* tokenOn(int deviceId, LaunchContext* allocationContext) {
    if (token_ != nullptr && tokenDeviceId_ == deviceId) return token_;
    delete token_;
    token_ = NDArrayFactory::create('c', std::vector<LongType>{1}, DataType::INT64, allocationContext);
    tokenDeviceId_ = deviceId;
    return token_;
  }

  // Stream-ordered -1 fill (all-ones bytes, noHistoryIds' pattern) of the
  // history buffer's ids [from, to). No synchronize.
  void clearPromptIds(LongType from, LongType to, graph::VulkanExecutionStream* stream) {
    if (to <= from) return;
    NDArray::prepareSpecialUse({promptIds_}, {});
    const VkDeviceSize offset = checkedByteCount(from, sizeof(LongType), "decode sampler history offset");
    const VkDeviceSize bytes = checkedByteCount(to - from, sizeof(LongType), "decode sampler history bytes");
    if (!stream->enqueueFill(sd::graph::dspBuffer(promptIds_), 0xFF, bytes, offset)) {
      THROW_EXCEPTION("Vulkan decode sampler could not clear the prompt-id buffer");
    }
    NDArray::registerSpecialUse({promptIds_}, {});
  }

  // The session's fixed-capacity history buffer on `deviceId`, holding -1
  // in every entry past the seeded prefix.
  void ensurePromptBuffer(int deviceId, LaunchContext* allocationContext, graph::VulkanExecutionStream* stream) {
    if (promptIds_ != nullptr && promptDeviceId_ == deviceId) return;
    delete promptIds_;
    promptIds_ = NDArrayFactory::create(
        'c', std::vector<LongType>{1, kernelspec::kDecodeSamplerHistoryCapacity}, DataType::INT64,
        allocationContext);
    promptDeviceId_ = deviceId;
    promptLength_ = 0;
    clearPromptIds(0, kernelspec::kDecodeSamplerHistoryCapacity, stream);
  }

  // Stream-ordered seed of the buffer's prefix with this step's history ids;
  // the entries a shorter history no longer covers return to -1. No
  // synchronize.
  void seedPromptIds(NDArray* history, LongType length, graph::VulkanExecutionStream* stream) {
    clearPromptIds(length, promptLength_, stream);
    promptLength_ = length;
    if (length <= 0) return;
    NDArray::prepareSpecialUse({promptIds_}, {history});
    void* dst = sd::graph::dspBuffer(promptIds_);
    const VkDeviceSize bytes = checkedByteCount(length, sizeof(LongType), "decode sampler history bytes");
    bool copied = false;
    if (history->dataType() == DataType::INT64 && isDenseCOrder(history)) {
      const VkDeviceSize srcOffset =
          checkedByteCount(history->offset(), sizeof(LongType), "decode sampler history offset");
      copied = stream->enqueueCopy(dst, sd::graph::dspBuffer(history), bytes, 3, 0, srcOffset);
    } else {
      // Non-INT64 or non-contiguous history (never the decode loop's own
      // arrays): widen the ids on the host. hostHistory_ is a member, so the
      // staging source outlives the step's readback sync.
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

  LaunchContext* context_;
  const graph::GraphCompilationPolicy compilationPolicy_;
  NDArray* promptIds_ = nullptr;
  int promptDeviceId_ = -1;
  LongType promptLength_ = 0;
  std::vector<LongType> hostHistory_;
  NDArray* token_ = nullptr;
  int tokenDeviceId_ = -1;
  // Cached row view of the caller's logits (rowFor).
  std::vector<NDArray*> rowViews_;
  NDArray* row_ = nullptr;
  NDArray* viewSource_ = nullptr;
  DataBuffer* viewBuffer_ = nullptr;
  const LongType* viewShape_ = nullptr;
  LongType viewOffset_ = 0;
  std::vector<int> transportStopIds_;
  // Persistent cached 2-stage parallel greedy replay state (zero per-token
  // pool alloc/free or command-buffer re-record across decode steps).
  graph::VulkanReplayHandle* greedyHandle_ = nullptr;
  VkDescriptorPool greedyDescPool_ = VK_NULL_HANDLE;
  VkDevice greedyDevice_ = VK_NULL_HANDLE;
  NDArray* greedyPartialVal_ = nullptr;
  NDArray* greedyPartialIdx_ = nullptr;
  int greedyDeviceId_ = -1;
  DataType greedyDtype_ = DataType::UNKNOWN;
  LongType greedyVocabSize_ = 0;
  VkBuffer greedyLogitsBuf_ = VK_NULL_HANDLE;
  VkDeviceSize greedyLogitsOffset_ = 0;
  VkBuffer greedyTokenBuf_ = VK_NULL_HANDLE;
  bool greedyCompileFailed_ = false;
  int greedyFailedDeviceId_ = -1;
  DataType greedyFailedDtype_ = DataType::UNKNOWN;
  LongType greedyFailedVocabSize_ = 0;
  // Persistent cached 3-stage parallel sampled replay state (copy + penalties/stops +
  // 128-thread 4-bit radix top-K + shared-memory survivor compaction + top-P/multinomial).
  graph::VulkanReplayHandle* sampledHandle_ = nullptr;
  VkDescriptorPool sampledDescPool_ = VK_NULL_HANDLE;
  VkDevice sampledDevice_ = VK_NULL_HANDLE;
  NDArray* sampledScratch_ = nullptr;
  NDArray* sampledFParams_ = nullptr;
  NDArray* sampledIParams_ = nullptr;
  NDArray* sampledPartMeta_ = nullptr;
  NDArray* sampledPartIdx_ = nullptr;
  NDArray* sampledPartVal_ = nullptr;
  int sampledDeviceId_ = -1;
  DataType sampledDtype_ = DataType::UNKNOWN;
  LongType sampledVocabSize_ = 0;
  bool sampledF16Radix_ = false;
  VkBuffer sampledLogitsBuf_ = VK_NULL_HANDLE;
  VkDeviceSize sampledLogitsOffset_ = 0;
  VkBuffer sampledTokenBuf_ = VK_NULL_HANDLE;
  VkBuffer sampledPromptBuf_ = VK_NULL_HANDLE;
  bool sampledCompileFailed_ = false;
  int sampledFailedDeviceId_ = -1;
  DataType sampledFailedDtype_ = DataType::UNKNOWN;
  LongType sampledFailedVocabSize_ = 0;
  float sampledHostFParams_[16] = {};
  LongType sampledHostIParams_[64] = {};
};

LongType VulkanDecodeTokenSampler::sample(NDArray* logits, NDArray* history,
                                          const TokenSampleConfig& config, LongType step,
                                          TokenSampleResult* result) {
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

  const LongType historyLength = history == nullptr ? 0 : history->lengthOf();
  if (historyLength > kernelspec::kDecodeSamplerHistoryCapacity) {
    std::ostringstream message;
    message << "Vulkan decode sampler history of " << historyLength
            << " ids exceeds the fixed session capacity of " << kernelspec::kDecodeSamplerHistoryCapacity
            << " ids";
    THROW_EXCEPTION(message.str().c_str());
  }

  NDArray* token = tokenOn(deviceId, row->getContext());
  const int strategy = resolveScalarStrategyVulkan(config);
  LongType sampled = -1;
  bool alreadyRead = false;
  if (strategy == TOKEN_SAMPLE_GREEDY &&
      tryReplayCachedGreedy(row, token, deviceId, stream, config, result)) {
    // Fast path: 2-stage parallel GPU argmax replayed via cached handle.
  } else if (strategy == TOKEN_SAMPLE_SAMPLE &&
             tryReplayCachedSampled(row, token, history, historyLength, deviceId, stream,
                                    config, result, sampled)) {
    // Fast path: 3-stage parallel GPU penalties + 4-bit radix top-K + shmem top-P/multinomial.
    alreadyRead = true;
  } else {
    // Only seed the prompt-id buffer when penalties actually consume history.
    const bool readsHistory =
        strategy == TOKEN_SAMPLE_SAMPLE &&
        (config.repPenalty != 1.0 || config.freqPenalty != 0.0 || config.presPenalty != 0.0);
    NDArray* ids = nullptr;
    if (historyLength > 0 && readsHistory) {
      ensurePromptBuffer(deviceId, row->getContext(), stream);
      seedPromptIds(history, historyLength, stream);
      ids = promptIds_;
    }
    tokenSamplePolicy(row, token, ids, config, result, context_, compilationPolicy_);
  }
  if (!alreadyRead) {
    sampled = readSampledTokenId(token, context_);
  }
  // NO-CANDIDATE TERMINAL (token_sample_semantics.h): kGreedy/kSampleSelect
  // write V when every logit of the row is masked. Same terminal error as the
  // CPU/CUDA autoregressive_decode readback check, raised before the decode
  // loop hands the id to any consumer.
  if (sampled < 0 || sampled >= vocabSize) {
    std::ostringstream message;
    message << "autoregressive_decode: token_sample returned token " << sampled << " at step " << step
            << ", outside [0," << vocabSize << "). "
            << (sampled == vocabSize
                    ? "Every logit in the row is masked (stop suppression or filters left no "
                      "valid candidate); generation cannot continue."
                    : "The Vulkan decode sampler produced an invalid token id.");
    THROW_EXCEPTION(message.str().c_str());
  }
  if (result != nullptr) result->selectedToken = sampled;
  return sampled;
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
      << caps.maxDescriptorSetStorageBuffers << ':'
      // Fields 15-16: the float-controls masks the lowering reads (INC-35b88cdc0bb9).
      << static_cast<unsigned>(caps.denormPreserveMask) << ':'
      << static_cast<unsigned>(caps.signedZeroInfNanPreserveMask);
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
    // CUDA parity: the history seed, the sampler chain and the token readback
    // join ONE queue submission, flushed by the readback's single wait inside
    // sample(); the scope closes after it with nothing pending.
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
