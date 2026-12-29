/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional
 * information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// TritonCpuGraphBackend::compileSegment/executeSegment. obtainProgram's
// Steps 1-2 (per-slot dispatch/admission, then chaining consecutive
// admitted slots into ranges, including the storage-aliasing hazard check
// and the fusion-scoring/env knobs) are TritonSegmentPlanner.h's shared
// dispatchAndAdmitSlots/planCompileSegment -- the exact body
// TritonGraphBackend_compile.cu's CUDA/HIP/Level-Zero backend also calls.
// What stays local to this file is everything that step exists only for a
// target with its own device/compile primitive: TritonCpuTarget::compile's
// JIT (instead of a GPU driver module load), CpuKernelLauncher's host
// argument-table launch (instead of a CUDA driver kernel launch -- no
// device/host buffer split, so no H2D copy and no graph-capture concept),
// and scratch allocated per `executeSegment` call (instead of once at
// compile time, since there is no capture to allocate ahead of).
//

#include <config.h>

#if HAVE_TRITON && HAVE_TRITON_CPU

#include <graph/gpu/TritonCpuGraphBackend.h>
#include <graph/gpu/CpuKernelLauncher.h>
#include <graph/gpu/TritonIRBuilder.h>
#include <graph/gpu/TritonKernelExprLane.h>
#include <graph/gpu/TritonSegmentPlanner.h>
#include <graph/cpu/HostCpuDeviceProfile.h>
#include <array/DataTypeUtils.h>
#include <execution/Threads.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/DspDiagnostics.h>
#include <graph/GraphBackendCommon.h>
#include <graph/kernelspec/CompactionTemplates.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/EmissionEvidence.h>
#include <graph/dispatch/DynamicOutputExtents.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/dispatch/LaneSegmentAdmission.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/dispatch/RuntimeStateStaging.h>
#include <graph/dispatch/ArtifactCacheWitness.h>
#include <graph/dispatch/SegmentEmissionIdentity.h>
#include <graph/gpu/JitArtifactDiskCache.h>
#include <ops/declarable/platform/mkldnn/OneDnnFastConv1d.h>
#include <mlir/runtime/MLIREngine.h>
#include <triton_lowering_abi.h>
#include <system/Environment.h>

#include <triton/Dialect/Triton/IR/Dialect.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Dialect/Arith/IR/Arith.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <list>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace sd {
namespace ops {
namespace platforms {
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN) && !defined(SD_TPU) && \
    ((defined(HAVE_ONEDNN) && HAVE_ONEDNN) || defined(__aarch64__))
bool tryRunOneDnnFast1dConvWithPostAdd3ScaleF32(NDArray* x, NDArray* w, NDArray* bias, NDArray* residual,
                                               NDArray* residual2, NDArray* residual3, NDArray* z,
                                               LongType kW, LongType sW, LongType pW, LongType dW, bool channelsFirst,
                                               int weightLayout, bool applyLeakyRelu, float leakyReluAlpha,
                                               bool applyInputLeakyRelu, float inputLeakyAlpha,
                                               int postScaleMode, float postScaleVal);
#else
inline bool tryRunOneDnnFast1dConvWithPostAdd3ScaleF32(NDArray*, NDArray*, NDArray*, NDArray*, NDArray*, NDArray*,
                                                      NDArray*, LongType, LongType, LongType, LongType, bool, int, bool,
                                                      float, bool, float, int, float) {
  return false;
}
#endif
}  // namespace platforms
#if NOT_EXCLUDED(OP_fused_elementwise_chain)
namespace helpers {
SD_LIB_HIDDEN void fusedUnaryTanhF32(const float* x, float* z, LongType len);
SD_LIB_HIDDEN void fusedUnarySigmoidF32(const float* x, float* z, LongType len);
SD_LIB_HIDDEN void fusedUnaryExpF32(const float* x, float* z, LongType len);
SD_LIB_HIDDEN void fusedUnaryNegF32(const float* x, float* z, LongType len);
SD_LIB_HIDDEN void fusedUnaryPreciseGeluF32(const float* x, float* z, LongType len);
SD_LIB_HIDDEN void fusedUnarySqrtF32(const float* x, float* z, LongType len);
SD_LIB_HIDDEN void fusedUnaryRsqrtF32(const float* x, float* z, LongType len);
SD_LIB_HIDDEN void fusedUnarySquareF32(const float* x, float* z, LongType len);
}  // namespace helpers
#endif
}  // namespace ops
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace graph {

bool lookupOutputAxis1Slice(int outputSlotIdx, sd::LongType& outSliceRow);
void runOnTritonCpuCompileStack(const std::function<void()>& body);
void markTritonCpuLargeStackKernel(const void* fn);
TritonCpuKernel compileTritonCpuKernelWithObj(mlir::ModuleOp module, const std::string& entryPoint,
                                              std::vector<char>* outObjBytes);

namespace {

// A compiled range's bound: large enough that most elementwise/reduction
// chains fuse whole, small enough that one failed LLVM compile of an
// over-grown range is cheap to retry smaller. GPU's own MAX_COMPILABLE_OPS
// (768) is a register-pressure bound that does not apply on a host CPU;
// this is a P0 starting point, not a tuned value (see
// DSP_CPU_CODEGEN_DESIGN.md's P4 tuning phase). Flows into
// DeviceProfile::maxFusedOps below so the shared TritonSegmentPlanner reads
// it as a device fact rather than a constant of its own.
constexpr int kMaxRangeOps = 64;

// The positions one program presents (DeviceProfile::positionsPerProgram). The
// pinned pipeline scalarizes and fully unrolls every tile-wide tensor op
// (TritonCpuTarget.cpp's provenance banner), so the tile is the straight-line
// code each op becomes: the GPU's 1024 made one 3-op tanh map a 67 s LLVM
// materialize. A power of two (tt.make_range); a codegen-cost bound, not a
// tuned value.
constexpr sd::LongType kPositionsPerProgram = 64;

// The one host device this backend registers a DeviceProfile for
// (buildTritonCpuDeviceProfile). Central admission, the compile path and the
// data-dependent-extent protocol (kernelspec::growDataDependentOutputs /
// shrinkDataDependentOutputs re-read the profile by this ordinal) all address
// that profile through this one constant.
constexpr int kTritonCpuDeviceOrdinal = 0;

// Bounded LRU eviction for TritonCpuGraphBackend::cache_: TritonCpuTarget deduplicates
// and shares mlir::ExecutionEngine instances across identical transformer layers, so
// keeping up to 512 segments / 4096 stages prevents 24-layer models (prefill + decode +
// MTP) from thrash-evicting their own layers while still bounding long multi-shape sweeps.
// Active GraphSegments keep their own shared_ptr in SegmentArtifacts::variants, so
// evicting cold entries from the sharing cache never disturbs live plans.
constexpr size_t kMaxCachedSegments = 512;
constexpr size_t kMaxCachedStages = 4096;

struct LruCacheKey {
  int startSlot = 0;
  int endSlot = 0;
  LongType shapeKey = 0;
  size_t segInternalDtypeHash = 0;
  uint64_t dispatchFingerprint = 0;

  bool operator==(const LruCacheKey& other) const {
    return startSlot == other.startSlot && endSlot == other.endSlot && shapeKey == other.shapeKey &&
           segInternalDtypeHash == other.segInternalDtypeHash && dispatchFingerprint == other.dispatchFingerprint;
  }
};

struct LruCacheKeyHash {
  size_t operator()(const LruCacheKey& key) const {
    size_t h = std::hash<int>()(key.startSlot);
    h = h * 31 + std::hash<int>()(key.endSlot);
    h = h * 31 + std::hash<LongType>()(key.shapeKey);
    h = h * 31 + std::hash<size_t>()(key.segInternalDtypeHash);
    h = h * 31 + std::hash<uint64_t>()(key.dispatchFingerprint);
    return h;
  }
};

struct TritonCpuCacheLru {
  struct Entry {
    LruCacheKey key;
    size_t stageCount = 0;
  };
  std::list<Entry> order;
  std::unordered_map<LruCacheKey, std::list<Entry>::iterator, LruCacheKeyHash> pos;
  size_t totalStages = 0;

  void touch(const LruCacheKey& k) {
    auto it = pos.find(k);
    if (it != pos.end()) order.splice(order.begin(), order, it->second);
  }

  void insert(const LruCacheKey& k, size_t stages) {
    auto it = pos.find(k);
    if (it != pos.end()) {
      totalStages -= it->second->stageCount;
      it->second->stageCount = stages;
      totalStages += stages;
      order.splice(order.begin(), order, it->second);
      return;
    }
    order.push_front(Entry{k, stages});
    pos.emplace(k, order.begin());
    totalStages += stages;
  }

  bool popOldest(LruCacheKey& outKey) {
    if (order.empty()) return false;
    const Entry& back = order.back();
    outKey = back.key;
    totalStages -= back.stageCount;
    pos.erase(back.key);
    order.pop_back();
    return true;
  }

  void clear() {
    order.clear();
    pos.clear();
    totalStages = 0;
  }
};

// Guarded by TritonCpuGraphBackend::cacheMtx_ (TritonCpuGraphBackend is a process singleton).
// Immortalized on the heap because ~TritonCpuGraphBackend() calls invalidateCache() during
// static teardown: a function-local static constructed after getInstance() would be destroyed
// first (LIFO) and cause a double-free inside invalidateCache() at process exit.
TritonCpuCacheLru& tritonCpuCacheLru() {
  static auto* state = new TritonCpuCacheLru();
  return *state;
}

std::atomic<uint64_t>& tritonCpuRangeTemplateEpoch() {
  static auto* epoch = new std::atomic<uint64_t>(0);
  return *epoch;
}

// Lazy LLVM-ORC object materialization for disk-cached range templates:
// obtainSegment loads compiled object bytes from JitArtifactDiskCache without
// eagerly running loadCpuObjectIntoJit on steps that executeCompiledSegment
// intercepts via fused native AVX2/NEON/oneDNN fast paths (e.g. 73/80 steps in
// Kokoro vocoder and 23/25 steps in Kokoro decoder). Any stage actually
// dispatched through launchStage materializes its JIT entry once via call_once
// and drops its retained object bytes immediately.
struct LazyCpuKernelState {
  std::vector<char> objBytes;
  std::once_flag once;
  TritonCpuKernel loaded;
  bool ok = false;
  uint8_t tag = 0;
};

std::atomic<bool>& hasLazyCpuKernelsFlag() {
  static auto* flag = new std::atomic<bool>(false);
  return *flag;
}

std::mutex& lazyCpuKernelMtx() {
  static auto* mtx = new std::mutex();
  return *mtx;
}

std::unordered_map<const void*, LazyCpuKernelState*>& lazyCpuKernelMap() {
  static auto* map = new std::unordered_map<const void*, LazyCpuKernelState*>();
  return *map;
}

bool hasValidCpuObjectHeader(const std::vector<char>& bytes) {
#if defined(__APPLE__)
  if (bytes.size() < 4) return false;
  const uint8_t b0 = static_cast<uint8_t>(bytes[0]);
  const uint8_t b1 = static_cast<uint8_t>(bytes[1]);
  const uint8_t b2 = static_cast<uint8_t>(bytes[2]);
  const uint8_t b3 = static_cast<uint8_t>(bytes[3]);
  return (b0 == 0xcfu && b1 == 0xfau && b2 == 0xedu && b3 == 0xfeu) ||
         (b0 == 0xfeu && b1 == 0xedu && b2 == 0xfau && b3 == 0xcfu);
#elif defined(_WIN32)
  return bytes.size() >= 20;
#else
  return bytes.size() >= 4 && bytes[0] == 0x7f && bytes[1] == 'E' && bytes[2] == 'L' && bytes[3] == 'F';
#endif
}

TritonCpuKernel makeLazyTritonCpuKernel(std::vector<char>&& objBytes) {
  auto* st = new LazyCpuKernelState();
  st->objBytes = std::move(objBytes);
  const void* token = &st->tag;
  {
    std::lock_guard<std::mutex> lk(lazyCpuKernelMtx());
    lazyCpuKernelMap().emplace(token, st);
  }
  hasLazyCpuKernelsFlag().store(true, std::memory_order_release);
  std::shared_ptr<void> owner(st, [](void* raw) {
    auto* p = static_cast<LazyCpuKernelState*>(raw);
    {
      std::lock_guard<std::mutex> lk(lazyCpuKernelMtx());
      lazyCpuKernelMap().erase(&p->tag);
    }
    delete p;
  });
  return TritonCpuKernel(std::move(owner), reinterpret_cast<TritonCpuKernel::FnPtr>(&st->tag));
}

bool resolveTritonCpuKernel(const TritonCpuKernel& kernel, TritonCpuKernel& resolvedOut) {
  if (!kernel.isValid()) return false;
  if (!hasLazyCpuKernelsFlag().load(std::memory_order_acquire)) {
    resolvedOut = kernel;
    return true;
  }
  const void* token = reinterpret_cast<const void*>(kernel.function());
  LazyCpuKernelState* st = nullptr;
  {
    std::lock_guard<std::mutex> lk(lazyCpuKernelMtx());
    auto it = lazyCpuKernelMap().find(token);
    if (it != lazyCpuKernelMap().end()) st = it->second;
  }
  if (st == nullptr) {
    resolvedOut = kernel;
    return true;
  }
  std::call_once(st->once, [st]() {
    std::shared_ptr<void> owner;
    void* fn = nullptr;
    const size_t objSize = st->objBytes.size();
    if (sd::mlir_runtime::loadCpuObjectIntoJit(st->objBytes, "__triton_cpu_cached_entry__", owner, fn)) {
      if (objSize >= 65536) markTritonCpuLargeStackKernel(fn);
      st->loaded = TritonCpuKernel(std::move(owner), reinterpret_cast<TritonCpuKernel::FnPtr>(fn));
      st->ok = true;
    }
    std::vector<char>().swap(st->objBytes);
  });
  if (!st->ok || !st->loaded.isValid()) return false;
  resolvedOut = st->loaded;
  return true;
}

bool tritonCpuIsDenseC(NDArray* arr) {
  if (arr == nullptr || arr->lengthOf() == 0) return false;
  const LongType* si = arr->shapeInfo();
  const int r = shape::rank(si);
  const LongType* shp = shape::shapeOf(si);
  const LongType* str = shape::stride(si);
  LongType expected = 1;
  for (int d = r - 1; d >= 0; --d) {
    if (shp[d] > 1) {
      if (str[d] != expected) return false;
      expected *= shp[d];
    }
  }
  return true;
}

bool tritonCpuIsDenseF(NDArray* arr) {
  if (arr == nullptr || arr->lengthOf() == 0) return false;
  const LongType* si = arr->shapeInfo();
  const int r = shape::rank(si);
  const LongType* shp = shape::shapeOf(si);
  const LongType* str = shape::stride(si);
  LongType expected = 1;
  for (int d = 0; d < r; ++d) {
    if (shp[d] > 1) {
      if (str[d] != expected) return false;
      expected *= shp[d];
    }
  }
  return true;
}

uint32_t computeCpuDirectDynamicGridX(int64_t elementCount, uint8_t dynamicShapeMode,
                                      int64_t staticOuterRows, uint8_t gridPolicy) {
  int64_t gridX = 1;
  if (gridPolicy == 1u) {
    if (elementCount <= 2048) {
      gridX = 1;
    } else if (elementCount >= 8192) {
      gridX = std::min<int64_t>(16, (elementCount + 1023) / 1024);
    } else {
      gridX = std::min<int64_t>(8, (elementCount + 1023) / 1024);
    }
  } else if (gridPolicy == 2u) {
    const int64_t maxGrid = (elementCount >= 65536) ? 16 : 8;
    gridX = (elementCount <= 8192) ? 1 : std::min<int64_t>(maxGrid, (elementCount + 4095) / 4096);
  } else {
    gridX = (elementCount <= 8192) ? 1 : std::min<int64_t>(8, (elementCount + 4095) / 4096);
  }
  if (dynamicShapeMode == 2u && staticOuterRows > 0) {
    gridX = std::max<int64_t>(1, std::min<int64_t>(gridX, staticOuterRows));
  }
  return static_cast<uint32_t>(std::max<int64_t>(1, gridX));
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
__attribute__((target("avx2"))) void fusedMeanCenteredVarRowsAvx2(const float* x, float* meanOut, float* diffOut,
                                                                  float* varOut, LongType rowBegin, LongType rowEnd,
                                                                  LongType rowLen) {
  const double invLen = 1.0 / static_cast<double>(rowLen);
  for (LongType r = rowBegin; r < rowEnd; ++r) {
    const float* xr = x + r * rowLen;
    float* dr = diffOut + r * rowLen;

    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    LongType j = 0;
    for (; j + 32 <= rowLen; j += 32) {
      s0 = _mm256_add_ps(s0, _mm256_loadu_ps(xr + j));
      s1 = _mm256_add_ps(s1, _mm256_loadu_ps(xr + j + 8));
      s2 = _mm256_add_ps(s2, _mm256_loadu_ps(xr + j + 16));
      s3 = _mm256_add_ps(s3, _mm256_loadu_ps(xr + j + 24));
    }
    s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    for (; j + 8 <= rowLen; j += 8) {
      s0 = _mm256_add_ps(s0, _mm256_loadu_ps(xr + j));
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, s0);
    double sum = static_cast<double>(tmp[0]) + static_cast<double>(tmp[1]) + static_cast<double>(tmp[2]) +
                 static_cast<double>(tmp[3]) + static_cast<double>(tmp[4]) + static_cast<double>(tmp[5]) +
                 static_cast<double>(tmp[6]) + static_cast<double>(tmp[7]);
    for (; j < rowLen; ++j) sum += static_cast<double>(xr[j]);
    const float mean = static_cast<float>(sum * invLen);
    meanOut[r] = mean;

    const __m256 vMean = _mm256_set1_ps(mean);
    __m256 q0 = _mm256_setzero_ps();
    __m256 q1 = _mm256_setzero_ps();
    __m256 q2 = _mm256_setzero_ps();
    __m256 q3 = _mm256_setzero_ps();
    j = 0;
    for (; j + 32 <= rowLen; j += 32) {
      const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xr + j), vMean);
      const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(xr + j + 8), vMean);
      const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(xr + j + 16), vMean);
      const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(xr + j + 24), vMean);
      _mm256_storeu_ps(dr + j, d0);
      _mm256_storeu_ps(dr + j + 8, d1);
      _mm256_storeu_ps(dr + j + 16, d2);
      _mm256_storeu_ps(dr + j + 24, d3);
      q0 = _mm256_add_ps(q0, _mm256_mul_ps(d0, d0));
      q1 = _mm256_add_ps(q1, _mm256_mul_ps(d1, d1));
      q2 = _mm256_add_ps(q2, _mm256_mul_ps(d2, d2));
      q3 = _mm256_add_ps(q3, _mm256_mul_ps(d3, d3));
    }
    q0 = _mm256_add_ps(_mm256_add_ps(q0, q1), _mm256_add_ps(q2, q3));
    for (; j + 8 <= rowLen; j += 8) {
      const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xr + j), vMean);
      _mm256_storeu_ps(dr + j, d0);
      q0 = _mm256_add_ps(q0, _mm256_mul_ps(d0, d0));
    }
    _mm256_store_ps(tmp, q0);
    double sumSq = static_cast<double>(tmp[0]) + static_cast<double>(tmp[1]) + static_cast<double>(tmp[2]) +
                   static_cast<double>(tmp[3]) + static_cast<double>(tmp[4]) + static_cast<double>(tmp[5]) +
                   static_cast<double>(tmp[6]) + static_cast<double>(tmp[7]);
    for (; j < rowLen; ++j) {
      const float d = xr[j] - mean;
      dr[j] = d;
      sumSq += static_cast<double>(d * d);
    }
    varOut[r] = static_cast<float>(sumSq * invLen);
  }
}
#endif

void fusedMeanCenteredVarRowsPortable(const float* x, float* meanOut, float* diffOut, float* varOut,
                                      LongType rowBegin, LongType rowEnd, LongType rowLen) {
  const double invLen = 1.0 / static_cast<double>(rowLen);
  for (LongType r = rowBegin; r < rowEnd; ++r) {
    const float* xr = x + r * rowLen;
    float* dr = diffOut + r * rowLen;
#if defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);
    LongType j = 0;
    for (; j + 16 <= rowLen; j += 16) {
      s0 = vaddq_f32(s0, vld1q_f32(xr + j));
      s1 = vaddq_f32(s1, vld1q_f32(xr + j + 4));
      s2 = vaddq_f32(s2, vld1q_f32(xr + j + 8));
      s3 = vaddq_f32(s3, vld1q_f32(xr + j + 12));
    }
    s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    for (; j + 4 <= rowLen; j += 4) {
      s0 = vaddq_f32(s0, vld1q_f32(xr + j));
    }
    float tmp[4];
    vst1q_f32(tmp, s0);
    double sum = static_cast<double>(tmp[0]) + static_cast<double>(tmp[1]) + static_cast<double>(tmp[2]) +
                 static_cast<double>(tmp[3]);
    for (; j < rowLen; ++j) sum += static_cast<double>(xr[j]);
    const float mean = static_cast<float>(sum * invLen);
    meanOut[r] = mean;

    const float32x4_t vMean = vdupq_n_f32(mean);
    float32x4_t q0 = vdupq_n_f32(0.0f);
    float32x4_t q1 = vdupq_n_f32(0.0f);
    float32x4_t q2 = vdupq_n_f32(0.0f);
    float32x4_t q3 = vdupq_n_f32(0.0f);
    j = 0;
    for (; j + 16 <= rowLen; j += 16) {
      const float32x4_t d0 = vsubq_f32(vld1q_f32(xr + j), vMean);
      const float32x4_t d1 = vsubq_f32(vld1q_f32(xr + j + 4), vMean);
      const float32x4_t d2 = vsubq_f32(vld1q_f32(xr + j + 8), vMean);
      const float32x4_t d3 = vsubq_f32(vld1q_f32(xr + j + 12), vMean);
      vst1q_f32(dr + j, d0);
      vst1q_f32(dr + j + 4, d1);
      vst1q_f32(dr + j + 8, d2);
      vst1q_f32(dr + j + 12, d3);
      q0 = vaddq_f32(q0, vmulq_f32(d0, d0));
      q1 = vaddq_f32(q1, vmulq_f32(d1, d1));
      q2 = vaddq_f32(q2, vmulq_f32(d2, d2));
      q3 = vaddq_f32(q3, vmulq_f32(d3, d3));
    }
    q0 = vaddq_f32(vaddq_f32(q0, q1), vaddq_f32(q2, q3));
    for (; j + 4 <= rowLen; j += 4) {
      const float32x4_t d0 = vsubq_f32(vld1q_f32(xr + j), vMean);
      vst1q_f32(dr + j, d0);
      q0 = vaddq_f32(q0, vmulq_f32(d0, d0));
    }
    vst1q_f32(tmp, q0);
    double sumSq = static_cast<double>(tmp[0]) + static_cast<double>(tmp[1]) + static_cast<double>(tmp[2]) +
                   static_cast<double>(tmp[3]);
    for (; j < rowLen; ++j) {
      const float d = xr[j] - mean;
      dr[j] = d;
      sumSq += static_cast<double>(d * d);
    }
    varOut[r] = static_cast<float>(sumSq * invLen);
#else
    double sum = 0.0;
    for (LongType j = 0; j < rowLen; ++j) sum += static_cast<double>(xr[j]);
    const float mean = static_cast<float>(sum * invLen);
    meanOut[r] = mean;
    double sumSq = 0.0;
    for (LongType j = 0; j < rowLen; ++j) {
      const float d = xr[j] - mean;
      dr[j] = d;
      sumSq += static_cast<double>(d * d);
    }
    varOut[r] = static_cast<float>(sumSq * invLen);
#endif
  }
}

void runFusedMeanCenteredVarF32(const float* x, float* meanOut, float* diffOut, float* varOut, LongType numRows,
                                LongType rowLen) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2 = __builtin_cpu_supports("avx2");
#else
  constexpr bool useAvx2 = false;
#endif
  const LongType totalElems = numRows * rowLen;
  if (numRows >= 2 && totalElems >= 16384) {
    const int maxThreads = sd::detail::cpuWideSpinPoolMaxThreads();
    const int nTasks = static_cast<int>(std::min<LongType>(
        static_cast<LongType>(maxThreads), std::min<LongType>(numRows, std::max<LongType>(1, totalElems / 8192))));
    if (nTasks >= 2) {
      struct TaskCtx {
        const float* x;
        float* meanOut;
        float* diffOut;
        float* varOut;
        LongType numRows;
        LongType rowLen;
        int nTasks;
        bool useAvx2;
      } ctx{x, meanOut, diffOut, varOut, numRows, rowLen, nTasks, useAvx2};
      auto fn = [](int tid, void* vctx) {
        const auto* c = static_cast<const TaskCtx*>(vctx);
        const LongType r0 = (c->numRows * tid) / c->nTasks;
        const LongType r1 = (c->numRows * (tid + 1)) / c->nTasks;
        if (r0 >= r1) return;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (c->useAvx2) {
          fusedMeanCenteredVarRowsAvx2(c->x, c->meanOut, c->diffOut, c->varOut, r0, r1, c->rowLen);
          return;
        }
#endif
        fusedMeanCenteredVarRowsPortable(c->x, c->meanOut, c->diffOut, c->varOut, r0, r1, c->rowLen);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nTasks, fn, &ctx)) return;
    }
  }
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (useAvx2) {
    fusedMeanCenteredVarRowsAvx2(x, meanOut, diffOut, varOut, 0, numRows, rowLen);
    return;
  }
#endif
  fusedMeanCenteredVarRowsPortable(x, meanOut, diffOut, varOut, 0, numRows, rowLen);
}

bool isSingleLastAxisReduceMean(const NativeSlot& sl, int xRank, NDArray** externalInputs, int numExternalInputs,
                                NDArray** outputSlots, int totalOutputSlots, bool& outKeepDims) {
  if (sl.ident.opName != "reduce_mean" || sl.wiring.numInputs < 1 || sl.wiring.numInputs > 2 ||
      sl.wiring.numOutputs != 1 || sl.wiring.inputSourceIndices == nullptr || sl.wiring.outputSlotIndices == nullptr) {
    return false;
  }
  LongType axis = 0;
  if (sl.wiring.numInputs == 1) {
    if (sl.args.numIArgs != 1 || sl.args.iArgs == nullptr) return false;
    axis = sl.args.iArgs[0];
  } else {
    if (sl.args.numIArgs != 0) return false;
    const int axSrc = sl.wiring.inputSourceIndices[1];
    NDArray* axArr = nullptr;
    if (axSrc < 0) {
      const int extIdx = -(axSrc + 1);
      if (extIdx >= 0 && extIdx < numExternalInputs && externalInputs != nullptr) axArr = externalInputs[extIdx];
    } else if (axSrc < totalOutputSlots && outputSlots != nullptr) {
      axArr = outputSlots[axSrc];
    }
    if (axArr == nullptr || axArr->lengthOf() != 1) return false;
    const DataType dt = axArr->dataType();
    if (dt == DataType::INT64) {
      axis = *static_cast<const int64_t*>(axArr->buffer());
    } else if (dt == DataType::INT32) {
      axis = static_cast<LongType>(*static_cast<const int32_t*>(axArr->buffer()));
    } else {
      return false;
    }
  }
  if (axis != -1 && axis != static_cast<LongType>(xRank - 1)) return false;
  outKeepDims = false;
  if (sl.args.numBArgs > 0 && sl.args.bArgs != nullptr) {
    outKeepDims = sl.args.bArgs[0];
  } else if (sl.args.numTArgs > 0 && sl.args.tArgs != nullptr) {
    outKeepDims = (sl.args.tArgs[0] != 0.0);
  }
  return true;
}

enum class NormParamMode { SCALAR, PER_ROW, PER_COL };

enum class NormEpilogueKind { AFFINE, AFFINE_LEAKY_RELU, AFFINE_SNAKE1D };

bool readScalarFloat(NDArray* arr, float& outVal) {
  if (arr == nullptr || arr->lengthOf() != 1) return false;
  const DataType dt = arr->dataType();
  if (dt == DataType::FLOAT32) {
    outVal = *static_cast<const float*>(arr->buffer());
    return true;
  }
  if (dt == DataType::DOUBLE) {
    outVal = static_cast<float>(*static_cast<const double*>(arr->buffer()));
    return true;
  }
  if (dt == DataType::INT64) {
    outVal = static_cast<float>(*static_cast<const int64_t*>(arr->buffer()));
    return true;
  }
  if (dt == DataType::INT32) {
    outVal = static_cast<float>(*static_cast<const int32_t*>(arr->buffer()));
    return true;
  }
  return false;
}

bool classifyNormParam(NDArray* arr, NDArray* xArr, LongType numRows, LongType rowLen, NormParamMode& mode) {
  if (arr == nullptr || arr->dataType() != DataType::FLOAT32) return false;
  const LongType len = arr->lengthOf();
  if (len == 1) {
    mode = NormParamMode::SCALAR;
    return true;
  }
  auto isPackedC = [](NDArray* a) -> bool {
    if (tritonCpuIsDenseC(a)) return true;
    const int r = a->rankOf();
    LongType expStride = 1;
    for (int d = r - 1; d >= 0; --d) {
      const LongType sz = a->sizeAt(d);
      if (sz <= 1) continue;
      if (a->strideAt(d) != expStride) return false;
      expStride *= sz;
    }
    return true;
  };
  if (!isPackedC(arr)) return false;
  if (len == numRows && arr->rankOf() >= 2 && arr->rankOf() <= xArr->rankOf() && arr->sizeAt(-1) == 1) {
    const int shift = xArr->rankOf() - arr->rankOf();
    bool leadMatch = true;
    for (int d = 0; d < shift; ++d) {
      if (xArr->sizeAt(d) != 1) {
        leadMatch = false;
        break;
      }
    }
    for (int d = 0; leadMatch && d < arr->rankOf() - 1; ++d) {
      if (arr->sizeAt(d) != xArr->sizeAt(shift + d)) {
        leadMatch = false;
        break;
      }
    }
    if (leadMatch) {
      mode = NormParamMode::PER_ROW;
      return true;
    }
  }
  if (len == rowLen && (arr->rankOf() == 1 || arr->sizeAt(-1) == rowLen)) {
    mode = NormParamMode::PER_COL;
    return true;
  }
  return false;
}

bool matchSquareSlot(const NativeSlot& sl, int inSlot, NDArray** externalInputs, int numExternalInputs,
                     NDArray** outputSlots, int totalOutputSlots, int& outInternalUses) {
  const auto& w = sl.wiring;
  if (w.numOutputs != 1 || w.inputSourceIndices == nullptr || w.outputSlotIndices == nullptr) return false;
  if (sl.ident.opName == "square" && w.numInputs == 1 && w.inputSourceIndices[0] == inSlot) {
    outInternalUses = 1;
    return true;
  }
  if (sl.ident.opName == "multiply" && w.numInputs == 2 &&
      w.inputSourceIndices[0] == inSlot && w.inputSourceIndices[1] == inSlot) {
    outInternalUses = 2;
    return true;
  }
  if ((sl.ident.opName == "Pow" || sl.ident.opName == "pow") && w.numInputs >= 1 &&
      w.inputSourceIndices[0] == inSlot) {
    if (w.numInputs == 1 && sl.args.numTArgs >= 1 && sl.args.tArgs != nullptr && sl.args.tArgs[0] == 2.0) {
      outInternalUses = 1;
      return true;
    }
    if (w.numInputs == 2) {
      const int expSrc = w.inputSourceIndices[1];
      NDArray* expArr = nullptr;
      if (expSrc < 0) {
        const int extIdx = -(expSrc + 1);
        if (extIdx >= 0 && extIdx < numExternalInputs && externalInputs != nullptr) expArr = externalInputs[extIdx];
      } else if (expSrc < totalOutputSlots && outputSlots != nullptr) {
        expArr = outputSlots[expSrc];
      }
      float expVal = 0.0f;
      if (readScalarFloat(expArr, expVal) && expVal == 2.0f) {
        outInternalUses = 1;
        return true;
      }
    }
  }
  return false;
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
__attribute__((noinline, target("avx2,fma"))) static __m256 avx2SinSqSlowF32_(__m256 x) {
  alignas(32) float inArr[8];
  alignas(32) float outArr[8];
  _mm256_store_ps(inArr, x);
  for (int k = 0; k < 8; ++k) {
    const float s = std::sin(inArr[k]);
    outArr[k] = s * s;
  }
  return _mm256_load_ps(outArr);
}

__attribute__((always_inline, target("avx2,fma"))) static inline __m256 avx2SinSqF32(__m256 x) {
  const __m256 vSignMask = _mm256_set1_ps(-0.0f);
  const __m256 absX = _mm256_andnot_ps(vSignMask, x);
  const __m256 vLimit = _mm256_set1_ps(8192.0f);
  const int slowMask = _mm256_movemask_ps(_mm256_cmp_ps(absX, vLimit, _CMP_NLE_UQ));
  if (__builtin_expect(slowMask != 0, 0)) {
    return avx2SinSqSlowF32_(x);
  }
  const __m256 v2OverPi = _mm256_set1_ps(0.636619772367581343075535f);
  const __m256 y = _mm256_round_ps(_mm256_mul_ps(x, v2OverPi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256i q = _mm256_cvtps_epi32(y);

  const __m256 dp1 = _mm256_set1_ps(1.5703125f);
  const __m256 dp2 = _mm256_set1_ps(4.837512969970703125e-4f);
  const __m256 dp3 = _mm256_set1_ps(7.549789948768648e-8f);
  __m256 r = _mm256_fnmadd_ps(y, dp1, x);
  r = _mm256_fnmadd_ps(y, dp2, r);
  r = _mm256_fnmadd_ps(y, dp3, r);

  // Single-polynomial Chebyshev-economized Estrin sin^2(r) on r in [-pi/4, pi/4], t = r^2 in [0, pi^2/16]:
  // p(t) = t + t^2 * (c1 + c2*t + c3*t^2 + c4*t^3), max abs err < 1.8e-9 (< 0.03 ULP), zero cancellation near 0.
  // For odd quadrant q, sin^2(x) = cos^2(r) = 1 - p(t) (in [0.5, 1.0], zero cancellation).
  const __m256 t = _mm256_mul_ps(r, r);
  const __m256 t2 = _mm256_mul_ps(t, t);
  const __m256 p01 = _mm256_fmadd_ps(t, _mm256_set1_ps(4.444420073e-2f), _mm256_set1_ps(-3.3333332864e-1f));
  const __m256 p23 = _mm256_fmadd_ps(t, _mm256_set1_ps(1.35919276e-4f), _mm256_set1_ps(-3.17262128e-3f));
  const __m256 p = _mm256_fmadd_ps(t2, _mm256_fmadd_ps(t2, p23, p01), t);
  const __m256 oddMask = _mm256_castsi256_ps(_mm256_slli_epi32(q, 31));
  return _mm256_blendv_ps(p, _mm256_sub_ps(_mm256_set1_ps(1.0f), p), oddMask);
}

__attribute__((always_inline, target("avx2,fma"))) static inline void avx2SinSq2x8F32(
    __m256 x0, __m256 x1, __m256& out0, __m256& out1) {
  const __m256 vSignMask = _mm256_set1_ps(-0.0f);
  const __m256 absX0 = _mm256_andnot_ps(vSignMask, x0);
  const __m256 absX1 = _mm256_andnot_ps(vSignMask, x1);
  const __m256 vLimit = _mm256_set1_ps(8192.0f);
  const __m256 vBad = _mm256_or_ps(_mm256_cmp_ps(absX0, vLimit, _CMP_NLE_UQ),
                                   _mm256_cmp_ps(absX1, vLimit, _CMP_NLE_UQ));
  if (__builtin_expect(_mm256_movemask_ps(vBad) != 0, 0)) {
    out0 = avx2SinSqSlowF32_(x0);
    out1 = avx2SinSqSlowF32_(x1);
    return;
  }
  const __m256 v2OverPi = _mm256_set1_ps(0.636619772367581343075535f);
  const __m256 y0 = _mm256_round_ps(_mm256_mul_ps(x0, v2OverPi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256 y1 = _mm256_round_ps(_mm256_mul_ps(x1, v2OverPi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256i q0 = _mm256_cvtps_epi32(y0);
  const __m256i q1 = _mm256_cvtps_epi32(y1);

  const __m256 dp1 = _mm256_set1_ps(1.5703125f);
  const __m256 dp2 = _mm256_set1_ps(4.837512969970703125e-4f);
  const __m256 dp3 = _mm256_set1_ps(7.549789948768648e-8f);
  __m256 r0 = _mm256_fnmadd_ps(y0, dp1, x0);
  __m256 r1 = _mm256_fnmadd_ps(y1, dp1, x1);
  r0 = _mm256_fnmadd_ps(y0, dp2, r0);
  r1 = _mm256_fnmadd_ps(y1, dp2, r1);
  r0 = _mm256_fnmadd_ps(y0, dp3, r0);
  r1 = _mm256_fnmadd_ps(y1, dp3, r1);

  const __m256 t0 = _mm256_mul_ps(r0, r0);
  const __m256 t1 = _mm256_mul_ps(r1, r1);
  const __m256 t2_0 = _mm256_mul_ps(t0, t0);
  const __m256 t2_1 = _mm256_mul_ps(t1, t1);
  const __m256 kC1 = _mm256_set1_ps(-3.3333332864e-1f);
  const __m256 kC2 = _mm256_set1_ps(4.444420073e-2f);
  const __m256 kC3 = _mm256_set1_ps(-3.17262128e-3f);
  const __m256 kC4 = _mm256_set1_ps(1.35919276e-4f);
  const __m256 vOne = _mm256_set1_ps(1.0f);
  const __m256 p01_0 = _mm256_fmadd_ps(t0, kC2, kC1);
  const __m256 p01_1 = _mm256_fmadd_ps(t1, kC2, kC1);
  const __m256 p23_0 = _mm256_fmadd_ps(t0, kC4, kC3);
  const __m256 p23_1 = _mm256_fmadd_ps(t1, kC4, kC3);
  const __m256 p0 = _mm256_fmadd_ps(t2_0, _mm256_fmadd_ps(t2_0, p23_0, p01_0), t0);
  const __m256 p1 = _mm256_fmadd_ps(t2_1, _mm256_fmadd_ps(t2_1, p23_1, p01_1), t1);
  const __m256 odd0 = _mm256_castsi256_ps(_mm256_slli_epi32(q0, 31));
  const __m256 odd1 = _mm256_castsi256_ps(_mm256_slli_epi32(q1, 31));
  out0 = _mm256_blendv_ps(p0, _mm256_sub_ps(vOne, p0), odd0);
  out1 = _mm256_blendv_ps(p1, _mm256_sub_ps(vOne, p1), odd1);
}

__attribute__((target("avx2,fma"))) void fusedNormEpilogueRowsAvx2(
    const float* x, float* meanOut, float* varOut, float* stdOut, float* finalOut,
    const float* gamma, NormParamMode gammaMode, const float* beta, NormParamMode betaMode,
    const float* alpha, NormParamMode alphaMode, const float* invAlpha, NormParamMode invAlphaMode,
    bool snakeDiv, float eps, float leakyAlpha, NormEpilogueKind epKind,
    LongType rowBegin, LongType rowEnd, LongType rowLen) {
  const double invLen = 1.0 / static_cast<double>(rowLen);
  const __m256 vZero = _mm256_setzero_ps();
  const __m256 vLeaky = _mm256_set1_ps(leakyAlpha);
  const bool perColAffine = (gammaMode == NormParamMode::PER_COL || betaMode == NormParamMode::PER_COL);
  for (LongType r = rowBegin; r < rowEnd; ++r) {
    const float* xr = x + r * rowLen;
    float* outr = finalOut + r * rowLen;

    // Single-pass blocked FP32->FP64 shifted mean + variance: full 8-wide FP32 SIMD (32 floats/iter)
    // flushed to FP64 every 256 floats; falls back to exact 2nd pass only on cancellation.
    const float x0f = (rowLen > 0 && std::isfinite(xr[0])) ? xr[0] : 0.0f;
    const double x0d = static_cast<double>(x0f);
    const __m256 vx0f = _mm256_set1_ps(x0f);
    __m256d sdAcc = _mm256_setzero_pd();
    __m256d sqAcc = _mm256_setzero_pd();
    LongType j = 0;
    constexpr LongType kBlock = 256;
    const LongType vec32End = rowLen & ~static_cast<LongType>(31);
    while (j < vec32End) {
      const LongType blkEnd = std::min(j + kBlock, vec32End);
      __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
      __m256 q0 = _mm256_setzero_ps(), q1 = _mm256_setzero_ps(), q2 = _mm256_setzero_ps(), q3 = _mm256_setzero_ps();
      for (; j < blkEnd; j += 32) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xr + j), vx0f);
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(xr + j + 8), vx0f);
        const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(xr + j + 16), vx0f);
        const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(xr + j + 24), vx0f);
        s0 = _mm256_add_ps(s0, d0);
        s1 = _mm256_add_ps(s1, d1);
        s2 = _mm256_add_ps(s2, d2);
        s3 = _mm256_add_ps(s3, d3);
        q0 = _mm256_fmadd_ps(d0, d0, q0);
        q1 = _mm256_fmadd_ps(d1, d1, q1);
        q2 = _mm256_fmadd_ps(d2, d2, q2);
        q3 = _mm256_fmadd_ps(d3, d3, q3);
      }
      const __m256 sb = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
      const __m256 qb = _mm256_add_ps(_mm256_add_ps(q0, q1), _mm256_add_ps(q2, q3));
      sdAcc = _mm256_add_pd(sdAcc, _mm256_add_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(sb)),
                                                 _mm256_cvtps_pd(_mm256_extractf128_ps(sb, 1))));
      sqAcc = _mm256_add_pd(sqAcc, _mm256_add_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(qb)),
                                                 _mm256_cvtps_pd(_mm256_extractf128_ps(qb, 1))));
    }
    if (j + 8 <= rowLen) {
      __m256 s0 = _mm256_setzero_ps(), q0 = _mm256_setzero_ps();
      for (; j + 8 <= rowLen; j += 8) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xr + j), vx0f);
        s0 = _mm256_add_ps(s0, d0);
        q0 = _mm256_fmadd_ps(d0, d0, q0);
      }
      sdAcc = _mm256_add_pd(sdAcc, _mm256_add_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(s0)),
                                                 _mm256_cvtps_pd(_mm256_extractf128_ps(s0, 1))));
      sqAcc = _mm256_add_pd(sqAcc, _mm256_add_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(q0)),
                                                 _mm256_cvtps_pd(_mm256_extractf128_ps(q0, 1))));
    }
    alignas(32) double tmpD[4];
    _mm256_store_pd(tmpD, sdAcc);
    double sumD = (tmpD[0] + tmpD[1]) + (tmpD[2] + tmpD[3]);
    _mm256_store_pd(tmpD, sqAcc);
    double sumD2 = (tmpD[0] + tmpD[1]) + (tmpD[2] + tmpD[3]);
    for (; j < rowLen; ++j) {
      const double d = static_cast<double>(xr[j]) - x0d;
      sumD += d;
      sumD2 += d * d;
    }
    const double meanD = sumD * invLen;
    const float mean = static_cast<float>(x0d + meanD);
    if (meanOut != nullptr) meanOut[r] = mean;

    const __m256 vMean = _mm256_set1_ps(mean);
    const double meanSqD = sumD2 * invLen;
    const double varRaw = meanSqD - meanD * meanD;
    float var = 0.0f;
    if (__builtin_expect(std::isfinite(sumD) && std::isfinite(sumD2) && sumD2 >= 0.0 &&
                         (sumD2 == 0.0 || varRaw >= 0.05 * meanSqD), 1)) {
      var = static_cast<float>(varRaw > 0.0 ? varRaw : 0.0);
    } else {
      __m256 q0 = _mm256_setzero_ps(), q1 = _mm256_setzero_ps(), q2 = _mm256_setzero_ps(), q3 = _mm256_setzero_ps();
      j = 0;
      for (; j + 32 <= rowLen; j += 32) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xr + j), vMean);
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(xr + j + 8), vMean);
        const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(xr + j + 16), vMean);
        const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(xr + j + 24), vMean);
        q0 = _mm256_fmadd_ps(d0, d0, q0);
        q1 = _mm256_fmadd_ps(d1, d1, q1);
        q2 = _mm256_fmadd_ps(d2, d2, q2);
        q3 = _mm256_fmadd_ps(d3, d3, q3);
      }
      q0 = _mm256_add_ps(_mm256_add_ps(q0, q1), _mm256_add_ps(q2, q3));
      for (; j + 8 <= rowLen; j += 8) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xr + j), vMean);
        q0 = _mm256_fmadd_ps(d0, d0, q0);
      }
      alignas(32) float tmp[8];
      _mm256_store_ps(tmp, q0);
      double sumSq = static_cast<double>(tmp[0]) + static_cast<double>(tmp[1]) + static_cast<double>(tmp[2]) +
                     static_cast<double>(tmp[3]) + static_cast<double>(tmp[4]) + static_cast<double>(tmp[5]) +
                     static_cast<double>(tmp[6]) + static_cast<double>(tmp[7]);
      for (; j < rowLen; ++j) {
        const float d = xr[j] - mean;
        sumSq += static_cast<double>(d * d);
      }
      var = static_cast<float>(sumSq * invLen);
    }
    if (varOut != nullptr) varOut[r] = var;
    const float stdVal = std::sqrt(var + eps);
    if (stdOut != nullptr) stdOut[r] = stdVal;
    const float invStd = 1.0f / stdVal;

    if (epKind == NormEpilogueKind::AFFINE_SNAKE1D && !perColAffine &&
        alphaMode != NormParamMode::PER_COL && invAlphaMode != NormParamMode::PER_COL) {
      const float g = (gammaMode == NormParamMode::PER_ROW) ? gamma[r] : gamma[0];
      const float b = (betaMode == NormParamMode::PER_ROW) ? beta[r] : beta[0];
      const float a = (alphaMode == NormParamMode::PER_ROW) ? alpha[r] : alpha[0];
      const float invA = snakeDiv ? (1.0f / ((invAlphaMode == NormParamMode::PER_ROW) ? invAlpha[r] : invAlpha[0]))
                                  : ((invAlphaMode == NormParamMode::PER_ROW) ? invAlpha[r] : invAlpha[0]);
      const float effScale = invStd * g;
      const __m256 vScale = _mm256_set1_ps(effScale);
      const __m256 vBias = _mm256_set1_ps(b);
      const __m256 vAlpha = _mm256_set1_ps(a);
      const __m256 vInvAlpha = _mm256_set1_ps(invA);
      j = 0;
      for (; j + 16 <= rowLen; j += 16) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xr + j), vMean);
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(xr + j + 8), vMean);
        const __m256 y0 = _mm256_fmadd_ps(d0, vScale, vBias);
        const __m256 y1 = _mm256_fmadd_ps(d1, vScale, vBias);
        __m256 s2_0, s2_1;
        avx2SinSq2x8F32(_mm256_mul_ps(y0, vAlpha), _mm256_mul_ps(y1, vAlpha), s2_0, s2_1);
        _mm256_storeu_ps(outr + j, _mm256_fmadd_ps(s2_0, vInvAlpha, y0));
        _mm256_storeu_ps(outr + j + 8, _mm256_fmadd_ps(s2_1, vInvAlpha, y1));
      }
      for (; j + 8 <= rowLen; j += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(xr + j), vMean);
        const __m256 y = _mm256_fmadd_ps(d, vScale, vBias);
        const __m256 s2 = avx2SinSqF32(_mm256_mul_ps(y, vAlpha));
        _mm256_storeu_ps(outr + j, _mm256_fmadd_ps(s2, vInvAlpha, y));
      }
      for (; j < rowLen; ++j) {
        const float y = (xr[j] - mean) * effScale + b;
        const float s = std::sin(y * a);
        outr[j] = y + (s * s) * invA;
      }
    } else if (epKind == NormEpilogueKind::AFFINE_LEAKY_RELU && !perColAffine) {
      const float g = (gammaMode == NormParamMode::PER_ROW) ? gamma[r] : gamma[0];
      const float b = (betaMode == NormParamMode::PER_ROW) ? beta[r] : beta[0];
      const float effScale = invStd * g;
      const __m256 vScale = _mm256_set1_ps(effScale);
      const __m256 vBias = _mm256_set1_ps(b);
      j = 0;
      for (; j + 16 <= rowLen; j += 16) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xr + j), vMean);
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(xr + j + 8), vMean);
        const __m256 y0 = _mm256_fmadd_ps(d0, vScale, vBias);
        const __m256 y1 = _mm256_fmadd_ps(d1, vScale, vBias);
        const __m256 m0 = _mm256_cmp_ps(y0, vZero, _CMP_LT_OQ);
        const __m256 m1 = _mm256_cmp_ps(y1, vZero, _CMP_LT_OQ);
        _mm256_storeu_ps(outr + j, _mm256_blendv_ps(y0, _mm256_mul_ps(y0, vLeaky), m0));
        _mm256_storeu_ps(outr + j + 8, _mm256_blendv_ps(y1, _mm256_mul_ps(y1, vLeaky), m1));
      }
      for (; j + 8 <= rowLen; j += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(xr + j), vMean);
        const __m256 y = _mm256_fmadd_ps(d, vScale, vBias);
        const __m256 mask = _mm256_cmp_ps(y, vZero, _CMP_LT_OQ);
        const __m256 out = _mm256_blendv_ps(y, _mm256_mul_ps(y, vLeaky), mask);
        _mm256_storeu_ps(outr + j, out);
      }
      for (; j < rowLen; ++j) {
        const float y = (xr[j] - mean) * effScale + b;
        outr[j] = (y < 0.0f) ? (y * leakyAlpha) : y;
      }
    } else {
      const __m256 vInvStd = _mm256_set1_ps(invStd);
      const __m256 vGConst = (gammaMode == NormParamMode::PER_COL) ? vZero
                             : _mm256_set1_ps((gammaMode == NormParamMode::PER_ROW) ? gamma[r] : gamma[0]);
      const __m256 vBConst = (betaMode == NormParamMode::PER_COL) ? vZero
                             : _mm256_set1_ps((betaMode == NormParamMode::PER_ROW) ? beta[r] : beta[0]);
      j = 0;
      for (; j + 8 <= rowLen; j += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(xr + j), vMean);
        const __m256 norm = _mm256_mul_ps(d, vInvStd);
        const __m256 vg = (gammaMode == NormParamMode::PER_COL) ? _mm256_loadu_ps(gamma + j) : vGConst;
        const __m256 vb = (betaMode == NormParamMode::PER_COL) ? _mm256_loadu_ps(beta + j) : vBConst;
        __m256 y = _mm256_fmadd_ps(norm, vg, vb);
        if (epKind == NormEpilogueKind::AFFINE_LEAKY_RELU) {
          const __m256 mask = _mm256_cmp_ps(y, vZero, _CMP_LT_OQ);
          y = _mm256_blendv_ps(y, _mm256_mul_ps(y, vLeaky), mask);
        } else if (epKind == NormEpilogueKind::AFFINE_SNAKE1D) {
          const __m256 va = (alphaMode == NormParamMode::PER_COL) ? _mm256_loadu_ps(alpha + j)
                            : _mm256_set1_ps((alphaMode == NormParamMode::PER_ROW) ? alpha[r] : alpha[0]);
          const __m256 via = (invAlphaMode == NormParamMode::PER_COL) ? _mm256_loadu_ps(invAlpha + j)
                             : _mm256_set1_ps((invAlphaMode == NormParamMode::PER_ROW) ? invAlpha[r] : invAlpha[0]);
          const __m256 s2 = avx2SinSqF32(_mm256_mul_ps(y, va));
          y = snakeDiv ? _mm256_add_ps(y, _mm256_div_ps(s2, via)) : _mm256_fmadd_ps(s2, via, y);
        }
        _mm256_storeu_ps(outr + j, y);
      }
      for (; j < rowLen; ++j) {
        const float g = (gammaMode == NormParamMode::PER_COL) ? gamma[j]
                        : ((gammaMode == NormParamMode::PER_ROW) ? gamma[r] : gamma[0]);
        const float b = (betaMode == NormParamMode::PER_COL) ? beta[j]
                        : ((betaMode == NormParamMode::PER_ROW) ? beta[r] : beta[0]);
        float y = ((xr[j] - mean) * invStd) * g + b;
        if (epKind == NormEpilogueKind::AFFINE_LEAKY_RELU) {
          if (y < 0.0f) y *= leakyAlpha;
        } else if (epKind == NormEpilogueKind::AFFINE_SNAKE1D) {
          const float a = (alphaMode == NormParamMode::PER_COL) ? alpha[j]
                          : ((alphaMode == NormParamMode::PER_ROW) ? alpha[r] : alpha[0]);
          const float ia = (invAlphaMode == NormParamMode::PER_COL) ? invAlpha[j]
                           : ((invAlphaMode == NormParamMode::PER_ROW) ? invAlpha[r] : invAlpha[0]);
          const float s = std::sin(y * a);
          y += snakeDiv ? ((s * s) / ia) : ((s * s) * ia);
        }
        outr[j] = y;
      }
    }
  }
}
#endif

#if defined(__aarch64__)
__attribute__((noinline)) static float32x4_t neonSinSqSlowF32_(float32x4_t x) {
  alignas(16) float in[4], out[4];
  vst1q_f32(in, x);
  for (int i = 0; i < 4; ++i) {
    const float s = std::sin(in[i]);
    out[i] = s * s;
  }
  return vld1q_f32(out);
}

static inline float32x4_t neonSinSqNoCheckF32(float32x4_t x) {
  const float32x4_t vAbs = vabsq_f32(x);
  const float32x4_t vInvPi2 = vdupq_n_f32(0.63661977236758134308f);
  const float32x4_t vPi2Hi = vdupq_n_f32(1.57079637050628662109f);
  const float32x4_t vPi2Lo = vdupq_n_f32(-4.37113900018624283e-8f);
  const float32x4_t vPi2Lo2 = vdupq_n_f32(1.99795946498322e-15f);
  const int32x4_t qInt = vcvtnq_s32_f32(vmulq_f32(vAbs, vInvPi2));
  const float32x4_t qf = vcvtq_f32_s32(qInt);
  float32x4_t r = vfmsq_f32(vAbs, qf, vPi2Hi);
  r = vfmsq_f32(r, qf, vPi2Lo);
  r = vfmsq_f32(r, qf, vPi2Lo2);
  const float32x4_t t = vmulq_f32(r, r);
  const float32x4_t t2 = vmulq_f32(t, t);
  const float32x4_t p01 = vfmaq_f32(vdupq_n_f32(-3.3333332864e-1f), t, vdupq_n_f32(4.444420073e-2f));
  const float32x4_t p23 = vfmaq_f32(vdupq_n_f32(-3.17262128e-3f), t, vdupq_n_f32(1.35919276e-4f));
  const float32x4_t p = vfmaq_f32(t, t2, vfmaq_f32(p01, t2, p23));
  const uint32x4_t useCos = vtstq_u32(vreinterpretq_u32_s32(qInt), vdupq_n_u32(1U));
  return vbslq_f32(useCos, vsubq_f32(vdupq_n_f32(1.0f), p), p);
}

static inline void neonSinSq2x4NoCheckF32(float32x4_t x0, float32x4_t x1, float32x4_t& out0, float32x4_t& out1) {
  const float32x4_t vAbs0 = vabsq_f32(x0);
  const float32x4_t vAbs1 = vabsq_f32(x1);
  const float32x4_t vInvPi2 = vdupq_n_f32(0.63661977236758134308f);
  const float32x4_t vPi2Hi = vdupq_n_f32(1.57079637050628662109f);
  const float32x4_t vPi2Lo = vdupq_n_f32(-4.37113900018624283e-8f);
  const float32x4_t vPi2Lo2 = vdupq_n_f32(1.99795946498322e-15f);
  const int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vAbs0, vInvPi2));
  const int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vAbs1, vInvPi2));
  const float32x4_t qf0 = vcvtq_f32_s32(q0);
  const float32x4_t qf1 = vcvtq_f32_s32(q1);
  float32x4_t r0 = vfmsq_f32(vAbs0, qf0, vPi2Hi);
  float32x4_t r1 = vfmsq_f32(vAbs1, qf1, vPi2Hi);
  r0 = vfmsq_f32(r0, qf0, vPi2Lo);
  r1 = vfmsq_f32(r1, qf1, vPi2Lo);
  r0 = vfmsq_f32(r0, qf0, vPi2Lo2);
  r1 = vfmsq_f32(r1, qf1, vPi2Lo2);
  const float32x4_t t0 = vmulq_f32(r0, r0);
  const float32x4_t t1 = vmulq_f32(r1, r1);
  const float32x4_t t2_0 = vmulq_f32(t0, t0);
  const float32x4_t t2_1 = vmulq_f32(t1, t1);
  const float32x4_t kC1 = vdupq_n_f32(-3.3333332864e-1f);
  const float32x4_t kC2 = vdupq_n_f32(4.444420073e-2f);
  const float32x4_t kC3 = vdupq_n_f32(-3.17262128e-3f);
  const float32x4_t kC4 = vdupq_n_f32(1.35919276e-4f);
  const float32x4_t vOne = vdupq_n_f32(1.0f);
  const float32x4_t p01_0 = vfmaq_f32(kC1, t0, kC2);
  const float32x4_t p01_1 = vfmaq_f32(kC1, t1, kC2);
  const float32x4_t p23_0 = vfmaq_f32(kC3, t0, kC4);
  const float32x4_t p23_1 = vfmaq_f32(kC3, t1, kC4);
  const float32x4_t p0 = vfmaq_f32(t0, t2_0, vfmaq_f32(p01_0, t2_0, p23_0));
  const float32x4_t p1 = vfmaq_f32(t1, t2_1, vfmaq_f32(p01_1, t2_1, p23_1));
  const uint32x4_t uOne = vdupq_n_u32(1U);
  out0 = vbslq_f32(vtstq_u32(vreinterpretq_u32_s32(q0), uOne), vsubq_f32(vOne, p0), p0);
  out1 = vbslq_f32(vtstq_u32(vreinterpretq_u32_s32(q1), uOne), vsubq_f32(vOne, p1), p1);
}

static inline float32x4_t neonSinSqF32(float32x4_t x) {
  const float32x4_t vAbs = vabsq_f32(x);
  // vcleq_f32(vAbs, 8192.0f) is all-ones iff every lane is finite and |x| <= 8192.0f (false on NaN/Inf/>8192).
  const uint32x4_t vOk = vcleq_f32(vAbs, vdupq_n_f32(8192.0f));
  if (__builtin_expect(vminvq_u32(vOk) != 0xFFFFFFFFU, 0)) {
    return neonSinSqSlowF32_(x);
  }
  return neonSinSqNoCheckF32(x);
}

static inline void neonSinSq2x4F32(float32x4_t x0, float32x4_t x1, float32x4_t& out0, float32x4_t& out1) {
  const float32x4_t vAbs0 = vabsq_f32(x0);
  const float32x4_t vAbs1 = vabsq_f32(x1);
  const float32x4_t vLim = vdupq_n_f32(8192.0f);
  const uint32x4_t vOk = vandq_u32(vcleq_f32(vAbs0, vLim), vcleq_f32(vAbs1, vLim));
  if (__builtin_expect(vminvq_u32(vOk) != 0xFFFFFFFFU, 0)) {
    out0 = neonSinSqSlowF32_(x0);
    out1 = neonSinSqSlowF32_(x1);
    return;
  }
  neonSinSq2x4NoCheckF32(x0, x1, out0, out1);
}

// Dedicated leaf helper for range-proven ARM64 NEON InstanceNorm+Snake1D rows:
// zero per-iter range/NaN checks, zero vminvq horizontal stalls, zero slow-path call ABI clobbers,
// and parallel u = x * (scale * a) + (bias * a) alongside y = x * scale + bias.
__attribute__((noinline)) static void fusedNormSnake1dRowFastNeon_(
    const float* __restrict xr, float* __restrict outr, LongType rowLen,
    float scale, float bias, float a, float invA) {
  const float scaleA = scale * a;
  const float biasA = bias * a;
  const float32x4_t vScale = vdupq_n_f32(scale);
  const float32x4_t vBias = vdupq_n_f32(bias);
  const float32x4_t vScaleA = vdupq_n_f32(scaleA);
  const float32x4_t vBiasA = vdupq_n_f32(biasA);
  const float32x4_t vInvAlpha = vdupq_n_f32(invA);
  LongType j = 0;
  for (; j + 8 <= rowLen; j += 8) {
    const float32x4_t x0 = vld1q_f32(xr + j);
    const float32x4_t x1 = vld1q_f32(xr + j + 4);
    const float32x4_t y0 = vfmaq_f32(vBias, x0, vScale);
    const float32x4_t y1 = vfmaq_f32(vBias, x1, vScale);
    const float32x4_t u0 = vfmaq_f32(vBiasA, x0, vScaleA);
    const float32x4_t u1 = vfmaq_f32(vBiasA, x1, vScaleA);
    float32x4_t s2_0, s2_1;
    neonSinSq2x4NoCheckF32(u0, u1, s2_0, s2_1);
    const float32x4_t o0 = vfmaq_f32(y0, s2_0, vInvAlpha);
    const float32x4_t o1 = vfmaq_f32(y1, s2_1, vInvAlpha);
    vst1q_f32(outr + j, o0);
    vst1q_f32(outr + j + 4, o1);
  }
  for (; j + 4 <= rowLen; j += 4) {
    const float32x4_t x0 = vld1q_f32(xr + j);
    const float32x4_t y = vfmaq_f32(vBias, x0, vScale);
    const float32x4_t u = vfmaq_f32(vBiasA, x0, vScaleA);
    const float32x4_t s2 = neonSinSqNoCheckF32(u);
    const float32x4_t o0 = vfmaq_f32(y, s2, vInvAlpha);
    vst1q_f32(outr + j, o0);
  }
  for (; j < rowLen; ++j) {
    const float y = xr[j] * scale + bias;
    const float s = std::sin(y * a);
    outr[j] = y + (s * s) * invA;
  }
}

void fusedNormEpilogueRowsNeon(
    const float* __restrict x, float* __restrict meanOut, float* __restrict varOut,
    float* __restrict stdOut, float* __restrict finalOut,
    const float* __restrict gamma, NormParamMode gammaMode,
    const float* __restrict beta, NormParamMode betaMode,
    const float* __restrict alpha, NormParamMode alphaMode,
    const float* __restrict invAlpha, NormParamMode invAlphaMode,
    bool snakeDiv, float eps, float leakyAlpha, NormEpilogueKind epKind,
    LongType rBegin, LongType rEnd, LongType rowLen) {
  const double invLen = 1.0 / static_cast<double>(rowLen);
  const bool rowConstParams = (gammaMode != NormParamMode::PER_COL && betaMode != NormParamMode::PER_COL &&
                               (epKind != NormEpilogueKind::AFFINE_SNAKE1D ||
                                (alphaMode != NormParamMode::PER_COL && invAlphaMode != NormParamMode::PER_COL)));
  const float32x4_t vZero = vdupq_n_f32(0.0f);
  const float32x4_t vLeaky = vdupq_n_f32(leakyAlpha);
  for (LongType r = rBegin; r < rEnd; ++r) {
    const float* __restrict xr = x + r * rowLen;
    float* __restrict outr = finalOut + r * rowLen;
    const float x0f = (rowLen > 0 && std::isfinite(xr[0])) ? xr[0] : 0.0f;
    const double x0d = static_cast<double>(x0f);
    const float32x4_t vx0f = vdupq_n_f32(x0f);
    float64x2_t sdAcc = vdupq_n_f64(0.0);
    float64x2_t sqAcc = vdupq_n_f64(0.0);
    LongType j = 0;
    constexpr LongType kBlock = 128;
    const LongType vec16End = rowLen & ~static_cast<LongType>(15);
    while (j < vec16End) {
      const LongType blkEnd = std::min(j + kBlock, vec16End);
      float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f), s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
      float32x4_t q0 = vdupq_n_f32(0.0f), q1 = vdupq_n_f32(0.0f), q2 = vdupq_n_f32(0.0f), q3 = vdupq_n_f32(0.0f);
      for (; j < blkEnd; j += 16) {
        const float32x4_t d0 = vsubq_f32(vld1q_f32(xr + j), vx0f);
        const float32x4_t d1 = vsubq_f32(vld1q_f32(xr + j + 4), vx0f);
        const float32x4_t d2 = vsubq_f32(vld1q_f32(xr + j + 8), vx0f);
        const float32x4_t d3 = vsubq_f32(vld1q_f32(xr + j + 12), vx0f);
        s0 = vaddq_f32(s0, d0);
        s1 = vaddq_f32(s1, d1);
        s2 = vaddq_f32(s2, d2);
        s3 = vaddq_f32(s3, d3);
        q0 = vfmaq_f32(q0, d0, d0);
        q1 = vfmaq_f32(q1, d1, d1);
        q2 = vfmaq_f32(q2, d2, d2);
        q3 = vfmaq_f32(q3, d3, d3);
      }
      const float32x4_t sb = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
      const float32x4_t qb = vaddq_f32(vaddq_f32(q0, q1), vaddq_f32(q2, q3));
      sdAcc = vaddq_f64(sdAcc, vaddq_f64(vcvt_f64_f32(vget_low_f32(sb)), vcvt_f64_f32(vget_high_f32(sb))));
      sqAcc = vaddq_f64(sqAcc, vaddq_f64(vcvt_f64_f32(vget_low_f32(qb)), vcvt_f64_f32(vget_high_f32(qb))));
    }
    if (j + 4 <= rowLen) {
      float32x4_t s0 = vdupq_n_f32(0.0f), q0 = vdupq_n_f32(0.0f);
      for (; j + 4 <= rowLen; j += 4) {
        const float32x4_t d0 = vsubq_f32(vld1q_f32(xr + j), vx0f);
        s0 = vaddq_f32(s0, d0);
        q0 = vfmaq_f32(q0, d0, d0);
      }
      sdAcc = vaddq_f64(sdAcc, vaddq_f64(vcvt_f64_f32(vget_low_f32(s0)), vcvt_f64_f32(vget_high_f32(s0))));
      sqAcc = vaddq_f64(sqAcc, vaddq_f64(vcvt_f64_f32(vget_low_f32(q0)), vcvt_f64_f32(vget_high_f32(q0))));
    }
    double sumD = vaddvq_f64(sdAcc);
    double sumD2 = vaddvq_f64(sqAcc);
    for (; j < rowLen; ++j) {
      const double d = static_cast<double>(xr[j]) - x0d;
      sumD += d;
      sumD2 += d * d;
    }
    const double meanD = sumD * invLen;
    const float mean = static_cast<float>(x0d + meanD);
    if (meanOut != nullptr) meanOut[r] = mean;

    const float32x4_t vMean = vdupq_n_f32(mean);
    const double meanSqD = sumD2 * invLen;
    const double varRaw = meanSqD - meanD * meanD;
    float var = 0.0f;
    if (__builtin_expect(std::isfinite(sumD) && std::isfinite(sumD2) && sumD2 >= 0.0 &&
                         (sumD2 == 0.0 || varRaw >= 0.05 * meanSqD), 1)) {
      var = static_cast<float>(varRaw > 0.0 ? varRaw : 0.0);
    } else {
      float32x4_t vacc0 = vdupq_n_f32(0.0f), vacc1 = vdupq_n_f32(0.0f);
      float32x4_t vacc2 = vdupq_n_f32(0.0f), vacc3 = vdupq_n_f32(0.0f);
      j = 0;
      for (; j + 16 <= rowLen; j += 16) {
        const float32x4_t d0 = vsubq_f32(vld1q_f32(xr + j), vMean);
        const float32x4_t d1 = vsubq_f32(vld1q_f32(xr + j + 4), vMean);
        const float32x4_t d2 = vsubq_f32(vld1q_f32(xr + j + 8), vMean);
        const float32x4_t d3 = vsubq_f32(vld1q_f32(xr + j + 12), vMean);
        vacc0 = vfmaq_f32(vacc0, d0, d0);
        vacc1 = vfmaq_f32(vacc1, d1, d1);
        vacc2 = vfmaq_f32(vacc2, d2, d2);
        vacc3 = vfmaq_f32(vacc3, d3, d3);
      }
      vacc0 = vaddq_f32(vaddq_f32(vacc0, vacc1), vaddq_f32(vacc2, vacc3));
      for (; j + 4 <= rowLen; j += 4) {
        const float32x4_t d = vsubq_f32(vld1q_f32(xr + j), vMean);
        vacc0 = vfmaq_f32(vacc0, d, d);
      }
      double vsum = static_cast<double>(vaddvq_f32(vacc0));
      for (; j < rowLen; ++j) {
        const float d = xr[j] - mean;
        vsum += static_cast<double>(d * d);
      }
      var = static_cast<float>(vsum * invLen);
    }
    if (varOut != nullptr) varOut[r] = var;
    const float sdVal = std::sqrt(var + eps);
    if (stdOut != nullptr) stdOut[r] = sdVal;
    const float invStd = 1.0f / sdVal;

    if (rowConstParams) {
      const float g = (gammaMode == NormParamMode::SCALAR) ? gamma[0] : gamma[r];
      const float b = (betaMode == NormParamMode::SCALAR) ? beta[0] : beta[r];
      const float scale = invStd * g;
      const float bias = b - mean * scale;
      const float32x4_t vScale = vdupq_n_f32(scale);
      const float32x4_t vBias = vdupq_n_f32(bias);
      j = 0;
      if (epKind == NormEpilogueKind::AFFINE) {
        for (; j + 8 <= rowLen; j += 8) {
          vst1q_f32(outr + j, vfmaq_f32(vBias, vld1q_f32(xr + j), vScale));
          vst1q_f32(outr + j + 4, vfmaq_f32(vBias, vld1q_f32(xr + j + 4), vScale));
        }
        for (; j + 4 <= rowLen; j += 4) {
          vst1q_f32(outr + j, vfmaq_f32(vBias, vld1q_f32(xr + j), vScale));
        }
        for (; j < rowLen; ++j) outr[j] = xr[j] * scale + bias;
      } else if (epKind == NormEpilogueKind::AFFINE_LEAKY_RELU) {
        for (; j + 8 <= rowLen; j += 8) {
          const float32x4_t y0 = vfmaq_f32(vBias, vld1q_f32(xr + j), vScale);
          const float32x4_t y1 = vfmaq_f32(vBias, vld1q_f32(xr + j + 4), vScale);
          vst1q_f32(outr + j, vbslq_f32(vcgeq_f32(y0, vZero), y0, vmulq_f32(y0, vLeaky)));
          vst1q_f32(outr + j + 4, vbslq_f32(vcgeq_f32(y1, vZero), y1, vmulq_f32(y1, vLeaky)));
        }
        for (; j + 4 <= rowLen; j += 4) {
          const float32x4_t y = vfmaq_f32(vBias, vld1q_f32(xr + j), vScale);
          const uint32x4_t pos = vcgeq_f32(y, vZero);
          vst1q_f32(outr + j, vbslq_f32(pos, y, vmulq_f32(y, vLeaky)));
        }
        for (; j < rowLen; ++j) {
          const float y = xr[j] * scale + bias;
          outr[j] = (y >= 0.0f) ? y : (y * leakyAlpha);
        }
      } else {
        const float a = (alphaMode == NormParamMode::SCALAR) ? alpha[0] : alpha[r];
        const float invA = snakeDiv ? (1.0f / ((invAlphaMode == NormParamMode::SCALAR) ? invAlpha[0] : invAlpha[r]))
                                    : ((invAlphaMode == NormParamMode::SCALAR) ? invAlpha[0] : invAlpha[r]);
        const double maxAbsD = (std::isfinite(sumD2) && sumD2 >= 0.0) ? std::sqrt(sumD2) : 1e30;
        const double maxAbsU = ((maxAbsD + std::fabs(meanD)) * std::fabs(static_cast<double>(scale)) +
                                std::fabs(static_cast<double>(b))) *
                               std::fabs(static_cast<double>(a));
        const double maxAbsXA =
            (std::fabs(x0d) + maxAbsD) * std::fabs(static_cast<double>(scale)) * std::fabs(static_cast<double>(a));
        if (__builtin_expect(std::isfinite(sumD) && std::isfinite(sumD2) && sumD2 >= 0.0 &&
                                 std::isfinite(scale) && std::isfinite(bias) && std::isfinite(a) &&
                                 std::isfinite(invA) && maxAbsU <= 8190.0 && maxAbsXA <= 8190.0,
                             1)) {
          fusedNormSnake1dRowFastNeon_(xr, outr, rowLen, scale, bias, a, invA);
        } else {
          const float32x4_t vAlpha = vdupq_n_f32(a);
          const float32x4_t vInvAlpha = vdupq_n_f32(invA);
          for (; j + 8 <= rowLen; j += 8) {
            const float32x4_t y0 = vfmaq_f32(vBias, vld1q_f32(xr + j), vScale);
            const float32x4_t y1 = vfmaq_f32(vBias, vld1q_f32(xr + j + 4), vScale);
            float32x4_t s2_0, s2_1;
            neonSinSq2x4F32(vmulq_f32(y0, vAlpha), vmulq_f32(y1, vAlpha), s2_0, s2_1);
            const float32x4_t o0 = vfmaq_f32(y0, s2_0, vInvAlpha);
            const float32x4_t o1 = vfmaq_f32(y1, s2_1, vInvAlpha);
            vst1q_f32(outr + j, o0);
            vst1q_f32(outr + j + 4, o1);
          }
          for (; j + 4 <= rowLen; j += 4) {
            const float32x4_t y = vfmaq_f32(vBias, vld1q_f32(xr + j), vScale);
            const float32x4_t s2 = neonSinSqF32(vmulq_f32(y, vAlpha));
            const float32x4_t o0 = vfmaq_f32(y, s2, vInvAlpha);
            vst1q_f32(outr + j, o0);
          }
          for (; j < rowLen; ++j) {
            const float y = xr[j] * scale + bias;
            const float s = std::sin(y * a);
            outr[j] = y + (s * s) * invA;
          }
        }
      }
    } else {
      const float32x4_t vInvStd = vdupq_n_f32(invStd);
      const float gRow = (gammaMode == NormParamMode::SCALAR) ? gamma[0] : (gammaMode == NormParamMode::PER_ROW ? gamma[r] : 0.0f);
      const float bRow = (betaMode == NormParamMode::SCALAR) ? beta[0] : (betaMode == NormParamMode::PER_ROW ? beta[r] : 0.0f);
      const float aRow = (epKind == NormEpilogueKind::AFFINE_SNAKE1D)
                             ? ((alphaMode == NormParamMode::SCALAR) ? alpha[0] : (alphaMode == NormParamMode::PER_ROW ? alpha[r] : 0.0f))
                             : 0.0f;
      const float iaRow = (epKind == NormEpilogueKind::AFFINE_SNAKE1D)
                              ? ((invAlphaMode == NormParamMode::SCALAR) ? invAlpha[0]
                                                                         : (invAlphaMode == NormParamMode::PER_ROW ? invAlpha[r] : 0.0f))
                              : 0.0f;
      const float32x4_t vGRow = vdupq_n_f32(gRow);
      const float32x4_t vBRow = vdupq_n_f32(bRow);
      const float32x4_t vARow = vdupq_n_f32(aRow);
      const float32x4_t vIARow = vdupq_n_f32(iaRow);
      j = 0;
      for (; j + 4 <= rowLen; j += 4) {
        const float32x4_t vg = (gammaMode == NormParamMode::PER_COL) ? vld1q_f32(gamma + j) : vGRow;
        const float32x4_t vb = (betaMode == NormParamMode::PER_COL) ? vld1q_f32(beta + j) : vBRow;
        const float32x4_t diff = vsubq_f32(vld1q_f32(xr + j), vMean);
        const float32x4_t y = vfmaq_f32(vb, vmulq_f32(diff, vInvStd), vg);
        if (epKind == NormEpilogueKind::AFFINE) {
          vst1q_f32(outr + j, y);
        } else if (epKind == NormEpilogueKind::AFFINE_LEAKY_RELU) {
          const uint32x4_t pos = vcgeq_f32(y, vZero);
          vst1q_f32(outr + j, vbslq_f32(pos, y, vmulq_f32(y, vLeaky)));
        } else {
          const float32x4_t va = (alphaMode == NormParamMode::PER_COL) ? vld1q_f32(alpha + j) : vARow;
          const float32x4_t via = (invAlphaMode == NormParamMode::PER_COL) ? vld1q_f32(invAlpha + j) : vIARow;
          const float32x4_t s2 = neonSinSqF32(vmulq_f32(y, va));
          vst1q_f32(outr + j, snakeDiv ? vaddq_f32(y, vdivq_f32(s2, via)) : vfmaq_f32(y, s2, via));
        }
      }
      for (; j < rowLen; ++j) {
        const float g = (gammaMode == NormParamMode::PER_COL) ? gamma[j] : gRow;
        const float b = (betaMode == NormParamMode::PER_COL) ? beta[j] : bRow;
        const float y = ((xr[j] - mean) * invStd) * g + b;
        if (epKind == NormEpilogueKind::AFFINE) {
          outr[j] = y;
        } else if (epKind == NormEpilogueKind::AFFINE_LEAKY_RELU) {
          outr[j] = (y >= 0.0f) ? y : (y * leakyAlpha);
        } else {
          const float a = (alphaMode == NormParamMode::PER_COL) ? alpha[j] : aRow;
          const float ia = (invAlphaMode == NormParamMode::PER_COL) ? invAlpha[j] : iaRow;
          const float s = std::sin(y * a);
          const float s2 = s * s;
          outr[j] = y + (snakeDiv ? (s2 / ia) : (s2 * ia));
        }
      }
    }
  }
}
#endif

void fusedNormEpilogueRowsPortable(
    const float* x, float* meanOut, float* varOut, float* stdOut, float* finalOut,
    const float* gamma, NormParamMode gammaMode, const float* beta, NormParamMode betaMode,
    const float* alpha, NormParamMode alphaMode, const float* invAlpha, NormParamMode invAlphaMode,
    bool snakeDiv, float eps, float leakyAlpha, NormEpilogueKind epKind,
    LongType rowBegin, LongType rowEnd, LongType rowLen) {
  const double invLen = 1.0 / static_cast<double>(rowLen);
  for (LongType r = rowBegin; r < rowEnd; ++r) {
    const float* xr = x + r * rowLen;
    float* outr = finalOut + r * rowLen;
    double sum = 0.0;
    for (LongType j = 0; j < rowLen; ++j) sum += static_cast<double>(xr[j]);
    const float mean = static_cast<float>(sum * invLen);
    if (meanOut != nullptr) meanOut[r] = mean;
    double sumSq = 0.0;
    for (LongType j = 0; j < rowLen; ++j) {
      const float d = xr[j] - mean;
      sumSq += static_cast<double>(d * d);
    }
    const float var = static_cast<float>(sumSq * invLen);
    if (varOut != nullptr) varOut[r] = var;
    const float stdVal = std::sqrt(var + eps);
    if (stdOut != nullptr) stdOut[r] = stdVal;
    const float invStd = 1.0f / stdVal;
    for (LongType j = 0; j < rowLen; ++j) {
      const float g = (gammaMode == NormParamMode::PER_COL) ? gamma[j]
                      : ((gammaMode == NormParamMode::PER_ROW) ? gamma[r] : gamma[0]);
      const float b = (betaMode == NormParamMode::PER_COL) ? beta[j]
                      : ((betaMode == NormParamMode::PER_ROW) ? beta[r] : beta[0]);
      float y = ((xr[j] - mean) * invStd) * g + b;
      if (epKind == NormEpilogueKind::AFFINE_LEAKY_RELU) {
        if (y < 0.0f) y *= leakyAlpha;
      } else if (epKind == NormEpilogueKind::AFFINE_SNAKE1D) {
        const float a = (alphaMode == NormParamMode::PER_COL) ? alpha[j]
                        : ((alphaMode == NormParamMode::PER_ROW) ? alpha[r] : alpha[0]);
        const float ia = (invAlphaMode == NormParamMode::PER_COL) ? invAlpha[j]
                         : ((invAlphaMode == NormParamMode::PER_ROW) ? invAlpha[r] : invAlpha[0]);
        const float s = std::sin(y * a);
        y += snakeDiv ? ((s * s) / ia) : ((s * s) * ia);
      }
      outr[j] = y;
    }
  }
}

void runFusedNormEpilogueF32(
    const float* x, float* meanOut, float* varOut, float* stdOut, float* finalOut,
    const float* gamma, NormParamMode gammaMode, const float* beta, NormParamMode betaMode,
    const float* alpha, NormParamMode alphaMode, const float* invAlpha, NormParamMode invAlphaMode,
    bool snakeDiv, float eps, float leakyAlpha, NormEpilogueKind epKind,
    LongType numRows, LongType rowLen) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  constexpr bool useAvx2 = false;
#endif
  const LongType totalElems = numRows * rowLen;
  if (numRows >= 2 && totalElems >= 16384) {
    const int maxThreads = sd::detail::cpuWideSpinPoolMaxThreads();
    const int nTasks = static_cast<int>(std::min<LongType>(
        static_cast<LongType>(maxThreads), std::min<LongType>(numRows, std::max<LongType>(1, totalElems / 8192))));
    if (nTasks >= 2) {
      struct TaskCtx {
        const float* x;
        float* meanOut;
        float* varOut;
        float* stdOut;
        float* finalOut;
        const float* gamma;
        NormParamMode gammaMode;
        const float* beta;
        NormParamMode betaMode;
        const float* alpha;
        NormParamMode alphaMode;
        const float* invAlpha;
        NormParamMode invAlphaMode;
        bool snakeDiv;
        float eps;
        float leakyAlpha;
        NormEpilogueKind epKind;
        LongType numRows;
        LongType rowLen;
        int nTasks;
        bool useAvx2;
      } ctx{x, meanOut, varOut, stdOut, finalOut, gamma, gammaMode, beta, betaMode, alpha, alphaMode, invAlpha,
            invAlphaMode, snakeDiv, eps, leakyAlpha, epKind, numRows, rowLen, nTasks, useAvx2};
      auto fn = [](int tid, void* vctx) {
        const auto* c = static_cast<const TaskCtx*>(vctx);
        const LongType r0 = (c->numRows * tid) / c->nTasks;
        const LongType r1 = (c->numRows * (tid + 1)) / c->nTasks;
        if (r0 >= r1) return;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (c->useAvx2) {
          fusedNormEpilogueRowsAvx2(c->x, c->meanOut, c->varOut, c->stdOut, c->finalOut,
                                    c->gamma, c->gammaMode, c->beta, c->betaMode,
                                    c->alpha, c->alphaMode, c->invAlpha, c->invAlphaMode,
                                    c->snakeDiv, c->eps, c->leakyAlpha, c->epKind, r0, r1, c->rowLen);
          return;
        }
#elif defined(__aarch64__)
        fusedNormEpilogueRowsNeon(c->x, c->meanOut, c->varOut, c->stdOut, c->finalOut,
                                  c->gamma, c->gammaMode, c->beta, c->betaMode,
                                  c->alpha, c->alphaMode, c->invAlpha, c->invAlphaMode,
                                  c->snakeDiv, c->eps, c->leakyAlpha, c->epKind, r0, r1, c->rowLen);
        return;
#endif
        fusedNormEpilogueRowsPortable(c->x, c->meanOut, c->varOut, c->stdOut, c->finalOut,
                                      c->gamma, c->gammaMode, c->beta, c->betaMode,
                                      c->alpha, c->alphaMode, c->invAlpha, c->invAlphaMode,
                                      c->snakeDiv, c->eps, c->leakyAlpha, c->epKind, r0, r1, c->rowLen);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nTasks, fn, &ctx)) return;
    }
  }
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (useAvx2) {
    fusedNormEpilogueRowsAvx2(x, meanOut, varOut, stdOut, finalOut, gamma, gammaMode, beta, betaMode,
                              alpha, alphaMode, invAlpha, invAlphaMode, snakeDiv, eps, leakyAlpha, epKind,
                              0, numRows, rowLen);
    return;
  }
#elif defined(__aarch64__)
  fusedNormEpilogueRowsNeon(x, meanOut, varOut, stdOut, finalOut, gamma, gammaMode, beta, betaMode,
                            alpha, alphaMode, invAlpha, invAlphaMode, snakeDiv, eps, leakyAlpha, epKind,
                            0, numRows, rowLen);
  return;
#endif
  fusedNormEpilogueRowsPortable(x, meanOut, varOut, stdOut, finalOut, gamma, gammaMode, beta, betaMode,
                                alpha, alphaMode, invAlpha, invAlphaMode, snakeDiv, eps, leakyAlpha, epKind,
                                0, numRows, rowLen);
}

// Single-pass L1-resident AVX2/NEON/portable kernel for standalone compiled Snake1D chains:
//   [add(x0, x1) [+ add(..., x2)]] [scale] [affine(gamma, beta)] -> y + sin(y * alpha)^2 * invAlpha (or / ia)
// Replaces scalar libm sinf inside Triton CPU LLVM JIT (~644 us/call -> ~85 us/call on Kokoro vocoder).
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
__attribute__((target("avx2,fma")))
void fusedPrefixSnake1dRowsAvx2(
    const float* x0, const float* x1, const float* x2,
    float* saveSum1, float* saveSum2, float* saveY, float* finalOut,
    int preScaleMode, float preScaleVal,
    const float* gamma, NormParamMode gammaMode, const float* beta, NormParamMode betaMode,
    const float* alpha, NormParamMode alphaMode, const float* invAlpha, NormParamMode invAlphaMode,
    bool snakeDiv, LongType rowBegin, LongType rowEnd, LongType rowLen) {
  const float preScaleMul = (preScaleMode == 1) ? preScaleVal : ((preScaleMode == 2) ? (1.0f / preScaleVal) : 1.0f);
  const __m256 vPreScale = _mm256_set1_ps(preScaleMul);
  const bool perColAny =
      (gamma != nullptr && gammaMode == NormParamMode::PER_COL) ||
      (beta != nullptr && betaMode == NormParamMode::PER_COL) ||
      alphaMode == NormParamMode::PER_COL || invAlphaMode == NormParamMode::PER_COL;
  const bool hasExtraSaves = (saveSum1 != nullptr || saveSum2 != nullptr || saveY != nullptr);
  for (LongType r = rowBegin; r < rowEnd; ++r) {
    const LongType off = r * rowLen;
    const float* r0 = x0 + off;
    const float* r1 = x1 != nullptr ? (x1 + off) : nullptr;
    const float* r2 = x2 != nullptr ? (x2 + off) : nullptr;
    float* s1Out = saveSum1 != nullptr ? (saveSum1 + off) : nullptr;
    float* s2Out = saveSum2 != nullptr ? (saveSum2 + off) : nullptr;
    float* syOut = saveY != nullptr ? (saveY + off) : nullptr;
    float* outr = finalOut + off;
    const float gRow = (gamma == nullptr) ? 1.0f : ((gammaMode == NormParamMode::PER_ROW) ? gamma[r] : gamma[0]);
    const float bRow = (beta == nullptr) ? 0.0f : ((betaMode == NormParamMode::PER_ROW) ? beta[r] : beta[0]);
    const float aRow = (alphaMode == NormParamMode::PER_ROW) ? alpha[r] : alpha[0];
    const float iaRow = (invAlphaMode == NormParamMode::PER_ROW) ? invAlpha[r] : invAlpha[0];
    if (!perColAny && !hasExtraSaves) {
      const float effMul = preScaleMul * gRow;
      const bool needAffine = (preScaleMode != 0 || gamma != nullptr || beta != nullptr);
      const float effInvA = snakeDiv ? (1.0f / iaRow) : iaRow;
      const __m256 vMul = _mm256_set1_ps(effMul);
      const __m256 vAdd = _mm256_set1_ps(bRow);
      const __m256 vAlpha = _mm256_set1_ps(aRow);
      const __m256 vInvAlpha = _mm256_set1_ps(effInvA);
      LongType j = 0;
      for (; j + 16 <= rowLen; j += 16) {
        __m256 y0 = _mm256_loadu_ps(r0 + j);
        __m256 y1 = _mm256_loadu_ps(r0 + j + 8);
        if (r1 != nullptr) {
          y0 = _mm256_add_ps(y0, _mm256_loadu_ps(r1 + j));
          y1 = _mm256_add_ps(y1, _mm256_loadu_ps(r1 + j + 8));
        }
        if (r2 != nullptr) {
          y0 = _mm256_add_ps(y0, _mm256_loadu_ps(r2 + j));
          y1 = _mm256_add_ps(y1, _mm256_loadu_ps(r2 + j + 8));
        }
        if (needAffine) {
          y0 = _mm256_fmadd_ps(y0, vMul, vAdd);
          y1 = _mm256_fmadd_ps(y1, vMul, vAdd);
        }
        __m256 s2_0, s2_1;
        avx2SinSq2x8F32(_mm256_mul_ps(y0, vAlpha), _mm256_mul_ps(y1, vAlpha), s2_0, s2_1);
        _mm256_storeu_ps(outr + j, _mm256_fmadd_ps(s2_0, vInvAlpha, y0));
        _mm256_storeu_ps(outr + j + 8, _mm256_fmadd_ps(s2_1, vInvAlpha, y1));
      }
      for (; j + 8 <= rowLen; j += 8) {
        __m256 y = _mm256_loadu_ps(r0 + j);
        if (r1 != nullptr) y = _mm256_add_ps(y, _mm256_loadu_ps(r1 + j));
        if (r2 != nullptr) y = _mm256_add_ps(y, _mm256_loadu_ps(r2 + j));
        if (needAffine) y = _mm256_fmadd_ps(y, vMul, vAdd);
        const __m256 s2 = avx2SinSqF32(_mm256_mul_ps(y, vAlpha));
        _mm256_storeu_ps(outr + j, _mm256_fmadd_ps(s2, vInvAlpha, y));
      }
      for (; j < rowLen; ++j) {
        float y = r0[j];
        if (r1 != nullptr) y += r1[j];
        if (r2 != nullptr) y += r2[j];
        if (needAffine) y = y * effMul + bRow;
        const float s = std::sin(y * aRow);
        outr[j] = y + (s * s) * effInvA;
      }
      continue;
    }
    const __m256 vGRow = _mm256_set1_ps(gRow);
    const __m256 vBRow = _mm256_set1_ps(bRow);
    const __m256 vARow = _mm256_set1_ps(aRow);
    const bool invRowConst = (invAlphaMode != NormParamMode::PER_COL);
    const __m256 vEffIARow = _mm256_set1_ps(snakeDiv ? (1.0f / iaRow) : iaRow);
    LongType j = 0;
    for (; j + 8 <= rowLen; j += 8) {
      __m256 y = _mm256_loadu_ps(r0 + j);
      if (r1 != nullptr) {
        y = _mm256_add_ps(y, _mm256_loadu_ps(r1 + j));
        if (s1Out != nullptr) _mm256_storeu_ps(s1Out + j, y);
      }
      if (r2 != nullptr) {
        y = _mm256_add_ps(y, _mm256_loadu_ps(r2 + j));
        if (s2Out != nullptr) _mm256_storeu_ps(s2Out + j, y);
      }
      if (preScaleMode != 0) {
        y = _mm256_mul_ps(y, vPreScale);
      }
      if (gamma != nullptr) {
        const __m256 vg = (gammaMode == NormParamMode::PER_COL) ? _mm256_loadu_ps(gamma + j) : vGRow;
        if (beta != nullptr) {
          const __m256 vb = (betaMode == NormParamMode::PER_COL) ? _mm256_loadu_ps(beta + j) : vBRow;
          y = _mm256_fmadd_ps(y, vg, vb);
        } else {
          y = _mm256_mul_ps(y, vg);
        }
      } else if (beta != nullptr) {
        const __m256 vb = (betaMode == NormParamMode::PER_COL) ? _mm256_loadu_ps(beta + j) : vBRow;
        y = _mm256_add_ps(y, vb);
      }
      if (syOut != nullptr) _mm256_storeu_ps(syOut + j, y);
      const __m256 va = (alphaMode == NormParamMode::PER_COL) ? _mm256_loadu_ps(alpha + j) : vARow;
      const __m256 s2 = avx2SinSqF32(_mm256_mul_ps(y, va));
      if (invRowConst) {
        _mm256_storeu_ps(outr + j, _mm256_fmadd_ps(s2, vEffIARow, y));
      } else {
        const __m256 via = _mm256_loadu_ps(invAlpha + j);
        _mm256_storeu_ps(outr + j, snakeDiv ? _mm256_add_ps(y, _mm256_div_ps(s2, via)) : _mm256_fmadd_ps(s2, via, y));
      }
    }
    for (; j < rowLen; ++j) {
      float y = r0[j];
      if (r1 != nullptr) {
        y += r1[j];
        if (s1Out != nullptr) s1Out[j] = y;
      }
      if (r2 != nullptr) {
        y += r2[j];
        if (s2Out != nullptr) s2Out[j] = y;
      }
      if (preScaleMode == 1) y *= preScaleVal;
      else if (preScaleMode == 2) y /= preScaleVal;
      if (gamma != nullptr) y *= (gammaMode == NormParamMode::PER_COL) ? gamma[j] : gRow;
      if (beta != nullptr) y += (betaMode == NormParamMode::PER_COL) ? beta[j] : bRow;
      if (syOut != nullptr) syOut[j] = y;
      const float a = (alphaMode == NormParamMode::PER_COL) ? alpha[j] : aRow;
      const float ia = (invAlphaMode == NormParamMode::PER_COL) ? invAlpha[j] : iaRow;
      const float s = std::sin(y * a);
      const float s2 = s * s;
      outr[j] = y + (snakeDiv ? (s2 / ia) : (s2 * ia));
    }
  }
}
#endif

#if defined(__aarch64__)
void fusedPrefixSnake1dRowsNeon(
    const float* x0, const float* x1, const float* x2,
    float* saveSum1, float* saveSum2, float* saveY, float* finalOut,
    int preScaleMode, float preScaleVal,
    const float* gamma, NormParamMode gammaMode, const float* beta, NormParamMode betaMode,
    const float* alpha, NormParamMode alphaMode, const float* invAlpha, NormParamMode invAlphaMode,
    bool snakeDiv, LongType rowBegin, LongType rowEnd, LongType rowLen) {
  const float preScaleMul = (preScaleMode == 1) ? preScaleVal : ((preScaleMode == 2) ? (1.0f / preScaleVal) : 1.0f);
  const float32x4_t vPreScale = vdupq_n_f32(preScaleMul);
  const bool perColAny =
      (gamma != nullptr && gammaMode == NormParamMode::PER_COL) ||
      (beta != nullptr && betaMode == NormParamMode::PER_COL) ||
      alphaMode == NormParamMode::PER_COL || invAlphaMode == NormParamMode::PER_COL;
  const bool hasExtraSaves = (saveSum1 != nullptr || saveSum2 != nullptr || saveY != nullptr);
  for (LongType r = rowBegin; r < rowEnd; ++r) {
    const LongType off = r * rowLen;
    const float* r0 = x0 + off;
    const float* r1 = x1 != nullptr ? (x1 + off) : nullptr;
    const float* r2 = x2 != nullptr ? (x2 + off) : nullptr;
    float* s1Out = saveSum1 != nullptr ? (saveSum1 + off) : nullptr;
    float* s2Out = saveSum2 != nullptr ? (saveSum2 + off) : nullptr;
    float* syOut = saveY != nullptr ? (saveY + off) : nullptr;
    float* outr = finalOut + off;
    const float gRow = (gamma == nullptr) ? 1.0f : ((gammaMode == NormParamMode::PER_ROW) ? gamma[r] : gamma[0]);
    const float bRow = (beta == nullptr) ? 0.0f : ((betaMode == NormParamMode::PER_ROW) ? beta[r] : beta[0]);
    const float aRow = (alphaMode == NormParamMode::PER_ROW) ? alpha[r] : alpha[0];
    const float iaRow = (invAlphaMode == NormParamMode::PER_ROW) ? invAlpha[r] : invAlpha[0];
    if (!perColAny && !hasExtraSaves) {
      const float effMul = preScaleMul * gRow;
      const bool needAffine = (preScaleMode != 0 || gamma != nullptr || beta != nullptr);
      const float effInvA = snakeDiv ? (1.0f / iaRow) : iaRow;
      const float32x4_t vMul = vdupq_n_f32(effMul);
      const float32x4_t vAdd = vdupq_n_f32(bRow);
      const float32x4_t vAlpha = vdupq_n_f32(aRow);
      const float32x4_t vInvAlpha = vdupq_n_f32(effInvA);
      LongType j = 0;
      for (; j + 8 <= rowLen; j += 8) {
        float32x4_t y0 = vld1q_f32(r0 + j);
        float32x4_t y1 = vld1q_f32(r0 + j + 4);
        if (r1 != nullptr) {
          y0 = vaddq_f32(y0, vld1q_f32(r1 + j));
          y1 = vaddq_f32(y1, vld1q_f32(r1 + j + 4));
        }
        if (r2 != nullptr) {
          y0 = vaddq_f32(y0, vld1q_f32(r2 + j));
          y1 = vaddq_f32(y1, vld1q_f32(r2 + j + 4));
        }
        if (needAffine) {
          y0 = vfmaq_f32(vAdd, y0, vMul);
          y1 = vfmaq_f32(vAdd, y1, vMul);
        }
        float32x4_t s2_0, s2_1;
        neonSinSq2x4F32(vmulq_f32(y0, vAlpha), vmulq_f32(y1, vAlpha), s2_0, s2_1);
        vst1q_f32(outr + j, vfmaq_f32(y0, s2_0, vInvAlpha));
        vst1q_f32(outr + j + 4, vfmaq_f32(y1, s2_1, vInvAlpha));
      }
      for (; j + 4 <= rowLen; j += 4) {
        float32x4_t y = vld1q_f32(r0 + j);
        if (r1 != nullptr) y = vaddq_f32(y, vld1q_f32(r1 + j));
        if (r2 != nullptr) y = vaddq_f32(y, vld1q_f32(r2 + j));
        if (needAffine) y = vfmaq_f32(vAdd, y, vMul);
        const float32x4_t s2 = neonSinSqF32(vmulq_f32(y, vAlpha));
        vst1q_f32(outr + j, vfmaq_f32(y, s2, vInvAlpha));
      }
      for (; j < rowLen; ++j) {
        float y = r0[j];
        if (r1 != nullptr) y += r1[j];
        if (r2 != nullptr) y += r2[j];
        if (needAffine) y = y * effMul + bRow;
        const float s = std::sin(y * aRow);
        outr[j] = y + (s * s) * effInvA;
      }
      continue;
    }
    const float32x4_t vGRow = vdupq_n_f32(gRow);
    const float32x4_t vBRow = vdupq_n_f32(bRow);
    const float32x4_t vARow = vdupq_n_f32(aRow);
    const bool invRowConst = (invAlphaMode != NormParamMode::PER_COL);
    const float32x4_t vEffIARow = vdupq_n_f32(snakeDiv ? (1.0f / iaRow) : iaRow);
    LongType j = 0;
    for (; j + 4 <= rowLen; j += 4) {
      float32x4_t y = vld1q_f32(r0 + j);
      if (r1 != nullptr) {
        y = vaddq_f32(y, vld1q_f32(r1 + j));
        if (s1Out != nullptr) vst1q_f32(s1Out + j, y);
      }
      if (r2 != nullptr) {
        y = vaddq_f32(y, vld1q_f32(r2 + j));
        if (s2Out != nullptr) vst1q_f32(s2Out + j, y);
      }
      if (preScaleMode != 0) y = vmulq_f32(y, vPreScale);
      if (gamma != nullptr) {
        const float32x4_t vg = (gammaMode == NormParamMode::PER_COL) ? vld1q_f32(gamma + j) : vGRow;
        if (beta != nullptr) {
          const float32x4_t vb = (betaMode == NormParamMode::PER_COL) ? vld1q_f32(beta + j) : vBRow;
          y = vfmaq_f32(vb, y, vg);
        } else {
          y = vmulq_f32(y, vg);
        }
      } else if (beta != nullptr) {
        const float32x4_t vb = (betaMode == NormParamMode::PER_COL) ? vld1q_f32(beta + j) : vBRow;
        y = vaddq_f32(y, vb);
      }
      if (syOut != nullptr) vst1q_f32(syOut + j, y);
      const float32x4_t va = (alphaMode == NormParamMode::PER_COL) ? vld1q_f32(alpha + j) : vARow;
      const float32x4_t s2 = neonSinSqF32(vmulq_f32(y, va));
      if (invRowConst) {
        vst1q_f32(outr + j, vfmaq_f32(y, s2, vEffIARow));
      } else {
        const float32x4_t via = vld1q_f32(invAlpha + j);
        vst1q_f32(outr + j, snakeDiv ? vaddq_f32(y, vdivq_f32(s2, via)) : vfmaq_f32(y, s2, via));
      }
    }
    for (; j < rowLen; ++j) {
      float y = r0[j];
      if (r1 != nullptr) {
        y += r1[j];
        if (s1Out != nullptr) s1Out[j] = y;
      }
      if (r2 != nullptr) {
        y += r2[j];
        if (s2Out != nullptr) s2Out[j] = y;
      }
      if (preScaleMode == 1) y *= preScaleVal;
      else if (preScaleMode == 2) y /= preScaleVal;
      if (gamma != nullptr) y *= (gammaMode == NormParamMode::PER_COL) ? gamma[j] : gRow;
      if (beta != nullptr) y += (betaMode == NormParamMode::PER_COL) ? beta[j] : bRow;
      if (syOut != nullptr) syOut[j] = y;
      const float a = (alphaMode == NormParamMode::PER_COL) ? alpha[j] : aRow;
      const float ia = (invAlphaMode == NormParamMode::PER_COL) ? invAlpha[j] : iaRow;
      const float s = std::sin(y * a);
      const float s2 = s * s;
      outr[j] = y + (snakeDiv ? (s2 / ia) : (s2 * ia));
    }
  }
}
#endif

void fusedPrefixSnake1dRowsPortable(
    const float* x0, const float* x1, const float* x2,
    float* saveSum1, float* saveSum2, float* saveY, float* finalOut,
    int preScaleMode, float preScaleVal,
    const float* gamma, NormParamMode gammaMode, const float* beta, NormParamMode betaMode,
    const float* alpha, NormParamMode alphaMode, const float* invAlpha, NormParamMode invAlphaMode,
    bool snakeDiv, LongType rowBegin, LongType rowEnd, LongType rowLen) {
  for (LongType r = rowBegin; r < rowEnd; ++r) {
    const LongType off = r * rowLen;
    const float* r0 = x0 + off;
    const float* r1 = x1 != nullptr ? (x1 + off) : nullptr;
    const float* r2 = x2 != nullptr ? (x2 + off) : nullptr;
    float* s1Out = saveSum1 != nullptr ? (saveSum1 + off) : nullptr;
    float* s2Out = saveSum2 != nullptr ? (saveSum2 + off) : nullptr;
    float* syOut = saveY != nullptr ? (saveY + off) : nullptr;
    float* outr = finalOut + off;
    const float gRow = (gamma == nullptr) ? 1.0f : ((gammaMode == NormParamMode::PER_ROW) ? gamma[r] : gamma[0]);
    const float bRow = (beta == nullptr) ? 0.0f : ((betaMode == NormParamMode::PER_ROW) ? beta[r] : beta[0]);
    const float aRow = (alphaMode == NormParamMode::PER_ROW) ? alpha[r] : alpha[0];
    const float iaRow = (invAlphaMode == NormParamMode::PER_ROW) ? invAlpha[r] : invAlpha[0];
    for (LongType j = 0; j < rowLen; ++j) {
      float y = r0[j];
      if (r1 != nullptr) {
        y += r1[j];
        if (s1Out != nullptr) s1Out[j] = y;
      }
      if (r2 != nullptr) {
        y += r2[j];
        if (s2Out != nullptr) s2Out[j] = y;
      }
      if (preScaleMode == 1) y *= preScaleVal;
      else if (preScaleMode == 2) y /= preScaleVal;
      if (gamma != nullptr) y *= (gammaMode == NormParamMode::PER_COL) ? gamma[j] : gRow;
      if (beta != nullptr) y += (betaMode == NormParamMode::PER_COL) ? beta[j] : bRow;
      if (syOut != nullptr) syOut[j] = y;
      const float a = (alphaMode == NormParamMode::PER_COL) ? alpha[j] : aRow;
      const float ia = (invAlphaMode == NormParamMode::PER_COL) ? invAlpha[j] : iaRow;
      const float s = std::sin(y * a);
      const float s2 = s * s;
      outr[j] = y + (snakeDiv ? (s2 / ia) : (s2 * ia));
    }
  }
}

void runFusedPrefixSnake1dF32(
    const float* x0, const float* x1, const float* x2,
    float* saveSum1, float* saveSum2, float* saveY, float* finalOut,
    int preScaleMode, float preScaleVal,
    const float* gamma, NormParamMode gammaMode, const float* beta, NormParamMode betaMode,
    const float* alpha, NormParamMode alphaMode, const float* invAlpha, NormParamMode invAlphaMode,
    bool snakeDiv, LongType numRows, LongType rowLen) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  constexpr bool useAvx2 = false;
#endif
  const LongType totalElems = numRows * rowLen;
  if (numRows >= 2 && totalElems >= 16384) {
    const int maxThreads = sd::detail::cpuWideSpinPoolMaxThreads();
    const int nTasks = static_cast<int>(std::min<LongType>(
        static_cast<LongType>(maxThreads), std::min<LongType>(numRows, std::max<LongType>(1, totalElems / 8192))));
    if (nTasks >= 2) {
      struct TaskCtx {
        const float* x0;
        const float* x1;
        const float* x2;
        float* saveSum1;
        float* saveSum2;
        float* saveY;
        float* finalOut;
        int preScaleMode;
        float preScaleVal;
        const float* gamma;
        NormParamMode gammaMode;
        const float* beta;
        NormParamMode betaMode;
        const float* alpha;
        NormParamMode alphaMode;
        const float* invAlpha;
        NormParamMode invAlphaMode;
        bool snakeDiv;
        LongType numRows;
        LongType rowLen;
        int nTasks;
        bool useAvx2;
      } ctx{x0, x1, x2, saveSum1, saveSum2, saveY, finalOut, preScaleMode, preScaleVal,
            gamma, gammaMode, beta, betaMode, alpha, alphaMode, invAlpha, invAlphaMode,
            snakeDiv, numRows, rowLen, nTasks, useAvx2};
      auto fn = [](int tid, void* vctx) {
        const auto* c = static_cast<const TaskCtx*>(vctx);
        const LongType r0 = (c->numRows * tid) / c->nTasks;
        const LongType r1 = (c->numRows * (tid + 1)) / c->nTasks;
        if (r0 >= r1) return;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (c->useAvx2) {
          fusedPrefixSnake1dRowsAvx2(c->x0, c->x1, c->x2, c->saveSum1, c->saveSum2, c->saveY, c->finalOut,
                                     c->preScaleMode, c->preScaleVal, c->gamma, c->gammaMode, c->beta, c->betaMode,
                                     c->alpha, c->alphaMode, c->invAlpha, c->invAlphaMode, c->snakeDiv,
                                     r0, r1, c->rowLen);
          return;
        }
#elif defined(__aarch64__)
        fusedPrefixSnake1dRowsNeon(c->x0, c->x1, c->x2, c->saveSum1, c->saveSum2, c->saveY, c->finalOut,
                                   c->preScaleMode, c->preScaleVal, c->gamma, c->gammaMode, c->beta, c->betaMode,
                                   c->alpha, c->alphaMode, c->invAlpha, c->invAlphaMode, c->snakeDiv,
                                   r0, r1, c->rowLen);
        return;
#endif
        fusedPrefixSnake1dRowsPortable(c->x0, c->x1, c->x2, c->saveSum1, c->saveSum2, c->saveY, c->finalOut,
                                       c->preScaleMode, c->preScaleVal, c->gamma, c->gammaMode, c->beta, c->betaMode,
                                       c->alpha, c->alphaMode, c->invAlpha, c->invAlphaMode, c->snakeDiv,
                                       r0, r1, c->rowLen);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nTasks, fn, &ctx)) return;
    }
  }
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (useAvx2) {
    fusedPrefixSnake1dRowsAvx2(x0, x1, x2, saveSum1, saveSum2, saveY, finalOut, preScaleMode, preScaleVal,
                               gamma, gammaMode, beta, betaMode, alpha, alphaMode, invAlpha, invAlphaMode,
                               snakeDiv, 0, numRows, rowLen);
    return;
  }
#elif defined(__aarch64__)
  fusedPrefixSnake1dRowsNeon(x0, x1, x2, saveSum1, saveSum2, saveY, finalOut, preScaleMode, preScaleVal,
                             gamma, gammaMode, beta, betaMode, alpha, alphaMode, invAlpha, invAlphaMode,
                             snakeDiv, 0, numRows, rowLen);
  return;
#endif
  fusedPrefixSnake1dRowsPortable(x0, x1, x2, saveSum1, saveSum2, saveY, finalOut, preScaleMode, preScaleVal,
                                 gamma, gammaMode, beta, betaMode, alpha, alphaMode, invAlpha, invAlphaMode,
                                 snakeDiv, 0, numRows, rowLen);
}

// Direct AVX2 / ARM64 NEON fast path for single-slot compiled FP32 binary (add/subtract/multiply)
// and unary (relu/leakyrelu) elementwise ops. Eliminates rangeShapeTableBytes allocation/serialization
// and strided JIT index decoding on hot broadcast/contiguous TTS steps (Kokoro ALBERT 73x add,
// Kokoro vocoder [1,128,7561] add, Kokoro/Piper leakyrelu/relu/multiply).
enum class FastBinOp { ADD, SUB, MUL, DIV };
enum class FastBinMode { FLAT, SCALAR_B, SCALAR_A, ROW_CONST_B, ROW_CONST_A, LAST_AXIS_B, LAST_AXIS_A };

static bool matchFastBroadcastSmallToFull(NDArray* smallArr, NDArray* fullArr, bool smallIsB,
                                          FastBinMode& outMode, LongType& outMid, LongType& outInner) {
  const int fRank = fullArr->rankOf();
  const int sRank = smallArr->rankOf();
  const LongType* fShp = shape::shapeOf(fullArr->shapeInfo());
  const LongType* sShp = shape::shapeOf(smallArr->shapeInfo());
  const LongType sLen = smallArr->lengthOf();
  if (sLen == 1) {
    outMode = smallIsB ? FastBinMode::SCALAR_B : FastBinMode::SCALAR_A;
    outMid = 1;
    outInner = fullArr->lengthOf();
    return true;
  }
  if (sRank > fRank) {
    for (int d = 0; d < sRank - fRank; ++d) {
      if (sShp[d] != 1) return false;
    }
  }
  int firstNon1 = -1;
  int lastNon1 = -1;
  for (int d = 0; d < fRank; ++d) {
    const int sdIdx = d - (fRank - sRank);
    const LongType sd = (sdIdx >= 0) ? sShp[sdIdx] : 1;
    const LongType fd = fShp[d];
    if (sd != 1 && sd != fd) return false;
    if (sd > 1) {
      if (firstNon1 < 0) firstNon1 = d;
      lastNon1 = d;
    }
  }
  if (firstNon1 < 0) {
    outMode = smallIsB ? FastBinMode::SCALAR_B : FastBinMode::SCALAR_A;
    outMid = 1;
    outInner = fullArr->lengthOf();
    return true;
  }
  for (int d = firstNon1; d <= lastNon1; ++d) {
    const int sdIdx = d - (fRank - sRank);
    const LongType sd = (sdIdx >= 0) ? sShp[sdIdx] : 1;
    const LongType fd = fShp[d];
    if (fd > 1 && sd != fd) return false;
  }
  LongType inner = 1;
  for (int d = lastNon1 + 1; d < fRank; ++d) inner *= fShp[d];
  if (inner == 1) {
    outMode = smallIsB ? FastBinMode::LAST_AXIS_B : FastBinMode::LAST_AXIS_A;
    outMid = sLen;
    outInner = sLen;
    return true;
  }
  outMode = smallIsB ? FastBinMode::ROW_CONST_B : FastBinMode::ROW_CONST_A;
  outMid = sLen;
  outInner = inner;
  return true;
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
template <FastBinOp Op>
__attribute__((always_inline, target("avx2"))) static inline __m256 fastBinApplyAvx2(__m256 va, __m256 vb) {
  if constexpr (Op == FastBinOp::ADD) return _mm256_add_ps(va, vb);
  else if constexpr (Op == FastBinOp::SUB) return _mm256_sub_ps(va, vb);
  else if constexpr (Op == FastBinOp::MUL) return _mm256_mul_ps(va, vb);
  else return _mm256_div_ps(va, vb);
}

template <FastBinOp Op>
__attribute__((target("avx2"))) static void fastBinFlatRangeAvx2(const float* a, const float* b, float* z,
                                                                 LongType n) {
  LongType i = 0;
  for (; i + 32 <= n; i += 32) {
    _mm256_storeu_ps(z + i, fastBinApplyAvx2<Op>(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    _mm256_storeu_ps(z + i + 8, fastBinApplyAvx2<Op>(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
    _mm256_storeu_ps(z + i + 16, fastBinApplyAvx2<Op>(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16)));
    _mm256_storeu_ps(z + i + 24, fastBinApplyAvx2<Op>(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24)));
  }
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_ps(z + i, fastBinApplyAvx2<Op>(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
  }
  for (; i < n; ++i) {
    if constexpr (Op == FastBinOp::ADD) z[i] = a[i] + b[i];
    else if constexpr (Op == FastBinOp::SUB) z[i] = a[i] - b[i];
    else if constexpr (Op == FastBinOp::MUL) z[i] = a[i] * b[i];
    else z[i] = a[i] / b[i];
  }
}

template <FastBinOp Op, bool ScalarOnRight>
__attribute__((always_inline, target("avx2"))) static inline __m256 fastBinApplyScalarAvx2(__m256 vv, __m256 vs) {
  if constexpr (Op == FastBinOp::ADD) return _mm256_add_ps(vv, vs);
  else if constexpr (Op == FastBinOp::MUL) return _mm256_mul_ps(vv, vs);
  else if constexpr (Op == FastBinOp::SUB) return ScalarOnRight ? _mm256_sub_ps(vv, vs) : _mm256_sub_ps(vs, vv);
  else return ScalarOnRight ? _mm256_div_ps(vv, vs) : _mm256_div_ps(vs, vv);
}

template <FastBinOp Op, bool ScalarOnRight>
__attribute__((target("avx2"))) static void fastBinScalarRangeAvx2(const float* v, float s, float* z, LongType n) {
  const __m256 vs = _mm256_set1_ps(s);
  LongType i = 0;
  for (; i + 32 <= n; i += 32) {
    _mm256_storeu_ps(z + i, fastBinApplyScalarAvx2<Op, ScalarOnRight>(_mm256_loadu_ps(v + i), vs));
    _mm256_storeu_ps(z + i + 8, fastBinApplyScalarAvx2<Op, ScalarOnRight>(_mm256_loadu_ps(v + i + 8), vs));
    _mm256_storeu_ps(z + i + 16, fastBinApplyScalarAvx2<Op, ScalarOnRight>(_mm256_loadu_ps(v + i + 16), vs));
    _mm256_storeu_ps(z + i + 24, fastBinApplyScalarAvx2<Op, ScalarOnRight>(_mm256_loadu_ps(v + i + 24), vs));
  }
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_ps(z + i, fastBinApplyScalarAvx2<Op, ScalarOnRight>(_mm256_loadu_ps(v + i), vs));
  }
  for (; i < n; ++i) {
    if constexpr (Op == FastBinOp::ADD) z[i] = v[i] + s;
    else if constexpr (Op == FastBinOp::MUL) z[i] = v[i] * s;
    else if constexpr (Op == FastBinOp::SUB) z[i] = ScalarOnRight ? (v[i] - s) : (s - v[i]);
    else z[i] = ScalarOnRight ? (v[i] / s) : (s / v[i]);
  }
}

__attribute__((target("avx2"))) static void fastLeakyReluRangeAvx2(const float* x, float* z, LongType n,
                                                                   bool isRelu, float alpha) {
  const __m256 vZero = _mm256_setzero_ps();
  LongType i = 0;
  if (isRelu) {
    for (; i + 32 <= n; i += 32) {
      _mm256_storeu_ps(z + i, _mm256_max_ps(_mm256_loadu_ps(x + i), vZero));
      _mm256_storeu_ps(z + i + 8, _mm256_max_ps(_mm256_loadu_ps(x + i + 8), vZero));
      _mm256_storeu_ps(z + i + 16, _mm256_max_ps(_mm256_loadu_ps(x + i + 16), vZero));
      _mm256_storeu_ps(z + i + 24, _mm256_max_ps(_mm256_loadu_ps(x + i + 24), vZero));
    }
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(z + i, _mm256_max_ps(_mm256_loadu_ps(x + i), vZero));
    for (; i < n; ++i) z[i] = x[i] > 0.0f ? x[i] : 0.0f;
  } else {
    const __m256 vA = _mm256_set1_ps(alpha);
    for (; i + 32 <= n; i += 32) {
      const __m256 x0 = _mm256_loadu_ps(x + i);
      const __m256 x1 = _mm256_loadu_ps(x + i + 8);
      const __m256 x2 = _mm256_loadu_ps(x + i + 16);
      const __m256 x3 = _mm256_loadu_ps(x + i + 24);
      _mm256_storeu_ps(z + i, _mm256_blendv_ps(x0, _mm256_mul_ps(x0, vA), _mm256_cmp_ps(x0, vZero, _CMP_LT_OQ)));
      _mm256_storeu_ps(z + i + 8, _mm256_blendv_ps(x1, _mm256_mul_ps(x1, vA), _mm256_cmp_ps(x1, vZero, _CMP_LT_OQ)));
      _mm256_storeu_ps(z + i + 16, _mm256_blendv_ps(x2, _mm256_mul_ps(x2, vA), _mm256_cmp_ps(x2, vZero, _CMP_LT_OQ)));
      _mm256_storeu_ps(z + i + 24, _mm256_blendv_ps(x3, _mm256_mul_ps(x3, vA), _mm256_cmp_ps(x3, vZero, _CMP_LT_OQ)));
    }
    for (; i + 8 <= n; i += 8) {
      const __m256 xv = _mm256_loadu_ps(x + i);
      _mm256_storeu_ps(z + i, _mm256_blendv_ps(xv, _mm256_mul_ps(xv, vA), _mm256_cmp_ps(xv, vZero, _CMP_LT_OQ)));
    }
    for (; i < n; ++i) z[i] = x[i] < 0.0f ? (x[i] * alpha) : x[i];
  }
}
#elif defined(__aarch64__)
template <FastBinOp Op>
static void fastBinFlatRangeNeon(const float* a, const float* b, float* z, LongType n) {
  auto applyVec = [](float32x4_t va, float32x4_t vb) -> float32x4_t {
    if constexpr (Op == FastBinOp::ADD) return vaddq_f32(va, vb);
    else if constexpr (Op == FastBinOp::SUB) return vsubq_f32(va, vb);
    else if constexpr (Op == FastBinOp::MUL) return vmulq_f32(va, vb);
    else return vdivq_f32(va, vb);
  };
  LongType i = 0;
  for (; i + 16 <= n; i += 16) {
    vst1q_f32(z + i, applyVec(vld1q_f32(a + i), vld1q_f32(b + i)));
    vst1q_f32(z + i + 4, applyVec(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4)));
    vst1q_f32(z + i + 8, applyVec(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8)));
    vst1q_f32(z + i + 12, applyVec(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12)));
  }
  for (; i + 4 <= n; i += 4) vst1q_f32(z + i, applyVec(vld1q_f32(a + i), vld1q_f32(b + i)));
  for (; i < n; ++i) {
    if constexpr (Op == FastBinOp::ADD) z[i] = a[i] + b[i];
    else if constexpr (Op == FastBinOp::SUB) z[i] = a[i] - b[i];
    else if constexpr (Op == FastBinOp::MUL) z[i] = a[i] * b[i];
    else z[i] = a[i] / b[i];
  }
}

template <FastBinOp Op, bool ScalarOnRight>
static void fastBinScalarRangeNeon(const float* v, float s, float* z, LongType n) {
  const float32x4_t vs = vdupq_n_f32(s);
  auto applyVec = [&](float32x4_t vv) -> float32x4_t {
    if constexpr (Op == FastBinOp::ADD) return vaddq_f32(vv, vs);
    else if constexpr (Op == FastBinOp::MUL) return vmulq_f32(vv, vs);
    else if constexpr (Op == FastBinOp::SUB) return ScalarOnRight ? vsubq_f32(vv, vs) : vsubq_f32(vs, vv);
    else return ScalarOnRight ? vdivq_f32(vv, vs) : vdivq_f32(vs, vv);
  };
  LongType i = 0;
  for (; i + 16 <= n; i += 16) {
    vst1q_f32(z + i, applyVec(vld1q_f32(v + i)));
    vst1q_f32(z + i + 4, applyVec(vld1q_f32(v + i + 4)));
    vst1q_f32(z + i + 8, applyVec(vld1q_f32(v + i + 8)));
    vst1q_f32(z + i + 12, applyVec(vld1q_f32(v + i + 12)));
  }
  for (; i + 4 <= n; i += 4) vst1q_f32(z + i, applyVec(vld1q_f32(v + i)));
  for (; i < n; ++i) {
    if constexpr (Op == FastBinOp::ADD) z[i] = v[i] + s;
    else if constexpr (Op == FastBinOp::MUL) z[i] = v[i] * s;
    else if constexpr (Op == FastBinOp::SUB) z[i] = ScalarOnRight ? (v[i] - s) : (s - v[i]);
    else z[i] = ScalarOnRight ? (v[i] / s) : (s / v[i]);
  }
}

static void fastLeakyReluRangeNeon(const float* x, float* z, LongType n, bool isRelu, float alpha) {
  const float32x4_t vZero = vdupq_n_f32(0.0f);
  LongType i = 0;
  if (isRelu) {
    for (; i + 16 <= n; i += 16) {
      vst1q_f32(z + i, vmaxq_f32(vld1q_f32(x + i), vZero));
      vst1q_f32(z + i + 4, vmaxq_f32(vld1q_f32(x + i + 4), vZero));
      vst1q_f32(z + i + 8, vmaxq_f32(vld1q_f32(x + i + 8), vZero));
      vst1q_f32(z + i + 12, vmaxq_f32(vld1q_f32(x + i + 12), vZero));
    }
    for (; i + 4 <= n; i += 4) vst1q_f32(z + i, vmaxq_f32(vld1q_f32(x + i), vZero));
    for (; i < n; ++i) z[i] = x[i] > 0.0f ? x[i] : 0.0f;
  } else {
    const float32x4_t vA = vdupq_n_f32(alpha);
    for (; i + 16 <= n; i += 16) {
      const float32x4_t x0 = vld1q_f32(x + i);
      const float32x4_t x1 = vld1q_f32(x + i + 4);
      const float32x4_t x2 = vld1q_f32(x + i + 8);
      const float32x4_t x3 = vld1q_f32(x + i + 12);
      vst1q_f32(z + i, vbslq_f32(vcgeq_f32(x0, vZero), x0, vmulq_f32(x0, vA)));
      vst1q_f32(z + i + 4, vbslq_f32(vcgeq_f32(x1, vZero), x1, vmulq_f32(x1, vA)));
      vst1q_f32(z + i + 8, vbslq_f32(vcgeq_f32(x2, vZero), x2, vmulq_f32(x2, vA)));
      vst1q_f32(z + i + 12, vbslq_f32(vcgeq_f32(x3, vZero), x3, vmulq_f32(x3, vA)));
    }
    for (; i + 4 <= n; i += 4) {
      const float32x4_t xv = vld1q_f32(x + i);
      vst1q_f32(z + i, vbslq_f32(vcgeq_f32(xv, vZero), xv, vmulq_f32(xv, vA)));
    }
    for (; i < n; ++i) z[i] = x[i] < 0.0f ? (x[i] * alpha) : x[i];
  }
}
#endif

template <FastBinOp Op>
static void fastBinFlatDispatch(const float* a, const float* b, float* z, LongType n, bool useAvx2) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (useAvx2) {
    fastBinFlatRangeAvx2<Op>(a, b, z, n);
    return;
  }
#elif defined(__aarch64__)
  (void)useAvx2;
  fastBinFlatRangeNeon<Op>(a, b, z, n);
  return;
#else
  (void)useAvx2;
#endif
  for (LongType i = 0; i < n; ++i) {
    if constexpr (Op == FastBinOp::ADD) z[i] = a[i] + b[i];
    else if constexpr (Op == FastBinOp::SUB) z[i] = a[i] - b[i];
    else if constexpr (Op == FastBinOp::MUL) z[i] = a[i] * b[i];
    else z[i] = a[i] / b[i];
  }
}

template <FastBinOp Op, bool ScalarOnRight>
static void fastBinScalarDispatch(const float* v, float s, float* z, LongType n, bool useAvx2) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (useAvx2) {
    fastBinScalarRangeAvx2<Op, ScalarOnRight>(v, s, z, n);
    return;
  }
#elif defined(__aarch64__)
  (void)useAvx2;
  fastBinScalarRangeNeon<Op, ScalarOnRight>(v, s, z, n);
  return;
#else
  (void)useAvx2;
#endif
  for (LongType i = 0; i < n; ++i) {
    if constexpr (Op == FastBinOp::ADD) z[i] = v[i] + s;
    else if constexpr (Op == FastBinOp::MUL) z[i] = v[i] * s;
    else if constexpr (Op == FastBinOp::SUB) z[i] = ScalarOnRight ? (v[i] - s) : (s - v[i]);
    else z[i] = ScalarOnRight ? (v[i] / s) : (s / v[i]);
  }
}

template <FastBinOp Op>
static void runFastBinaryElemTypedF32(const float* a, const float* b, float* z, LongType zLen, FastBinMode mode,
                                      LongType mid, LongType inner) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2 = __builtin_cpu_supports("avx2");
#else
  constexpr bool useAvx2 = false;
#endif
  if (mode == FastBinMode::FLAT || mode == FastBinMode::SCALAR_B || mode == FastBinMode::SCALAR_A) {
    auto runSlice = [&](LongType s0, LongType s1) {
      const LongType len = s1 - s0;
      if (mode == FastBinMode::FLAT) fastBinFlatDispatch<Op>(a + s0, b + s0, z + s0, len, useAvx2);
      else if (mode == FastBinMode::SCALAR_B) fastBinScalarDispatch<Op, true>(a + s0, b[0], z + s0, len, useAvx2);
      else fastBinScalarDispatch<Op, false>(b + s0, a[0], z + s0, len, useAvx2);
    };
    if (zLen >= 16384) {
      const int maxT = sd::detail::cpuWideSpinPoolMaxThreads();
      const int nTasks = static_cast<int>(std::min<LongType>(maxT, std::max<LongType>(1, zLen / 8192)));
      if (nTasks >= 2) {
        struct FlatCtx {
          decltype(runSlice)* fn;
          LongType zLen;
          int nTasks;
        } ctx{&runSlice, zLen, nTasks};
        auto taskFn = [](int tid, void* vctx) {
          auto* c = static_cast<FlatCtx*>(vctx);
          const LongType p0 = (tid == 0) ? 0 : (((static_cast<LongType>(tid) * c->zLen) / c->nTasks) & ~static_cast<LongType>(31));
          const LongType p1 = (tid + 1 == c->nTasks) ? c->zLen : (((static_cast<LongType>(tid + 1) * c->zLen) / c->nTasks) & ~static_cast<LongType>(31));
          if (p0 < p1) (*(c->fn))(p0, p1);
        };
        if (sd::detail::tryRunCpuWideSpinTasks(nTasks, taskFn, &ctx)) return;
      }
    }
    runSlice(0, zLen);
    return;
  }
  const LongType numRows = zLen / inner;
  auto runRows = [&](LongType r0, LongType r1) {
    for (LongType r = r0; r < r1; ++r) {
      const LongType off = r * inner;
      if (mode == FastBinMode::ROW_CONST_B) {
        fastBinScalarDispatch<Op, true>(a + off, b[r % mid], z + off, inner, useAvx2);
      } else if (mode == FastBinMode::ROW_CONST_A) {
        fastBinScalarDispatch<Op, false>(b + off, a[r % mid], z + off, inner, useAvx2);
      } else if (mode == FastBinMode::LAST_AXIS_B) {
        fastBinFlatDispatch<Op>(a + off, b, z + off, inner, useAvx2);
      } else {
        fastBinFlatDispatch<Op>(a, b + off, z + off, inner, useAvx2);
      }
    }
  };
  if (numRows >= 2 && zLen >= 16384) {
    const int maxT = sd::detail::cpuWideSpinPoolMaxThreads();
    const int nTasks = static_cast<int>(std::min<LongType>(maxT, std::min<LongType>(numRows, std::max<LongType>(1, zLen / 8192))));
    if (nTasks >= 2) {
      struct RowCtx {
        decltype(runRows)* fn;
        LongType numRows;
        int nTasks;
      } ctx{&runRows, numRows, nTasks};
      auto taskFn = [](int tid, void* vctx) {
        auto* c = static_cast<RowCtx*>(vctx);
        const LongType r0 = (static_cast<LongType>(tid) * c->numRows) / c->nTasks;
        const LongType r1 = (static_cast<LongType>(tid + 1) * c->numRows) / c->nTasks;
        if (r0 < r1) (*(c->fn))(r0, r1);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nTasks, taskFn, &ctx)) return;
    }
  }
  runRows(0, numRows);
}

static void runFastLeakyReluF32(const float* x, float* z, LongType n, bool isRelu, float alpha) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2 = __builtin_cpu_supports("avx2");
#else
  constexpr bool useAvx2 = false;
#endif
  auto runSlice = [&](LongType s0, LongType s1) {
    const LongType len = s1 - s0;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2) {
      fastLeakyReluRangeAvx2(x + s0, z + s0, len, isRelu, alpha);
      return;
    }
#elif defined(__aarch64__)
    (void)useAvx2;
    fastLeakyReluRangeNeon(x + s0, z + s0, len, isRelu, alpha);
    return;
#endif
    if (isRelu) {
      for (LongType i = 0; i < len; ++i) z[s0 + i] = x[s0 + i] > 0.0f ? x[s0 + i] : 0.0f;
    } else {
      for (LongType i = 0; i < len; ++i) z[s0 + i] = x[s0 + i] < 0.0f ? (x[s0 + i] * alpha) : x[s0 + i];
    }
  };
  if (n >= 16384) {
    const int maxT = sd::detail::cpuWideSpinPoolMaxThreads();
    const int nTasks = static_cast<int>(std::min<LongType>(maxT, std::max<LongType>(1, n / 8192)));
    if (nTasks >= 2) {
      struct ActCtx {
        decltype(runSlice)* fn;
        LongType n;
        int nTasks;
      } ctx{&runSlice, n, nTasks};
      auto taskFn = [](int tid, void* vctx) {
        auto* c = static_cast<ActCtx*>(vctx);
        const LongType p0 = (tid == 0) ? 0 : (((static_cast<LongType>(tid) * c->n) / c->nTasks) & ~static_cast<LongType>(31));
        const LongType p1 = (tid + 1 == c->nTasks) ? c->n : (((static_cast<LongType>(tid + 1) * c->n) / c->nTasks) & ~static_cast<LongType>(31));
        if (p0 < p1) (*(c->fn))(p0, p1);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nTasks, taskFn, &ctx)) return;
    }
  }
  runSlice(0, n);
}

// Wave 121 CPU: AVX2 8x8 & ARM64 NEON 4x4 in-register 2D transpose kernels for tritonCpuTranspose2dSliceF32
// and single-pass fused transposed-input fast_erf_gelu / fast_erf_gelu_add_mul.
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
__attribute__((always_inline, target("avx2"))) static inline void transpose8x8Avx2(
    const float* src, LongType colStride, LongType r0, LongType c0,
    __m256& o0, __m256& o1, __m256& o2, __m256& o3, __m256& o4, __m256& o5, __m256& o6, __m256& o7) {
  const __m256 s0 = _mm256_loadu_ps(src + (c0 + 0) * colStride + r0);
  const __m256 s1 = _mm256_loadu_ps(src + (c0 + 1) * colStride + r0);
  const __m256 s2 = _mm256_loadu_ps(src + (c0 + 2) * colStride + r0);
  const __m256 s3 = _mm256_loadu_ps(src + (c0 + 3) * colStride + r0);
  const __m256 s4 = _mm256_loadu_ps(src + (c0 + 4) * colStride + r0);
  const __m256 s5 = _mm256_loadu_ps(src + (c0 + 5) * colStride + r0);
  const __m256 s6 = _mm256_loadu_ps(src + (c0 + 6) * colStride + r0);
  const __m256 s7 = _mm256_loadu_ps(src + (c0 + 7) * colStride + r0);
  const __m256 t0 = _mm256_unpacklo_ps(s0, s1);
  const __m256 t1 = _mm256_unpackhi_ps(s0, s1);
  const __m256 t2 = _mm256_unpacklo_ps(s2, s3);
  const __m256 t3 = _mm256_unpackhi_ps(s2, s3);
  const __m256 t4 = _mm256_unpacklo_ps(s4, s5);
  const __m256 t5 = _mm256_unpackhi_ps(s4, s5);
  const __m256 t6 = _mm256_unpacklo_ps(s6, s7);
  const __m256 t7 = _mm256_unpackhi_ps(s6, s7);
  const __m256 u0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 u1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
  const __m256 u2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 u3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
  const __m256 u4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 u5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
  const __m256 u6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 u7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
  o0 = _mm256_permute2f128_ps(u0, u4, 0x20);
  o1 = _mm256_permute2f128_ps(u1, u5, 0x20);
  o2 = _mm256_permute2f128_ps(u2, u6, 0x20);
  o3 = _mm256_permute2f128_ps(u3, u7, 0x20);
  o4 = _mm256_permute2f128_ps(u0, u4, 0x31);
  o5 = _mm256_permute2f128_ps(u1, u5, 0x31);
  o6 = _mm256_permute2f128_ps(u2, u6, 0x31);
  o7 = _mm256_permute2f128_ps(u3, u7, 0x31);
}

__attribute__((target("avx2"))) static void tritonCpuTranspose2dRowsAvx2(
    const float* src, float* dst, LongType rBegin, LongType rFinish, LongType cols, LongType colStride) {
  LongType r0 = rBegin;
  for (; r0 + 8 <= rFinish; r0 += 8) {
    LongType c0 = 0;
    for (; c0 + 8 <= cols; c0 += 8) {
      __m256 o0, o1, o2, o3, o4, o5, o6, o7;
      transpose8x8Avx2(src, colStride, r0, c0, o0, o1, o2, o3, o4, o5, o6, o7);
      _mm256_storeu_ps(dst + (r0 + 0) * cols + c0, o0);
      _mm256_storeu_ps(dst + (r0 + 1) * cols + c0, o1);
      _mm256_storeu_ps(dst + (r0 + 2) * cols + c0, o2);
      _mm256_storeu_ps(dst + (r0 + 3) * cols + c0, o3);
      _mm256_storeu_ps(dst + (r0 + 4) * cols + c0, o4);
      _mm256_storeu_ps(dst + (r0 + 5) * cols + c0, o5);
      _mm256_storeu_ps(dst + (r0 + 6) * cols + c0, o6);
      _mm256_storeu_ps(dst + (r0 + 7) * cols + c0, o7);
    }
    for (LongType r = r0; r < r0 + 8; ++r) {
      float* dp = dst + r * cols;
      for (LongType c = c0; c < cols; ++c) dp[c] = src[c * colStride + r];
    }
  }
  for (LongType r = r0; r < rFinish; ++r) {
    float* dp = dst + r * cols;
    for (LongType c = 0; c < cols; ++c) dp[c] = src[c * colStride + r];
  }
}

__attribute__((target("avx2"))) static void tritonCpuTranspose2dColsAvx2(
    const float* src, float* dst, LongType rows, LongType cols, LongType cBegin, LongType cFinish, LongType colStride) {
  LongType c0 = cBegin;
  for (; c0 + 8 <= cFinish; c0 += 8) {
    LongType r0 = 0;
    for (; r0 + 8 <= rows; r0 += 8) {
      __m256 o0, o1, o2, o3, o4, o5, o6, o7;
      transpose8x8Avx2(src, colStride, r0, c0, o0, o1, o2, o3, o4, o5, o6, o7);
      _mm256_storeu_ps(dst + (r0 + 0) * cols + c0, o0);
      _mm256_storeu_ps(dst + (r0 + 1) * cols + c0, o1);
      _mm256_storeu_ps(dst + (r0 + 2) * cols + c0, o2);
      _mm256_storeu_ps(dst + (r0 + 3) * cols + c0, o3);
      _mm256_storeu_ps(dst + (r0 + 4) * cols + c0, o4);
      _mm256_storeu_ps(dst + (r0 + 5) * cols + c0, o5);
      _mm256_storeu_ps(dst + (r0 + 6) * cols + c0, o6);
      _mm256_storeu_ps(dst + (r0 + 7) * cols + c0, o7);
    }
    for (LongType r = r0; r < rows; ++r) {
      float* dp = dst + r * cols;
      for (LongType c = c0; c < c0 + 8; ++c) dp[c] = src[c * colStride + r];
    }
  }
  for (LongType r = 0; r < rows; ++r) {
    float* dp = dst + r * cols;
    for (LongType c = c0; c < cFinish; ++c) dp[c] = src[c * colStride + r];
  }
}
#elif defined(__aarch64__)
static inline void transpose4x4Neon(
    const float* src, LongType colStride, LongType r0, LongType c0,
    float32x4_t& o0, float32x4_t& o1, float32x4_t& o2, float32x4_t& o3) {
  const float32x4_t s0 = vld1q_f32(src + (c0 + 0) * colStride + r0);
  const float32x4_t s1 = vld1q_f32(src + (c0 + 1) * colStride + r0);
  const float32x4_t s2 = vld1q_f32(src + (c0 + 2) * colStride + r0);
  const float32x4_t s3 = vld1q_f32(src + (c0 + 3) * colStride + r0);
  const float32x4_t t0 = vtrn1q_f32(s0, s1);
  const float32x4_t t1 = vtrn2q_f32(s0, s1);
  const float32x4_t t2 = vtrn1q_f32(s2, s3);
  const float32x4_t t3 = vtrn2q_f32(s2, s3);
  o0 = vcombine_f32(vget_low_f32(t0), vget_low_f32(t2));
  o1 = vcombine_f32(vget_low_f32(t1), vget_low_f32(t3));
  o2 = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
  o3 = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
}

static void tritonCpuTranspose2dRowsNeon(
    const float* src, float* dst, LongType rBegin, LongType rFinish, LongType cols, LongType colStride) {
  LongType r0 = rBegin;
  for (; r0 + 4 <= rFinish; r0 += 4) {
    LongType c0 = 0;
    for (; c0 + 4 <= cols; c0 += 4) {
      float32x4_t o0, o1, o2, o3;
      transpose4x4Neon(src, colStride, r0, c0, o0, o1, o2, o3);
      vst1q_f32(dst + (r0 + 0) * cols + c0, o0);
      vst1q_f32(dst + (r0 + 1) * cols + c0, o1);
      vst1q_f32(dst + (r0 + 2) * cols + c0, o2);
      vst1q_f32(dst + (r0 + 3) * cols + c0, o3);
    }
    for (LongType r = r0; r < r0 + 4; ++r) {
      float* dp = dst + r * cols;
      for (LongType c = c0; c < cols; ++c) dp[c] = src[c * colStride + r];
    }
  }
  for (LongType r = r0; r < rFinish; ++r) {
    float* dp = dst + r * cols;
    for (LongType c = 0; c < cols; ++c) dp[c] = src[c * colStride + r];
  }
}

static void tritonCpuTranspose2dColsNeon(
    const float* src, float* dst, LongType rows, LongType cols, LongType cBegin, LongType cFinish, LongType colStride) {
  LongType c0 = cBegin;
  for (; c0 + 4 <= cFinish; c0 += 4) {
    LongType r0 = 0;
    for (; r0 + 4 <= rows; r0 += 4) {
      float32x4_t o0, o1, o2, o3;
      transpose4x4Neon(src, colStride, r0, c0, o0, o1, o2, o3);
      vst1q_f32(dst + (r0 + 0) * cols + c0, o0);
      vst1q_f32(dst + (r0 + 1) * cols + c0, o1);
      vst1q_f32(dst + (r0 + 2) * cols + c0, o2);
      vst1q_f32(dst + (r0 + 3) * cols + c0, o3);
    }
    for (LongType r = r0; r < rows; ++r) {
      float* dp = dst + r * cols;
      for (LongType c = c0; c < c0 + 4; ++c) dp[c] = src[c * colStride + r];
    }
  }
  for (LongType r = 0; r < rows; ++r) {
    float* dp = dst + r * cols;
    for (LongType c = c0; c < cFinish; ++c) dp[c] = src[c * colStride + r];
  }
}
#endif

static void tritonCpuTranspose2dSliceF32(const float* src, float* dst, LongType rows, LongType cols,
                                         LongType colStride) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2 = __builtin_cpu_supports("avx2");
#endif
  auto runRows = [&](LongType rBegin, LongType rFinish) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2) {
      tritonCpuTranspose2dRowsAvx2(src, dst, rBegin, rFinish, cols, colStride);
      return;
    }
#elif defined(__aarch64__)
    tritonCpuTranspose2dRowsNeon(src, dst, rBegin, rFinish, cols, colStride);
    return;
#endif
    constexpr LongType kTile = 8;
    for (LongType r0 = rBegin; r0 < rFinish; r0 += kTile) {
      const LongType rEnd = std::min(rFinish, r0 + kTile);
      for (LongType c0 = 0; c0 < cols; c0 += kTile) {
        const LongType cEnd = std::min(cols, c0 + kTile);
        for (LongType r = r0; r < rEnd; ++r) {
          float* dp = dst + r * cols;
          for (LongType c = c0; c < cEnd; ++c) {
            dp[c] = src[c * colStride + r];
          }
        }
      }
    }
  };
  if (rows * cols >= 16384) {
    const int maxT = sd::detail::cpuWideSpinPoolMaxThreads();
    if (rows >= 32) {
      const int nTasks = static_cast<int>(std::min<LongType>(
          maxT, std::min<LongType>(rows / 8, std::max<LongType>(1, (rows * cols) / 8192))));
      if (nTasks >= 2) {
        struct TspCtx {
          decltype(runRows)* fn;
          LongType rows;
          int nTasks;
        } ctx{&runRows, rows, nTasks};
        auto taskFn = [](int tid, void* vctx) {
          auto* c = static_cast<TspCtx*>(vctx);
          const LongType r0 =
              (tid == 0) ? 0 : (((static_cast<LongType>(tid) * c->rows) / c->nTasks) & ~static_cast<LongType>(7));
          const LongType r1 =
              (tid + 1 == c->nTasks)
                  ? c->rows
                  : (((static_cast<LongType>(tid + 1) * c->rows) / c->nTasks) & ~static_cast<LongType>(7));
          if (r0 < r1) (*(c->fn))(r0, r1);
        };
        if (sd::detail::tryRunCpuWideSpinTasks(nTasks, taskFn, &ctx)) return;
      }
    } else if (cols >= 32) {
      auto runCols = [&](LongType cBegin, LongType cFinish) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (useAvx2) {
          tritonCpuTranspose2dColsAvx2(src, dst, rows, cols, cBegin, cFinish, colStride);
          return;
        }
#elif defined(__aarch64__)
        tritonCpuTranspose2dColsNeon(src, dst, rows, cols, cBegin, cFinish, colStride);
        return;
#endif
        constexpr LongType kTile = 8;
        for (LongType c0 = cBegin; c0 < cFinish; c0 += kTile) {
          const LongType cEnd = std::min(cFinish, c0 + kTile);
          for (LongType r = 0; r < rows; ++r) {
            float* dp = dst + r * cols;
            for (LongType c = c0; c < cEnd; ++c) {
              dp[c] = src[c * colStride + r];
            }
          }
        }
      };
      const int nTasks = static_cast<int>(std::min<LongType>(
          maxT, std::min<LongType>(cols / 8, std::max<LongType>(1, (rows * cols) / 8192))));
      if (nTasks >= 2) {
        struct TspColCtx {
          decltype(runCols)* fn;
          LongType cols;
          int nTasks;
        } ctx{&runCols, cols, nTasks};
        auto taskFn = [](int tid, void* vctx) {
          auto* c = static_cast<TspColCtx*>(vctx);
          const LongType c0 =
              (tid == 0) ? 0 : (((static_cast<LongType>(tid) * c->cols) / c->nTasks) & ~static_cast<LongType>(7));
          const LongType c1 =
              (tid + 1 == c->nTasks)
                  ? c->cols
                  : (((static_cast<LongType>(tid + 1) * c->cols) / c->nTasks) & ~static_cast<LongType>(7));
          if (c0 < c1) (*(c->fn))(c0, c1);
        };
        if (sd::detail::tryRunCpuWideSpinTasks(nTasks, taskFn, &ctx)) return;
      }
    }
  }
  runRows(0, rows);
}

static void tritonCpuCopyStridedToDenseF32(NDArray* src, float* dst) {
  const int rank = src->rankOf();
  const LongType* dims = shape::shapeOf(src->shapeInfo());
  const LongType* strides = shape::stride(src->shapeInfo());
  const auto* base = static_cast<const float*>(src->bufferWithOffset(0));
  if (rank <= 0) {
    dst[0] = base[0];
    return;
  }
  const LongType lastDim = dims[rank - 1];
  const LongType lastStride = strides[rank - 1];
  if (rank >= 2 && strides[rank - 2] == 1 && lastStride >= dims[rank - 2]) {
    const LongType rows = dims[rank - 2];
    const LongType cols = lastDim;
    const LongType sliceElems = rows * cols;
    LongType outer = 1;
    for (int d = 0; d < rank - 2; ++d) outer *= dims[d];
    if (outer == 1) {
      tritonCpuTranspose2dSliceF32(base, dst, rows, cols, lastStride);
      return;
    }
    LongType coords[SD_MAX_RANK] = {};
    for (LongType o = 0; o < outer; ++o) {
      LongType off = 0;
      for (int d = 0; d < rank - 2; ++d) off += coords[d] * strides[d];
      tritonCpuTranspose2dSliceF32(base + off, dst + o * sliceElems, rows, cols, lastStride);
      for (int d = rank - 3; d >= 0; --d) {
        if (++coords[d] < dims[d]) break;
        coords[d] = 0;
      }
    }
    return;
  }
  LongType numRows = 1;
  for (int d = 0; d < rank - 1; ++d) numRows *= dims[d];
  LongType coords[SD_MAX_RANK] = {};
  for (LongType r = 0; r < numRows; ++r) {
    LongType rowOff = 0;
    for (int d = 0; d < rank - 1; ++d) rowOff += coords[d] * strides[d];
    const float* sp = base + rowOff;
    float* dp = dst + r * lastDim;
    if (lastStride == 1) {
      std::memcpy(dp, sp, static_cast<size_t>(lastDim) * sizeof(float));
    } else {
      for (LongType c = 0; c < lastDim; ++c) dp[c] = sp[c * lastStride];
    }
    for (int d = rank - 2; d >= 0; --d) {
      if (++coords[d] < dims[d]) break;
      coords[d] = 0;
    }
  }
}

static void runFastBinaryElemOpF32(const float* a, const float* b, float* z, LongType zLen, FastBinOp op,
                                   FastBinMode mode, LongType mid, LongType inner) {
  if (op == FastBinOp::ADD) {
    runFastBinaryElemTypedF32<FastBinOp::ADD>(a, b, z, zLen, mode, mid, inner);
  } else if (op == FastBinOp::SUB) {
    runFastBinaryElemTypedF32<FastBinOp::SUB>(a, b, z, zLen, mode, mid, inner);
  } else if (op == FastBinOp::MUL) {
    runFastBinaryElemTypedF32<FastBinOp::MUL>(a, b, z, zLen, mode, mid, inner);
  } else {
    runFastBinaryElemTypedF32<FastBinOp::DIV>(a, b, z, zLen, mode, mid, inner);
  }
}

// Wave 119 CPU: direct F32 binary op when BOTH same-shape inputs are non-dense strided views
// (e.g. Piper Duration Predictor spline [256, 10]{strides=[11, 1]} subtract & subtract+divide(2)).
static void runFastBinaryBothStridedF32(NDArray* aArr, NDArray* bArr, float* zPtr, FastBinOp op) {
  const int rank = aArr->rankOf();
  const LongType zLen = aArr->lengthOf();
  if (zLen <= 0) return;
  const LongType* dims = shape::shapeOf(aArr->shapeInfo());
  const LongType* aStrides = shape::stride(aArr->shapeInfo());
  const LongType* bStrides = shape::stride(bArr->shapeInfo());
  if (rank >= 1 && aStrides[rank - 1] == 1 && bStrides[rank - 1] == 1) {
    const auto* aBase = static_cast<const float*>(aArr->bufferWithOffset(0));
    const auto* bBase = static_cast<const float*>(bArr->bufferWithOffset(0));
    const LongType lastDim = dims[rank - 1];
    const LongType numRows = zLen / lastDim;
    auto applyRow = [&](const float* ap, const float* bp, float* zp) {
      if (op == FastBinOp::ADD) {
        for (LongType c = 0; c < lastDim; ++c) zp[c] = ap[c] + bp[c];
      } else if (op == FastBinOp::SUB) {
        for (LongType c = 0; c < lastDim; ++c) zp[c] = ap[c] - bp[c];
      } else if (op == FastBinOp::MUL) {
        for (LongType c = 0; c < lastDim; ++c) zp[c] = ap[c] * bp[c];
      } else {
        for (LongType c = 0; c < lastDim; ++c) zp[c] = ap[c] / bp[c];
      }
    };
    if (rank == 1) {
      applyRow(aBase, bBase, zPtr);
      return;
    }
    if (rank == 2 || numRows == dims[rank - 2]) {
      const LongType sA = aStrides[rank - 2];
      const LongType sB = bStrides[rank - 2];
      for (LongType r = 0; r < numRows; ++r) {
        applyRow(aBase + r * sA, bBase + r * sB, zPtr + r * lastDim);
      }
      return;
    }
    LongType coords[SD_MAX_RANK] = {};
    for (LongType r = 0; r < numRows; ++r) {
      LongType aOff = 0, bOff = 0;
      for (int d = 0; d < rank - 1; ++d) {
        aOff += coords[d] * aStrides[d];
        bOff += coords[d] * bStrides[d];
      }
      applyRow(aBase + aOff, bBase + bOff, zPtr + r * lastDim);
      for (int d = rank - 2; d >= 0; --d) {
        if (++coords[d] < dims[d]) break;
        coords[d] = 0;
      }
    }
    return;
  }
  tritonCpuCopyStridedToDenseF32(aArr, zPtr);
  if (zLen <= 4096) {
    float bStack[4096];
    tritonCpuCopyStridedToDenseF32(bArr, bStack);
    runFastBinaryElemOpF32(zPtr, bStack, zPtr, zLen, op, FastBinMode::FLAT, 1, zLen);
  } else {
    thread_local std::vector<float> bScratch;
    if (static_cast<LongType>(bScratch.size()) < zLen) bScratch.resize(static_cast<size_t>(zLen));
    tritonCpuCopyStridedToDenseF32(bArr, bScratch.data());
    runFastBinaryElemOpF32(zPtr, bScratch.data(), zPtr, zLen, op, FastBinMode::FLAT, 1, zLen);
  }
}

// Vectorized exact Erf-GELU: c2 * x * (c1 + erf(x * c0)) with optional fused (res + gelu) * mask.
// Uses Abramowitz & Stegun 7.1.26 (max abs error <= 1.5e-7) + Cody-Waite range-reduced exp(-y^2).
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
__attribute__((always_inline, target("avx2,fma"))) static inline __m256 fastErfGeluVecAvx2Fma(
    __m256 vx, __m256 vc0, __m256 vc1, __m256 vc2) {
  const __m256 vSignMask = _mm256_set1_ps(-0.0f);
  const __m256 vOne = _mm256_set1_ps(1.0f);
  const __m256 vTwo = _mm256_set1_ps(2.0f);
  const __m256 vP = _mm256_set1_ps(0.3275911f);
  const __m256 vA1 = _mm256_set1_ps(0.254829592f);
  const __m256 vA2 = _mm256_set1_ps(-0.284496736f);
  const __m256 vA3 = _mm256_set1_ps(1.421413741f);
  const __m256 vA4 = _mm256_set1_ps(-1.453152027f);
  const __m256 vA5 = _mm256_set1_ps(1.061405429f);
  const __m256 vLog2E = _mm256_set1_ps(1.4426950408889634f);
  const __m256 vNegLn2Hi = _mm256_set1_ps(-0.693359375f);
  const __m256 vLn2Lo = _mm256_set1_ps(0.00021219444005469058f);
  const __m256 vMinZ = _mm256_set1_ps(-87.3f);
  const __m256 vE2 = _mm256_set1_ps(0.5f);
  const __m256 vE3 = _mm256_set1_ps(0.1666666716f);
  const __m256 vE4 = _mm256_set1_ps(0.0416666679f);
  const __m256 vE5 = _mm256_set1_ps(0.00833333377f);
  const __m256i vBias = _mm256_set1_epi32(127);

  const __m256 vu = _mm256_mul_ps(vx, vc0);
  const __m256 vSign = _mm256_and_ps(vu, vSignMask);
  const __m256 vy = _mm256_andnot_ps(vSignMask, vu);

  // 1-NR rcp for 1 / (1 + p * |u|): denom >= 1.0 always, < 1.5e-7 rel err (matches A&S erf), eliminates vdivps.
  const __m256 vDenom = _mm256_fmadd_ps(vP, vy, vOne);
  __m256 vt = _mm256_rcp_ps(vDenom);
  vt = _mm256_mul_ps(vt, _mm256_fnmadd_ps(vDenom, vt, vTwo));
  const __m256 vt2 = _mm256_mul_ps(vt, vt);
  const __m256 vt4 = _mm256_mul_ps(vt2, vt2);
  const __m256 vp01 = _mm256_fmadd_ps(vA2, vt, vA1);
  const __m256 vp23 = _mm256_fmadd_ps(vA4, vt, vA3);
  const __m256 vPoly = _mm256_mul_ps(vt, _mm256_fmadd_ps(vt4, vA5, _mm256_fmadd_ps(vt2, vp23, vp01)));

  const __m256 vz = _mm256_sub_ps(_mm256_setzero_ps(), _mm256_mul_ps(vy, vy));
  const __m256 vzClamped = _mm256_max_ps(vz, vMinZ);
  const __m256 vKf = _mm256_round_ps(_mm256_mul_ps(vzClamped, vLog2E), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 vr = _mm256_fmadd_ps(vKf, vNegLn2Hi, vzClamped);
  vr = _mm256_fmadd_ps(vKf, vLn2Lo, vr);
  const __m256 vr2 = _mm256_mul_ps(vr, vr);
  const __m256 vr4 = _mm256_mul_ps(vr2, vr2);
  const __m256 ve01 = _mm256_add_ps(vOne, vr);
  const __m256 ve23 = _mm256_fmadd_ps(vE3, vr, vE2);
  const __m256 ve45 = _mm256_fmadd_ps(vE5, vr, vE4);
  const __m256 vExpP = _mm256_fmadd_ps(vr4, ve45, _mm256_fmadd_ps(vr2, ve23, ve01));
  const __m256i vKi = _mm256_cvtps_epi32(vKf);
  const __m256 vScale = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(vKi, vBias), 23));
  const __m256 vExp = _mm256_and_ps(_mm256_mul_ps(vExpP, vScale), _mm256_cmp_ps(vz, vMinZ, _CMP_GT_OQ));

  const __m256 vErfAbs = _mm256_max_ps(_mm256_setzero_ps(), _mm256_fnmadd_ps(vPoly, vExp, vOne));
  const __m256 vErf = _mm256_xor_ps(vErfAbs, vSign);
  return _mm256_mul_ps(_mm256_mul_ps(vc2, vx), _mm256_add_ps(vc1, vErf));
}

// 2x-interleaved AVX2+FMA erf-GELU (16 floats/iter) with 1-NR rcp + Estrin polynomials for dual-FMA saturation.
__attribute__((always_inline, target("avx2,fma"))) static inline void fastErfGeluVec2Avx2Fma(
    __m256 vx0, __m256 vx1, __m256 vc0, __m256 vc1, __m256 vc2, __m256& out0, __m256& out1) {
  const __m256 vSignMask = _mm256_set1_ps(-0.0f);
  const __m256 vZero = _mm256_setzero_ps();
  const __m256 vOne = _mm256_set1_ps(1.0f);
  const __m256 vTwo = _mm256_set1_ps(2.0f);
  const __m256 vP = _mm256_set1_ps(0.3275911f);
  const __m256 vA1 = _mm256_set1_ps(0.254829592f);
  const __m256 vA2 = _mm256_set1_ps(-0.284496736f);
  const __m256 vA3 = _mm256_set1_ps(1.421413741f);
  const __m256 vA4 = _mm256_set1_ps(-1.453152027f);
  const __m256 vA5 = _mm256_set1_ps(1.061405429f);
  const __m256 vLog2E = _mm256_set1_ps(1.4426950408889634f);
  const __m256 vNegLn2Hi = _mm256_set1_ps(-0.693359375f);
  const __m256 vLn2Lo = _mm256_set1_ps(0.00021219444005469058f);
  const __m256 vMinZ = _mm256_set1_ps(-87.3f);
  const __m256 vE2 = _mm256_set1_ps(0.5f);
  const __m256 vE3 = _mm256_set1_ps(0.1666666716f);
  const __m256 vE4 = _mm256_set1_ps(0.0416666679f);
  const __m256 vE5 = _mm256_set1_ps(0.00833333377f);
  const __m256i vBias = _mm256_set1_epi32(127);

  const __m256 vu0 = _mm256_mul_ps(vx0, vc0);
  const __m256 vu1 = _mm256_mul_ps(vx1, vc0);
  const __m256 vSign0 = _mm256_and_ps(vu0, vSignMask);
  const __m256 vSign1 = _mm256_and_ps(vu1, vSignMask);
  const __m256 vy0 = _mm256_andnot_ps(vSignMask, vu0);
  const __m256 vy1 = _mm256_andnot_ps(vSignMask, vu1);

  const __m256 vd0 = _mm256_fmadd_ps(vP, vy0, vOne);
  const __m256 vd1 = _mm256_fmadd_ps(vP, vy1, vOne);
  __m256 vt0 = _mm256_rcp_ps(vd0);
  __m256 vt1 = _mm256_rcp_ps(vd1);
  vt0 = _mm256_mul_ps(vt0, _mm256_fnmadd_ps(vd0, vt0, vTwo));
  vt1 = _mm256_mul_ps(vt1, _mm256_fnmadd_ps(vd1, vt1, vTwo));

  const __m256 vt20 = _mm256_mul_ps(vt0, vt0);
  const __m256 vt21 = _mm256_mul_ps(vt1, vt1);
  const __m256 vt40 = _mm256_mul_ps(vt20, vt20);
  const __m256 vt41 = _mm256_mul_ps(vt21, vt21);
  const __m256 vp01_0 = _mm256_fmadd_ps(vA2, vt0, vA1);
  const __m256 vp01_1 = _mm256_fmadd_ps(vA2, vt1, vA1);
  const __m256 vp23_0 = _mm256_fmadd_ps(vA4, vt0, vA3);
  const __m256 vp23_1 = _mm256_fmadd_ps(vA4, vt1, vA3);
  const __m256 vPoly0 = _mm256_mul_ps(vt0, _mm256_fmadd_ps(vt40, vA5, _mm256_fmadd_ps(vt20, vp23_0, vp01_0)));
  const __m256 vPoly1 = _mm256_mul_ps(vt1, _mm256_fmadd_ps(vt41, vA5, _mm256_fmadd_ps(vt21, vp23_1, vp01_1)));

  const __m256 vz0 = _mm256_sub_ps(vZero, _mm256_mul_ps(vy0, vy0));
  const __m256 vz1 = _mm256_sub_ps(vZero, _mm256_mul_ps(vy1, vy1));
  const __m256 vzC0 = _mm256_max_ps(vz0, vMinZ);
  const __m256 vzC1 = _mm256_max_ps(vz1, vMinZ);
  const __m256 vKf0 = _mm256_round_ps(_mm256_mul_ps(vzC0, vLog2E), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256 vKf1 = _mm256_round_ps(_mm256_mul_ps(vzC1, vLog2E), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 vr0 = _mm256_fmadd_ps(vKf0, vNegLn2Hi, vzC0);
  __m256 vr1 = _mm256_fmadd_ps(vKf1, vNegLn2Hi, vzC1);
  vr0 = _mm256_fmadd_ps(vKf0, vLn2Lo, vr0);
  vr1 = _mm256_fmadd_ps(vKf1, vLn2Lo, vr1);

  const __m256 vr20 = _mm256_mul_ps(vr0, vr0);
  const __m256 vr21 = _mm256_mul_ps(vr1, vr1);
  const __m256 vr40 = _mm256_mul_ps(vr20, vr20);
  const __m256 vr41 = _mm256_mul_ps(vr21, vr21);
  const __m256 ve01_0 = _mm256_add_ps(vOne, vr0);
  const __m256 ve01_1 = _mm256_add_ps(vOne, vr1);
  const __m256 ve23_0 = _mm256_fmadd_ps(vE3, vr0, vE2);
  const __m256 ve23_1 = _mm256_fmadd_ps(vE3, vr1, vE2);
  const __m256 ve45_0 = _mm256_fmadd_ps(vE5, vr0, vE4);
  const __m256 ve45_1 = _mm256_fmadd_ps(vE5, vr1, vE4);
  const __m256 vExpP0 = _mm256_fmadd_ps(vr40, ve45_0, _mm256_fmadd_ps(vr20, ve23_0, ve01_0));
  const __m256 vExpP1 = _mm256_fmadd_ps(vr41, ve45_1, _mm256_fmadd_ps(vr21, ve23_1, ve01_1));

  const __m256 vScale0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(vKf0), vBias), 23));
  const __m256 vScale1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(vKf1), vBias), 23));
  const __m256 vExp0 = _mm256_and_ps(_mm256_mul_ps(vExpP0, vScale0), _mm256_cmp_ps(vz0, vMinZ, _CMP_GT_OQ));
  const __m256 vExp1 = _mm256_and_ps(_mm256_mul_ps(vExpP1, vScale1), _mm256_cmp_ps(vz1, vMinZ, _CMP_GT_OQ));

  const __m256 vErf0 = _mm256_xor_ps(_mm256_max_ps(vZero, _mm256_fnmadd_ps(vPoly0, vExp0, vOne)), vSign0);
  const __m256 vErf1 = _mm256_xor_ps(_mm256_max_ps(vZero, _mm256_fnmadd_ps(vPoly1, vExp1, vOne)), vSign1);
  out0 = _mm256_mul_ps(_mm256_mul_ps(vc2, vx0), _mm256_add_ps(vc1, vErf0));
  out1 = _mm256_mul_ps(_mm256_mul_ps(vc2, vx1), _mm256_add_ps(vc1, vErf1));
}

__attribute__((target("avx2,fma"))) static void fastErfGeluPlainAvx2Fma(
    const float* x, float* z, LongType n, float c0, float c1, float c2) {
  const __m256 vc0 = _mm256_set1_ps(c0);
  const __m256 vc1 = _mm256_set1_ps(c1);
  const __m256 vc2 = _mm256_set1_ps(c2);
  LongType i = 0;
  for (; i + 16 <= n; i += 16) {
    __m256 g0, g1;
    fastErfGeluVec2Avx2Fma(_mm256_loadu_ps(x + i), _mm256_loadu_ps(x + i + 8), vc0, vc1, vc2, g0, g1);
    _mm256_storeu_ps(z + i, g0);
    _mm256_storeu_ps(z + i + 8, g1);
  }
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_ps(z + i, fastErfGeluVecAvx2Fma(_mm256_loadu_ps(x + i), vc0, vc1, vc2));
  }
  for (; i < n; ++i) {
    z[i] = c2 * x[i] * (c1 + std::erff(x[i] * c0));
  }
}

template <bool WriteAddOut>
__attribute__((target("avx2,fma"))) static void fastErfGeluResMaskVecAvx2Fma(
    const float* x, const float* res, const float* mask, float* addOut, float* z, LongType n, float c0, float c1,
    float c2) {
  const __m256 vc0 = _mm256_set1_ps(c0);
  const __m256 vc1 = _mm256_set1_ps(c1);
  const __m256 vc2 = _mm256_set1_ps(c2);
  LongType i = 0;
  for (; i + 16 <= n; i += 16) {
    __m256 g0, g1;
    fastErfGeluVec2Avx2Fma(_mm256_loadu_ps(x + i), _mm256_loadu_ps(x + i + 8), vc0, vc1, vc2, g0, g1);
    const __m256 s0 = _mm256_add_ps(_mm256_loadu_ps(res + i), g0);
    const __m256 s1 = _mm256_add_ps(_mm256_loadu_ps(res + i + 8), g1);
    if constexpr (WriteAddOut) {
      _mm256_storeu_ps(addOut + i, s0);
      _mm256_storeu_ps(addOut + i + 8, s1);
    }
    _mm256_storeu_ps(z + i, _mm256_mul_ps(s0, _mm256_loadu_ps(mask + i)));
    _mm256_storeu_ps(z + i + 8, _mm256_mul_ps(s1, _mm256_loadu_ps(mask + i + 8)));
  }
  for (; i + 8 <= n; i += 8) {
    const __m256 g0 = fastErfGeluVecAvx2Fma(_mm256_loadu_ps(x + i), vc0, vc1, vc2);
    const __m256 s0 = _mm256_add_ps(_mm256_loadu_ps(res + i), g0);
    if constexpr (WriteAddOut) _mm256_storeu_ps(addOut + i, s0);
    _mm256_storeu_ps(z + i, _mm256_mul_ps(s0, _mm256_loadu_ps(mask + i)));
  }
  for (; i < n; ++i) {
    const float sum = res[i] + c2 * x[i] * (c1 + std::erff(x[i] * c0));
    if constexpr (WriteAddOut) addOut[i] = sum;
    z[i] = sum * mask[i];
  }
}

template <bool WriteAddOut>
__attribute__((target("avx2,fma"))) static void fastErfGeluResMaskScalarAvx2Fma(
    const float* x, const float* res, float maskS, float* addOut, float* z, LongType n, float c0, float c1, float c2) {
  const __m256 vc0 = _mm256_set1_ps(c0);
  const __m256 vc1 = _mm256_set1_ps(c1);
  const __m256 vc2 = _mm256_set1_ps(c2);
  const __m256 vm = _mm256_set1_ps(maskS);
  LongType i = 0;
  for (; i + 16 <= n; i += 16) {
    __m256 g0, g1;
    fastErfGeluVec2Avx2Fma(_mm256_loadu_ps(x + i), _mm256_loadu_ps(x + i + 8), vc0, vc1, vc2, g0, g1);
    const __m256 s0 = _mm256_add_ps(_mm256_loadu_ps(res + i), g0);
    const __m256 s1 = _mm256_add_ps(_mm256_loadu_ps(res + i + 8), g1);
    if constexpr (WriteAddOut) {
      _mm256_storeu_ps(addOut + i, s0);
      _mm256_storeu_ps(addOut + i + 8, s1);
    }
    _mm256_storeu_ps(z + i, _mm256_mul_ps(s0, vm));
    _mm256_storeu_ps(z + i + 8, _mm256_mul_ps(s1, vm));
  }
  for (; i + 8 <= n; i += 8) {
    const __m256 g0 = fastErfGeluVecAvx2Fma(_mm256_loadu_ps(x + i), vc0, vc1, vc2);
    const __m256 s0 = _mm256_add_ps(_mm256_loadu_ps(res + i), g0);
    if constexpr (WriteAddOut) _mm256_storeu_ps(addOut + i, s0);
    _mm256_storeu_ps(z + i, _mm256_mul_ps(s0, vm));
  }
  for (; i < n; ++i) {
    const float sum = res[i] + c2 * x[i] * (c1 + std::erff(x[i] * c0));
    if constexpr (WriteAddOut) addOut[i] = sum;
    z[i] = sum * maskS;
  }
}

template <bool XScalar, bool YScalar>
__attribute__((target("avx2"))) static void fastWhereRangeAvx2(
    const uint8_t* cond, const float* x, const float* y, float xS, float yS, float* z, LongType start, LongType stop) {
  const __m256i vZeroI = _mm256_setzero_si256();
  const __m256 vXS = _mm256_set1_ps(xS);
  const __m256 vYS = _mm256_set1_ps(yS);
  LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    const __m128i b0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(cond + i));
    const __m128i b1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(cond + i + 8));
    const __m256i f0 = _mm256_cmpeq_epi32(_mm256_cvtepu8_epi32(b0), vZeroI);
    const __m256i f1 = _mm256_cmpeq_epi32(_mm256_cvtepu8_epi32(b1), vZeroI);
    const __m256 x0 = XScalar ? vXS : _mm256_loadu_ps(x + i);
    const __m256 y0 = YScalar ? vYS : _mm256_loadu_ps(y + i);
    const __m256 x1 = XScalar ? vXS : _mm256_loadu_ps(x + i + 8);
    const __m256 y1 = YScalar ? vYS : _mm256_loadu_ps(y + i + 8);
    _mm256_storeu_ps(z + i, _mm256_blendv_ps(x0, y0, _mm256_castsi256_ps(f0)));
    _mm256_storeu_ps(z + i + 8, _mm256_blendv_ps(x1, y1, _mm256_castsi256_ps(f1)));
  }
  for (; i + 8 <= stop; i += 8) {
    const __m128i b0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(cond + i));
    const __m256i f0 = _mm256_cmpeq_epi32(_mm256_cvtepu8_epi32(b0), vZeroI);
    const __m256 x0 = XScalar ? vXS : _mm256_loadu_ps(x + i);
    const __m256 y0 = YScalar ? vYS : _mm256_loadu_ps(y + i);
    _mm256_storeu_ps(z + i, _mm256_blendv_ps(x0, y0, _mm256_castsi256_ps(f0)));
  }
  for (; i < stop; ++i) {
    z[i] = (cond[i] != 0) ? (XScalar ? xS : x[i]) : (YScalar ? yS : y[i]);
  }
}
#elif defined(__aarch64__)
static inline float32x4_t fastErfGeluVecNeon(float32x4_t vx, float32x4_t vc0, float32x4_t vc1, float32x4_t vc2) {
  const uint32x4_t vSignMask = vdupq_n_u32(0x80000000u);
  const float32x4_t vZero = vdupq_n_f32(0.0f);
  const float32x4_t vOne = vdupq_n_f32(1.0f);
  const float32x4_t vP = vdupq_n_f32(0.3275911f);
  const float32x4_t vA1 = vdupq_n_f32(0.254829592f);
  const float32x4_t vA2 = vdupq_n_f32(-0.284496736f);
  const float32x4_t vA3 = vdupq_n_f32(1.421413741f);
  const float32x4_t vA4 = vdupq_n_f32(-1.453152027f);
  const float32x4_t vA5 = vdupq_n_f32(1.061405429f);
  const float32x4_t vLog2E = vdupq_n_f32(1.4426950408889634f);
  const float32x4_t vNegLn2Hi = vdupq_n_f32(-0.693359375f);
  const float32x4_t vLn2Lo = vdupq_n_f32(0.00021219444005469058f);
  const float32x4_t vMinZ = vdupq_n_f32(-87.3f);
  const float32x4_t vE2 = vdupq_n_f32(0.5f);
  const float32x4_t vE3 = vdupq_n_f32(0.1666666716f);
  const float32x4_t vE4 = vdupq_n_f32(0.0416666679f);
  const float32x4_t vE5 = vdupq_n_f32(0.00833333377f);
  const int32x4_t vBias = vdupq_n_s32(127);

  const float32x4_t vu = vmulq_f32(vx, vc0);
  const uint32x4_t vSign = vandq_u32(vreinterpretq_u32_f32(vu), vSignMask);
  const float32x4_t vy = vabsq_f32(vu);

  // 2-NR NEON reciprocal (24-bit FP32 exact, avoids slow Cortex-A72 vdivq_f32).
  const float32x4_t vDenom = vfmaq_f32(vOne, vP, vy);
  float32x4_t vt = vrecpeq_f32(vDenom);
  vt = vmulq_f32(vt, vrecpsq_f32(vDenom, vt));
  vt = vmulq_f32(vt, vrecpsq_f32(vDenom, vt));
  const float32x4_t vt2 = vmulq_f32(vt, vt);
  const float32x4_t vt4 = vmulq_f32(vt2, vt2);
  const float32x4_t vp01 = vfmaq_f32(vA1, vA2, vt);
  const float32x4_t vp23 = vfmaq_f32(vA3, vA4, vt);
  const float32x4_t vPoly = vmulq_f32(vt, vfmaq_f32(vfmaq_f32(vp01, vt2, vp23), vt4, vA5));

  const float32x4_t vz = vnegq_f32(vmulq_f32(vy, vy));
  const float32x4_t vzClamped = vmaxq_f32(vz, vMinZ);
  const float32x4_t vKf = vrndnq_f32(vmulq_f32(vzClamped, vLog2E));
  float32x4_t vr = vfmaq_f32(vzClamped, vKf, vNegLn2Hi);
  vr = vfmaq_f32(vr, vKf, vLn2Lo);
  const float32x4_t vr2 = vmulq_f32(vr, vr);
  const float32x4_t vr4 = vmulq_f32(vr2, vr2);
  const float32x4_t ve01 = vaddq_f32(vOne, vr);
  const float32x4_t ve23 = vfmaq_f32(vE2, vE3, vr);
  const float32x4_t ve45 = vfmaq_f32(vE4, vE5, vr);
  const float32x4_t vExpP = vfmaq_f32(vfmaq_f32(ve01, vr2, ve23), vr4, ve45);
  const int32x4_t vKi = vcvtq_s32_f32(vKf);
  const float32x4_t vScale = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vKi, vBias), 23));
  const float32x4_t vExp = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(vmulq_f32(vExpP, vScale)),
                                                           vcgtq_f32(vz, vMinZ)));

  const float32x4_t vErfAbs = vmaxq_f32(vZero, vfmsq_f32(vOne, vPoly, vExp));
  const float32x4_t vErf = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vErfAbs), vSign));
  return vmulq_f32(vmulq_f32(vc2, vx), vaddq_f32(vc1, vErf));
}

static inline void fastErfGeluVec2Neon(float32x4_t vx0, float32x4_t vx1, float32x4_t vc0, float32x4_t vc1,
                                       float32x4_t vc2, float32x4_t& out0, float32x4_t& out1) {
  const uint32x4_t vSignMask = vdupq_n_u32(0x80000000u);
  const float32x4_t vZero = vdupq_n_f32(0.0f);
  const float32x4_t vOne = vdupq_n_f32(1.0f);
  const float32x4_t vP = vdupq_n_f32(0.3275911f);
  const float32x4_t vA1 = vdupq_n_f32(0.254829592f);
  const float32x4_t vA2 = vdupq_n_f32(-0.284496736f);
  const float32x4_t vA3 = vdupq_n_f32(1.421413741f);
  const float32x4_t vA4 = vdupq_n_f32(-1.453152027f);
  const float32x4_t vA5 = vdupq_n_f32(1.061405429f);
  const float32x4_t vLog2E = vdupq_n_f32(1.4426950408889634f);
  const float32x4_t vNegLn2Hi = vdupq_n_f32(-0.693359375f);
  const float32x4_t vLn2Lo = vdupq_n_f32(0.00021219444005469058f);
  const float32x4_t vMinZ = vdupq_n_f32(-87.3f);
  const float32x4_t vE2 = vdupq_n_f32(0.5f);
  const float32x4_t vE3 = vdupq_n_f32(0.1666666716f);
  const float32x4_t vE4 = vdupq_n_f32(0.0416666679f);
  const float32x4_t vE5 = vdupq_n_f32(0.00833333377f);
  const int32x4_t vBias = vdupq_n_s32(127);

  const float32x4_t vu0 = vmulq_f32(vx0, vc0);
  const float32x4_t vu1 = vmulq_f32(vx1, vc0);
  const uint32x4_t vSign0 = vandq_u32(vreinterpretq_u32_f32(vu0), vSignMask);
  const uint32x4_t vSign1 = vandq_u32(vreinterpretq_u32_f32(vu1), vSignMask);
  const float32x4_t vy0 = vabsq_f32(vu0);
  const float32x4_t vy1 = vabsq_f32(vu1);

  const float32x4_t vd0 = vfmaq_f32(vOne, vP, vy0);
  const float32x4_t vd1 = vfmaq_f32(vOne, vP, vy1);
  float32x4_t vt0 = vrecpeq_f32(vd0);
  float32x4_t vt1 = vrecpeq_f32(vd1);
  vt0 = vmulq_f32(vt0, vrecpsq_f32(vd0, vt0));
  vt1 = vmulq_f32(vt1, vrecpsq_f32(vd1, vt1));
  vt0 = vmulq_f32(vt0, vrecpsq_f32(vd0, vt0));
  vt1 = vmulq_f32(vt1, vrecpsq_f32(vd1, vt1));

  const float32x4_t vt20 = vmulq_f32(vt0, vt0);
  const float32x4_t vt21 = vmulq_f32(vt1, vt1);
  const float32x4_t vt40 = vmulq_f32(vt20, vt20);
  const float32x4_t vt41 = vmulq_f32(vt21, vt21);
  const float32x4_t vp01_0 = vfmaq_f32(vA1, vA2, vt0);
  const float32x4_t vp01_1 = vfmaq_f32(vA1, vA2, vt1);
  const float32x4_t vp23_0 = vfmaq_f32(vA3, vA4, vt0);
  const float32x4_t vp23_1 = vfmaq_f32(vA3, vA4, vt1);
  const float32x4_t vPoly0 = vmulq_f32(vt0, vfmaq_f32(vfmaq_f32(vp01_0, vt20, vp23_0), vt40, vA5));
  const float32x4_t vPoly1 = vmulq_f32(vt1, vfmaq_f32(vfmaq_f32(vp01_1, vt21, vp23_1), vt41, vA5));

  const float32x4_t vz0 = vnegq_f32(vmulq_f32(vy0, vy0));
  const float32x4_t vz1 = vnegq_f32(vmulq_f32(vy1, vy1));
  const float32x4_t vzC0 = vmaxq_f32(vz0, vMinZ);
  const float32x4_t vzC1 = vmaxq_f32(vz1, vMinZ);
  const float32x4_t vKf0 = vrndnq_f32(vmulq_f32(vzC0, vLog2E));
  const float32x4_t vKf1 = vrndnq_f32(vmulq_f32(vzC1, vLog2E));
  float32x4_t vr0 = vfmaq_f32(vzC0, vKf0, vNegLn2Hi);
  float32x4_t vr1 = vfmaq_f32(vzC1, vKf1, vNegLn2Hi);
  vr0 = vfmaq_f32(vr0, vKf0, vLn2Lo);
  vr1 = vfmaq_f32(vr1, vKf1, vLn2Lo);

  const float32x4_t vr20 = vmulq_f32(vr0, vr0);
  const float32x4_t vr21 = vmulq_f32(vr1, vr1);
  const float32x4_t vr40 = vmulq_f32(vr20, vr20);
  const float32x4_t vr41 = vmulq_f32(vr21, vr21);
  const float32x4_t ve01_0 = vaddq_f32(vOne, vr0);
  const float32x4_t ve01_1 = vaddq_f32(vOne, vr1);
  const float32x4_t ve23_0 = vfmaq_f32(vE2, vE3, vr0);
  const float32x4_t ve23_1 = vfmaq_f32(vE2, vE3, vr1);
  const float32x4_t ve45_0 = vfmaq_f32(vE4, vE5, vr0);
  const float32x4_t ve45_1 = vfmaq_f32(vE4, vE5, vr1);
  const float32x4_t vExpP0 = vfmaq_f32(vfmaq_f32(ve01_0, vr20, ve23_0), vr40, ve45_0);
  const float32x4_t vExpP1 = vfmaq_f32(vfmaq_f32(ve01_1, vr21, ve23_1), vr41, ve45_1);

  const float32x4_t vScale0 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(vKf0), vBias), 23));
  const float32x4_t vScale1 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(vKf1), vBias), 23));
  const float32x4_t vExp0 = vreinterpretq_f32_u32(
      vandq_u32(vreinterpretq_u32_f32(vmulq_f32(vExpP0, vScale0)), vcgtq_f32(vz0, vMinZ)));
  const float32x4_t vExp1 = vreinterpretq_f32_u32(
      vandq_u32(vreinterpretq_u32_f32(vmulq_f32(vExpP1, vScale1)), vcgtq_f32(vz1, vMinZ)));

  const float32x4_t vErf0 = vreinterpretq_f32_u32(
      veorq_u32(vreinterpretq_u32_f32(vmaxq_f32(vZero, vfmsq_f32(vOne, vPoly0, vExp0))), vSign0));
  const float32x4_t vErf1 = vreinterpretq_f32_u32(
      veorq_u32(vreinterpretq_u32_f32(vmaxq_f32(vZero, vfmsq_f32(vOne, vPoly1, vExp1))), vSign1));
  out0 = vmulq_f32(vmulq_f32(vc2, vx0), vaddq_f32(vc1, vErf0));
  out1 = vmulq_f32(vmulq_f32(vc2, vx1), vaddq_f32(vc1, vErf1));
}

static void fastErfGeluPlainNeon(const float* x, float* z, LongType n, float c0, float c1, float c2) {
  const float32x4_t vc0 = vdupq_n_f32(c0);
  const float32x4_t vc1 = vdupq_n_f32(c1);
  const float32x4_t vc2 = vdupq_n_f32(c2);
  LongType i = 0;
  for (; i + 8 <= n; i += 8) {
    float32x4_t g0, g1;
    fastErfGeluVec2Neon(vld1q_f32(x + i), vld1q_f32(x + i + 4), vc0, vc1, vc2, g0, g1);
    vst1q_f32(z + i, g0);
    vst1q_f32(z + i + 4, g1);
  }
  for (; i + 4 <= n; i += 4) {
    vst1q_f32(z + i, fastErfGeluVecNeon(vld1q_f32(x + i), vc0, vc1, vc2));
  }
  for (; i < n; ++i) z[i] = c2 * x[i] * (c1 + std::erff(x[i] * c0));
}

template <bool WriteAddOut>
static void fastErfGeluResMaskVecNeon(const float* x, const float* res, const float* mask, float* addOut, float* z,
                                      LongType n, float c0, float c1, float c2) {
  const float32x4_t vc0 = vdupq_n_f32(c0);
  const float32x4_t vc1 = vdupq_n_f32(c1);
  const float32x4_t vc2 = vdupq_n_f32(c2);
  LongType i = 0;
  for (; i + 8 <= n; i += 8) {
    float32x4_t g0, g1;
    fastErfGeluVec2Neon(vld1q_f32(x + i), vld1q_f32(x + i + 4), vc0, vc1, vc2, g0, g1);
    const float32x4_t s0 = vaddq_f32(vld1q_f32(res + i), g0);
    const float32x4_t s1 = vaddq_f32(vld1q_f32(res + i + 4), g1);
    if constexpr (WriteAddOut) {
      vst1q_f32(addOut + i, s0);
      vst1q_f32(addOut + i + 4, s1);
    }
    vst1q_f32(z + i, vmulq_f32(s0, vld1q_f32(mask + i)));
    vst1q_f32(z + i + 4, vmulq_f32(s1, vld1q_f32(mask + i + 4)));
  }
  for (; i + 4 <= n; i += 4) {
    const float32x4_t g0 = fastErfGeluVecNeon(vld1q_f32(x + i), vc0, vc1, vc2);
    const float32x4_t s0 = vaddq_f32(vld1q_f32(res + i), g0);
    if constexpr (WriteAddOut) vst1q_f32(addOut + i, s0);
    vst1q_f32(z + i, vmulq_f32(s0, vld1q_f32(mask + i)));
  }
  for (; i < n; ++i) {
    const float sum = res[i] + c2 * x[i] * (c1 + std::erff(x[i] * c0));
    if constexpr (WriteAddOut) addOut[i] = sum;
    z[i] = sum * mask[i];
  }
}

template <bool WriteAddOut>
static void fastErfGeluResMaskScalarNeon(const float* x, const float* res, float maskS, float* addOut, float* z,
                                         LongType n, float c0, float c1, float c2) {
  const float32x4_t vc0 = vdupq_n_f32(c0);
  const float32x4_t vc1 = vdupq_n_f32(c1);
  const float32x4_t vc2 = vdupq_n_f32(c2);
  const float32x4_t vm = vdupq_n_f32(maskS);
  LongType i = 0;
  for (; i + 8 <= n; i += 8) {
    float32x4_t g0, g1;
    fastErfGeluVec2Neon(vld1q_f32(x + i), vld1q_f32(x + i + 4), vc0, vc1, vc2, g0, g1);
    const float32x4_t s0 = vaddq_f32(vld1q_f32(res + i), g0);
    const float32x4_t s1 = vaddq_f32(vld1q_f32(res + i + 4), g1);
    if constexpr (WriteAddOut) {
      vst1q_f32(addOut + i, s0);
      vst1q_f32(addOut + i + 4, s1);
    }
    vst1q_f32(z + i, vmulq_f32(s0, vm));
    vst1q_f32(z + i + 4, vmulq_f32(s1, vm));
  }
  for (; i + 4 <= n; i += 4) {
    const float32x4_t g0 = fastErfGeluVecNeon(vld1q_f32(x + i), vc0, vc1, vc2);
    const float32x4_t s0 = vaddq_f32(vld1q_f32(res + i), g0);
    if constexpr (WriteAddOut) vst1q_f32(addOut + i, s0);
    vst1q_f32(z + i, vmulq_f32(s0, vm));
  }
  for (; i < n; ++i) {
    const float sum = res[i] + c2 * x[i] * (c1 + std::erff(x[i] * c0));
    if constexpr (WriteAddOut) addOut[i] = sum;
    z[i] = sum * maskS;
  }
}

template <bool XScalar, bool YScalar>
static void fastWhereRangeNeon(const uint8_t* cond, const float* x, const float* y, float xS, float yS, float* z,
                               LongType start, LongType stop) {
  const uint32x4_t vZero = vdupq_n_u32(0);
  const float32x4_t vXS = vdupq_n_f32(xS);
  const float32x4_t vYS = vdupq_n_f32(yS);
  LongType i = start;
  for (; i + 8 <= stop; i += 8) {
    const uint16x8_t u16 = vmovl_u8(vld1_u8(cond + i));
    const uint32x4_t m0 = vtstq_u32(vmovl_u16(vget_low_u16(u16)), vdupq_n_u32(0xFFu));
    const uint32x4_t m1 = vtstq_u32(vmovl_u16(vget_high_u16(u16)), vdupq_n_u32(0xFFu));
    (void)vZero;
    const float32x4_t x0 = XScalar ? vXS : vld1q_f32(x + i);
    const float32x4_t y0 = YScalar ? vYS : vld1q_f32(y + i);
    const float32x4_t x1 = XScalar ? vXS : vld1q_f32(x + i + 4);
    const float32x4_t y1 = YScalar ? vYS : vld1q_f32(y + i + 4);
    vst1q_f32(z + i, vbslq_f32(m0, x0, y0));
    vst1q_f32(z + i + 4, vbslq_f32(m1, x1, y1));
  }
  for (; i < stop; ++i) {
    z[i] = (cond[i] != 0) ? (XScalar ? xS : x[i]) : (YScalar ? yS : y[i]);
  }
}
#endif

static void runFastErfGeluF32(const float* x, const float* res, const float* mask, float* addOut, float* z,
                              LongType zLen, float c0, float c1, float c2, bool hasResMask, FastBinMode maskMode,
                              LongType mid, LongType inner) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2Fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  constexpr bool useAvx2Fma = false;
#endif
  auto runPlainSlice = [&](LongType s0, LongType s1) {
    const LongType len = s1 - s0;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2Fma) {
      fastErfGeluPlainAvx2Fma(x + s0, z + s0, len, c0, c1, c2);
      return;
    }
#elif defined(__aarch64__)
    (void)useAvx2Fma;
    fastErfGeluPlainNeon(x + s0, z + s0, len, c0, c1, c2);
    return;
#endif
    for (LongType i = s0; i < s1; ++i) z[i] = c2 * x[i] * (c1 + std::erff(x[i] * c0));
  };

  if (!hasResMask) {
    if (zLen >= 8192) {
      const bool useDecode = (zLen <= 32768);
      const int maxT = useDecode ? sd::detail::cpuDecodeSpinPoolMaxThreads() : sd::detail::cpuWideSpinPoolMaxThreads();
      const int nTasks = static_cast<int>(std::min<LongType>(maxT, std::max<LongType>(1, zLen / 4096)));
      if (nTasks >= 2) {
        struct GeluCtx {
          decltype(runPlainSlice)* fn;
          LongType zLen;
          int nTasks;
        } ctx{&runPlainSlice, zLen, nTasks};
        auto taskFn = [](int tid, void* vctx) {
          auto* c = static_cast<GeluCtx*>(vctx);
          const LongType p0 =
              (tid == 0) ? 0 : (((static_cast<LongType>(tid) * c->zLen) / c->nTasks) & ~static_cast<LongType>(15));
          const LongType p1 = (tid + 1 == c->nTasks)
                                  ? c->zLen
                                  : (((static_cast<LongType>(tid + 1) * c->zLen) / c->nTasks) & ~static_cast<LongType>(15));
          if (p0 < p1) (*(c->fn))(p0, p1);
        };
        if (useDecode ? sd::detail::tryRunCpuDecodeSpinTasks(nTasks, taskFn, &ctx)
                      : sd::detail::tryRunCpuWideSpinTasks(nTasks, taskFn, &ctx)) {
          return;
        }
      }
    }
    runPlainSlice(0, zLen);
    return;
  }

  const bool writeAdd = (addOut != nullptr);
  auto runResMaskVec = [&](const float* xp, const float* rp, const float* mp, float* ap, float* zp, LongType len) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2Fma) {
      if (writeAdd) fastErfGeluResMaskVecAvx2Fma<true>(xp, rp, mp, ap, zp, len, c0, c1, c2);
      else fastErfGeluResMaskVecAvx2Fma<false>(xp, rp, mp, ap, zp, len, c0, c1, c2);
      return;
    }
#elif defined(__aarch64__)
    if (writeAdd) fastErfGeluResMaskVecNeon<true>(xp, rp, mp, ap, zp, len, c0, c1, c2);
    else fastErfGeluResMaskVecNeon<false>(xp, rp, mp, ap, zp, len, c0, c1, c2);
    return;
#endif
    for (LongType i = 0; i < len; ++i) {
      const float sum = rp[i] + c2 * xp[i] * (c1 + std::erff(xp[i] * c0));
      if (writeAdd) ap[i] = sum;
      zp[i] = sum * mp[i];
    }
  };
  auto runResMaskScalar = [&](const float* xp, const float* rp, float mS, float* ap, float* zp, LongType len) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2Fma) {
      if (writeAdd) fastErfGeluResMaskScalarAvx2Fma<true>(xp, rp, mS, ap, zp, len, c0, c1, c2);
      else fastErfGeluResMaskScalarAvx2Fma<false>(xp, rp, mS, ap, zp, len, c0, c1, c2);
      return;
    }
#elif defined(__aarch64__)
    if (writeAdd) fastErfGeluResMaskScalarNeon<true>(xp, rp, mS, ap, zp, len, c0, c1, c2);
    else fastErfGeluResMaskScalarNeon<false>(xp, rp, mS, ap, zp, len, c0, c1, c2);
    return;
#endif
    for (LongType i = 0; i < len; ++i) {
      const float sum = rp[i] + c2 * xp[i] * (c1 + std::erff(xp[i] * c0));
      if (writeAdd) ap[i] = sum;
      zp[i] = sum * mS;
    }
  };

  if (maskMode == FastBinMode::FLAT || maskMode == FastBinMode::SCALAR_B) {
    const bool scalarMask = (maskMode == FastBinMode::SCALAR_B);
    const float mS = scalarMask ? mask[0] : 1.0f;
    auto runFlatSlice = [&](LongType s0, LongType s1) {
      const LongType len = s1 - s0;
      float* ap = writeAdd ? (addOut + s0) : nullptr;
      if (scalarMask) runResMaskScalar(x + s0, res + s0, mS, ap, z + s0, len);
      else runResMaskVec(x + s0, res + s0, mask + s0, ap, z + s0, len);
    };
    if (zLen >= 8192) {
      const bool useDecode = (zLen <= 32768);
      const int maxT = useDecode ? sd::detail::cpuDecodeSpinPoolMaxThreads() : sd::detail::cpuWideSpinPoolMaxThreads();
      const int nTasks = static_cast<int>(std::min<LongType>(maxT, std::max<LongType>(1, zLen / 4096)));
      if (nTasks >= 2) {
        struct FlatCtx {
          decltype(runFlatSlice)* fn;
          LongType zLen;
          int nTasks;
        } ctx{&runFlatSlice, zLen, nTasks};
        auto taskFn = [](int tid, void* vctx) {
          auto* c = static_cast<FlatCtx*>(vctx);
          const LongType p0 =
              (tid == 0) ? 0 : (((static_cast<LongType>(tid) * c->zLen) / c->nTasks) & ~static_cast<LongType>(15));
          const LongType p1 = (tid + 1 == c->nTasks)
                                  ? c->zLen
                                  : (((static_cast<LongType>(tid + 1) * c->zLen) / c->nTasks) & ~static_cast<LongType>(15));
          if (p0 < p1) (*(c->fn))(p0, p1);
        };
        if (useDecode ? sd::detail::tryRunCpuDecodeSpinTasks(nTasks, taskFn, &ctx)
                      : sd::detail::tryRunCpuWideSpinTasks(nTasks, taskFn, &ctx)) {
          return;
        }
      }
    }
    runFlatSlice(0, zLen);
    return;
  }

  const LongType numRows = zLen / inner;
  auto runRows = [&](LongType r0, LongType r1) {
    for (LongType r = r0; r < r1; ++r) {
      const LongType off = r * inner;
      float* ap = writeAdd ? (addOut + off) : nullptr;
      if (maskMode == FastBinMode::ROW_CONST_B) {
        runResMaskScalar(x + off, res + off, mask[r % mid], ap, z + off, inner);
      } else {
        runResMaskVec(x + off, res + off, mask, ap, z + off, inner);
      }
    }
  };
  if (numRows >= 2 && zLen >= 8192) {
    const bool useDecode = (zLen <= 32768);
    const int maxT = useDecode ? sd::detail::cpuDecodeSpinPoolMaxThreads() : sd::detail::cpuWideSpinPoolMaxThreads();
    const int nTasks = static_cast<int>(std::min<LongType>(maxT, std::min<LongType>(numRows, std::max<LongType>(1, zLen / 4096))));
    if (nTasks >= 2) {
      struct RowCtx {
        decltype(runRows)* fn;
        LongType numRows;
        int nTasks;
      } ctx{&runRows, numRows, nTasks};
      auto taskFn = [](int tid, void* vctx) {
        auto* c = static_cast<RowCtx*>(vctx);
        const LongType r0 = (static_cast<LongType>(tid) * c->numRows) / c->nTasks;
        const LongType r1 = (static_cast<LongType>(tid + 1) * c->numRows) / c->nTasks;
        if (r0 < r1) (*(c->fn))(r0, r1);
      };
      if (useDecode ? sd::detail::tryRunCpuDecodeSpinTasks(nTasks, taskFn, &ctx)
                    : sd::detail::tryRunCpuWideSpinTasks(nTasks, taskFn, &ctx)) {
        return;
      }
    }
  }
  runRows(0, numRows);
}

// Wave 121 CPU: single-pass fused 2D-transposed-input Erf-GELU (+ optional residual add + mask mul).
// Eliminates the separate transpose spin-dispatch + 196 KB intermediate write/read on Piper's 24x
// permute([0,2,1]) -> fast_erf_gelu / fast_erf_gelu_add_mul calls ([1, 192, 256]{strides=[49152,1,192]}).
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
__attribute__((target("avx2,fma"))) static void fastErfGeluTransposedPlainAvx2Fma(
    const float* src, float* z, LongType rBegin, LongType rFinish, LongType cols, LongType colStride,
    float c0, float c1, float c2) {
  const __m256 vc0 = _mm256_set1_ps(c0);
  const __m256 vc1 = _mm256_set1_ps(c1);
  const __m256 vc2 = _mm256_set1_ps(c2);
  LongType r0 = rBegin;
  for (; r0 + 8 <= rFinish; r0 += 8) {
    LongType col0 = 0;
    for (; col0 + 8 <= cols; col0 += 8) {
      __m256 x0, x1, x2, x3, x4, x5, x6, x7;
      transpose8x8Avx2(src, colStride, r0, col0, x0, x1, x2, x3, x4, x5, x6, x7);
      __m256 g0, g1, g2, g3, g4, g5, g6, g7;
      fastErfGeluVec2Avx2Fma(x0, x1, vc0, vc1, vc2, g0, g1);
      fastErfGeluVec2Avx2Fma(x2, x3, vc0, vc1, vc2, g2, g3);
      fastErfGeluVec2Avx2Fma(x4, x5, vc0, vc1, vc2, g4, g5);
      fastErfGeluVec2Avx2Fma(x6, x7, vc0, vc1, vc2, g6, g7);
      _mm256_storeu_ps(z + (r0 + 0) * cols + col0, g0);
      _mm256_storeu_ps(z + (r0 + 1) * cols + col0, g1);
      _mm256_storeu_ps(z + (r0 + 2) * cols + col0, g2);
      _mm256_storeu_ps(z + (r0 + 3) * cols + col0, g3);
      _mm256_storeu_ps(z + (r0 + 4) * cols + col0, g4);
      _mm256_storeu_ps(z + (r0 + 5) * cols + col0, g5);
      _mm256_storeu_ps(z + (r0 + 6) * cols + col0, g6);
      _mm256_storeu_ps(z + (r0 + 7) * cols + col0, g7);
    }
    for (LongType r = r0; r < r0 + 8; ++r) {
      float* zp = z + r * cols;
      for (LongType c = col0; c < cols; ++c) {
        const float xv = src[c * colStride + r];
        zp[c] = c2 * xv * (c1 + std::erff(xv * c0));
      }
    }
  }
  for (LongType r = r0; r < rFinish; ++r) {
    float* zp = z + r * cols;
    for (LongType c = 0; c < cols; ++c) {
      const float xv = src[c * colStride + r];
      zp[c] = c2 * xv * (c1 + std::erff(xv * c0));
    }
  }
}

template <bool WriteAddOut, int MaskKind>
__attribute__((target("avx2,fma"))) static void fastErfGeluTransposedResMaskAvx2Fma(
    const float* src, const float* res, const float* mask, float* addOut, float* z,
    LongType rBegin, LongType rFinish, LongType cols, LongType colStride, float c0, float c1, float c2) {
  // MaskKind: 0 = FLAT, 1 = LAST_AXIS_B (mask[cols]), 2 = SCALAR_B (mask[0])
  const __m256 vc0 = _mm256_set1_ps(c0);
  const __m256 vc1 = _mm256_set1_ps(c1);
  const __m256 vc2 = _mm256_set1_ps(c2);
  const __m256 vmScalar = (MaskKind == 2) ? _mm256_set1_ps(mask[0]) : _mm256_setzero_ps();
  LongType r0 = rBegin;
  for (; r0 + 8 <= rFinish; r0 += 8) {
    LongType col0 = 0;
    for (; col0 + 8 <= cols; col0 += 8) {
      __m256 x0, x1, x2, x3, x4, x5, x6, x7;
      transpose8x8Avx2(src, colStride, r0, col0, x0, x1, x2, x3, x4, x5, x6, x7);
      __m256 g[8];
      fastErfGeluVec2Avx2Fma(x0, x1, vc0, vc1, vc2, g[0], g[1]);
      fastErfGeluVec2Avx2Fma(x2, x3, vc0, vc1, vc2, g[2], g[3]);
      fastErfGeluVec2Avx2Fma(x4, x5, vc0, vc1, vc2, g[4], g[5]);
      fastErfGeluVec2Avx2Fma(x6, x7, vc0, vc1, vc2, g[6], g[7]);
      const __m256 vmShared = (MaskKind == 1) ? _mm256_loadu_ps(mask + col0) : vmScalar;
      for (int k = 0; k < 8; ++k) {
        const LongType off = (r0 + k) * cols + col0;
        const __m256 s = _mm256_add_ps(_mm256_loadu_ps(res + off), g[k]);
        if constexpr (WriteAddOut) _mm256_storeu_ps(addOut + off, s);
        const __m256 vm = (MaskKind == 0) ? _mm256_loadu_ps(mask + off) : vmShared;
        _mm256_storeu_ps(z + off, _mm256_mul_ps(s, vm));
      }
    }
    for (LongType r = r0; r < r0 + 8; ++r) {
      const LongType rowOff = r * cols;
      for (LongType c = col0; c < cols; ++c) {
        const float xv = src[c * colStride + r];
        const float sum = res[rowOff + c] + c2 * xv * (c1 + std::erff(xv * c0));
        if constexpr (WriteAddOut) addOut[rowOff + c] = sum;
        const float mv = (MaskKind == 0) ? mask[rowOff + c] : ((MaskKind == 1) ? mask[c] : mask[0]);
        z[rowOff + c] = sum * mv;
      }
    }
  }
  for (LongType r = r0; r < rFinish; ++r) {
    const LongType rowOff = r * cols;
    for (LongType c = 0; c < cols; ++c) {
      const float xv = src[c * colStride + r];
      const float sum = res[rowOff + c] + c2 * xv * (c1 + std::erff(xv * c0));
      if constexpr (WriteAddOut) addOut[rowOff + c] = sum;
      const float mv = (MaskKind == 0) ? mask[rowOff + c] : ((MaskKind == 1) ? mask[c] : mask[0]);
      z[rowOff + c] = sum * mv;
    }
  }
}
#elif defined(__aarch64__)
static void fastErfGeluTransposedPlainNeon(
    const float* src, float* z, LongType rBegin, LongType rFinish, LongType cols, LongType colStride,
    float c0, float c1, float c2) {
  const float32x4_t vc0 = vdupq_n_f32(c0);
  const float32x4_t vc1 = vdupq_n_f32(c1);
  const float32x4_t vc2 = vdupq_n_f32(c2);
  LongType r0 = rBegin;
  for (; r0 + 4 <= rFinish; r0 += 4) {
    LongType col0 = 0;
    for (; col0 + 4 <= cols; col0 += 4) {
      float32x4_t x0, x1, x2, x3;
      transpose4x4Neon(src, colStride, r0, col0, x0, x1, x2, x3);
      float32x4_t g0, g1, g2, g3;
      fastErfGeluVec2Neon(x0, x1, vc0, vc1, vc2, g0, g1);
      fastErfGeluVec2Neon(x2, x3, vc0, vc1, vc2, g2, g3);
      vst1q_f32(z + (r0 + 0) * cols + col0, g0);
      vst1q_f32(z + (r0 + 1) * cols + col0, g1);
      vst1q_f32(z + (r0 + 2) * cols + col0, g2);
      vst1q_f32(z + (r0 + 3) * cols + col0, g3);
    }
    for (LongType r = r0; r < r0 + 4; ++r) {
      float* zp = z + r * cols;
      for (LongType c = col0; c < cols; ++c) {
        const float xv = src[c * colStride + r];
        zp[c] = c2 * xv * (c1 + std::erff(xv * c0));
      }
    }
  }
  for (LongType r = r0; r < rFinish; ++r) {
    float* zp = z + r * cols;
    for (LongType c = 0; c < cols; ++c) {
      const float xv = src[c * colStride + r];
      zp[c] = c2 * xv * (c1 + std::erff(xv * c0));
    }
  }
}

template <bool WriteAddOut, int MaskKind>
static void fastErfGeluTransposedResMaskNeon(
    const float* src, const float* res, const float* mask, float* addOut, float* z,
    LongType rBegin, LongType rFinish, LongType cols, LongType colStride, float c0, float c1, float c2) {
  const float32x4_t vc0 = vdupq_n_f32(c0);
  const float32x4_t vc1 = vdupq_n_f32(c1);
  const float32x4_t vc2 = vdupq_n_f32(c2);
  const float32x4_t vmScalar = (MaskKind == 2) ? vdupq_n_f32(mask[0]) : vdupq_n_f32(0.0f);
  LongType r0 = rBegin;
  for (; r0 + 4 <= rFinish; r0 += 4) {
    LongType col0 = 0;
    for (; col0 + 4 <= cols; col0 += 4) {
      float32x4_t x0, x1, x2, x3;
      transpose4x4Neon(src, colStride, r0, col0, x0, x1, x2, x3);
      float32x4_t g[4];
      fastErfGeluVec2Neon(x0, x1, vc0, vc1, vc2, g[0], g[1]);
      fastErfGeluVec2Neon(x2, x3, vc0, vc1, vc2, g[2], g[3]);
      const float32x4_t vmShared = (MaskKind == 1) ? vld1q_f32(mask + col0) : vmScalar;
      for (int k = 0; k < 4; ++k) {
        const LongType off = (r0 + k) * cols + col0;
        const float32x4_t s = vaddq_f32(vld1q_f32(res + off), g[k]);
        if constexpr (WriteAddOut) vst1q_f32(addOut + off, s);
        const float32x4_t vm = (MaskKind == 0) ? vld1q_f32(mask + off) : vmShared;
        const float32x4_t prod = vmulq_f32(s, vm);
        vst1q_f32(z + off, prod);
      }
    }
    for (LongType r = r0; r < r0 + 4; ++r) {
      const LongType rowOff = r * cols;
      for (LongType c = col0; c < cols; ++c) {
        const float xv = src[c * colStride + r];
        const float sum = res[rowOff + c] + c2 * xv * (c1 + std::erff(xv * c0));
        if constexpr (WriteAddOut) addOut[rowOff + c] = sum;
        const float mv = (MaskKind == 0) ? mask[rowOff + c] : ((MaskKind == 1) ? mask[c] : mask[0]);
        z[rowOff + c] = sum * mv;
      }
    }
  }
  for (LongType r = r0; r < rFinish; ++r) {
    const LongType rowOff = r * cols;
    for (LongType c = 0; c < cols; ++c) {
      const float xv = src[c * colStride + r];
      const float sum = res[rowOff + c] + c2 * xv * (c1 + std::erff(xv * c0));
      if constexpr (WriteAddOut) addOut[rowOff + c] = sum;
      const float mv = (MaskKind == 0) ? mask[rowOff + c] : ((MaskKind == 1) ? mask[c] : mask[0]);
      z[rowOff + c] = sum * mv;
    }
  }
}
#endif

static bool tryRunFastErfGeluTransposed2dF32(NDArray* xArr, const float* res, const float* mask, float* addOut,
                                             float* z, float c0, float c1, float c2, bool hasResMask,
                                             FastBinMode maskMode, LongType inner) {
  const int rank = xArr->rankOf();
  if (rank < 2) return false;
  const LongType* dims = shape::shapeOf(xArr->shapeInfo());
  const LongType* strides = shape::stride(xArr->shapeInfo());
  if (strides[rank - 2] != 1 || strides[rank - 1] < dims[rank - 2]) return false;
  for (int d = 0; d < rank - 2; ++d) {
    if (dims[d] != 1) return false;
  }
  const LongType rows = dims[rank - 2];
  const LongType cols = dims[rank - 1];
  const LongType colStride = strides[rank - 1];
  if (rows <= 0 || cols <= 0) return false;
  int maskKind = -1;
  if (hasResMask) {
    if (maskMode == FastBinMode::FLAT) maskKind = 0;
    else if (maskMode == FastBinMode::LAST_AXIS_B && inner == cols) maskKind = 1;
    else if (maskMode == FastBinMode::SCALAR_B) maskKind = 2;
    else return false;
  }
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2Fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  if (!useAvx2Fma) return false;
  constexpr LongType kAlign = 8;
#elif defined(__aarch64__)
  constexpr LongType kAlign = 4;
#else
  return false;
#endif
  const auto* src = static_cast<const float*>(xArr->bufferWithOffset(0));
  const bool writeAdd = (addOut != nullptr);
  auto runRange = [&](LongType r0, LongType r1) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (!hasResMask) {
      fastErfGeluTransposedPlainAvx2Fma(src, z, r0, r1, cols, colStride, c0, c1, c2);
    } else if (maskKind == 0) {
      if (writeAdd) fastErfGeluTransposedResMaskAvx2Fma<true, 0>(src, res, mask, addOut, z, r0, r1, cols, colStride, c0, c1, c2);
      else fastErfGeluTransposedResMaskAvx2Fma<false, 0>(src, res, mask, addOut, z, r0, r1, cols, colStride, c0, c1, c2);
    } else if (maskKind == 1) {
      if (writeAdd) fastErfGeluTransposedResMaskAvx2Fma<true, 1>(src, res, mask, addOut, z, r0, r1, cols, colStride, c0, c1, c2);
      else fastErfGeluTransposedResMaskAvx2Fma<false, 1>(src, res, mask, addOut, z, r0, r1, cols, colStride, c0, c1, c2);
    } else {
      if (writeAdd) fastErfGeluTransposedResMaskAvx2Fma<true, 2>(src, res, mask, addOut, z, r0, r1, cols, colStride, c0, c1, c2);
      else fastErfGeluTransposedResMaskAvx2Fma<false, 2>(src, res, mask, addOut, z, r0, r1, cols, colStride, c0, c1, c2);
    }
#elif defined(__aarch64__)
    if (!hasResMask) {
      fastErfGeluTransposedPlainNeon(src, z, r0, r1, cols, colStride, c0, c1, c2);
    } else if (maskKind == 0) {
      if (writeAdd) fastErfGeluTransposedResMaskNeon<true, 0>(src, res, mask, addOut, z, r0, r1, cols, colStride, c0, c1, c2);
      else fastErfGeluTransposedResMaskNeon<false, 0>(src, res, mask, addOut, z, r0, r1, cols, colStride, c0, c1, c2);
    } else if (maskKind == 1) {
      if (writeAdd) fastErfGeluTransposedResMaskNeon<true, 1>(src, res, mask, addOut, z, r0, r1, cols, colStride, c0, c1, c2);
      else fastErfGeluTransposedResMaskNeon<false, 1>(src, res, mask, addOut, z, r0, r1, cols, colStride, c0, c1, c2);
    } else {
      if (writeAdd) fastErfGeluTransposedResMaskNeon<true, 2>(src, res, mask, addOut, z, r0, r1, cols, colStride, c0, c1, c2);
      else fastErfGeluTransposedResMaskNeon<false, 2>(src, res, mask, addOut, z, r0, r1, cols, colStride, c0, c1, c2);
    }
#endif
  };
  const LongType totalElems = rows * cols;
  if (rows >= kAlign * 2 && totalElems >= 8192) {
    const bool useDecode = (totalElems <= 32768);
    const int maxT = useDecode ? sd::detail::cpuDecodeSpinPoolMaxThreads() : sd::detail::cpuWideSpinPoolMaxThreads();
    const int nTasks = static_cast<int>(
        std::min<LongType>(maxT, std::min<LongType>(rows / kAlign, std::max<LongType>(1, totalElems / 4096))));
    if (nTasks >= 2) {
      struct TspGeluCtx {
        decltype(runRange)* fn;
        LongType rows;
        int nTasks;
      } ctx{&runRange, rows, nTasks};
      auto taskFn = [](int tid, void* vctx) {
        auto* c = static_cast<TspGeluCtx*>(vctx);
        const LongType r0 =
            (tid == 0) ? 0 : (((static_cast<LongType>(tid) * c->rows) / c->nTasks) & ~(kAlign - 1));
        const LongType r1 =
            (tid + 1 == c->nTasks)
                ? c->rows
                : (((static_cast<LongType>(tid + 1) * c->rows) / c->nTasks) & ~(kAlign - 1));
        if (r0 < r1) (*(c->fn))(r0, r1);
      };
      if (useDecode ? sd::detail::tryRunCpuDecodeSpinTasks(nTasks, taskFn, &ctx)
                    : sd::detail::tryRunCpuWideSpinTasks(nTasks, taskFn, &ctx)) {
        return true;
      }
    }
  }
  runRange(0, rows);
  return true;
}

static void runFastWhereF32(const uint8_t* cond, const float* x, const float* y, float xS, float yS, float* z,
                            LongType len, bool xScalar, bool yScalar) {
  if (len <= 0) return;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2 = __builtin_cpu_supports("avx2");
#endif
  auto runRange = [&](LongType s, LongType e) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2 && (e - s) >= 8) {
      if (!xScalar && !yScalar) fastWhereRangeAvx2<false, false>(cond, x, y, xS, yS, z, s, e);
      else if (xScalar && !yScalar) fastWhereRangeAvx2<true, false>(cond, x, y, xS, yS, z, s, e);
      else if (!xScalar && yScalar) fastWhereRangeAvx2<false, true>(cond, x, y, xS, yS, z, s, e);
      else fastWhereRangeAvx2<true, true>(cond, x, y, xS, yS, z, s, e);
      return;
    }
#elif defined(__aarch64__)
    if ((e - s) >= 8) {
      if (!xScalar && !yScalar) fastWhereRangeNeon<false, false>(cond, x, y, xS, yS, z, s, e);
      else if (xScalar && !yScalar) fastWhereRangeNeon<true, false>(cond, x, y, xS, yS, z, s, e);
      else if (!xScalar && yScalar) fastWhereRangeNeon<false, true>(cond, x, y, xS, yS, z, s, e);
      else fastWhereRangeNeon<true, true>(cond, x, y, xS, yS, z, s, e);
      return;
    }
#endif
    for (LongType i = s; i < e; ++i) {
      z[i] = (cond[i] != 0) ? (xScalar ? xS : x[i]) : (yScalar ? yS : y[i]);
    }
  };
  if (len >= 32768) {
    const int maxT = sd::detail::cpuWideSpinPoolMaxThreads();
    const int nTasks = static_cast<int>(std::min<LongType>(maxT, std::max<LongType>(1, len / 16384)));
    if (nTasks >= 2) {
      struct WhereCtx {
        decltype(runRange)* fn;
        LongType len;
        int nTasks;
      } ctx{&runRange, len, nTasks};
      auto taskFn = [](int tid, void* vctx) {
        auto* c = static_cast<WhereCtx*>(vctx);
        const LongType p0 =
            (tid == 0) ? 0 : (((static_cast<LongType>(tid) * c->len) / c->nTasks) & ~static_cast<LongType>(15));
        const LongType p1 = (tid + 1 == c->nTasks)
                                ? c->len
                                : (((static_cast<LongType>(tid + 1) * c->len) / c->nTasks) & ~static_cast<LongType>(15));
        if (p0 < p1) (*(c->fn))(p0, p1);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nTasks, taskFn, &ctx)) return;
    }
  }
  runRange(0, len);
}

// ============================================================================
// Wave 102 CPU: Vectorized AVX2+FMA / ARM64 NEON elementwise & 2-6 op fused
// fast paths (sin/cos, sin*s, ISTFT exp+sin+sincos+mul+mul, softplus[+add],
// sqrt(a+b^2), frac(x*c), relu/leakyrelu*mask, 2-op binary+binary, INT32/INT64
// binary) — eliminates slow scalar libm / rangeShapeTableBytes JIT overhead.
// ============================================================================

template <typename T, FastBinOp Op>
static void runFastBinaryIntTyped(const T* a, const T* b, T* z, LongType zLen, FastBinMode mode, LongType mid,
                                  LongType inner) {
  auto apply = [](T x, T y) -> T {
    if constexpr (Op == FastBinOp::ADD) return x + y;
    else if constexpr (Op == FastBinOp::SUB) return x - y;
    else return x * y;
  };
  if (mode == FastBinMode::FLAT) {
    for (LongType i = 0; i < zLen; ++i) z[i] = apply(a[i], b[i]);
  } else if (mode == FastBinMode::SCALAR_B) {
    const T s = b[0];
    for (LongType i = 0; i < zLen; ++i) z[i] = apply(a[i], s);
  } else if (mode == FastBinMode::SCALAR_A) {
    const T s = a[0];
    for (LongType i = 0; i < zLen; ++i) z[i] = apply(s, b[i]);
  } else {
    const LongType numRows = zLen / inner;
    for (LongType r = 0; r < numRows; ++r) {
      const LongType off = r * inner;
      if (mode == FastBinMode::ROW_CONST_B) {
        const T s = b[r % mid];
        for (LongType j = 0; j < inner; ++j) z[off + j] = apply(a[off + j], s);
      } else if (mode == FastBinMode::ROW_CONST_A) {
        const T s = a[r % mid];
        for (LongType j = 0; j < inner; ++j) z[off + j] = apply(s, b[off + j]);
      } else if (mode == FastBinMode::LAST_AXIS_B) {
        for (LongType j = 0; j < inner; ++j) z[off + j] = apply(a[off + j], b[j]);
      } else {
        for (LongType j = 0; j < inner; ++j) z[off + j] = apply(a[j], b[off + j]);
      }
    }
  }
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
__attribute__((noinline, target("avx2,fma"))) static void avx2SinCosSlowF32_(
    __m256 x, __m256& outSin, __m256& outCos) {
  alignas(32) float in[8], sBuf[8], cBuf[8];
  _mm256_store_ps(in, x);
  for (int k = 0; k < 8; ++k) {
    sBuf[k] = std::sin(in[k]);
    cBuf[k] = std::cos(in[k]);
  }
  outSin = _mm256_load_ps(sBuf);
  outCos = _mm256_load_ps(cBuf);
}

__attribute__((always_inline, target("avx2,fma"))) static inline void avx2SinCosF32(
    __m256 x, __m256& outSin, __m256& outCos) {
  const __m256 vSignMask = _mm256_set1_ps(-0.0f);
  const __m256 absX = _mm256_andnot_ps(vSignMask, x);
  // dp1 = 1.5703125f = 201/128 (8 mantissa bits), so y * dp1 is bit-exact in FP32 for |y| <= 65535 (|x| <= 102943).
  const __m256 vBad = _mm256_cmp_ps(absX, _mm256_set1_ps(65536.0f), _CMP_NLE_UQ);
  if (__builtin_expect(_mm256_movemask_ps(vBad) != 0, 0)) {
    avx2SinCosSlowF32_(x, outSin, outCos);
    return;
  }
  const __m256 v2OverPi = _mm256_set1_ps(0.636619772367581343075535f);
  const __m256 y = _mm256_round_ps(_mm256_mul_ps(x, v2OverPi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256i q = _mm256_cvtps_epi32(y);
  const __m256 dp1 = _mm256_set1_ps(1.5703125f);
  const __m256 dp2 = _mm256_set1_ps(4.837512969970703125e-4f);
  const __m256 dp3 = _mm256_set1_ps(7.549789948768648e-8f);
  __m256 r = _mm256_fnmadd_ps(y, dp1, x);
  r = _mm256_fnmadd_ps(y, dp2, r);
  r = _mm256_fnmadd_ps(y, dp3, r);
  const __m256 r2 = _mm256_mul_ps(r, r);
  const __m256 sPoly = _mm256_fmadd_ps(
      _mm256_mul_ps(r, r2),
      _mm256_fmadd_ps(r2, _mm256_fmadd_ps(r2, _mm256_set1_ps(-1.9515295891e-4f), _mm256_set1_ps(8.3321608736e-3f)),
                      _mm256_set1_ps(-1.6666654611e-1f)),
      r);
  const __m256 cPoly = _mm256_fmadd_ps(
      _mm256_mul_ps(r2, r2),
      _mm256_fmadd_ps(r2,
                      _mm256_fmadd_ps(r2, _mm256_set1_ps(2.443315711809948e-5f), _mm256_set1_ps(-1.388731625493765e-3f)),
                      _mm256_set1_ps(4.166664568298827e-2f)),
      _mm256_fnmadd_ps(_mm256_set1_ps(0.5f), r2, _mm256_set1_ps(1.0f)));
  const __m256 oddSin = _mm256_castsi256_ps(_mm256_slli_epi32(q, 31));
  const __m256 signSin = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(q, _mm256_set1_epi32(2)), 30));
  outSin = _mm256_xor_ps(_mm256_blendv_ps(sPoly, cPoly, oddSin), signSin);
  const __m256i qCos = _mm256_add_epi32(q, _mm256_set1_epi32(1));
  const __m256 oddCos = _mm256_castsi256_ps(_mm256_slli_epi32(qCos, 31));
  const __m256 signCos = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(qCos, _mm256_set1_epi32(2)), 30));
  outCos = _mm256_xor_ps(_mm256_blendv_ps(sPoly, cPoly, oddCos), signCos);
}

__attribute__((noinline, target("avx2,fma"))) static __m256 avx2ExpSlowF32_(__m256 x) {
  alignas(32) float in[8], out[8];
  _mm256_store_ps(in, x);
  for (int k = 0; k < 8; ++k) out[k] = std::exp(in[k]);
  return _mm256_load_ps(out);
}

__attribute__((always_inline, target("avx2,fma"))) static inline __m256 avx2ExpF32(__m256 x) {
  const __m256 absX = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
  const __m256 vBad = _mm256_cmp_ps(absX, _mm256_set1_ps(87.0f), _CMP_NLE_UQ);
  if (__builtin_expect(_mm256_movemask_ps(vBad) != 0, 0)) {
    return avx2ExpSlowF32_(x);
  }
  const __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f)),
                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fmadd_ps(kf, _mm256_set1_ps(-0.693359375f), x);
  r = _mm256_fmadd_ps(kf, _mm256_set1_ps(0.00021219444005469058f), r);
  __m256 p = _mm256_fmadd_ps(r, _mm256_set1_ps(0.0013888889f), _mm256_set1_ps(0.00833333377f));
  p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.0416666679f));
  p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.1666666716f));
  p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.5f));
  p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f));
  p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f));
  const __m256i ki = _mm256_cvtps_epi32(kf);
  const __m256 scale = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23));
  return _mm256_mul_ps(p, scale);
}

__attribute__((always_inline, target("avx2,fma"))) static inline __m256 avx2SoftplusF32(__m256 x) {
  const __m256 vZero = _mm256_setzero_ps();
  const __m256 vOne = _mm256_set1_ps(1.0f);
  const __m256 vTwo = _mm256_set1_ps(2.0f);
  const __m256 vMinZ = _mm256_set1_ps(-87.3f);
  const __m256 maxX0 = _mm256_max_ps(vZero, x);  // preserves NaN when x is NaN
  const __m256 negAbsX = _mm256_or_ps(x, _mm256_set1_ps(-0.0f));
  const __m256 zClamped = _mm256_max_ps(vMinZ, negAbsX);
  const __m256 kf = _mm256_round_ps(_mm256_mul_ps(zClamped, _mm256_set1_ps(1.4426950408889634f)),
                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fmadd_ps(kf, _mm256_set1_ps(-0.693359375f), zClamped);
  r = _mm256_fmadd_ps(kf, _mm256_set1_ps(0.00021219444005469058f), r);
  __m256 ep = _mm256_fmadd_ps(r, _mm256_set1_ps(0.00833333377f), _mm256_set1_ps(0.0416666679f));
  ep = _mm256_fmadd_ps(r, ep, _mm256_set1_ps(0.1666666716f));
  ep = _mm256_fmadd_ps(r, ep, _mm256_set1_ps(0.5f));
  ep = _mm256_fmadd_ps(r, ep, vOne);
  ep = _mm256_fmadd_ps(r, ep, vOne);
  const __m256 scale =
      _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(127)), 23));
  const __m256 u = _mm256_and_ps(_mm256_mul_ps(ep, scale), _mm256_cmp_ps(negAbsX, vMinZ, _CMP_GT_OQ));
  const __m256 t = _mm256_div_ps(u, _mm256_add_ps(vTwo, u));
  const __m256 t2 = _mm256_mul_ps(t, t);
  __m256 lp = _mm256_fmadd_ps(t2, _mm256_set1_ps(1.0f / 11.0f), _mm256_set1_ps(1.0f / 9.0f));
  lp = _mm256_fmadd_ps(t2, lp, _mm256_set1_ps(1.0f / 7.0f));
  lp = _mm256_fmadd_ps(t2, lp, _mm256_set1_ps(1.0f / 5.0f));
  lp = _mm256_fmadd_ps(t2, lp, _mm256_set1_ps(1.0f / 3.0f));
  lp = _mm256_fmadd_ps(t2, lp, vOne);
  return _mm256_fmadd_ps(_mm256_mul_ps(vTwo, t), lp, maxX0);
}

__attribute__((target("avx2,fma"))) static void fastSinCosUnaryRangeAvx2Fma(const float* x, float* z, LongType n,
                                                                            bool isCos) {
  LongType i = 0;
  for (; i + 16 <= n; i += 16) {
    __m256 s0, c0, s1, c1;
    avx2SinCosF32(_mm256_loadu_ps(x + i), s0, c0);
    avx2SinCosF32(_mm256_loadu_ps(x + i + 8), s1, c1);
    _mm256_storeu_ps(z + i, isCos ? c0 : s0);
    _mm256_storeu_ps(z + i + 8, isCos ? c1 : s1);
  }
  for (; i + 8 <= n; i += 8) {
    __m256 s0, c0;
    avx2SinCosF32(_mm256_loadu_ps(x + i), s0, c0);
    _mm256_storeu_ps(z + i, isCos ? c0 : s0);
  }
  for (; i < n; ++i) z[i] = isCos ? std::cos(x[i]) : std::sin(x[i]);
}

__attribute__((target("avx2,fma"))) static void fastSinMulVecAvx2Fma(const float* x, const float* m, float* z,
                                                                     LongType n) {
  LongType i = 0;
  for (; i + 16 <= n; i += 16) {
    __m256 s0, c0, s1, c1;
    avx2SinCosF32(_mm256_loadu_ps(x + i), s0, c0);
    avx2SinCosF32(_mm256_loadu_ps(x + i + 8), s1, c1);
    _mm256_storeu_ps(z + i, _mm256_mul_ps(s0, _mm256_loadu_ps(m + i)));
    _mm256_storeu_ps(z + i + 8, _mm256_mul_ps(s1, _mm256_loadu_ps(m + i + 8)));
  }
  for (; i + 8 <= n; i += 8) {
    __m256 s0, c0;
    avx2SinCosF32(_mm256_loadu_ps(x + i), s0, c0);
    _mm256_storeu_ps(z + i, _mm256_mul_ps(s0, _mm256_loadu_ps(m + i)));
  }
  for (; i < n; ++i) z[i] = std::sin(x[i]) * m[i];
}

__attribute__((target("avx2,fma"))) static void fastSinMulScalarAvx2Fma(const float* x, float mS, float* z,
                                                                        LongType n) {
  const __m256 vm = _mm256_set1_ps(mS);
  LongType i = 0;
  for (; i + 16 <= n; i += 16) {
    __m256 s0, c0, s1, c1;
    avx2SinCosF32(_mm256_loadu_ps(x + i), s0, c0);
    avx2SinCosF32(_mm256_loadu_ps(x + i + 8), s1, c1);
    _mm256_storeu_ps(z + i, _mm256_mul_ps(s0, vm));
    _mm256_storeu_ps(z + i + 8, _mm256_mul_ps(s1, vm));
  }
  for (; i + 8 <= n; i += 8) {
    __m256 s0, c0;
    avx2SinCosF32(_mm256_loadu_ps(x + i), s0, c0);
    _mm256_storeu_ps(z + i, _mm256_mul_ps(s0, vm));
  }
  for (; i < n; ++i) z[i] = std::sin(x[i]) * mS;
}

__attribute__((target("avx2,fma"))) static void fastIstftPolarRangeAvx2Fma(const float* x0, const float* x1, float* re,
                                                                           float* im, LongType n) {
  LongType i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 mag = avx2ExpF32(_mm256_loadu_ps(x0 + i));
    __m256 phase, unusedCos;
    avx2SinCosF32(_mm256_loadu_ps(x1 + i), phase, unusedCos);
    __m256 sinP, cosP;
    avx2SinCosF32(phase, sinP, cosP);
    _mm256_storeu_ps(re + i, _mm256_mul_ps(mag, cosP));
    _mm256_storeu_ps(im + i, _mm256_mul_ps(mag, sinP));
  }
  for (; i < n; ++i) {
    const float mag = std::exp(x0[i]);
    const float phase = std::sin(x1[i]);
    re[i] = mag * std::cos(phase);
    im[i] = mag * std::sin(phase);
  }
}

__attribute__((target("avx2,fma"))) static void fastHypotSqRangeAvx2Fma(const float* a, const float* b, float* z,
                                                                        LongType n) {
  LongType i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m256 b0 = _mm256_loadu_ps(b + i);
    const __m256 b1 = _mm256_loadu_ps(b + i + 8);
    _mm256_storeu_ps(z + i, _mm256_sqrt_ps(_mm256_fmadd_ps(b0, b0, _mm256_loadu_ps(a + i))));
    _mm256_storeu_ps(z + i + 8, _mm256_sqrt_ps(_mm256_fmadd_ps(b1, b1, _mm256_loadu_ps(a + i + 8))));
  }
  for (; i + 8 <= n; i += 8) {
    const __m256 b0 = _mm256_loadu_ps(b + i);
    _mm256_storeu_ps(z + i, _mm256_sqrt_ps(_mm256_fmadd_ps(b0, b0, _mm256_loadu_ps(a + i))));
  }
  for (; i < n; ++i) z[i] = std::sqrt(a[i] + b[i] * b[i]);
}

__attribute__((target("avx2"))) static void fastMulFracVecAvx2(const float* x, const float* c, float* z, LongType n,
                                                               bool isDiv) {
  LongType i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m256 v0 = isDiv ? _mm256_div_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(c + i))
                            : _mm256_mul_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(c + i));
    const __m256 v1 = isDiv ? _mm256_div_ps(_mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(c + i + 8))
                            : _mm256_mul_ps(_mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(c + i + 8));
    _mm256_storeu_ps(z + i, _mm256_sub_ps(v0, _mm256_floor_ps(v0)));
    _mm256_storeu_ps(z + i + 8, _mm256_sub_ps(v1, _mm256_floor_ps(v1)));
  }
  for (; i + 8 <= n; i += 8) {
    const __m256 v0 = isDiv ? _mm256_div_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(c + i))
                            : _mm256_mul_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(c + i));
    _mm256_storeu_ps(z + i, _mm256_sub_ps(v0, _mm256_floor_ps(v0)));
  }
  for (; i < n; ++i) {
    const float v = isDiv ? (x[i] / c[i]) : (x[i] * c[i]);
    z[i] = v - std::floor(v);
  }
}

__attribute__((target("avx2"))) static void fastMulFracOuter9Avx2(
    const float* __restrict rowVec, const float* __restrict colVec, float* __restrict zPtr,
    LongType r0, LongType r1, LongType rMid) {
  const __m256 vc = _mm256_loadu_ps(colVec);
  const float c8 = colVec[8];
  for (LongType r = r0; r < r1; ++r) {
    const float rv = rowVec[r % rMid];
    const __m256 vr = _mm256_set1_ps(rv);
    const __m256 v = _mm256_mul_ps(vr, vc);
    float* zp = zPtr + r * 9;
    _mm256_storeu_ps(zp, _mm256_sub_ps(v, _mm256_floor_ps(v)));
    const float v8 = rv * c8;
    zp[8] = v8 - std::floor(v8);
  }
}

__attribute__((target("avx2"))) static void fastMulFracScalarAvx2(const float* x, float cS, float* z, LongType n,
                                                                  bool isDiv) {
  const __m256 vc = _mm256_set1_ps(cS);
  LongType i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m256 v0 = isDiv ? _mm256_div_ps(_mm256_loadu_ps(x + i), vc) : _mm256_mul_ps(_mm256_loadu_ps(x + i), vc);
    const __m256 v1 =
        isDiv ? _mm256_div_ps(_mm256_loadu_ps(x + i + 8), vc) : _mm256_mul_ps(_mm256_loadu_ps(x + i + 8), vc);
    _mm256_storeu_ps(z + i, _mm256_sub_ps(v0, _mm256_floor_ps(v0)));
    _mm256_storeu_ps(z + i + 8, _mm256_sub_ps(v1, _mm256_floor_ps(v1)));
  }
  for (; i + 8 <= n; i += 8) {
    const __m256 v0 = isDiv ? _mm256_div_ps(_mm256_loadu_ps(x + i), vc) : _mm256_mul_ps(_mm256_loadu_ps(x + i), vc);
    _mm256_storeu_ps(z + i, _mm256_sub_ps(v0, _mm256_floor_ps(v0)));
  }
  for (; i < n; ++i) {
    const float v = isDiv ? (x[i] / cS) : (x[i] * cS);
    z[i] = v - std::floor(v);
  }
}

__attribute__((target("avx2,fma"))) static void fastSoftplusRangeAvx2Fma(const float* x, const float* c, float cS,
                                                                         float* z, LongType n, int addKind) {
  const __m256 vc = _mm256_set1_ps(cS);
  LongType i = 0;
  for (; i + 16 <= n; i += 16) {
    __m256 y0 = avx2SoftplusF32(_mm256_loadu_ps(x + i));
    __m256 y1 = avx2SoftplusF32(_mm256_loadu_ps(x + i + 8));
    if (addKind == 1) {
      y0 = _mm256_add_ps(y0, vc);
      y1 = _mm256_add_ps(y1, vc);
    } else if (addKind == 2) {
      y0 = _mm256_add_ps(y0, _mm256_loadu_ps(c + i));
      y1 = _mm256_add_ps(y1, _mm256_loadu_ps(c + i + 8));
    }
    _mm256_storeu_ps(z + i, y0);
    _mm256_storeu_ps(z + i + 8, y1);
  }
  for (; i + 8 <= n; i += 8) {
    __m256 y0 = avx2SoftplusF32(_mm256_loadu_ps(x + i));
    if (addKind == 1) y0 = _mm256_add_ps(y0, vc);
    else if (addKind == 2) y0 = _mm256_add_ps(y0, _mm256_loadu_ps(c + i));
    _mm256_storeu_ps(z + i, y0);
  }
  for (; i < n; ++i) {
    const float xv = x[i];
    const float sp = (xv > 0.0f ? xv : 0.0f) + std::log1p(std::exp(-std::fabs(xv)));
    z[i] = (addKind == 1) ? (sp + cS) : ((addKind == 2) ? (sp + c[i]) : sp);
  }
}

__attribute__((target("avx2"))) static void fastReluMulRangeAvx2(const float* x, const float* m, float mS, float* z,
                                                                 LongType n, bool isRelu, float alpha,
                                                                 bool scalarMask) {
  const __m256 vZero = _mm256_setzero_ps();
  const __m256 vA = _mm256_set1_ps(alpha);
  const __m256 vMS = _mm256_set1_ps(mS);
  LongType i = 0;
  if (isRelu) {
    for (; i + 16 <= n; i += 16) {
      const __m256 r0 = _mm256_max_ps(_mm256_loadu_ps(x + i), vZero);
      const __m256 r1 = _mm256_max_ps(_mm256_loadu_ps(x + i + 8), vZero);
      const __m256 m0 = scalarMask ? vMS : _mm256_loadu_ps(m + i);
      const __m256 m1 = scalarMask ? vMS : _mm256_loadu_ps(m + i + 8);
      _mm256_storeu_ps(z + i, _mm256_mul_ps(r0, m0));
      _mm256_storeu_ps(z + i + 8, _mm256_mul_ps(r1, m1));
    }
    for (; i + 8 <= n; i += 8) {
      const __m256 r0 = _mm256_max_ps(_mm256_loadu_ps(x + i), vZero);
      _mm256_storeu_ps(z + i, _mm256_mul_ps(r0, scalarMask ? vMS : _mm256_loadu_ps(m + i)));
    }
    for (; i < n; ++i) z[i] = (x[i] > 0.0f ? x[i] : 0.0f) * (scalarMask ? mS : m[i]);
  } else {
    for (; i + 16 <= n; i += 16) {
      const __m256 x0 = _mm256_loadu_ps(x + i);
      const __m256 x1 = _mm256_loadu_ps(x + i + 8);
      const __m256 r0 = _mm256_blendv_ps(x0, _mm256_mul_ps(x0, vA), _mm256_cmp_ps(x0, vZero, _CMP_LT_OQ));
      const __m256 r1 = _mm256_blendv_ps(x1, _mm256_mul_ps(x1, vA), _mm256_cmp_ps(x1, vZero, _CMP_LT_OQ));
      const __m256 m0 = scalarMask ? vMS : _mm256_loadu_ps(m + i);
      const __m256 m1 = scalarMask ? vMS : _mm256_loadu_ps(m + i + 8);
      _mm256_storeu_ps(z + i, _mm256_mul_ps(r0, m0));
      _mm256_storeu_ps(z + i + 8, _mm256_mul_ps(r1, m1));
    }
    for (; i + 8 <= n; i += 8) {
      const __m256 x0 = _mm256_loadu_ps(x + i);
      const __m256 r0 = _mm256_blendv_ps(x0, _mm256_mul_ps(x0, vA), _mm256_cmp_ps(x0, vZero, _CMP_LT_OQ));
      _mm256_storeu_ps(z + i, _mm256_mul_ps(r0, scalarMask ? vMS : _mm256_loadu_ps(m + i)));
    }
    for (; i < n; ++i) z[i] = (x[i] < 0.0f ? (x[i] * alpha) : x[i]) * (scalarMask ? mS : m[i]);
  }
}

__attribute__((always_inline, target("avx2,fma"))) static inline __m256 avx2ApplyBinF32(
    __m256 x, __m256 y, FastBinOp op, bool yOnRight) {
  if (op == FastBinOp::ADD) return _mm256_add_ps(x, y);
  if (op == FastBinOp::MUL) return _mm256_mul_ps(x, y);
  if (op == FastBinOp::SUB) return yOnRight ? _mm256_sub_ps(x, y) : _mm256_sub_ps(y, x);
  return yOnRight ? _mm256_div_ps(x, y) : _mm256_div_ps(y, x);
}

__attribute__((always_inline, target("avx2,fma"))) static inline __m256 avx2ApplyBin2F32(
    __m256 a, __m256 b, __m256 c, FastBinOp op0, FastBinOp op1, bool bRight, bool cRight) {
  if (op0 == FastBinOp::MUL) {
    if (op1 == FastBinOp::ADD) return _mm256_fmadd_ps(a, b, c);
    if (op1 == FastBinOp::SUB) return cRight ? _mm256_fmsub_ps(a, b, c) : _mm256_fnmadd_ps(a, b, c);
  }
  const __m256 t = avx2ApplyBinF32(a, b, op0, bRight);
  return avx2ApplyBinF32(t, c, op1, cRight);
}

__attribute__((target("avx2,fma"))) static void fastBinBinRangeAvx2Fma(
    const float* a, const float* b, float bS, bool bScalar, const float* c, float cS, bool cScalar, float* z,
    LongType n, FastBinOp op0, FastBinOp op1, bool bRight, bool cRight) {
  const __m256 vbS = _mm256_set1_ps(bS);
  const __m256 vcS = _mm256_set1_ps(cS);
  LongType i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m256 a0 = _mm256_loadu_ps(a + i);
    const __m256 a1 = _mm256_loadu_ps(a + i + 8);
    const __m256 b0 = bScalar ? vbS : _mm256_loadu_ps(b + i);
    const __m256 b1 = bScalar ? vbS : _mm256_loadu_ps(b + i + 8);
    const __m256 c0 = cScalar ? vcS : _mm256_loadu_ps(c + i);
    const __m256 c1 = cScalar ? vcS : _mm256_loadu_ps(c + i + 8);
    _mm256_storeu_ps(z + i, avx2ApplyBin2F32(a0, b0, c0, op0, op1, bRight, cRight));
    _mm256_storeu_ps(z + i + 8, avx2ApplyBin2F32(a1, b1, c1, op0, op1, bRight, cRight));
  }
  for (; i + 8 <= n; i += 8) {
    const __m256 a0 = _mm256_loadu_ps(a + i);
    const __m256 b0 = bScalar ? vbS : _mm256_loadu_ps(b + i);
    const __m256 c0 = cScalar ? vcS : _mm256_loadu_ps(c + i);
    _mm256_storeu_ps(z + i, avx2ApplyBin2F32(a0, b0, c0, op0, op1, bRight, cRight));
  }
  for (; i < n; ++i) {
    const float bv = bScalar ? bS : b[i];
    const float cv = cScalar ? cS : c[i];
    float t = 0.0f;
    if (op0 == FastBinOp::ADD) t = a[i] + bv;
    else if (op0 == FastBinOp::MUL) t = a[i] * bv;
    else if (op0 == FastBinOp::SUB) t = bRight ? (a[i] - bv) : (bv - a[i]);
    else t = bRight ? (a[i] / bv) : (bv / a[i]);
    if (op1 == FastBinOp::ADD) z[i] = t + cv;
    else if (op1 == FastBinOp::MUL) z[i] = t * cv;
    else if (op1 == FastBinOp::SUB) z[i] = cRight ? (t - cv) : (cv - t);
    else z[i] = cRight ? (t / cv) : (cv / t);
  }
}
#elif defined(__aarch64__)
__attribute__((noinline)) static void neonSinCosSlowF32_(float32x4_t x, float32x4_t& outSin, float32x4_t& outCos) {
  alignas(16) float in[4], sBuf[4], cBuf[4];
  vst1q_f32(in, x);
  for (int k = 0; k < 4; ++k) {
    sBuf[k] = std::sin(in[k]);
    cBuf[k] = std::cos(in[k]);
  }
  outSin = vld1q_f32(sBuf);
  outCos = vld1q_f32(cBuf);
}

static inline void neonSinCosF32(float32x4_t x, float32x4_t& outSin, float32x4_t& outCos) {
  const float32x4_t absX = vabsq_f32(x);
  // dp1 = 1.5703125f = 201/128 (8 mantissa bits), so y * dp1 is bit-exact in FP32 for |y| <= 65535 (|x| <= 102943).
  const uint32x4_t vBad = vorrq_u32(vcgtq_f32(absX, vdupq_n_f32(65536.0f)), vmvnq_u32(vceqq_f32(x, x)));
  if (__builtin_expect(vmaxvq_u32(vBad) != 0, 0)) {
    neonSinCosSlowF32_(x, outSin, outCos);
    return;
  }
  const int32x4_t q = vcvtnq_s32_f32(vmulq_f32(x, vdupq_n_f32(0.636619772367581343075535f)));
  const float32x4_t y = vcvtq_f32_s32(q);
  float32x4_t r = vfmsq_f32(x, y, vdupq_n_f32(1.5703125f));
  r = vfmsq_f32(r, y, vdupq_n_f32(4.837512969970703125e-4f));
  r = vfmsq_f32(r, y, vdupq_n_f32(7.549789948768648e-8f));
  const float32x4_t r2 = vmulq_f32(r, r);
  const float32x4_t sPoly = vfmaq_f32(
      r, vmulq_f32(r, r2),
      vfmaq_f32(vdupq_n_f32(-1.6666654611e-1f), r2,
                vfmaq_f32(vdupq_n_f32(8.3321608736e-3f), r2, vdupq_n_f32(-1.9515295891e-4f))));
  const float32x4_t cPoly = vfmaq_f32(
      vfmsq_f32(vdupq_n_f32(1.0f), vdupq_n_f32(0.5f), r2), vmulq_f32(r2, r2),
      vfmaq_f32(vdupq_n_f32(4.166664568298827e-2f), r2,
                vfmaq_f32(vdupq_n_f32(-1.388731625493765e-3f), r2, vdupq_n_f32(2.443315711809948e-5f))));
  const uint32x4_t uOne = vdupq_n_u32(1u);
  const uint32x4_t uTwo = vdupq_n_u32(2u);
  const uint32x4_t qu = vreinterpretq_u32_s32(q);
  const float32x4_t selSin = vbslq_f32(vtstq_u32(qu, uOne), cPoly, sPoly);
  const uint32x4_t signSin = vshlq_n_u32(vandq_u32(qu, uTwo), 30);
  outSin = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(selSin), signSin));
  const uint32x4_t qCos = vaddq_u32(qu, uOne);
  const float32x4_t selCos = vbslq_f32(vtstq_u32(qCos, uOne), cPoly, sPoly);
  const uint32x4_t signCos = vshlq_n_u32(vandq_u32(qCos, uTwo), 30);
  outCos = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(selCos), signCos));
}

__attribute__((noinline)) static float32x4_t neonExpSlowF32_(float32x4_t x) {
  alignas(16) float in[4], out[4];
  vst1q_f32(in, x);
  for (int k = 0; k < 4; ++k) out[k] = std::exp(in[k]);
  return vld1q_f32(out);
}

static inline float32x4_t neonExpF32(float32x4_t x) {
  const uint32x4_t vBad = vorrq_u32(vcgtq_f32(vabsq_f32(x), vdupq_n_f32(87.0f)), vmvnq_u32(vceqq_f32(x, x)));
  if (__builtin_expect(vmaxvq_u32(vBad) != 0, 0)) return neonExpSlowF32_(x);
  const float32x4_t kf = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.4426950408889634f)));
  float32x4_t r = vfmaq_f32(x, kf, vdupq_n_f32(-0.693359375f));
  r = vfmaq_f32(r, kf, vdupq_n_f32(0.00021219444005469058f));
  float32x4_t p = vfmaq_f32(vdupq_n_f32(0.00833333377f), r, vdupq_n_f32(0.0013888889f));
  p = vfmaq_f32(vdupq_n_f32(0.0416666679f), r, p);
  p = vfmaq_f32(vdupq_n_f32(0.1666666716f), r, p);
  p = vfmaq_f32(vdupq_n_f32(0.5f), r, p);
  p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
  p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
  const int32x4_t ki = vcvtq_s32_f32(kf);
  const float32x4_t scale = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23));
  return vmulq_f32(p, scale);
}

static inline float32x4_t neonSoftplusF32(float32x4_t x) {
  const float32x4_t vZero = vdupq_n_f32(0.0f);
  const float32x4_t vOne = vdupq_n_f32(1.0f);
  const float32x4_t vTwo = vdupq_n_f32(2.0f);
  const float32x4_t vMinZ = vdupq_n_f32(-87.3f);
  const float32x4_t maxX0 = vmaxq_f32(x, vZero);
  const float32x4_t negAbsX = vnegq_f32(vabsq_f32(x));
  const float32x4_t zClamped = vmaxq_f32(negAbsX, vMinZ);
  const float32x4_t kf = vrndnq_f32(vmulq_f32(zClamped, vdupq_n_f32(1.4426950408889634f)));
  float32x4_t r = vfmaq_f32(zClamped, kf, vdupq_n_f32(-0.693359375f));
  r = vfmaq_f32(r, kf, vdupq_n_f32(0.00021219444005469058f));
  float32x4_t ep = vfmaq_f32(vdupq_n_f32(0.0416666679f), r, vdupq_n_f32(0.00833333377f));
  ep = vfmaq_f32(vdupq_n_f32(0.1666666716f), r, ep);
  ep = vfmaq_f32(vdupq_n_f32(0.5f), r, ep);
  ep = vfmaq_f32(vOne, r, ep);
  ep = vfmaq_f32(vOne, r, ep);
  const float32x4_t scale = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(kf), vdupq_n_s32(127)), 23));
  const float32x4_t u = vreinterpretq_f32_u32(
      vandq_u32(vreinterpretq_u32_f32(vmulq_f32(ep, scale)), vcgtq_f32(negAbsX, vMinZ)));
  const float32x4_t t = vdivq_f32(u, vaddq_f32(vTwo, u));
  const float32x4_t t2 = vmulq_f32(t, t);
  float32x4_t lp = vfmaq_f32(vdupq_n_f32(1.0f / 9.0f), t2, vdupq_n_f32(1.0f / 11.0f));
  lp = vfmaq_f32(vdupq_n_f32(1.0f / 7.0f), t2, lp);
  lp = vfmaq_f32(vdupq_n_f32(1.0f / 5.0f), t2, lp);
  lp = vfmaq_f32(vdupq_n_f32(1.0f / 3.0f), t2, lp);
  lp = vfmaq_f32(vOne, t2, lp);
  return vfmaq_f32(maxX0, vmulq_f32(vTwo, t), lp);
}

static void fastSinCosUnaryRangeNeon(const float* x, float* z, LongType n, bool isCos) {
  LongType i = 0;
  for (; i + 8 <= n; i += 8) {
    float32x4_t s0, c0, s1, c1;
    neonSinCosF32(vld1q_f32(x + i), s0, c0);
    neonSinCosF32(vld1q_f32(x + i + 4), s1, c1);
    vst1q_f32(z + i, isCos ? c0 : s0);
    vst1q_f32(z + i + 4, isCos ? c1 : s1);
  }
  for (; i + 4 <= n; i += 4) {
    float32x4_t s0, c0;
    neonSinCosF32(vld1q_f32(x + i), s0, c0);
    vst1q_f32(z + i, isCos ? c0 : s0);
  }
  for (; i < n; ++i) z[i] = isCos ? std::cos(x[i]) : std::sin(x[i]);
}

static void fastSinMulVecNeon(const float* x, const float* m, float* z, LongType n) {
  LongType i = 0;
  for (; i + 8 <= n; i += 8) {
    float32x4_t s0, c0, s1, c1;
    neonSinCosF32(vld1q_f32(x + i), s0, c0);
    neonSinCosF32(vld1q_f32(x + i + 4), s1, c1);
    vst1q_f32(z + i, vmulq_f32(s0, vld1q_f32(m + i)));
    vst1q_f32(z + i + 4, vmulq_f32(s1, vld1q_f32(m + i + 4)));
  }
  for (; i + 4 <= n; i += 4) {
    float32x4_t s0, c0;
    neonSinCosF32(vld1q_f32(x + i), s0, c0);
    vst1q_f32(z + i, vmulq_f32(s0, vld1q_f32(m + i)));
  }
  for (; i < n; ++i) z[i] = std::sin(x[i]) * m[i];
}

static void fastSinMulScalarNeon(const float* x, float mS, float* z, LongType n) {
  const float32x4_t vm = vdupq_n_f32(mS);
  LongType i = 0;
  for (; i + 8 <= n; i += 8) {
    float32x4_t s0, c0, s1, c1;
    neonSinCosF32(vld1q_f32(x + i), s0, c0);
    neonSinCosF32(vld1q_f32(x + i + 4), s1, c1);
    vst1q_f32(z + i, vmulq_f32(s0, vm));
    vst1q_f32(z + i + 4, vmulq_f32(s1, vm));
  }
  for (; i + 4 <= n; i += 4) {
    float32x4_t s0, c0;
    neonSinCosF32(vld1q_f32(x + i), s0, c0);
    vst1q_f32(z + i, vmulq_f32(s0, vm));
  }
  for (; i < n; ++i) z[i] = std::sin(x[i]) * mS;
}

static void fastIstftPolarRangeNeon(const float* x0, const float* x1, float* re, float* im, LongType n) {
  LongType i = 0;
  for (; i + 4 <= n; i += 4) {
    const float32x4_t mag = neonExpF32(vld1q_f32(x0 + i));
    float32x4_t phase, unusedCos;
    neonSinCosF32(vld1q_f32(x1 + i), phase, unusedCos);
    float32x4_t sinP, cosP;
    neonSinCosF32(phase, sinP, cosP);
    vst1q_f32(re + i, vmulq_f32(mag, cosP));
    vst1q_f32(im + i, vmulq_f32(mag, sinP));
  }
  for (; i < n; ++i) {
    const float mag = std::exp(x0[i]);
    const float phase = std::sin(x1[i]);
    re[i] = mag * std::cos(phase);
    im[i] = mag * std::sin(phase);
  }
}

static void fastHypotSqRangeNeon(const float* a, const float* b, float* z, LongType n) {
  LongType i = 0;
  for (; i + 8 <= n; i += 8) {
    const float32x4_t b0 = vld1q_f32(b + i);
    const float32x4_t b1 = vld1q_f32(b + i + 4);
    vst1q_f32(z + i, vsqrtq_f32(vfmaq_f32(vld1q_f32(a + i), b0, b0)));
    vst1q_f32(z + i + 4, vsqrtq_f32(vfmaq_f32(vld1q_f32(a + i + 4), b1, b1)));
  }
  for (; i + 4 <= n; i += 4) {
    const float32x4_t b0 = vld1q_f32(b + i);
    vst1q_f32(z + i, vsqrtq_f32(vfmaq_f32(vld1q_f32(a + i), b0, b0)));
  }
  for (; i < n; ++i) z[i] = std::sqrt(a[i] + b[i] * b[i]);
}

static void fastMulFracVecNeon(const float* x, const float* c, float* z, LongType n, bool isDiv) {
  LongType i = 0;
  for (; i + 8 <= n; i += 8) {
    const float32x4_t v0 =
        isDiv ? vdivq_f32(vld1q_f32(x + i), vld1q_f32(c + i)) : vmulq_f32(vld1q_f32(x + i), vld1q_f32(c + i));
    const float32x4_t v1 = isDiv ? vdivq_f32(vld1q_f32(x + i + 4), vld1q_f32(c + i + 4))
                                 : vmulq_f32(vld1q_f32(x + i + 4), vld1q_f32(c + i + 4));
    vst1q_f32(z + i, vsubq_f32(v0, vrndmq_f32(v0)));
    vst1q_f32(z + i + 4, vsubq_f32(v1, vrndmq_f32(v1)));
  }
  for (; i + 4 <= n; i += 4) {
    const float32x4_t v0 =
        isDiv ? vdivq_f32(vld1q_f32(x + i), vld1q_f32(c + i)) : vmulq_f32(vld1q_f32(x + i), vld1q_f32(c + i));
    vst1q_f32(z + i, vsubq_f32(v0, vrndmq_f32(v0)));
  }
  for (; i < n; ++i) {
    const float v = isDiv ? (x[i] / c[i]) : (x[i] * c[i]);
    z[i] = v - std::floor(v);
  }
}

static void fastMulFracOuter9Neon(
    const float* __restrict rowVec, const float* __restrict colVec, float* __restrict zPtr,
    LongType r0, LongType r1, LongType rMid) {
  const float32x4_t vc0 = vld1q_f32(colVec);
  const float32x4_t vc1 = vld1q_f32(colVec + 4);
  const float c8 = colVec[8];
  for (LongType r = r0; r < r1; ++r) {
    const float rv = rowVec[r % rMid];
    const float32x4_t vr = vdupq_n_f32(rv);
    const float32x4_t v0 = vmulq_f32(vr, vc0);
    const float32x4_t v1 = vmulq_f32(vr, vc1);
    float* zp = zPtr + r * 9;
    vst1q_f32(zp, vsubq_f32(v0, vrndmq_f32(v0)));
    vst1q_f32(zp + 4, vsubq_f32(v1, vrndmq_f32(v1)));
    const float v8 = rv * c8;
    zp[8] = v8 - std::floor(v8);
  }
}

static void fastMulFracScalarNeon(const float* x, float cS, float* z, LongType n, bool isDiv) {
  const float32x4_t vc = vdupq_n_f32(cS);
  LongType i = 0;
  for (; i + 8 <= n; i += 8) {
    const float32x4_t v0 = isDiv ? vdivq_f32(vld1q_f32(x + i), vc) : vmulq_f32(vld1q_f32(x + i), vc);
    const float32x4_t v1 = isDiv ? vdivq_f32(vld1q_f32(x + i + 4), vc) : vmulq_f32(vld1q_f32(x + i + 4), vc);
    vst1q_f32(z + i, vsubq_f32(v0, vrndmq_f32(v0)));
    vst1q_f32(z + i + 4, vsubq_f32(v1, vrndmq_f32(v1)));
  }
  for (; i + 4 <= n; i += 4) {
    const float32x4_t v0 = isDiv ? vdivq_f32(vld1q_f32(x + i), vc) : vmulq_f32(vld1q_f32(x + i), vc);
    vst1q_f32(z + i, vsubq_f32(v0, vrndmq_f32(v0)));
  }
  for (; i < n; ++i) {
    const float v = isDiv ? (x[i] / cS) : (x[i] * cS);
    z[i] = v - std::floor(v);
  }
}

static void fastSoftplusRangeNeon(const float* x, const float* c, float cS, float* z, LongType n, int addKind) {
  const float32x4_t vc = vdupq_n_f32(cS);
  LongType i = 0;
  for (; i + 8 <= n; i += 8) {
    float32x4_t y0 = neonSoftplusF32(vld1q_f32(x + i));
    float32x4_t y1 = neonSoftplusF32(vld1q_f32(x + i + 4));
    if (addKind == 1) {
      y0 = vaddq_f32(y0, vc);
      y1 = vaddq_f32(y1, vc);
    } else if (addKind == 2) {
      y0 = vaddq_f32(y0, vld1q_f32(c + i));
      y1 = vaddq_f32(y1, vld1q_f32(c + i + 4));
    }
    vst1q_f32(z + i, y0);
    vst1q_f32(z + i + 4, y1);
  }
  for (; i + 4 <= n; i += 4) {
    float32x4_t y0 = neonSoftplusF32(vld1q_f32(x + i));
    if (addKind == 1) y0 = vaddq_f32(y0, vc);
    else if (addKind == 2) y0 = vaddq_f32(y0, vld1q_f32(c + i));
    vst1q_f32(z + i, y0);
  }
  for (; i < n; ++i) {
    const float xv = x[i];
    const float sp = (xv > 0.0f ? xv : 0.0f) + std::log1p(std::exp(-std::fabs(xv)));
    z[i] = (addKind == 1) ? (sp + cS) : ((addKind == 2) ? (sp + c[i]) : sp);
  }
}

static void fastReluMulRangeNeon(const float* x, const float* m, float mS, float* z, LongType n, bool isRelu,
                                 float alpha, bool scalarMask) {
  const float32x4_t vZero = vdupq_n_f32(0.0f);
  const float32x4_t vA = vdupq_n_f32(alpha);
  const float32x4_t vMS = vdupq_n_f32(mS);
  LongType i = 0;
  if (isRelu) {
    for (; i + 8 <= n; i += 8) {
      const float32x4_t r0 = vmaxq_f32(vld1q_f32(x + i), vZero);
      const float32x4_t r1 = vmaxq_f32(vld1q_f32(x + i + 4), vZero);
      vst1q_f32(z + i, vmulq_f32(r0, scalarMask ? vMS : vld1q_f32(m + i)));
      vst1q_f32(z + i + 4, vmulq_f32(r1, scalarMask ? vMS : vld1q_f32(m + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
      vst1q_f32(z + i, vmulq_f32(vmaxq_f32(vld1q_f32(x + i), vZero), scalarMask ? vMS : vld1q_f32(m + i)));
    }
    for (; i < n; ++i) z[i] = (x[i] > 0.0f ? x[i] : 0.0f) * (scalarMask ? mS : m[i]);
  } else {
    for (; i + 8 <= n; i += 8) {
      const float32x4_t x0 = vld1q_f32(x + i);
      const float32x4_t x1 = vld1q_f32(x + i + 4);
      const float32x4_t r0 = vbslq_f32(vcgeq_f32(x0, vZero), x0, vmulq_f32(x0, vA));
      const float32x4_t r1 = vbslq_f32(vcgeq_f32(x1, vZero), x1, vmulq_f32(x1, vA));
      vst1q_f32(z + i, vmulq_f32(r0, scalarMask ? vMS : vld1q_f32(m + i)));
      vst1q_f32(z + i + 4, vmulq_f32(r1, scalarMask ? vMS : vld1q_f32(m + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
      const float32x4_t x0 = vld1q_f32(x + i);
      const float32x4_t r0 = vbslq_f32(vcgeq_f32(x0, vZero), x0, vmulq_f32(x0, vA));
      vst1q_f32(z + i, vmulq_f32(r0, scalarMask ? vMS : vld1q_f32(m + i)));
    }
    for (; i < n; ++i) z[i] = (x[i] < 0.0f ? (x[i] * alpha) : x[i]) * (scalarMask ? mS : m[i]);
  }
}

static inline float32x4_t neonApplyBinF32(float32x4_t x, float32x4_t y, FastBinOp op, bool yOnRight) {
  if (op == FastBinOp::ADD) return vaddq_f32(x, y);
  if (op == FastBinOp::MUL) return vmulq_f32(x, y);
  if (op == FastBinOp::SUB) return yOnRight ? vsubq_f32(x, y) : vsubq_f32(y, x);
  return yOnRight ? vdivq_f32(x, y) : vdivq_f32(y, x);
}

static inline float32x4_t neonApplyBin2F32(float32x4_t a, float32x4_t b, float32x4_t c, FastBinOp op0, FastBinOp op1,
                                           bool bRight, bool cRight) {
  if (op0 == FastBinOp::MUL) {
    if (op1 == FastBinOp::ADD) return vfmaq_f32(c, a, b);
    if (op1 == FastBinOp::SUB) return cRight ? vsubq_f32(vmulq_f32(a, b), c) : vfmsq_f32(c, a, b);
  }
  const float32x4_t t = neonApplyBinF32(a, b, op0, bRight);
  return neonApplyBinF32(t, c, op1, cRight);
}

static void fastBinBinRangeNeon(const float* a, const float* b, float bS, bool bScalar, const float* c, float cS,
                                bool cScalar, float* z, LongType n, FastBinOp op0, FastBinOp op1, bool bRight,
                                bool cRight) {
  const float32x4_t vbS = vdupq_n_f32(bS);
  const float32x4_t vcS = vdupq_n_f32(cS);
  LongType i = 0;
  for (; i + 8 <= n; i += 8) {
    const float32x4_t a0 = vld1q_f32(a + i);
    const float32x4_t a1 = vld1q_f32(a + i + 4);
    const float32x4_t b0 = bScalar ? vbS : vld1q_f32(b + i);
    const float32x4_t b1 = bScalar ? vbS : vld1q_f32(b + i + 4);
    const float32x4_t c0 = cScalar ? vcS : vld1q_f32(c + i);
    const float32x4_t c1 = cScalar ? vcS : vld1q_f32(c + i + 4);
    vst1q_f32(z + i, neonApplyBin2F32(a0, b0, c0, op0, op1, bRight, cRight));
    vst1q_f32(z + i + 4, neonApplyBin2F32(a1, b1, c1, op0, op1, bRight, cRight));
  }
  for (; i + 4 <= n; i += 4) {
    vst1q_f32(z + i,
              neonApplyBin2F32(vld1q_f32(a + i), bScalar ? vbS : vld1q_f32(b + i), cScalar ? vcS : vld1q_f32(c + i),
                               op0, op1, bRight, cRight));
  }
  for (; i < n; ++i) {
    const float bv = bScalar ? bS : b[i];
    const float cv = cScalar ? cS : c[i];
    float t = 0.0f;
    if (op0 == FastBinOp::ADD) t = a[i] + bv;
    else if (op0 == FastBinOp::MUL) t = a[i] * bv;
    else if (op0 == FastBinOp::SUB) t = bRight ? (a[i] - bv) : (bv - a[i]);
    else t = bRight ? (a[i] / bv) : (bv / a[i]);
    if (op1 == FastBinOp::ADD) z[i] = t + cv;
    else if (op1 == FastBinOp::MUL) z[i] = t * cv;
    else if (op1 == FastBinOp::SUB) z[i] = cRight ? (t - cv) : (cv - t);
    else z[i] = cRight ? (t / cv) : (cv / t);
  }
}
#endif

template <typename Fn>
static void runFastFlatParallel(LongType totalLen, LongType minParallel, LongType chunkSize, Fn&& fn) {
  if (totalLen >= minParallel) {
    const int maxT = sd::detail::cpuWideSpinPoolMaxThreads();
    const int nTasks = static_cast<int>(std::min<LongType>(maxT, std::max<LongType>(1, totalLen / chunkSize)));
    if (nTasks >= 2) {
      struct Ctx {
        Fn* fn;
        LongType totalLen;
        int nTasks;
      } ctx{&fn, totalLen, nTasks};
      auto taskFn = [](int tid, void* vctx) {
        auto* c = static_cast<Ctx*>(vctx);
        const LongType p0 =
            (tid == 0) ? 0 : (((static_cast<LongType>(tid) * c->totalLen) / c->nTasks) & ~static_cast<LongType>(15));
        const LongType p1 =
            (tid + 1 == c->nTasks)
                ? c->totalLen
                : (((static_cast<LongType>(tid + 1) * c->totalLen) / c->nTasks) & ~static_cast<LongType>(15));
        if (p0 < p1) (*(c->fn))(p0, p1);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nTasks, taskFn, &ctx)) return;
    }
  }
  fn(0, totalLen);
}

template <typename Fn>
static void runFastRowsParallel(LongType numRows, LongType totalLen, LongType minParallel, LongType chunkSize,
                                Fn&& fn) {
  if (numRows >= 2 && totalLen >= minParallel) {
    const int maxT = sd::detail::cpuWideSpinPoolMaxThreads();
    const int nTasks = static_cast<int>(
        std::min<LongType>(maxT, std::min<LongType>(numRows, std::max<LongType>(1, totalLen / chunkSize))));
    if (nTasks >= 2) {
      struct Ctx {
        Fn* fn;
        LongType numRows;
        int nTasks;
      } ctx{&fn, numRows, nTasks};
      auto taskFn = [](int tid, void* vctx) {
        auto* c = static_cast<Ctx*>(vctx);
        const LongType r0 = (static_cast<LongType>(tid) * c->numRows) / c->nTasks;
        const LongType r1 = (static_cast<LongType>(tid + 1) * c->numRows) / c->nTasks;
        if (r0 < r1) (*(c->fn))(r0, r1);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nTasks, taskFn, &ctx)) return;
    }
  }
  fn(0, numRows);
}

static void runFastSinCosUnaryF32(const float* x, float* z, LongType len, bool isCos) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2Fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  constexpr bool useAvx2Fma = false;
#endif
  runFastFlatParallel(len, 4096, 4096, [&](LongType s0, LongType s1) {
    const LongType n = s1 - s0;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2Fma) {
      fastSinCosUnaryRangeAvx2Fma(x + s0, z + s0, n, isCos);
      return;
    }
#elif defined(__aarch64__)
    (void)useAvx2Fma;
    fastSinCosUnaryRangeNeon(x + s0, z + s0, n, isCos);
    return;
#else
    (void)useAvx2Fma;
#endif
    for (LongType i = 0; i < n; ++i) z[s0 + i] = isCos ? std::cos(x[s0 + i]) : std::sin(x[s0 + i]);
  });
}

static void runFastSinMulF32(const float* x, const float* m, float* z, LongType zLen, FastBinMode mMode, LongType mid,
                             LongType inner) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2Fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  constexpr bool useAvx2Fma = false;
#endif
  auto execVec = [&](const float* xp, const float* mp, float* zp, LongType n) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2Fma) {
      fastSinMulVecAvx2Fma(xp, mp, zp, n);
      return;
    }
#elif defined(__aarch64__)
    (void)useAvx2Fma;
    fastSinMulVecNeon(xp, mp, zp, n);
    return;
#else
    (void)useAvx2Fma;
#endif
    for (LongType i = 0; i < n; ++i) zp[i] = std::sin(xp[i]) * mp[i];
  };
  auto execScalar = [&](const float* xp, float mS, float* zp, LongType n) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2Fma) {
      fastSinMulScalarAvx2Fma(xp, mS, zp, n);
      return;
    }
#elif defined(__aarch64__)
    (void)useAvx2Fma;
    fastSinMulScalarNeon(xp, mS, zp, n);
    return;
#else
    (void)useAvx2Fma;
#endif
    for (LongType i = 0; i < n; ++i) zp[i] = std::sin(xp[i]) * mS;
  };
  if (mMode == FastBinMode::FLAT || mMode == FastBinMode::SCALAR_B) {
    runFastFlatParallel(zLen, 4096, 4096, [&](LongType s0, LongType s1) {
      if (mMode == FastBinMode::FLAT) execVec(x + s0, m + s0, z + s0, s1 - s0);
      else execScalar(x + s0, m[0], z + s0, s1 - s0);
    });
    return;
  }
  const LongType numRows = zLen / inner;
  runFastRowsParallel(numRows, zLen, 4096, 4096, [&](LongType r0, LongType r1) {
    for (LongType r = r0; r < r1; ++r) {
      const LongType off = r * inner;
      if (mMode == FastBinMode::ROW_CONST_B) execScalar(x + off, m[r % mid], z + off, inner);
      else execVec(x + off, m, z + off, inner);
    }
  });
}

static void runFastIstftPolarF32(const float* x0, const float* x1, float* re, float* im, LongType len) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2Fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  constexpr bool useAvx2Fma = false;
#endif
  runFastFlatParallel(len, 4096, 4096, [&](LongType s0, LongType s1) {
    const LongType n = s1 - s0;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2Fma) {
      fastIstftPolarRangeAvx2Fma(x0 + s0, x1 + s0, re + s0, im + s0, n);
      return;
    }
#elif defined(__aarch64__)
    (void)useAvx2Fma;
    fastIstftPolarRangeNeon(x0 + s0, x1 + s0, re + s0, im + s0, n);
    return;
#else
    (void)useAvx2Fma;
#endif
    for (LongType i = 0; i < n; ++i) {
      const float mag = std::exp(x0[s0 + i]);
      const float phase = std::sin(x1[s0 + i]);
      re[s0 + i] = mag * std::cos(phase);
      im[s0 + i] = mag * std::sin(phase);
    }
  });
}

static void runFastHypotSqF32(const float* a, const float* b, float* z, LongType len) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2Fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  constexpr bool useAvx2Fma = false;
#endif
  runFastFlatParallel(len, 8192, 8192, [&](LongType s0, LongType s1) {
    const LongType n = s1 - s0;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2Fma) {
      fastHypotSqRangeAvx2Fma(a + s0, b + s0, z + s0, n);
      return;
    }
#elif defined(__aarch64__)
    (void)useAvx2Fma;
    fastHypotSqRangeNeon(a + s0, b + s0, z + s0, n);
    return;
#else
    (void)useAvx2Fma;
#endif
    for (LongType i = 0; i < n; ++i) z[s0 + i] = std::sqrt(a[s0 + i] + b[s0 + i] * b[s0 + i]);
  });
}

static void runFastMulFracF32(const float* x, const float* c, float* z, LongType zLen, bool isDiv, FastBinMode cMode,
                              LongType mid, LongType inner) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2 = __builtin_cpu_supports("avx2");
#else
  constexpr bool useAvx2 = false;
#endif
  auto execVec = [&](const float* xp, const float* cp, float* zp, LongType n) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2) {
      fastMulFracVecAvx2(xp, cp, zp, n, isDiv);
      return;
    }
#elif defined(__aarch64__)
    (void)useAvx2;
    fastMulFracVecNeon(xp, cp, zp, n, isDiv);
    return;
#else
    (void)useAvx2;
#endif
    for (LongType i = 0; i < n; ++i) {
      const float v = isDiv ? (xp[i] / cp[i]) : (xp[i] * cp[i]);
      zp[i] = v - std::floor(v);
    }
  };
  auto execScalar = [&](const float* xp, float cS, float* zp, LongType n) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2) {
      fastMulFracScalarAvx2(xp, cS, zp, n, isDiv);
      return;
    }
#elif defined(__aarch64__)
    (void)useAvx2;
    fastMulFracScalarNeon(xp, cS, zp, n, isDiv);
    return;
#else
    (void)useAvx2;
#endif
    for (LongType i = 0; i < n; ++i) {
      const float v = isDiv ? (xp[i] / cS) : (xp[i] * cS);
      zp[i] = v - std::floor(v);
    }
  };
  if (cMode == FastBinMode::FLAT || cMode == FastBinMode::SCALAR_B) {
    runFastFlatParallel(zLen, 8192, 8192, [&](LongType s0, LongType s1) {
      if (cMode == FastBinMode::FLAT) execVec(x + s0, c + s0, z + s0, s1 - s0);
      else execScalar(x + s0, c[0], z + s0, s1 - s0);
    });
    return;
  }
  const LongType numRows = zLen / inner;
  runFastRowsParallel(numRows, zLen, 8192, 8192, [&](LongType r0, LongType r1) {
    for (LongType r = r0; r < r1; ++r) {
      const LongType off = r * inner;
      if (cMode == FastBinMode::ROW_CONST_B) execScalar(x + off, c[r % mid], z + off, inner);
      else execVec(x + off, c, z + off, inner);
    }
  });
}

static void runFastSoftplusF32(const float* x, const float* c, float* z, LongType zLen, bool hasAdd, FastBinMode cMode,
                               LongType mid, LongType inner) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2Fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  constexpr bool useAvx2Fma = false;
#endif
  auto execSlice = [&](const float* xp, const float* cp, float cS, float* zp, LongType n, int addKind) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2Fma) {
      fastSoftplusRangeAvx2Fma(xp, cp, cS, zp, n, addKind);
      return;
    }
#elif defined(__aarch64__)
    (void)useAvx2Fma;
    fastSoftplusRangeNeon(xp, cp, cS, zp, n, addKind);
    return;
#else
    (void)useAvx2Fma;
#endif
    for (LongType i = 0; i < n; ++i) {
      const float xv = xp[i];
      const float sp = (xv > 0.0f ? xv : 0.0f) + std::log1p(std::exp(-std::fabs(xv)));
      zp[i] = (addKind == 1) ? (sp + cS) : ((addKind == 2) ? (sp + cp[i]) : sp);
    }
  };
  if (!hasAdd || cMode == FastBinMode::FLAT || cMode == FastBinMode::SCALAR_B) {
    const int addKind = !hasAdd ? 0 : (cMode == FastBinMode::SCALAR_B ? 1 : 2);
    const float cS = (addKind == 1) ? c[0] : 0.0f;
    runFastFlatParallel(zLen, 4096, 4096, [&](LongType s0, LongType s1) {
      execSlice(x + s0, (addKind == 2) ? (c + s0) : nullptr, cS, z + s0, s1 - s0, addKind);
    });
    return;
  }
  const LongType numRows = zLen / inner;
  runFastRowsParallel(numRows, zLen, 4096, 4096, [&](LongType r0, LongType r1) {
    for (LongType r = r0; r < r1; ++r) {
      const LongType off = r * inner;
      if (cMode == FastBinMode::ROW_CONST_B) execSlice(x + off, nullptr, c[r % mid], z + off, inner, 1);
      else execSlice(x + off, c, 0.0f, z + off, inner, 2);
    }
  });
}

static void runFastReluMulF32(const float* x, const float* m, float* z, LongType zLen, bool isRelu, float alpha,
                              FastBinMode mMode, LongType mid, LongType inner) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2 = __builtin_cpu_supports("avx2");
#else
  constexpr bool useAvx2 = false;
#endif
  auto execSlice = [&](const float* xp, const float* mp, float mS, float* zp, LongType n, bool scalarMask) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2) {
      fastReluMulRangeAvx2(xp, mp, mS, zp, n, isRelu, alpha, scalarMask);
      return;
    }
#elif defined(__aarch64__)
    (void)useAvx2;
    fastReluMulRangeNeon(xp, mp, mS, zp, n, isRelu, alpha, scalarMask);
    return;
#else
    (void)useAvx2;
#endif
    for (LongType i = 0; i < n; ++i) {
      const float r = isRelu ? (xp[i] > 0.0f ? xp[i] : 0.0f) : (xp[i] < 0.0f ? (xp[i] * alpha) : xp[i]);
      zp[i] = r * (scalarMask ? mS : mp[i]);
    }
  };
  if (mMode == FastBinMode::FLAT || mMode == FastBinMode::SCALAR_B) {
    const bool scalarMask = (mMode == FastBinMode::SCALAR_B);
    const float mS = scalarMask ? m[0] : 0.0f;
    runFastFlatParallel(zLen, 16384, 8192, [&](LongType s0, LongType s1) {
      execSlice(x + s0, scalarMask ? nullptr : (m + s0), mS, z + s0, s1 - s0, scalarMask);
    });
    return;
  }
  const LongType numRows = zLen / inner;
  runFastRowsParallel(numRows, zLen, 16384, 8192, [&](LongType r0, LongType r1) {
    for (LongType r = r0; r < r1; ++r) {
      const LongType off = r * inner;
      if (mMode == FastBinMode::ROW_CONST_B) execSlice(x + off, nullptr, m[r % mid], z + off, inner, true);
      else execSlice(x + off, m, 0.0f, z + off, inner, false);
    }
  });
}

static void runFastBinBinF32(const float* a, const float* b, const float* c, float* z, LongType zLen, FastBinOp op0,
                             FastBinOp op1, bool bRight, bool cRight, FastBinMode bMode, LongType bMid,
                             FastBinMode cMode, LongType cMid, LongType inner) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2Fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  constexpr bool useAvx2Fma = false;
#endif
  auto execSlice = [&](const float* ap, const float* bp, float bS, bool bScalar, const float* cp, float cS,
                       bool cScalar, float* zp, LongType n) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2Fma) {
      fastBinBinRangeAvx2Fma(ap, bp, bS, bScalar, cp, cS, cScalar, zp, n, op0, op1, bRight, cRight);
      return;
    }
#elif defined(__aarch64__)
    (void)useAvx2Fma;
    fastBinBinRangeNeon(ap, bp, bS, bScalar, cp, cS, cScalar, zp, n, op0, op1, bRight, cRight);
    return;
#else
    (void)useAvx2Fma;
#endif
    for (LongType i = 0; i < n; ++i) {
      const float bv = bScalar ? bS : bp[i];
      const float cv = cScalar ? cS : cp[i];
      float t = 0.0f;
      if (op0 == FastBinOp::ADD) t = ap[i] + bv;
      else if (op0 == FastBinOp::MUL) t = ap[i] * bv;
      else if (op0 == FastBinOp::SUB) t = bRight ? (ap[i] - bv) : (bv - ap[i]);
      else t = bRight ? (ap[i] / bv) : (bv / ap[i]);
      if (op1 == FastBinOp::ADD) zp[i] = t + cv;
      else if (op1 == FastBinOp::MUL) zp[i] = t * cv;
      else if (op1 == FastBinOp::SUB) zp[i] = cRight ? (t - cv) : (cv - t);
      else zp[i] = cRight ? (t / cv) : (cv / t);
    }
  };
  const bool bFlatOrScalar = (bMode == FastBinMode::FLAT || bMode == FastBinMode::SCALAR_B);
  const bool cFlatOrScalar = (cMode == FastBinMode::FLAT || cMode == FastBinMode::SCALAR_B);
  if (bFlatOrScalar && cFlatOrScalar) {
    const bool bScalar = (bMode == FastBinMode::SCALAR_B);
    const bool cScalar = (cMode == FastBinMode::SCALAR_B);
    const float bS = bScalar ? b[0] : 0.0f;
    const float cS = cScalar ? c[0] : 0.0f;
    runFastFlatParallel(zLen, 16384, 8192, [&](LongType s0, LongType s1) {
      execSlice(a + s0, bScalar ? nullptr : (b + s0), bS, bScalar, cScalar ? nullptr : (c + s0), cS, cScalar, z + s0,
                s1 - s0);
    });
    return;
  }
  const LongType numRows = zLen / inner;
  runFastRowsParallel(numRows, zLen, 16384, 8192, [&](LongType r0, LongType r1) {
    for (LongType r = r0; r < r1; ++r) {
      const LongType off = r * inner;
      const bool bSc = (bMode == FastBinMode::SCALAR_B || bMode == FastBinMode::ROW_CONST_B);
      const float bS = (bMode == FastBinMode::SCALAR_B) ? b[0]
                       : ((bMode == FastBinMode::ROW_CONST_B) ? b[r % bMid] : 0.0f);
      const float* bp = (bMode == FastBinMode::FLAT) ? (b + off) : ((bMode == FastBinMode::LAST_AXIS_B) ? b : nullptr);
      const bool cSc = (cMode == FastBinMode::SCALAR_B || cMode == FastBinMode::ROW_CONST_B);
      const float cS = (cMode == FastBinMode::SCALAR_B) ? c[0]
                       : ((cMode == FastBinMode::ROW_CONST_B) ? c[r % cMid] : 0.0f);
      const float* cp = (cMode == FastBinMode::FLAT) ? (c + off) : ((cMode == FastBinMode::LAST_AXIS_B) ? c : nullptr);
      execSlice(a + off, bp, bS, bSc, cp, cS, cSc, z + off, inner);
    }
  });
}

// ============================================================================
// Wave 105 CPU: Vectorized AVX2+FMA / NEON helpers for bin2+act (AdaIN/F0N),
// STFT atan2 phase (div+atan+add+sub+gt), less+square, INT divmod, broadcast_to,
// cast, cmp, cmp+cast, and broadcast Where.
// ============================================================================

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
__attribute__((target("avx2,fma"))) static void fastBinBinActRangeAvx2Fma(
    const float* a, const float* b, float bS, bool bScalar, const float* c, float cS, bool cScalar, float* z,
    LongType n, FastBinOp op0, FastBinOp op1, bool bRight, bool cRight, float alpha) {
  const __m256 vbS = _mm256_set1_ps(bS);
  const __m256 vcS = _mm256_set1_ps(cS);
  const __m256 vZero = _mm256_setzero_ps();
  const __m256 vAlpha = _mm256_set1_ps(alpha);
  const bool isRelu = (alpha == 0.0f);
  LongType i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256 va = _mm256_loadu_ps(a + i);
    __m256 vb = bScalar ? vbS : _mm256_loadu_ps(b + i);
    __m256 vc = cScalar ? vcS : _mm256_loadu_ps(c + i);
    __m256 vu;
    if (op0 == FastBinOp::MUL && op1 == FastBinOp::ADD) {
      vu = _mm256_fmadd_ps(va, vb, vc);
    } else if (op0 == FastBinOp::MUL && op1 == FastBinOp::SUB) {
      vu = cRight ? _mm256_fmsub_ps(va, vb, vc) : _mm256_fnmadd_ps(va, vb, vc);
    } else {
      __m256 vt;
      if (op0 == FastBinOp::ADD) vt = _mm256_add_ps(va, vb);
      else if (op0 == FastBinOp::MUL) vt = _mm256_mul_ps(va, vb);
      else if (op0 == FastBinOp::SUB) vt = bRight ? _mm256_sub_ps(va, vb) : _mm256_sub_ps(vb, va);
      else vt = bRight ? _mm256_div_ps(va, vb) : _mm256_div_ps(vb, va);
      if (op1 == FastBinOp::ADD) vu = _mm256_add_ps(vt, vc);
      else if (op1 == FastBinOp::MUL) vu = _mm256_mul_ps(vt, vc);
      else if (op1 == FastBinOp::SUB) vu = cRight ? _mm256_sub_ps(vt, vc) : _mm256_sub_ps(vc, vt);
      else vu = cRight ? _mm256_div_ps(vt, vc) : _mm256_div_ps(vc, vt);
    }
    __m256 vout;
    if (isRelu) {
      vout = _mm256_max_ps(vu, vZero);
    } else {
      __m256 vneg = _mm256_mul_ps(vu, vAlpha);
      __m256 vmask = _mm256_cmp_ps(vu, vZero, _CMP_LT_OQ);
      vout = _mm256_blendv_ps(vu, vneg, vmask);
    }
    _mm256_storeu_ps(z + i, vout);
  }
  for (; i < n; ++i) {
    const float bv = bScalar ? bS : b[i];
    const float cv = cScalar ? cS : c[i];
    float t = 0.0f;
    if (op0 == FastBinOp::ADD) t = a[i] + bv;
    else if (op0 == FastBinOp::MUL) t = a[i] * bv;
    else if (op0 == FastBinOp::SUB) t = bRight ? (a[i] - bv) : (bv - a[i]);
    else t = bRight ? (a[i] / bv) : (bv / a[i]);
    float u = 0.0f;
    if (op1 == FastBinOp::ADD) u = t + cv;
    else if (op1 == FastBinOp::MUL) u = t * cv;
    else if (op1 == FastBinOp::SUB) u = cRight ? (t - cv) : (cv - t);
    else u = cRight ? (t / cv) : (cv / t);
    z[i] = (u < 0.0f) ? (isRelu ? 0.0f : (u * alpha)) : u;
  }
}

__attribute__((target("avx2,fma"))) static inline __m256 avx2AtanF32(__m256 x) {
  const __m256 signMask = _mm256_set1_ps(-0.0f);
  const __m256 vSign = _mm256_and_ps(x, signMask);
  const __m256 ax = _mm256_andnot_ps(signMask, x);
  const __m256 tHi = _mm256_set1_ps(2.414213562373095f);  // tan(3*pi/8)
  const __m256 tLo = _mm256_set1_ps(0.414213562373095f);  // tan(pi/8)
  const __m256 vOne = _mm256_set1_ps(1.0f);
  const __m256 vNegOne = _mm256_set1_ps(-1.0f);
  const __m256 vPi2 = _mm256_set1_ps(1.5707963267948966f);
  const __m256 vPi4 = _mm256_set1_ps(0.7853981633974483f);

  const __m256 mHi = _mm256_cmp_ps(ax, tHi, _CMP_GT_OQ);
  const __m256 mMid = _mm256_andnot_ps(mHi, _mm256_cmp_ps(ax, tLo, _CMP_GT_OQ));

  // Region 0: r = ax, y = 0
  // Region 1: r = (ax - 1) / (ax + 1), y = pi/4
  // Region 2: r = -1 / ax, y = pi/2
  const __m256 rMid = _mm256_div_ps(_mm256_sub_ps(ax, vOne), _mm256_add_ps(ax, vOne));
  const __m256 rHi = _mm256_div_ps(vNegOne, ax);
  __m256 r = _mm256_blendv_ps(ax, rMid, mMid);
  r = _mm256_blendv_ps(r, rHi, mHi);

  __m256 y = _mm256_blendv_ps(_mm256_setzero_ps(), vPi4, mMid);
  y = _mm256_blendv_ps(y, vPi2, mHi);

  const __m256 r2 = _mm256_mul_ps(r, r);
  __m256 p = _mm256_set1_ps(8.05374449538e-2f);
  p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(-1.38776856032e-1f));
  p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(1.99777106478e-1f));
  p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(-3.33329491539e-1f));
  p = _mm256_fmadd_ps(_mm256_mul_ps(p, r2), r, r);
  return _mm256_or_ps(_mm256_add_ps(y, p), vSign);
}

__attribute__((target("avx2,fma"))) static void fastStftAtan2PhaseRangeAvx2Fma(
    const float* im, const float* re, float* atanOut, float* addOut, float* subOut, uint8_t* gtOut,
    LongType n, float cAdd, float cSub, bool subRight, float cGt) {
  const __m256 vAdd = _mm256_set1_ps(cAdd);
  const __m256 vSub = _mm256_set1_ps(cSub);
  const __m256 vGt = _mm256_set1_ps(cGt);
  LongType i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256 vim = _mm256_loadu_ps(im + i);
    __m256 vre = _mm256_loadu_ps(re + i);
    __m256 vat = avx2AtanF32(_mm256_div_ps(vim, vre));
    if (atanOut != nullptr) _mm256_storeu_ps(atanOut + i, vat);
    _mm256_storeu_ps(addOut + i, _mm256_add_ps(vat, vAdd));
    _mm256_storeu_ps(subOut + i, subRight ? _mm256_sub_ps(vat, vSub) : _mm256_sub_ps(vSub, vat));
    const int mask = _mm256_movemask_ps(_mm256_cmp_ps(vim, vGt, _CMP_GT_OQ));
    for (int k = 0; k < 8; ++k) gtOut[i + k] = static_cast<uint8_t>((mask >> k) & 1);
  }
  for (; i < n; ++i) {
    const float at = std::atan(im[i] / re[i]);
    if (atanOut != nullptr) atanOut[i] = at;
    addOut[i] = at + cAdd;
    subOut[i] = subRight ? (at - cSub) : (cSub - at);
    gtOut[i] = (im[i] > cGt) ? 1 : 0;
  }
}

__attribute__((target("avx2,fma"))) static void fastLessSquareRangeAvx2(
    const float* xLess, float thresh, bool threshRight, uint8_t* lessOut, const float* xSq, float* sqOut, LongType n) {
  const __m256 vTh = _mm256_set1_ps(thresh);
  LongType i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256 vx = _mm256_loadu_ps(xLess + i);
    __m256 vs = (xSq == xLess) ? vx : _mm256_loadu_ps(xSq + i);
    _mm256_storeu_ps(sqOut + i, _mm256_mul_ps(vs, vs));
    const int mask = _mm256_movemask_ps(threshRight ? _mm256_cmp_ps(vx, vTh, _CMP_LT_OQ)
                                                    : _mm256_cmp_ps(vTh, vx, _CMP_LT_OQ));
    for (int k = 0; k < 8; ++k) lessOut[i + k] = static_cast<uint8_t>((mask >> k) & 1);
  }
  for (; i < n; ++i) {
    lessOut[i] = (threshRight ? (xLess[i] < thresh) : (thresh < xLess[i])) ? 1 : 0;
    const float s = xSq[i];
    sqOut[i] = s * s;
  }
}
#elif defined(__aarch64__)
static void fastBinBinActRangeNeon(const float* a, const float* b, float bS, bool bScalar, const float* c, float cS,
                                   bool cScalar, float* z, LongType n, FastBinOp op0, FastBinOp op1, bool bRight,
                                   bool cRight, float alpha) {
  const float32x4_t vbS = vdupq_n_f32(bS);
  const float32x4_t vcS = vdupq_n_f32(cS);
  const float32x4_t vZero = vdupq_n_f32(0.0f);
  const float32x4_t vAlpha = vdupq_n_f32(alpha);
  const bool isRelu = (alpha == 0.0f);
  LongType i = 0;
  for (; i + 4 <= n; i += 4) {
    float32x4_t va = vld1q_f32(a + i);
    float32x4_t vb = bScalar ? vbS : vld1q_f32(b + i);
    float32x4_t vc = cScalar ? vcS : vld1q_f32(c + i);
    float32x4_t vu;
    if (op0 == FastBinOp::MUL && op1 == FastBinOp::ADD) {
      vu = vfmaq_f32(vc, va, vb);
    } else if (op0 == FastBinOp::MUL && op1 == FastBinOp::SUB) {
      vu = cRight ? vsubq_f32(vmulq_f32(va, vb), vc) : vfmsq_f32(vc, va, vb);
    } else {
      float32x4_t vt;
      if (op0 == FastBinOp::ADD) vt = vaddq_f32(va, vb);
      else if (op0 == FastBinOp::MUL) vt = vmulq_f32(va, vb);
      else if (op0 == FastBinOp::SUB) vt = bRight ? vsubq_f32(va, vb) : vsubq_f32(vb, va);
      else vt = bRight ? vdivq_f32(va, vb) : vdivq_f32(vb, va);
      if (op1 == FastBinOp::ADD) vu = vaddq_f32(vt, vc);
      else if (op1 == FastBinOp::MUL) vu = vmulq_f32(vt, vc);
      else if (op1 == FastBinOp::SUB) vu = cRight ? vsubq_f32(vt, vc) : vsubq_f32(vc, vt);
      else vu = cRight ? vdivq_f32(vt, vc) : vdivq_f32(vc, vt);
    }
    float32x4_t vout = isRelu ? vmaxq_f32(vu, vZero)
                              : vbslq_f32(vcltq_f32(vu, vZero), vmulq_f32(vu, vAlpha), vu);
    vst1q_f32(z + i, vout);
  }
  for (; i < n; ++i) {
    const float bv = bScalar ? bS : b[i];
    const float cv = cScalar ? cS : c[i];
    float t = 0.0f;
    if (op0 == FastBinOp::ADD) t = a[i] + bv;
    else if (op0 == FastBinOp::MUL) t = a[i] * bv;
    else if (op0 == FastBinOp::SUB) t = bRight ? (a[i] - bv) : (bv - a[i]);
    else t = bRight ? (a[i] / bv) : (bv / a[i]);
    float u = 0.0f;
    if (op1 == FastBinOp::ADD) u = t + cv;
    else if (op1 == FastBinOp::MUL) u = t * cv;
    else if (op1 == FastBinOp::SUB) u = cRight ? (t - cv) : (cv - t);
    else u = cRight ? (t / cv) : (cv / t);
    z[i] = (u < 0.0f) ? (isRelu ? 0.0f : (u * alpha)) : u;
  }
}

static inline float32x4_t neonAtanF32(float32x4_t x) {
  const uint32x4_t signMask = vdupq_n_u32(0x80000000u);
  const uint32x4_t vSign = vandq_u32(vreinterpretq_u32_f32(x), signMask);
  const float32x4_t ax = vabsq_f32(x);
  const float32x4_t tHi = vdupq_n_f32(2.414213562373095f);
  const float32x4_t tLo = vdupq_n_f32(0.414213562373095f);
  const float32x4_t vOne = vdupq_n_f32(1.0f);
  const float32x4_t vNegOne = vdupq_n_f32(-1.0f);
  const float32x4_t vPi2 = vdupq_n_f32(1.5707963267948966f);
  const float32x4_t vPi4 = vdupq_n_f32(0.7853981633974483f);

  const uint32x4_t mHi = vcgtq_f32(ax, tHi);
  const uint32x4_t mMid = vbicq_u32(vcgtq_f32(ax, tLo), mHi);
  const float32x4_t rMid = vdivq_f32(vsubq_f32(ax, vOne), vaddq_f32(ax, vOne));
  const float32x4_t rHi = vdivq_f32(vNegOne, ax);
  float32x4_t r = vbslq_f32(mMid, rMid, ax);
  r = vbslq_f32(mHi, rHi, r);

  float32x4_t y = vbslq_f32(mMid, vPi4, vdupq_n_f32(0.0f));
  y = vbslq_f32(mHi, vPi2, y);

  const float32x4_t r2 = vmulq_f32(r, r);
  float32x4_t p = vdupq_n_f32(8.05374449538e-2f);
  p = vfmaq_f32(vdupq_n_f32(-1.38776856032e-1f), p, r2);
  p = vfmaq_f32(vdupq_n_f32(1.99777106478e-1f), p, r2);
  p = vfmaq_f32(vdupq_n_f32(-3.33329491539e-1f), p, r2);
  p = vfmaq_f32(r, vmulq_f32(p, r2), r);
  return vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(vaddq_f32(y, p)), vSign));
}

static void fastStftAtan2PhaseRangeNeon(const float* im, const float* re, float* atanOut, float* addOut, float* subOut,
                                        uint8_t* gtOut, LongType n, float cAdd, float cSub, bool subRight, float cGt) {
  const float32x4_t vAdd = vdupq_n_f32(cAdd);
  const float32x4_t vSub = vdupq_n_f32(cSub);
  const float32x4_t vGt = vdupq_n_f32(cGt);
  LongType i = 0;
  for (; i + 4 <= n; i += 4) {
    float32x4_t vim = vld1q_f32(im + i);
    float32x4_t vre = vld1q_f32(re + i);
    float32x4_t vat = neonAtanF32(vdivq_f32(vim, vre));
    if (atanOut != nullptr) vst1q_f32(atanOut + i, vat);
    vst1q_f32(addOut + i, vaddq_f32(vat, vAdd));
    vst1q_f32(subOut + i, subRight ? vsubq_f32(vat, vSub) : vsubq_f32(vSub, vat));
    uint32x4_t m = vcgtq_f32(vim, vGt);
    gtOut[i] = static_cast<uint8_t>(vgetq_lane_u32(m, 0) & 1u);
    gtOut[i + 1] = static_cast<uint8_t>(vgetq_lane_u32(m, 1) & 1u);
    gtOut[i + 2] = static_cast<uint8_t>(vgetq_lane_u32(m, 2) & 1u);
    gtOut[i + 3] = static_cast<uint8_t>(vgetq_lane_u32(m, 3) & 1u);
  }
  for (; i < n; ++i) {
    const float at = std::atan(im[i] / re[i]);
    if (atanOut != nullptr) atanOut[i] = at;
    addOut[i] = at + cAdd;
    subOut[i] = subRight ? (at - cSub) : (cSub - at);
    gtOut[i] = (im[i] > cGt) ? 1 : 0;
  }
}

static void fastLessSquareRangeNeon(const float* xLess, float thresh, bool threshRight, uint8_t* lessOut,
                                    const float* xSq, float* sqOut, LongType n) {
  const float32x4_t vTh = vdupq_n_f32(thresh);
  LongType i = 0;
  for (; i + 4 <= n; i += 4) {
    float32x4_t vx = vld1q_f32(xLess + i);
    float32x4_t vs = (xSq == xLess) ? vx : vld1q_f32(xSq + i);
    vst1q_f32(sqOut + i, vmulq_f32(vs, vs));
    uint32x4_t m = threshRight ? vcltq_f32(vx, vTh) : vcltq_f32(vTh, vx);
    lessOut[i] = static_cast<uint8_t>(vgetq_lane_u32(m, 0) & 1u);
    lessOut[i + 1] = static_cast<uint8_t>(vgetq_lane_u32(m, 1) & 1u);
    lessOut[i + 2] = static_cast<uint8_t>(vgetq_lane_u32(m, 2) & 1u);
    lessOut[i + 3] = static_cast<uint8_t>(vgetq_lane_u32(m, 3) & 1u);
  }
  for (; i < n; ++i) {
    lessOut[i] = (threshRight ? (xLess[i] < thresh) : (thresh < xLess[i])) ? 1 : 0;
    const float s = xSq[i];
    sqOut[i] = s * s;
  }
}
#endif

static void runFastBinBinActF32(const float* a, const float* b, const float* c, float* z, LongType zLen, FastBinOp op0,
                                FastBinOp op1, bool bRight, bool cRight, FastBinMode bMode, LongType bMid,
                                FastBinMode cMode, LongType cMid, LongType inner, float alpha) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2Fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  constexpr bool useAvx2Fma = false;
#endif
  auto execSlice = [&](const float* ap, const float* bp, float bS, bool bScalar, const float* cp, float cS,
                       bool cScalar, float* zp, LongType n) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2Fma) {
      fastBinBinActRangeAvx2Fma(ap, bp, bS, bScalar, cp, cS, cScalar, zp, n, op0, op1, bRight, cRight, alpha);
      return;
    }
#elif defined(__aarch64__)
    (void)useAvx2Fma;
    fastBinBinActRangeNeon(ap, bp, bS, bScalar, cp, cS, cScalar, zp, n, op0, op1, bRight, cRight, alpha);
    return;
#else
    (void)useAvx2Fma;
#endif
    const bool isRelu = (alpha == 0.0f);
    for (LongType i = 0; i < n; ++i) {
      const float bv = bScalar ? bS : bp[i];
      const float cv = cScalar ? cS : cp[i];
      float t = 0.0f;
      if (op0 == FastBinOp::ADD) t = ap[i] + bv;
      else if (op0 == FastBinOp::MUL) t = ap[i] * bv;
      else if (op0 == FastBinOp::SUB) t = bRight ? (ap[i] - bv) : (bv - ap[i]);
      else t = bRight ? (ap[i] / bv) : (bv / ap[i]);
      float u = 0.0f;
      if (op1 == FastBinOp::ADD) u = t + cv;
      else if (op1 == FastBinOp::MUL) u = t * cv;
      else if (op1 == FastBinOp::SUB) u = cRight ? (t - cv) : (cv - t);
      else u = cRight ? (t / cv) : (cv / t);
      zp[i] = (u < 0.0f) ? (isRelu ? 0.0f : (u * alpha)) : u;
    }
  };
  const bool bFlatOrScalar = (bMode == FastBinMode::FLAT || bMode == FastBinMode::SCALAR_B);
  const bool cFlatOrScalar = (cMode == FastBinMode::FLAT || cMode == FastBinMode::SCALAR_B);
  if (bFlatOrScalar && cFlatOrScalar) {
    const bool bScalar = (bMode == FastBinMode::SCALAR_B);
    const bool cScalar = (cMode == FastBinMode::SCALAR_B);
    const float bS = bScalar ? b[0] : 0.0f;
    const float cS = cScalar ? c[0] : 0.0f;
    runFastFlatParallel(zLen, 16384, 8192, [&](LongType s0, LongType s1) {
      execSlice(a + s0, bScalar ? nullptr : (b + s0), bS, bScalar, cScalar ? nullptr : (c + s0), cS, cScalar, z + s0,
                s1 - s0);
    });
    return;
  }
  const LongType numRows = zLen / inner;
  runFastRowsParallel(numRows, zLen, 16384, 8192, [&](LongType r0, LongType r1) {
    for (LongType r = r0; r < r1; ++r) {
      const LongType off = r * inner;
      const bool bSc = (bMode == FastBinMode::SCALAR_B || bMode == FastBinMode::ROW_CONST_B);
      const float bS = (bMode == FastBinMode::SCALAR_B) ? b[0]
                       : ((bMode == FastBinMode::ROW_CONST_B) ? b[r % bMid] : 0.0f);
      const float* bp = (bMode == FastBinMode::FLAT) ? (b + off) : ((bMode == FastBinMode::LAST_AXIS_B) ? b : nullptr);
      const bool cSc = (cMode == FastBinMode::SCALAR_B || cMode == FastBinMode::ROW_CONST_B);
      const float cS = (cMode == FastBinMode::SCALAR_B) ? c[0]
                       : ((cMode == FastBinMode::ROW_CONST_B) ? c[r % cMid] : 0.0f);
      const float* cp = (cMode == FastBinMode::FLAT) ? (c + off) : ((cMode == FastBinMode::LAST_AXIS_B) ? c : nullptr);
      execSlice(a + off, bp, bS, bSc, cp, cS, cSc, z + off, inner);
    }
  });
}

static void runFastStftAtan2PhaseF32(const float* im, const float* re, float* atanOut, float* addOut, float* subOut,
                                     uint8_t* gtOut, LongType len, float cAdd, float cSub, bool subRight, float cGt) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2Fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  constexpr bool useAvx2Fma = false;
#endif
  runFastFlatParallel(len, 8192, 4096, [&](LongType s0, LongType s1) {
    const LongType n = s1 - s0;
    float* ao = (atanOut != nullptr) ? (atanOut + s0) : nullptr;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2Fma) {
      fastStftAtan2PhaseRangeAvx2Fma(im + s0, re + s0, ao, addOut + s0, subOut + s0, gtOut + s0, n, cAdd, cSub,
                                     subRight, cGt);
      return;
    }
#elif defined(__aarch64__)
    (void)useAvx2Fma;
    fastStftAtan2PhaseRangeNeon(im + s0, re + s0, ao, addOut + s0, subOut + s0, gtOut + s0, n, cAdd, cSub, subRight,
                                cGt);
    return;
#else
    (void)useAvx2Fma;
#endif
    for (LongType i = 0; i < n; ++i) {
      const float at = std::atan(im[s0 + i] / re[s0 + i]);
      if (ao != nullptr) ao[i] = at;
      addOut[s0 + i] = at + cAdd;
      subOut[s0 + i] = subRight ? (at - cSub) : (cSub - at);
      gtOut[s0 + i] = (im[s0 + i] > cGt) ? 1 : 0;
    }
  });
}

static void runFastLessSquareF32(const float* xLess, float thresh, bool threshRight, uint8_t* lessOut,
                                 const float* xSq, float* sqOut, LongType len) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2Fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  constexpr bool useAvx2Fma = false;
#endif
  runFastFlatParallel(len, 16384, 8192, [&](LongType s0, LongType s1) {
    const LongType n = s1 - s0;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2Fma) {
      fastLessSquareRangeAvx2(xLess + s0, thresh, threshRight, lessOut + s0, xSq + s0, sqOut + s0, n);
      return;
    }
#elif defined(__aarch64__)
    (void)useAvx2Fma;
    fastLessSquareRangeNeon(xLess + s0, thresh, threshRight, lessOut + s0, xSq + s0, sqOut + s0, n);
    return;
#else
    (void)useAvx2Fma;
#endif
    for (LongType i = 0; i < n; ++i) {
      lessOut[s0 + i] = (threshRight ? (xLess[s0 + i] < thresh) : (thresh < xLess[s0 + i])) ? 1 : 0;
      const float s = xSq[s0 + i];
      sqOut[s0 + i] = s * s;
    }
  });
}

template <typename T>
static bool runFastDivModIntTyped(const T* a, const T* b, T* qOut, T* rOut, LongType zLen, FastBinMode mode,
                                  LongType mid, LongType inner) {
  auto divModPair = [](T x, T d, T& q, T& r) {
    q = x / d;
    r = x % d;
    if (r != 0 && ((r < 0) != (d < 0))) {
      q -= 1;
      r += d;
    }
  };
  if (mode == FastBinMode::SCALAR_B) {
    const T d = b[0];
    if (d == 0) return false;
    if (d > 0 && (d & (d - 1)) == 0) {
      int shift = 0;
      T tmp = d;
      while (tmp > 1) { tmp >>= 1; ++shift; }
      const T mask = d - 1;
      for (LongType i = 0; i < zLen; ++i) {
        const T x = a[i];
        qOut[i] = x >> shift;
        rOut[i] = x & mask;
      }
      return true;
    }
    for (LongType i = 0; i < zLen; ++i) {
      divModPair(a[i], d, qOut[i], rOut[i]);
    }
    return true;
  }
  if (mode == FastBinMode::FLAT) {
    for (LongType i = 0; i < zLen; ++i) {
      if (b[i] == 0) return false;
    }
    for (LongType i = 0; i < zLen; ++i) {
      divModPair(a[i], b[i], qOut[i], rOut[i]);
    }
    return true;
  }
  if (mode == FastBinMode::ROW_CONST_B) {
    for (LongType m = 0; m < mid; ++m) {
      if (b[m] == 0) return false;
    }
    const LongType numRows = zLen / inner;
    for (LongType r = 0; r < numRows; ++r) {
      const T d = b[r % mid];
      const LongType off = r * inner;
      for (LongType j = 0; j < inner; ++j) {
        divModPair(a[off + j], d, qOut[off + j], rOut[off + j]);
      }
    }
    return true;
  }
  if (mode == FastBinMode::LAST_AXIS_B) {
    for (LongType j = 0; j < inner; ++j) {
      if (b[j] == 0) return false;
    }
    const LongType numRows = zLen / inner;
    for (LongType r = 0; r < numRows; ++r) {
      const LongType off = r * inner;
      for (LongType j = 0; j < inner; ++j) {
        divModPair(a[off + j], b[j], qOut[off + j], rOut[off + j]);
      }
    }
    return true;
  }
  return false;
}

template <typename T>
static void runFastBroadcastToTyped(const T* src, T* dst, LongType zLen, FastBinMode mode, LongType mid,
                                    LongType inner) {
  if (mode == FastBinMode::FLAT) {
    if (src != dst) std::memcpy(dst, src, static_cast<size_t>(zLen) * sizeof(T));
    return;
  }
  if (mode == FastBinMode::SCALAR_B) {
    const T v = src[0];
    std::fill_n(dst, static_cast<size_t>(zLen), v);
    return;
  }
  const LongType numRows = zLen / inner;
  if (mode == FastBinMode::ROW_CONST_B) {
    runFastRowsParallel(numRows, zLen, 131072, 65536, [&](LongType r0, LongType r1) {
      for (LongType r = r0; r < r1; ++r) {
        std::fill_n(dst + r * inner, static_cast<size_t>(inner), src[r % mid]);
      }
    });
    return;
  }
  if (mode == FastBinMode::LAST_AXIS_B) {
    const size_t rowBytes = static_cast<size_t>(inner) * sizeof(T);
    runFastRowsParallel(numRows, zLen, 131072, 65536, [&](LongType r0, LongType r1) {
      for (LongType r = r0; r < r1; ++r) {
        std::memcpy(dst + r * inner, src, rowBytes);
      }
    });
  }
}

enum class FastCmpOp { LT, GT, GE, LE, EQ, NE };

static inline bool parseFastCmpOp(const std::string& nm, FastCmpOp& outOp) {
  if (nm == "less") { outOp = FastCmpOp::LT; return true; }
  if (nm == "greater") { outOp = FastCmpOp::GT; return true; }
  if (nm == "greater_equal") { outOp = FastCmpOp::GE; return true; }
  if (nm == "less_equal") { outOp = FastCmpOp::LE; return true; }
  if (nm == "equals") { outOp = FastCmpOp::EQ; return true; }
  if (nm == "not_equals") { outOp = FastCmpOp::NE; return true; }
  return false;
}

template <typename T>
static inline uint8_t evalFastCmpScalar(T lhs, T rhs, FastCmpOp op) {
  switch (op) {
    case FastCmpOp::LT: return (lhs < rhs) ? 1 : 0;
    case FastCmpOp::GT: return (lhs > rhs) ? 1 : 0;
    case FastCmpOp::GE: return (lhs >= rhs) ? 1 : 0;
    case FastCmpOp::LE: return (lhs <= rhs) ? 1 : 0;
    case FastCmpOp::EQ: return (lhs == rhs) ? 1 : 0;
    case FastCmpOp::NE: return (lhs != rhs) ? 1 : 0;
  }
  return 0;
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
template <FastCmpOp Op>
__attribute__((always_inline, target("avx2"))) static inline __m256 fastCmpF32MaskAvx2(__m256 va, __m256 vb) {
  if constexpr (Op == FastCmpOp::LT) return _mm256_cmp_ps(va, vb, _CMP_LT_OQ);
  else if constexpr (Op == FastCmpOp::GT) return _mm256_cmp_ps(va, vb, _CMP_GT_OQ);
  else if constexpr (Op == FastCmpOp::GE) return _mm256_cmp_ps(va, vb, _CMP_GE_OQ);
  else if constexpr (Op == FastCmpOp::LE) return _mm256_cmp_ps(va, vb, _CMP_LE_OQ);
  else if constexpr (Op == FastCmpOp::EQ) return _mm256_cmp_ps(va, vb, _CMP_EQ_OQ);
  else return _mm256_cmp_ps(va, vb, _CMP_NEQ_UQ);
}

template <typename OutT, bool InvertBool>
__attribute__((always_inline, target("avx2"))) static inline void fastStoreCmpMask8Avx2(__m256 m, OutT* dst) {
  if constexpr (std::is_same<OutT, float>::value) {
    const __m256 vOne = _mm256_set1_ps(1.0f);
    const __m256 res = InvertBool ? _mm256_andnot_ps(m, vOne) : _mm256_and_ps(m, vOne);
    _mm256_storeu_ps(dst, res);
  } else if constexpr (std::is_same<OutT, int32_t>::value) {
    const __m256i mi = _mm256_castps_si256(m);
    const __m256i vOne = _mm256_set1_epi32(1);
    const __m256i res = InvertBool ? _mm256_andnot_si256(mi, vOne) : _mm256_and_si256(mi, vOne);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), res);
  } else if constexpr (std::is_same<OutT, int64_t>::value) {
    const __m256i mi = _mm256_castps_si256(m);
    const __m128i lo = _mm256_castsi256_si128(mi);
    const __m128i hi = _mm256_extracti128_si256(mi, 1);
    const __m256i lo64 = _mm256_cvtepi32_epi64(lo);
    const __m256i hi64 = _mm256_cvtepi32_epi64(hi);
    const __m256i vOne = _mm256_set1_epi64x(1);
    const __m256i rLo = InvertBool ? _mm256_andnot_si256(lo64, vOne) : _mm256_and_si256(lo64, vOne);
    const __m256i rHi = InvertBool ? _mm256_andnot_si256(hi64, vOne) : _mm256_and_si256(hi64, vOne);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), rLo);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 4), rHi);
  }
}

template <typename OutT, bool InvertBool, FastCmpOp Op>
__attribute__((target("avx2"))) static void fastCmpF32FlatAvx2(const float* __restrict__ a, const float* __restrict__ b,
                                                               OutT* __restrict__ z, LongType n) {
  LongType i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 m = fastCmpF32MaskAvx2<Op>(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
    fastStoreCmpMask8Avx2<OutT, InvertBool>(m, z + i);
  }
  for (; i < n; ++i) {
    uint8_t bit = 0;
    if constexpr (Op == FastCmpOp::LT) bit = (a[i] < b[i]) ? 1 : 0;
    else if constexpr (Op == FastCmpOp::GT) bit = (a[i] > b[i]) ? 1 : 0;
    else if constexpr (Op == FastCmpOp::GE) bit = (a[i] >= b[i]) ? 1 : 0;
    else if constexpr (Op == FastCmpOp::LE) bit = (a[i] <= b[i]) ? 1 : 0;
    else if constexpr (Op == FastCmpOp::EQ) bit = (a[i] == b[i]) ? 1 : 0;
    else bit = (a[i] != b[i]) ? 1 : 0;
    z[i] = static_cast<OutT>(InvertBool ? static_cast<uint8_t>(bit ^ 1u) : bit);
  }
}

template <typename OutT, bool InvertBool, FastCmpOp Op, bool ScalarOnRight>
__attribute__((target("avx2"))) static void fastCmpF32ScalarAvx2(const float* __restrict__ v, float s,
                                                                 OutT* __restrict__ z, LongType n) {
  const __m256 vs = _mm256_set1_ps(s);
  LongType i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 vv = _mm256_loadu_ps(v + i);
    const __m256 m = ScalarOnRight ? fastCmpF32MaskAvx2<Op>(vv, vs) : fastCmpF32MaskAvx2<Op>(vs, vv);
    fastStoreCmpMask8Avx2<OutT, InvertBool>(m, z + i);
  }
  for (; i < n; ++i) {
    const float lhs = ScalarOnRight ? v[i] : s;
    const float rhs = ScalarOnRight ? s : v[i];
    uint8_t bit = 0;
    if constexpr (Op == FastCmpOp::LT) bit = (lhs < rhs) ? 1 : 0;
    else if constexpr (Op == FastCmpOp::GT) bit = (lhs > rhs) ? 1 : 0;
    else if constexpr (Op == FastCmpOp::GE) bit = (lhs >= rhs) ? 1 : 0;
    else if constexpr (Op == FastCmpOp::LE) bit = (lhs <= rhs) ? 1 : 0;
    else if constexpr (Op == FastCmpOp::EQ) bit = (lhs == rhs) ? 1 : 0;
    else bit = (lhs != rhs) ? 1 : 0;
    z[i] = static_cast<OutT>(InvertBool ? static_cast<uint8_t>(bit ^ 1u) : bit);
  }
}
#elif defined(__aarch64__)
template <FastCmpOp Op>
static inline uint32x4_t fastCmpF32MaskNeon(float32x4_t va, float32x4_t vb) {
  if constexpr (Op == FastCmpOp::LT) return vcltq_f32(va, vb);
  else if constexpr (Op == FastCmpOp::GT) return vcgtq_f32(va, vb);
  else if constexpr (Op == FastCmpOp::GE) return vcgeq_f32(va, vb);
  else if constexpr (Op == FastCmpOp::LE) return vcleq_f32(va, vb);
  else if constexpr (Op == FastCmpOp::EQ) return vceqq_f32(va, vb);
  else return vmvnq_u32(vceqq_f32(va, vb));
}

template <typename OutT, bool InvertBool>
static inline void fastStoreCmpMask4Neon(uint32x4_t m, OutT* dst) {
  if constexpr (InvertBool) m = vmvnq_u32(m);
  if constexpr (std::is_same<OutT, float>::value) {
    vst1q_f32(dst, vbslq_f32(m, vdupq_n_f32(1.0f), vdupq_n_f32(0.0f)));
  } else if constexpr (std::is_same<OutT, int32_t>::value) {
    vst1q_s32(dst, vandq_s32(vreinterpretq_s32_u32(m), vdupq_n_s32(1)));
  } else if constexpr (std::is_same<OutT, int64_t>::value) {
    const int32x4_t ones = vandq_s32(vreinterpretq_s32_u32(m), vdupq_n_s32(1));
    vst1q_s64(dst, vmovl_s32(vget_low_s32(ones)));
    vst1q_s64(dst + 2, vmovl_s32(vget_high_s32(ones)));
  }
}

template <typename OutT, bool InvertBool, FastCmpOp Op>
static void fastCmpF32FlatNeon(const float* __restrict__ a, const float* __restrict__ b,
                               OutT* __restrict__ z, LongType n) {
  LongType i = 0;
  for (; i + 4 <= n; i += 4) {
    fastStoreCmpMask4Neon<OutT, InvertBool>(fastCmpF32MaskNeon<Op>(vld1q_f32(a + i), vld1q_f32(b + i)), z + i);
  }
  for (; i < n; ++i) {
    uint8_t bit = 0;
    if constexpr (Op == FastCmpOp::LT) bit = (a[i] < b[i]) ? 1 : 0;
    else if constexpr (Op == FastCmpOp::GT) bit = (a[i] > b[i]) ? 1 : 0;
    else if constexpr (Op == FastCmpOp::GE) bit = (a[i] >= b[i]) ? 1 : 0;
    else if constexpr (Op == FastCmpOp::LE) bit = (a[i] <= b[i]) ? 1 : 0;
    else if constexpr (Op == FastCmpOp::EQ) bit = (a[i] == b[i]) ? 1 : 0;
    else bit = (a[i] != b[i]) ? 1 : 0;
    z[i] = static_cast<OutT>(InvertBool ? static_cast<uint8_t>(bit ^ 1u) : bit);
  }
}

template <typename OutT, bool InvertBool, FastCmpOp Op, bool ScalarOnRight>
static void fastCmpF32ScalarNeon(const float* __restrict__ v, float s, OutT* __restrict__ z, LongType n) {
  const float32x4_t vs = vdupq_n_f32(s);
  LongType i = 0;
  for (; i + 4 <= n; i += 4) {
    const float32x4_t vv = vld1q_f32(v + i);
    const uint32x4_t m = ScalarOnRight ? fastCmpF32MaskNeon<Op>(vv, vs) : fastCmpF32MaskNeon<Op>(vs, vv);
    fastStoreCmpMask4Neon<OutT, InvertBool>(m, z + i);
  }
  for (; i < n; ++i) {
    const float lhs = ScalarOnRight ? v[i] : s;
    const float rhs = ScalarOnRight ? s : v[i];
    uint8_t bit = 0;
    if constexpr (Op == FastCmpOp::LT) bit = (lhs < rhs) ? 1 : 0;
    else if constexpr (Op == FastCmpOp::GT) bit = (lhs > rhs) ? 1 : 0;
    else if constexpr (Op == FastCmpOp::GE) bit = (lhs >= rhs) ? 1 : 0;
    else if constexpr (Op == FastCmpOp::LE) bit = (lhs <= rhs) ? 1 : 0;
    else if constexpr (Op == FastCmpOp::EQ) bit = (lhs == rhs) ? 1 : 0;
    else bit = (lhs != rhs) ? 1 : 0;
    z[i] = static_cast<OutT>(InvertBool ? static_cast<uint8_t>(bit ^ 1u) : bit);
  }
}
#endif

template <typename T, typename OutT, bool InvertBool, FastCmpOp Op>
static void runFastCmpOutLoopTyped(const T* __restrict__ a, const T* __restrict__ b, OutT* __restrict__ z,
                                   LongType zLen, FastBinMode mode, LongType mid, LongType inner) {
  constexpr bool kSimdF32 = std::is_same<T, float>::value &&
                            (std::is_same<OutT, float>::value || std::is_same<OutT, int64_t>::value ||
                             std::is_same<OutT, int32_t>::value);
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2 = __builtin_cpu_supports("avx2");
#endif
  auto cmpBit = [](T lhs, T rhs) -> uint8_t {
    if constexpr (Op == FastCmpOp::LT) return (lhs < rhs) ? 1 : 0;
    else if constexpr (Op == FastCmpOp::GT) return (lhs > rhs) ? 1 : 0;
    else if constexpr (Op == FastCmpOp::GE) return (lhs >= rhs) ? 1 : 0;
    else if constexpr (Op == FastCmpOp::LE) return (lhs <= rhs) ? 1 : 0;
    else if constexpr (Op == FastCmpOp::EQ) return (lhs == rhs) ? 1 : 0;
    else return (lhs != rhs) ? 1 : 0;
  };
  auto writeVal = [&](T lhs, T rhs) -> OutT {
    const uint8_t bit = cmpBit(lhs, rhs);
    const uint8_t v = InvertBool ? static_cast<uint8_t>(bit ^ 1u) : bit;
    return static_cast<OutT>(v);
  };
  if (mode == FastBinMode::FLAT) {
    runFastFlatParallel(zLen, 131072, 65536, [&](LongType s0, LongType s1) {
      if constexpr (kSimdF32) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (useAvx2) { fastCmpF32FlatAvx2<OutT, InvertBool, Op>(a + s0, b + s0, z + s0, s1 - s0); return; }
#elif defined(__aarch64__)
        fastCmpF32FlatNeon<OutT, InvertBool, Op>(a + s0, b + s0, z + s0, s1 - s0); return;
#endif
      }
      for (LongType i = s0; i < s1; ++i) z[i] = writeVal(a[i], b[i]);
    });
    return;
  }
  if (mode == FastBinMode::SCALAR_B) {
    const T bs = b[0];
    runFastFlatParallel(zLen, 131072, 65536, [&](LongType s0, LongType s1) {
      if constexpr (kSimdF32) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (useAvx2) { fastCmpF32ScalarAvx2<OutT, InvertBool, Op, true>(a + s0, bs, z + s0, s1 - s0); return; }
#elif defined(__aarch64__)
        fastCmpF32ScalarNeon<OutT, InvertBool, Op, true>(a + s0, bs, z + s0, s1 - s0); return;
#endif
      }
      for (LongType i = s0; i < s1; ++i) z[i] = writeVal(a[i], bs);
    });
    return;
  }
  if (mode == FastBinMode::SCALAR_A) {
    const T as = a[0];
    runFastFlatParallel(zLen, 131072, 65536, [&](LongType s0, LongType s1) {
      if constexpr (kSimdF32) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (useAvx2) { fastCmpF32ScalarAvx2<OutT, InvertBool, Op, false>(b + s0, as, z + s0, s1 - s0); return; }
#elif defined(__aarch64__)
        fastCmpF32ScalarNeon<OutT, InvertBool, Op, false>(b + s0, as, z + s0, s1 - s0); return;
#endif
      }
      for (LongType i = s0; i < s1; ++i) z[i] = writeVal(as, b[i]);
    });
    return;
  }
  const LongType numRows = zLen / inner;
  runFastRowsParallel(numRows, zLen, 131072, 65536, [&](LongType r0, LongType r1) {
    for (LongType r = r0; r < r1; ++r) {
      const LongType off = r * inner;
      if (mode == FastBinMode::ROW_CONST_B) {
        const T bs = b[r % mid];
        if constexpr (kSimdF32) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
          if (useAvx2) { fastCmpF32ScalarAvx2<OutT, InvertBool, Op, true>(a + off, bs, z + off, inner); continue; }
#elif defined(__aarch64__)
          fastCmpF32ScalarNeon<OutT, InvertBool, Op, true>(a + off, bs, z + off, inner); continue;
#endif
        }
        for (LongType j = 0; j < inner; ++j) z[off + j] = writeVal(a[off + j], bs);
      } else if (mode == FastBinMode::LAST_AXIS_B) {
        if constexpr (kSimdF32) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
          if (useAvx2) { fastCmpF32FlatAvx2<OutT, InvertBool, Op>(a + off, b, z + off, inner); continue; }
#elif defined(__aarch64__)
          fastCmpF32FlatNeon<OutT, InvertBool, Op>(a + off, b, z + off, inner); continue;
#endif
        }
        for (LongType j = 0; j < inner; ++j) z[off + j] = writeVal(a[off + j], b[j]);
      } else if (mode == FastBinMode::ROW_CONST_A) {
        const T as = a[r % mid];
        if constexpr (kSimdF32) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
          if (useAvx2) { fastCmpF32ScalarAvx2<OutT, InvertBool, Op, false>(b + off, as, z + off, inner); continue; }
#elif defined(__aarch64__)
          fastCmpF32ScalarNeon<OutT, InvertBool, Op, false>(b + off, as, z + off, inner); continue;
#endif
        }
        for (LongType j = 0; j < inner; ++j) z[off + j] = writeVal(as, b[off + j]);
      } else {
        if constexpr (kSimdF32) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
          if (useAvx2) { fastCmpF32FlatAvx2<OutT, InvertBool, Op>(a, b + off, z + off, inner); continue; }
#elif defined(__aarch64__)
          fastCmpF32FlatNeon<OutT, InvertBool, Op>(a, b + off, z + off, inner); continue;
#endif
        }
        for (LongType j = 0; j < inner; ++j) z[off + j] = writeVal(a[j], b[off + j]);
      }
    }
  });
}

template <typename T, typename OutT, bool InvertBool>
static void runFastCmpOutTyped(const T* a, const T* b, OutT* z, LongType zLen, FastCmpOp op, FastBinMode mode,
                               LongType mid, LongType inner) {
  switch (op) {
    case FastCmpOp::LT: runFastCmpOutLoopTyped<T, OutT, InvertBool, FastCmpOp::LT>(a, b, z, zLen, mode, mid, inner); return;
    case FastCmpOp::GT: runFastCmpOutLoopTyped<T, OutT, InvertBool, FastCmpOp::GT>(a, b, z, zLen, mode, mid, inner); return;
    case FastCmpOp::GE: runFastCmpOutLoopTyped<T, OutT, InvertBool, FastCmpOp::GE>(a, b, z, zLen, mode, mid, inner); return;
    case FastCmpOp::LE: runFastCmpOutLoopTyped<T, OutT, InvertBool, FastCmpOp::LE>(a, b, z, zLen, mode, mid, inner); return;
    case FastCmpOp::EQ: runFastCmpOutLoopTyped<T, OutT, InvertBool, FastCmpOp::EQ>(a, b, z, zLen, mode, mid, inner); return;
    case FastCmpOp::NE: runFastCmpOutLoopTyped<T, OutT, InvertBool, FastCmpOp::NE>(a, b, z, zLen, mode, mid, inner); return;
  }
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
__attribute__((target("avx2,fma"))) static void fastIstftSin6RangeAvx2Fma(const float* magA, const float* magB,
                                                                           const float* x1A, const float* x1B,
                                                                           float* re, float* im, LongType n) {
  const bool sameX1 = (x1A == x1B);
  LongType i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256 vmagA = _mm256_loadu_ps(magA + i);
    __m256 vmagB = (magB == magA) ? vmagA : _mm256_loadu_ps(magB + i);
    __m256 vx1A = _mm256_loadu_ps(x1A + i);
    __m256 vpA, vdummy;
    avx2SinCosF32(vx1A, vpA, vdummy);
    if (sameX1) {
      __m256 vs, vc;
      avx2SinCosF32(vpA, vs, vc);
      _mm256_storeu_ps(re + i, _mm256_mul_ps(vmagA, vc));
      _mm256_storeu_ps(im + i, _mm256_mul_ps(vmagB, vs));
    } else {
      __m256 vsA, vcA, vpB, vsB, vcB;
      avx2SinCosF32(vpA, vsA, vcA);
      avx2SinCosF32(_mm256_loadu_ps(x1B + i), vpB, vdummy);
      avx2SinCosF32(vpB, vsB, vcB);
      _mm256_storeu_ps(re + i, _mm256_mul_ps(vmagA, vcA));
      _mm256_storeu_ps(im + i, _mm256_mul_ps(vmagB, vsB));
    }
  }
  for (; i < n; ++i) {
    const float pA = std::sin(x1A[i]);
    const float pB = sameX1 ? pA : std::sin(x1B[i]);
    re[i] = magA[i] * std::cos(pA);
    im[i] = magB[i] * std::sin(pB);
  }
}
#elif defined(__aarch64__)
static void fastIstftSin6RangeNeon(const float* magA, const float* magB, const float* x1A, const float* x1B,
                                   float* re, float* im, LongType n) {
  const bool sameX1 = (x1A == x1B);
  LongType i = 0;
  for (; i + 4 <= n; i += 4) {
    float32x4_t vmagA = vld1q_f32(magA + i);
    float32x4_t vmagB = (magB == magA) ? vmagA : vld1q_f32(magB + i);
    float32x4_t vx1A = vld1q_f32(x1A + i);
    float32x4_t vpA, vdummy;
    neonSinCosF32(vx1A, vpA, vdummy);
    if (sameX1) {
      float32x4_t vs, vc;
      neonSinCosF32(vpA, vs, vc);
      vst1q_f32(re + i, vmulq_f32(vmagA, vc));
      vst1q_f32(im + i, vmulq_f32(vmagB, vs));
    } else {
      float32x4_t vsA, vcA, vpB, vsB, vcB;
      neonSinCosF32(vpA, vsA, vcA);
      neonSinCosF32(vld1q_f32(x1B + i), vpB, vdummy);
      neonSinCosF32(vpB, vsB, vcB);
      vst1q_f32(re + i, vmulq_f32(vmagA, vcA));
      vst1q_f32(im + i, vmulq_f32(vmagB, vsB));
    }
  }
  for (; i < n; ++i) {
    const float pA = std::sin(x1A[i]);
    const float pB = sameX1 ? pA : std::sin(x1B[i]);
    re[i] = magA[i] * std::cos(pA);
    im[i] = magB[i] * std::sin(pB);
  }
}
#endif

static void runFastIstftSin6F32(const float* magA, const float* magB, const float* x1A, const float* x1B,
                                float* re, float* im, LongType len) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2Fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  constexpr bool useAvx2Fma = false;
#endif
  runFastFlatParallel(len, 8192, 4096, [&](LongType s0, LongType s1) {
    const LongType n = s1 - s0;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2Fma) {
      fastIstftSin6RangeAvx2Fma(magA + s0, magB + s0, x1A + s0, x1B + s0, re + s0, im + s0, n);
      return;
    }
#elif defined(__aarch64__)
    (void)useAvx2Fma;
    fastIstftSin6RangeNeon(magA + s0, magB + s0, x1A + s0, x1B + s0, re + s0, im + s0, n);
    return;
#else
    (void)useAvx2Fma;
#endif
    const bool sameX1 = (x1A == x1B);
    for (LongType i = 0; i < n; ++i) {
      const float pA = std::sin(x1A[s0 + i]);
      const float pB = sameX1 ? pA : std::sin(x1B[s0 + i]);
      re[s0 + i] = magA[s0 + i] * std::cos(pA);
      im[s0 + i] = magB[s0 + i] * std::sin(pB);
    }
  });
}

template <typename SrcT, typename DstT>
static void runFastCastTyped(const SrcT* src, DstT* dst, LongType len) {
  runFastFlatParallel(len, 131072, 65536, [&](LongType s0, LongType s1) {
    for (LongType i = s0; i < s1; ++i) {
      if constexpr (std::is_same<DstT, uint8_t>::value) {
        dst[i] = (src[i] != static_cast<SrcT>(0)) ? 1 : 0;
      } else if constexpr (std::is_same<SrcT, uint8_t>::value) {
        dst[i] = (src[i] != 0) ? static_cast<DstT>(1) : static_cast<DstT>(0);
      } else {
        dst[i] = static_cast<DstT>(src[i]);
      }
    }
  });
}

static bool dispatchFastCast(NDArray* srcArr, NDArray* dstArr) {
  const DataType sdt = srcArr->dataType();
  const DataType ddt = dstArr->dataType();
  const LongType len = dstArr->lengthOf();
  const void* sp = srcArr->bufferWithOffset(0);
  void* dp = dstArr->bufferWithOffset(0);
  if (sdt == ddt) {
    if (sp != dp) std::memcpy(dp, sp, static_cast<size_t>(len) * DataTypeUtils::sizeOfElement(sdt));
    return true;
  }
  auto castFrom = [&](auto* srcPtr) -> bool {
    using SrcT = typename std::remove_const<typename std::remove_pointer<decltype(srcPtr)>::type>::type;
    if (ddt == DataType::FLOAT32) { runFastCastTyped<SrcT, float>(srcPtr, static_cast<float*>(dp), len); return true; }
    if (ddt == DataType::INT64) { runFastCastTyped<SrcT, int64_t>(srcPtr, static_cast<int64_t*>(dp), len); return true; }
    if (ddt == DataType::INT32) { runFastCastTyped<SrcT, int32_t>(srcPtr, static_cast<int32_t*>(dp), len); return true; }
    if (ddt == DataType::BOOL) { runFastCastTyped<SrcT, uint8_t>(srcPtr, static_cast<uint8_t*>(dp), len); return true; }
    return false;
  };
  if (sdt == DataType::FLOAT32) return castFrom(static_cast<const float*>(sp));
  if (sdt == DataType::INT64) return castFrom(static_cast<const int64_t*>(sp));
  if (sdt == DataType::INT32) return castFrom(static_cast<const int32_t*>(sp));
  if (sdt == DataType::BOOL) return castFrom(static_cast<const uint8_t*>(sp));
  return false;
}

template <typename T>
static void runFastWhereGeneralTyped(const uint8_t* cond, FastBinMode cMode, LongType cMid, const T* x,
                                     FastBinMode xMode, LongType xMid, const T* y, FastBinMode yMode, LongType yMid,
                                     T* z, LongType zLen, LongType inner) {
  const LongType numRows = zLen / inner;
  runFastRowsParallel(numRows, zLen, 131072, 65536, [&](LongType r0, LongType r1) {
    for (LongType r = r0; r < r1; ++r) {
      const LongType off = r * inner;
      const bool cSc = (cMode == FastBinMode::SCALAR_B || cMode == FastBinMode::ROW_CONST_B);
      const uint8_t cS = (cMode == FastBinMode::SCALAR_B) ? cond[0]
                         : ((cMode == FastBinMode::ROW_CONST_B) ? cond[r % cMid] : 0);
      const uint8_t* cp = (cMode == FastBinMode::FLAT) ? (cond + off)
                          : ((cMode == FastBinMode::LAST_AXIS_B) ? cond : nullptr);
      const bool xSc = (xMode == FastBinMode::SCALAR_B || xMode == FastBinMode::ROW_CONST_B);
      const T xS = (xMode == FastBinMode::SCALAR_B) ? x[0]
                   : ((xMode == FastBinMode::ROW_CONST_B) ? x[r % xMid] : static_cast<T>(0));
      const T* xp = (xMode == FastBinMode::FLAT) ? (x + off) : ((xMode == FastBinMode::LAST_AXIS_B) ? x : nullptr);
      const bool ySc = (yMode == FastBinMode::SCALAR_B || yMode == FastBinMode::ROW_CONST_B);
      const T yS = (yMode == FastBinMode::SCALAR_B) ? y[0]
                   : ((yMode == FastBinMode::ROW_CONST_B) ? y[r % yMid] : static_cast<T>(0));
      const T* yp = (yMode == FastBinMode::FLAT) ? (y + off) : ((yMode == FastBinMode::LAST_AXIS_B) ? y : nullptr);
      T* zp = z + off;
      if (cSc) {
        if (cS != 0) {
          if (xSc) std::fill_n(zp, static_cast<size_t>(inner), xS);
          else if (xp != zp) std::memcpy(zp, xp, static_cast<size_t>(inner) * sizeof(T));
        } else {
          if (ySc) std::fill_n(zp, static_cast<size_t>(inner), yS);
          else if (yp != zp) std::memcpy(zp, yp, static_cast<size_t>(inner) * sizeof(T));
        }
      } else {
        for (LongType j = 0; j < inner; ++j) {
          zp[j] = (cp[j] != 0) ? (xSc ? xS : xp[j]) : (ySc ? yS : yp[j]);
        }
      }
    }
  });
}

// Host arch/cpu/ISA/fp16/bf16 detection and the host class's capability facts
// are shared with CpuIRBuilder's kEngineCpuMlir profile
// (kernelspec::applyHostCpuDeviceFacts): one program id is one host thread
// (CpuKernelLauncher dispatches program ids over sd::Threads, not a
// device-side warp/wavefront), so no cross-lane collective hardware and no
// atomic, and FLOAT32 / DOUBLE are the matrix-unit types because both run
// through the FMA/dot lowering TritonCpuTarget selects (createConvertDotToFMA).
// A TILED_DOT contraction is held to MatmulContractionBound, not one
// accumulation order (ADR-0155 section 8), so that lowering realizes it like
// any other lane's dot.
kernelspec::DeviceProfile buildTritonCpuDeviceProfile() {
  kernelspec::DeviceProfile profile;
  profile.engine = kernelspec::kEngineTriton;
  profile.ordinal = kTritonCpuDeviceOrdinal;
  profile.maxFusedOps = kMaxRangeOps;
  profile.positionsPerProgram = kPositionsPerProgram;

  const HostCpuFacts facts = detectHostCpuFacts();
  // The pipeline's host-feature decisions (dot -> FMA, bf16 promote/decompose,
  // TritonCpuTarget::pipelineFeatures) change the compiled code, so they are
  // part of the device identity (profileKey): an artifact built under one
  // feature set is never reused on a host that would compile differently.
  profile.deviceId = "cpu:" + facts.arch + ":" + facts.cpu + ":triton-cpu:" +
                     TritonCpuTarget::pipelineFeatures().identity;
  profile.acceleratorName = "host CPU (triton-cpu JIT)";
  applyHostCpuFacts(facts, kernelspec::HostCpuLane::TRITON_CPU, profile);
  return profile;
}

// The triton-cpu implementation of TritonSegmentPlanner.h's primitive seam.
// Resolves to the one host device (validating, rather than ignoring, a
// slot's own targetDeviceId -- see resolveCompileDevice's own comment),
// reads an array's storage through its host pointer (the same pointer the
// compiled kernel's argument table carries, since triton-cpu has no
// device/host split), and defers RUNTIME_STATE admission to the existing
// per-stage bind this file already performs once a range's stages are
// emitted (rebaseScratchAndBindRuntimeState, called from obtainProgram
// below) -- triton-cpu's binding needs the emitted stage's own argument
// list (dtype/shape/strides to validate against the central descriptor),
// which is available only after the stages are emitted, i.e. after dispatch.
class TritonCpuPlanningTarget : public TritonPlanningTarget {
 public:
  std::string resolveCompileDevice(int requestedDeviceId, int& resolvedDeviceId) override {
    if (requestedDeviceId >= 0 && requestedDeviceId != kTritonCpuDeviceOrdinal)
      return "target device " + std::to_string(requestedDeviceId) + " is outside CPU Triton device count 1";
    resolvedDeviceId = kTritonCpuDeviceOrdinal;
    return "";
  }

  void* storagePointer(DataBuffer* buffer) const override {
    return buffer != nullptr ? buffer->primary() : nullptr;
  }

  std::string admitRuntimeState(const kernelspec::RowDispatch& /*dispatch*/, int /*slotIndex*/) override {
    return "";
  }
};

// This backend's kernelspec::DynamicExtentCountReader. The compiled stages run
// synchronously on the calling thread (CpuKernelLauncher::launch returns only
// after every program id has finished), so the kept count a compaction step
// published is already in that invocation's host scratch when
// executeCompiledSegment reads it -- while those bytes are alive, since they
// die with the invocation. The reader therefore carries counts that were read
// there; it waits on nothing and queries no device. A slot with no recorded
// count fails the readback, so shrinkDataDependentOutputs reports it instead of
// guessing an extent.
class TritonCpuCompactionCountReader : public kernelspec::DynamicExtentCountReader {
 public:
  void record(int slotIndex, LongType count) { entries_.push_back(Entry{slotIndex, true, count, std::string()}); }

  void recordFailure(int slotIndex, std::string reason) {
    entries_.push_back(Entry{slotIndex, false, 0, std::move(reason)});
  }

  bool readBackCount(int slotIndex, const kernelspec::CoordinateCompactionContract& /*contract*/, void* /*stream*/,
                     LongType& outCount, std::string& reason) override {
    for (const Entry& entry : entries_) {
      if (entry.slotIndex != slotIndex) continue;
      if (!entry.valid) {
        reason = entry.reason;
        return false;
      }
      outCount = entry.count;
      return true;
    }
    reason = "no compaction-total readback was recorded for data-dependent slot " + std::to_string(slotIndex);
    return false;
  }

 private:
  struct Entry {
    int slotIndex;
    bool valid;
    LongType count;
    std::string reason;
  };
  std::vector<Entry> entries_;
};

}  // namespace

TritonCpuGraphBackend& TritonCpuGraphBackend::getInstance() {
  // Immortal heap singleton (matching MLIREngine, OpenVinoGraphBackend,
  // OneDnnGraphBackend, MlirCpuGraphBackend): destroying cached
  // mlir::ExecutionEngine instances during __cxa_finalize races with libLLVM
  // static teardown (SelectionDAGBuilder assertion / GDBJIT deadlock).
  static TritonCpuGraphBackend* instance = new TritonCpuGraphBackend();
  return *instance;
}

// Triton CPU's readiness is established here, at backend init, exactly the
// way TritonGraphBackend's constructor comment describes for GPU: a ready
// pipeline registers one DeviceProfile; a pipeline that is not ready
// registers none, so central admission declines every slot with "no
// DeviceProfile registered for triton device 0" -- never a silent skip.
//
// Availability (isAvailable()) is NOT this registration alone: it is
// runSelfCheck()'s result,
// a real compile-and-execute of one canonical kernel through this exact
// pipeline and launcher, verified against a reference value. A process
// where TritonCpuTarget::isReady() passes (the dialect loads) but the
// pass pipeline or JIT is broken registers the profile (so diagnostics can
// name it) but leaves selfCheckPassed_ false, so GraphBackendResolver still
// declines it -- admission == build.
TritonCpuGraphBackend::TritonCpuGraphBackend() {
  if (TritonCpuTarget::isReady()) {
    kernelspec::registerDeviceProfile(kernelspec::kEngineTriton, buildTritonCpuDeviceProfile());
  }
  selfCheckPassed_ = runSelfCheck();
}

TritonCpuGraphBackend::~TritonCpuGraphBackend() { invalidateCache(); }

bool TritonCpuGraphBackend::isResolvable(const GraphBackendRequest& request) const {
  // Every Triton CPU kernel is generated and JIT-linked at run time (no shipped-
  // artifact tier): a bundle-only request is never this backend's.
  if (!request.runtimeCompilationAllowed) return false;
  return request.executionMode == GraphExecutionMode::GEM_TRITON ||
         request.executionMode == GraphExecutionMode::GEM_AUTO;
}

int TritonCpuGraphBackend::resolutionPriority(const GraphBackendRequest& request) const {
  // AUTO on a host CPU tries OpenVINO (600) first, then Triton CPU, then OneDNN Graph (500).
  // GEM_TRITON still selects Triton CPU outright.
  return request.executionMode == GraphExecutionMode::GEM_TRITON ? 1000 : 550;
}

GraphBackendPlanningPolicy TritonCpuGraphBackend::planningPolicy(const GraphBackendRequest& request) const {
  auto policy = GraphBackend::planningPolicy(request);
  // DIRECT_COMPILED (original task step 4), not PLATFORM_REPLAY_REQUIRED:
  // there is no CUDA-graph-style replay handle to wrap on a host CPU --
  // executeSegment() runs the compiled kernel chain directly every call,
  // the same artifact kind OpenVINO's CPU backend already uses.
  policy.artifactKind = GraphBackendArtifactKind::DIRECT_COMPILED;
  // No capability partitioning, as for TritonGraphBackend: central admission
  // answers per slot, and obtainProgram already partitions at those slots
  // INSIDE one segment (planCompileSegment's compiled ranges plus native
  // schedule steps run through the plan's NativeSlotExecutor). Partitioning
  // at the plan level instead cut a segment before every slot the lane
  // declines, and in a compile-required mode took each declined slot out of
  // the segment altogether.
  // The Triton lane's tables size data-dependent output extents
  // (kernelspec::LaneTableTraits::dataDependentExtents, set by
  // sizingDataDependentExtents() in TritonKernelExprLane.cpp's
  // tritonKernelLane()), so central admission takes a compaction dispatch
  // (where/where_np coordinates, unique, unique_with_counts, listdiff) onto
  // this engine; the two must agree. The resizer-carrying executeSegment
  // overload keeps that admission == build: it grows every data-dependent
  // output of the segment to the upper bound the compiled kernel addresses,
  // launches, and narrows each one to the kept count the launch published in
  // this invocation's host scratch. The plain executeSegment overload
  // declines such a segment.
  policy.supportsDataDependentExtents = true;
  // planCompileSegment cuts every candidate range at a rangeStorageHazard on
  // the live slot storage and runs each declined slot as its own ordered range,
  // matching TritonGraphBackend and VulkanGraphBackend so warmup buffer coloring
  // can reuse dead storage across layers instead of collapsing the segment into one unit.
  policy.partitionsRangesByLiveStorage = true;
  return policy;
}

GraphBackendExecutionPolicy TritonCpuGraphBackend::executionPolicy(const GraphBackendRequest& request) const {
  (void)request;
  return {};
}

// Segment admission: the shared Triton mixed-segment rule (see the header).

std::string TritonCpuGraphBackend::segmentRejection(const GraphBackendRequest& request, NativeSlot* slots,
                                                    int start, int end) {
  return tritonMixedSegmentRejection(*this, request, slots, start, end);
}

bool TritonCpuGraphBackend::canResolveSegment(const GraphBackendRequest& request, NativeSlot* slots, int start,
                                              int end) {
  return segmentRejection(request, slots, start, end).empty();
}

bool TritonCpuGraphBackend::canFuseSegment(NativeSlot* slots, int start, int end) {
  // Request-free (legacy) admission: an execution-mode-free request whose
  // consumers past the range are unknown, as GraphBackend's default builds it.
  GraphBackendRequest request{};
  return segmentRejection(request, slots, start, end).empty();
}

// The P0 correctness self-check builds one minimal TTIR module BY HAND --
// not through kernelspec::dispatchSlot /
// emitTritonStages, deliberately, because this checks the INFRASTRUCTURE
// (pass pipeline + JIT + host launcher), the same thing
// TritonIRBuilder::createMlirContext() is pure infrastructure for, not an
// op emitter route KernelSpec should own. Every real op this backend ever
// runs still goes through the one shared dispatcher/emitter path
// (compileSegment above); this function never substitutes for that.
//
// The kernel: tt.func(argTable: !tt.ptr<i64,1>, n: i32) loads 3 pointers out
// of the 3-entry table (the same addptr+load+inttoptr sequence
// TritonExprLane::bindSlot emits for every real kernel's argument table),
// scalar-loads f32 from table[0]/table[1], adds them, and scalar-stores the
// result to table[2]. gridX=1, one program, no mask/loop needed.
bool TritonCpuGraphBackend::runSelfCheck() {
  if (!TritonCpuTarget::isReady()) {
    DSP_DIAG(BACKEND, "TritonCpuGraphBackend::runSelfCheck: TritonCpuTarget::isReady() failed; "
              "skipping the compile+execute self-check");
    return false;
  }

  mlir::MLIRContext* context = TritonIRBuilder::createMlirContext();
  bool ok = false;
  {
    mlir::OpBuilder builder(context);
    const mlir::Location loc = builder.getUnknownLoc();
    mlir::ModuleOp module = mlir::ModuleOp::create(loc);
    builder.setInsertionPointToStart(module.getBody());

    const mlir::Type i64Type = builder.getI64Type();
    const mlir::Type f32Type = builder.getF32Type();
    const mlir::Type tableType = mlir::triton::PointerType::get(i64Type, 1);
    const mlir::Type countType = builder.getI32Type();
    const mlir::Type f32PtrType = mlir::triton::PointerType::get(f32Type, 1);

    auto function = builder.create<mlir::triton::FuncOp>(loc, "triton_cpu_selfcheck_add",
                                                          builder.getFunctionType({tableType, countType}, {}));
    function.setPublic();
    mlir::Block* entry = function.addEntryBlock();
    builder.setInsertionPointToStart(entry);
    const mlir::Value argumentTable = entry->getArgument(0);

    // table[i] -> a real f32* (the same sequence bindSlot uses for every
    // real kernel's argument table: addptr into the i64 table, load the
    // i64, int_to_ptr-cast it to the argument's real pointer type).
    auto tableEntry = [&](int64_t i) -> mlir::Value {
      const mlir::Value index = builder.create<mlir::arith::ConstantIntOp>(loc, i, 64);
      const mlir::Value entryPtr =
          builder.create<mlir::triton::AddPtrOp>(loc, argumentTable.getType(), argumentTable, index);
      const mlir::Value raw = builder.create<mlir::triton::LoadOp>(
          loc, entryPtr, mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL,
          /*isVolatile=*/false);
      return builder.create<mlir::triton::IntToPtrOp>(loc, f32PtrType, raw);
    };
    const mlir::Value ptrA = tableEntry(0);
    const mlir::Value ptrB = tableEntry(1);
    const mlir::Value ptrOut = tableEntry(2);

    const mlir::Value a = builder.create<mlir::triton::LoadOp>(loc, ptrA, mlir::triton::CacheModifier::NONE,
                                                                mlir::triton::EvictionPolicy::NORMAL,
                                                                /*isVolatile=*/false);
    const mlir::Value b = builder.create<mlir::triton::LoadOp>(loc, ptrB, mlir::triton::CacheModifier::NONE,
                                                                mlir::triton::EvictionPolicy::NORMAL,
                                                                /*isVolatile=*/false);
    const mlir::Value sum = builder.create<mlir::arith::AddFOp>(loc, a, b);
    builder.create<mlir::triton::StoreOp>(loc, ptrOut, sum, mlir::triton::CacheModifier::NONE,
                                          mlir::triton::EvictionPolicy::NORMAL);
    builder.create<mlir::triton::ReturnOp>(loc);

    if (mlir::failed(mlir::verify(module))) {
      DSP_DIAG(BACKEND, "TritonCpuGraphBackend::runSelfCheck: hand-built self-check module failed verification");
    } else {
      TritonCpuKernel kernel = TritonCpuTarget::compile(module, "triton_cpu_selfcheck_add");
      if (!kernel.isValid()) {
        DSP_DIAG(BACKEND, "TritonCpuGraphBackend::runSelfCheck: self-check kernel failed to compile/JIT");
      } else {
        float a_val = 1.5f, b_val = 2.5f, out_val = 0.0f;
        int64_t table[3] = {reinterpret_cast<int64_t>(&a_val), reinterpret_cast<int64_t>(&b_val),
                            reinterpret_cast<int64_t>(&out_val)};
        if (!CpuKernelLauncher::launch(kernel, table, 0, 1)) {
          DSP_DIAG(BACKEND, "TritonCpuGraphBackend::runSelfCheck: CpuKernelLauncher::launch failed");
        } else if (out_val != 4.0f) {
          DSP_DIAG(BACKEND,
                   "TritonCpuGraphBackend::runSelfCheck: wrong result (expected 4.0, got %f) -- "
                   "pipeline or launcher is miscompiling",
                   static_cast<double>(out_val));
        } else {
          ok = true;
          DSP_DIAG(BACKEND, "TritonCpuGraphBackend::runSelfCheck: PASSED (1.5 + 2.5 = %f)",
                   static_cast<double>(out_val));
        }
      }
    }
  }
  delete context;
  return ok;
}

// The emitted stages bake every member operand's dtype, extents and strides --
// segment-internal intermediates included -- which the plan shape key in the
// same SegmentCacheKey does not state (kernelspec/SegmentEmissionIdentity.h).
// This used to hash only the boundary-input dtypes the shape key already
// covers, and classified a source as boundary by comparing its output-slot
// index against the range's slot indices, two different index spaces. Now a
// thin forward to the one shared definition (GraphBackendCommon.h) Triton GPU
// calls too -- the two class-static methods had drifted into identical bodies.
size_t TritonCpuGraphBackend::computeSegInternalDtypeHash(NativeSlot* slots, int startSlot, int endSlot,
                                                          NDArray** externalInputs, int numExternalInputs,
                                                          NDArray** outputSlots, int totalOutputSlots) {
  return ::sd::graph::computeSegInternalDtypeHash(slots, startSlot, endSlot, externalInputs, numExternalInputs,
                                                   outputSlots, totalOutputSlots);
}

// The shape key is the plan's key for this compile (compileSegment's
// shapeKey argument, which the plan marks compiled only after lowering
// returns) or, at execution, the key the segment's own artifacts were built
// for -- never shapeKeyState.compiledShapeKey read during compileSegment,
// which still holds the previous key there.
TritonCpuGraphBackend::SegmentCacheKey TritonCpuGraphBackend::makeCacheKey(
    GraphSegment& seg, LongType shapeKey, NativeSlot* slots, NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots) const {
  SegmentCacheKey key;
  key.startSlot = seg.def.startSlot;
  key.endSlot = seg.def.endSlot;
  key.shapeKey = shapeKey;
  key.segInternalDtypeHash = computeSegInternalDtypeHash(slots, seg.def.startSlot, seg.def.endSlot, externalInputs,
                                                         numExternalInputs, outputSlots, totalOutputSlots);
  // The epoch the program is planned under: the planner's compiled/native
  // partition follows the Triton compile scope and the routing policy.
  key.dispatchFingerprint = config::DispatchEpoch::getInstance().fingerprint();
  return key;
}

// No plan request (a direct compile outside plan lowering): the same compile on a request that
// carries the slot table alone, so a keyed external operand is described from the live arrays
// that caller holds host-current. The request is unpinned, so the default compile scope applies;
// a caller that admitted under a pin (KernelPrimitiveLaneProbe) compiles with that request instead.
bool TritonCpuGraphBackend::compileSegment(GraphSegment& seg, NativeSlot* slots, NDArray** externalInputs,
                                           int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                                           LongType shapeKey, int totalSlots, int* requestedOutputSlotIndices,
                                           int numRequestedOutputs) {
  GraphBackendRequest request{};
  request.totalSlots = totalSlots;
  request.requestedOutputSlotIndices = requestedOutputSlotIndices;
  request.numRequestedOutputs = numRequestedOutputs;
  return compileSegment(request, seg, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                        shapeKey, totalSlots, requestedOutputSlotIndices, numRequestedOutputs);
}

bool TritonCpuGraphBackend::compileSegment(const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
                                           NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                                           int totalOutputSlots, LongType shapeKey, int totalSlots,
                                           int* requestedOutputSlotIndices, int numRequestedOutputs) {
  auto failSegment = [&](const std::string& reason, bool admitted) -> bool {
    std::vector<CompilationAuditEntry> failedAudit;
    for (int s = seg.def.startSlot; s <= seg.def.endSlot; ++s) {
      CompilationAuditEntry entry;
      entry.slotIndex = s;
      entry.opName = slots[s].ident.opName;
      entry.wasCompiled = false;
      entry.isNativeHandled = false;
      entry.reason = reason;
      failedAudit.push_back(std::move(entry));
    }
    {
      std::lock_guard<std::mutex> lock(cacheMtx_);
      lastCompilationAudit_ = failedAudit;
    }
    seg.compilationAudit = std::move(failedAudit);
    DSP_DIAG(COMPILE, "TritonCpuGraphBackend: segment [%d-%d] failed: %s", seg.def.startSlot, seg.def.endSlot,
             reason.c_str());
    DSP_DIAG(FALLBACK, "TritonCpuGraphBackend: segment [%d-%d]: %s%s", seg.def.startSlot, seg.def.endSlot,
             reason.c_str(), admitted ? "; admitted build failed; native substitution is forbidden (ADR-0141)" : "");
    if (admitted) THROW_EXCEPTION(reason.c_str());
    return false;
  };

  const bool profCompile = DSP_DIAG_ENABLED(TIMING);
  const auto tCompile0 = profCompile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const SegmentCacheKey key =
      makeCacheKey(seg, shapeKey, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
  const auto tCompileKey = profCompile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

  // The segment's own artifacts for this shape key; another key's are
  // replaced, never consulted.
  std::shared_ptr<SegmentArtifacts> owned;
  if (seg.compiledGraphBackendArtifactOwner == this && seg.compiledGraphBackendArtifactShapeKey == shapeKey &&
      seg.compiledGraphBackendArtifact) {
    owned = std::static_pointer_cast<SegmentArtifacts>(seg.compiledGraphBackendArtifact);
  }
  std::shared_ptr<const CompiledSegment> program;
  if (owned) {
    std::lock_guard<std::mutex> lock(owned->mtx);
    for (const auto& variant : owned->variants)
      if (variant->key == key) program = variant;
  }
  // ADR-0194 phase-4 witness (ArtifactCacheWitness.h, triton_cpu): the segment's own variants, served before the
  // segment is dispatched (its program is not known here).
  if (kernelspec::artifactCacheWitnessEnabled())
    kernelspec::witnessTritonCpuSegmentLookup(&seg, shapeKey, key.segInternalDtypeHash, key.dispatchFingerprint,
                                              kernelspec::artifactLookupProgram(seg.def.startSlot, seg.def.endSlot,
                                                                                nullptr),
                                              program != nullptr);
  if (program) {
    {
      std::lock_guard<std::mutex> lock(cacheMtx_);
      lastCompilationAudit_ = program->audit;
    }
    seg.compilationAudit = program->audit;
    return true;
  }
  {
    std::string failure;
    bool admitted = false;
    program = obtainProgram(request, seg, key, slots, externalInputs, numExternalInputs, outputSlots,
                            totalOutputSlots, totalSlots, requestedOutputSlotIndices, numRequestedOutputs, failure,
                            admitted);
    if (!program) return failSegment(failure, admitted);
  }

  if (!owned) {
    owned = std::make_shared<SegmentArtifacts>();
    owned->shapeKey = shapeKey;
    owned->totalSlots = totalSlots;
    if (requestedOutputSlotIndices != nullptr && numRequestedOutputs > 0)
      owned->requestedOutputs.assign(requestedOutputSlotIndices, requestedOutputSlotIndices + numRequestedOutputs);
    owned->variants.push_back(program);
    seg.setCompiledGraphBackendArtifact(this, shapeKey, owned);
  } else {
    std::lock_guard<std::mutex> lock(owned->mtx);
    if (std::find(owned->variants.begin(), owned->variants.end(), program) == owned->variants.end())
      owned->variants.push_back(program);
  }
  {
    std::lock_guard<std::mutex> lock(cacheMtx_);
    lastCompilationAudit_ = program->audit;
  }
  seg.compilationAudit = program->audit;
  seg.def.shapeKeyState.markCompiled(shapeKey);
  if (profCompile) {
    const auto tCompileEnd = std::chrono::steady_clock::now();
    const double keyMs = std::chrono::duration<double, std::milli>(tCompileKey - tCompile0).count();
    const double totalMs = std::chrono::duration<double, std::milli>(tCompileEnd - tCompile0).count();
    DSP_DIAG(TIMING, "triton_cpu_compile_seg seg=[%d-%d] key_ms=%.2f total_ms=%.2f",
             seg.def.startSlot, seg.def.endSlot, keyMs, totalMs);
  }
  return true;
}

std::shared_ptr<const TritonCpuGraphBackend::CompiledSegment> TritonCpuGraphBackend::obtainProgram(
    const GraphBackendRequest& request, const GraphSegment& seg, const SegmentCacheKey& key, NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots, int totalOutputSlots, int totalSlots,
    const int* requestedOutputSlotIndices, int numRequestedOutputs, std::string& failure, bool& admitted) {
  auto failSegment = [&](const std::string& reason,
                         bool admittedFailure = false) -> std::shared_ptr<const CompiledSegment> {
    failure = reason;
    admitted = admittedFailure;
    return nullptr;
  };

  // ADR-0194 phase-4 witness (ArtifactCacheWitness.h, triton_cpu): the backend's shared cache. A hit is served before
  // the segment is dispatched; a miss is witnessed once dispatch admission names the program, or with an unknown
  // program on a failure before it.
  const kernelspec::ArtifactLookupProgram unknownProgram =
      kernelspec::artifactLookupProgram(seg.def.startSlot, seg.def.endSlot, nullptr);
  const auto witnessSharedLookup = [&](bool hit, const kernelspec::ArtifactLookupProgram& lookupProgram) {
    if (kernelspec::artifactCacheWitnessEnabled())
      kernelspec::witnessTritonCpuSegmentLookup(nullptr, key.shapeKey, key.segInternalDtypeHash,
                                                key.dispatchFingerprint, lookupProgram, hit);
  };
  const auto toLruKey = [](const SegmentCacheKey& k) {
    return LruCacheKey{k.startSlot, k.endSlot, k.shapeKey, k.segInternalDtypeHash, k.dispatchFingerprint};
  };
  {
    std::lock_guard<std::mutex> lock(cacheMtx_);
    auto it = cache_.find(key);
    if (it != cache_.end()) {
      tritonCpuCacheLru().touch(toLruKey(key));
      witnessSharedLookup(true, unknownProgram);
      return it->second;
    }
  }

  std::vector<NDArray*> sanitizedOutputSlots;
  if (outputSlots != nullptr && totalOutputSlots > 0) {
    sanitizedOutputSlots.assign(outputSlots, outputSlots + totalOutputSlots);
    for (auto& entry : sanitizedOutputSlots) {
      if (entry != nullptr && !entry->hasValidShapeInfo()) entry = nullptr;
    }
    outputSlots = sanitizedOutputSlots.data();
  }

  kernelspec::DeviceProfile device;
  const std::string profileRejection =
      kernelspec::findDeviceProfile(kernelspec::kEngineTriton, kTritonCpuDeviceOrdinal, device);
  if (!profileRejection.empty()) {
    witnessSharedLookup(false, unknownProgram);
    return failSegment(profileRejection);
  }

  std::vector<NDArray*> compileView =
      dsp::compileViewOutputSlots(slots, totalSlots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
  NDArray** compileSlots = compileView.empty() ? outputSlots : compileView.data();

  const int first = seg.def.startSlot;
  const int last = seg.def.endSlot;

  TritonCpuPlanningTarget target;

  // -- Step 1: one central dispatch and admission per slot (shared with the
  // CUDA/HIP/Level-Zero Triton backend; TritonSegmentPlanner.h). --
  const bool profileObtain = DSP_DIAG_ENABLED(TIMING);
  const auto tObtain0 = profileObtain ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  // Reuse thread-local admission vector storage across segment compiles (e.g. prefill -> decode)
  // to avoid repeated ~30 MB mmap/munmap + page-fault storms for RowDispatch arrays; always cleared
  // on exit and falls back to stack storage if ever entered recursively.
  thread_local TritonDispatchAdmission tlAdmission;
  thread_local bool tlAdmissionInUse = false;
  TritonDispatchAdmission localAdmission;
  const bool borrowedTlAdmission = !tlAdmissionInUse;
  if (borrowedTlAdmission) tlAdmissionInUse = true;
  TritonDispatchAdmission& admission = borrowedTlAdmission ? tlAdmission : localAdmission;
  struct AdmissionReleaseGuard {
    TritonDispatchAdmission* target = nullptr;
    bool* inUse = nullptr;
    static void resetRowDispatchToDefault_(kernelspec::RowDispatch& d) {
      if (d.row == nullptr && d.kind == kernelspec::RowProgramKind::NATIVE &&
          d.declinedFamily == kernelspec::RowProgramKind::NATIVE && d.nativeReason.empty() &&
          d.slot.inputs.empty() && d.slot.outputs.empty() && d.slot.opName.empty() && d.slot.rejection.empty() &&
          d.slot.iArgs.empty() && d.slot.tArgs.empty() && d.slot.bArgs.empty() && d.slot.dArgs.empty() &&
          d.slot.sArgs.empty() && !d.slot.fusedChain.isFusedChainHead && d.slot.fusedChain.fusedChainLength == 0 &&
          !d.slot.fusedChain.isFusedChainTail && d.ctc.reason.empty()) {
        return;
      }
      const kernelspec::RowProgramKind origKind = d.kind;
      const bool fastKind =
          origKind == kernelspec::RowProgramKind::CAST || origKind == kernelspec::RowProgramKind::MAP ||
          origKind == kernelspec::RowProgramKind::REDUCE || origKind == kernelspec::RowProgramKind::NORM ||
          origKind == kernelspec::RowProgramKind::LAYOUT || origKind == kernelspec::RowProgramKind::ROTATION ||
          origKind == kernelspec::RowProgramKind::ATTENTION || origKind == kernelspec::RowProgramKind::KV_CACHE_UPDATE ||
          origKind == kernelspec::RowProgramKind::KV_SCATTER ||
          origKind == kernelspec::RowProgramKind::KV_SCATTER_DYNAMIC || origKind == kernelspec::RowProgramKind::FILL ||
          origKind == kernelspec::RowProgramKind::SCALAR_FILL ||
          origKind == kernelspec::RowProgramKind::ARITHMETIC_SEQUENCE ||
          origKind == kernelspec::RowProgramKind::SHAPE_METADATA ||
          origKind == kernelspec::RowProgramKind::POSITION_BIAS ||
          (origKind == kernelspec::RowProgramKind::MATMUL && !d.matmul.arguments.operandLists);
      // d.ctc.reason.empty() proves markUndescribed() never ran on this slot (it was populated via
      // copyActiveRowDispatch_ into a pristine RowDispatch), so resetting only the header + active
      // contract restores exact default-constructed state without touching ~50 unused contracts (~20 KB).
      const bool fastReset =
          d.ctc.reason.empty() && d.hasProgram() && d.declinedFamily == kernelspec::RowProgramKind::NATIVE &&
          d.matmulParts.empty() && d.matmulCombines.empty() && d.matmulLoops.empty() &&
          d.partMoreResultSinks.empty() && d.partInputRoles.empty() &&
          d.compaction.kind == kernelspec::KernelSpec::CompactionKind::NONE && fastKind;
      if (!fastReset) {
        d = kernelspec::RowDispatch{};
        return;
      }
      d.slot = kernelspec::SlotDescriptor{};
      d.row = nullptr;
      d.kind = kernelspec::RowProgramKind::NATIVE;
      d.movementOverride = nullptr;
      d.programSpec = nullptr;
      d.shiftedReads.clear();
      d.nativeReason.clear();
      d.declinedFamily = kernelspec::RowProgramKind::NATIVE;
      d.compute = DataType::UNKNOWN;
      d.storage = DataType::UNKNOWN;
      d.scalars.clear();
      d.integralScalars.clear();
      d.integralScalarSources.clear();
      d.runtimeState.clear();
      d.runtimeStateContents.clear();
      d.kernelStatus = kernelspec::SlotOperand{};
      d.kernelStatusCode = 0;
      d.shapeTableIArgs.clear();
      d.mapReadsShapeTableExtents = false;
      d.randomDrawCount = 0;
      d.randomStateSource = kernelspec::RowDispatch::RandomStateSource::NONE;
      d.randomSeedArgument = kernelspec::RandomSeedArgument{};
      d.randomStreamSource = kernelspec::RandomStreamSource{};
      d.randomSeedValue = 0;
      d.partOutputScratch = -1;
      d.partArgumentBase = 0;
      switch (origKind) {
        case kernelspec::RowProgramKind::CAST:
          d.castPairs.clear();
          d.layout = kernelspec::LayoutContract{};
          break;
        case kernelspec::RowProgramKind::MAP:
          d.map = kernelspec::KernelExprMapPlan{};
          break;
        case kernelspec::RowProgramKind::REDUCE:
          d.reduce = kernelspec::ReduceContract{};
          d.reduceOutputs.clear();
          d.reduceProgram = kernelspec::ReduceProgram{};
          break;
        case kernelspec::RowProgramKind::NORM:
          d.norm = kernelspec::NormContract{};
          d.normProgram = kernelspec::NormProgram{};
          break;
        case kernelspec::RowProgramKind::LAYOUT:
          d.layout = kernelspec::LayoutContract{};
          break;
        case kernelspec::RowProgramKind::ROTATION:
          d.rotation = kernelspec::RotationContract{};
          break;
        case kernelspec::RowProgramKind::ATTENTION:
          d.attention = kernelspec::AttentionContract{};
          break;
        case kernelspec::RowProgramKind::KV_CACHE_UPDATE:
          d.kvCacheUpdate = kernelspec::KvCacheUpdateProgram{};
          break;
        case kernelspec::RowProgramKind::KV_SCATTER:
          d.kvScatter = kernelspec::KvScatterProgram{};
          break;
        case kernelspec::RowProgramKind::KV_SCATTER_DYNAMIC:
          d.kvScatterDynamic = kernelspec::KvScatterDynamicProgram{};
          break;
        case kernelspec::RowProgramKind::FILL:
          d.fill = kernelspec::FillContract{};
          break;
        case kernelspec::RowProgramKind::SCALAR_FILL:
          d.scalarFill = kernelspec::ScalarFillContract{};
          break;
        case kernelspec::RowProgramKind::ARITHMETIC_SEQUENCE:
          d.arithmeticSequence = kernelspec::ArithmeticSequenceContract{};
          break;
        case kernelspec::RowProgramKind::SHAPE_METADATA:
          d.shapeMetadata = kernelspec::ShapeMetadataContract{};
          break;
        case kernelspec::RowProgramKind::POSITION_BIAS:
          d.positionBias = kernelspec::PositionBiasContract{};
          break;
        case kernelspec::RowProgramKind::MATMUL:
          d.matmul = kernelspec::MatmulContract{};
          d.matmulProgram = kernelspec::MatmulProgram{};
          d.matmulStrides = kernelspec::MatmulLayout{};
          d.matmulMatrix = kernelspec::MatmulMatrixLayout{};
          d.matmulContraction = kernelspec::MatmulContractionLayout{};
          d.matmulAddressing = kernelspec::MatmulAddressing{};
          d.matmulScratchElements.clear();
          d.matmulScratchTypes.clear();
          d.matmulSequence.clear();
          break;
        default:
          d = kernelspec::RowDispatch{};
          break;
      }
    }
    ~AdmissionReleaseGuard() {
      if (target != nullptr) {
        target->rejections.clear();
        if (target->dispatches.capacity() > 4096) {
          target->dispatches.clear();
          target->dispatches.shrink_to_fit();
        } else {
          // Keep pre-constructed RowDispatch slots alive across segment compiles (e.g. prefill ->
          // decode -> MTP) and selectively reset only touched slots back to pristine default state.
          for (kernelspec::RowDispatch& d : target->dispatches) {
            resetRowDispatchToDefault_(d);
          }
        }
      }
      if (inUse != nullptr) *inUse = false;
    }
  } admissionGuard{borrowedTlAdmission ? &tlAdmission : nullptr, borrowedTlAdmission ? &tlAdmissionInUse : nullptr};
  bool admittedFailure = false;
  const std::string dispatchFailure =
      dispatchAndAdmitSlots(device, request, slots, first, last, totalSlots, compileSlots, totalOutputSlots,
                            externalInputs, numExternalInputs, target, admittedFailure, admission);
  if (!dispatchFailure.empty()) {
    witnessSharedLookup(false, unknownProgram);
    return failSegment(dispatchFailure, admittedFailure);
  }
  const auto tObtain1 = profileObtain ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  // The shared lookup above missed: its program is the admitted slots'.
  if (kernelspec::artifactCacheWitnessEnabled())
    witnessSharedLookup(false, kernelspec::admittedArtifactLookupProgram(first, last, admission.dispatches,
                                                                         admission.rejections));

  // -- Step 2: the shared greedy range-chaining sweep. `device.maxFusedOps`
  // (buildTritonCpuDeviceProfile's kMaxRangeOps) replaces this file's own
  // chaining bound; the env knobs below were previously read only by the
  // CUDA backend -- triton-cpu now honors them too, closing the gap flagged
  // in the Triton graph-backend extraction map's CPU/CUDA pairing table. --
  auto& env = Environment::getInstance();
  TritonRangeChainLimits limits;
  const int envOpsCap = std::max(0, env.tritonMaxSubsegmentOps());
  limits.maxOpsCap = envOpsCap > 0 ? envOpsCap : device.maxFusedOps;
  limits.fusionEnabled = env.tritonSectionFusion();
  limits.fusionScoring = env.tritonFusionScoring();
  limits.fusionMinScore = env.tritonFusionMinScore();

  std::vector<TritonPlannedStep> steps =
      planCompileSegment(slots, first, last, totalSlots, requestedOutputSlotIndices, numRequestedOutputs,
                        externalInputs, numExternalInputs, compileSlots, totalOutputSlots, admission, limits, target);
  const auto tObtain2 = profileObtain ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  int64_t emitUsTotal = 0;
  int64_t jitCompileUsTotal = 0;
  int compiledStepCount = 0;
  int templateHitCount = 0;

  // Process-wide structural template cache (cleared on invalidateCache via epoch):
  // transformer layers repeat identical single- or multi-op Triton ranges (including
  // SHAPE_TABLE-only non-contiguous/broadcast ranges, e.g. 59 residual adds, 30 SwiGLU muls,
  // 12 9-op GELU chains, 24 Qwen layers) differing only in operand slot IDs.
  // Alpha-renaming operand IDs to canonical dense ordinals lets repeated ranges across layers
  // and segments reuse compiled kernels, gridX, scratch layout, rangeTableKernel, and
  // launchOrder directly without re-building MLIR modules or re-printing/hashing TTIR strings.
  const bool allowRangeTemplateCache =
      env.tritonDumpDir().empty() &&
      !(DSP_DIAG_ENABLED(JIT) && DspDiagnostics::getInstance().getLevel() == DSP_LEVEL_FULL);
  struct RangeTemplateEntry {
    std::vector<CompiledStage> stages;  // TENSOR slotIndex = canonical ID; SCRATCH scratchIndex = relative
    std::vector<size_t> scratchBytes;
    std::vector<size_t> launchOrder;
    int compactionTotalScratchRel = -1;
    size_t compactionTotalByteOffset = 0;
  };
  static std::mutex rangeTemplateCacheMtx;
  static uint64_t rangeTemplateCacheEpoch = 0;
  static auto* rangeTemplateCachePtr = new std::unordered_map<std::string, std::shared_ptr<const RangeTemplateEntry>>();
  static auto* polyRangeTemplateCachePtr =
      new std::unordered_map<std::string, std::shared_ptr<const RangeTemplateEntry>>();
  constexpr size_t kMaxRangeTemplates = 4096;
  if (allowRangeTemplateCache) {
    const uint64_t curEpoch = tritonCpuRangeTemplateEpoch().load(std::memory_order_acquire);
    std::lock_guard<std::mutex> lock(rangeTemplateCacheMtx);
    if (rangeTemplateCacheEpoch != curEpoch) {
      rangeTemplateCachePtr->clear();
      polyRangeTemplateCachePtr->clear();
      rangeTemplateCacheEpoch = curEpoch;
    }
  }
  static const std::string kTmplDiskCompilerVersion =
      sd::mlir_runtime::strictFusionCompilerVersion() + ":" + LIBND4J_TRITON_LOWERING_ABI + ":rt6";
  static const std::string kTmplDiskTargetArch = sd::mlir_runtime::hostStrictFusionArchKey();
  const std::string cachedDeviceProfileKey = device.profileKey();
  auto buildRangeTemplateKey = [&](const TritonCompileRange& range,
                                   std::vector<LongType>& canonToReal,
                                   std::string& keyOut) -> bool {
    if (!allowRangeTemplateCache || range.members.empty()) return false;
    canonToReal.clear();
    keyOut.clear();
    keyOut.reserve(256 * range.members.size());

    auto appendBytes = [&](const void* ptr, size_t n) {
      keyOut.append(static_cast<const char*>(ptr), n);
    };
    auto appendPod = [&](const auto& v) { appendBytes(&v, sizeof(v)); };
    auto appendDouble = [&](double v) {
      uint64_t bits = 0;
      std::memcpy(&bits, &v, sizeof(bits));
      appendPod(bits);
    };
    auto appendStr = [&](const std::string& str) {
      const size_t n = str.size();
      appendPod(n);
      if (n > 0) keyOut.append(str.data(), n);
    };
    auto internId = [&](LongType id) -> int {
      const size_t n = canonToReal.size();
      for (size_t i = 0; i < n; ++i) {
        if (canonToReal[i] == id) return static_cast<int>(i);
      }
      canonToReal.push_back(id);
      return static_cast<int>(n);
    };
    auto appendOperand = [&](const kernelspec::SlotOperand& op) -> bool {
      if (op.id == kernelspec::SlotOperand::kUnwiredOperand) return false;
      const int cid = internId(op.id);
      appendPod(cid);
      appendPod(op.role);
      appendPod(op.inputRole);
      appendPod(op.type);
      appendPod(op.liveType);
      appendPod(op.order);
      appendPod(op.quantFormat);
      appendPod(op.flaggedEmpty);
      const size_t nShape = op.shape.size();
      appendPod(nShape);
      if (nShape > 0) appendBytes(op.shape.data(), nShape * sizeof(LongType));
      const size_t nStrides = op.strides.size();
      appendPod(nStrides);
      if (nStrides > 0) appendBytes(op.strides.data(), nStrides * sizeof(LongType));
      appendPod(op.valuesKnown);
      appendPod(op.valuesKeyed);
      appendPod(op.valuesPending);
      const size_t nVals = op.values.size();
      appendPod(nVals);
      for (double v : op.values) appendDouble(v);
      appendPod(op.keyedRangeKnown);
      if (op.keyedRangeKnown) {
        appendDouble(op.keyedMin);
        appendDouble(op.keyedMax);
      }
      return true;
    };

    appendPod(key.dispatchFingerprint);
    appendStr(cachedDeviceProfileKey);
    const size_t numMembers = range.members.size();
    appendPod(numMembers);
    for (const kernelspec::RowDispatch& m : range.members) {
      if (m.randomDrawCount != 0 ||
          m.movementOverride != nullptr ||
          (m.compaction.kind != kernelspec::KernelSpec::CompactionKind::NONE && range.members.size() != 1))
        return false;
      for (size_t rs = 0; rs < m.runtimeState.size(); ++rs) {
        if (kernelspec::runtimeStateContent(m, rs) != kernelspec::RuntimeStateContent::SHAPE_TABLE)
          return false;
      }
      const kernelspec::SlotDescriptor sl = kernelspec::compilationSlotDescriptor(m);
      // Only fused_elementwise_chain dispatches consume sl.fusedChain during emission
      // (RowDispatchSelect.cpp). Ordinary ops tagged by FusionPass as chain heads/tails
      // (e.g. add_scalar/sqrt/add/softplus) ignore sl.fusedChain completely in Triton.
      // Raw slot-index epilogue fields (bias/residual source indices) are only read by
      // native/cuBLASLt epilogue producers (ltEpilogueMember == 0); epilogue member ops
      // (ltEpilogueMember > 0, e.g. ALBERT add/precise_gelu/sigmoid/tanh) ignore them in
      // Triton emission and safely share templates across layers once ltEpilogueType/Member
      // are hashed below.
      if (sl.opName == "fused_elementwise_chain") return false;
      if ((sl.flags.ltEpilogueMember == 0 &&
           (sl.flags.ltEpilogueBiasSourceIdx >= 0 || sl.flags.ltEpilogueResidualSourceIdx >= 0)) ||
          sl.flags.priorOutputInputs != 0)
        return false;
      const uint8_t hasRow = m.row != nullptr ? 1u : 0u;
      const uint8_t hasProgSpec =
          (m.programSpec == nullptr) ? 0u : ((m.programSpec == m.row) ? 1u : 2u);
      appendPod(hasRow);
      appendPod(hasProgSpec);
      if (m.row != nullptr) {
        appendStr(m.row->name);
        appendPod(m.row->descriptorHash);
        appendPod(m.row->legacyFamily);
        appendPod(m.row->legacyOpNum);
      }
      if (m.programSpec != nullptr && m.programSpec != m.row) {
        appendStr(m.programSpec->name);
        appendPod(m.programSpec->descriptorHash);
        appendPod(m.programSpec->legacyFamily);
        appendPod(m.programSpec->legacyOpNum);
      }
      appendPod(m.compaction.kind);
      if (m.compaction.kind != kernelspec::KernelSpec::CompactionKind::NONE) {
        const auto& c = m.compaction;
        appendPod(c.rank);
        const size_t nCondSh = c.conditionShape.size();
        appendPod(nCondSh);
        if (nCondSh > 0) appendBytes(c.conditionShape.data(), nCondSh * sizeof(LongType));
        appendPod(c.conditionLength);
        appendPod(c.coordinateBound);
        appendPod(c.coordinateMatrixLength);
        appendPod(c.fitsInt32Carrier);
        appendPod(c.coordinateType);
        auto appendShapeList = [&](const std::vector<std::vector<LongType>>& shapes) {
          const size_t n = shapes.size();
          appendPod(n);
          for (const auto& sh : shapes) {
            const size_t mLen = sh.size();
            appendPod(mLen);
            if (mLen > 0) appendBytes(sh.data(), mLen * sizeof(LongType));
          }
        };
        appendShapeList(c.inputShapes);
        appendShapeList(c.outputShapes);
        const size_t nInLen = c.inputLengths.size();
        appendPod(nInLen);
        if (nInLen > 0) appendBytes(c.inputLengths.data(), nInLen * sizeof(LongType));
        const size_t nOutLen = c.outputLengths.size();
        appendPod(nOutLen);
        if (nOutLen > 0) appendBytes(c.outputLengths.data(), nOutLen * sizeof(LongType));
        const size_t nInDt = c.inputTypes.size();
        appendPod(nInDt);
        if (nInDt > 0) appendBytes(c.inputTypes.data(), nInDt * sizeof(DataType));
        const size_t nOutDt = c.outputTypes.size();
        appendPod(nOutDt);
        if (nOutDt > 0) appendBytes(c.outputTypes.data(), nOutDt * sizeof(DataType));
        appendPod(c.replacement);
        appendPod(c.rowSelection);
        appendPod(c.broadcastSelection);
        appendPod(c.scalarReplacement);
        appendPod(c.countOnly);
        appendPod(c.k);
        appendPod(c.nmsVariant);
        appendPod(c.nmsMaxOut);
        appendDouble(c.nmsOverlapThreshold);
        appendDouble(c.nmsScoreThreshold);
        appendPod(c.nmsMaxOutFromInput);
        appendPod(c.nmsOverlapFromInput);
        appendPod(c.nmsScoreFromInput);
        const size_t nDd = c.outputIsDataDependentLength.size();
        appendPod(nDd);
        for (bool dd : c.outputIsDataDependentLength) {
          const uint8_t b = dd ? 1u : 0u;
          appendPod(b);
        }
      }
      const size_t nShifted = m.shiftedReads.size();
      appendPod(nShifted);
      for (const auto& sr : m.shiftedReads) {
        appendPod(sr.first);
        appendPod(sr.second);
      }
      appendPod(m.kind);
      appendPod(m.compute);
      // Staged RowGraph / Norm / Matmul dispatches encode their lowered stages in matmulParts,
      // matmulScratchTypes, and matmulLoops; include them in the template key so any change to
      // central lowering (e.g. RowGraph expansion, output staging, or blank normalization) never
      // hits a stale range template from an earlier lowering.
      const size_t nScratchTypes = m.matmulScratchTypes.size();
      appendPod(nScratchTypes);
      for (const DataType st : m.matmulScratchTypes) appendPod(st);
      const size_t nLoops = m.matmulLoops.size();
      appendPod(nLoops);
      for (const auto& lp : m.matmulLoops) {
        appendPod(lp.first);
        appendPod(lp.count);
        appendPod(lp.trips);
      }
      const size_t nParts = m.matmulParts.size();
      appendPod(nParts);
      for (const kernelspec::RowDispatch& part : m.matmulParts) {
        appendStr(part.slot.opName);
        appendPod(part.kind);
        appendPod(part.compute);
        const size_t pIn = part.slot.inputs.size();
        appendPod(pIn);
        for (const kernelspec::SlotOperand& op : part.slot.inputs) {
          appendPod(op.type);
          appendPod(op.liveType);
        }
        const size_t pOut = part.slot.outputs.size();
        appendPod(pOut);
        for (const kernelspec::SlotOperand& op : part.slot.outputs) {
          appendPod(op.type);
          appendPod(op.liveType);
        }
        const size_t pIArgs = part.slot.iArgs.size();
        appendPod(pIArgs);
        if (pIArgs > 0) appendBytes(part.slot.iArgs.data(), pIArgs * sizeof(LongType));
        const size_t pTArgs = part.slot.tArgs.size();
        appendPod(pTArgs);
        for (const double tv : part.slot.tArgs) appendDouble(tv);
      }
      const size_t nRs = m.runtimeState.size();
      appendPod(nRs);
      for (const kernelspec::SlotOperand& st : m.runtimeState) {
        appendPod(st.type);
        const size_t nStShape = st.shape.size();
        appendPod(nStShape);
        if (nStShape > 0) appendBytes(st.shape.data(), nStShape * sizeof(LongType));
        const size_t nStStrides = st.strides.size();
        appendPod(nStStrides);
        if (nStStrides > 0) appendBytes(st.strides.data(), nStStrides * sizeof(LongType));
      }
      appendPod(m.mapReadsShapeTableExtents);
      const size_t nStIArgs = m.shapeTableIArgs.size();
      appendPod(nStIArgs);
      if (nStIArgs > 0) appendBytes(m.shapeTableIArgs.data(), nStIArgs * sizeof(int));
      const size_t nIntSrc = m.integralScalarSources.size();
      appendPod(nIntSrc);
      for (const auto& src : m.integralScalarSources) {
        appendPod(src.op);
        appendPod(src.ordinal);
        appendPod(src.selector);
        appendPod(src.hasDefault);
        appendPod(src.defaultValue);
        appendPod(src.valueOnly);
        appendPod(src.part);
      }
      appendPod(sl.opHash);
      appendPod(sl.legacyFamily);
      appendPod(sl.legacyOpNum);
      appendPod(sl.opTraits);
      appendStr(sl.opName);
      appendPod(sl.flags.isCustomOp);
      appendPod(sl.flags.inPlaceFused);
      appendPod(sl.flags.inPlaceFusedInputIdx);
      appendPod(sl.flags.ltEpilogueType);
      appendPod(sl.flags.ltEpilogueMember);
      appendPod(sl.flags.structuralIArgCount);
      const size_t nOpt = sl.optionalOutputs.size();
      appendPod(nOpt);
      if (nOpt > 0) appendBytes(sl.optionalOutputs.data(), nOpt);
      const size_t nSame = sl.sameInputViews.size();
      appendPod(nSame);
      for (const auto& p : sl.sameInputViews) {
        appendPod(p.first);
        appendPod(p.second);
      }
      const size_t nI = sl.iArgs.size();
      appendPod(nI);
      if (nI > 0) appendBytes(sl.iArgs.data(), nI * sizeof(LongType));
      const size_t nT = sl.tArgs.size();
      appendPod(nT);
      for (double tv : sl.tArgs) appendDouble(tv);
      const size_t nB = sl.bArgs.size();
      appendPod(nB);
      if (nB > 0) appendBytes(sl.bArgs.data(), nB);
      const size_t nD = sl.dArgs.size();
      appendPod(nD);
      if (nD > 0) appendBytes(sl.dArgs.data(), nD * sizeof(DataType));
      const size_t nS = sl.sArgs.size();
      appendPod(nS);
      for (const std::string& sv : sl.sArgs) appendStr(sv);

      const size_t nIn = sl.inputs.size();
      appendPod(nIn);
      for (const kernelspec::SlotOperand& inOp : sl.inputs)
        if (!appendOperand(inOp)) return false;
      const size_t nOut = sl.outputs.size();
      appendPod(nOut);
      for (const kernelspec::SlotOperand& outOp : sl.outputs)
        if (!appendOperand(outOp)) return false;
    }

    std::vector<int> visCanon;
    visCanon.reserve(range.visibleOutputs.size());
    for (LongType vid : range.visibleOutputs) {
      int cid = -1;
      for (size_t i = 0; i < canonToReal.size(); ++i) {
        if (canonToReal[i] == vid) {
          cid = static_cast<int>(i);
          break;
        }
      }
      if (cid < 0) return false;
      visCanon.push_back(cid);
    }
    std::sort(visCanon.begin(), visCanon.end());
    const size_t nVis = visCanon.size();
    appendPod(nVis);
    if (nVis > 0) appendBytes(visCanon.data(), nVis * sizeof(int));
    return true;
  };

  auto isContigPackedCVec = [](const std::vector<LongType>& shape, const std::vector<LongType>& strides) -> bool {
    if (shape.size() != strides.size()) return false;
    int64_t expected = 1;
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
      if (shape[static_cast<size_t>(i)] <= 0) return false;
      if (shape[static_cast<size_t>(i)] == 1) continue;
      if (strides[static_cast<size_t>(i)] != expected) return false;
      if (expected > std::numeric_limits<int64_t>::max() / shape[static_cast<size_t>(i)]) return false;
      expected *= shape[static_cast<size_t>(i)];
    }
    return true;
  };

  struct PolyOperandLayout {
    std::vector<LongType> shape;
    std::vector<LongType> strides;
  };
  auto buildPolymorphicRangeTemplateKey =
      [&](const TritonCompileRange& range,
          std::vector<LongType>& canonToRealOut,
          std::string& keyOut,
          uint8_t& polyModeOut,
          int64_t& polyOuterRowsOut,
          std::unordered_map<LongType, PolyOperandLayout>& liveLayoutsOut) -> bool {
    canonToRealOut.clear();
    keyOut.clear();
    polyModeOut = 0u;
    polyOuterRowsOut = 0;
    liveLayoutsOut.clear();
    if (!allowRangeTemplateCache || range.members.empty()) return false;

    std::vector<kernelspec::SlotDescriptor> slotDescs;
    slotDescs.reserve(range.members.size());
    for (const kernelspec::RowDispatch& m : range.members) {
      if (m.kind != kernelspec::RowProgramKind::CAST && m.kind != kernelspec::RowProgramKind::MAP) return false;
      if (m.randomDrawCount != 0 || m.movementOverride != nullptr ||
          m.compaction.kind != kernelspec::KernelSpec::CompactionKind::NONE ||
          !m.runtimeState.empty() || m.mapReadsShapeTableExtents || !m.shapeTableIArgs.empty() ||
          !m.integralScalarSources.empty() || !m.matmulParts.empty() || !m.matmulScratchTypes.empty() ||
          !m.matmulLoops.empty() || !m.shiftedReads.empty()) {
        return false;
      }
      const kernelspec::SlotDescriptor sl = kernelspec::compilationSlotDescriptor(m);
      if (sl.opName == "fused_elementwise_chain" || sl.outputs.empty()) return false;
      if ((sl.flags.ltEpilogueMember == 0 &&
           (sl.flags.ltEpilogueBiasSourceIdx >= 0 || sl.flags.ltEpilogueResidualSourceIdx >= 0)) ||
          sl.flags.priorOutputInputs != 0) {
        return false;
      }
      slotDescs.push_back(sl);
    }

    const std::vector<LongType>& fullShape = slotDescs.front().outputs.front().shape;
    const std::vector<LongType>& fullStrides = slotDescs.front().outputs.front().strides;
    if (fullShape.empty() || !isContigPackedCVec(fullShape, fullStrides)) return false;
    int64_t fullElems = 1;
    for (LongType d : fullShape) {
      if (d <= 0 || fullElems > std::numeric_limits<int64_t>::max() / d) return false;
      fullElems *= d;
    }
    if (fullElems <= 1) return false;

    bool hasRowBroadcast = false;
    int64_t sharedOuterRows = 0;
    int64_t sharedInnerCols = 0;
    struct ClassifiedOperand {
      uint8_t shapeClass = 0;  // 0=FULL_DENSE_C, 1=SCALAR, 2=ROW_BROADCAST
      uint32_t split = 0;
    };
    auto classifyOperand = [&](const kernelspec::SlotOperand& op, bool isOutput,
                               ClassifiedOperand& clsOut) -> bool {
      if (op.id == kernelspec::SlotOperand::kUnwiredOperand) return false;
      if (op.flaggedEmpty || op.liveType != DataType::UNKNOWN) return false;
      if (op.valuesKnown || op.valuesKeyed || op.valuesPending || !op.values.empty() || op.keyedRangeKnown) {
        return false;
      }
      if (!isContigPackedCVec(op.shape, op.strides)) return false;
      int64_t opElems = 1;
      for (LongType d : op.shape) {
        if (d <= 0 || opElems > std::numeric_limits<int64_t>::max() / d) return false;
        opElems *= d;
      }
      liveLayoutsOut[op.id] = PolyOperandLayout{op.shape, op.strides};
      if (op.shape == fullShape) {
        clsOut = {0u, 0u};
        return true;
      }
      if (isOutput) return false;
      if (opElems == 1) {
        clsOut = {1u, 0u};
        return true;
      }
      if (op.shape.size() <= fullShape.size() && fullShape.size() >= 2) {
        const size_t rank = fullShape.size();
        const size_t pad = rank - op.shape.size();
        std::vector<LongType> opPad(rank, 1);
        for (size_t i = 0; i < op.shape.size(); ++i) opPad[pad + i] = op.shape[i];
        for (size_t i = 0; i < rank; ++i) {
          if (opPad[i] != fullShape[i] && opPad[i] != 1) return false;
        }
        for (size_t split = 1; split < rank; ++split) {
          bool okRow = true;
          for (size_t i = 0; i < split; ++i) {
            if (opPad[i] != fullShape[i]) {
              okRow = false;
              break;
            }
          }
          for (size_t i = split; okRow && i < rank; ++i) {
            if (opPad[i] != 1) {
              okRow = false;
              break;
            }
          }
          if (okRow) {
            int64_t o = 1;
            int64_t inn = 1;
            for (size_t i = 0; i < split; ++i) o *= fullShape[i];
            for (size_t i = split; i < rank; ++i) inn *= fullShape[i];
            if (o > 1 && inn > 1 && o == opElems) {
              if (!hasRowBroadcast) {
                hasRowBroadcast = true;
                sharedOuterRows = o;
                sharedInnerCols = inn;
              } else if (sharedOuterRows != o || sharedInnerCols != inn) {
                return false;
              }
              clsOut = {2u, static_cast<uint32_t>(split)};
              return true;
            }
          }
        }
      }
      return false;
    };

    std::vector<std::vector<ClassifiedOperand>> inClasses(range.members.size());
    std::vector<std::vector<ClassifiedOperand>> outClasses(range.members.size());
    for (size_t mi = 0; mi < range.members.size(); ++mi) {
      const auto& sl = slotDescs[mi];
      inClasses[mi].resize(sl.inputs.size());
      for (size_t i = 0; i < sl.inputs.size(); ++i) {
        if (!classifyOperand(sl.inputs[i], false, inClasses[mi][i])) return false;
      }
      outClasses[mi].resize(sl.outputs.size());
      for (size_t i = 0; i < sl.outputs.size(); ++i) {
        if (!classifyOperand(sl.outputs[i], true, outClasses[mi][i])) return false;
      }
    }

    polyModeOut = hasRowBroadcast ? 2u : 1u;
    polyOuterRowsOut = hasRowBroadcast ? sharedOuterRows : 0;

    keyOut.reserve(256 * range.members.size());
    auto appendBytes = [&](const void* ptr, size_t n) {
      keyOut.append(static_cast<const char*>(ptr), n);
    };
    auto appendPod = [&](const auto& v) { appendBytes(&v, sizeof(v)); };
    auto appendDouble = [&](double v) {
      uint64_t bits = 0;
      std::memcpy(&bits, &v, sizeof(bits));
      appendPod(bits);
    };
    auto appendStr = [&](const std::string& str) {
      const size_t n = str.size();
      appendPod(n);
      if (n > 0) keyOut.append(str.data(), n);
    };
    auto internId = [&](LongType id) -> int {
      const size_t n = canonToRealOut.size();
      for (size_t i = 0; i < n; ++i) {
        if (canonToRealOut[i] == id) return static_cast<int>(i);
      }
      canonToRealOut.push_back(id);
      return static_cast<int>(n);
    };
    auto appendPolyOperand = [&](const kernelspec::SlotOperand& op, const ClassifiedOperand& cls) {
      const int cid = internId(op.id);
      appendPod(cid);
      appendPod(op.role);
      appendPod(op.inputRole);
      appendPod(op.type);
      appendPod(op.liveType);
      appendPod(op.order);
      appendPod(op.quantFormat);
      appendPod(op.flaggedEmpty);
      const size_t opRank = op.shape.size();
      appendPod(opRank);
      appendPod(cls.shapeClass);
      appendPod(cls.split);
    };

    const uint32_t polyTag = 0x504F4C59u;  // "POLY"
    appendPod(polyTag);
    appendPod(polyModeOut);
    appendPod(polyOuterRowsOut);
    const size_t fullRank = fullShape.size();
    appendPod(fullRank);
    appendPod(key.dispatchFingerprint);
    appendStr(cachedDeviceProfileKey);
    const size_t numMembers = range.members.size();
    appendPod(numMembers);
    for (size_t mi = 0; mi < range.members.size(); ++mi) {
      const kernelspec::RowDispatch& m = range.members[mi];
      const kernelspec::SlotDescriptor& sl = slotDescs[mi];
      const uint8_t hasRow = m.row != nullptr ? 1u : 0u;
      const uint8_t hasProgSpec =
          (m.programSpec == nullptr) ? 0u : ((m.programSpec == m.row) ? 1u : 2u);
      appendPod(hasRow);
      appendPod(hasProgSpec);
      if (m.row != nullptr) {
        appendStr(m.row->name);
        appendPod(m.row->descriptorHash);
        appendPod(m.row->legacyFamily);
        appendPod(m.row->legacyOpNum);
      }
      if (m.programSpec != nullptr && m.programSpec != m.row) {
        appendStr(m.programSpec->name);
        appendPod(m.programSpec->descriptorHash);
        appendPod(m.programSpec->legacyFamily);
        appendPod(m.programSpec->legacyOpNum);
      }
      appendPod(m.kind);
      appendPod(m.compute);
      appendPod(sl.opHash);
      appendPod(sl.legacyFamily);
      appendPod(sl.legacyOpNum);
      appendPod(sl.opTraits);
      appendStr(sl.opName);
      appendPod(sl.flags.isCustomOp);
      appendPod(sl.flags.inPlaceFused);
      appendPod(sl.flags.inPlaceFusedInputIdx);
      appendPod(sl.flags.ltEpilogueType);
      appendPod(sl.flags.ltEpilogueMember);
      appendPod(sl.flags.structuralIArgCount);
      const size_t nOpt = sl.optionalOutputs.size();
      appendPod(nOpt);
      if (nOpt > 0) appendBytes(sl.optionalOutputs.data(), nOpt);
      const size_t nSame = sl.sameInputViews.size();
      appendPod(nSame);
      for (const auto& p : sl.sameInputViews) {
        appendPod(p.first);
        appendPod(p.second);
      }
      const size_t nI = sl.iArgs.size();
      appendPod(nI);
      if (nI > 0) appendBytes(sl.iArgs.data(), nI * sizeof(LongType));
      const size_t nT = sl.tArgs.size();
      appendPod(nT);
      for (double tv : sl.tArgs) appendDouble(tv);
      const size_t nB = sl.bArgs.size();
      appendPod(nB);
      if (nB > 0) appendBytes(sl.bArgs.data(), nB);
      const size_t nD = sl.dArgs.size();
      appendPod(nD);
      if (nD > 0) appendBytes(sl.dArgs.data(), nD * sizeof(DataType));
      const size_t nS = sl.sArgs.size();
      appendPod(nS);
      for (const std::string& sv : sl.sArgs) appendStr(sv);

      const size_t nIn = sl.inputs.size();
      appendPod(nIn);
      for (size_t i = 0; i < nIn; ++i) appendPolyOperand(sl.inputs[i], inClasses[mi][i]);
      const size_t nOut = sl.outputs.size();
      appendPod(nOut);
      for (size_t i = 0; i < nOut; ++i) appendPolyOperand(sl.outputs[i], outClasses[mi][i]);
    }

    std::vector<int> visCanon;
    visCanon.reserve(range.visibleOutputs.size());
    for (LongType vid : range.visibleOutputs) {
      int cid = -1;
      for (size_t i = 0; i < canonToRealOut.size(); ++i) {
        if (canonToRealOut[i] == vid) {
          cid = static_cast<int>(i);
          break;
        }
      }
      if (cid < 0) return false;
      visCanon.push_back(cid);
    }
    std::sort(visCanon.begin(), visCanon.end());
    const size_t nVis = visCanon.size();
    appendPod(nVis);
    if (nVis > 0) appendBytes(visCanon.data(), nVis * sizeof(int));
    return true;
  };

  struct MissStat {
    int count = 0;
    int ineligible = 0;
    int64_t jitUs = 0;
  };
  std::unordered_map<std::string, MissStat> missStats;
  int ineligibleCount = 0;
  int mapFailCount = 0;

  CompiledSegment compiledSeg;
  compiledSeg.schedule.reserve(steps.size());
  compiledSeg.stages.reserve(steps.size());
  // Deduplicate evidence members by the exact key recordCentralLaneEvidence stores
  // (spec, compute, op identity, input/output live dtypes): avoids reserving/retaining
  // ~30 MB of redundant 20 KB RowDispatch copies across repeated transformer layers
  // and cuts global-mutex evidence lookups on COMPILED/EXECUTED/CACHE_REUSED by ~50x.
  compiledSeg.evidenceMembers.reserve(32);
  std::unordered_set<std::string> seenEvidenceKeys;
  seenEvidenceKeys.reserve(64);
  std::string evidenceKeyBuf;
  evidenceKeyBuf.reserve(64);
  auto appendEvidenceMemberUnique = [&](kernelspec::RowDispatch&& member) {
    const kernelspec::KernelSpec* spec = member.programSpec != nullptr ? member.programSpec : member.row;
    if (!member.hasProgram() || spec == nullptr) return;
    evidenceKeyBuf.clear();
    auto pushPod = [&](const auto& v) {
      evidenceKeyBuf.append(reinterpret_cast<const char*>(&v), sizeof(v));
    };
    const uintptr_t specAddr = reinterpret_cast<uintptr_t>(spec);
    pushPod(specAddr);
    pushPod(member.compute);
    const bool legacySlot =
        member.slot.legacyFamily != graph::LEGACY_NOT_SET && member.slot.legacyOpNum >= 0;
    pushPod(legacySlot);
    if (legacySlot) {
      pushPod(member.slot.legacyFamily);
      pushPod(member.slot.legacyOpNum);
    } else {
      pushPod(member.slot.opHash);
    }
    const uint32_t nIn = static_cast<uint32_t>(member.slot.inputs.size());
    const uint32_t nOut = static_cast<uint32_t>(member.slot.outputs.size());
    pushPod(nIn);
    for (const auto& inp : member.slot.inputs) {
      const DataType liveDt = kernelspec::operandLiveType(inp);
      pushPod(liveDt);
    }
    pushPod(nOut);
    for (const auto& outp : member.slot.outputs) {
      const DataType liveDt = kernelspec::operandLiveType(outp);
      pushPod(liveDt);
    }
    if (seenEvidenceKeys.insert(evidenceKeyBuf).second) {
      compiledSeg.evidenceMembers.push_back(std::move(member));
    }
  };
  std::vector<CompilationAuditEntry> audit;
  audit.reserve(static_cast<size_t>(std::max(0, last - first + 1)));
  std::vector<LongType> canonToReal;
  canonToReal.reserve(32);
  std::string templateKey;
  std::vector<LongType> polyCanonToReal;
  polyCanonToReal.reserve(32);
  std::string polyTemplateKey;
  std::unordered_map<LongType, PolyOperandLayout> polyLiveLayouts;

  auto deserializeRangeTemplateBlob =
      [&](const std::vector<char>& tmplBlob, const std::vector<LongType>& activeCanonToReal,
          std::shared_ptr<RangeTemplateEntry>& loadedOut) -> bool {
    if (tmplBlob.size() < 16) return false;
    size_t off = 0;
    auto readBytes = [&](void* dst, size_t n) -> bool {
      if (n > tmplBlob.size() - off) return false;
      if (n > 0) std::memcpy(dst, tmplBlob.data() + off, n);
      off += n;
      return true;
    };
    auto readPod = [&](auto& v) -> bool { return readBytes(&v, sizeof(v)); };
    uint32_t magic = 0;
    uint32_t ver = 0;
    uint32_t nScratch = 0;
    uint32_t nOrder = 0;
    uint32_t nStages = 0;
    int32_t compScratchRel = -1;
    uint64_t compByteOff = 0;
    bool ok = readPod(magic) && readPod(ver) && magic == 0x54524354u && ver == 3u &&
              readPod(nScratch) && readPod(nOrder) && readPod(nStages) &&
              readPod(compScratchRel) && readPod(compByteOff) &&
              nScratch <= 1024u && nOrder <= 1024u && nStages > 0u && nStages <= 256u &&
              (compScratchRel == -1 ||
               (compScratchRel >= 0 && static_cast<uint32_t>(compScratchRel) < nScratch));
    auto loadedTmpl = std::make_shared<RangeTemplateEntry>();
    if (ok) {
      loadedTmpl->compactionTotalScratchRel = static_cast<int>(compScratchRel);
      loadedTmpl->compactionTotalByteOffset = static_cast<size_t>(compByteOff);
      loadedTmpl->scratchBytes.resize(nScratch);
      for (uint32_t i = 0; ok && i < nScratch; ++i) {
        uint64_t sb = 0;
        ok = readPod(sb);
        loadedTmpl->scratchBytes[i] = static_cast<size_t>(sb);
      }
      loadedTmpl->launchOrder.resize(nOrder);
      for (uint32_t i = 0; ok && i < nOrder; ++i) {
        uint32_t lo = 0;
        ok = readPod(lo) && lo < nStages;
        loadedTmpl->launchOrder[i] = static_cast<size_t>(lo);
      }
      loadedTmpl->stages.reserve(nStages);
      for (uint32_t si = 0; ok && si < nStages; ++si) {
        CompiledStage cs;
        uint32_t gx = 1;
        uint32_t nArgs = 0;
        uint8_t dynMode = 0;
        int64_t dynOuterRows = 0;
        uint8_t dynGridPol = 0;
        ok = readPod(gx) && readPod(dynMode) && readPod(dynOuterRows) && readPod(dynGridPol) &&
             readPod(nArgs) && nArgs <= 1024u && dynMode <= 2u && dynGridPol <= 2u &&
             (dynMode != 2u || dynOuterRows > 0);
        cs.gridX = gx;
        cs.cpuDynamicShapeMode = dynMode;
        cs.cpuDynamicStaticOuterRows = dynOuterRows;
        cs.cpuDynamicGridPolicy = dynGridPol;
        if (ok) cs.args.resize(nArgs);
        for (uint32_t ai = 0; ok && ai < nArgs; ++ai) {
          TritonKernelArg& a = cs.args[ai];
          uint8_t kind = 0, isOut = 0, rngTbl = 0, shKnown = 0;
          int32_t slotIdx = 0, randIdx = -1, rtMem = -1, rtIdx = -1, scIdx = -1, dt = 0, ldt = 0, align = 1;
          uint32_t nSh = 0, nSt = 0;
          ok = readPod(kind) && readPod(slotIdx) && readPod(isOut) && readPod(randIdx) &&
               readPod(rtMem) && readPod(rtIdx) && readPod(rngTbl) && readPod(scIdx) &&
               readPod(dt) && readPod(ldt) && readPod(shKnown) && readPod(align) &&
               readPod(nSh) && readPod(nSt) && nSh <= 32u && nSt <= 32u;
          if (!ok) break;
          a.kind = static_cast<TritonKernelArg::Kind>(kind);
          a.slotIndex = slotIdx;
          a.isOutput = (isOut != 0);
          a.randomSlotIndex = randIdx;
          a.runtimeMember = rtMem;
          a.runtimeStateIndex = rtIdx;
          a.rangeShapeTable = (rngTbl != 0);
          a.scratchIndex = scIdx;
          a.dtype = static_cast<DataType>(dt);
          a.liveType = static_cast<DataType>(ldt);
          a.shapeKnown = (shKnown != 0);
          a.requiredAlignment = align;
          if (a.isTensor() && (a.slotIndex < 0 || static_cast<size_t>(a.slotIndex) >= activeCanonToReal.size())) {
            ok = false;
            break;
          }
          if (a.isScratch() && (a.scratchIndex < 0 || static_cast<size_t>(a.scratchIndex) >= nScratch)) {
            ok = false;
            break;
          }
          a.shape.resize(nSh);
          a.strides.resize(nSt);
          if (nSh > 0) ok = readBytes(a.shape.data(), nSh * sizeof(LongType));
          if (ok && nSt > 0) ok = readBytes(a.strides.data(), nSt * sizeof(LongType));
        }
        uint32_t objLen = 0;
        ok = ok && readPod(objLen) && objLen > 0u && objLen <= tmplBlob.size() - off;
        if (ok) {
          std::vector<char> objBytes(objLen);
          ok = readBytes(objBytes.data(), objLen);
          if (ok && hasValidCpuObjectHeader(objBytes)) {
            cs.kernel = makeLazyTritonCpuKernel(std::move(objBytes));
            loadedTmpl->stages.push_back(std::move(cs));
          } else {
            ok = false;
          }
        }
      }
    }
    if (!ok || off != tmplBlob.size()) return false;
    loadedOut = std::move(loadedTmpl);
    return true;
  };

  auto validatePolyTemplateEntry =
      [&](const std::shared_ptr<const RangeTemplateEntry>& entry, uint8_t polyMode,
          int64_t polyOuterRows, const std::vector<LongType>& activeCanonToReal,
          const std::unordered_map<LongType, PolyOperandLayout>& liveLayouts) -> bool {
    if (!entry || entry->stages.empty() || !entry->scratchBytes.empty()) return false;
    for (const CompiledStage& st : entry->stages) {
      if (st.cpuDynamicShapeMode != polyMode) return false;
      if (polyMode == 2u && st.cpuDynamicStaticOuterRows != polyOuterRows) return false;
      for (const TritonKernelArg& arg : st.args) {
        if (arg.isRuntimeState() || arg.isScratch()) return false;
        if (arg.isTensor()) {
          if (arg.slotIndex < 0 || static_cast<size_t>(arg.slotIndex) >= activeCanonToReal.size()) return false;
          const LongType liveId = activeCanonToReal[static_cast<size_t>(arg.slotIndex)];
          if (liveLayouts.find(liveId) == liveLayouts.end()) return false;
        }
      }
    }
    return true;
  };

  for (TritonPlannedStep& step : steps) {
    if (step.native) {
      ScheduleStep nativeStep;
      nativeStep.native = true;
      nativeStep.first = step.first;
      nativeStep.last = step.last;
      compiledSeg.schedule.push_back(nativeStep);
      audit.insert(audit.end(), std::make_move_iterator(step.nativeAudit.begin()),
                   std::make_move_iterator(step.nativeAudit.end()));
      DSP_DIAG(COMPILE, "TritonCpuGraphBackend: slots [%d-%d] run natively", step.first, step.last);
      continue;
    }

    TritonCompileRange& range = step.range;
    const int s = range.first;
    const int end = range.last;
    const int scratchBase = static_cast<int>(compiledSeg.scratchBytes.size());

    const bool templateEligible = buildRangeTemplateKey(range, canonToReal, templateKey);
    uint8_t polyMode = 0u;
    int64_t polyOuterRows = 0;
    const bool polyEligible = buildPolymorphicRangeTemplateKey(
        range, polyCanonToReal, polyTemplateKey, polyMode, polyOuterRows, polyLiveLayouts);
    std::vector<size_t> scratchBytes;
    std::vector<CompiledStage> compiledStages;
    std::vector<size_t> launchOrder;
    TritonStagedDispatch staged;
    bool hitTemplate = false;
    bool hitViaPoly = false;
    int compactionTotalScratchRel = -1;
    size_t compactionTotalByteOffset = 0;

    if (templateEligible || polyEligible) {
      std::shared_ptr<const RangeTemplateEntry> cachedPtr;
      if (templateEligible) {
        {
          std::lock_guard<std::mutex> lock(rangeTemplateCacheMtx);
          auto tmplIt = rangeTemplateCachePtr->find(templateKey);
          if (tmplIt != rangeTemplateCachePtr->end()) {
            cachedPtr = tmplIt->second;
            hitTemplate = true;
          }
        }
        if (!hitTemplate) {
          JitArtifactRequest tmplReq;
          tmplReq.engine = "triton-cpu";
          tmplReq.compilerVersion = kTmplDiskCompilerVersion;
          tmplReq.targetArch = kTmplDiskTargetArch;
          tmplReq.options = {"kind=range_template_v3", "opt=2"};
          tmplReq.source = &templateKey;
          std::vector<char> tmplBlob;
          const auto tDisk0 = profileObtain ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
          if (JitArtifactDiskCache::load(tmplReq, tmplBlob)) {
            std::shared_ptr<RangeTemplateEntry> loadedTmpl;
            if (deserializeRangeTemplateBlob(tmplBlob, canonToReal, loadedTmpl)) {
              if (profileObtain) {
                jitCompileUsTotal += std::chrono::duration_cast<std::chrono::microseconds>(
                                         std::chrono::steady_clock::now() - tDisk0)
                                         .count();
              }
              cachedPtr = loadedTmpl;
              hitTemplate = true;
              std::lock_guard<std::mutex> lock(rangeTemplateCacheMtx);
              if (rangeTemplateCachePtr->size() < kMaxRangeTemplates) {
                rangeTemplateCachePtr->emplace(templateKey, std::move(loadedTmpl));
              }
            } else {
              JitArtifactDiskCache::evict(tmplReq);
            }
          }
        }
      }
      if (!hitTemplate && polyEligible) {
        std::shared_ptr<const RangeTemplateEntry> polyCandidate;
        {
          std::lock_guard<std::mutex> lock(rangeTemplateCacheMtx);
          auto polyIt = polyRangeTemplateCachePtr->find(polyTemplateKey);
          if (polyIt != polyRangeTemplateCachePtr->end()) {
            polyCandidate = polyIt->second;
          }
        }
        if (polyCandidate &&
            validatePolyTemplateEntry(polyCandidate, polyMode, polyOuterRows, polyCanonToReal, polyLiveLayouts)) {
          cachedPtr = std::move(polyCandidate);
          hitTemplate = true;
          hitViaPoly = true;
        }
        if (!hitTemplate) {
          JitArtifactRequest polyReq;
          polyReq.engine = "triton-cpu";
          polyReq.compilerVersion = kTmplDiskCompilerVersion;
          polyReq.targetArch = kTmplDiskTargetArch;
          polyReq.options = {"kind=range_template_poly_v3", "opt=2"};
          polyReq.source = &polyTemplateKey;
          std::vector<char> polyBlob;
          const auto tDisk0 = profileObtain ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
          if (JitArtifactDiskCache::load(polyReq, polyBlob)) {
            std::shared_ptr<RangeTemplateEntry> loadedPoly;
            if (deserializeRangeTemplateBlob(polyBlob, polyCanonToReal, loadedPoly) &&
                validatePolyTemplateEntry(loadedPoly, polyMode, polyOuterRows, polyCanonToReal, polyLiveLayouts)) {
              if (profileObtain) {
                jitCompileUsTotal += std::chrono::duration_cast<std::chrono::microseconds>(
                                         std::chrono::steady_clock::now() - tDisk0)
                                         .count();
              }
              cachedPtr = loadedPoly;
              hitTemplate = true;
              hitViaPoly = true;
              std::lock_guard<std::mutex> lock(rangeTemplateCacheMtx);
              if (polyRangeTemplateCachePtr->size() < kMaxRangeTemplates) {
                polyRangeTemplateCachePtr->emplace(polyTemplateKey, std::move(loadedPoly));
              }
            } else {
              JitArtifactDiskCache::evict(polyReq);
            }
          }
        }
      }
      if (hitTemplate) {
        const std::vector<LongType>& activeCanonToReal = hitViaPoly ? polyCanonToReal : canonToReal;
        scratchBytes = cachedPtr->scratchBytes;
        launchOrder = cachedPtr->launchOrder;
        compactionTotalScratchRel = cachedPtr->compactionTotalScratchRel;
        compactionTotalByteOffset = cachedPtr->compactionTotalByteOffset;
        compiledStages.reserve(cachedPtr->stages.size());
        for (const CompiledStage& srcStage : cachedPtr->stages) {
          CompiledStage inst = srcStage;
          bool stageHasRangeTable = false;
          LongType stageMaxElems = 0;
          for (TritonKernelArg& arg : inst.args) {
            if (arg.isTensor()) {
              arg.slotIndex = static_cast<int>(activeCanonToReal[static_cast<size_t>(arg.slotIndex)]);
              if (hitViaPoly) {
                auto layoutIt = polyLiveLayouts.find(static_cast<LongType>(arg.slotIndex));
                if (layoutIt != polyLiveLayouts.end()) {
                  arg.shape = layoutIt->second.shape;
                  arg.strides = layoutIt->second.strides;
                  arg.shapeKnown = true;
                }
                const LongType elems = arg.elementCount();
                if (elems > stageMaxElems) stageMaxElems = elems;
              }
            } else if (arg.isScratch()) {
              arg.scratchIndex += scratchBase;
            } else if (arg.isRuntimeState() && arg.rangeShapeTable) {
              stageHasRangeTable = true;
            }
          }
          if (hitViaPoly && inst.cpuDynamicShapeMode != 0u && stageMaxElems > 0) {
            inst.gridX = computeCpuDirectDynamicGridX(stageMaxElems, inst.cpuDynamicShapeMode,
                                                      inst.cpuDynamicStaticOuterRows, inst.cpuDynamicGridPolicy);
          }
          if (stageHasRangeTable) {
            inst.rangeTableMembers = range.members;
            inst.rangeTableMemberSlots = range.memberSlots;
          }
          compiledStages.push_back(std::move(inst));
        }
        ++compiledStepCount;
        ++templateHitCount;
      }
    }

    if (!hitTemplate) {
      const std::string kernelPrefix =
          "triton_cpu_seg" + std::to_string(seg.def.startSlot) + "_" + std::to_string(s) + "_" + std::to_string(end);

      const auto tEmit0 = profileObtain ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      std::string emitFailure;
      runOnTritonCpuCompileStack([&]() {
        emitFailure = emitTritonStages(range.members, range.memberSlots, range.visibleOutputs, kernelPrefix, staged);
      });
      if (profileObtain) {
        emitUsTotal += std::chrono::duration_cast<std::chrono::microseconds>(
                           std::chrono::steady_clock::now() - tEmit0)
                           .count();
        ++compiledStepCount;
      }
      if (!emitFailure.empty()) {
        runOnTritonCpuCompileStack([&]() {
        for (auto& stage : staged.stages) releaseTritonIRModule(stage);
      });
        return failSegment("slots [" + std::to_string(s) + "-" + std::to_string(end) +
                               "]: Triton admitted but emission failed: " + emitFailure,
                           true);
      }

      // Host scratch sizes from the stage plan's logical descriptors
      // (KernelScratch{elements,type}). The bytes themselves are allocated per
      // invocation in executeSegment, never owned by this shared artifact.
      scratchBytes.resize(staged.scratch.size());
      for (size_t i = 0; i < staged.scratch.size(); ++i) {
        scratchBytes[i] =
            static_cast<size_t>(staged.scratch[i].elements) * DataTypeUtils::sizeOfElement(staged.scratch[i].type);
      }
      // A range's SCRATCH arguments index its own scratch; the segment's scratch
      // is every range's in order, so offset by what earlier ranges contributed
      // (TritonSegmentPlanner.h's rebaseScratchAndBindRuntimeState: scratchBase).

      bool rangeOk = true;
      bool canCacheTemplate = templateEligible;
      bool canDiskCacheTemplate = templateEligible;
      std::vector<std::vector<char>> stageObjBytesList;
      if (canDiskCacheTemplate) stageObjBytesList.reserve(staged.stages.size());
      for (auto& stage : staged.stages) {
        if (!stage.valid) {
          rangeOk = false;
          DSP_DIAG(COMPILE, "TritonCpuGraphBackend: slots [%d-%d] stage '%s' emission invalid: %s", s, end,
                   stage.kernelName.c_str(), stage.failureReason.c_str());
          break;
        }
        auto* moduleOp = static_cast<mlir::ModuleOp*>(stage.mlirModule);
        const auto tJit0 = profileObtain ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        std::vector<char> stageObjBytes;
        TritonCpuKernel kernel =
            compileTritonCpuKernelWithObj(*moduleOp, stage.kernelName, canDiskCacheTemplate ? &stageObjBytes : nullptr);
        if (profileObtain) {
          const int64_t dtUs = std::chrono::duration_cast<std::chrono::microseconds>(
                                   std::chrono::steady_clock::now() - tJit0)
                                   .count();
          jitCompileUsTotal += dtUs;
          auto& st = missStats[slots[s].ident.opName];
          st.count++;
          if (!templateEligible) st.ineligible++;
          st.jitUs += dtUs;
        }
        if (!kernel.isValid()) {
          rangeOk = false;
          DSP_DIAG(COMPILE, "TritonCpuGraphBackend: slots [%d-%d] stage '%s' JIT compile failed", s, end,
                   stage.kernelName.c_str());
          break;
        }
        if (canDiskCacheTemplate) {
          if (stageObjBytes.empty()) {
            canDiskCacheTemplate = false;
          } else {
            stageObjBytesList.push_back(std::move(stageObjBytes));
          }
        }
        CompiledStage compiled;
        compiled.kernel = kernel;
        compiled.args = stage.args;
        compiled.gridX = stage.gridX;
        compiled.cpuDynamicShapeMode = stage.cpuDynamicShapeMode;
        compiled.cpuDynamicStaticOuterRows = stage.cpuDynamicStaticOuterRows;
        compiled.cpuDynamicGridPolicy = stage.cpuDynamicGridPolicy;
        std::vector<int> stateMembers;
        bool hasRangeTable = false;
        const std::string stateFailure =
            rebaseScratchAndBindRuntimeState(range.members, scratchBase, scratchBytes.size(), compiled.args,
                                             stateMembers, &staged.rangeKernel, &hasRangeTable);
        if (!stateFailure.empty()) {
          rangeOk = false;
          DSP_DIAG(COMPILE, "TritonCpuGraphBackend: slots [%d-%d] stage '%s' argument binding failed: %s", s, end,
                   stage.kernelName.c_str(), stateFailure.c_str());
          break;
        }
        if (!stateMembers.empty()) {
          canCacheTemplate = false;
          canDiskCacheTemplate = false;
          compiled.runtimeStateMembers.resize(range.members.size());
          for (int member : stateMembers)
            compiled.runtimeStateMembers[static_cast<size_t>(member)] = range.members[static_cast<size_t>(member)];
        }
        if (hasRangeTable) {
          canDiskCacheTemplate = false;
          compiled.rangeTableMembers = range.members;
          compiled.rangeTableMemberSlots = range.memberSlots;
          compiled.rangeTableKernel = staged.rangeKernel;
        }
        compiledStages.push_back(std::move(compiled));
      }
      runOnTritonCpuCompileStack([&]() {
        for (auto& stage : staged.stages) releaseTritonIRModule(stage);
      });

      if (!rangeOk) {
        return failSegment("slots [" + std::to_string(s) + "-" + std::to_string(end) +
                               "]: Triton admitted but compilation failed",
                           true);
      }
      launchOrder = staged.launchOrder;
      if (range.members.size() == 1 &&
          range.members.front().compaction.kind != kernelspec::KernelSpec::CompactionKind::NONE) {
        const kernelspec::CompactionTotalScratch total =
            kernelspec::compactionTotalScratch(range.members.front().compaction);
        if (total.valid && total.buffer >= 0 && static_cast<size_t>(total.buffer) < staged.scratch.size()) {
          compactionTotalScratchRel = total.buffer;
          compactionTotalByteOffset =
              static_cast<size_t>(total.element) *
              DataTypeUtils::sizeOfElement(staged.scratch[static_cast<size_t>(total.buffer)].type);
        }
      }
      if (canCacheTemplate && !launchOrder.empty()) {
        auto tmpl = std::make_shared<RangeTemplateEntry>();
        tmpl->scratchBytes = scratchBytes;
        tmpl->launchOrder = launchOrder;
        tmpl->compactionTotalScratchRel = compactionTotalScratchRel;
        tmpl->compactionTotalByteOffset = compactionTotalByteOffset;
        tmpl->stages.reserve(compiledStages.size());
        bool mapOk = true;
        for (const CompiledStage& cs : compiledStages) {
          CompiledStage ts = cs;
          bool stageHasRangeTable = false;
          for (TritonKernelArg& arg : ts.args) {
            if (arg.isTensor()) {
              int cid = -1;
              const LongType targetId = static_cast<LongType>(arg.slotIndex);
              for (size_t i = 0; i < canonToReal.size(); ++i) {
                if (canonToReal[i] == targetId) {
                  cid = static_cast<int>(i);
                  break;
                }
              }
              if (cid < 0) {
                mapOk = false;
                break;
              }
              arg.slotIndex = cid;
            } else if (arg.isScratch()) {
              arg.scratchIndex -= scratchBase;
            } else if (arg.isRuntimeState()) {
              if (arg.rangeShapeTable) {
                stageHasRangeTable = true;
              } else {
                mapOk = false;
                break;
              }
            }
          }
          if (!mapOk) break;
          if (stageHasRangeTable) {
            ts.rangeTableMembers.clear();
            ts.rangeTableMemberSlots.clear();
          }
          tmpl->stages.push_back(std::move(ts));
        }
        if (mapOk) {
          bool canStorePolyTemplate =
              polyEligible && scratchBytes.empty() && polyCanonToReal == canonToReal && !tmpl->stages.empty();
          if (canStorePolyTemplate) {
            for (const CompiledStage& ts : tmpl->stages) {
              if (ts.cpuDynamicShapeMode != polyMode ||
                  (polyMode == 2u && ts.cpuDynamicStaticOuterRows != polyOuterRows)) {
                canStorePolyTemplate = false;
                break;
              }
              for (const TritonKernelArg& arg : ts.args) {
                if (arg.isRuntimeState() || arg.isScratch()) {
                  canStorePolyTemplate = false;
                  break;
                }
              }
              if (!canStorePolyTemplate) break;
            }
          }
          if (canDiskCacheTemplate && stageObjBytesList.size() == tmpl->stages.size()) {
            std::vector<char> tmplBlob;
            tmplBlob.reserve(4096);
            auto writeBytes = [&](const void* src, size_t n) {
              if (n == 0) return;
              const auto* p = static_cast<const char*>(src);
              tmplBlob.insert(tmplBlob.end(), p, p + n);
            };
            auto writePod = [&](const auto& v) { writeBytes(&v, sizeof(v)); };
            const uint32_t magic = 0x54524354u;
            const uint32_t ver = 3u;
            const uint32_t nScratch = static_cast<uint32_t>(tmpl->scratchBytes.size());
            const uint32_t nOrder = static_cast<uint32_t>(tmpl->launchOrder.size());
            const uint32_t nStages = static_cast<uint32_t>(tmpl->stages.size());
            const int32_t compScratchRel = static_cast<int32_t>(tmpl->compactionTotalScratchRel);
            const uint64_t compByteOff = static_cast<uint64_t>(tmpl->compactionTotalByteOffset);
            writePod(magic);
            writePod(ver);
            writePod(nScratch);
            writePod(nOrder);
            writePod(nStages);
            writePod(compScratchRel);
            writePod(compByteOff);
            for (size_t sb : tmpl->scratchBytes) {
              const uint64_t sb64 = static_cast<uint64_t>(sb);
              writePod(sb64);
            }
            for (size_t lo : tmpl->launchOrder) {
              const uint32_t lo32 = static_cast<uint32_t>(lo);
              writePod(lo32);
            }
            for (size_t si = 0; si < tmpl->stages.size(); ++si) {
              const CompiledStage& ts = tmpl->stages[si];
              const uint32_t gx = ts.gridX;
              const uint8_t dynMode = ts.cpuDynamicShapeMode;
              const int64_t dynOuterRows = ts.cpuDynamicStaticOuterRows;
              const uint8_t dynGridPol = ts.cpuDynamicGridPolicy;
              const uint32_t nArgs = static_cast<uint32_t>(ts.args.size());
              writePod(gx);
              writePod(dynMode);
              writePod(dynOuterRows);
              writePod(dynGridPol);
              writePod(nArgs);
              for (const TritonKernelArg& a : ts.args) {
                const uint8_t kind = static_cast<uint8_t>(a.kind);
                const int32_t slotIdx = a.slotIndex;
                const uint8_t isOut = a.isOutput ? 1u : 0u;
                const int32_t randIdx = a.randomSlotIndex;
                const int32_t rtMem = a.runtimeMember;
                const int32_t rtIdx = a.runtimeStateIndex;
                const uint8_t rngTbl = a.rangeShapeTable ? 1u : 0u;
                const int32_t scIdx = a.scratchIndex;
                const int32_t dt = static_cast<int32_t>(a.dtype);
                const int32_t ldt = static_cast<int32_t>(a.liveType);
                const uint8_t shKnown = a.shapeKnown ? 1u : 0u;
                const int32_t align = a.requiredAlignment;
                const uint32_t nSh = static_cast<uint32_t>(a.shape.size());
                const uint32_t nSt = static_cast<uint32_t>(a.strides.size());
                writePod(kind);
                writePod(slotIdx);
                writePod(isOut);
                writePod(randIdx);
                writePod(rtMem);
                writePod(rtIdx);
                writePod(rngTbl);
                writePod(scIdx);
                writePod(dt);
                writePod(ldt);
                writePod(shKnown);
                writePod(align);
                writePod(nSh);
                writePod(nSt);
                if (nSh > 0) writeBytes(a.shape.data(), nSh * sizeof(LongType));
                if (nSt > 0) writeBytes(a.strides.data(), nSt * sizeof(LongType));
              }
              const auto& obj = stageObjBytesList[si];
              const uint32_t objLen = static_cast<uint32_t>(obj.size());
              writePod(objLen);
              writeBytes(obj.data(), obj.size());
            }
            JitArtifactRequest tmplReq;
            tmplReq.engine = "triton-cpu";
            tmplReq.compilerVersion = kTmplDiskCompilerVersion;
            tmplReq.targetArch = kTmplDiskTargetArch;
            tmplReq.options = {"kind=range_template_v3", "opt=2"};
            tmplReq.source = &templateKey;
            JitArtifactDiskCache::store(tmplReq, tmplBlob);
            if (canStorePolyTemplate) {
              JitArtifactRequest polyReq;
              polyReq.engine = "triton-cpu";
              polyReq.compilerVersion = kTmplDiskCompilerVersion;
              polyReq.targetArch = kTmplDiskTargetArch;
              polyReq.options = {"kind=range_template_poly_v3", "opt=2"};
              polyReq.source = &polyTemplateKey;
              JitArtifactDiskCache::store(polyReq, tmplBlob);
            }
          }
          std::lock_guard<std::mutex> lock(rangeTemplateCacheMtx);
          if (canStorePolyTemplate && polyRangeTemplateCachePtr->size() < kMaxRangeTemplates) {
            polyRangeTemplateCachePtr->emplace(std::move(polyTemplateKey), tmpl);
          }
          if (rangeTemplateCachePtr->size() < kMaxRangeTemplates) {
            rangeTemplateCachePtr->emplace(std::move(templateKey), std::move(tmpl));
          }
        } else if (profileObtain) {
          ++mapFailCount;
        }
      } else if (profileObtain && !templateEligible) {
        ++ineligibleCount;
      }
    }

    for (int n = s; n <= end; ++n) {
      CompilationAuditEntry entry;
      entry.slotIndex = n;
      entry.opName = slots[n].ident.opName;
      entry.wasCompiled = true;
      entry.isNativeHandled = false;
      entry.reason = slots[n].frozenConstantSlot() ? "frozen constant bound as a compiled kernel input"
                                                   : "range [" + std::to_string(s) + "-" + std::to_string(end) + "]";
      audit.push_back(std::move(entry));
    }
    ScheduleStep compiledStep;
    compiledStep.first = s;
    compiledStep.last = end;
    compiledStep.stageBegin = compiledSeg.stages.size();
    // The stages in launchOrder (kernelspec::stageLaunchOrder): a stage a loop repeats runs once per
    // round, every entry the stage's one JIT-compiled kernel over the same arguments.
    if (launchOrder.empty() && !compiledStages.empty())
      return failSegment("slots [" + std::to_string(s) + "-" + std::to_string(end) + "]: no stage launch order", true);
    if (launchOrder.size() == 1 && compiledStages.size() == 1 && launchOrder[0] == 0) {
      compiledSeg.stages.push_back(std::move(compiledStages[0]));
    } else {
      for (size_t k : launchOrder) {
        if (k >= compiledStages.size())
          return failSegment("slots [" + std::to_string(s) + "-" + std::to_string(end) + "]: the launch order names stage " +
                                 std::to_string(k) + " of " + std::to_string(compiledStages.size()),
                             true);
        compiledSeg.stages.push_back(compiledStages[k]);
      }
    }
    compiledStep.stageEnd = compiledSeg.stages.size();
    // A compaction dispatch publishes its kept count in the stage scratch
    // (kernelspec::compactionTotalScratch: the final prefix buffer, the element
    // at the condition length). planDispatchRange chains only a MAP, REDUCE or
    // MATMUL producer with MAP members, so a compaction dispatch is always a
    // single-member range and this step's one slot owns the count. The index is
    // the segment-wide scratch index (this range's scratch starts at
    // scratchBase) and the offset is in bytes of that buffer's element type.
    if (compactionTotalScratchRel >= 0) {
      compiledStep.compactionTotalScratch = scratchBase + compactionTotalScratchRel;
      compiledStep.compactionTotalByteOffset = compactionTotalByteOffset;
    }
    for (auto& m : range.members) {
      appendEvidenceMemberUnique(std::move(m));
    }
    compiledSeg.schedule.push_back(compiledStep);
    compiledSeg.scratchBytes.insert(compiledSeg.scratchBytes.end(), scratchBytes.begin(), scratchBytes.end());
    DSP_DIAG(COMPILE, "TritonCpuGraphBackend: slots [%d-%d] compiled (%zu stage(s), templateHit=%d)", s, end,
             compiledStages.size(), hitTemplate ? 1 : 0);
  }

  if (profileObtain) {
    const auto tObtainEnd = std::chrono::steady_clock::now();
    const double totalMs = std::chrono::duration<double, std::milli>(tObtainEnd - tObtain0).count();
    const double dispatchMs = std::chrono::duration<double, std::milli>(tObtain1 - tObtain0).count();
    const double planMs = std::chrono::duration<double, std::milli>(tObtain2 - tObtain1).count();
    DSP_DIAG(TIMING,
             "triton_cpu_obtain_profile seg=[%d-%d] ops=%d steps=%zu compiledSteps=%d templateHits=%d "
             "ineligible=%d mapFail=%d total_ms=%.2f "
             "dispatch_ms=%.2f plan_ms=%.2f emit_ms=%.2f jit_ms=%.2f",
             first, last, last - first + 1, steps.size(), compiledStepCount, templateHitCount,
             ineligibleCount, mapFailCount, totalMs, dispatchMs,
             planMs, static_cast<double>(emitUsTotal) / 1000.0, static_cast<double>(jitCompileUsTotal) / 1000.0);
    if (!missStats.empty()) {
      std::vector<std::pair<std::string, MissStat>> sorted(missStats.begin(), missStats.end());
      std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
        return a.second.jitUs > b.second.jitUs;
      });
      std::string summary;
      for (size_t i = 0; i < sorted.size() && i < 8; ++i) {
        if (i > 0) summary += " ";
        summary += sorted[i].first + "=" + std::to_string(sorted[i].second.count) +
                   "(inel=" + std::to_string(sorted[i].second.ineligible) + "," +
                   std::to_string(static_cast<int>(sorted[i].second.jitUs / 1000)) + "." +
                   std::to_string(static_cast<int>((sorted[i].second.jitUs % 1000) / 100)) + "ms)";
      }
      DSP_DIAG(TIMING, "triton_cpu_obtain_misses seg=[%d-%d] %s", first, last, summary.c_str());
    }
  }

  compiledSeg.key = key;
  compiledSeg.audit = std::move(audit);
  compiledSeg.valid = true;
  compiledSeg.artifactIdentity = "triton_cpu/" + std::to_string(key.startSlot) + "-" + std::to_string(key.endSlot) +
                                 "/" + std::to_string(key.shapeKey) + "/" + std::to_string(key.segInternalDtypeHash) +
                                 "/" + std::to_string(key.dispatchFingerprint);
  auto published = std::make_shared<const CompiledSegment>(std::move(compiledSeg));
  std::shared_ptr<const CompiledSegment> shared;
  bool inserted = false;
  std::vector<std::shared_ptr<const CompiledSegment>> evicted;
  {
    std::lock_guard<std::mutex> lock(cacheMtx_);
    // A concurrent compile of the same key may have published first; both
    // programs are equivalent, so share the one already published.
    const auto entry = cache_.emplace(key, std::move(published));
    shared = entry.first->second;
    inserted = entry.second;
    auto& lru = tritonCpuCacheLru();
    if (inserted) {
      lru.insert(toLruKey(key), shared->stages.size());
      while (cache_.size() > 1 && (cache_.size() > kMaxCachedSegments || lru.totalStages > kMaxCachedStages)) {
        LruCacheKey victim;
        if (!lru.popOldest(victim)) break;
        const SegmentCacheKey segVictim{victim.startSlot, victim.endSlot, victim.shapeKey,
                                        victim.segInternalDtypeHash, victim.dispatchFingerprint};
        auto vit = cache_.find(segVictim);
        if (vit != cache_.end()) {
          evicted.push_back(std::move(vit->second));
          cache_.erase(vit);
        }
      }
    } else {
      lru.touch(toLruKey(key));
    }
  }
  evicted.clear();  // Release evicted mlir::ExecutionEngine instances outside cacheMtx_.
  // The program this compile inserted is the one compiled: its members' COMPILED evidence, once.
  if (inserted)
    for (const auto& member : shared->evidenceMembers)
      kernelspec::recordCentralLaneEvidence(kernelspec::kEngineTriton, member,
                                            kernelspec::CentralLaneEvidenceStage::COMPILED, shared->artifactIdentity);
  return shared;
}

Status TritonCpuGraphBackend::executeSegment(GraphSegment& seg, NativeSlot* slots, NDArray** externalInputs,
                                             int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                                             void* stream) {
  (void)stream;  // No execution stream concept on the host CPU launcher.

  // This overload carries no DynamicOutputResizer, so it can neither grow a
  // data-dependent output to the upper bound the compiled kernel addresses nor
  // narrow it to the kept count afterwards: launching here would write an
  // output sized for a stale extent or leave it at its upper bound for good.
  // Fail closed instead of doing either. The plan routes every segment of this
  // backend through the resizer-carrying overload (planningPolicy() sets
  // supportsDataDependentExtents); this overload stays reachable directly.
  if (seg.def.rangeHasDataDependentExtent) {
    const std::string message = "rangeHasDataDependentExtent segment reached the non-resizer executeSegment "
        "overload with no DynamicOutputResizer [" + std::string(name()) + " segment " +
        std::to_string(seg.def.startSlot) + "-" + std::to_string(seg.def.endSlot) +
        ", status=KERNEL_FAILURE (50)]";
    safeSetErrorContext(static_cast<int>(Status::KERNEL_FAILURE), message.c_str());
    return Status::KERNEL_FAILURE;
  }
  // No plan request on this overload (it stays reachable directly): a program the
  // segment lacks is described from the live arrays alone.
  return executeCompiledSegment(GraphBackendRequest{}, seg, slots, externalInputs, numExternalInputs, outputSlots,
                                totalOutputSlots, /*dynamicOutputResizer=*/nullptr);
}

// The resizer-carrying overload: grow -> launch -> narrow for a segment with
// a data-dependent output extent, the plain launch for every other segment
// (the plan routes all of this backend's segments here once planningPolicy()
// sets supportsDataDependentExtents, a request-level fact).
//
// Grow runs before anything else, including the program lookup, because the
// compaction program is emitted only for outputs described at their upper
// bound (CompactionTemplates.h's compactionProgramOf rejects any other
// extent): the live emission identity executeCompiledSegment hashes must be
// the grown one. Narrowing is per compiled step, inside executeCompiledSegment,
// so a step that follows the producer in the segment reads the true shape.
Status TritonCpuGraphBackend::executeSegment(const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
                                             NDArray** externalInputs, int numExternalInputs,
                                             NDArray** outputSlots, int totalOutputSlots, void* stream,
                                             DynamicOutputResizer* dynamicOutputResizer) {
  (void)stream;  // No execution stream concept on the host CPU launcher.
  if (!seg.def.rangeHasDataDependentExtent) {
    return executeCompiledSegment(request, seg, slots, externalInputs, numExternalInputs, outputSlots,
                                  totalOutputSlots, /*dynamicOutputResizer=*/nullptr);
  }
  auto fail = [&](const std::string& reason, Status status = Status::KERNEL_FAILURE) {
    const std::string message = reason + " [" + name() + " segment " + std::to_string(seg.def.startSlot) + "-" +
                                std::to_string(seg.def.endSlot) + ", status=" + statusName(status) + " (" +
                                std::to_string(static_cast<int>(status)) + ")]";
    safeSetErrorContext(static_cast<int>(status), message.c_str());
    return status;
  };
  if (dynamicOutputResizer == nullptr) {
    return fail("rangeHasDataDependentExtent segment admitted with no DynamicOutputResizer");
  }

  // Grow covers the data-dependent slots this lane compiles, as the CUDA
  // Triton lane grows only its compiled ranges: growDataDependentOutputs
  // serves lane-admitted compaction dispatches and never skips one. A slot
  // whose central dispatch is NATIVE (no KernelSpec row, or no description)
  // is planned native on every lane -- admission rejects a NATIVE dispatch --
  // and its native op sizes its own output (the native step in
  // executeCompiledSegment), so it has no lane contract to grow from.
  kernelspec::DeviceProfile device;
  const std::string profileRejection =
      kernelspec::findDeviceProfile(kernelspec::kEngineTriton, kTritonCpuDeviceOrdinal, device);
  if (!profileRejection.empty()) return fail(profileRejection);
  for (int s = seg.def.startSlot; s <= seg.def.endSlot; ++s) {
    if (!slots[s].hasDynamicOutputSize()) continue;
    const kernelspec::RowDispatch dispatch = dispatchLaneSlot(device, request, slots, s, s + 1, outputSlots,
                                                              totalOutputSlots, externalInputs, numExternalInputs);
    if (dispatch.kind == kernelspec::RowProgramKind::NATIVE) {
      DSP_DIAG(EXECUTE, "TritonCpuGraphBackend: seg[%d-%d] slot %d (%s) runs native and sizes its own output: %s",
               seg.def.startSlot, seg.def.endSlot, s, slots[s].ident.opName.c_str(), dispatch.nativeReason.c_str());
      continue;
    }
    std::string growFailReason;
    if (kernelspec::growDataDependentOutputs(kernelspec::kEngineTriton, kTritonCpuDeviceOrdinal, slots, s, s,
                                             externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                                             dynamicOutputResizer, growFailReason) != Status::OK) {
      return fail(growFailReason);
    }
  }
  return executeCompiledSegment(request, seg, slots, externalInputs, numExternalInputs, outputSlots,
                                totalOutputSlots, dynamicOutputResizer);
}

Status TritonCpuGraphBackend::executeCompiledSegment(const GraphBackendRequest& request, GraphSegment& seg,
                                                     NativeSlot* slots, NDArray** externalInputs,
                                                     int numExternalInputs, NDArray** outputSlots,
                                                     int totalOutputSlots,
                                                     DynamicOutputResizer* dynamicOutputResizer) {
  auto failSegment = [&](const std::string& reason) {
    const std::string message = reason + " [Triton CPU segment " + std::to_string(seg.def.startSlot) + "-" +
                                std::to_string(seg.def.endSlot) + ", status=KERNEL_FAILURE (50)]";
    auto* errorRef = LaunchContext::defaultContext()->errorReference();
    errorRef->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
    errorRef->setErrorMessage(message);
    return Status::KERNEL_FAILURE;
  };

  // The segment owns its programs (compileSegment published them on it);
  // the process-wide cache is never consulted for ownership, so
  // invalidateCache() cannot break a segment that already compiled.
  if (seg.compiledGraphBackendArtifactOwner != this || !seg.compiledGraphBackendArtifact) {
    DSP_DIAG(EXECUTE, "TritonCpuGraphBackend: seg[%d-%d] has no owned compiled artifact", seg.def.startSlot,
             seg.def.endSlot);
    return Status::BAD_GRAPH;
  }
  // Retained for the whole invocation.
  auto owned = std::static_pointer_cast<SegmentArtifacts>(seg.compiledGraphBackendArtifact);
  if (owned->shapeKey != seg.def.shapeKeyState.compiledShapeKey ||
      seg.compiledGraphBackendArtifactShapeKey != owned->shapeKey) {
    DSP_DIAG(EXECUTE, "TritonCpuGraphBackend: seg[%d-%d] has a stale compiled artifact", seg.def.startSlot,
             seg.def.endSlot);
    return Status::BAD_GRAPH;
  }
  // Fast ABA-safe operand shapeInfo-pointer check before scanning all slots via makeCacheKey()/segmentEmissionIdentity():
  // ConstantShapeBuffer pointers are immutable, so identical shapeInfo() pointers for every referenced input/output array
  // in [startSlot..endSlot] plus unchanged dispatchFingerprint, runtimeValueGeneration, and slots pointer guarantee the
  // exact same SegmentCacheKey without allocating slotCompilationIArgs/TArgs vectors on every warm replay.
  struct FastVariantSnapshot {
    std::weak_ptr<SegmentArtifacts> weakOwned;
    std::weak_ptr<const CompiledSegment> weakVariant;
    uint64_t dispatchFingerprint = 0;
    uint64_t runtimeValueGen = 0;
    const NativeSlot* slotsPtr = nullptr;
    int startSlot = -1;
    int endSlot = -1;
    // sourceIndex >= 0 -> outputSlots[sourceIndex]; sourceIndex < 0 -> externalInputs[-(sourceIndex + 1)]
    std::vector<std::pair<int, const LongType*>> operands;
  };
  static thread_local std::unordered_map<const SegmentArtifacts*, FastVariantSnapshot> tl_fastVariants;

  const uint64_t liveDispatchFp = config::DispatchEpoch::getInstance().fingerprint();
  const bool fastEligible = !seg.def.hasValueDepOps && !kernelspec::artifactCacheWitnessEnabled();
  std::shared_ptr<const CompiledSegment> compiledSeg;

  if (fastEligible) {
    auto it = tl_fastVariants.find(owned.get());
    if (it != tl_fastVariants.end()) {
      const FastVariantSnapshot& snap = it->second;
      auto lockedOwned = snap.weakOwned.lock();
      auto lockedVariant = snap.weakVariant.lock();
      if (lockedOwned.get() == owned.get() &&
          lockedVariant != nullptr &&
          lockedVariant->valid &&
          snap.dispatchFingerprint == liveDispatchFp &&
          snap.runtimeValueGen == seg.exec.runtimeValueGeneration &&
          snap.slotsPtr == slots &&
          snap.startSlot == seg.def.startSlot &&
          snap.endSlot == seg.def.endSlot) {
        bool allMatch = true;
        for (const auto& entry : snap.operands) {
          const int src = entry.first;
          NDArray* arr = nullptr;
          if (src < 0) {
            const int ext = -(src + 1);
            if (externalInputs != nullptr && ext < numExternalInputs) arr = externalInputs[ext];
          } else if (outputSlots != nullptr && src < totalOutputSlots) {
            arr = outputSlots[src];
          }
          const LongType* liveInfo = (arr != nullptr && arr->hasValidShapeInfo()) ? arr->shapeInfo() : nullptr;
          if (liveInfo != entry.second) {
            allMatch = false;
            break;
          }
        }
        if (allMatch) {
          compiledSeg = std::move(lockedVariant);
        }
      }
    }
  }

  if (compiledSeg == nullptr) {
    const SegmentCacheKey key =
        makeCacheKey(seg, owned->shapeKey, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
    {
      std::lock_guard<std::mutex> lock(owned->mtx);
      for (const auto& variant : owned->variants)
        if (variant->key == key) compiledSeg = variant;
    }
    if (compiledSeg == nullptr) {
      // Same shape key, different emission identity (an internal layout or a
      // baked argument value changed): that program is obtained once and kept
      // with the segment, like a CPU-MLIR binding variant.
      std::string failure;
      bool admitted = false;
      compiledSeg = obtainProgram(request, seg, key, slots, externalInputs, numExternalInputs, outputSlots,
                                  totalOutputSlots, owned->totalSlots, owned->requestedOutputs.data(),
                                  static_cast<int>(owned->requestedOutputs.size()), failure, admitted);
      if (compiledSeg == nullptr) return failSegment("failed to compile the live emission identity: " + failure);
      std::lock_guard<std::mutex> lock(owned->mtx);
      owned->variants.push_back(compiledSeg);
    }
    if (fastEligible && compiledSeg->valid && slots != nullptr && seg.def.startSlot >= 0 &&
        seg.def.endSlot >= seg.def.startSlot) {
      if (tl_fastVariants.size() >= 4096) {
        for (auto it = tl_fastVariants.begin(); it != tl_fastVariants.end(); ) {
          if (it->second.weakOwned.expired()) it = tl_fastVariants.erase(it);
          else ++it;
        }
        if (tl_fastVariants.size() >= 4096) tl_fastVariants.clear();
      }
      FastVariantSnapshot snap;
      snap.weakOwned = owned;
      snap.weakVariant = compiledSeg;
      snap.dispatchFingerprint = liveDispatchFp;
      snap.runtimeValueGen = seg.exec.runtimeValueGeneration;
      snap.slotsPtr = slots;
      snap.startSlot = seg.def.startSlot;
      snap.endSlot = seg.def.endSlot;
      std::unordered_set<int> seenSrc;
      auto recordSrc = [&](int src) {
        if (!seenSrc.insert(src).second) return;
        NDArray* arr = nullptr;
        if (src < 0) {
          const int ext = -(src + 1);
          if (externalInputs != nullptr && ext < numExternalInputs) arr = externalInputs[ext];
        } else if (outputSlots != nullptr && src < totalOutputSlots) {
          arr = outputSlots[src];
        }
        const LongType* info = (arr != nullptr && arr->hasValidShapeInfo()) ? arr->shapeInfo() : nullptr;
        snap.operands.emplace_back(src, info);
      };
      for (int s = seg.def.startSlot; s <= seg.def.endSlot; ++s) {
        const NativeSlot& slot = slots[s];
        for (int i = 0; i < slot.wiring.numInputs; ++i) recordSrc(slot.wiring.inputSourceIndices[i]);
        for (int o = 0; o < slot.wiring.numOutputs; ++o) recordSrc(slot.wiring.outputSlotIndices[o]);
      }
      tl_fastVariants[owned.get()] = std::move(snap);
    }
  }
  if (!compiledSeg->valid) return failSegment("the segment's compiled program is invalid");

  // Fail closed before anything runs: a native step needs the plan's executor.
  for (const ScheduleStep& step : compiledSeg->schedule) {
    if (step.native && !nativeExecutor_) {
      return failSegment("slots [" + std::to_string(step.first) + "-" + std::to_string(step.last) +
                         "] run natively inside this segment but no NativeSlotExecutor is installed");
    }
  }

  // Stage scratch belongs to this invocation (CPU-MLIR's runtime-bytes
  // model): two plans or threads sharing the compiled artifact never share
  // intermediate storage.
  std::vector<std::vector<uint8_t>> scratch(compiledSeg->scratchBytes.size());
  for (size_t i = 0; i < scratch.size(); ++i) scratch[i].resize(compiledSeg->scratchBytes[i]);

  // One execution's RUNTIME_STATE staging (kernelspec::RuntimeStateStaging,
  // RuntimeStateStaging.h): the same shared host-side policy
  // MlirCpuGraphBackend::executeSegment uses, not GPU's device-resident
  // lease/advance (GpuRuntimeStateBinding.h is CUDA-only). Scoped to the
  // whole segment execution, not one stage, so bind() calls across stages see
  // the sequential state ordering real execution would produce; commit()
  // (below, after the schedule loop) publishes every staged copy to its live
  // generator only once this whole call has fully succeeded.
  kernelspec::RuntimeStateStaging staging;
  // The RUNTIME_STATE words of each stateful dispatch in this execution, keyed
  // by the dispatch's plan slot (TritonKernelArg::randomSlotIndex). Every stage
  // of a dispatch takes its RUNTIME_STATE operands (tritonStageArguments), and
  // they must all read the same words while the dispatch's generator advances
  // once -- as on the CUDA lane, which leases one binding per dispatch and
  // advances only on its last state-reading stage. So the dispatch's first
  // stage binds it and its later stages reuse the words. The map's nodes keep
  // each dispatch's buffers at fixed addresses for every launch that binds them.
  std::unordered_map<int, std::vector<std::vector<uint8_t>>> boundRuntimeState;

  // The output slots of every data-dependent slot a compiled step narrowed
  // earlier in this invocation. A compiled stage reads its operands at the
  // extents it was emitted with, so one that reads such an output at a
  // different extent would address elements the producer never wrote.
  std::vector<int> narrowedOutputs;

  auto isComputeHeavyOp = [](const std::string& name) -> bool {
    return name == "swish_mul" || name == "swish" || name == "silu" || name == "sigmoid" ||
           name == "softplus" || name == "gelu" || name == "precise_gelu" || name == "tanh" ||
           name == "exp" || name == "erf" || name == "log" || name == "pow" ||
           name == "mish" || name == "elu" || name == "selu";
  };

  auto launchStage = [&](const CompiledStage& stage, bool computeHeavy, bool isMatmul) -> Status {
    int64_t stackTable[32];
    std::vector<int64_t> heapTable;
    int64_t* tablePtr = stackTable;
    if (stage.args.size() > 32) {
      heapTable.assign(stage.args.size(), 0);
      tablePtr = heapTable.data();
    } else {
      std::memset(stackTable, 0, stage.args.size() * sizeof(int64_t));
    }
    std::vector<uint8_t> rangeShapeTableBytesStorage;
    int64_t elementCount = 0;
    // rebaseScratchAndBindRuntimeState (TritonSegmentPlanner.h, called from
    // obtainProgram above) requires every runtime-state operand of every range
    // member to be bound on this stage, so each member's one binding
    // (boundRuntimeState, keyed by its plan slot) covers every RUNTIME_STATE
    // argument index of that member below.
    for (size_t i = 0; i < stage.args.size(); ++i) {
      const TritonKernelArg& arg = stage.args[i];
      // Invariant: only a device-memory lane is given the kernel status record
      // (kernelspec::dispatchRecordsKernelStatus); the triton-cpu device is host
      // memory (applyHostCpuFacts), so no stage of it ever binds one.
      if (arg.isStatusRecord())
        THROW_EXCEPTION("TritonCpuGraphBackend: a stage binds a kernel status record, which the host triton-cpu "
                        "device is never given");
      if (arg.isScratch()) {
        if (arg.scratchIndex < 0 || static_cast<size_t>(arg.scratchIndex) >= scratch.size())
          return failSegment("stage scratch " + std::to_string(arg.scratchIndex) + " is not allocated");
        tablePtr[i] = reinterpret_cast<int64_t>(scratch[static_cast<size_t>(arg.scratchIndex)].data());
        continue;
      }
      if (arg.isRuntimeState()) {
        if (arg.rangeShapeTable) {
          if (stage.rangeTableMembers.empty() || stage.rangeTableMemberSlots.size() != stage.rangeTableMembers.size())
            return failSegment("stage argument " + std::to_string(i) + " has no bound range SHAPE_TABLE");
          bool needsLiveIArgs = stage.rangeTableKernel.shapeTableLayout.arguments() > 0;
          if (!needsLiveIArgs) {
            for (const auto& member : stage.rangeTableMembers) {
              if (member.kind == kernelspec::RowProgramKind::TOKEN_SAMPLER ||
                  member.kind == kernelspec::RowProgramKind::TOKEN_FILTER) {
                needsLiveIArgs = true;
                break;
              }
            }
          }
          if (!needsLiveIArgs && stage.rangeTableMemberSlots.size() == 1) {
            static const std::vector<std::vector<LongType>> kSingleEmptyIArgs(1);
            rangeShapeTableBytesStorage =
                kernelspec::rangeShapeTableBytes(stage.rangeTableMembers, stage.rangeTableKernel, kSingleEmptyIArgs);
          } else if (!needsLiveIArgs) {
            std::vector<std::vector<LongType>> emptyIArgs(stage.rangeTableMemberSlots.size());
            rangeShapeTableBytesStorage =
                kernelspec::rangeShapeTableBytes(stage.rangeTableMembers, stage.rangeTableKernel, emptyIArgs);
          } else {
            std::vector<std::vector<LongType>> memberIArgs;
            memberIArgs.reserve(stage.rangeTableMemberSlots.size());
            for (size_t m = 0; m < stage.rangeTableMemberSlots.size(); ++m) {
              const NativeSlot& memberSlot = slots[stage.rangeTableMemberSlots[m]];
              const auto liveIArgs = memberSlot.args.runtimeIArgs();
              if (!stage.rangeTableMembers[m].runtimeState.empty()) {
                const std::string rejected =
                    kernelspec::runtimeStateBindingRejection(stage.rangeTableMembers[m], liveIArgs);
                if (!rejected.empty()) return failSegment("stage argument " + std::to_string(i) + ": " + rejected);
              }
              memberIArgs.push_back(liveIArgs);
            }
            rangeShapeTableBytesStorage =
                kernelspec::rangeShapeTableBytes(stage.rangeTableMembers, stage.rangeTableKernel, memberIArgs);
          }
          if (rangeShapeTableBytesStorage.empty())
            return failSegment("stage argument " + std::to_string(i) + " staged empty range SHAPE_TABLE bytes");
          tablePtr[i] = reinterpret_cast<int64_t>(rangeShapeTableBytesStorage.data());
          continue;
        }
        if (arg.randomSlotIndex < 0) return failSegment("stage argument " + std::to_string(i) + " names no slot");
        if (arg.runtimeMember < 0 || static_cast<size_t>(arg.runtimeMember) >= stage.runtimeStateMembers.size())
          return failSegment("stage argument " + std::to_string(i) + " names no range member's runtime state");
        const kernelspec::RowDispatch& member = stage.runtimeStateMembers[static_cast<size_t>(arg.runtimeMember)];
        auto bound = boundRuntimeState.find(arg.randomSlotIndex);
        if (bound == boundRuntimeState.end()) {
          const NativeSlot& randomSlot = slots[arg.randomSlotIndex];
          const bool needsGenerator = kernelspec::runtimeStateMemberNeedsGenerator(member);
          if (needsGenerator && randomSlot.runtimeRandomGenerator == nullptr)
            return failSegment("stage argument " + std::to_string(i) +
                               ": central GENERATOR input has no live plan generator");
          bound = boundRuntimeState
                      .emplace(arg.randomSlotIndex,
                               staging.bind(member, randomSlot.runtimeRandomGenerator, randomSlot.args.runtimeIArgs(),
                                            randomSlot.args.runtimeTArgs()))
                      .first;
        }
        const std::vector<std::vector<uint8_t>>& runtimeStateBytes = bound->second;
        if (arg.runtimeStateIndex < 0 || static_cast<size_t>(arg.runtimeStateIndex) >= runtimeStateBytes.size())
          return failSegment("stage argument " + std::to_string(i) + " has no staged runtime-state bytes");
        tablePtr[i] = reinterpret_cast<int64_t>(runtimeStateBytes[static_cast<size_t>(arg.runtimeStateIndex)].data());
        continue;
      }
      NDArray* arr = planSourceArray(arg.slotIndex, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
      if (arr == nullptr) {
        return failSegment("stage argument " + std::to_string(i) + " (slot " + std::to_string(arg.slotIndex) +
                           ") resolved to a null array");
      }
      if (!arg.isOutput && arg.shapeKnown && !narrowedOutputs.empty() &&
          std::find(narrowedOutputs.begin(), narrowedOutputs.end(), arg.slotIndex) != narrowedOutputs.end() &&
          arr->lengthOf() != arg.elementCount()) {
        return failSegment("stage argument " + std::to_string(i) + " (slot " + std::to_string(arg.slotIndex) +
                           ") was emitted for " + std::to_string(static_cast<long long>(arg.elementCount())) +
                           " elements but its data-dependent producer narrowed it to " +
                           std::to_string(static_cast<long long>(arr->lengthOf())) +
                           " earlier in this segment");
      }
      tablePtr[i] = reinterpret_cast<int64_t>(arr->buffer());
      if (stage.cpuDynamicShapeMode != 0u) {
        if (stage.cpuDynamicShapeMode == 2u) {
          if (!tritonCpuIsDenseC(arr)) {
            return failSegment("stage argument " + std::to_string(i) + " (slot " + std::to_string(arg.slotIndex) +
                               ") is non-dense-C for dynamic ROW_BROADCAST CPU direct stage");
          }
        } else {
          if (!tritonCpuIsDenseC(arr) && !tritonCpuIsDenseF(arr)) {
            return failSegment("stage argument " + std::to_string(i) + " (slot " + std::to_string(arg.slotIndex) +
                               ") is non-contiguous for dynamic CPU direct stage");
          }
        }
        const LongType liveElems = arr->lengthOf();
        if (liveElems <= 0) {
          return failSegment("stage argument " + std::to_string(i) + " (slot " + std::to_string(arg.slotIndex) +
                             ") has non-positive element count for dynamic CPU direct stage");
        }
        if (liveElems > elementCount) elementCount = liveElems;
      } else {
        if (arg.elementCount() > elementCount) elementCount = arg.elementCount();
      }
    }
    uint32_t liveGridX = stage.gridX;
    if (stage.cpuDynamicShapeMode != 0u) {
      if (elementCount <= 0) {
        return failSegment("TritonCpuGraphBackend: dynamic CPU direct stage resolved empty elementCount");
      }
      if (stage.cpuDynamicShapeMode == 2u) {
        if (stage.cpuDynamicStaticOuterRows <= 0 ||
            (elementCount % stage.cpuDynamicStaticOuterRows) != 0) {
          return failSegment("TritonCpuGraphBackend: dynamic ROW_BROADCAST elementCount=" +
                             std::to_string(static_cast<long long>(elementCount)) +
                             " is not divisible by staticOuterRows=" +
                             std::to_string(static_cast<long long>(stage.cpuDynamicStaticOuterRows)));
        }
      }
      liveGridX = computeCpuDirectDynamicGridX(elementCount, stage.cpuDynamicShapeMode,
                                               stage.cpuDynamicStaticOuterRows, stage.cpuDynamicGridPolicy);
    }
    DSP_DIAG(EXECUTE, "TritonCpuGraphBackend: LAUNCH ARGS: [%d-%d] nElements=%lld gridX=%u dynMode=%u wideIndex=%d",
             seg.def.startSlot, seg.def.endSlot, static_cast<long long>(elementCount), liveGridX,
             static_cast<unsigned>(stage.cpuDynamicShapeMode),
             elementCount > static_cast<sd::LongType>(std::numeric_limits<int32_t>::max()) ? 1 : 0);
    (void)computeHeavy;
    (void)isMatmul;
    // Dispatch all compiled stages through CpuKernelLauncher::launch onto the unified physical-core
    // spin pool (CpuDecodeSpinPool / CpuWideSpinPool) shared with oneDNN (WorkerPoolThreadpool),
    // eliminating ThreadPool CV wake latency and core contention between parallel_tad and still-spinning
    // oneDNN wide spin workers on vocoder conv1d -> fused elementwise chains.
    TritonCpuKernel resolvedKernel;
    if (!resolveTritonCpuKernel(stage.kernel, resolvedKernel)) {
      return failSegment("TritonCpuGraphBackend: lazy JIT object load failed");
    }
    if (!CpuKernelLauncher::launch(resolvedKernel, tablePtr, elementCount, liveGridX)) {
      return failSegment("CpuKernelLauncher::launch failed");
    }
    return Status::OK;
  };

  // The kept count a compiled step's stages published: the INT64 element at
  // the step's recorded byte offset in its recorded scratch buffer. Read right
  // after the step, while this invocation's scratch is alive.
  auto readCompactionTotal = [&](const ScheduleStep& step, LongType& count, std::string& reason) -> bool {
    if (step.compactionTotalScratch < 0) {
      reason = "the compiled step publishes no compaction total";
      return false;
    }
    if (static_cast<size_t>(step.compactionTotalScratch) >= scratch.size()) {
      reason = "the recorded compaction-total scratch buffer " + std::to_string(step.compactionTotalScratch) +
               " is not allocated";
      return false;
    }
    const std::vector<uint8_t>& bytes = scratch[static_cast<size_t>(step.compactionTotalScratch)];
    if (step.compactionTotalByteOffset > bytes.size() || bytes.size() - step.compactionTotalByteOffset < sizeof(LongType)) {
      reason = "the recorded compaction-total byte offset " + std::to_string(step.compactionTotalByteOffset) +
               " exceeds this invocation's scratch buffer of " + std::to_string(bytes.size()) + " bytes";
      return false;
    }
    std::memcpy(&count, bytes.data() + step.compactionTotalByteOffset, sizeof(LongType));
    return true;
  };

  // Narrows every data-dependent output of compiled step `step` to the kept
  // count its own stages just published (kernelspec::shrinkDataDependentOutputs
  // asks the reader once per data-dependent slot of [first, last]). Done per
  // step, not once after the schedule, so a step that follows the producer --
  // native or compiled -- observes the true shape. provenNonCaptured is true
  // because this backend's artifact kind is DIRECT_COMPILED (planningPolicy()):
  // no platform replay handle exists, executionPolicy() leaves
  // allowPlatformGraphReplay false, and every stage is invoked directly and
  // synchronously by CpuKernelLauncher::launch, so no step of this backend ever
  // runs inside a captured or replayed region.
  auto narrowStepOutputs = [&](const ScheduleStep& step) -> Status {
    TritonCpuCompactionCountReader reader;
    bool dataDependent = false;
    for (int s = step.first; s <= step.last; ++s) {
      if (!slots[s].hasDynamicOutputSize()) continue;
      dataDependent = true;
      LongType count = 0;
      std::string readFailure;
      if (readCompactionTotal(step, count, readFailure)) {
        DSP_DIAG(EXECUTE, "TritonCpuGraphBackend: seg[%d-%d] slot %d (%s) kept count %lld", seg.def.startSlot,
                 seg.def.endSlot, s, slots[s].ident.opName.c_str(), static_cast<long long>(count));
        reader.record(s, count);
      } else {
        reader.recordFailure(s, readFailure);
      }
    }
    if (!dataDependent) return Status::OK;
    std::string shrinkFailReason;
    if (kernelspec::shrinkDataDependentOutputs(kernelspec::kEngineTriton, kTritonCpuDeviceOrdinal, slots, step.first,
                                               step.last, externalInputs, numExternalInputs, outputSlots,
                                               totalOutputSlots, dynamicOutputResizer, reader, /*stream=*/nullptr,
                                               /*provenNonCaptured=*/true, shrinkFailReason) != Status::OK) {
      return failSegment(shrinkFailReason);
    }
    for (int s = step.first; s <= step.last; ++s) {
      if (!slots[s].hasDynamicOutputSize()) continue;
      for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
        const int outputSlot = slots[s].wiring.outputSlotIndices[o];
        if (outputSlot >= 0) narrowedOutputs.push_back(outputSlot);
      }
    }
    return Status::OK;
  };

  const bool doCpuProfile =
      dspDiagEnabled(DSP_DIAG_TIMING) && dspDiagLevel() == DSP_LEVEL_FULL && compiledSeg->schedule.size() >= 5;
  const bool recordProfile = doCpuProfile && (seg.exec.executionCount == 1 || seg.exec.executionCount == 4);
  struct CpuOpAgg {
    double totalUs = 0.0;
    double maxUs = 0.0;
    int count = 0;
  };
  struct CpuStepSample {
    std::string label;
    int first = 0;
    int last = 0;
    double us = 0.0;
  };
  std::unordered_map<std::string, CpuOpAgg> opAgg;
  std::vector<CpuStepSample> topSteps;
  double totalCompiledUs = 0.0;
  double totalNativeUs = 0.0;
  if (recordProfile) topSteps.reserve(compiledSeg->schedule.size());

  const bool canSkipFrozenSlots = (!seg.def.allFrozenConstants || seg.exec.executionCount >= 1) && slots != nullptr;
  auto isSlotFrozenValid = [&](int s) -> bool {
    if (!canSkipFrozenSlots) return false;
    const NativeSlot& sl = slots[s];
    if (!sl.frozenConstantSlot()) return false;
    if (sl.deadFrozenIntermediate) return true;
    for (int o = 0; o < sl.wiring.numOutputs; ++o) {
      const int si = sl.wiring.outputSlotIndices[o];
      if (si < 0 || si >= totalOutputSlots || outputSlots[si] == nullptr) return false;
      DataBuffer* db = outputSlots[si]->dataBuffer();
      if (db == nullptr || db->isClosed()) return false;
      if (o < static_cast<int>(sl.frozenOutputPtrs.size()) && sl.frozenOutputPtrs[o] != nullptr &&
          db->primary() != sl.frozenOutputPtrs[o]) {
        return false;
      }
    }
    return true;
  };

  // Wave 105 v5 CPU: Cache per-output-slot consumer counts across ALL segments of the same plan
  // in thread_local storage keyed by static plan topology (slots, totalSlots, totalOutputSlots, reqCount, sampleHash).
  // Deliberately omits owned->shapeKey (which is per-segment, not plan-wide!) so all 147 Piper & 71 Kokoro segments hit!
  // Eliminates ~22 us x ~45 segments = ~1.0 ms/inference of repeated 3,946-slot scans + 16 KB heap allocs!
  struct CachedPlanUseCount {
    const NativeSlot* slots = nullptr;
    int totalSlots = 0;
    int totalOutputSlots = 0;
    size_t reqCount = 0;
    uint64_t sampleHash = 0;
    std::vector<int> useCount;
  };
  static thread_local CachedPlanUseCount s_cachedPlanUseCount;
  static const std::vector<int> s_emptyUseCount;
  const std::vector<int>* planSlotUseCountPtr = &s_emptyUseCount;
  auto ensurePlanSlotUseCount = [&]() {
    if (planSlotUseCountPtr != &s_emptyUseCount) return;
    const int nSlots = (owned != nullptr) ? owned->totalSlots : 0;
    const size_t nReq = (owned != nullptr) ? owned->requestedOutputs.size() : 0u;
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
    if (slots != nullptr && nSlots > 0) {
      const int sampleIdxs[5] = {0, nSlots / 4, nSlots / 2, (nSlots * 3) / 4, nSlots - 1};
      for (int idx : sampleIdxs) {
        const auto& w = slots[idx].wiring;
        mix(static_cast<uint64_t>(slots[idx].ident.opName.size()));
        mix(static_cast<uint64_t>(w.numInputs));
        mix(static_cast<uint64_t>(w.numOutputs));
        if (w.inputSourceIndices != nullptr && w.numInputs > 0) mix(static_cast<uint64_t>(w.inputSourceIndices[0]));
        if (w.outputSlotIndices != nullptr && w.numOutputs > 0) mix(static_cast<uint64_t>(w.outputSlotIndices[0]));
      }
    }
    if (owned != nullptr) {
      for (int req : owned->requestedOutputs) mix(static_cast<uint64_t>(req));
    }
    if (s_cachedPlanUseCount.slots == slots && s_cachedPlanUseCount.totalSlots == nSlots &&
        s_cachedPlanUseCount.totalOutputSlots == totalOutputSlots &&
        s_cachedPlanUseCount.reqCount == nReq && s_cachedPlanUseCount.sampleHash == h &&
        static_cast<int>(s_cachedPlanUseCount.useCount.size()) == std::max(0, totalOutputSlots)) {
      planSlotUseCountPtr = &s_cachedPlanUseCount.useCount;
      return;
    }
    s_cachedPlanUseCount.useCount.assign(static_cast<size_t>(std::max(0, totalOutputSlots)), 0);
    if (slots != nullptr && owned != nullptr && owned->totalSlots > 0) {
      for (int s = 0; s < owned->totalSlots; ++s) {
        const auto& w = slots[s].wiring;
        if (w.inputSourceIndices == nullptr) continue;
        for (int i = 0; i < w.numInputs; ++i) {
          const int src = w.inputSourceIndices[i];
          if (src >= 0 && src < totalOutputSlots) {
            s_cachedPlanUseCount.useCount[static_cast<size_t>(src)]++;
          }
        }
      }
    }
    if (owned != nullptr) {
      for (int req : owned->requestedOutputs) {
        if (req >= 0 && req < totalOutputSlots) {
          s_cachedPlanUseCount.useCount[static_cast<size_t>(req)]++;
        }
      }
    }
    s_cachedPlanUseCount.slots = slots;
    s_cachedPlanUseCount.totalSlots = nSlots;
    s_cachedPlanUseCount.totalOutputSlots = totalOutputSlots;
    s_cachedPlanUseCount.reqCount = nReq;
    s_cachedPlanUseCount.sampleHash = h;
    planSlotUseCountPtr = &s_cachedPlanUseCount.useCount;
  };
  auto slotUseCount = [&](int slotIdx) -> int {
    return (*planSlotUseCountPtr)[static_cast<size_t>(slotIdx)];
  };

  auto runNativeRange = [&](int rangeFirst, int rangeLast) -> Status {
    if (rangeFirst > rangeLast) return Status::OK;
    if (recordProfile) {
      for (int s = rangeFirst; s <= rangeLast; ++s) {
        if (isSlotFrozenValid(s)) continue;
        const auto ts0 = std::chrono::steady_clock::now();
        const Status nativeStatus = nativeExecutor_(s, s);
        if (nativeStatus != Status::OK) {
          DSP_DIAG(EXECUTE, "TritonCpuGraphBackend: native slot [%d] of segment [%d-%d] failed with status %d",
                   s, seg.def.startSlot, seg.def.endSlot, static_cast<int>(nativeStatus));
          return nativeStatus;
        }
        const double us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();
        totalNativeUs += us;
        const std::string label = "native:" + slots[s].ident.opName;
        auto& agg = opAgg[label];
        agg.totalUs += us;
        if (us > agg.maxUs) agg.maxUs = us;
        ++agg.count;
        topSteps.push_back({label, s, s, us});
      }
      return Status::OK;
    }
    int s = rangeFirst;
    while (s <= rangeLast) {
      while (s <= rangeLast && isSlotFrozenValid(s)) ++s;
      if (s > rangeLast) break;
      const int runStart = s;
      while (s <= rangeLast && !isSlotFrozenValid(s)) ++s;
      const int runEnd = s - 1;
      const Status nativeStatus = nativeExecutor_(runStart, runEnd);
      if (nativeStatus != Status::OK) {
        DSP_DIAG(EXECUTE, "TritonCpuGraphBackend: native slots [%d-%d] of segment [%d-%d] failed with status %d",
                 runStart, runEnd, seg.def.startSlot, seg.def.endSlot, static_cast<int>(nativeStatus));
        return nativeStatus;
      }
    }
    return Status::OK;
  };

  for (size_t stepIdx = 0; stepIdx < compiledSeg->schedule.size(); ++stepIdx) {
    const ScheduleStep& step = compiledSeg->schedule[stepIdx];
    const auto t0 = recordProfile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    // Fast skip for steps where every slot is a sealed frozenConstantSlot() whose outputs are
    // already populated and pointer-stable (mirrors OpenVinoGraphBackend's frozen island skip).
    // Only skipped when the segment is not awaiting its initial allFrozenConstants compiled exec.
    if (canSkipFrozenSlots && step.first <= step.last) {
      bool allFrozenValid = true;
      for (int s = step.first; s <= step.last; ++s) {
        if (!isSlotFrozenValid(s)) {
          allFrozenValid = false;
          break;
        }
      }
      if (!allFrozenValid && !step.native && step.first < step.last &&
          step.stageBegin < step.stageEnd && step.compactionTotalScratch < 0) {
        // Multi-op compiled step whose internal fused-chain intermediates were skipped by
        // freezeConstantSlots (fusedChainBypassed) while every escaping stage output slot
        // is already a valid sealed frozen constant (e.g. Kokoro ONNX Resize cast+mul+floor+cast).
        bool anyDyn = false;
        for (int s = step.first; s <= step.last; ++s) {
          if (slots[s].hasDynamicOutputSize()) {
            anyDyn = true;
            break;
          }
        }
        int numStageOutputs = 0;
        bool allStageOutputsFrozen = !anyDyn;
        for (size_t stageIndex = step.stageBegin; allStageOutputsFrozen && stageIndex < step.stageEnd; ++stageIndex) {
          const CompiledStage& st = compiledSeg->stages[stageIndex];
          for (const TritonKernelArg& arg : st.args) {
            if (arg.isRuntimeState() && !arg.rangeShapeTable) {
              allStageOutputsFrozen = false;
              break;
            }
            if (!arg.isOutput || arg.isScratch() || arg.isRuntimeState() || arg.isStatusRecord()) continue;
            ++numStageOutputs;
            int ownerSlot = -1;
            for (int s = step.first; s <= step.last && ownerSlot < 0; ++s) {
              const NativeSlot& sl = slots[s];
              if (sl.wiring.outputSlotIndices == nullptr) continue;
              for (int o = 0; o < sl.wiring.numOutputs; ++o) {
                if (sl.wiring.outputSlotIndices[o] == arg.slotIndex) {
                  ownerSlot = s;
                  break;
                }
              }
            }
            if (ownerSlot < 0 || !isSlotFrozenValid(ownerSlot)) {
              allStageOutputsFrozen = false;
              break;
            }
          }
        }
        if (allStageOutputsFrozen && numStageOutputs > 0) {
          allFrozenValid = true;
        }
      }
      if (allFrozenValid) {
        continue;
      }
    }

    // L1-resident fused 1-input fused_layer_norm + AdaIN affine [+ LeakyReLU | + Snake1D]:
    // NormalizationFusionOptimizations fuses InstanceNorm into a single 1-input fused_layer_norm(x, eps)
    // followed immediately by a compiled epilogue step:
    //   - len 2: multiply(norm, gamma) -> add(t1, beta)
    //   - len 3: ... -> leakyrelu(y)
    //   - len 7: ... -> multiply(y, alpha) -> sin -> square -> (mul invAlpha | div alpha) -> add(y, term)
    // Executing both steps in one L1-resident AVX2/NEON pass eliminates normOut DRAM traffic and
    // replaces scalar libm sinf with vectorized polynomial sin (~20-23 ms off Kokoro CPU vocoder).
    if (step.native && nativeExecutor_ != nullptr && stepIdx + 1 < compiledSeg->schedule.size() &&
        slots != nullptr && outputSlots != nullptr) {
      const int sNorm = step.last;
      const ScheduleStep& stEp = compiledSeg->schedule[stepIdx + 1];
      const int epLen = stEp.last - stEp.first + 1;
      if (!stEp.native && (epLen == 2 || epLen == 3 || epLen == 7) &&
          slots[sNorm].ident.opName == "fused_layer_norm" && !isSlotFrozenValid(sNorm)) {
        const auto& wNorm = slots[sNorm].wiring;
        const float epsVal = (slots[sNorm].args.numTArgs > 0 && slots[sNorm].args.tArgs != nullptr)
                                 ? static_cast<float>(slots[sNorm].args.tArgs[0])
                                 : 1e-5f;
        bool epNoFrozen = true;
        for (int s = stEp.first; s <= stEp.last; ++s) {
          if (isSlotFrozenValid(s)) {
            epNoFrozen = false;
            break;
          }
        }
        if (epNoFrozen && std::isfinite(epsVal) && epsVal >= 0.0f &&
            wNorm.numInputs == 1 && wNorm.numOutputs == 1 &&
            wNorm.inputSourceIndices != nullptr && wNorm.outputSlotIndices != nullptr) {
          const int xSrc = wNorm.inputSourceIndices[0];
          const int normOut = wNorm.outputSlotIndices[0];
          const int sScale = stEp.first;
          const int sShift = stEp.first + 1;
          const auto& wScale = slots[sScale].wiring;
          const auto& wShift = slots[sShift].wiring;
          if (normOut >= 0 && normOut < totalOutputSlots &&
              slots[sScale].ident.opName == "multiply" && slots[sShift].ident.opName == "add" &&
              wScale.numInputs == 2 && wScale.numOutputs == 1 &&
              wShift.numInputs == 2 && wShift.numOutputs == 1 &&
              wScale.inputSourceIndices != nullptr && wScale.outputSlotIndices != nullptr &&
              wShift.inputSourceIndices != nullptr && wShift.outputSlotIndices != nullptr) {
            int gammaSrc = -1;
            if (wScale.inputSourceIndices[0] == normOut) gammaSrc = wScale.inputSourceIndices[1];
            else if (wScale.inputSourceIndices[1] == normOut) gammaSrc = wScale.inputSourceIndices[0];
            const int t1Out = wScale.outputSlotIndices[0];
            int betaSrc = -1;
            if (wShift.inputSourceIndices[0] == t1Out) betaSrc = wShift.inputSourceIndices[1];
            else if (wShift.inputSourceIndices[1] == t1Out) betaSrc = wShift.inputSourceIndices[0];
            const int yOut = wShift.outputSlotIndices[0];
            if (gammaSrc != -1 && betaSrc != -1 &&
                t1Out >= 0 && t1Out < totalOutputSlots &&
                yOut >= 0 && yOut < totalOutputSlots) {
              ensurePlanSlotUseCount();
              if ((*planSlotUseCountPtr)[static_cast<size_t>(normOut)] == 1 &&
                  (*planSlotUseCountPtr)[static_cast<size_t>(t1Out)] == 1) {
                NDArray* xArr = planSourceArray(xSrc, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
                NDArray* gammaArr = planSourceArray(gammaSrc, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
                NDArray* betaArr = planSourceArray(betaSrc, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
                if (xArr != nullptr && xArr->dataType() == DataType::FLOAT32 && xArr->rankOf() >= 2 &&
                    tritonCpuIsDenseC(xArr)) {
                  const LongType rowLen = xArr->sizeAt(-1);
                  const LongType totalElems = xArr->lengthOf();
                  const LongType numRows = rowLen > 0 ? (totalElems / rowLen) : 0;
                  NormParamMode gammaMode = NormParamMode::SCALAR;
                  NormParamMode betaMode = NormParamMode::SCALAR;
                  if (rowLen >= 32 && numRows >= 1 && totalElems >= 4096 &&
                      classifyNormParam(gammaArr, xArr, numRows, rowLen, gammaMode) &&
                      classifyNormParam(betaArr, xArr, numRows, rowLen, betaMode)) {
                    bool epMatched = false;
                    NormEpilogueKind epKind = NormEpilogueKind::AFFINE;
                    int finalOutSlot = -1;
                    float leakyAlpha = 0.01f;
                    NDArray* alphaArr = nullptr;
                    NDArray* invAlphaArr = nullptr;
                    NormParamMode alphaMode = NormParamMode::SCALAR;
                    NormParamMode invAlphaMode = NormParamMode::SCALAR;
                    bool snakeDiv = false;

                    if (epLen == 2) {
                      epKind = NormEpilogueKind::AFFINE;
                      finalOutSlot = yOut;
                      epMatched = true;
                    } else if (epLen == 3) {
                      const int sAct = stEp.first + 2;
                      const auto& wAct = slots[sAct].wiring;
                      if (slots[sAct].ident.opName == "leakyrelu" &&
                          wAct.numInputs == 1 && wAct.numOutputs == 1 &&
                          wAct.inputSourceIndices != nullptr && wAct.outputSlotIndices != nullptr &&
                          wAct.inputSourceIndices[0] == yOut &&
                          (*planSlotUseCountPtr)[static_cast<size_t>(yOut)] == 1) {
                        if (slots[sAct].args.numTArgs >= 1 && slots[sAct].args.tArgs != nullptr) {
                          leakyAlpha = static_cast<float>(slots[sAct].args.tArgs[0]);
                        }
                        epKind = NormEpilogueKind::AFFINE_LEAKY_RELU;
                        finalOutSlot = wAct.outputSlotIndices[0];
                        epMatched = true;
                      }
                    } else if (epLen == 7 && (*planSlotUseCountPtr)[static_cast<size_t>(yOut)] == 2) {
                      const int sMulA = stEp.first + 2;
                      const int sSin = stEp.first + 3;
                      const int sSq = stEp.first + 4;
                      const int sTerm = stEp.first + 5;
                      const int sAddF = stEp.first + 6;
                      const auto& wMulA = slots[sMulA].wiring;
                      const auto& wSin = slots[sSin].wiring;
                      const auto& wSq = slots[sSq].wiring;
                      const auto& wTerm = slots[sTerm].wiring;
                      const auto& wAddF = slots[sAddF].wiring;
                      if (slots[sMulA].ident.opName == "multiply" &&
                          slots[sSin].ident.opName == "sin" &&
                          (slots[sTerm].ident.opName == "multiply" ||
                           slots[sTerm].ident.opName == "divide" ||
                           slots[sTerm].ident.opName == "realdiv") &&
                          slots[sAddF].ident.opName == "add" &&
                          wMulA.numInputs == 2 && wMulA.numOutputs == 1 &&
                          wSin.numInputs == 1 && wSin.numOutputs == 1 &&
                          wTerm.numInputs == 2 && wTerm.numOutputs == 1 &&
                          wAddF.numInputs == 2 && wAddF.numOutputs == 1 &&
                          wMulA.inputSourceIndices != nullptr && wMulA.outputSlotIndices != nullptr &&
                          wSin.inputSourceIndices != nullptr && wSin.outputSlotIndices != nullptr &&
                          wTerm.inputSourceIndices != nullptr && wTerm.outputSlotIndices != nullptr &&
                          wAddF.inputSourceIndices != nullptr && wAddF.outputSlotIndices != nullptr) {
                        int alphaSrc = -1;
                        if (wMulA.inputSourceIndices[0] == yOut) alphaSrc = wMulA.inputSourceIndices[1];
                        else if (wMulA.inputSourceIndices[1] == yOut) alphaSrc = wMulA.inputSourceIndices[0];
                        const int ayOut = wMulA.outputSlotIndices[0];
                        const int sOut = wSin.outputSlotIndices[0];
                        int sInternalUses = 0;
                        if (alphaSrc != -1 && ayOut >= 0 && ayOut < totalOutputSlots &&
                            sOut >= 0 && sOut < totalOutputSlots &&
                            wSin.inputSourceIndices[0] == ayOut &&
                            (*planSlotUseCountPtr)[static_cast<size_t>(ayOut)] == 1 &&
                            matchSquareSlot(slots[sSq], sOut, externalInputs, numExternalInputs,
                                            outputSlots, totalOutputSlots, sInternalUses) &&
                            (*planSlotUseCountPtr)[static_cast<size_t>(sOut)] == sInternalUses) {
                          const int s2Out = wSq.outputSlotIndices[0];
                          const int termOut = wTerm.outputSlotIndices[0];
                          int invAlphaSrc = -1;
                          if (slots[sTerm].ident.opName == "multiply") {
                            snakeDiv = false;
                            if (wTerm.inputSourceIndices[0] == s2Out) invAlphaSrc = wTerm.inputSourceIndices[1];
                            else if (wTerm.inputSourceIndices[1] == s2Out) invAlphaSrc = wTerm.inputSourceIndices[0];
                          } else {
                            snakeDiv = true;
                            if (wTerm.inputSourceIndices[0] == s2Out) invAlphaSrc = wTerm.inputSourceIndices[1];
                          }
                          const bool finalAddOk =
                              (wAddF.inputSourceIndices[0] == yOut && wAddF.inputSourceIndices[1] == termOut) ||
                              (wAddF.inputSourceIndices[1] == yOut && wAddF.inputSourceIndices[0] == termOut);
                          if (invAlphaSrc != -1 && finalAddOk &&
                              s2Out >= 0 && s2Out < totalOutputSlots &&
                              termOut >= 0 && termOut < totalOutputSlots &&
                              (*planSlotUseCountPtr)[static_cast<size_t>(s2Out)] == 1 &&
                              (*planSlotUseCountPtr)[static_cast<size_t>(termOut)] == 1) {
                            alphaArr = planSourceArray(alphaSrc, externalInputs, numExternalInputs,
                                                       outputSlots, totalOutputSlots);
                            invAlphaArr = planSourceArray(invAlphaSrc, externalInputs, numExternalInputs,
                                                          outputSlots, totalOutputSlots);
                            if (classifyNormParam(alphaArr, xArr, numRows, rowLen, alphaMode) &&
                                classifyNormParam(invAlphaArr, xArr, numRows, rowLen, invAlphaMode)) {
                              epKind = NormEpilogueKind::AFFINE_SNAKE1D;
                              finalOutSlot = wAddF.outputSlotIndices[0];
                              epMatched = true;
                            }
                          }
                        }
                      }
                    }

                    if (epMatched && finalOutSlot >= 0 && finalOutSlot < totalOutputSlots) {
                      NDArray* finalOutArr = outputSlots[finalOutSlot];
                      if (finalOutArr != nullptr && finalOutArr->dataType() == DataType::FLOAT32 &&
                          finalOutArr->isSameShape(xArr) && tritonCpuIsDenseC(finalOutArr)) {
                        const DataBuffer* xDb = xArr->dataBuffer();
                        const DataBuffer* fDb = finalOutArr->dataBuffer();
                        const bool aliasFree =
                            fDb != xDb && fDb != gammaArr->dataBuffer() && fDb != betaArr->dataBuffer() &&
                            (alphaArr == nullptr || fDb != alphaArr->dataBuffer()) &&
                            (invAlphaArr == nullptr || fDb != invAlphaArr->dataBuffer());
                        if (aliasFree) {
                          if (step.first < sNorm) {
                            const Status prefixSt = runNativeRange(step.first, sNorm - 1);
                            if (prefixSt != Status::OK) return prefixSt;
                          }
                          const auto tf0 = recordProfile ? std::chrono::steady_clock::now()
                                                         : std::chrono::steady_clock::time_point{};
                          runFusedNormEpilogueF32(
                              static_cast<const float*>(xArr->buffer()),
                              nullptr, nullptr, nullptr,
                              static_cast<float*>(finalOutArr->buffer()),
                              static_cast<const float*>(gammaArr->buffer()), gammaMode,
                              static_cast<const float*>(betaArr->buffer()), betaMode,
                              alphaArr != nullptr ? static_cast<const float*>(alphaArr->buffer()) : nullptr,
                              alphaMode,
                              invAlphaArr != nullptr ? static_cast<const float*>(invAlphaArr->buffer()) : nullptr,
                              invAlphaMode, snakeDiv, epsVal, leakyAlpha, epKind, numRows, rowLen);
                          if (recordProfile) {
                            const double us = std::chrono::duration<double, std::micro>(
                                                  std::chrono::steady_clock::now() - tf0)
                                                  .count();
                            totalCompiledUs += us;
                            const std::string label =
                                (epKind == NormEpilogueKind::AFFINE_SNAKE1D)
                                    ? "fused:instancenorm_snake1d"
                                    : (epKind == NormEpilogueKind::AFFINE_LEAKY_RELU
                                           ? "fused:instancenorm_leakyrelu"
                                           : "fused:norm_affine");
                            auto& agg = opAgg[label];
                            agg.totalUs += us;
                            if (us > agg.maxUs) agg.maxUs = us;
                            ++agg.count;
                            topSteps.push_back({label, sNorm, stEp.last, us});
                          }
                          for (int s = step.first; s <= stEp.last; ++s) {
                            if (!slots[s].hasDynamicOutputSize()) continue;
                            for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
                              const int outputSlot = slots[s].wiring.outputSlotIndices[o];
                              if (outputSlot >= 0) narrowedOutputs.push_back(outputSlot);
                            }
                          }
                          stepIdx += 1;
                          continue;
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }

    // L1-resident fused InstanceNorm / LayerNorm statistics pass:
    //   reduce_mean(x, axis=-1, keepDims=true) ->
    //   subtract(x, mean) + [multiply/square/Pow(diff, diff) -> reduce_mean | mean_square(diff)]
    // Eliminates writing/reading the dead squared-diff buffer and avoids
    // reading x twice from DRAM (~60% DRAM traffic reduction per AdaIN block).
    if (step.native && nativeExecutor_ != nullptr && stepIdx + 1 < compiledSeg->schedule.size() &&
        slots != nullptr && outputSlots != nullptr) {
      const ScheduleStep& st1 = compiledSeg->schedule[stepIdx + 1];
      const int sMean = step.last;
      const int sSub = st1.first;
      bool hasMeanSquare = false;
      bool meanSqMergedInSt1 = false;
      int sMul = -1;
      int sVar = -1;
      size_t varStepIdx = stepIdx + 2;
      bool headLayoutOk = false;

      if (slots[sMean].ident.opName == "reduce_mean" &&
          slots[sSub].ident.opName == "subtract" &&
          !isSlotFrozenValid(sMean) && !isSlotFrozenValid(sSub)) {
        if (st1.first + 1 == st1.last && slots[st1.last].ident.opName == "mean_square" &&
            !isSlotFrozenValid(st1.last)) {
          hasMeanSquare = true;
          meanSqMergedInSt1 = true;
          sVar = st1.last;
          varStepIdx = stepIdx + 1;
          headLayoutOk = true;
        } else if (stepIdx + 2 < compiledSeg->schedule.size()) {
          const ScheduleStep& st2Cand = compiledSeg->schedule[stepIdx + 2];
          if (st1.first == st1.last && slots[st2Cand.first].ident.opName == "mean_square" &&
              !isSlotFrozenValid(st2Cand.first)) {
            hasMeanSquare = true;
            meanSqMergedInSt1 = false;
            sVar = st2Cand.first;
            varStepIdx = stepIdx + 2;
            headLayoutOk = true;
          } else if (st2Cand.native && st1.first + 1 == st1.last &&
                     slots[st2Cand.first].ident.opName == "reduce_mean" &&
                     !isSlotFrozenValid(st1.last) && !isSlotFrozenValid(st2Cand.first)) {
            hasMeanSquare = false;
            meanSqMergedInSt1 = false;
            sMul = st1.last;
            sVar = st2Cand.first;
            varStepIdx = stepIdx + 2;
            headLayoutOk = true;
          }
        }
      }

      int diffInternalUses = 0;
      if (headLayoutOk) {
        const ScheduleStep& varStep = compiledSeg->schedule[varStepIdx];
        const size_t baseExtraSteps = varStepIdx - stepIdx;
        const size_t fullExtraSteps = baseExtraSteps + 2;
        const auto& wMean = slots[sMean].wiring;
        const auto& wSub = slots[sSub].wiring;
        const auto& wVar = slots[sVar].wiring;
        if (wMean.numInputs >= 1 && wMean.numOutputs == 1 && wMean.inputSourceIndices != nullptr &&
            wMean.outputSlotIndices != nullptr &&
            wSub.numInputs == 2 && wSub.numOutputs == 1 && wSub.inputSourceIndices != nullptr &&
            wSub.outputSlotIndices != nullptr &&
            wVar.numInputs >= 1 && wVar.numOutputs == 1 && wVar.inputSourceIndices != nullptr &&
            wVar.outputSlotIndices != nullptr) {
          const int xSrc = wMean.inputSourceIndices[0];
          const int meanOut = wMean.outputSlotIndices[0];
          const int diffOut = wSub.outputSlotIndices[0];
          const int varOut = wVar.outputSlotIndices[0];
          bool sqAndVarWired = false;
          int sqOut = -1;
          if (meanOut >= 0 && meanOut < totalOutputSlots &&
              diffOut >= 0 && diffOut < totalOutputSlots &&
              varOut >= 0 && varOut < totalOutputSlots &&
              meanOut != diffOut && meanOut != varOut && diffOut != varOut &&
              wSub.inputSourceIndices[0] == xSrc && wSub.inputSourceIndices[1] == meanOut) {
            if (hasMeanSquare) {
              if (wVar.numInputs == 1 && wVar.inputSourceIndices[0] == diffOut) {
                diffInternalUses = 1;
                sqAndVarWired = true;
              }
            } else if (matchSquareSlot(slots[sMul], diffOut, externalInputs, numExternalInputs, outputSlots,
                                       totalOutputSlots, diffInternalUses)) {
              sqOut = slots[sMul].wiring.outputSlotIndices[0];
              if (sqOut >= 0 && sqOut < totalOutputSlots &&
                  meanOut != sqOut && diffOut != sqOut && sqOut != varOut &&
                  wVar.inputSourceIndices[0] == sqOut) {
                sqAndVarWired = true;
              }
            }
          }
          if (sqAndVarWired) {
            {
              ensurePlanSlotUseCount();
              if (hasMeanSquare || (*planSlotUseCountPtr)[static_cast<size_t>(sqOut)] == 1) {
                // Run any preceding native slots in `step` once before reading xArr.
                if (step.first < sMean) {
                  const Status prefixSt = runNativeRange(step.first, sMean - 1);
                  if (prefixSt != Status::OK) return prefixSt;
                }
                NDArray* xArr = planSourceArray(xSrc, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
                NDArray* meanArr = outputSlots[meanOut];
                NDArray* diffArr = outputSlots[diffOut];
                NDArray* varArr = outputSlots[varOut];
                bool meanKeepDims = false;
                bool varKeepDims = false;
                bool fusedOk = false;
                size_t extraStepsConsumed = baseExtraSteps;
                bool varOpOk = false;
                if (xArr != nullptr && meanArr != nullptr && varArr != nullptr &&
                    xArr->dataType() == DataType::FLOAT32 && meanArr->dataType() == DataType::FLOAT32 &&
                    varArr->dataType() == DataType::FLOAT32 && xArr->rankOf() >= 2 &&
                    tritonCpuIsDenseC(xArr) && tritonCpuIsDenseC(meanArr) && tritonCpuIsDenseC(varArr) &&
                    isSingleLastAxisReduceMean(slots[sMean], xArr->rankOf(), externalInputs, numExternalInputs,
                                               outputSlots, totalOutputSlots, meanKeepDims) &&
                    meanKeepDims) {
                  if (hasMeanSquare) {
                    varKeepDims = (slots[sVar].args.numIArgs == 0 || slots[sVar].args.iArgs == nullptr ||
                                   slots[sVar].args.iArgs[0] != 0);
                    varOpOk = true;
                  } else {
                    varOpOk = isSingleLastAxisReduceMean(slots[sVar], xArr->rankOf(), externalInputs,
                                                         numExternalInputs, outputSlots, totalOutputSlots, varKeepDims);
                  }
                }
                if (varOpOk) {
                  const LongType rowLen = xArr->sizeAt(-1);
                  const LongType totalElems = xArr->lengthOf();
                  const LongType numRows = rowLen > 0 ? (totalElems / rowLen) : 0;
                  const DataBuffer* xDb = xArr->dataBuffer();
                  const DataBuffer* mDb = meanArr->dataBuffer();
                  const DataBuffer* vDb = varArr->dataBuffer();
                  const bool baseGeomOk =
                      rowLen >= 32 && numRows >= 1 && totalElems >= 4096 &&
                      meanArr->rankOf() == xArr->rankOf() && meanArr->sizeAt(-1) == 1 &&
                      meanArr->lengthOf() == numRows && varArr->lengthOf() == numRows &&
                      (!varKeepDims || (varArr->rankOf() == xArr->rankOf() && varArr->sizeAt(-1) == 1)) &&
                      xDb != mDb && xDb != vDb && mDb != vDb;

                  // Try full L1-resident fusion through st3 (add+sqrt) and st4 (divide+affine[+leakyrelu|+snake1d]),
                  // eliminating diffOut DRAM write+read completely when diffOut is dead outside st1/st4.
                  if (baseGeomOk && sVar == varStep.last && varStepIdx + 2 < compiledSeg->schedule.size() &&
                      (*planSlotUseCountPtr)[static_cast<size_t>(diffOut)] == diffInternalUses + 1) {
                    const ScheduleStep& st3 = compiledSeg->schedule[varStepIdx + 1];
                    const ScheduleStep& st4 = compiledSeg->schedule[varStepIdx + 2];
                    const int sEps = st3.first;
                    const int sSqrt = st3.last;
                    const int st4Len = st4.last - st4.first + 1;
                    if (sEps + 1 == sSqrt && (st4Len == 3 || st4Len == 4 || st4Len == 8) &&
                        !isSlotFrozenValid(sEps) && !isSlotFrozenValid(sSqrt) &&
                        slots[sSqrt].ident.opName == "sqrt") {
                      bool st4NoFrozen = true;
                      for (int s = st4.first; s <= st4.last; ++s) {
                        if (isSlotFrozenValid(s)) { st4NoFrozen = false; break; }
                      }
                      const auto& wEps = slots[sEps].wiring;
                      const auto& wSqrt = slots[sSqrt].wiring;
                      float epsVal = 0.0f;
                      bool epsOk = false;
                      int varEpsOut = -1;
                      if (st4NoFrozen && wEps.numOutputs == 1 && wEps.inputSourceIndices != nullptr &&
                          wEps.outputSlotIndices != nullptr &&
                          wSqrt.numInputs == 1 && wSqrt.numOutputs == 1 && wSqrt.inputSourceIndices != nullptr &&
                          wSqrt.outputSlotIndices != nullptr) {
                        varEpsOut = wEps.outputSlotIndices[0];
                        if (varEpsOut >= 0 && varEpsOut < totalOutputSlots &&
                            (*planSlotUseCountPtr)[static_cast<size_t>(varEpsOut)] == 1 &&
                            wSqrt.inputSourceIndices[0] == varEpsOut) {
                          if (slots[sEps].ident.opName == "add_scalar" && wEps.numInputs == 1 &&
                              wEps.inputSourceIndices[0] == varOut &&
                              slots[sEps].args.numTArgs >= 1 && slots[sEps].args.tArgs != nullptr) {
                            epsVal = static_cast<float>(slots[sEps].args.tArgs[0]);
                            epsOk = std::isfinite(epsVal) && epsVal >= 0.0f;
                          } else if (slots[sEps].ident.opName == "add" && wEps.numInputs == 2) {
                            int otherSrc = -1;
                            if (wEps.inputSourceIndices[0] == varOut) otherSrc = wEps.inputSourceIndices[1];
                            else if (wEps.inputSourceIndices[1] == varOut) otherSrc = wEps.inputSourceIndices[0];
                            if (otherSrc != -1) {
                              NDArray* epsArr = planSourceArray(otherSrc, externalInputs, numExternalInputs,
                                                                outputSlots, totalOutputSlots);
                              if (readScalarFloat(epsArr, epsVal) && std::isfinite(epsVal) && epsVal >= 0.0f) {
                                epsOk = true;
                              }
                            }
                          }
                        }
                      }
                      const int stdOut = epsOk ? wSqrt.outputSlotIndices[0] : -1;
                      if (epsOk && stdOut >= 0 && stdOut < totalOutputSlots) {
                        // Match st4 prefix: divide(diffOut, stdOut) -> multiply(norm, gamma) -> add(t1, beta)
                        const int sDiv = st4.first;
                        const int sScale = st4.first + 1;
                        const int sShift = st4.first + 2;
                        const auto& wDiv = slots[sDiv].wiring;
                        const auto& wScale = slots[sScale].wiring;
                        const auto& wShift = slots[sShift].wiring;
                        const bool isDivOp = (slots[sDiv].ident.opName == "divide" ||
                                              slots[sDiv].ident.opName == "realdiv");
                        if (isDivOp && slots[sScale].ident.opName == "multiply" &&
                            slots[sShift].ident.opName == "add" &&
                            wDiv.numInputs == 2 && wDiv.numOutputs == 1 &&
                            wScale.numInputs == 2 && wScale.numOutputs == 1 &&
                            wShift.numInputs == 2 && wShift.numOutputs == 1 &&
                            wDiv.inputSourceIndices != nullptr && wDiv.outputSlotIndices != nullptr &&
                            wScale.inputSourceIndices != nullptr && wScale.outputSlotIndices != nullptr &&
                            wShift.inputSourceIndices != nullptr && wShift.outputSlotIndices != nullptr &&
                            wDiv.inputSourceIndices[0] == diffOut && wDiv.inputSourceIndices[1] == stdOut) {
                          const int normOut = wDiv.outputSlotIndices[0];
                          const int t1Out = wScale.outputSlotIndices[0];
                          const int yOut = wShift.outputSlotIndices[0];
                          int gammaSrc = -1;
                          if (wScale.inputSourceIndices[0] == normOut) gammaSrc = wScale.inputSourceIndices[1];
                          else if (wScale.inputSourceIndices[1] == normOut) gammaSrc = wScale.inputSourceIndices[0];
                          int betaSrc = -1;
                          if (wShift.inputSourceIndices[0] == t1Out) betaSrc = wShift.inputSourceIndices[1];
                          else if (wShift.inputSourceIndices[1] == t1Out) betaSrc = wShift.inputSourceIndices[0];

                          if (normOut >= 0 && normOut < totalOutputSlots &&
                              t1Out >= 0 && t1Out < totalOutputSlots &&
                              yOut >= 0 && yOut < totalOutputSlots &&
                              (*planSlotUseCountPtr)[static_cast<size_t>(normOut)] == 1 &&
                              (*planSlotUseCountPtr)[static_cast<size_t>(t1Out)] == 1 &&
                              gammaSrc != -1 && betaSrc != -1) {
                            NDArray* gammaArr = planSourceArray(gammaSrc, externalInputs, numExternalInputs,
                                                                outputSlots, totalOutputSlots);
                            NDArray* betaArr = planSourceArray(betaSrc, externalInputs, numExternalInputs,
                                                               outputSlots, totalOutputSlots);
                            NormParamMode gammaMode = NormParamMode::SCALAR;
                            NormParamMode betaMode = NormParamMode::SCALAR;
                            if (classifyNormParam(gammaArr, xArr, numRows, rowLen, gammaMode) &&
                                classifyNormParam(betaArr, xArr, numRows, rowLen, betaMode)) {
                              bool epMatched = false;
                              NormEpilogueKind epKind = NormEpilogueKind::AFFINE;
                              int finalOutSlot = -1;
                              float leakyAlpha = 0.01f;
                              NDArray* alphaArr = nullptr;
                              NDArray* invAlphaArr = nullptr;
                              NormParamMode alphaMode = NormParamMode::SCALAR;
                              NormParamMode invAlphaMode = NormParamMode::SCALAR;
                              bool snakeDiv = false;

                              if (st4Len == 3) {
                                epKind = NormEpilogueKind::AFFINE;
                                finalOutSlot = yOut;
                                epMatched = true;
                              } else if (st4Len == 4) {
                                const int sAct = st4.first + 3;
                                const auto& wAct = slots[sAct].wiring;
                                if (slots[sAct].ident.opName == "leakyrelu" &&
                                    wAct.numInputs == 1 && wAct.numOutputs == 1 &&
                                    wAct.inputSourceIndices != nullptr && wAct.outputSlotIndices != nullptr &&
                                    wAct.inputSourceIndices[0] == yOut &&
                                    (*planSlotUseCountPtr)[static_cast<size_t>(yOut)] == 1) {
                                  if (slots[sAct].args.numTArgs >= 1 && slots[sAct].args.tArgs != nullptr) {
                                    leakyAlpha = static_cast<float>(slots[sAct].args.tArgs[0]);
                                  }
                                  epKind = NormEpilogueKind::AFFINE_LEAKY_RELU;
                                  finalOutSlot = wAct.outputSlotIndices[0];
                                  epMatched = true;
                                }
                              } else if (st4Len == 8 && (*planSlotUseCountPtr)[static_cast<size_t>(yOut)] == 2) {
                                // Kokoro AdaIN Snake1D: y + sin(y * alpha)^2 * invAlpha (or / alpha)
                                const int sMulA = st4.first + 3;
                                const int sSin = st4.first + 4;
                                const int sSq = st4.first + 5;
                                const int sTerm = st4.first + 6;
                                const int sAddF = st4.first + 7;
                                const auto& wMulA = slots[sMulA].wiring;
                                const auto& wSin = slots[sSin].wiring;
                                const auto& wSq = slots[sSq].wiring;
                                const auto& wTerm = slots[sTerm].wiring;
                                const auto& wAddF = slots[sAddF].wiring;
                                if (slots[sMulA].ident.opName == "multiply" &&
                                    slots[sSin].ident.opName == "sin" &&
                                    (slots[sTerm].ident.opName == "multiply" ||
                                     slots[sTerm].ident.opName == "divide" ||
                                     slots[sTerm].ident.opName == "realdiv") &&
                                    slots[sAddF].ident.opName == "add" &&
                                    wMulA.numInputs == 2 && wMulA.numOutputs == 1 &&
                                    wSin.numInputs == 1 && wSin.numOutputs == 1 &&
                                    wTerm.numInputs == 2 && wTerm.numOutputs == 1 &&
                                    wAddF.numInputs == 2 && wAddF.numOutputs == 1 &&
                                    wMulA.inputSourceIndices != nullptr && wMulA.outputSlotIndices != nullptr &&
                                    wSin.inputSourceIndices != nullptr && wSin.outputSlotIndices != nullptr &&
                                    wTerm.inputSourceIndices != nullptr && wTerm.outputSlotIndices != nullptr &&
                                    wAddF.inputSourceIndices != nullptr && wAddF.outputSlotIndices != nullptr) {
                                  int alphaSrc = -1;
                                  if (wMulA.inputSourceIndices[0] == yOut) alphaSrc = wMulA.inputSourceIndices[1];
                                  else if (wMulA.inputSourceIndices[1] == yOut) alphaSrc = wMulA.inputSourceIndices[0];
                                  const int ayOut = wMulA.outputSlotIndices[0];
                                  const int sOut = wSin.outputSlotIndices[0];
                                  int sInternalUses = 0;
                                  if (alphaSrc != -1 && ayOut >= 0 && ayOut < totalOutputSlots &&
                                      sOut >= 0 && sOut < totalOutputSlots &&
                                      wSin.inputSourceIndices[0] == ayOut &&
                                      (*planSlotUseCountPtr)[static_cast<size_t>(ayOut)] == 1 &&
                                      matchSquareSlot(slots[sSq], sOut, externalInputs, numExternalInputs,
                                                      outputSlots, totalOutputSlots, sInternalUses) &&
                                      (*planSlotUseCountPtr)[static_cast<size_t>(sOut)] == sInternalUses) {
                                    const int s2Out = wSq.outputSlotIndices[0];
                                    const int termOut = wTerm.outputSlotIndices[0];
                                    int invAlphaSrc = -1;
                                    if (slots[sTerm].ident.opName == "multiply") {
                                      snakeDiv = false;
                                      if (wTerm.inputSourceIndices[0] == s2Out) invAlphaSrc = wTerm.inputSourceIndices[1];
                                      else if (wTerm.inputSourceIndices[1] == s2Out) invAlphaSrc = wTerm.inputSourceIndices[0];
                                    } else {
                                      snakeDiv = true;
                                      if (wTerm.inputSourceIndices[0] == s2Out) invAlphaSrc = wTerm.inputSourceIndices[1];
                                    }
                                    const bool finalAddOk =
                                        (wAddF.inputSourceIndices[0] == yOut && wAddF.inputSourceIndices[1] == termOut) ||
                                        (wAddF.inputSourceIndices[1] == yOut && wAddF.inputSourceIndices[0] == termOut);
                                    if (invAlphaSrc != -1 && finalAddOk &&
                                        s2Out >= 0 && s2Out < totalOutputSlots &&
                                        termOut >= 0 && termOut < totalOutputSlots &&
                                        (*planSlotUseCountPtr)[static_cast<size_t>(s2Out)] == 1 &&
                                        (*planSlotUseCountPtr)[static_cast<size_t>(termOut)] == 1) {
                                      alphaArr = planSourceArray(alphaSrc, externalInputs, numExternalInputs,
                                                                 outputSlots, totalOutputSlots);
                                      invAlphaArr = planSourceArray(invAlphaSrc, externalInputs, numExternalInputs,
                                                                    outputSlots, totalOutputSlots);
                                      if (classifyNormParam(alphaArr, xArr, numRows, rowLen, alphaMode) &&
                                          classifyNormParam(invAlphaArr, xArr, numRows, rowLen, invAlphaMode)) {
                                        epKind = NormEpilogueKind::AFFINE_SNAKE1D;
                                        finalOutSlot = wAddF.outputSlotIndices[0];
                                        epMatched = true;
                                      }
                                    }
                                  }
                                }
                              }

                              if (epMatched && finalOutSlot >= 0 && finalOutSlot < totalOutputSlots) {
                                NDArray* finalOutArr = outputSlots[finalOutSlot];
                                NDArray* stdArr = outputSlots[stdOut];
                                const bool stdSlotLiveOutside = ((*planSlotUseCountPtr)[static_cast<size_t>(stdOut)] > 1);
                                const bool stdReady =
                                    stdArr != nullptr && stdArr->dataType() == DataType::FLOAT32 &&
                                    tritonCpuIsDenseC(stdArr) && stdArr->lengthOf() == numRows &&
                                    stdArr->dataBuffer() != xDb && stdArr->dataBuffer() != mDb &&
                                    stdArr->dataBuffer() != vDb;
                                if ((!stdSlotLiveOutside || stdReady) &&
                                    finalOutArr != nullptr && finalOutArr->dataType() == DataType::FLOAT32 &&
                                    finalOutArr->isSameShape(xArr) && tritonCpuIsDenseC(finalOutArr)) {
                                  const DataBuffer* fDb = finalOutArr->dataBuffer();
                                  const bool aliasFree =
                                      fDb != xDb && fDb != mDb && fDb != vDb &&
                                      (!stdReady || fDb != stdArr->dataBuffer()) &&
                                      fDb != gammaArr->dataBuffer() && fDb != betaArr->dataBuffer() &&
                                      (alphaArr == nullptr || fDb != alphaArr->dataBuffer()) &&
                                      (invAlphaArr == nullptr || fDb != invAlphaArr->dataBuffer());
                                  if (aliasFree) {
                                    const auto tf0 = recordProfile ? std::chrono::steady_clock::now()
                                                                   : std::chrono::steady_clock::time_point{};
                                    runFusedNormEpilogueF32(
                                        static_cast<const float*>(xArr->buffer()),
                                        static_cast<float*>(meanArr->buffer()),
                                        static_cast<float*>(varArr->buffer()),
                                        stdReady ? static_cast<float*>(stdArr->buffer()) : nullptr,
                                        static_cast<float*>(finalOutArr->buffer()),
                                        static_cast<const float*>(gammaArr->buffer()), gammaMode,
                                        static_cast<const float*>(betaArr->buffer()), betaMode,
                                        alphaArr != nullptr ? static_cast<const float*>(alphaArr->buffer()) : nullptr,
                                        alphaMode,
                                        invAlphaArr != nullptr ? static_cast<const float*>(invAlphaArr->buffer())
                                                               : nullptr,
                                        invAlphaMode, snakeDiv, epsVal, leakyAlpha, epKind, numRows, rowLen);
                                    if (recordProfile) {
                                      const double us = std::chrono::duration<double, std::micro>(
                                                            std::chrono::steady_clock::now() - tf0)
                                                            .count();
                                      totalCompiledUs += us;
                                      const std::string label =
                                          (epKind == NormEpilogueKind::AFFINE_SNAKE1D)
                                              ? "fused:instancenorm_snake1d"
                                              : (epKind == NormEpilogueKind::AFFINE_LEAKY_RELU
                                                     ? "fused:instancenorm_leakyrelu"
                                                     : "fused:norm_affine");
                                      auto& agg = opAgg[label];
                                      agg.totalUs += us;
                                      if (us > agg.maxUs) agg.maxUs = us;
                                      ++agg.count;
                                      topSteps.push_back({label, sMean, st4.last, us});
                                    }
                                    fusedOk = true;
                                    extraStepsConsumed = fullExtraSteps;
                                  }
                                }
                              }
                            }
                          }
                        }
                      }
                    }
                  }

                  if (!fusedOk && baseGeomOk && diffArr != nullptr && diffArr->dataType() == DataType::FLOAT32 &&
                      diffArr->isSameShape(xArr) && tritonCpuIsDenseC(diffArr)) {
                    const DataBuffer* dDb = diffArr->dataBuffer();
                    if (xDb != dDb && mDb != dDb && vDb != dDb) {
                      const auto tf0 = recordProfile ? std::chrono::steady_clock::now()
                                                     : std::chrono::steady_clock::time_point{};
                      runFusedMeanCenteredVarF32(static_cast<const float*>(xArr->buffer()),
                                                 static_cast<float*>(meanArr->buffer()),
                                                 static_cast<float*>(diffArr->buffer()),
                                                 static_cast<float*>(varArr->buffer()), numRows, rowLen);
                      if (recordProfile) {
                        const double us =
                            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tf0).count();
                        totalCompiledUs += us;
                        const std::string label = "fused:mean_centered_var";
                        auto& agg = opAgg[label];
                        agg.totalUs += us;
                        if (us > agg.maxUs) agg.maxUs = us;
                        ++agg.count;
                        topSteps.push_back({label, sMean, sVar, us});
                      }
                      fusedOk = true;
                      extraStepsConsumed = baseExtraSteps;
                    }
                  }
                }
                if (fusedOk) {
                  if (extraStepsConsumed == baseExtraSteps && varStep.native && sVar < varStep.last) {
                    const Status suffixSt = runNativeRange(sVar + 1, varStep.last);
                    if (suffixSt != Status::OK) return suffixSt;
                  }
                  const int endConsumedSlot = compiledSeg->schedule[stepIdx + extraStepsConsumed].last;
                  for (int s = step.first; s <= endConsumedSlot; ++s) {
                    if (!slots[s].hasDynamicOutputSize()) continue;
                    for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
                      const int outputSlot = slots[s].wiring.outputSlotIndices[o];
                      if (outputSlot >= 0) narrowedOutputs.push_back(outputSlot);
                    }
                  }
                  stepIdx += extraStepsConsumed;
                  continue;
                }
                // Runtime preconditions not met (e.g., warmup allocation pending):
                // run only sMean (prefix already ran) and let stepIdx+1/+2 run normally.
                const Status meanSt = runNativeRange(sMean, sMean);
                if (meanSt != Status::OK) return meanSt;
                for (int s = step.first; s <= step.last; ++s) {
                  if (!slots[s].hasDynamicOutputSize()) continue;
                  for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
                    const int outputSlot = slots[s].wiring.outputSlotIndices[o];
                    if (outputSlot >= 0) narrowedOutputs.push_back(outputSlot);
                  }
                }
                continue;
              }
            }
          }
        }
      }
    }

    // Helper for matching and executing a standalone Snake1D range [rangeFirst..rangeLast] (5..10 ops):
    //   [add(x0, x1) [+ add(..., x2)]] [scale] [affine(gamma, beta)] -> y + sin(y * alpha)^2 * invAlpha (or / alpha)
    // Shared by both standalone compiled steps and trailing Snake1D suffixes of conv1d+add[+add]+affine_snake1d steps.
    struct Snake1dRangePlan {
      int rangeFirst = 0;
      int rangeLast = 0;
      NDArray* x0Arr = nullptr;
      NDArray* x1Arr = nullptr;
      NDArray* x2Arr = nullptr;
      NDArray* saveSum1Arr = nullptr;
      NDArray* saveSum2Arr = nullptr;
      NDArray* saveYArr = nullptr;
      NDArray* finalOutArr = nullptr;
      int preScaleMode = 0;
      float preScaleVal = 1.0f;
      NDArray* gammaArr = nullptr;
      NormParamMode gammaMode = NormParamMode::SCALAR;
      NDArray* betaArr = nullptr;
      NormParamMode betaMode = NormParamMode::SCALAR;
      NDArray* alphaArr = nullptr;
      NormParamMode alphaMode = NormParamMode::SCALAR;
      NDArray* invAlphaArr = nullptr;
      NormParamMode invAlphaMode = NormParamMode::SCALAR;
      bool snakeDiv = false;
      LongType numRows = 0;
      LongType rowLen = 0;
    };

    auto matchSnake1dRange = [&](int rangeFirst, int rangeLast, const int* deadSlots, int numDeadSlots,
                                 Snake1dRangePlan& plan) -> bool {
      const int stepLen = rangeLast - rangeFirst + 1;
      if (stepLen < 5 || stepLen > 10 || slots == nullptr || outputSlots == nullptr) return false;
      for (int s = rangeFirst; s <= rangeLast; ++s) {
        if (isSlotFrozenValid(s) || slots[s].hasDynamicOutputSize()) return false;
      }
      const int sSnake = rangeLast - 4;
      const int sMulA = sSnake;
      const int sSin = sSnake + 1;
      const int sSq = sSnake + 2;
      const int sTerm = sSnake + 3;
      const int sAddF = sSnake + 4;
      if (slots[sMulA].ident.opName != "multiply" ||
          slots[sSin].ident.opName != "sin" ||
          (slots[sTerm].ident.opName != "multiply" &&
           slots[sTerm].ident.opName != "divide" &&
           slots[sTerm].ident.opName != "realdiv") ||
          slots[sAddF].ident.opName != "add") {
        return false;
      }
      const auto& wMulA = slots[sMulA].wiring;
      const auto& wSin = slots[sSin].wiring;
      const auto& wSq = slots[sSq].wiring;
      const auto& wTerm = slots[sTerm].wiring;
      const auto& wAddF = slots[sAddF].wiring;
      if (wMulA.numInputs != 2 || wMulA.numOutputs != 1 ||
          wSin.numInputs != 1 || wSin.numOutputs != 1 ||
          wSq.numOutputs != 1 ||
          wTerm.numInputs != 2 || wTerm.numOutputs != 1 ||
          wAddF.numInputs != 2 || wAddF.numOutputs != 1 ||
          wMulA.inputSourceIndices == nullptr || wMulA.outputSlotIndices == nullptr ||
          wSin.inputSourceIndices == nullptr || wSin.outputSlotIndices == nullptr ||
          wSq.inputSourceIndices == nullptr || wSq.outputSlotIndices == nullptr ||
          wTerm.inputSourceIndices == nullptr || wTerm.outputSlotIndices == nullptr ||
          wAddF.inputSourceIndices == nullptr || wAddF.outputSlotIndices == nullptr) {
        return false;
      }
      const int ayOut = wMulA.outputSlotIndices[0];
      const int sOut = wSin.outputSlotIndices[0];
      const int s2Out = wSq.outputSlotIndices[0];
      const int termOut = wTerm.outputSlotIndices[0];
      const int finalOut = wAddF.outputSlotIndices[0];
      int ySrc = -1;
      if (wAddF.inputSourceIndices[0] == termOut) ySrc = wAddF.inputSourceIndices[1];
      else if (wAddF.inputSourceIndices[1] == termOut) ySrc = wAddF.inputSourceIndices[0];
      int alphaSrc = -1;
      if (ySrc != -1) {
        if (wMulA.inputSourceIndices[0] == ySrc) alphaSrc = wMulA.inputSourceIndices[1];
        else if (wMulA.inputSourceIndices[1] == ySrc) alphaSrc = wMulA.inputSourceIndices[0];
      }
      bool snakeDiv = false;
      int invAlphaSrc = -1;
      if (slots[sTerm].ident.opName == "multiply") {
        snakeDiv = false;
        if (wTerm.inputSourceIndices[0] == s2Out) invAlphaSrc = wTerm.inputSourceIndices[1];
        else if (wTerm.inputSourceIndices[1] == s2Out) invAlphaSrc = wTerm.inputSourceIndices[0];
      } else {
        snakeDiv = true;
        if (wTerm.inputSourceIndices[0] == s2Out) invAlphaSrc = wTerm.inputSourceIndices[1];
      }
      int sInternalUses = 0;
      if (ySrc == -1 || alphaSrc == -1 || invAlphaSrc == -1 ||
          ayOut < 0 || ayOut >= totalOutputSlots ||
          sOut < 0 || sOut >= totalOutputSlots ||
          s2Out < 0 || s2Out >= totalOutputSlots ||
          termOut < 0 || termOut >= totalOutputSlots ||
          finalOut < 0 || finalOut >= totalOutputSlots ||
          wSin.inputSourceIndices[0] != ayOut ||
          !matchSquareSlot(slots[sSq], sOut, externalInputs, numExternalInputs,
                           outputSlots, totalOutputSlots, sInternalUses)) {
        return false;
      }
      ensurePlanSlotUseCount();
      if ((*planSlotUseCountPtr)[static_cast<size_t>(ayOut)] != 1 ||
          (*planSlotUseCountPtr)[static_cast<size_t>(sOut)] != sInternalUses ||
          (*planSlotUseCountPtr)[static_cast<size_t>(s2Out)] != 1 ||
          (*planSlotUseCountPtr)[static_cast<size_t>(termOut)] != 1) {
        return false;
      }
      int x0Src = ySrc;
      int x1Src = -1;
      int x2Src = -1;
      int saveSum1Slot = -1;
      int saveSum2Slot = -1;
      int saveYSlot = -1;
      int preScaleMode = 0;
      int preScaleSrc = -1;
      int gammaSrc = -1;
      int betaSrc = -1;
      if (sSnake > rangeFirst) {
        int idx = rangeFirst;
        int curOut = -1;
        if (idx < sSnake && slots[idx].ident.opName == "add") {
          const auto& w0 = slots[idx].wiring;
          if (w0.numInputs != 2 || w0.numOutputs != 1 ||
              w0.inputSourceIndices == nullptr || w0.outputSlotIndices == nullptr) return false;
          x0Src = w0.inputSourceIndices[0];
          x1Src = w0.inputSourceIndices[1];
          curOut = w0.outputSlotIndices[0];
          if (curOut < 0 || curOut >= totalOutputSlots) return false;
          const int expectedUses = (idx + 1 == sSnake) ? 2 : 1;
          if ((*planSlotUseCountPtr)[static_cast<size_t>(curOut)] > expectedUses) saveSum1Slot = curOut;
          ++idx;
        }
        if (idx < sSnake && curOut >= 0 && slots[idx].ident.opName == "add") {
          const auto& w1 = slots[idx].wiring;
          if (w1.numInputs != 2 || w1.numOutputs != 1 ||
              w1.inputSourceIndices == nullptr || w1.outputSlotIndices == nullptr) return false;
          if (w1.inputSourceIndices[0] == curOut && w1.inputSourceIndices[1] != curOut)
            x2Src = w1.inputSourceIndices[1];
          else if (w1.inputSourceIndices[1] == curOut && w1.inputSourceIndices[0] != curOut)
            x2Src = w1.inputSourceIndices[0];
          else
            return false;
          curOut = w1.outputSlotIndices[0];
          if (curOut < 0 || curOut >= totalOutputSlots) return false;
          const int expectedUses = (idx + 1 == sSnake) ? 2 : 1;
          if ((*planSlotUseCountPtr)[static_cast<size_t>(curOut)] > expectedUses) saveSum2Slot = curOut;
          ++idx;
        }
        if (idx + 1 < sSnake && curOut >= 0 &&
            (slots[idx].ident.opName == "multiply" || slots[idx].ident.opName == "divide" ||
             slots[idx].ident.opName == "realdiv") &&
            slots[idx + 1].ident.opName == "multiply") {
          const auto& wSc = slots[idx].wiring;
          if (wSc.numInputs != 2 || wSc.numOutputs != 1 ||
              wSc.inputSourceIndices == nullptr || wSc.outputSlotIndices == nullptr) return false;
          const bool isMul = (slots[idx].ident.opName == "multiply");
          if (wSc.inputSourceIndices[0] == curOut && wSc.inputSourceIndices[1] != curOut) {
            preScaleSrc = wSc.inputSourceIndices[1];
            preScaleMode = isMul ? 1 : 2;
          } else if (isMul && wSc.inputSourceIndices[1] == curOut && wSc.inputSourceIndices[0] != curOut) {
            preScaleSrc = wSc.inputSourceIndices[0];
            preScaleMode = 1;
          } else {
            return false;
          }
          const int scOut = wSc.outputSlotIndices[0];
          if (scOut < 0 || scOut >= totalOutputSlots ||
              (*planSlotUseCountPtr)[static_cast<size_t>(scOut)] != 1) return false;
          curOut = scOut;
          ++idx;
        }
        if (idx < sSnake && slots[idx].ident.opName == "multiply") {
          const auto& wG = slots[idx].wiring;
          if (wG.numInputs != 2 || wG.numOutputs != 1 ||
              wG.inputSourceIndices == nullptr || wG.outputSlotIndices == nullptr) return false;
          if (curOut < 0) {
            x0Src = wG.inputSourceIndices[0];
            gammaSrc = wG.inputSourceIndices[1];
          } else if (wG.inputSourceIndices[0] == curOut && wG.inputSourceIndices[1] != curOut) {
            gammaSrc = wG.inputSourceIndices[1];
          } else if (wG.inputSourceIndices[1] == curOut && wG.inputSourceIndices[0] != curOut) {
            gammaSrc = wG.inputSourceIndices[0];
          } else {
            return false;
          }
          const int gOut = wG.outputSlotIndices[0];
          if (gOut < 0 || gOut >= totalOutputSlots) return false;
          const bool hasBetaAfter = (idx + 1 < sSnake);
          if (hasBetaAfter && (*planSlotUseCountPtr)[static_cast<size_t>(gOut)] != 1) return false;
          curOut = gOut;
          ++idx;
        }
        if (idx < sSnake && curOut >= 0 && slots[idx].ident.opName == "add") {
          const auto& wB = slots[idx].wiring;
          if (wB.numInputs != 2 || wB.numOutputs != 1 ||
              wB.inputSourceIndices == nullptr || wB.outputSlotIndices == nullptr) return false;
          if (wB.inputSourceIndices[0] == curOut && wB.inputSourceIndices[1] != curOut)
            betaSrc = wB.inputSourceIndices[1];
          else if (wB.inputSourceIndices[1] == curOut && wB.inputSourceIndices[0] != curOut)
            betaSrc = wB.inputSourceIndices[0];
          else
            return false;
          curOut = wB.outputSlotIndices[0];
          if (curOut < 0 || curOut >= totalOutputSlots) return false;
          ++idx;
        }
        if (idx != sSnake || curOut != ySrc) return false;
        if ((*planSlotUseCountPtr)[static_cast<size_t>(ySrc)] > 2 &&
            ySrc != saveSum1Slot && ySrc != saveSum2Slot) {
          saveYSlot = ySrc;
        }
      }
      auto isDeadSlot = [&](int src) -> bool {
        if (src < 0 || deadSlots == nullptr) return false;
        for (int k = 0; k < numDeadSlots; ++k) {
          if (deadSlots[k] == src) return true;
        }
        return false;
      };
      if (isDeadSlot(x0Src) || isDeadSlot(x1Src) || isDeadSlot(x2Src) || isDeadSlot(preScaleSrc) ||
          isDeadSlot(gammaSrc) || isDeadSlot(betaSrc) || isDeadSlot(alphaSrc) || isDeadSlot(invAlphaSrc)) {
        return false;
      }
      NDArray* x0Arr = planSourceArray(x0Src, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
      NDArray* gammaArr = gammaSrc != -1 ? planSourceArray(gammaSrc, externalInputs, numExternalInputs,
                                                           outputSlots, totalOutputSlots)
                                         : nullptr;
      if (x1Src == -1 && gammaArr != nullptr && x0Arr != nullptr &&
          gammaArr->lengthOf() > x0Arr->lengthOf()) {
        std::swap(x0Arr, gammaArr);
      }
      NDArray* x1Arr = x1Src != -1 ? planSourceArray(x1Src, externalInputs, numExternalInputs,
                                                     outputSlots, totalOutputSlots)
                                   : nullptr;
      NDArray* x2Arr = x2Src != -1 ? planSourceArray(x2Src, externalInputs, numExternalInputs,
                                                     outputSlots, totalOutputSlots)
                                   : nullptr;
      NDArray* preScaleArr = preScaleSrc != -1 ? planSourceArray(preScaleSrc, externalInputs, numExternalInputs,
                                                                 outputSlots, totalOutputSlots)
                                               : nullptr;
      NDArray* betaArr = betaSrc != -1 ? planSourceArray(betaSrc, externalInputs, numExternalInputs,
                                                         outputSlots, totalOutputSlots)
                                       : nullptr;
      NDArray* alphaArr = planSourceArray(alphaSrc, externalInputs, numExternalInputs,
                                          outputSlots, totalOutputSlots);
      NDArray* invAlphaArr = planSourceArray(invAlphaSrc, externalInputs, numExternalInputs,
                                             outputSlots, totalOutputSlots);
      NDArray* finalOutArr = outputSlots[finalOut];
      NDArray* saveSum1Arr = saveSum1Slot >= 0 ? outputSlots[saveSum1Slot] : nullptr;
      NDArray* saveSum2Arr = saveSum2Slot >= 0 ? outputSlots[saveSum2Slot] : nullptr;
      NDArray* saveYArr = saveYSlot >= 0 ? outputSlots[saveYSlot] : nullptr;

      float preScaleVal = 1.0f;
      if (preScaleMode != 0) {
        if (preScaleArr == nullptr || preScaleArr->dataType() != DataType::FLOAT32 ||
            preScaleArr->lengthOf() != 1 || preScaleArr->buffer() == nullptr) return false;
        preScaleVal = *static_cast<const float*>(preScaleArr->buffer());
        if (!std::isfinite(preScaleVal) || (preScaleMode == 2 && preScaleVal == 0.0f)) return false;
      }
      if (x0Arr == nullptr || x0Arr->dataType() != DataType::FLOAT32 ||
          x0Arr->rankOf() < 2 || !tritonCpuIsDenseC(x0Arr) ||
          finalOutArr == nullptr || finalOutArr->dataType() != DataType::FLOAT32 ||
          !finalOutArr->isSameShape(x0Arr) || !tritonCpuIsDenseC(finalOutArr)) {
        return false;
      }
      const LongType rowLen = x0Arr->sizeAt(-1);
      const LongType totalElems = x0Arr->lengthOf();
      const LongType numRows = rowLen > 0 ? (totalElems / rowLen) : 0;
      if (rowLen < 32 || numRows < 1 || totalElems < 4096) return false;
      if (x1Src != -1 && (x1Arr == nullptr || x1Arr->dataType() != DataType::FLOAT32 ||
                          !x1Arr->isSameShape(x0Arr) || !tritonCpuIsDenseC(x1Arr))) return false;
      if (x2Src != -1 && (x2Arr == nullptr || x2Arr->dataType() != DataType::FLOAT32 ||
                          !x2Arr->isSameShape(x0Arr) || !tritonCpuIsDenseC(x2Arr))) return false;
      if (saveSum1Slot >= 0 && (saveSum1Arr == nullptr || saveSum1Arr->dataType() != DataType::FLOAT32 ||
                                !saveSum1Arr->isSameShape(x0Arr) || !tritonCpuIsDenseC(saveSum1Arr))) return false;
      if (saveSum2Slot >= 0 && (saveSum2Arr == nullptr || saveSum2Arr->dataType() != DataType::FLOAT32 ||
                                !saveSum2Arr->isSameShape(x0Arr) || !tritonCpuIsDenseC(saveSum2Arr))) return false;
      if (saveYSlot >= 0 && (saveYArr == nullptr || saveYArr->dataType() != DataType::FLOAT32 ||
                             !saveYArr->isSameShape(x0Arr) || !tritonCpuIsDenseC(saveYArr))) return false;
      NormParamMode gammaMode = NormParamMode::SCALAR;
      NormParamMode betaMode = NormParamMode::SCALAR;
      NormParamMode alphaMode = NormParamMode::SCALAR;
      NormParamMode invAlphaMode = NormParamMode::SCALAR;
      if ((gammaSrc != -1 && !classifyNormParam(gammaArr, x0Arr, numRows, rowLen, gammaMode)) ||
          (betaSrc != -1 && !classifyNormParam(betaArr, x0Arr, numRows, rowLen, betaMode)) ||
          !classifyNormParam(alphaArr, x0Arr, numRows, rowLen, alphaMode) ||
          !classifyNormParam(invAlphaArr, x0Arr, numRows, rowLen, invAlphaMode)) {
        return false;
      }
      auto outNoAlias = [&](NDArray* dst) -> bool {
        if (dst == nullptr) return true;
        const DataBuffer* db = dst->dataBuffer();
        return db != nullptr && db != x0Arr->dataBuffer() &&
               (x1Arr == nullptr || db != x1Arr->dataBuffer()) &&
               (x2Arr == nullptr || db != x2Arr->dataBuffer()) &&
               (gammaArr == nullptr || db != gammaArr->dataBuffer()) &&
               (betaArr == nullptr || db != betaArr->dataBuffer()) &&
               db != alphaArr->dataBuffer() && db != invAlphaArr->dataBuffer();
      };
      const bool distinctOuts =
          (saveSum1Arr == nullptr || saveSum1Arr->dataBuffer() != finalOutArr->dataBuffer()) &&
          (saveSum2Arr == nullptr || saveSum2Arr->dataBuffer() != finalOutArr->dataBuffer()) &&
          (saveYArr == nullptr || saveYArr->dataBuffer() != finalOutArr->dataBuffer()) &&
          (saveSum1Arr == nullptr || saveSum2Arr == nullptr ||
           saveSum1Arr->dataBuffer() != saveSum2Arr->dataBuffer()) &&
          (saveSum1Arr == nullptr || saveYArr == nullptr ||
           saveSum1Arr->dataBuffer() != saveYArr->dataBuffer()) &&
          (saveSum2Arr == nullptr || saveYArr == nullptr ||
           saveSum2Arr->dataBuffer() != saveYArr->dataBuffer());
      if (!distinctOuts || !outNoAlias(finalOutArr) || !outNoAlias(saveSum1Arr) ||
          !outNoAlias(saveSum2Arr) || !outNoAlias(saveYArr)) {
        return false;
      }
      plan.rangeFirst = rangeFirst;
      plan.rangeLast = rangeLast;
      plan.x0Arr = x0Arr;
      plan.x1Arr = x1Arr;
      plan.x2Arr = x2Arr;
      plan.saveSum1Arr = saveSum1Arr;
      plan.saveSum2Arr = saveSum2Arr;
      plan.saveYArr = saveYArr;
      plan.finalOutArr = finalOutArr;
      plan.preScaleMode = preScaleMode;
      plan.preScaleVal = preScaleVal;
      plan.gammaArr = gammaArr;
      plan.gammaMode = gammaMode;
      plan.betaArr = betaArr;
      plan.betaMode = betaMode;
      plan.alphaArr = alphaArr;
      plan.alphaMode = alphaMode;
      plan.invAlphaArr = invAlphaArr;
      plan.invAlphaMode = invAlphaMode;
      plan.snakeDiv = snakeDiv;
      plan.numRows = numRows;
      plan.rowLen = rowLen;
      return true;
    };

    auto execSnake1dPlan = [&](const Snake1dRangePlan& plan) {
      const auto tf0 = recordProfile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      runFusedPrefixSnake1dF32(
          static_cast<const float*>(plan.x0Arr->buffer()),
          plan.x1Arr != nullptr ? static_cast<const float*>(plan.x1Arr->buffer()) : nullptr,
          plan.x2Arr != nullptr ? static_cast<const float*>(plan.x2Arr->buffer()) : nullptr,
          plan.saveSum1Arr != nullptr ? static_cast<float*>(plan.saveSum1Arr->buffer()) : nullptr,
          plan.saveSum2Arr != nullptr ? static_cast<float*>(plan.saveSum2Arr->buffer()) : nullptr,
          plan.saveYArr != nullptr ? static_cast<float*>(plan.saveYArr->buffer()) : nullptr,
          static_cast<float*>(plan.finalOutArr->buffer()),
          plan.preScaleMode, plan.preScaleVal,
          plan.gammaArr != nullptr ? static_cast<const float*>(plan.gammaArr->buffer()) : nullptr, plan.gammaMode,
          plan.betaArr != nullptr ? static_cast<const float*>(plan.betaArr->buffer()) : nullptr, plan.betaMode,
          static_cast<const float*>(plan.alphaArr->buffer()), plan.alphaMode,
          static_cast<const float*>(plan.invAlphaArr->buffer()), plan.invAlphaMode,
          plan.snakeDiv, plan.numRows, plan.rowLen);
      if (recordProfile) {
        const double us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tf0).count();
        totalCompiledUs += us;
        const std::string label = "fused:prefix_snake1d";
        auto& agg = opAgg[label];
        agg.totalUs += us;
        if (us > agg.maxUs) agg.maxUs = us;
        ++agg.count;
        topSteps.push_back({label, plan.rangeFirst, plan.rangeLast, us});
      }
    };

    // Fused conv1d + multi-op epilogue for HiFi-GAN / ISTFTNet / WaveNet:
    //   native:conv1d(x, w[, bias]) -> compiled: [add [+ add [+ add]]] [scale] [leakyrelu | relu] [+ independent Snake1D]
    // Eliminates dead convOut and intermediate add/scale DRAM writes+reads by fusing directly
    // inside fast_conv1d_s1_sgemm / fast_pointwise_sgemm's L1/L2-hot tile epilogue, and runs any
    // trailing independent affine+Snake1D suffix (e.g. Kokoro MRF branch N+1 fused into the same
    // Triton MAP step as branch N's residual/MRF add+add) through AVX2/NEON runFusedPrefixSnake1dF32.
    if (step.native && nativeExecutor_ != nullptr && stepIdx + 1 < compiledSeg->schedule.size() &&
        slots != nullptr && outputSlots != nullptr) {
      const ScheduleStep& st1 = compiledSeg->schedule[stepIdx + 1];
      const int sConv = step.last;
      const int st1Len = st1.last - st1.first + 1;
      if (!st1.native && st1Len >= 1 && st1Len <= 12 && !isSlotFrozenValid(sConv) &&
          slots[sConv].ident.opName == "conv1d") {
        bool postNoFrozen = true;
        for (int s = st1.first; s <= st1.last; ++s) {
          if (isSlotFrozenValid(s)) {
            postNoFrozen = false;
            break;
          }
        }
        const auto& wConv = slots[sConv].wiring;
        const auto& aConv = slots[sConv].args;
        if (postNoFrozen && (wConv.numInputs == 2 || wConv.numInputs == 3) && wConv.numOutputs == 1 &&
            wConv.inputSourceIndices != nullptr && wConv.outputSlotIndices != nullptr &&
            aConv.numIArgs >= 5 && aConv.iArgs != nullptr) {
          const int convOut = wConv.outputSlotIndices[0];
          const LongType paddingMode = aConv.iArgs[4];
          const bool isNCW = (aConv.numIArgs > 5 ? aConv.iArgs[5] : 1) == 0;
          const int wFormat = static_cast<int>(aConv.numIArgs > 6 ? aConv.iArgs[6] : 0);
          if (convOut >= 0 && convOut < totalOutputSlots && paddingMode == 0 && isNCW &&
              wFormat >= 0 && wFormat <= 2) {
            ensurePlanSlotUseCount();
            int curOut = convOut;
            int deadIntermediates[5] = {convOut, -1, -1, -1, -1};
            int numDeadIntermediates = 1;
            int resSrcs[3] = {0, 0, 0};
            int numAdds = 0;
            int postScaleMode = 0;  // 0=none, 1=mul, 2=div
            int postScaleSrc = 0;
            bool applyLeaky = false;
            bool postIsRelu = false;
            float leakyAlpha = 0.01f;
            int pos = st1.first;

            // Up to 3 residual adds: add(curOut, resK). Stop cleanly if the next op doesn't
            // consume curOut (e.g. an independent trailing affine+Snake1D range in the same step).
            while (pos <= st1.last && numAdds < 3 && slots[pos].ident.opName == "add") {
              const auto& wAdd = slots[pos].wiring;
              if (wAdd.numInputs != 2 || wAdd.numOutputs != 1 ||
                  wAdd.inputSourceIndices == nullptr || wAdd.outputSlotIndices == nullptr ||
                  (*planSlotUseCountPtr)[static_cast<size_t>(curOut)] != 1) {
                break;
              }
              const int a0 = wAdd.inputSourceIndices[0];
              const int a1 = wAdd.inputSourceIndices[1];
              int other = 0;
              if (a0 == curOut && a1 != curOut) other = a1;
              else if (a1 == curOut && a0 != curOut) other = a0;
              else break;
              const int nextOut = wAdd.outputSlotIndices[0];
              if (nextOut < 0 || nextOut >= totalOutputSlots || nextOut == curOut) break;
              if (numAdds > 0 && numDeadIntermediates < 5) deadIntermediates[numDeadIntermediates++] = curOut;
              resSrcs[numAdds++] = other;
              curOut = nextOut;
              ++pos;
            }
            // Optional scalar post-scale: multiply(curOut, s) or divide/realdiv(curOut, s)
            if (pos <= st1.last &&
                (slots[pos].ident.opName == "multiply" || slots[pos].ident.opName == "divide" ||
                 slots[pos].ident.opName == "realdiv")) {
              const auto& wSc = slots[pos].wiring;
              if (wSc.numInputs == 2 && wSc.numOutputs == 1 &&
                  wSc.inputSourceIndices != nullptr && wSc.outputSlotIndices != nullptr &&
                  (*planSlotUseCountPtr)[static_cast<size_t>(curOut)] == 1) {
                const bool isMul = (slots[pos].ident.opName == "multiply");
                const int a0 = wSc.inputSourceIndices[0];
                const int a1 = wSc.inputSourceIndices[1];
                int candScaleSrc = 0;
                int candMode = 0;
                if (a0 == curOut && a1 != curOut) {
                  candScaleSrc = a1;
                  candMode = isMul ? 1 : 2;
                } else if (isMul && a1 == curOut && a0 != curOut) {
                  candScaleSrc = a0;
                  candMode = 1;
                }
                if (candMode != 0) {
                  const int nextOut = wSc.outputSlotIndices[0];
                  if (nextOut >= 0 && nextOut < totalOutputSlots && nextOut != curOut) {
                    if (curOut != convOut && numDeadIntermediates < 5) deadIntermediates[numDeadIntermediates++] = curOut;
                    postScaleSrc = candScaleSrc;
                    postScaleMode = candMode;
                    curOut = nextOut;
                    ++pos;
                  }
                }
              }
            }
            // Optional leakyrelu or relu
            if (pos <= st1.last &&
                (slots[pos].ident.opName == "leakyrelu" || slots[pos].ident.opName == "relu")) {
              const auto& wAct = slots[pos].wiring;
              if (wAct.numInputs == 1 && wAct.numOutputs == 1 &&
                  wAct.inputSourceIndices != nullptr && wAct.outputSlotIndices != nullptr &&
                  wAct.inputSourceIndices[0] == curOut &&
                  (*planSlotUseCountPtr)[static_cast<size_t>(curOut)] == 1) {
                const int nextOut = wAct.outputSlotIndices[0];
                if (nextOut >= 0 && nextOut < totalOutputSlots && nextOut != curOut) {
                  if (curOut != convOut && numDeadIntermediates < 5) deadIntermediates[numDeadIntermediates++] = curOut;
                  postIsRelu = (slots[pos].ident.opName == "relu");
                  if (postIsRelu) {
                    leakyAlpha = 0.0f;
                  } else if (slots[pos].args.numTArgs >= 1 && slots[pos].args.tArgs != nullptr) {
                    leakyAlpha = static_cast<float>(slots[pos].args.tArgs[0]);
                  }
                  applyLeaky = true;
                  curOut = nextOut;
                  ++pos;
                }
              }
            }

            Snake1dRangePlan trailingSnakePlan;
            const bool consumedAllSt1 = (pos == st1.last + 1);
            const bool hasTrailingSnake =
                !consumedAllSt1 && curOut != convOut &&
                matchSnake1dRange(pos, st1.last, deadIntermediates, numDeadIntermediates, trailingSnakePlan);

            if ((consumedAllSt1 || hasTrailingSnake) && curOut != convOut) {
              NDArray* xArr = planSourceArray(wConv.inputSourceIndices[0], externalInputs, numExternalInputs,
                                              outputSlots, totalOutputSlots);
              NDArray* wArr = planSourceArray(wConv.inputSourceIndices[1], externalInputs, numExternalInputs,
                                              outputSlots, totalOutputSlots);
              NDArray* bArr = (wConv.numInputs == 3)
                                  ? planSourceArray(wConv.inputSourceIndices[2], externalInputs, numExternalInputs,
                                                    outputSlots, totalOutputSlots)
                                  : nullptr;
              NDArray* resArr = numAdds >= 1 ? planSourceArray(resSrcs[0], externalInputs, numExternalInputs,
                                                               outputSlots, totalOutputSlots)
                                             : nullptr;
              NDArray* res2Arr = numAdds >= 2 ? planSourceArray(resSrcs[1], externalInputs, numExternalInputs,
                                                                outputSlots, totalOutputSlots)
                                              : nullptr;
              NDArray* res3Arr = numAdds >= 3 ? planSourceArray(resSrcs[2], externalInputs, numExternalInputs,
                                                                outputSlots, totalOutputSlots)
                                              : nullptr;
              NDArray* scaleArr = postScaleMode != 0 ? planSourceArray(postScaleSrc, externalInputs, numExternalInputs,
                                                                       outputSlots, totalOutputSlots)
                                                     : nullptr;
              NDArray* outArr = outputSlots[curOut];
              float postScaleVal = 1.0f;
              bool scaleOk = (postScaleMode == 0);
              if (postScaleMode != 0 && scaleArr != nullptr && scaleArr->dataType() == DataType::FLOAT32 &&
                  scaleArr->lengthOf() == 1 && scaleArr->buffer() != nullptr) {
                postScaleVal = *static_cast<const float*>(scaleArr->buffer());
                scaleOk = std::isfinite(postScaleVal) && (postScaleMode == 1 || postScaleVal != 0.0f);
              }
              bool resOk = true;
              if (numAdds >= 1 && (resArr == nullptr || resArr->dataBuffer() == nullptr ||
                                   resArr->dataBuffer() == (outArr ? outArr->dataBuffer() : nullptr)))
                resOk = false;
              if (numAdds >= 2 && (res2Arr == nullptr || res2Arr->dataBuffer() == nullptr ||
                                   res2Arr->dataBuffer() == (outArr ? outArr->dataBuffer() : nullptr)))
                resOk = false;
              if (numAdds >= 3 && (res3Arr == nullptr || res3Arr->dataBuffer() == nullptr ||
                                   res3Arr->dataBuffer() == (outArr ? outArr->dataBuffer() : nullptr)))
                resOk = false;

              if (scaleOk && resOk && xArr != nullptr && wArr != nullptr && outArr != nullptr &&
                  xArr->dataBuffer() != outArr->dataBuffer() && wArr->dataBuffer() != outArr->dataBuffer() &&
                  (bArr == nullptr || bArr->dataBuffer() != outArr->dataBuffer()) &&
                  (scaleArr == nullptr || scaleArr->dataBuffer() != outArr->dataBuffer())) {
                if (step.first < sConv) {
                  const Status prefixSt = runNativeRange(step.first, sConv - 1);
                  if (prefixSt != Status::OK) return prefixSt;
                }
                LongType kW = aConv.iArgs[0];
                if (kW <= 0 && wArr->rankOf() == 3) {
                  const int kwAxis = (wFormat == 0) ? 0 : (wFormat == 1 ? 2 : 1);
                  kW = wArr->sizeAt(kwAxis);
                }
                const LongType sW = aConv.iArgs[1];
                const LongType pW = aConv.iArgs[2];
                const LongType dW = aConv.iArgs[3];
                const auto tf0 = recordProfile ? std::chrono::steady_clock::now()
                                               : std::chrono::steady_clock::time_point{};
                const bool fusedConvOk =
                    (numAdds >= 2 || postScaleMode != 0)
                        ? sd::ops::platforms::tryRunOneDnnFast1dConvWithPostAdd3ScaleF32(
                              xArr, wArr, bArr, resArr, res2Arr, res3Arr, outArr, kW, sW, pW, dW,
                              /*channelsFirst=*/true, wFormat, applyLeaky, leakyAlpha,
                              /*applyInputLeakyRelu=*/false, 0.0f, postScaleMode, postScaleVal)
                        : sd::ops::platforms::tryRunOneDnnFast1dConvWithEpilogueF32(
                              xArr, wArr, bArr, resArr, outArr, kW, sW, pW, dW,
                              /*channelsFirst=*/true, wFormat, applyLeaky, leakyAlpha);
                if (fusedConvOk) {
                  if (recordProfile) {
                    const double us =
                        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tf0).count();
                    totalNativeUs += us;
                    std::string label = "fused:conv1d";
                    if (numAdds == 1) label += "_add";
                    else if (numAdds == 2) label += "_add2";
                    else if (numAdds == 3) label += "_add3";
                    if (postScaleMode != 0) label += "_scale";
                    if (applyLeaky) label += postIsRelu ? "_relu" : "_leakyrelu";
                    auto& agg = opAgg[label];
                    agg.totalUs += us;
                    if (us > agg.maxUs) agg.maxUs = us;
                    ++agg.count;
                    topSteps.push_back({label, sConv, pos - 1, us});
                  }
                  if (hasTrailingSnake) {
                    execSnake1dPlan(trailingSnakePlan);
                  }
                  for (int s = step.first; s <= st1.last; ++s) {
                    if (!slots[s].hasDynamicOutputSize()) continue;
                    for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
                      const int outputSlot = slots[s].wiring.outputSlotIndices[o];
                      if (outputSlot >= 0) narrowedOutputs.push_back(outputSlot);
                    }
                  }
                  stepIdx += 1;
                  continue;
                }
                // Runtime preconditions not met: run sConv natively (prefix already ran) and let st1 run normally.
                const Status convSt = runNativeRange(sConv, sConv);
                if (convSt != Status::OK) return convSt;
                for (int s = step.first; s <= step.last; ++s) {
                  if (!slots[s].hasDynamicOutputSize()) continue;
                  for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
                    const int outputSlot = slots[s].wiring.outputSlotIndices[o];
                    if (outputSlot >= 0) narrowedOutputs.push_back(outputSlot);
                  }
                }
                continue;
              }
            }
          }
        }
      }
    }

    // Single-pass AVX2/NEON fast path for standalone compiled Snake1D chains.
    if (!step.native && slots != nullptr && outputSlots != nullptr) {
      Snake1dRangePlan standaloneSnakePlan;
      if (matchSnake1dRange(step.first, step.last, nullptr, 0, standaloneSnakePlan)) {
        execSnake1dPlan(standaloneSnakePlan);
        continue;
      }
    }

    // Fused AVX2+FMA / ARM64 NEON exact Erf-GELU fast path:
    //   5-op: mul|div(x, c0) -> erf -> add(., c1) -> mul(x, .) -> mul(., c2)  (Piper DDSConv GELU)
    //   7-op: ... -> add(res, .) -> mul(., mask)                              (Piper DDSConv residual+mask)
    if (!step.native && (step.last - step.first + 1 == 5 || step.last - step.first + 1 == 7) &&
        slots != nullptr && outputSlots != nullptr) {
      const int stepLen = step.last - step.first + 1;
      bool shapeOk = true;
      for (int s = step.first; s <= step.last; ++s) {
        const auto& sl = slots[s];
        if (isSlotFrozenValid(s) || sl.hasDynamicOutputSize() || sl.wiring.numOutputs != 1 ||
            sl.wiring.inputSourceIndices == nullptr || sl.wiring.outputSlotIndices == nullptr ||
            sl.args.numIArgs != 0 || sl.args.numTArgs != 0 || sl.args.numDArgs != 0) {
          shapeOk = false;
          break;
        }
      }
      if (shapeOk) {
        auto readScalarF32 = [&](int srcIdx, float& outVal) -> bool {
          NDArray* arr = planSourceArray(srcIdx, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
          if (arr == nullptr || arr->dataType() != DataType::FLOAT32 || arr->lengthOf() != 1 ||
              arr->buffer() == nullptr || arr->hasPaddedBuffer()) {
            return false;
          }
          outVal = static_cast<const float*>(arr->bufferWithOffset(0))[0];
          return true;
        };
        const NativeSlot& s0 = slots[step.first];
        const NativeSlot& s1 = slots[step.first + 1];
        const NativeSlot& s2 = slots[step.first + 2];
        const NativeSlot& s3 = slots[step.first + 3];
        const NativeSlot& s4 = slots[step.first + 4];
        const int s0Out = s0.wiring.outputSlotIndices[0];
        const int s1Out = s1.wiring.outputSlotIndices[0];
        const int s2Out = s2.wiring.outputSlotIndices[0];
        const int s3Out = s3.wiring.outputSlotIndices[0];
        const int s4Out = s4.wiring.outputSlotIndices[0];
        if (s0.wiring.numInputs == 2 && s1.wiring.numInputs == 1 && s1.ident.opName == "erf" &&
            s1.wiring.inputSourceIndices[0] == s0Out && s2.wiring.numInputs == 2 && s2.ident.opName == "add" &&
            s3.wiring.numInputs == 2 && s3.ident.opName == "multiply" &&
            s4.wiring.numInputs == 2 && s4.ident.opName == "multiply") {
          int xSrc = -1;
          float c0 = 0.0f;
          bool s0Ok = false;
          if (s0.ident.opName == "multiply") {
            if (readScalarF32(s0.wiring.inputSourceIndices[1], c0)) {
              xSrc = s0.wiring.inputSourceIndices[0];
              s0Ok = true;
            } else if (readScalarF32(s0.wiring.inputSourceIndices[0], c0)) {
              xSrc = s0.wiring.inputSourceIndices[1];
              s0Ok = true;
            }
          } else if (s0.ident.opName == "divide" || s0.ident.opName == "realdiv") {
            float denom = 0.0f;
            if (readScalarF32(s0.wiring.inputSourceIndices[1], denom) && denom != 0.0f) {
              xSrc = s0.wiring.inputSourceIndices[0];
              c0 = 1.0f / denom;
              s0Ok = true;
            }
          }
          float c1 = 0.0f;
          bool s2Ok = false;
          if (s0Ok) {
            if (s2.wiring.inputSourceIndices[0] == s1Out && readScalarF32(s2.wiring.inputSourceIndices[1], c1)) {
              s2Ok = true;
            } else if (s2.wiring.inputSourceIndices[1] == s1Out && readScalarF32(s2.wiring.inputSourceIndices[0], c1)) {
              s2Ok = true;
            }
          }
          float c2 = 0.0f;
          bool s34Ok = false;
          if (s2Ok) {
            const int s3a = s3.wiring.inputSourceIndices[0];
            const int s3b = s3.wiring.inputSourceIndices[1];
            const int s4a = s4.wiring.inputSourceIndices[0];
            const int s4b = s4.wiring.inputSourceIndices[1];
            // Form A: mul(x, addOut) -> mul(., c2)
            if ((s3a == xSrc && s3b == s2Out) || (s3a == s2Out && s3b == xSrc)) {
              if (s4a == s3Out && readScalarF32(s4b, c2)) s34Ok = true;
              else if (s4b == s3Out && readScalarF32(s4a, c2)) s34Ok = true;
            } else if (s3a == s2Out && readScalarF32(s3b, c2)) {
              // Form B: mul(addOut, c2) -> mul(x, .)
              if ((s4a == xSrc && s4b == s3Out) || (s4a == s3Out && s4b == xSrc)) s34Ok = true;
            } else if (s3b == s2Out && readScalarF32(s3a, c2)) {
              if ((s4a == xSrc && s4b == s3Out) || (s4a == s3Out && s4b == xSrc)) s34Ok = true;
            }
          }
          if (s34Ok && s0Out >= 0 && s0Out < totalOutputSlots && s1Out >= 0 && s1Out < totalOutputSlots &&
              s2Out >= 0 && s2Out < totalOutputSlots && s3Out >= 0 && s3Out < totalOutputSlots &&
              s4Out >= 0 && s4Out < totalOutputSlots) {
            bool tailOk = true;
            int resSrc = -1;
            int maskSrc = -1;
            int finalOut = s4Out;
            int s5Out = -1;
            if (stepLen == 7) {
              const NativeSlot& s5 = slots[step.first + 5];
              const NativeSlot& s6 = slots[step.first + 6];
              s5Out = s5.wiring.outputSlotIndices[0];
              finalOut = s6.wiring.outputSlotIndices[0];
              tailOk = (s5.wiring.numInputs == 2 && s5.ident.opName == "add" &&
                        s6.wiring.numInputs == 2 && s6.ident.opName == "multiply" &&
                        s5Out >= 0 && s5Out < totalOutputSlots && finalOut >= 0 && finalOut < totalOutputSlots);
              if (tailOk) {
                if (s5.wiring.inputSourceIndices[0] == s4Out) resSrc = s5.wiring.inputSourceIndices[1];
                else if (s5.wiring.inputSourceIndices[1] == s4Out) resSrc = s5.wiring.inputSourceIndices[0];
                else tailOk = false;
              }
              if (tailOk) {
                if (s6.wiring.inputSourceIndices[0] == s5Out) maskSrc = s6.wiring.inputSourceIndices[1];
                else if (s6.wiring.inputSourceIndices[1] == s5Out) maskSrc = s6.wiring.inputSourceIndices[0];
                else tailOk = false;
              }
            }
            if (tailOk) {
              ensurePlanSlotUseCount();
              const bool needAddOut = (stepLen == 7 && (*planSlotUseCountPtr)[static_cast<size_t>(s5Out)] > 1);
              const bool intermediatesDead =
                  (*planSlotUseCountPtr)[static_cast<size_t>(s0Out)] == 1 &&
                  (*planSlotUseCountPtr)[static_cast<size_t>(s1Out)] == 1 &&
                  (*planSlotUseCountPtr)[static_cast<size_t>(s2Out)] == 1 &&
                  (*planSlotUseCountPtr)[static_cast<size_t>(s3Out)] == 1 &&
                  (stepLen == 5 || (*planSlotUseCountPtr)[static_cast<size_t>(s4Out)] == 1);
              NDArray* zArr = outputSlots[finalOut];
              NDArray* xArr = planSourceArray(xSrc, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
              if (intermediatesDead && zArr != nullptr && xArr != nullptr &&
                  zArr->dataType() == DataType::FLOAT32 && xArr->dataType() == DataType::FLOAT32 &&
                  tritonCpuIsDenseC(zArr) && !zArr->hasPaddedBuffer() && !xArr->hasPaddedBuffer() &&
                  zArr->lengthOf() > 0 && xArr->isSameShape(zArr) &&
                  zArr->buffer() != nullptr && xArr->buffer() != nullptr) {
                const bool xDenseC = tritonCpuIsDenseC(xArr);
                bool arraysOk = xDenseC
                                    ? (zArr->dataBuffer() != xArr->dataBuffer() ||
                                       zArr->bufferWithOffset(0) == xArr->bufferWithOffset(0))
                                    : (zArr->dataBuffer() != xArr->dataBuffer() && xArr->rankOf() >= 0 &&
                                       xArr->rankOf() <= SD_MAX_RANK);
                NDArray* resArr = nullptr;
                NDArray* maskArr = nullptr;
                NDArray* addOutArr = nullptr;
                FastBinMode maskMode = FastBinMode::FLAT;
                LongType mid = 1;
                LongType inner = zArr->lengthOf();
                if (arraysOk && stepLen == 7) {
                  resArr = planSourceArray(resSrc, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
                  maskArr = planSourceArray(maskSrc, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
                  arraysOk = (resArr != nullptr && maskArr != nullptr &&
                              resArr->dataType() == DataType::FLOAT32 && maskArr->dataType() == DataType::FLOAT32 &&
                              tritonCpuIsDenseC(resArr) && tritonCpuIsDenseC(maskArr) &&
                              !resArr->hasPaddedBuffer() && !maskArr->hasPaddedBuffer() &&
                              resArr->isSameShape(zArr) && resArr->buffer() != nullptr && maskArr->buffer() != nullptr);
                  if (arraysOk && needAddOut) {
                    addOutArr = outputSlots[s5Out];
                    arraysOk = (addOutArr != nullptr && addOutArr->dataType() == DataType::FLOAT32 &&
                                tritonCpuIsDenseC(addOutArr) && !addOutArr->hasPaddedBuffer() &&
                                addOutArr->isSameShape(zArr) && addOutArr->buffer() != nullptr &&
                                addOutArr->dataBuffer() != zArr->dataBuffer() &&
                                addOutArr->dataBuffer() != xArr->dataBuffer() &&
                                addOutArr->dataBuffer() != resArr->dataBuffer() &&
                                addOutArr->dataBuffer() != maskArr->dataBuffer());
                  }
                  if (arraysOk) {
                    if (maskArr->isSameShape(zArr)) {
                      maskMode = FastBinMode::FLAT;
                    } else if (!matchFastBroadcastSmallToFull(maskArr, zArr, /*smallIsB=*/true, maskMode, mid, inner)) {
                      arraysOk = false;
                    }
                  }
                  if (arraysOk) {
                    if (!xDenseC) {
                      arraysOk = (zArr->dataBuffer() != resArr->dataBuffer() &&
                                  zArr->dataBuffer() != maskArr->dataBuffer());
                    } else {
                      arraysOk = (zArr->dataBuffer() != resArr->dataBuffer() ||
                                  zArr->bufferWithOffset(0) == resArr->bufferWithOffset(0)) &&
                                 (zArr->dataBuffer() != maskArr->dataBuffer() ||
                                  (maskMode == FastBinMode::FLAT &&
                                   zArr->bufferWithOffset(0) == maskArr->bufferWithOffset(0)));
                    }
                  }
                }
                if (arraysOk) {
                  float* zPtr = static_cast<float*>(zArr->bufferWithOffset(0));
                  const float* resPtr = (stepLen == 7) ? static_cast<const float*>(resArr->bufferWithOffset(0)) : nullptr;
                  const float* maskPtr =
                      (stepLen == 7) ? static_cast<const float*>(maskArr->bufferWithOffset(0)) : nullptr;
                  float* addOutPtr =
                      (addOutArr != nullptr) ? static_cast<float*>(addOutArr->bufferWithOffset(0)) : nullptr;
                  if (!xDenseC &&
                      tryRunFastErfGeluTransposed2dF32(xArr, resPtr, maskPtr, addOutPtr, zPtr, c0, c1, c2,
                                                       stepLen == 7, maskMode, inner)) {
                    // Single-pass fused transpose + Erf-GELU (+ residual add + mask mul) completed.
                  } else {
                    const float* xPtr = nullptr;
                    if (xDenseC) {
                      xPtr = static_cast<const float*>(xArr->bufferWithOffset(0));
                    } else {
                      tritonCpuCopyStridedToDenseF32(xArr, zPtr);
                      xPtr = zPtr;
                    }
                    runFastErfGeluF32(xPtr, resPtr, maskPtr, addOutPtr, zPtr, zArr->lengthOf(), c0, c1, c2, stepLen == 7,
                                      maskMode, mid, inner);
                  }
                  if (recordProfile) {
                    const double us =
                        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                    totalCompiledUs += us;
                    const std::string label = (stepLen == 7) ? "fused:fast_erf_gelu_add_mul" : "fused:fast_erf_gelu";
                    auto& agg = opAgg[label];
                    agg.totalUs += us;
                    if (us > agg.maxUs) agg.maxUs = us;
                    ++agg.count;
                    topSteps.push_back({label, step.first, step.last, us});
                  }
                  continue;
                }
              }
            }
          }
        }
      }
    }

    // Wave 102 CPU: Direct AVX2+FMA/NEON fast paths for 2-op, 3-op, and 6-op compiled FP32 steps:
    //   - 6-op ISTFT polar-to-rect: exp(x0)->mag, sin(x1)->p, cos(p), sin(p), mag*cos(p), mag*sin(p)
    //   - 3-op STFT hypot: square(b) + a -> sqrt
    //   - 3-op harmonic frac: (x * c) - floor(x * c)  (or divide)
    //   - 2-op exp+exp, sin*m, softplus+c, relu/leakyrelu*mask, and general binary+binary (FMA)
    if (!step.native && step.first < step.last && slots != nullptr && outputSlots != nullptr) {
      const int stepLen = step.last - step.first + 1;
      auto parseFastBinOp = [](const std::string& nm, FastBinOp& outOp) -> bool {
        if (nm == "add") { outOp = FastBinOp::ADD; return true; }
        if (nm == "subtract") { outOp = FastBinOp::SUB; return true; }
        if (nm == "multiply") { outOp = FastBinOp::MUL; return true; }
        if (nm == "divide" || nm == "realdiv") { outOp = FastBinOp::DIV; return true; }
        return false;
      };
      auto allStepSlotsEligible = [&]() -> bool {
        for (int s = step.first; s <= step.last; ++s) {
          if (isSlotFrozenValid(s) || slots[s].hasDynamicOutputSize()) return false;
          if (slots[s].args.numIArgs != 0 || slots[s].args.numDArgs != 0) return false;
          if (slots[s].wiring.numOutputs != 1 || slots[s].wiring.inputSourceIndices == nullptr ||
              slots[s].wiring.outputSlotIndices == nullptr) {
            return false;
          }
        }
        return true;
      };
      auto recordFastStep = [&](const std::string& label) {
        if (recordProfile) {
          const double us =
              std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
          totalCompiledUs += us;
          auto& agg = opAgg[label];
          agg.totalUs += us;
          if (us > agg.maxUs) agg.maxUs = us;
          ++agg.count;
          topSteps.push_back({label, step.first, step.last, us});
        }
      };

      bool matchedWave102 = false;

      if ((stepLen == 2 || stepLen == 3 || stepLen == 5 || stepLen == 6) && allStepSlotsEligible()) {
        ensurePlanSlotUseCount();
      }

      if (stepLen == 6 && allStepSlotsEligible()) {
        int expIdx = -1, cosIdx = -1, sinAIdx = -1, sinBIdx = -1, mulAIdx = -1, mulBIdx = -1;
        bool shapeOk = true;
        for (int s = step.first; s <= step.last; ++s) {
          const std::string& nm = slots[s].ident.opName;
          if (slots[s].args.numTArgs != 0) { shapeOk = false; break; }
          if (nm == "exp" && slots[s].wiring.numInputs == 1 && expIdx < 0) expIdx = s;
          else if (nm == "cos" && slots[s].wiring.numInputs == 1 && cosIdx < 0) cosIdx = s;
          else if (nm == "sin" && slots[s].wiring.numInputs == 1) {
            if (sinAIdx < 0) sinAIdx = s;
            else if (sinBIdx < 0) sinBIdx = s;
            else { shapeOk = false; break; }
          } else if (nm == "multiply" && slots[s].wiring.numInputs == 2) {
            if (mulAIdx < 0) mulAIdx = s;
            else if (mulBIdx < 0) mulBIdx = s;
            else { shapeOk = false; break; }
          } else { shapeOk = false; break; }
        }
        if (shapeOk && expIdx >= 0 && cosIdx >= 0 && sinAIdx >= 0 && sinBIdx >= 0 && mulAIdx >= 0 && mulBIdx >= 0) {
          const int magSlot = slots[expIdx].wiring.outputSlotIndices[0];
          const int phaseSlot = slots[cosIdx].wiring.inputSourceIndices[0];
          int phaseSinIdx = -1, sinPIdx = -1;
          if (slots[sinAIdx].wiring.outputSlotIndices[0] == phaseSlot &&
              slots[sinBIdx].wiring.inputSourceIndices[0] == phaseSlot) {
            phaseSinIdx = sinAIdx;
            sinPIdx = sinBIdx;
          } else if (slots[sinBIdx].wiring.outputSlotIndices[0] == phaseSlot &&
                     slots[sinAIdx].wiring.inputSourceIndices[0] == phaseSlot) {
            phaseSinIdx = sinBIdx;
            sinPIdx = sinAIdx;
          }
          if (phaseSinIdx >= 0 && sinPIdx >= 0) {
            const int cosSlot = slots[cosIdx].wiring.outputSlotIndices[0];
            const int sinSlot = slots[sinPIdx].wiring.outputSlotIndices[0];
            auto isPair = [](const NativeSlot& sl, int a, int b) {
              return (sl.wiring.inputSourceIndices[0] == a && sl.wiring.inputSourceIndices[1] == b) ||
                     (sl.wiring.inputSourceIndices[0] == b && sl.wiring.inputSourceIndices[1] == a);
            };
            int reMulIdx = -1, imMulIdx = -1;
            if (isPair(slots[mulAIdx], magSlot, cosSlot) && isPair(slots[mulBIdx], magSlot, sinSlot)) {
              reMulIdx = mulAIdx;
              imMulIdx = mulBIdx;
            } else if (isPair(slots[mulBIdx], magSlot, cosSlot) && isPair(slots[mulAIdx], magSlot, sinSlot)) {
              reMulIdx = mulBIdx;
              imMulIdx = mulAIdx;
            }
            if (reMulIdx >= 0 && imMulIdx >= 0 && magSlot >= 0 && magSlot < totalOutputSlots &&
                phaseSlot >= 0 && phaseSlot < totalOutputSlots && cosSlot >= 0 && cosSlot < totalOutputSlots &&
                sinSlot >= 0 && sinSlot < totalOutputSlots &&
                (*planSlotUseCountPtr)[static_cast<size_t>(magSlot)] == 2 &&
                (*planSlotUseCountPtr)[static_cast<size_t>(phaseSlot)] == 2 &&
                (*planSlotUseCountPtr)[static_cast<size_t>(cosSlot)] == 1 &&
                (*planSlotUseCountPtr)[static_cast<size_t>(sinSlot)] == 1) {
              const int reSlot = slots[reMulIdx].wiring.outputSlotIndices[0];
              const int imSlot = slots[imMulIdx].wiring.outputSlotIndices[0];
              NDArray* x0Arr = planSourceArray(slots[expIdx].wiring.inputSourceIndices[0], externalInputs,
                                               numExternalInputs, outputSlots, totalOutputSlots);
              NDArray* x1Arr = planSourceArray(slots[phaseSinIdx].wiring.inputSourceIndices[0], externalInputs,
                                               numExternalInputs, outputSlots, totalOutputSlots);
              NDArray* reArr = (reSlot >= 0 && reSlot < totalOutputSlots) ? outputSlots[reSlot] : nullptr;
              NDArray* imArr = (imSlot >= 0 && imSlot < totalOutputSlots) ? outputSlots[imSlot] : nullptr;
              if (x0Arr != nullptr && x1Arr != nullptr && reArr != nullptr && imArr != nullptr &&
                  x0Arr->dataType() == DataType::FLOAT32 && x1Arr->dataType() == DataType::FLOAT32 &&
                  reArr->dataType() == DataType::FLOAT32 && imArr->dataType() == DataType::FLOAT32 &&
                  x0Arr->isSameShape(reArr) && x1Arr->isSameShape(reArr) && imArr->isSameShape(reArr) &&
                  tritonCpuIsDenseC(reArr) && tritonCpuIsDenseC(imArr) &&
                  !x0Arr->hasPaddedBuffer() && !x1Arr->hasPaddedBuffer() && !reArr->hasPaddedBuffer() &&
                  !imArr->hasPaddedBuffer() && x0Arr->buffer() != nullptr && x1Arr->buffer() != nullptr &&
                  reArr->buffer() != nullptr && imArr->buffer() != nullptr && reArr->lengthOf() > 0 &&
                  reArr->dataBuffer() != imArr->dataBuffer() &&
                  reArr->dataBuffer() != x0Arr->dataBuffer() && reArr->dataBuffer() != x1Arr->dataBuffer() &&
                  imArr->dataBuffer() != x0Arr->dataBuffer() && imArr->dataBuffer() != x1Arr->dataBuffer()) {
                float* rePtr = static_cast<float*>(reArr->bufferWithOffset(0));
                float* imPtr = static_cast<float*>(imArr->bufferWithOffset(0));
                const float* x0Ptr = nullptr;
                const float* x1Ptr = nullptr;
                bool ok = true;
                if (tritonCpuIsDenseC(x0Arr)) {
                  x0Ptr = static_cast<const float*>(x0Arr->bufferWithOffset(0));
                } else if (x0Arr->rankOf() >= 0 && x0Arr->rankOf() <= SD_MAX_RANK) {
                  tritonCpuCopyStridedToDenseF32(x0Arr, rePtr);
                  x0Ptr = rePtr;
                } else { ok = false; }
                if (ok) {
                  if (tritonCpuIsDenseC(x1Arr)) {
                    x1Ptr = static_cast<const float*>(x1Arr->bufferWithOffset(0));
                  } else if (x1Arr->rankOf() >= 0 && x1Arr->rankOf() <= SD_MAX_RANK) {
                    tritonCpuCopyStridedToDenseF32(x1Arr, imPtr);
                    x1Ptr = imPtr;
                  } else { ok = false; }
                }
                if (ok) {
                  runFastIstftPolarF32(x0Ptr, x1Ptr, rePtr, imPtr, reArr->lengthOf());
                  recordFastStep("fused:fast_istft_polar");
                  matchedWave102 = true;
                }
              }
            }
          }
        }
        if (!matchedWave102) {
          // Wave 105 v2 CPU: 6-op Kokoro ISTFT polar [sin, cos, multiply, sin, sin, multiply]:
          // re = mag * cos(sin(x1)), im = mag * sin(sin(x1)) with pre-computed mag (e.g. from fast_exp2)
          int cosIdx6 = -1, mulA6 = -1, mulB6 = -1;
          int sinIdxs[3] = {-1, -1, -1};
          int nSin6 = 0;
          bool ok6 = true;
          for (int s = step.first; s <= step.last; ++s) {
            const std::string& nm = slots[s].ident.opName;
            if (slots[s].args.numTArgs != 0) { ok6 = false; break; }
            if (nm == "cos" && slots[s].wiring.numInputs == 1 && cosIdx6 < 0) cosIdx6 = s;
            else if (nm == "sin" && slots[s].wiring.numInputs == 1 && nSin6 < 3) sinIdxs[nSin6++] = s;
            else if (nm == "multiply" && slots[s].wiring.numInputs == 2) {
              if (mulA6 < 0) mulA6 = s;
              else if (mulB6 < 0) mulB6 = s;
              else { ok6 = false; break; }
            } else { ok6 = false; break; }
          }
          if (ok6 && cosIdx6 >= 0 && nSin6 == 3 && mulA6 >= 0 && mulB6 >= 0) {
            const int pSlotA = slots[cosIdx6].wiring.inputSourceIndices[0];
            int sinPhaseA = -1, sinPhaseB = -1, sinOuter = -1;
            for (int k = 0; k < 3; ++k) {
              if (slots[sinIdxs[k]].wiring.outputSlotIndices[0] == pSlotA) sinPhaseA = sinIdxs[k];
            }
            if (sinPhaseA >= 0) {
              const int x1SrcA = slots[sinPhaseA].wiring.inputSourceIndices[0];
              int rem[2] = {-1, -1};
              int nr = 0;
              for (int k = 0; k < 3; ++k) if (sinIdxs[k] != sinPhaseA) rem[nr++] = sinIdxs[k];
              if (nr == 2) {
                if (slots[rem[1]].wiring.inputSourceIndices[0] == slots[rem[0]].wiring.outputSlotIndices[0]) {
                  sinPhaseB = rem[0];
                  sinOuter = rem[1];
                } else if (slots[rem[0]].wiring.inputSourceIndices[0] == slots[rem[1]].wiring.outputSlotIndices[0]) {
                  sinPhaseB = rem[1];
                  sinOuter = rem[0];
                }
              }
              if (sinPhaseB >= 0 && sinOuter >= 0) {
                const int x1SrcB = slots[sinPhaseB].wiring.inputSourceIndices[0];
                const int pSlotB = slots[sinPhaseB].wiring.outputSlotIndices[0];
                const int cosSlot6 = slots[cosIdx6].wiring.outputSlotIndices[0];
                const int sinSlot6 = slots[sinOuter].wiring.outputSlotIndices[0];
                auto findPartner = [](const NativeSlot& sl, int known, int& partner) -> bool {
                  if (sl.wiring.inputSourceIndices[0] == known) { partner = sl.wiring.inputSourceIndices[1]; return true; }
                  if (sl.wiring.inputSourceIndices[1] == known) { partner = sl.wiring.inputSourceIndices[0]; return true; }
                  return false;
                };
                int reMul6 = -1, imMul6 = -1, magSrcA = -1, magSrcB = -1;
                if (findPartner(slots[mulA6], cosSlot6, magSrcA) && findPartner(slots[mulB6], sinSlot6, magSrcB)) {
                  reMul6 = mulA6; imMul6 = mulB6;
                } else if (findPartner(slots[mulB6], cosSlot6, magSrcA) && findPartner(slots[mulA6], sinSlot6, magSrcB)) {
                  reMul6 = mulB6; imMul6 = mulA6;
                }
                if (reMul6 >= 0 && imMul6 >= 0 &&
                    pSlotA >= 0 && pSlotA < totalOutputSlots && pSlotB >= 0 && pSlotB < totalOutputSlots &&
                    cosSlot6 >= 0 && cosSlot6 < totalOutputSlots && sinSlot6 >= 0 && sinSlot6 < totalOutputSlots &&
                    (*planSlotUseCountPtr)[static_cast<size_t>(pSlotA)] == 1 &&
                    (*planSlotUseCountPtr)[static_cast<size_t>(pSlotB)] == 1 &&
                    (*planSlotUseCountPtr)[static_cast<size_t>(cosSlot6)] == 1 &&
                    (*planSlotUseCountPtr)[static_cast<size_t>(sinSlot6)] == 1) {
                  const int reSlot6 = slots[reMul6].wiring.outputSlotIndices[0];
                  const int imSlot6 = slots[imMul6].wiring.outputSlotIndices[0];
                  NDArray* magArrA = planSourceArray(magSrcA, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
                  NDArray* magArrB = planSourceArray(magSrcB, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
                  NDArray* x1ArrA = planSourceArray(x1SrcA, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
                  NDArray* x1ArrB = planSourceArray(x1SrcB, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
                  NDArray* reArr = (reSlot6 >= 0 && reSlot6 < totalOutputSlots) ? outputSlots[reSlot6] : nullptr;
                  NDArray* imArr = (imSlot6 >= 0 && imSlot6 < totalOutputSlots) ? outputSlots[imSlot6] : nullptr;
                  if (magArrA != nullptr && magArrB != nullptr && x1ArrA != nullptr && x1ArrB != nullptr &&
                      reArr != nullptr && imArr != nullptr &&
                      magArrA->dataType() == DataType::FLOAT32 && magArrB->dataType() == DataType::FLOAT32 &&
                      x1ArrA->dataType() == DataType::FLOAT32 && x1ArrB->dataType() == DataType::FLOAT32 &&
                      reArr->dataType() == DataType::FLOAT32 && imArr->dataType() == DataType::FLOAT32 &&
                      magArrA->isSameShape(reArr) && magArrB->isSameShape(reArr) &&
                      x1ArrA->isSameShape(reArr) && x1ArrB->isSameShape(reArr) && imArr->isSameShape(reArr) &&
                      tritonCpuIsDenseC(magArrA) && tritonCpuIsDenseC(magArrB) &&
                      tritonCpuIsDenseC(x1ArrA) && tritonCpuIsDenseC(x1ArrB) &&
                      tritonCpuIsDenseC(reArr) && tritonCpuIsDenseC(imArr) &&
                      !magArrA->hasPaddedBuffer() && !magArrB->hasPaddedBuffer() &&
                      !x1ArrA->hasPaddedBuffer() && !x1ArrB->hasPaddedBuffer() &&
                      !reArr->hasPaddedBuffer() && !imArr->hasPaddedBuffer() &&
                      magArrA->buffer() != nullptr && magArrB->buffer() != nullptr &&
                      x1ArrA->buffer() != nullptr && x1ArrB->buffer() != nullptr &&
                      reArr->buffer() != nullptr && imArr->buffer() != nullptr && reArr->lengthOf() > 0 &&
                      reArr->dataBuffer() != imArr->dataBuffer() &&
                      reArr->dataBuffer() != magArrA->dataBuffer() && reArr->dataBuffer() != magArrB->dataBuffer() &&
                      reArr->dataBuffer() != x1ArrA->dataBuffer() && reArr->dataBuffer() != x1ArrB->dataBuffer() &&
                      imArr->dataBuffer() != magArrA->dataBuffer() && imArr->dataBuffer() != magArrB->dataBuffer() &&
                      imArr->dataBuffer() != x1ArrA->dataBuffer() && imArr->dataBuffer() != x1ArrB->dataBuffer()) {
                    runFastIstftSin6F32(static_cast<const float*>(magArrA->bufferWithOffset(0)),
                                        static_cast<const float*>(magArrB->bufferWithOffset(0)),
                                        static_cast<const float*>(x1ArrA->bufferWithOffset(0)),
                                        static_cast<const float*>(x1ArrB->bufferWithOffset(0)),
                                        static_cast<float*>(reArr->bufferWithOffset(0)),
                                        static_cast<float*>(imArr->bufferWithOffset(0)), reArr->lengthOf());
                    recordFastStep("fused:fast_istft_polar");
                    matchedWave102 = true;
                  }
                }
              }
            }
          }
        }
      } else if (stepLen == 5 && allStepSlotsEligible()) {
        // Wave 105 CPU: 5-op STFT atan2 phase: div(im, re) -> atan -> add(atan, pi), sub(atan, pi), greater(im, 0)
        int divIdx = -1, atanIdx = -1, addIdx = -1, subIdx = -1, gtIdx = -1;
        bool shapeOk = true;
        for (int s = step.first; s <= step.last; ++s) {
          const std::string& nm = slots[s].ident.opName;
          if (slots[s].args.numTArgs != 0) { shapeOk = false; break; }
          if ((nm == "divide" || nm == "realdiv") && slots[s].wiring.numInputs == 2 && divIdx < 0) divIdx = s;
          else if (nm == "atan" && slots[s].wiring.numInputs == 1 && atanIdx < 0) atanIdx = s;
          else if (nm == "add" && slots[s].wiring.numInputs == 2 && addIdx < 0) addIdx = s;
          else if (nm == "subtract" && slots[s].wiring.numInputs == 2 && subIdx < 0) subIdx = s;
          else if (nm == "greater" && slots[s].wiring.numInputs == 2 && gtIdx < 0) gtIdx = s;
          else { shapeOk = false; break; }
        }
        if (shapeOk && divIdx >= 0 && atanIdx >= 0 && addIdx >= 0 && subIdx >= 0 && gtIdx >= 0) {
          const int divSlot = slots[divIdx].wiring.outputSlotIndices[0];
          const int atanSlot = slots[atanIdx].wiring.outputSlotIndices[0];
          const int addSlot = slots[addIdx].wiring.outputSlotIndices[0];
          const int subSlot = slots[subIdx].wiring.outputSlotIndices[0];
          const int gtSlot = slots[gtIdx].wiring.outputSlotIndices[0];
          const int imSrc = slots[divIdx].wiring.inputSourceIndices[0];
          const int reSrc = slots[divIdx].wiring.inputSourceIndices[1];
          auto readScalarF32Local = [&](int src, float& val) -> bool {
            NDArray* a = planSourceArray(src, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
            if (a == nullptr || a->dataType() != DataType::FLOAT32 || a->lengthOf() != 1 ||
                a->buffer() == nullptr || a->hasPaddedBuffer()) return false;
            val = static_cast<const float*>(a->bufferWithOffset(0))[0];
            return true;
          };
          float cAdd = 0.0f, cSub = 0.0f, cGt = 0.0f;
          bool addOk = false, subOk = false, subRight = true, gtOk = false;
          if (slots[atanIdx].wiring.inputSourceIndices[0] == divSlot && divSlot >= 0 && divSlot < totalOutputSlots &&
              (*planSlotUseCountPtr)[static_cast<size_t>(divSlot)] == 1 && atanSlot >= 0 && atanSlot < totalOutputSlots) {
            if (slots[addIdx].wiring.inputSourceIndices[0] == atanSlot &&
                readScalarF32Local(slots[addIdx].wiring.inputSourceIndices[1], cAdd)) {
              addOk = true;
            } else if (slots[addIdx].wiring.inputSourceIndices[1] == atanSlot &&
                       readScalarF32Local(slots[addIdx].wiring.inputSourceIndices[0], cAdd)) {
              addOk = true;
            }
            if (slots[subIdx].wiring.inputSourceIndices[0] == atanSlot &&
                readScalarF32Local(slots[subIdx].wiring.inputSourceIndices[1], cSub)) {
              subOk = true;
              subRight = true;
            } else if (slots[subIdx].wiring.inputSourceIndices[1] == atanSlot &&
                       readScalarF32Local(slots[subIdx].wiring.inputSourceIndices[0], cSub)) {
              subOk = true;
              subRight = false;
            }
            if (slots[gtIdx].wiring.inputSourceIndices[0] == imSrc &&
                readScalarF32Local(slots[gtIdx].wiring.inputSourceIndices[1], cGt)) {
              gtOk = true;
            }
          }
          if (addOk && subOk && gtOk && addSlot >= 0 && addSlot < totalOutputSlots &&
              subSlot >= 0 && subSlot < totalOutputSlots && gtSlot >= 0 && gtSlot < totalOutputSlots) {
            NDArray* imArr = planSourceArray(imSrc, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
            NDArray* reArr = planSourceArray(reSrc, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
            NDArray* atanArr = outputSlots[atanSlot];
            NDArray* addArr = outputSlots[addSlot];
            NDArray* subArr = outputSlots[subSlot];
            NDArray* gtArr = outputSlots[gtSlot];
            const bool atanLive = ((*planSlotUseCountPtr)[static_cast<size_t>(atanSlot)] > 2);
            const bool atanOk = !atanLive || (atanArr != nullptr && atanArr->dataType() == DataType::FLOAT32 &&
                                              tritonCpuIsDenseC(atanArr) && !atanArr->hasPaddedBuffer() &&
                                              atanArr->buffer() != nullptr && atanArr->isSameShape(addArr) &&
                                              atanArr->dataBuffer() != imArr->dataBuffer() &&
                                              atanArr->dataBuffer() != reArr->dataBuffer() &&
                                              atanArr->dataBuffer() != addArr->dataBuffer() &&
                                              atanArr->dataBuffer() != subArr->dataBuffer() &&
                                              atanArr->dataBuffer() != gtArr->dataBuffer());
            if (imArr != nullptr && reArr != nullptr && addArr != nullptr && subArr != nullptr && gtArr != nullptr &&
                imArr->dataType() == DataType::FLOAT32 && reArr->dataType() == DataType::FLOAT32 &&
                addArr->dataType() == DataType::FLOAT32 && subArr->dataType() == DataType::FLOAT32 &&
                gtArr->dataType() == DataType::BOOL && tritonCpuIsDenseC(imArr) && tritonCpuIsDenseC(reArr) &&
                tritonCpuIsDenseC(addArr) && tritonCpuIsDenseC(subArr) && tritonCpuIsDenseC(gtArr) &&
                !imArr->hasPaddedBuffer() && !reArr->hasPaddedBuffer() && !addArr->hasPaddedBuffer() &&
                !subArr->hasPaddedBuffer() && !gtArr->hasPaddedBuffer() &&
                imArr->buffer() != nullptr && reArr->buffer() != nullptr && addArr->buffer() != nullptr &&
                subArr->buffer() != nullptr && gtArr->buffer() != nullptr && addArr->lengthOf() > 0 &&
                imArr->isSameShape(addArr) && reArr->isSameShape(addArr) && subArr->isSameShape(addArr) &&
                gtArr->isSameShape(addArr) && atanOk &&
                addArr->dataBuffer() != subArr->dataBuffer() && addArr->dataBuffer() != gtArr->dataBuffer() &&
                subArr->dataBuffer() != gtArr->dataBuffer() &&
                addArr->dataBuffer() != imArr->dataBuffer() && addArr->dataBuffer() != reArr->dataBuffer() &&
                subArr->dataBuffer() != imArr->dataBuffer() && subArr->dataBuffer() != reArr->dataBuffer() &&
                gtArr->dataBuffer() != imArr->dataBuffer() && gtArr->dataBuffer() != reArr->dataBuffer()) {
              float* atanPtr = (atanLive && atanArr != nullptr) ? static_cast<float*>(atanArr->bufferWithOffset(0)) : nullptr;
              runFastStftAtan2PhaseF32(static_cast<const float*>(imArr->bufferWithOffset(0)),
                                       static_cast<const float*>(reArr->bufferWithOffset(0)), atanPtr,
                                       static_cast<float*>(addArr->bufferWithOffset(0)),
                                       static_cast<float*>(subArr->bufferWithOffset(0)),
                                       static_cast<uint8_t*>(gtArr->bufferWithOffset(0)), addArr->lengthOf(),
                                       cAdd, cSub, subRight, cGt);
              recordFastStep("fused:fast_stft_atan2_phase");
              matchedWave102 = true;
            }
          }
        }
      } else if (stepLen == 3 && allStepSlotsEligible()) {
        const NativeSlot& s0 = slots[step.first];
        const NativeSlot& s1 = slots[step.first + 1];
        const NativeSlot& s2 = slots[step.first + 2];
        const int o0 = s0.wiring.outputSlotIndices[0];
        const int o1 = s1.wiring.outputSlotIndices[0];
        const int o2 = s2.wiring.outputSlotIndices[0];
        NDArray* zArr = (o2 >= 0 && o2 < totalOutputSlots) ? outputSlots[o2] : nullptr;
        // Wave 105 CPU: 3-op bin + bin + (leakyrelu | relu) (e.g. Kokoro AdaIN/F0N scale*x + shift -> leakyrelu)
        if (zArr != nullptr && zArr->dataType() == DataType::FLOAT32 && tritonCpuIsDenseC(zArr) &&
            !zArr->hasPaddedBuffer() && zArr->buffer() != nullptr && zArr->lengthOf() > 0 &&
            s0.args.numTArgs == 0 && s1.args.numTArgs == 0 && s2.args.numTArgs <= 1 &&
            s0.wiring.numInputs == 2 && s1.wiring.numInputs == 2 && s2.wiring.numInputs == 1 &&
            (s2.ident.opName == "leakyrelu" || s2.ident.opName == "relu") &&
            o0 >= 0 && o0 < totalOutputSlots && o1 >= 0 && o1 < totalOutputSlots &&
            (*planSlotUseCountPtr)[static_cast<size_t>(o0)] == 1 && (*planSlotUseCountPtr)[static_cast<size_t>(o1)] == 1 &&
            s2.wiring.inputSourceIndices[0] == o1 &&
            (s1.wiring.inputSourceIndices[0] == o0 || s1.wiring.inputSourceIndices[1] == o0)) {
          FastBinOp op0 = FastBinOp::ADD, op1 = FastBinOp::ADD;
          if (parseFastBinOp(s0.ident.opName, op0) && parseFastBinOp(s1.ident.opName, op1)) {
            const float alpha = (s2.ident.opName == "relu")
                                    ? 0.0f
                                    : ((s2.args.numTArgs >= 1 && s2.args.tArgs != nullptr)
                                           ? static_cast<float>(s2.args.tArgs[0])
                                           : 0.01f);
            const bool cRight = (s1.wiring.inputSourceIndices[0] == o0);
            const int cSrc = cRight ? s1.wiring.inputSourceIndices[1] : s1.wiring.inputSourceIndices[0];
            NDArray* in0 = planSourceArray(s0.wiring.inputSourceIndices[0], externalInputs, numExternalInputs,
                                           outputSlots, totalOutputSlots);
            NDArray* in1 = planSourceArray(s0.wiring.inputSourceIndices[1], externalInputs, numExternalInputs,
                                           outputSlots, totalOutputSlots);
            NDArray* cArr = planSourceArray(cSrc, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
            if (in0 != nullptr && in1 != nullptr && cArr != nullptr &&
                in0->dataType() == DataType::FLOAT32 && in1->dataType() == DataType::FLOAT32 &&
                cArr->dataType() == DataType::FLOAT32 && tritonCpuIsDenseC(cArr) &&
                !in0->hasPaddedBuffer() && !in1->hasPaddedBuffer() && !cArr->hasPaddedBuffer() &&
                in0->buffer() != nullptr && in1->buffer() != nullptr && cArr->buffer() != nullptr) {
              NDArray* aArr = nullptr;
              NDArray* bArr = nullptr;
              bool bRight = true;
              if (in0->isSameShape(zArr) && tritonCpuIsDenseC(in1)) {
                aArr = in0;
                bArr = in1;
                bRight = true;
              } else if (in1->isSameShape(zArr) && tritonCpuIsDenseC(in0)) {
                aArr = in1;
                bArr = in0;
                bRight = false;
              }
              if (aArr != nullptr && bArr != nullptr) {
                FastBinMode bMode = FastBinMode::FLAT, cMode = FastBinMode::FLAT;
                LongType bMid = 1, bInner = zArr->lengthOf(), cMid = 1, cInner = zArr->lengthOf();
                const bool bOk = bArr->isSameShape(zArr) ||
                                 matchFastBroadcastSmallToFull(bArr, zArr, /*smallIsB=*/true, bMode, bMid, bInner);
                if (bArr->isSameShape(zArr)) bMode = FastBinMode::FLAT;
                const bool cOk = cArr->isSameShape(zArr) ||
                                 matchFastBroadcastSmallToFull(cArr, zArr, /*smallIsB=*/true, cMode, cMid, cInner);
                if (cArr->isSameShape(zArr)) cMode = FastBinMode::FLAT;
                const bool bNeedsRow = (bMode == FastBinMode::ROW_CONST_B || bMode == FastBinMode::LAST_AXIS_B);
                const bool cNeedsRow = (cMode == FastBinMode::ROW_CONST_B || cMode == FastBinMode::LAST_AXIS_B);
                const bool rowCompat = (!bNeedsRow || !cNeedsRow || bInner == cInner);
                if (bOk && cOk && rowCompat) {
                  const LongType inner = bNeedsRow ? bInner : (cNeedsRow ? cInner : zArr->lengthOf());
                  float* zPtr = static_cast<float*>(zArr->bufferWithOffset(0));
                  const float* aPtr = nullptr;
                  bool aOk = false;
                  const bool bcAliasOk =
                      (zArr->dataBuffer() != bArr->dataBuffer() ||
                       (bMode == FastBinMode::FLAT && zArr->bufferWithOffset(0) == bArr->bufferWithOffset(0))) &&
                      (zArr->dataBuffer() != cArr->dataBuffer() ||
                       (cMode == FastBinMode::FLAT && zArr->bufferWithOffset(0) == cArr->bufferWithOffset(0)));
                  if (tritonCpuIsDenseC(aArr) && bcAliasOk &&
                      (zArr->dataBuffer() != aArr->dataBuffer() ||
                       zArr->bufferWithOffset(0) == aArr->bufferWithOffset(0))) {
                    aPtr = static_cast<const float*>(aArr->bufferWithOffset(0));
                    aOk = true;
                  } else if (!tritonCpuIsDenseC(aArr) && zArr->dataBuffer() != aArr->dataBuffer() &&
                             zArr->dataBuffer() != bArr->dataBuffer() && zArr->dataBuffer() != cArr->dataBuffer() &&
                             aArr->rankOf() >= 0 && aArr->rankOf() <= SD_MAX_RANK) {
                    tritonCpuCopyStridedToDenseF32(aArr, zPtr);
                    aPtr = zPtr;
                    aOk = true;
                  }
                  if (aOk) {
                    runFastBinBinActF32(aPtr, static_cast<const float*>(bArr->bufferWithOffset(0)),
                                        static_cast<const float*>(cArr->bufferWithOffset(0)), zPtr, zArr->lengthOf(),
                                        op0, op1, bRight, cRight, bMode, bMid, cMode, cMid, inner, alpha);
                    recordFastStep("fused:fast_bin2_act");
                    matchedWave102 = true;
                  }
                }
              }
            }
          }
        }
        if (!matchedWave102 && zArr != nullptr && zArr->dataType() == DataType::FLOAT32 && tritonCpuIsDenseC(zArr) &&
            !zArr->hasPaddedBuffer() && zArr->buffer() != nullptr && zArr->lengthOf() > 0 &&
            s0.args.numTArgs == 0 && s1.args.numTArgs == 0 && s2.args.numTArgs == 0) {
          // 3-op STFT hypot: square(b) + a -> sqrt
          if (s0.ident.opName == "square" && s1.ident.opName == "add" && s2.ident.opName == "sqrt" &&
              s0.wiring.numInputs == 1 && s1.wiring.numInputs == 2 && s2.wiring.numInputs == 1 &&
              o0 >= 0 && o0 < totalOutputSlots && o1 >= 0 && o1 < totalOutputSlots &&
              (*planSlotUseCountPtr)[static_cast<size_t>(o0)] == 1 && (*planSlotUseCountPtr)[static_cast<size_t>(o1)] == 1 &&
              s2.wiring.inputSourceIndices[0] == o1 &&
              (s1.wiring.inputSourceIndices[0] == o0 || s1.wiring.inputSourceIndices[1] == o0)) {
            const int aSrc = (s1.wiring.inputSourceIndices[0] == o0) ? s1.wiring.inputSourceIndices[1]
                                                                     : s1.wiring.inputSourceIndices[0];
            NDArray* aArr = planSourceArray(aSrc, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
            NDArray* bArr = planSourceArray(s0.wiring.inputSourceIndices[0], externalInputs, numExternalInputs,
                                            outputSlots, totalOutputSlots);
            if (aArr != nullptr && bArr != nullptr && aArr->dataType() == DataType::FLOAT32 &&
                bArr->dataType() == DataType::FLOAT32 && aArr->isSameShape(zArr) && bArr->isSameShape(zArr) &&
                tritonCpuIsDenseC(aArr) && tritonCpuIsDenseC(bArr) && !aArr->hasPaddedBuffer() &&
                !bArr->hasPaddedBuffer() && aArr->buffer() != nullptr && bArr->buffer() != nullptr &&
                (zArr->dataBuffer() != aArr->dataBuffer() || zArr->bufferWithOffset(0) == aArr->bufferWithOffset(0)) &&
                (zArr->dataBuffer() != bArr->dataBuffer() || zArr->bufferWithOffset(0) == bArr->bufferWithOffset(0))) {
              runFastHypotSqF32(static_cast<const float*>(aArr->bufferWithOffset(0)),
                                static_cast<const float*>(bArr->bufferWithOffset(0)),
                                static_cast<float*>(zArr->bufferWithOffset(0)), zArr->lengthOf());
              recordFastStep("fused:fast_hypot_sq");
              matchedWave102 = true;
            }
          }
          // 3-op harmonic frac: mul|div(x, c) -> floor -> sub(v, floor(v))
          if (!matchedWave102 &&
              (s0.ident.opName == "multiply" || s0.ident.opName == "divide" || s0.ident.opName == "realdiv") &&
              s1.ident.opName == "floor" && s2.ident.opName == "subtract" &&
              s0.wiring.numInputs == 2 && s1.wiring.numInputs == 1 && s2.wiring.numInputs == 2 &&
              o0 >= 0 && o0 < totalOutputSlots && o1 >= 0 && o1 < totalOutputSlots &&
              (*planSlotUseCountPtr)[static_cast<size_t>(o0)] == 2 && (*planSlotUseCountPtr)[static_cast<size_t>(o1)] == 1 &&
              s1.wiring.inputSourceIndices[0] == o0 &&
              s2.wiring.inputSourceIndices[0] == o0 && s2.wiring.inputSourceIndices[1] == o1) {
            const bool isDiv = (s0.ident.opName != "multiply");
            NDArray* in0 = planSourceArray(s0.wiring.inputSourceIndices[0], externalInputs, numExternalInputs,
                                           outputSlots, totalOutputSlots);
            NDArray* in1 = planSourceArray(s0.wiring.inputSourceIndices[1], externalInputs, numExternalInputs,
                                           outputSlots, totalOutputSlots);
            if (in0 != nullptr && in1 != nullptr && in0->dataType() == DataType::FLOAT32 &&
                in1->dataType() == DataType::FLOAT32 && !in0->hasPaddedBuffer() && !in1->hasPaddedBuffer() &&
                in0->buffer() != nullptr && in1->buffer() != nullptr) {
              NDArray* xArr = nullptr;
              NDArray* cArr = nullptr;
              if (in0->isSameShape(zArr) && tritonCpuIsDenseC(in1)) {
                xArr = in0;
                cArr = in1;
              } else if (!isDiv && in1->isSameShape(zArr) && tritonCpuIsDenseC(in0)) {
                xArr = in1;
                cArr = in0;
              }
              if (xArr != nullptr && cArr != nullptr) {
                FastBinMode cMode = FastBinMode::FLAT;
                LongType mid = 1, inner = zArr->lengthOf();
                bool cOk = cArr->isSameShape(zArr) ||
                           matchFastBroadcastSmallToFull(cArr, zArr, /*smallIsB=*/true, cMode, mid, inner);
                if (cArr->isSameShape(zArr)) cMode = FastBinMode::FLAT;
                if (cOk) {
                  float* zPtr = static_cast<float*>(zArr->bufferWithOffset(0));
                  const float* xPtr = nullptr;
                  bool xOk = false;
                  const bool cAliasOk =
                      (zArr->dataBuffer() != cArr->dataBuffer() ||
                       (cMode == FastBinMode::FLAT && zArr->bufferWithOffset(0) == cArr->bufferWithOffset(0)));
                  if (tritonCpuIsDenseC(xArr) && cAliasOk &&
                      (zArr->dataBuffer() != xArr->dataBuffer() ||
                       zArr->bufferWithOffset(0) == xArr->bufferWithOffset(0))) {
                    xPtr = static_cast<const float*>(xArr->bufferWithOffset(0));
                    xOk = true;
                  } else if (!tritonCpuIsDenseC(xArr) && zArr->dataBuffer() != xArr->dataBuffer() &&
                             zArr->dataBuffer() != cArr->dataBuffer() && xArr->rankOf() >= 0 &&
                             xArr->rankOf() <= SD_MAX_RANK) {
                    tritonCpuCopyStridedToDenseF32(xArr, zPtr);
                    xPtr = zPtr;
                    xOk = true;
                  }
                  if (xOk) {
                    runFastMulFracF32(xPtr, static_cast<const float*>(cArr->bufferWithOffset(0)), zPtr,
                                      zArr->lengthOf(), isDiv, cMode, mid, inner);
                    recordFastStep("fused:fast_mul_frac");
                    matchedWave102 = true;
                  }
                }
              } else if (!isDiv && tritonCpuIsDenseC(in0) && tritonCpuIsDenseC(in1) &&
                         zArr->dataBuffer() != in0->dataBuffer() && zArr->dataBuffer() != in1->dataBuffer()) {
                // Outer-product broadcast: [..., M, 1] * [..., 1, N] -> [..., M, N] (e.g. Kokoro l_sin_gen harmonics)
                FastBinMode m0 = FastBinMode::FLAT, m1 = FastBinMode::FLAT;
                LongType mid0 = 1, inn0 = 1, mid1 = 1, inn1 = 1;
                if (matchFastBroadcastSmallToFull(in0, zArr, /*smallIsB=*/true, m0, mid0, inn0) &&
                    matchFastBroadcastSmallToFull(in1, zArr, /*smallIsB=*/true, m1, mid1, inn1)) {
                  const float* rowVec = nullptr;
                  const float* colVec = nullptr;
                  LongType rMid = 1, rInner = 1;
                  if (m0 == FastBinMode::ROW_CONST_B && m1 == FastBinMode::LAST_AXIS_B && inn0 == inn1) {
                    rowVec = static_cast<const float*>(in0->bufferWithOffset(0));
                    colVec = static_cast<const float*>(in1->bufferWithOffset(0));
                    rMid = mid0;
                    rInner = inn0;
                  } else if (m1 == FastBinMode::ROW_CONST_B && m0 == FastBinMode::LAST_AXIS_B && inn0 == inn1) {
                    rowVec = static_cast<const float*>(in1->bufferWithOffset(0));
                    colVec = static_cast<const float*>(in0->bufferWithOffset(0));
                    rMid = mid1;
                    rInner = inn1;
                  }
                  if (rowVec != nullptr && colVec != nullptr && rInner > 0) {
                    float* zPtr = static_cast<float*>(zArr->bufferWithOffset(0));
                    const LongType zLen = zArr->lengthOf();
                    const LongType numRows = zLen / rInner;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
                    static const bool useAvx2OuterFrac = __builtin_cpu_supports("avx2");
#endif
                    runFastRowsParallel(numRows, zLen, 8192, 8192, [&](LongType r0, LongType r1) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
                      if (useAvx2OuterFrac) {
                        if (rInner == 9) {
                          fastMulFracOuter9Avx2(rowVec, colVec, zPtr, r0, r1, rMid);
                          return;
                        }
                        for (LongType r = r0; r < r1; ++r) {
                          fastMulFracScalarAvx2(colVec, rowVec[r % rMid], zPtr + r * rInner, rInner, false);
                        }
                        return;
                      }
#elif defined(__aarch64__)
                      if (rInner == 9) {
                        fastMulFracOuter9Neon(rowVec, colVec, zPtr, r0, r1, rMid);
                        return;
                      }
                      for (LongType r = r0; r < r1; ++r) {
                        fastMulFracScalarNeon(colVec, rowVec[r % rMid], zPtr + r * rInner, rInner, false);
                      }
                      return;
#endif
                      for (LongType r = r0; r < r1; ++r) {
                        const float rv = rowVec[r % rMid];
                        float* zp = zPtr + r * rInner;
                        for (LongType j = 0; j < rInner; ++j) {
                          const float v = rv * colVec[j];
                          zp[j] = v - std::floor(v);
                        }
                      }
                    });
                    recordFastStep("fused:fast_mul_frac");
                    matchedWave102 = true;
                  }
                }
              }
            }
          }
        }
      } else if (stepLen == 2 && allStepSlotsEligible()) {
        const NativeSlot& s0 = slots[step.first];
        const NativeSlot& s1 = slots[step.first + 1];
        const int o0 = s0.wiring.outputSlotIndices[0];
        const int o1 = s1.wiring.outputSlotIndices[0];
        NDArray* zArr = (o1 >= 0 && o1 < totalOutputSlots) ? outputSlots[o1] : nullptr;
        if (zArr != nullptr && zArr->dataType() == DataType::FLOAT32 && tritonCpuIsDenseC(zArr) &&
            !zArr->hasPaddedBuffer() && zArr->buffer() != nullptr && zArr->lengthOf() > 0) {
          // 2-op exp+exp (independent or chained)
#if NOT_EXCLUDED(OP_fused_elementwise_chain)
          if (s0.ident.opName == "exp" && s1.ident.opName == "exp" &&
              s0.wiring.numInputs == 1 && s1.wiring.numInputs == 1 &&
              s0.args.numTArgs == 0 && s1.args.numTArgs == 0 &&
              o0 >= 0 && o0 < totalOutputSlots) {
            NDArray* z0Arr = outputSlots[o0];
            NDArray* x0Arr = planSourceArray(s0.wiring.inputSourceIndices[0], externalInputs, numExternalInputs,
                                             outputSlots, totalOutputSlots);
            NDArray* x1Arr = planSourceArray(s1.wiring.inputSourceIndices[0], externalInputs, numExternalInputs,
                                             outputSlots, totalOutputSlots);
            if (z0Arr != nullptr && x0Arr != nullptr && x1Arr != nullptr &&
                z0Arr->dataType() == DataType::FLOAT32 && x0Arr->dataType() == DataType::FLOAT32 &&
                x1Arr->dataType() == DataType::FLOAT32 && tritonCpuIsDenseC(z0Arr) &&
                !z0Arr->hasPaddedBuffer() && !x0Arr->hasPaddedBuffer() && !x1Arr->hasPaddedBuffer() &&
                z0Arr->buffer() != nullptr && x0Arr->buffer() != nullptr && x1Arr->buffer() != nullptr &&
                x0Arr->isSameShape(z0Arr) && x1Arr->isSameShape(zArr) && z0Arr->lengthOf() > 0) {
              const bool chained = (s1.wiring.inputSourceIndices[0] == o0);
              const bool z0Ok = (tritonCpuIsDenseC(x0Arr) &&
                                 (z0Arr->dataBuffer() != x0Arr->dataBuffer() ||
                                  z0Arr->bufferWithOffset(0) == x0Arr->bufferWithOffset(0))) ||
                                (!tritonCpuIsDenseC(x0Arr) && z0Arr->dataBuffer() != x0Arr->dataBuffer() &&
                                 x0Arr->rankOf() >= 0 && x0Arr->rankOf() <= SD_MAX_RANK);
              const bool z1Ok = (tritonCpuIsDenseC(x1Arr) &&
                                 (zArr->dataBuffer() != x1Arr->dataBuffer() ||
                                  zArr->bufferWithOffset(0) == x1Arr->bufferWithOffset(0))) ||
                                (!tritonCpuIsDenseC(x1Arr) && zArr->dataBuffer() != x1Arr->dataBuffer() &&
                                 x1Arr->rankOf() >= 0 && x1Arr->rankOf() <= SD_MAX_RANK);
              const bool crossOk = chained || (z0Arr->dataBuffer() != x1Arr->dataBuffer());
              if (z0Ok && z1Ok && crossOk) {
                float* z0Ptr = static_cast<float*>(z0Arr->bufferWithOffset(0));
                const float* x0Ptr = tritonCpuIsDenseC(x0Arr)
                                         ? static_cast<const float*>(x0Arr->bufferWithOffset(0))
                                         : (tritonCpuCopyStridedToDenseF32(x0Arr, z0Ptr), z0Ptr);
                sd::ops::helpers::fusedUnaryExpF32(x0Ptr, z0Ptr, z0Arr->lengthOf());
                float* z1Ptr = static_cast<float*>(zArr->bufferWithOffset(0));
                const float* x1Ptr = tritonCpuIsDenseC(x1Arr)
                                         ? static_cast<const float*>(x1Arr->bufferWithOffset(0))
                                         : (tritonCpuCopyStridedToDenseF32(x1Arr, z1Ptr), z1Ptr);
                sd::ops::helpers::fusedUnaryExpF32(x1Ptr, z1Ptr, zArr->lengthOf());
                recordFastStep("fused:fast_exp2");
                matchedWave102 = true;
              }
            }
          }
#endif
          // 2-op unary -> binary: sin*m, softplus+c, relu/leakyrelu*mask
          if (!matchedWave102 && s0.wiring.numInputs == 1 && s1.wiring.numInputs == 2 &&
              o0 >= 0 && o0 < totalOutputSlots && (*planSlotUseCountPtr)[static_cast<size_t>(o0)] == 1 &&
              s1.args.numTArgs == 0 &&
              (s1.wiring.inputSourceIndices[0] == o0 || s1.wiring.inputSourceIndices[1] == o0)) {
            const bool isSinMul =
                (s0.ident.opName == "sin" && s0.args.numTArgs == 0 && s1.ident.opName == "multiply");
            const bool isSoftplusAdd =
                (s0.ident.opName == "softplus" && s0.args.numTArgs == 0 && s1.ident.opName == "add");
            const bool isRelu0 =
                (s0.ident.opName == "relu" &&
                 (s0.args.numTArgs == 0 ||
                  (s0.args.numTArgs == 1 && s0.args.tArgs != nullptr && s0.args.tArgs[0] == 0.0)));
            const bool isLeaky0 =
                (s0.ident.opName == "leakyrelu" &&
                 (s0.args.numTArgs == 0 || (s0.args.numTArgs == 1 && s0.args.tArgs != nullptr)));
            const bool isReluMul = (isRelu0 || isLeaky0) && s1.ident.opName == "multiply";
            if (isSinMul || isSoftplusAdd || isReluMul) {
              const int otherSrc = (s1.wiring.inputSourceIndices[0] == o0) ? s1.wiring.inputSourceIndices[1]
                                                                           : s1.wiring.inputSourceIndices[0];
              NDArray* xArr = planSourceArray(s0.wiring.inputSourceIndices[0], externalInputs, numExternalInputs,
                                              outputSlots, totalOutputSlots);
              NDArray* mArr = planSourceArray(otherSrc, externalInputs, numExternalInputs, outputSlots,
                                              totalOutputSlots);
              if (xArr != nullptr && mArr != nullptr && xArr->dataType() == DataType::FLOAT32 &&
                  mArr->dataType() == DataType::FLOAT32 && xArr->isSameShape(zArr) && tritonCpuIsDenseC(mArr) &&
                  !xArr->hasPaddedBuffer() && !mArr->hasPaddedBuffer() &&
                  xArr->buffer() != nullptr && mArr->buffer() != nullptr) {
                FastBinMode mMode = FastBinMode::FLAT;
                LongType mid = 1, inner = zArr->lengthOf();
                const bool mOk = mArr->isSameShape(zArr) ||
                                 matchFastBroadcastSmallToFull(mArr, zArr, /*smallIsB=*/true, mMode, mid, inner);
                if (mArr->isSameShape(zArr)) mMode = FastBinMode::FLAT;
                if (mOk) {
                  float* zPtr = static_cast<float*>(zArr->bufferWithOffset(0));
                  const float* xPtr = nullptr;
                  bool xOk = false;
                  const bool mAliasOk =
                      (zArr->dataBuffer() != mArr->dataBuffer() ||
                       (mMode == FastBinMode::FLAT && zArr->bufferWithOffset(0) == mArr->bufferWithOffset(0)));
                  if (tritonCpuIsDenseC(xArr) && mAliasOk &&
                      (zArr->dataBuffer() != xArr->dataBuffer() ||
                       zArr->bufferWithOffset(0) == xArr->bufferWithOffset(0))) {
                    xPtr = static_cast<const float*>(xArr->bufferWithOffset(0));
                    xOk = true;
                  } else if (!tritonCpuIsDenseC(xArr) && zArr->dataBuffer() != xArr->dataBuffer() &&
                             zArr->dataBuffer() != mArr->dataBuffer() && xArr->rankOf() >= 0 &&
                             xArr->rankOf() <= SD_MAX_RANK) {
                    tritonCpuCopyStridedToDenseF32(xArr, zPtr);
                    xPtr = zPtr;
                    xOk = true;
                  }
                  if (xOk) {
                    const float* mPtr = static_cast<const float*>(mArr->bufferWithOffset(0));
                    if (isSinMul) {
                      runFastSinMulF32(xPtr, mPtr, zPtr, zArr->lengthOf(), mMode, mid, inner);
                      recordFastStep("fused:fast_sin_mul");
                    } else if (isSoftplusAdd) {
                      runFastSoftplusF32(xPtr, mPtr, zPtr, zArr->lengthOf(), /*hasAdd=*/true, mMode, mid, inner);
                      recordFastStep("fused:fast_softplus_add");
                    } else {
                      float alpha = 0.01f;
                      if (!isRelu0 && s0.args.numTArgs >= 1 && s0.args.tArgs != nullptr) {
                        alpha = static_cast<float>(s0.args.tArgs[0]);
                      }
                      runFastReluMulF32(xPtr, mPtr, zPtr, zArr->lengthOf(), isRelu0, alpha, mMode, mid, inner);
                      recordFastStep("fused:fast_relu_mul");
                    }
                    matchedWave102 = true;
                  }
                }
              }
            }
          }
          // 2-op general FP32 binary + binary (FMA mul+add/mul+sub, add+mul, sub+mul, sub+div, mul+mul, add+add)
          FastBinOp op0 = FastBinOp::ADD, op1 = FastBinOp::ADD;
          if (!matchedWave102 && s0.wiring.numInputs == 2 && s1.wiring.numInputs == 2 &&
              s0.args.numTArgs == 0 && s1.args.numTArgs == 0 &&
              o0 >= 0 && o0 < totalOutputSlots && (*planSlotUseCountPtr)[static_cast<size_t>(o0)] == 1 &&
              parseFastBinOp(s0.ident.opName, op0) && parseFastBinOp(s1.ident.opName, op1) &&
              (s1.wiring.inputSourceIndices[0] == o0 || s1.wiring.inputSourceIndices[1] == o0)) {
            const bool cRight = (s1.wiring.inputSourceIndices[0] == o0);
            const int cSrc = cRight ? s1.wiring.inputSourceIndices[1] : s1.wiring.inputSourceIndices[0];
            NDArray* in0 = planSourceArray(s0.wiring.inputSourceIndices[0], externalInputs, numExternalInputs,
                                           outputSlots, totalOutputSlots);
            NDArray* in1 = planSourceArray(s0.wiring.inputSourceIndices[1], externalInputs, numExternalInputs,
                                           outputSlots, totalOutputSlots);
            NDArray* cArr = planSourceArray(cSrc, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
            if (in0 != nullptr && in1 != nullptr && cArr != nullptr &&
                in0->dataType() == DataType::FLOAT32 && in1->dataType() == DataType::FLOAT32 &&
                cArr->dataType() == DataType::FLOAT32 &&
                (tritonCpuIsDenseC(cArr) || cArr->isSameShape(zArr)) &&
                !in0->hasPaddedBuffer() && !in1->hasPaddedBuffer() && !cArr->hasPaddedBuffer() &&
                in0->buffer() != nullptr && in1->buffer() != nullptr && cArr->buffer() != nullptr) {
              NDArray* aArr = nullptr;
              NDArray* bArr = nullptr;
              bool bRight = true;
              if (in0->isSameShape(zArr) && tritonCpuIsDenseC(in1)) {
                aArr = in0;
                bArr = in1;
                bRight = true;
              } else if (in1->isSameShape(zArr) && tritonCpuIsDenseC(in0)) {
                aArr = in1;
                bArr = in0;
                bRight = false;
              }
              if (aArr != nullptr && bArr != nullptr) {
                FastBinMode bMode = FastBinMode::FLAT, cMode = FastBinMode::FLAT;
                LongType bMid = 1, bInner = zArr->lengthOf(), cMid = 1, cInner = zArr->lengthOf();
                const bool bOk = bArr->isSameShape(zArr) ||
                                 matchFastBroadcastSmallToFull(bArr, zArr, /*smallIsB=*/true, bMode, bMid, bInner);
                if (bArr->isSameShape(zArr)) bMode = FastBinMode::FLAT;
                const bool cOk = cArr->isSameShape(zArr) ||
                                 matchFastBroadcastSmallToFull(cArr, zArr, /*smallIsB=*/true, cMode, cMid, cInner);
                if (cArr->isSameShape(zArr)) cMode = FastBinMode::FLAT;
                const bool bNeedsRow = (bMode == FastBinMode::ROW_CONST_B || bMode == FastBinMode::LAST_AXIS_B);
                const bool cNeedsRow = (cMode == FastBinMode::ROW_CONST_B || cMode == FastBinMode::LAST_AXIS_B);
                const bool rowCompat = (!bNeedsRow || !cNeedsRow || bInner == cInner);
                if (bOk && cOk && rowCompat) {
                  const LongType inner = bNeedsRow ? bInner : (cNeedsRow ? cInner : zArr->lengthOf());
                  float* zPtr = static_cast<float*>(zArr->bufferWithOffset(0));
                  const float* aPtr = nullptr;
                  const float* cPtr = nullptr;
                  bool acOk = false;
                  const bool aDense = tritonCpuIsDenseC(aArr);
                  const bool cDense = tritonCpuIsDenseC(cArr);
                  const bool bcAliasOk =
                      (zArr->dataBuffer() != bArr->dataBuffer() ||
                       (bMode == FastBinMode::FLAT && zArr->bufferWithOffset(0) == bArr->bufferWithOffset(0))) &&
                      (zArr->dataBuffer() != cArr->dataBuffer() ||
                       (cMode == FastBinMode::FLAT && zArr->bufferWithOffset(0) == cArr->bufferWithOffset(0)));
                  if (aDense && cDense && bcAliasOk &&
                      (zArr->dataBuffer() != aArr->dataBuffer() ||
                       zArr->bufferWithOffset(0) == aArr->bufferWithOffset(0))) {
                    aPtr = static_cast<const float*>(aArr->bufferWithOffset(0));
                    cPtr = static_cast<const float*>(cArr->bufferWithOffset(0));
                    acOk = true;
                  } else if (!aDense && cDense && zArr->dataBuffer() != aArr->dataBuffer() &&
                             zArr->dataBuffer() != bArr->dataBuffer() && zArr->dataBuffer() != cArr->dataBuffer() &&
                             aArr->rankOf() >= 0 && aArr->rankOf() <= SD_MAX_RANK) {
                    tritonCpuCopyStridedToDenseF32(aArr, zPtr);
                    aPtr = zPtr;
                    cPtr = static_cast<const float*>(cArr->bufferWithOffset(0));
                    acOk = true;
                  } else if (aDense && !cDense && cMode == FastBinMode::FLAT &&
                             zArr->dataBuffer() != aArr->dataBuffer() && zArr->dataBuffer() != bArr->dataBuffer() &&
                             zArr->dataBuffer() != cArr->dataBuffer() &&
                             cArr->rankOf() >= 0 && cArr->rankOf() <= SD_MAX_RANK) {
                    // Wave 111 CPU: strided same-shape cArr (e.g. permuted residual in Piper multiply+add(2))
                    tritonCpuCopyStridedToDenseF32(cArr, zPtr);
                    aPtr = static_cast<const float*>(aArr->bufferWithOffset(0));
                    cPtr = zPtr;
                    acOk = true;
                  }
                  if (acOk) {
                    runFastBinBinF32(aPtr, static_cast<const float*>(bArr->bufferWithOffset(0)), cPtr, zPtr,
                                     zArr->lengthOf(), op0, op1, bRight, cRight, bMode, bMid, cMode, cMid, inner);
                    recordFastStep("fused:fast_bin2");
                    matchedWave102 = true;
                  }
                }
              }
            }
          }
          // Wave 105 v2 / Wave 111 CPU: 2-op FP32 binary + binary when o0 is either small (o0Len*4 <= zLen)
          // or has multiple downstream consumers (useCount(o0) > 1, e.g. Piper add+multiply(2) / multiply+add(2)).
          if (!matchedWave102 && s0.wiring.numInputs == 2 && s1.wiring.numInputs == 2 &&
              s0.args.numTArgs == 0 && s1.args.numTArgs == 0 && o0 >= 0 && o0 < totalOutputSlots &&
              parseFastBinOp(s0.ident.opName, op0) && parseFastBinOp(s1.ident.opName, op1) &&
              (s1.wiring.inputSourceIndices[0] == o0 || s1.wiring.inputSourceIndices[1] == o0)) {
            NDArray* o0Arr = outputSlots[o0];
            if (o0Arr != nullptr && o0Arr->lengthOf() > 0 &&
                (o0Arr->lengthOf() * 4 <= zArr->lengthOf() ||
                 (*planSlotUseCountPtr)[static_cast<size_t>(o0)] > 1)) {
              const bool cRight = (s1.wiring.inputSourceIndices[0] == o0);
              const int cSrc = cRight ? s1.wiring.inputSourceIndices[1] : s1.wiring.inputSourceIndices[0];
              NDArray* in0 = planSourceArray(s0.wiring.inputSourceIndices[0], externalInputs, numExternalInputs,
                                             outputSlots, totalOutputSlots);
              NDArray* in1 = planSourceArray(s0.wiring.inputSourceIndices[1], externalInputs, numExternalInputs,
                                             outputSlots, totalOutputSlots);
              NDArray* cArr = planSourceArray(cSrc, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
              if (in0 != nullptr && in1 != nullptr && cArr != nullptr &&
                  o0Arr->dataType() == DataType::FLOAT32 && in0->dataType() == DataType::FLOAT32 &&
                  in1->dataType() == DataType::FLOAT32 && cArr->dataType() == DataType::FLOAT32 &&
                  tritonCpuIsDenseC(o0Arr) && tritonCpuIsDenseC(cArr) &&
                  !o0Arr->hasPaddedBuffer() && !in0->hasPaddedBuffer() && !in1->hasPaddedBuffer() &&
                  !cArr->hasPaddedBuffer() && o0Arr->buffer() != nullptr && in0->buffer() != nullptr &&
                  in1->buffer() != nullptr && cArr->buffer() != nullptr &&
                  o0Arr->dataBuffer() != zArr->dataBuffer() && o0Arr->dataBuffer() != cArr->dataBuffer() &&
                  o0Arr->dataBuffer() != in0->dataBuffer() && o0Arr->dataBuffer() != in1->dataBuffer() &&
                  zArr->dataBuffer() != in0->dataBuffer() && zArr->dataBuffer() != in1->dataBuffer()) {
                auto matchBinMode = [](NDArray* lhs, NDArray* rhs, NDArray* dst, FastBinMode& m,
                                       LongType& mid, LongType& inn) -> bool {
                  const bool lFull = lhs->isSameShape(dst);
                  const bool rFull = rhs->isSameShape(dst);
                  if (lFull && rFull) { m = FastBinMode::FLAT; mid = 1; inn = dst->lengthOf(); return true; }
                  if (lFull) return matchFastBroadcastSmallToFull(rhs, dst, /*smallIsB=*/true, m, mid, inn);
                  if (rFull) return matchFastBroadcastSmallToFull(lhs, dst, /*smallIsB=*/false, m, mid, inn);
                  return false;
                };
                FastBinMode m0 = FastBinMode::FLAT, m1 = FastBinMode::FLAT;
                LongType mid0 = 1, inn0 = o0Arr->lengthOf(), mid1 = 1, inn1 = zArr->lengthOf();
                NDArray* s1Lhs = cRight ? o0Arr : cArr;
                NDArray* s1Rhs = cRight ? cArr : o0Arr;
                const bool in0Dense = tritonCpuIsDenseC(in0);
                const bool in1Dense = tritonCpuIsDenseC(in1);
                const bool s1Ok =
                    matchBinMode(s1Lhs, s1Rhs, zArr, m1, mid1, inn1) &&
                    (zArr->dataBuffer() != cArr->dataBuffer() ||
                     (cArr->isSameShape(zArr) && zArr->bufferWithOffset(0) == cArr->bufferWithOffset(0)));
                if (s1Ok) {
                  float* o0Ptr = static_cast<float*>(o0Arr->bufferWithOffset(0));
                  bool s0Ran = false;
                  if (in0Dense && in1Dense && matchBinMode(in0, in1, o0Arr, m0, mid0, inn0)) {
                    runFastBinaryElemOpF32(static_cast<const float*>(in0->bufferWithOffset(0)),
                                           static_cast<const float*>(in1->bufferWithOffset(0)),
                                           o0Ptr, o0Arr->lengthOf(), op0, m0, mid0, inn0);
                    s0Ran = true;
                  } else if (!in0Dense && !in1Dense && in0->isSameShape(o0Arr) && in1->isSameShape(o0Arr) &&
                             in0->rankOf() >= 1 && in0->rankOf() <= SD_MAX_RANK &&
                             in1->rankOf() == in0->rankOf()) {
                    runFastBinaryBothStridedF32(in0, in1, o0Ptr, op0);
                    s0Ran = true;
                  } else if (!in0Dense && in1Dense && in0->isSameShape(o0Arr) &&
                             in0->rankOf() >= 0 && in0->rankOf() <= SD_MAX_RANK &&
                             matchBinMode(o0Arr, in1, o0Arr, m0, mid0, inn0)) {
                    tritonCpuCopyStridedToDenseF32(in0, o0Ptr);
                    runFastBinaryElemOpF32(o0Ptr, static_cast<const float*>(in1->bufferWithOffset(0)),
                                           o0Ptr, o0Arr->lengthOf(), op0, m0, mid0, inn0);
                    s0Ran = true;
                  } else if (in0Dense && !in1Dense && in1->isSameShape(o0Arr) &&
                             in1->rankOf() >= 0 && in1->rankOf() <= SD_MAX_RANK &&
                             matchBinMode(in0, o0Arr, o0Arr, m0, mid0, inn0)) {
                    tritonCpuCopyStridedToDenseF32(in1, o0Ptr);
                    runFastBinaryElemOpF32(static_cast<const float*>(in0->bufferWithOffset(0)), o0Ptr,
                                           o0Ptr, o0Arr->lengthOf(), op0, m0, mid0, inn0);
                    s0Ran = true;
                  }
                  if (s0Ran) {
                    runFastBinaryElemOpF32(static_cast<const float*>(s1Lhs->bufferWithOffset(0)),
                                           static_cast<const float*>(s1Rhs->bufferWithOffset(0)),
                                           static_cast<float*>(zArr->bufferWithOffset(0)), zArr->lengthOf(),
                                           op1, m1, mid1, inn1);
                    recordFastStep("fused:fast_bin2");
                    matchedWave102 = true;
                  }
                }
              }
            }
          }
          // Wave 105 CPU: 2-op FP32 binary + neg (e.g. Piper multiply+neg(2))
          if (!matchedWave102 && s0.wiring.numInputs == 2 && s1.wiring.numInputs == 1 &&
              s0.args.numTArgs == 0 && s1.args.numTArgs == 0 && s1.ident.opName == "neg" &&
              o0 >= 0 && o0 < totalOutputSlots && (*planSlotUseCountPtr)[static_cast<size_t>(o0)] == 1 &&
              s1.wiring.inputSourceIndices[0] == o0 && parseFastBinOp(s0.ident.opName, op0)) {
            NDArray* in0 = planSourceArray(s0.wiring.inputSourceIndices[0], externalInputs, numExternalInputs,
                                           outputSlots, totalOutputSlots);
            NDArray* in1 = planSourceArray(s0.wiring.inputSourceIndices[1], externalInputs, numExternalInputs,
                                           outputSlots, totalOutputSlots);
            if (in0 != nullptr && in1 != nullptr && in0->dataType() == DataType::FLOAT32 &&
                in1->dataType() == DataType::FLOAT32 && tritonCpuIsDenseC(in0) && tritonCpuIsDenseC(in1) &&
                !in0->hasPaddedBuffer() && !in1->hasPaddedBuffer() && in0->buffer() != nullptr &&
                in1->buffer() != nullptr) {
              NDArray* aArr = nullptr;
              NDArray* bArr = nullptr;
              bool bRight = true;
              if (in0->isSameShape(zArr)) { aArr = in0; bArr = in1; bRight = true; }
              else if (in1->isSameShape(zArr)) { aArr = in1; bArr = in0; bRight = false; }
              if (aArr != nullptr && bArr != nullptr) {
                FastBinMode bMode = FastBinMode::FLAT;
                LongType bMid = 1, bInner = zArr->lengthOf();
                const bool bOk = bArr->isSameShape(zArr) ||
                                 matchFastBroadcastSmallToFull(bArr, zArr, /*smallIsB=*/true, bMode, bMid, bInner);
                if (bArr->isSameShape(zArr)) bMode = FastBinMode::FLAT;
                if (bOk &&
                    (zArr->dataBuffer() != aArr->dataBuffer() || zArr->bufferWithOffset(0) == aArr->bufferWithOffset(0)) &&
                    (zArr->dataBuffer() != bArr->dataBuffer() ||
                     (bMode == FastBinMode::FLAT && zArr->bufferWithOffset(0) == bArr->bufferWithOffset(0)))) {
                  const float negOne = -1.0f;
                  runFastBinBinF32(static_cast<const float*>(aArr->bufferWithOffset(0)),
                                   static_cast<const float*>(bArr->bufferWithOffset(0)), &negOne,
                                   static_cast<float*>(zArr->bufferWithOffset(0)), zArr->lengthOf(), op0, FastBinOp::MUL,
                                   bRight, /*cRight=*/true, bMode, bMid, FastBinMode::SCALAR_B, 1, bInner);
                  recordFastStep("fused:fast_bin_neg");
                  matchedWave102 = true;
                }
              }
            }
          }
        }
        // Wave 105 v4 CPU: 2-op INT64/INT32 floordiv + floormod (parallel OR chained unravel_index:
        // e.g. Piper 21 calls [256,1] // [1,2] -> [256,2]; % [1,2] -> [256,2]!)
        if (!matchedWave102 && o0 >= 0 && o0 < totalOutputSlots && o1 >= 0 && o1 < totalOutputSlots &&
            s0.args.numTArgs == 0 && s1.args.numTArgs == 0 && s0.wiring.numInputs == 2 && s1.wiring.numInputs == 2 &&
            ((s0.ident.opName == "floordiv" && s1.ident.opName == "floormod") ||
             (s0.ident.opName == "floormod" && s1.ident.opName == "floordiv"))) {
          const bool s0IsDiv = (s0.ident.opName == "floordiv");
          const bool chained0to1 = (s1.wiring.inputSourceIndices[0] == o0);
          const bool parallelPair = (!chained0to1 && s0.wiring.inputSourceIndices[0] == s1.wiring.inputSourceIndices[0]);
          if (chained0to1 || parallelPair) {
            NDArray* out0Arr = outputSlots[o0];
            NDArray* out1Arr = outputSlots[o1];
            NDArray* a0 = planSourceArray(s0.wiring.inputSourceIndices[0], externalInputs, numExternalInputs,
                                          outputSlots, totalOutputSlots);
            NDArray* b0 = planSourceArray(s0.wiring.inputSourceIndices[1], externalInputs, numExternalInputs,
                                          outputSlots, totalOutputSlots);
            NDArray* b1 = planSourceArray(s1.wiring.inputSourceIndices[1], externalInputs, numExternalInputs,
                                          outputSlots, totalOutputSlots);
            if (out0Arr != nullptr && out1Arr != nullptr && a0 != nullptr && b0 != nullptr && b1 != nullptr &&
                (out0Arr->dataType() == DataType::INT64 || out0Arr->dataType() == DataType::INT32) &&
                out1Arr->dataType() == out0Arr->dataType() && a0->dataType() == out0Arr->dataType() &&
                b0->dataType() == out0Arr->dataType() && b1->dataType() == out0Arr->dataType() &&
                tritonCpuIsDenseC(out0Arr) && tritonCpuIsDenseC(out1Arr) && tritonCpuIsDenseC(a0) &&
                tritonCpuIsDenseC(b0) && tritonCpuIsDenseC(b1) &&
                !out0Arr->hasPaddedBuffer() && !out1Arr->hasPaddedBuffer() && !a0->hasPaddedBuffer() &&
                !b0->hasPaddedBuffer() && !b1->hasPaddedBuffer() &&
                out0Arr->buffer() != nullptr && out1Arr->buffer() != nullptr && a0->buffer() != nullptr &&
                b0->buffer() != nullptr && b1->buffer() != nullptr &&
                out0Arr->lengthOf() > 0 && out1Arr->isSameShape(out0Arr) &&
                out0Arr->dataBuffer() != out1Arr->dataBuffer() && out0Arr->dataBuffer() != a0->dataBuffer() &&
                out0Arr->dataBuffer() != b0->dataBuffer() && out0Arr->dataBuffer() != b1->dataBuffer() &&
                out1Arr->dataBuffer() != a0->dataBuffer() && out1Arr->dataBuffer() != b0->dataBuffer() &&
                out1Arr->dataBuffer() != b1->dataBuffer()) {
              const size_t elemSz = (out0Arr->dataType() == DataType::INT64) ? sizeof(int64_t) : sizeof(int32_t);
              const bool bSameShape = b0->isSameShape(b1);
              const bool sameB = (s0.wiring.inputSourceIndices[1] == s1.wiring.inputSourceIndices[1]) ||
                                 (bSameShape && std::memcmp(b0->bufferWithOffset(0), b1->bufferWithOffset(0),
                                                            static_cast<size_t>(b0->lengthOf()) * elemSz) == 0);
              if (parallelPair && sameB && a0->isSameShape(out0Arr)) {
                NDArray* qArr = s0IsDiv ? out0Arr : out1Arr;
                NDArray* rArr = s0IsDiv ? out1Arr : out0Arr;
                FastBinMode bMode = FastBinMode::FLAT;
                LongType bMid = 1, bInner = qArr->lengthOf();
                const bool bOk = b0->isSameShape(qArr) ||
                                 matchFastBroadcastSmallToFull(b0, qArr, /*smallIsB=*/true, bMode, bMid, bInner);
                if (b0->isSameShape(qArr)) bMode = FastBinMode::FLAT;
                if (bOk) {
                  bool okDiv = false;
                  if (qArr->dataType() == DataType::INT64) {
                    okDiv = runFastDivModIntTyped<int64_t>(
                        static_cast<const int64_t*>(a0->bufferWithOffset(0)),
                        static_cast<const int64_t*>(b0->bufferWithOffset(0)),
                        static_cast<int64_t*>(qArr->bufferWithOffset(0)),
                        static_cast<int64_t*>(rArr->bufferWithOffset(0)), qArr->lengthOf(), bMode, bMid, bInner);
                  } else {
                    okDiv = runFastDivModIntTyped<int32_t>(
                        static_cast<const int32_t*>(a0->bufferWithOffset(0)),
                        static_cast<const int32_t*>(b0->bufferWithOffset(0)),
                        static_cast<int32_t*>(qArr->bufferWithOffset(0)),
                        static_cast<int32_t*>(rArr->bufferWithOffset(0)), qArr->lengthOf(), bMode, bMid, bInner);
                  }
                  if (okDiv) {
                    recordFastStep("fused:fast_divmod");
                    matchedWave102 = true;
                  }
                }
              }
              if (!matchedWave102) {
                FastBinMode mA = FastBinMode::FLAT, mB0 = FastBinMode::FLAT, mB1 = FastBinMode::FLAT;
                LongType midA = 1, innA = out0Arr->lengthOf();
                LongType midB0 = 1, innB0 = out0Arr->lengthOf();
                LongType midB1 = 1, innB1 = out0Arr->lengthOf();
                const bool okA = a0->isSameShape(out0Arr) ||
                                 matchFastBroadcastSmallToFull(a0, out0Arr, /*smallIsB=*/true, mA, midA, innA);
                if (a0->isSameShape(out0Arr)) mA = FastBinMode::FLAT;
                const bool okB0 = b0->isSameShape(out0Arr) ||
                                  matchFastBroadcastSmallToFull(b0, out0Arr, /*smallIsB=*/true, mB0, midB0, innB0);
                if (b0->isSameShape(out0Arr)) mB0 = FastBinMode::FLAT;
                const bool okB1 = b1->isSameShape(out0Arr) ||
                                  matchFastBroadcastSmallToFull(b1, out0Arr, /*smallIsB=*/true, mB1, midB1, innB1);
                if (b1->isSameShape(out0Arr)) mB1 = FastBinMode::FLAT;
                auto modeUsesInner = [](FastBinMode m) {
                  return m == FastBinMode::ROW_CONST_B || m == FastBinMode::LAST_AXIS_B;
                };
                LongType effInner = out0Arr->lengthOf();
                bool innerMatch = true;
                auto unifyInner = [&](FastBinMode m, LongType inn) {
                  if (!modeUsesInner(m)) return;
                  if (effInner == out0Arr->lengthOf()) effInner = inn;
                  else if (effInner != inn) innerMatch = false;
                };
                unifyInner(mA, innA);
                unifyInner(mB0, innB0);
                unifyInner(mB1, innB1);
                if (okA && okB0 && okB1 && innerMatch && effInner > 0 && (out0Arr->lengthOf() % effInner) == 0) {
                  const LongType numRows = out0Arr->lengthOf() / effInner;
                  auto execGenDivMod = [&](auto* ap, auto* b0p, auto* b1p, auto* o0p, auto* o1p) -> bool {
                    using T = typename std::remove_pointer<decltype(o0p)>::type;
                    const T kMinVal = std::numeric_limits<T>::min();
                    auto getVal = [](const T* p, FastBinMode m, LongType mid, LongType r, LongType j, LongType off) -> T {
                      if (m == FastBinMode::FLAT) return p[off + j];
                      if (m == FastBinMode::SCALAR_B) return p[0];
                      if (m == FastBinMode::ROW_CONST_B) return p[r % mid];
                      return p[j];
                    };
                    auto fDiv = [](T x, T d) -> T {
                      T q = x / d;
                      T rem = x % d;
                      if (rem != 0 && ((rem < 0) != (d < 0))) q -= 1;
                      return q;
                    };
                    auto fMod = [](T x, T d) -> T {
                      T rem = x % d;
                      if (rem != 0 && ((rem < 0) != (d < 0))) rem += d;
                      return rem;
                    };
                    const LongType b0Len = b0->lengthOf();
                    const LongType b1Len = b1->lengthOf();
                    for (LongType k = 0; k < b0Len; ++k) { if (b0p[k] == 0) return false; }
                    for (LongType k = 0; k < b1Len; ++k) { if (b1p[k] == 0) return false; }
                    for (LongType r = 0; r < numRows; ++r) {
                      const LongType off = r * effInner;
                      for (LongType j = 0; j < effInner; ++j) {
                        const T x = getVal(ap, mA, midA, r, j, off);
                        const T d0 = getVal(b0p, mB0, midB0, r, j, off);
                        if (x == kMinVal && d0 == static_cast<T>(-1)) return false;
                        const T v0 = s0IsDiv ? fDiv(x, d0) : fMod(x, d0);
                        o0p[off + j] = v0;
                        const T x1 = chained0to1 ? v0 : x;
                        const T d1 = getVal(b1p, mB1, midB1, r, j, off);
                        if (x1 == kMinVal && d1 == static_cast<T>(-1)) return false;
                        o1p[off + j] = s0IsDiv ? fMod(x1, d1) : fDiv(x1, d1);
                      }
                    }
                    return true;
                  };
                  bool okDiv = false;
                  if (out0Arr->dataType() == DataType::INT64) {
                    okDiv = execGenDivMod(static_cast<const int64_t*>(a0->bufferWithOffset(0)),
                                          static_cast<const int64_t*>(b0->bufferWithOffset(0)),
                                          static_cast<const int64_t*>(b1->bufferWithOffset(0)),
                                          static_cast<int64_t*>(out0Arr->bufferWithOffset(0)),
                                          static_cast<int64_t*>(out1Arr->bufferWithOffset(0)));
                  } else {
                    okDiv = execGenDivMod(static_cast<const int32_t*>(a0->bufferWithOffset(0)),
                                          static_cast<const int32_t*>(b0->bufferWithOffset(0)),
                                          static_cast<const int32_t*>(b1->bufferWithOffset(0)),
                                          static_cast<int32_t*>(out0Arr->bufferWithOffset(0)),
                                          static_cast<int32_t*>(out1Arr->bufferWithOffset(0)));
                  }
                  if (okDiv) {
                    recordFastStep("fused:fast_divmod");
                    matchedWave102 = true;
                  }
                }
              }
            }
          }
        }
        // Wave 105 CPU: 2-op independent FP32 less + square (Kokoro STFT seg=[1772-2309])
        if (!matchedWave102 && o0 >= 0 && o0 < totalOutputSlots && o1 >= 0 && o1 < totalOutputSlots &&
            s0.args.numTArgs == 0 && s1.args.numTArgs == 0 &&
            ((s0.ident.opName == "less" && s1.ident.opName == "square" && s0.wiring.numInputs == 2 && s1.wiring.numInputs == 1) ||
             (s1.ident.opName == "less" && s0.ident.opName == "square" && s1.wiring.numInputs == 2 && s0.wiring.numInputs == 1))) {
          const NativeSlot& sLess = (s0.ident.opName == "less") ? s0 : s1;
          const NativeSlot& sSq = (s0.ident.opName == "less") ? s1 : s0;
          const int lessSlot = (s0.ident.opName == "less") ? o0 : o1;
          const int sqSlot = (s0.ident.opName == "less") ? o1 : o0;
          NDArray* lessArr = outputSlots[lessSlot];
          NDArray* sqArr = outputSlots[sqSlot];
          NDArray* lIn0 = planSourceArray(sLess.wiring.inputSourceIndices[0], externalInputs, numExternalInputs,
                                          outputSlots, totalOutputSlots);
          NDArray* lIn1 = planSourceArray(sLess.wiring.inputSourceIndices[1], externalInputs, numExternalInputs,
                                          outputSlots, totalOutputSlots);
          NDArray* sqIn = planSourceArray(sSq.wiring.inputSourceIndices[0], externalInputs, numExternalInputs,
                                          outputSlots, totalOutputSlots);
          if (lessArr != nullptr && sqArr != nullptr && lIn0 != nullptr && lIn1 != nullptr && sqIn != nullptr &&
              lessArr->dataType() == DataType::BOOL && sqArr->dataType() == DataType::FLOAT32 &&
              lIn0->dataType() == DataType::FLOAT32 && lIn1->dataType() == DataType::FLOAT32 &&
              sqIn->dataType() == DataType::FLOAT32 && tritonCpuIsDenseC(lessArr) && tritonCpuIsDenseC(sqArr) &&
              tritonCpuIsDenseC(sqIn) && !lessArr->hasPaddedBuffer() && !sqArr->hasPaddedBuffer() &&
              !lIn0->hasPaddedBuffer() && !lIn1->hasPaddedBuffer() && !sqIn->hasPaddedBuffer() &&
              lessArr->buffer() != nullptr && sqArr->buffer() != nullptr && lIn0->buffer() != nullptr &&
              lIn1->buffer() != nullptr && sqIn->buffer() != nullptr && sqArr->lengthOf() > 0 &&
              lessArr->isSameShape(sqArr) && sqIn->isSameShape(sqArr)) {
            NDArray* xLess = nullptr;
            float thresh = 0.0f;
            bool threshRight = true;
            if (lIn0->isSameShape(sqArr) && tritonCpuIsDenseC(lIn0) && lIn1->lengthOf() == 1) {
              xLess = lIn0;
              thresh = static_cast<const float*>(lIn1->bufferWithOffset(0))[0];
              threshRight = true;
            } else if (lIn1->isSameShape(sqArr) && tritonCpuIsDenseC(lIn1) && lIn0->lengthOf() == 1) {
              xLess = lIn1;
              thresh = static_cast<const float*>(lIn0->bufferWithOffset(0))[0];
              threshRight = false;
            }
            if (xLess != nullptr && lessArr->dataBuffer() != sqArr->dataBuffer() &&
                lessArr->dataBuffer() != xLess->dataBuffer() && lessArr->dataBuffer() != sqIn->dataBuffer() &&
                sqArr->dataBuffer() != xLess->dataBuffer() && sqArr->dataBuffer() != sqIn->dataBuffer()) {
              runFastLessSquareF32(static_cast<const float*>(xLess->bufferWithOffset(0)), thresh, threshRight,
                                   static_cast<uint8_t*>(lessArr->bufferWithOffset(0)),
                                   static_cast<const float*>(sqIn->bufferWithOffset(0)),
                                   static_cast<float*>(sqArr->bufferWithOffset(0)), sqArr->lengthOf());
              recordFastStep("fused:fast_less_square");
              matchedWave102 = true;
            }
          }
        }
        // Wave 105 CPU: 2-op cmp + not (e.g. Piper not_equals+not(2))
        FastCmpOp cmpOp2 = FastCmpOp::LT;
        if (!matchedWave102 && o0 >= 0 && o0 < totalOutputSlots && o1 >= 0 && o1 < totalOutputSlots &&
            (*planSlotUseCountPtr)[static_cast<size_t>(o0)] == 1 &&
            s0.args.numTArgs == 0 && s1.args.numTArgs == 0 && s0.wiring.numInputs == 2 && s1.wiring.numInputs == 1 &&
            parseFastCmpOp(s0.ident.opName, cmpOp2) && (s1.ident.opName == "not" || s1.ident.opName == "boolean_not") &&
            s1.wiring.inputSourceIndices[0] == o0) {
          NDArray* outB = outputSlots[o1];
          NDArray* aArr = planSourceArray(s0.wiring.inputSourceIndices[0], externalInputs, numExternalInputs,
                                          outputSlots, totalOutputSlots);
          NDArray* bArr = planSourceArray(s0.wiring.inputSourceIndices[1], externalInputs, numExternalInputs,
                                          outputSlots, totalOutputSlots);
          if (outB != nullptr && aArr != nullptr && bArr != nullptr && outB->dataType() == DataType::BOOL &&
              aArr->dataType() == bArr->dataType() &&
              (aArr->dataType() == DataType::FLOAT32 || aArr->dataType() == DataType::INT64 ||
               aArr->dataType() == DataType::INT32) &&
              tritonCpuIsDenseC(outB) && tritonCpuIsDenseC(aArr) && tritonCpuIsDenseC(bArr) &&
              !outB->hasPaddedBuffer() && !aArr->hasPaddedBuffer() && !bArr->hasPaddedBuffer() &&
              outB->buffer() != nullptr && aArr->buffer() != nullptr && bArr->buffer() != nullptr &&
              outB->lengthOf() > 0 && outB->dataBuffer() != aArr->dataBuffer() &&
              outB->dataBuffer() != bArr->dataBuffer()) {
            FastBinMode mode = FastBinMode::FLAT;
            LongType mid = 1, inner = outB->lengthOf();
            bool okMode = false;
            if (aArr->isSameShape(outB) && bArr->isSameShape(outB)) { okMode = true; mode = FastBinMode::FLAT; }
            else if (aArr->isSameShape(outB)) okMode = matchFastBroadcastSmallToFull(bArr, outB, true, mode, mid, inner);
            else if (bArr->isSameShape(outB)) okMode = matchFastBroadcastSmallToFull(aArr, outB, false, mode, mid, inner);
            if (okMode) {
              auto* zp = static_cast<uint8_t*>(outB->bufferWithOffset(0));
              if (aArr->dataType() == DataType::FLOAT32) {
                runFastCmpOutTyped<float, uint8_t, true>(static_cast<const float*>(aArr->bufferWithOffset(0)),
                                                         static_cast<const float*>(bArr->bufferWithOffset(0)),
                                                         zp, outB->lengthOf(), cmpOp2, mode, mid, inner);
              } else if (aArr->dataType() == DataType::INT64) {
                runFastCmpOutTyped<int64_t, uint8_t, true>(static_cast<const int64_t*>(aArr->bufferWithOffset(0)),
                                                           static_cast<const int64_t*>(bArr->bufferWithOffset(0)),
                                                           zp, outB->lengthOf(), cmpOp2, mode, mid, inner);
              } else {
                runFastCmpOutTyped<int32_t, uint8_t, true>(static_cast<const int32_t*>(aArr->bufferWithOffset(0)),
                                                           static_cast<const int32_t*>(bArr->bufferWithOffset(0)),
                                                           zp, outB->lengthOf(), cmpOp2, mode, mid, inner);
              }
              recordFastStep("fused:fast_cmp_not");
              matchedWave102 = true;
            }
          }
        }
        // Wave 105 CPU: 2-op INT64/INT32 bin + bin (e.g. Piper index multiply+add(2))
        FastBinOp iop0 = FastBinOp::ADD, iop1 = FastBinOp::ADD;
        if (!matchedWave102 && zArr != nullptr &&
            (zArr->dataType() == DataType::INT64 || zArr->dataType() == DataType::INT32) &&
            tritonCpuIsDenseC(zArr) && !zArr->hasPaddedBuffer() && zArr->buffer() != nullptr && zArr->lengthOf() > 0 &&
            o0 >= 0 && o0 < totalOutputSlots && s0.wiring.numInputs == 2 && s1.wiring.numInputs == 2 &&
            s0.args.numTArgs == 0 && s1.args.numTArgs == 0 &&
            parseFastBinOp(s0.ident.opName, iop0) && parseFastBinOp(s1.ident.opName, iop1) &&
            iop0 != FastBinOp::DIV && iop1 != FastBinOp::DIV &&
            (s1.wiring.inputSourceIndices[0] == o0 || s1.wiring.inputSourceIndices[1] == o0)) {
          NDArray* o0Arr = outputSlots[o0];
          const bool cRight = (s1.wiring.inputSourceIndices[0] == o0);
          const int cSrc = cRight ? s1.wiring.inputSourceIndices[1] : s1.wiring.inputSourceIndices[0];
          NDArray* in0 = planSourceArray(s0.wiring.inputSourceIndices[0], externalInputs, numExternalInputs,
                                         outputSlots, totalOutputSlots);
          NDArray* in1 = planSourceArray(s0.wiring.inputSourceIndices[1], externalInputs, numExternalInputs,
                                         outputSlots, totalOutputSlots);
          NDArray* cArr = planSourceArray(cSrc, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
          const DataType idt = zArr->dataType();
          if (o0Arr != nullptr && in0 != nullptr && in1 != nullptr && cArr != nullptr &&
              o0Arr->dataType() == idt && in0->dataType() == idt && in1->dataType() == idt && cArr->dataType() == idt &&
              tritonCpuIsDenseC(o0Arr) && tritonCpuIsDenseC(in0) && tritonCpuIsDenseC(in1) && tritonCpuIsDenseC(cArr) &&
              !o0Arr->hasPaddedBuffer() && !in0->hasPaddedBuffer() && !in1->hasPaddedBuffer() &&
              !cArr->hasPaddedBuffer() && o0Arr->buffer() != nullptr && in0->buffer() != nullptr &&
              in1->buffer() != nullptr && cArr->buffer() != nullptr && o0Arr->lengthOf() > 0 &&
              o0Arr->dataBuffer() != zArr->dataBuffer() && o0Arr->dataBuffer() != cArr->dataBuffer() &&
              o0Arr->dataBuffer() != in0->dataBuffer() && o0Arr->dataBuffer() != in1->dataBuffer() &&
              zArr->dataBuffer() != in0->dataBuffer() && zArr->dataBuffer() != in1->dataBuffer() &&
              zArr->dataBuffer() != cArr->dataBuffer()) {
            auto matchIMode = [](NDArray* lhs, NDArray* rhs, NDArray* dst, FastBinMode& m,
                                 LongType& mid, LongType& inn) -> bool {
              if (lhs->isSameShape(dst) && rhs->isSameShape(dst)) { m = FastBinMode::FLAT; mid = 1; inn = dst->lengthOf(); return true; }
              if (lhs->isSameShape(dst)) return matchFastBroadcastSmallToFull(rhs, dst, true, m, mid, inn);
              if (rhs->isSameShape(dst)) return matchFastBroadcastSmallToFull(lhs, dst, false, m, mid, inn);
              return false;
            };
            FastBinMode m0 = FastBinMode::FLAT, m1 = FastBinMode::FLAT;
            LongType mid0 = 1, inn0 = o0Arr->lengthOf(), mid1 = 1, inn1 = zArr->lengthOf();
            NDArray* s1Lhs = cRight ? o0Arr : cArr;
            NDArray* s1Rhs = cRight ? cArr : o0Arr;
            if (matchIMode(in0, in1, o0Arr, m0, mid0, inn0) && matchIMode(s1Lhs, s1Rhs, zArr, m1, mid1, inn1)) {
              auto execIntOp = [](const void* a, const void* b, void* z, LongType len, DataType dt, FastBinOp op,
                                  FastBinMode m, LongType mid, LongType inn) {
                if (dt == DataType::INT64) {
                  const auto* ap = static_cast<const int64_t*>(a);
                  const auto* bp = static_cast<const int64_t*>(b);
                  auto* zp = static_cast<int64_t*>(z);
                  if (op == FastBinOp::ADD) runFastBinaryIntTyped<int64_t, FastBinOp::ADD>(ap, bp, zp, len, m, mid, inn);
                  else if (op == FastBinOp::SUB) runFastBinaryIntTyped<int64_t, FastBinOp::SUB>(ap, bp, zp, len, m, mid, inn);
                  else runFastBinaryIntTyped<int64_t, FastBinOp::MUL>(ap, bp, zp, len, m, mid, inn);
                } else {
                  const auto* ap = static_cast<const int32_t*>(a);
                  const auto* bp = static_cast<const int32_t*>(b);
                  auto* zp = static_cast<int32_t*>(z);
                  if (op == FastBinOp::ADD) runFastBinaryIntTyped<int32_t, FastBinOp::ADD>(ap, bp, zp, len, m, mid, inn);
                  else if (op == FastBinOp::SUB) runFastBinaryIntTyped<int32_t, FastBinOp::SUB>(ap, bp, zp, len, m, mid, inn);
                  else runFastBinaryIntTyped<int32_t, FastBinOp::MUL>(ap, bp, zp, len, m, mid, inn);
                }
              };
              execIntOp(in0->bufferWithOffset(0), in1->bufferWithOffset(0), o0Arr->bufferWithOffset(0),
                        o0Arr->lengthOf(), idt, iop0, m0, mid0, inn0);
              execIntOp(s1Lhs->bufferWithOffset(0), s1Rhs->bufferWithOffset(0), zArr->bufferWithOffset(0),
                        zArr->lengthOf(), idt, iop1, m1, mid1, inn1);
              recordFastStep("fused:fast_bin2");
              matchedWave102 = true;
            }
          }
        }
      } else if (stepLen == 4) {
        // Wave 112 CPU: 4-op divide -> round/rint -> ClipByValue -> cast (e.g. Kokoro duration predictor
        // pred_dur = round(duration / speed).clamp(min=1).long(), slots=[1405-1408], 303 us -> ~3 us).
        const NativeSlot& s0 = slots[step.first];
        const NativeSlot& s1 = slots[step.first + 1];
        const NativeSlot& s2 = slots[step.first + 2];
        const NativeSlot& s3 = slots[step.first + 3];
        const bool isRound1 = (s1.ident.opName == "round" || s1.ident.opName == "rint");
        const bool isClip2 = (s2.ident.opName == "ClipByValue" || s2.ident.opName == "clipbyvalue");
        if (!isSlotFrozenValid(step.first) && !isSlotFrozenValid(step.first + 1) &&
            !isSlotFrozenValid(step.first + 2) && !isSlotFrozenValid(step.first + 3) &&
            !s0.hasDynamicOutputSize() && !s1.hasDynamicOutputSize() &&
            !s2.hasDynamicOutputSize() && !s3.hasDynamicOutputSize() &&
            s0.ident.opName == "divide" && isRound1 && isClip2 && s3.ident.opName == "cast" &&
            s0.args.numIArgs == 0 && s0.args.numTArgs == 0 && s0.args.numDArgs == 0 &&
            s1.args.numIArgs == 0 && s1.args.numTArgs == 0 && s1.args.numDArgs == 0 &&
            s3.args.numTArgs == 0 && s3.args.numIArgs <= 1 && s3.args.numDArgs <= 1 &&
            s0.wiring.numOutputs == 1 && s1.wiring.numOutputs == 1 &&
            s2.wiring.numOutputs == 1 && s3.wiring.numOutputs == 1 &&
            s0.wiring.numInputs == 2 && s1.wiring.numInputs == 1 &&
            (s2.wiring.numInputs == 1 || s2.wiring.numInputs == 3) && s3.wiring.numInputs == 1 &&
            s0.wiring.inputSourceIndices != nullptr && s0.wiring.outputSlotIndices != nullptr &&
            s1.wiring.inputSourceIndices != nullptr && s1.wiring.outputSlotIndices != nullptr &&
            s2.wiring.inputSourceIndices != nullptr && s2.wiring.outputSlotIndices != nullptr &&
            s3.wiring.inputSourceIndices != nullptr && s3.wiring.outputSlotIndices != nullptr) {
          ensurePlanSlotUseCount();
          const int o0 = s0.wiring.outputSlotIndices[0];
          const int o1 = s1.wiring.outputSlotIndices[0];
          const int o2 = s2.wiring.outputSlotIndices[0];
          const int o3 = s3.wiring.outputSlotIndices[0];
          if (o0 >= 0 && o0 < totalOutputSlots && o1 >= 0 && o1 < totalOutputSlots &&
              o2 >= 0 && o2 < totalOutputSlots && o3 >= 0 && o3 < totalOutputSlots &&
              (*planSlotUseCountPtr)[static_cast<size_t>(o0)] == 1 &&
              (*planSlotUseCountPtr)[static_cast<size_t>(o1)] == 1 &&
              (*planSlotUseCountPtr)[static_cast<size_t>(o2)] == 1 &&
              s1.wiring.inputSourceIndices[0] == o0 && s2.wiring.inputSourceIndices[0] == o1 &&
              s3.wiring.inputSourceIndices[0] == o2) {
            float minVal = 0.0f;
            float maxVal = 0.0f;
            bool boundsOk = false;
            if (s2.wiring.numInputs == 3) {
              NDArray* loArr = planSourceArray(s2.wiring.inputSourceIndices[1], externalInputs, numExternalInputs,
                                               outputSlots, totalOutputSlots);
              NDArray* hiArr = planSourceArray(s2.wiring.inputSourceIndices[2], externalInputs, numExternalInputs,
                                               outputSlots, totalOutputSlots);
              boundsOk = readScalarFloat(loArr, minVal) && readScalarFloat(hiArr, maxVal);
            } else if (s2.args.numTArgs >= 2 && s2.args.tArgs != nullptr) {
              minVal = static_cast<float>(s2.args.tArgs[0]);
              maxVal = static_cast<float>(s2.args.tArgs[1]);
              boundsOk = true;
            }
            NDArray* zArr = outputSlots[o3];
            NDArray* aArr = planSourceArray(s0.wiring.inputSourceIndices[0], externalInputs, numExternalInputs,
                                            outputSlots, totalOutputSlots);
            NDArray* bArr = planSourceArray(s0.wiring.inputSourceIndices[1], externalInputs, numExternalInputs,
                                            outputSlots, totalOutputSlots);
            if (boundsOk && minVal <= maxVal && zArr != nullptr && aArr != nullptr && bArr != nullptr &&
                aArr->dataType() == DataType::FLOAT32 && bArr->dataType() == DataType::FLOAT32 &&
                (zArr->dataType() == DataType::INT64 || zArr->dataType() == DataType::INT32 ||
                 zArr->dataType() == DataType::FLOAT32) &&
                tritonCpuIsDenseC(zArr) && tritonCpuIsDenseC(aArr) && tritonCpuIsDenseC(bArr) &&
                !zArr->hasPaddedBuffer() && !aArr->hasPaddedBuffer() && !bArr->hasPaddedBuffer() &&
                zArr->buffer() != nullptr && aArr->buffer() != nullptr && bArr->buffer() != nullptr &&
                zArr->lengthOf() > 0 && zArr->dataBuffer() != aArr->dataBuffer() &&
                zArr->dataBuffer() != bArr->dataBuffer()) {
              const bool aFull = aArr->isSameShape(zArr);
              const bool bFull = bArr->isSameShape(zArr);
              const bool bScalar = (!bFull && bArr->lengthOf() == 1);
              const bool aScalar = (!aFull && aArr->lengthOf() == 1);
              if ((aFull && (bFull || bScalar)) || (bFull && aScalar)) {
                const LongType len = zArr->lengthOf();
                const float* ap = static_cast<const float*>(aArr->bufferWithOffset(0));
                const float* bp = static_cast<const float*>(bArr->bufferWithOffset(0));
                const bool isRint = (s1.ident.opName == "rint");
                auto execDivRoundClipCast = [&](auto* zp) {
                  using OutT = typename std::remove_pointer<decltype(zp)>::type;
                  const float aS = aScalar ? ap[0] : 0.0f;
                  const float bS = bScalar ? bp[0] : 0.0f;
                  for (LongType i = 0; i < len; ++i) {
                    const float q = (aScalar ? aS : ap[i]) / (bScalar ? bS : bp[i]);
                    float v = isRint ? std::nearbyintf(q) : sd::math::sd_round<float, float>(q);
                    if (v < minVal) v = minVal;
                    else if (v > maxVal) v = maxVal;
                    zp[i] = static_cast<OutT>(v);
                  }
                };
                if (zArr->dataType() == DataType::INT64) {
                  execDivRoundClipCast(static_cast<int64_t*>(zArr->bufferWithOffset(0)));
                } else if (zArr->dataType() == DataType::INT32) {
                  execDivRoundClipCast(static_cast<int32_t*>(zArr->bufferWithOffset(0)));
                } else {
                  execDivRoundClipCast(static_cast<float*>(zArr->bufferWithOffset(0)));
                }
                recordFastStep("fused:fast_div_round_clip_cast");
                matchedWave102 = true;
              }
            }
          }
        }
      } else if (stepLen == 3) {
        // Wave 111 CPU: 3-op cmp -> boolean_and -> cast (cast has numIArgs/numDArgs == 1 so it skips allStepSlotsEligible;
        // matches Kokoro alignment matrix greater_equal+boolean_and+cast [1,15,63])
        const NativeSlot& s0 = slots[step.first];
        const NativeSlot& s1 = slots[step.first + 1];
        const NativeSlot& s2 = slots[step.first + 2];
        FastCmpOp cmpOp3 = FastCmpOp::LT;
        if (!isSlotFrozenValid(step.first) && !isSlotFrozenValid(step.first + 1) && !isSlotFrozenValid(step.first + 2) &&
            !s0.hasDynamicOutputSize() && !s1.hasDynamicOutputSize() && !s2.hasDynamicOutputSize() &&
            s0.args.numIArgs == 0 && s0.args.numTArgs == 0 && s0.args.numDArgs == 0 &&
            s1.args.numIArgs == 0 && s1.args.numTArgs == 0 && s1.args.numDArgs == 0 &&
            s2.args.numTArgs == 0 && s2.args.numIArgs <= 1 && s2.args.numDArgs <= 1 &&
            s0.wiring.numOutputs == 1 && s1.wiring.numOutputs == 1 && s2.wiring.numOutputs == 1 &&
            s0.wiring.numInputs == 2 && s1.wiring.numInputs == 2 && s2.wiring.numInputs == 1 &&
            s0.wiring.inputSourceIndices != nullptr && s0.wiring.outputSlotIndices != nullptr &&
            s1.wiring.inputSourceIndices != nullptr && s1.wiring.outputSlotIndices != nullptr &&
            s2.wiring.inputSourceIndices != nullptr && s2.wiring.outputSlotIndices != nullptr &&
            parseFastCmpOp(s0.ident.opName, cmpOp3) && s1.ident.opName == "boolean_and" &&
            s2.ident.opName == "cast") {
          ensurePlanSlotUseCount();
          const int o0 = s0.wiring.outputSlotIndices[0];
          const int o1 = s1.wiring.outputSlotIndices[0];
          const int o2 = s2.wiring.outputSlotIndices[0];
          if (o0 >= 0 && o0 < totalOutputSlots && o1 >= 0 && o1 < totalOutputSlots &&
              o2 >= 0 && o2 < totalOutputSlots &&
              (*planSlotUseCountPtr)[static_cast<size_t>(o0)] == 1 &&
              (*planSlotUseCountPtr)[static_cast<size_t>(o1)] == 1 &&
              s2.wiring.inputSourceIndices[0] == o1 &&
              (s1.wiring.inputSourceIndices[0] == o0 || s1.wiring.inputSourceIndices[1] == o0)) {
            const int maskSrc = (s1.wiring.inputSourceIndices[0] == o0) ? s1.wiring.inputSourceIndices[1]
                                                                        : s1.wiring.inputSourceIndices[0];
            NDArray* zArr = outputSlots[o2];
            NDArray* aArr = planSourceArray(s0.wiring.inputSourceIndices[0], externalInputs, numExternalInputs,
                                            outputSlots, totalOutputSlots);
            NDArray* bArr = planSourceArray(s0.wiring.inputSourceIndices[1], externalInputs, numExternalInputs,
                                            outputSlots, totalOutputSlots);
            NDArray* mArr = planSourceArray(maskSrc, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
            if (zArr != nullptr && aArr != nullptr && bArr != nullptr && mArr != nullptr &&
                (zArr->dataType() == DataType::FLOAT32 || zArr->dataType() == DataType::INT64 ||
                 zArr->dataType() == DataType::INT32) &&
                mArr->dataType() == DataType::BOOL && mArr->isSameShape(zArr) &&
                aArr->dataType() == bArr->dataType() &&
                (aArr->dataType() == DataType::FLOAT32 || aArr->dataType() == DataType::INT64 ||
                 aArr->dataType() == DataType::INT32) &&
                tritonCpuIsDenseC(zArr) && tritonCpuIsDenseC(aArr) && tritonCpuIsDenseC(bArr) &&
                tritonCpuIsDenseC(mArr) && !zArr->hasPaddedBuffer() && !aArr->hasPaddedBuffer() &&
                !bArr->hasPaddedBuffer() && !mArr->hasPaddedBuffer() &&
                zArr->buffer() != nullptr && aArr->buffer() != nullptr && bArr->buffer() != nullptr &&
                mArr->buffer() != nullptr && zArr->lengthOf() > 0 &&
                zArr->dataBuffer() != aArr->dataBuffer() && zArr->dataBuffer() != bArr->dataBuffer() &&
                zArr->dataBuffer() != mArr->dataBuffer()) {
              FastBinMode mA = FastBinMode::FLAT, mB = FastBinMode::FLAT;
              LongType midA = 1, innA = zArr->lengthOf(), midB = 1, innB = zArr->lengthOf();
              const bool aFull = aArr->isSameShape(zArr);
              const bool bFull = bArr->isSameShape(zArr);
              const bool okA = aFull || matchFastBroadcastSmallToFull(aArr, zArr, /*smallIsB=*/true, mA, midA, innA);
              const bool okB = bFull || matchFastBroadcastSmallToFull(bArr, zArr, /*smallIsB=*/true, mB, midB, innB);
              const bool aNeedsRow = (mA == FastBinMode::ROW_CONST_B || mA == FastBinMode::LAST_AXIS_B);
              const bool bNeedsRow = (mB == FastBinMode::ROW_CONST_B || mB == FastBinMode::LAST_AXIS_B);
              if (okA && okB && (!aNeedsRow || !bNeedsRow || innA == innB)) {
                const LongType zLen = zArr->lengthOf();
                const LongType effInner = aNeedsRow ? innA : (bNeedsRow ? innB : zLen);
                if (effInner > 0 && (zLen % effInner) == 0) {
                  const LongType numRows = zLen / effInner;
                  const uint8_t* mp = static_cast<const uint8_t*>(mArr->bufferWithOffset(0));
                  auto execCmpAndCast = [&](auto* ap, auto* bp, auto* zp) {
                    using InT = typename std::remove_const<typename std::remove_pointer<decltype(ap)>::type>::type;
                    using OutT = typename std::remove_pointer<decltype(zp)>::type;
                    auto getV = [](const InT* p, FastBinMode m, LongType mid, LongType r, LongType j, LongType off) -> InT {
                      if (m == FastBinMode::FLAT) return p[off + j];
                      if (m == FastBinMode::SCALAR_B) return p[0];
                      if (m == FastBinMode::ROW_CONST_B) return p[r % mid];
                      return p[j];
                    };
                    runFastRowsParallel(numRows, zLen, 16384, 16384, [&](LongType r0, LongType r1) {
                      for (LongType r = r0; r < r1; ++r) {
                        const LongType off = r * effInner;
                        for (LongType j = 0; j < effInner; ++j) {
                          const uint8_t bit = mp[off + j]
                                                  ? evalFastCmpScalar<InT>(getV(ap, mA, midA, r, j, off),
                                                                           getV(bp, mB, midB, r, j, off), cmpOp3)
                                                  : static_cast<uint8_t>(0);
                          zp[off + j] = static_cast<OutT>(bit);
                        }
                      }
                    });
                  };
                  auto dispatchIn = [&](auto* zp) {
                    if (aArr->dataType() == DataType::FLOAT32) {
                      execCmpAndCast(static_cast<const float*>(aArr->bufferWithOffset(0)),
                                     static_cast<const float*>(bArr->bufferWithOffset(0)), zp);
                    } else if (aArr->dataType() == DataType::INT64) {
                      execCmpAndCast(static_cast<const int64_t*>(aArr->bufferWithOffset(0)),
                                     static_cast<const int64_t*>(bArr->bufferWithOffset(0)), zp);
                    } else {
                      execCmpAndCast(static_cast<const int32_t*>(aArr->bufferWithOffset(0)),
                                     static_cast<const int32_t*>(bArr->bufferWithOffset(0)), zp);
                    }
                  };
                  if (zArr->dataType() == DataType::FLOAT32) dispatchIn(static_cast<float*>(zArr->bufferWithOffset(0)));
                  else if (zArr->dataType() == DataType::INT64) dispatchIn(static_cast<int64_t*>(zArr->bufferWithOffset(0)));
                  else dispatchIn(static_cast<int32_t*>(zArr->bufferWithOffset(0)));
                  recordFastStep("fused:fast_cmp_and_cast");
                  matchedWave102 = true;
                }
              }
            }
          }
        }
      } else if (stepLen == 2) {
        // Wave 105 CPU: 2-op cmp -> cast (cast has numIArgs/numDArgs == 1 so it skips allStepSlotsEligible)
        const NativeSlot& s0 = slots[step.first];
        const NativeSlot& s1 = slots[step.first + 1];
        FastCmpOp cmpOp = FastCmpOp::LT;
        if (!isSlotFrozenValid(step.first) && !isSlotFrozenValid(step.first + 1) &&
            !s0.hasDynamicOutputSize() && !s1.hasDynamicOutputSize() &&
            s0.args.numIArgs == 0 && s0.args.numTArgs == 0 && s0.args.numDArgs == 0 &&
            s1.args.numTArgs == 0 && s1.args.numIArgs <= 1 && s1.args.numDArgs <= 1 &&
            s0.wiring.numOutputs == 1 && s1.wiring.numOutputs == 1 &&
            s0.wiring.numInputs == 2 && s1.wiring.numInputs == 1 &&
            s0.wiring.inputSourceIndices != nullptr && s0.wiring.outputSlotIndices != nullptr &&
            s1.wiring.inputSourceIndices != nullptr && s1.wiring.outputSlotIndices != nullptr &&
            parseFastCmpOp(s0.ident.opName, cmpOp) && s1.ident.opName == "cast") {
          ensurePlanSlotUseCount();
          const int o0 = s0.wiring.outputSlotIndices[0];
          const int o1 = s1.wiring.outputSlotIndices[0];
          if (o0 >= 0 && o0 < totalOutputSlots && o1 >= 0 && o1 < totalOutputSlots &&
              (*planSlotUseCountPtr)[static_cast<size_t>(o0)] == 1 && s1.wiring.inputSourceIndices[0] == o0) {
            NDArray* zArr = outputSlots[o1];
            NDArray* aArr = planSourceArray(s0.wiring.inputSourceIndices[0], externalInputs, numExternalInputs,
                                            outputSlots, totalOutputSlots);
            NDArray* bArr = planSourceArray(s0.wiring.inputSourceIndices[1], externalInputs, numExternalInputs,
                                            outputSlots, totalOutputSlots);
            if (zArr != nullptr && aArr != nullptr && bArr != nullptr &&
                (zArr->dataType() == DataType::FLOAT32 || zArr->dataType() == DataType::INT64 ||
                 zArr->dataType() == DataType::INT32) &&
                aArr->dataType() == bArr->dataType() &&
                (aArr->dataType() == DataType::FLOAT32 || aArr->dataType() == DataType::INT64 ||
                 aArr->dataType() == DataType::INT32) &&
                tritonCpuIsDenseC(zArr) && tritonCpuIsDenseC(aArr) && tritonCpuIsDenseC(bArr) &&
                !zArr->hasPaddedBuffer() && !aArr->hasPaddedBuffer() && !bArr->hasPaddedBuffer() &&
                zArr->buffer() != nullptr && aArr->buffer() != nullptr && bArr->buffer() != nullptr &&
                zArr->lengthOf() > 0 && zArr->dataBuffer() != aArr->dataBuffer() &&
                zArr->dataBuffer() != bArr->dataBuffer()) {
              FastBinMode mode = FastBinMode::FLAT;
              LongType mid = 1, inner = zArr->lengthOf();
              bool okMode = false;
              if (aArr->isSameShape(zArr) && bArr->isSameShape(zArr)) { okMode = true; mode = FastBinMode::FLAT; }
              else if (aArr->isSameShape(zArr)) okMode = matchFastBroadcastSmallToFull(bArr, zArr, true, mode, mid, inner);
              else if (bArr->isSameShape(zArr)) okMode = matchFastBroadcastSmallToFull(aArr, zArr, false, mode, mid, inner);
              if (okMode) {
                auto dispatchCmpCast = [&](auto* dstPtr) {
                  using DstT = typename std::remove_pointer<decltype(dstPtr)>::type;
                  if (aArr->dataType() == DataType::FLOAT32) {
                    runFastCmpOutTyped<float, DstT, false>(static_cast<const float*>(aArr->bufferWithOffset(0)),
                                                           static_cast<const float*>(bArr->bufferWithOffset(0)),
                                                           dstPtr, zArr->lengthOf(), cmpOp, mode, mid, inner);
                  } else if (aArr->dataType() == DataType::INT64) {
                    runFastCmpOutTyped<int64_t, DstT, false>(static_cast<const int64_t*>(aArr->bufferWithOffset(0)),
                                                             static_cast<const int64_t*>(bArr->bufferWithOffset(0)),
                                                             dstPtr, zArr->lengthOf(), cmpOp, mode, mid, inner);
                  } else {
                    runFastCmpOutTyped<int32_t, DstT, false>(static_cast<const int32_t*>(aArr->bufferWithOffset(0)),
                                                             static_cast<const int32_t*>(bArr->bufferWithOffset(0)),
                                                             dstPtr, zArr->lengthOf(), cmpOp, mode, mid, inner);
                  }
                };
                if (zArr->dataType() == DataType::FLOAT32) dispatchCmpCast(static_cast<float*>(zArr->bufferWithOffset(0)));
                else if (zArr->dataType() == DataType::INT64) dispatchCmpCast(static_cast<int64_t*>(zArr->bufferWithOffset(0)));
                else dispatchCmpCast(static_cast<int32_t*>(zArr->bufferWithOffset(0)));
                recordFastStep("fused:fast_cmp_cast");
                matchedWave102 = true;
              }
            }
          }
        }
      }

      if (matchedWave102) continue;
    }

    // Direct AVX2/NEON fast path for single-slot compiled binary (add/subtract/multiply),
    // Where(cond_bool, x, y), broadcast_to, cast, cmp, and unary ops.
    if (!step.native && step.first == step.last && slots != nullptr && outputSlots != nullptr &&
        !isSlotFrozenValid(step.first)) {
      const NativeSlot& s0 = slots[step.first];
      const std::string& opName = s0.ident.opName;
      const auto& w0 = s0.wiring;
      if (w0.numOutputs == 1 && w0.inputSourceIndices != nullptr && w0.outputSlotIndices != nullptr) {
        const int outSlot = w0.outputSlotIndices[0];
        NDArray* zArr = (outSlot >= 0 && outSlot < totalOutputSlots) ? outputSlots[outSlot] : nullptr;
        auto recordSingleFast = [&](const std::string& label) {
          if (recordProfile) {
            const double us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            totalCompiledUs += us;
            auto& agg = opAgg[label];
            agg.totalUs += us;
            if (us > agg.maxUs) agg.maxUs = us;
            ++agg.count;
            topSteps.push_back({label, step.first, step.last, us});
          }
        };
        // Wave 105 CPU: single-slot broadcast_to (Piper 43 calls)
        if (zArr != nullptr && tritonCpuIsDenseC(zArr) && !zArr->hasPaddedBuffer() && zArr->lengthOf() > 0 &&
            zArr->buffer() != nullptr && w0.numInputs >= 1 && s0.args.numIArgs == 0 && s0.args.numTArgs == 0 &&
            s0.args.numDArgs == 0 && opName == "broadcast_to") {
          const DataType dt = zArr->dataType();
          if (dt == DataType::FLOAT32 || dt == DataType::INT64 || dt == DataType::INT32 || dt == DataType::BOOL) {
            NDArray* srcArr = planSourceArray(w0.inputSourceIndices[0], externalInputs, numExternalInputs,
                                              outputSlots, totalOutputSlots);
            if (srcArr != nullptr && srcArr->dataType() == dt && tritonCpuIsDenseC(srcArr) &&
                !srcArr->hasPaddedBuffer() && srcArr->buffer() != nullptr &&
                (zArr->dataBuffer() != srcArr->dataBuffer() ||
                 (srcArr->isSameShape(zArr) && zArr->bufferWithOffset(0) == srcArr->bufferWithOffset(0)))) {
              FastBinMode mode = FastBinMode::FLAT;
              LongType mid = 1, inner = zArr->lengthOf();
              const bool okMode = srcArr->isSameShape(zArr) ||
                                  matchFastBroadcastSmallToFull(srcArr, zArr, /*smallIsB=*/true, mode, mid, inner);
              if (srcArr->isSameShape(zArr)) mode = FastBinMode::FLAT;
              if (okMode) {
                if (dt == DataType::FLOAT32) {
                  runFastBroadcastToTyped<float>(static_cast<const float*>(srcArr->bufferWithOffset(0)),
                                                 static_cast<float*>(zArr->bufferWithOffset(0)), zArr->lengthOf(), mode,
                                                 mid, inner);
                } else if (dt == DataType::INT64) {
                  runFastBroadcastToTyped<int64_t>(static_cast<const int64_t*>(srcArr->bufferWithOffset(0)),
                                                   static_cast<int64_t*>(zArr->bufferWithOffset(0)), zArr->lengthOf(),
                                                   mode, mid, inner);
                } else if (dt == DataType::INT32) {
                  runFastBroadcastToTyped<int32_t>(static_cast<const int32_t*>(srcArr->bufferWithOffset(0)),
                                                   static_cast<int32_t*>(zArr->bufferWithOffset(0)), zArr->lengthOf(),
                                                   mode, mid, inner);
                } else {
                  runFastBroadcastToTyped<uint8_t>(static_cast<const uint8_t*>(srcArr->bufferWithOffset(0)),
                                                   static_cast<uint8_t*>(zArr->bufferWithOffset(0)), zArr->lengthOf(),
                                                   mode, mid, inner);
                }
                recordSingleFast("fused:fast_broadcast_to");
                continue;
              }
            }
          }
        }
        // Wave 105 CPU: single-slot cast (Kokoro 2 calls ~181us)
        if (zArr != nullptr && tritonCpuIsDenseC(zArr) && !zArr->hasPaddedBuffer() && zArr->lengthOf() > 0 &&
            zArr->buffer() != nullptr && w0.numInputs == 1 && s0.args.numTArgs == 0 &&
            s0.args.numIArgs <= 1 && s0.args.numDArgs <= 1 && opName == "cast") {
          NDArray* srcArr = planSourceArray(w0.inputSourceIndices[0], externalInputs, numExternalInputs,
                                            outputSlots, totalOutputSlots);
          if (srcArr != nullptr && tritonCpuIsDenseC(srcArr) && !srcArr->hasPaddedBuffer() &&
              srcArr->buffer() != nullptr && srcArr->isSameShape(zArr) &&
              (zArr->dataBuffer() != srcArr->dataBuffer() ||
               (srcArr->dataType() == zArr->dataType() && zArr->bufferWithOffset(0) == srcArr->bufferWithOffset(0)))) {
            if (dispatchFastCast(srcArr, zArr)) {
              recordSingleFast("fused:fast_cast");
              continue;
            }
          }
        }
        // Wave 105 CPU: single-slot comparisons (less, greater, greater_equal, less_equal, equals, not_equals)
        FastCmpOp singleCmpOp = FastCmpOp::LT;
        if (zArr != nullptr && zArr->dataType() == DataType::BOOL && tritonCpuIsDenseC(zArr) &&
            !zArr->hasPaddedBuffer() && zArr->lengthOf() > 0 && zArr->buffer() != nullptr && w0.numInputs == 2 &&
            s0.args.numIArgs == 0 && s0.args.numTArgs == 0 && s0.args.numDArgs == 0 &&
            parseFastCmpOp(opName, singleCmpOp)) {
          NDArray* aArr = planSourceArray(w0.inputSourceIndices[0], externalInputs, numExternalInputs,
                                          outputSlots, totalOutputSlots);
          NDArray* bArr = planSourceArray(w0.inputSourceIndices[1], externalInputs, numExternalInputs,
                                          outputSlots, totalOutputSlots);
          if (aArr != nullptr && bArr != nullptr && aArr->dataType() == bArr->dataType() &&
              (aArr->dataType() == DataType::FLOAT32 || aArr->dataType() == DataType::INT64 ||
               aArr->dataType() == DataType::INT32) &&
              tritonCpuIsDenseC(aArr) && tritonCpuIsDenseC(bArr) && !aArr->hasPaddedBuffer() &&
              !bArr->hasPaddedBuffer() && aArr->buffer() != nullptr && bArr->buffer() != nullptr &&
              zArr->dataBuffer() != aArr->dataBuffer() && zArr->dataBuffer() != bArr->dataBuffer()) {
            FastBinMode mode = FastBinMode::FLAT;
            LongType mid = 1, inner = zArr->lengthOf();
            bool okMode = false;
            if (aArr->isSameShape(zArr) && bArr->isSameShape(zArr)) { okMode = true; mode = FastBinMode::FLAT; }
            else if (aArr->isSameShape(zArr)) okMode = matchFastBroadcastSmallToFull(bArr, zArr, true, mode, mid, inner);
            else if (bArr->isSameShape(zArr)) okMode = matchFastBroadcastSmallToFull(aArr, zArr, false, mode, mid, inner);
            if (okMode) {
              auto* zp = static_cast<uint8_t*>(zArr->bufferWithOffset(0));
              if (aArr->dataType() == DataType::FLOAT32) {
                runFastCmpOutTyped<float, uint8_t, false>(static_cast<const float*>(aArr->bufferWithOffset(0)),
                                                          static_cast<const float*>(bArr->bufferWithOffset(0)),
                                                          zp, zArr->lengthOf(), singleCmpOp, mode, mid, inner);
              } else if (aArr->dataType() == DataType::INT64) {
                runFastCmpOutTyped<int64_t, uint8_t, false>(static_cast<const int64_t*>(aArr->bufferWithOffset(0)),
                                                            static_cast<const int64_t*>(bArr->bufferWithOffset(0)),
                                                            zp, zArr->lengthOf(), singleCmpOp, mode, mid, inner);
              } else {
                runFastCmpOutTyped<int32_t, uint8_t, false>(static_cast<const int32_t*>(aArr->bufferWithOffset(0)),
                                                            static_cast<const int32_t*>(bArr->bufferWithOffset(0)),
                                                            zp, zArr->lengthOf(), singleCmpOp, mode, mid, inner);
              }
              recordSingleFast("fused:fast_cmp");
              continue;
            }
            // Wave 110 CPU: 2D outer-product broadcast cmp (e.g. Kokoro alignment matrix [1,1,63] < [1,15,1] -> [1,15,63])
            FastBinMode mA = FastBinMode::FLAT, mB = FastBinMode::FLAT;
            LongType midA = 1, innA = zArr->lengthOf(), midB = 1, innB = zArr->lengthOf();
            if (matchFastBroadcastSmallToFull(aArr, zArr, /*smallIsB=*/true, mA, midA, innA) &&
                matchFastBroadcastSmallToFull(bArr, zArr, /*smallIsB=*/true, mB, midB, innB)) {
              const bool aRow = (mA == FastBinMode::ROW_CONST_B || mA == FastBinMode::LAST_AXIS_B);
              const bool bRow = (mB == FastBinMode::ROW_CONST_B || mB == FastBinMode::LAST_AXIS_B);
              if (!aRow || !bRow || innA == innB) {
                const LongType zLen = zArr->lengthOf();
                const LongType effInner = aRow ? innA : (bRow ? innB : zLen);
                if (effInner > 0 && (zLen % effInner) == 0) {
                  const LongType numRows = zLen / effInner;
                  auto* zp = static_cast<uint8_t*>(zArr->bufferWithOffset(0));
                  auto execOuterCmp = [&](auto* ap, auto* bp) {
                    using InT = typename std::remove_const<typename std::remove_pointer<decltype(ap)>::type>::type;
                    runFastRowsParallel(numRows, zLen, 16384, 16384, [&](LongType r0, LongType r1) {
                      for (LongType r = r0; r < r1; ++r) {
                        uint8_t* zRow = zp + r * effInner;
                        if (mA == FastBinMode::ROW_CONST_B && mB == FastBinMode::LAST_AXIS_B) {
                          const InT sA = ap[r % midA];
                          runFastCmpOutTyped<InT, uint8_t, false>(&sA, bp, zRow, effInner, singleCmpOp,
                                                                  FastBinMode::SCALAR_A, 1, effInner);
                        } else if (mB == FastBinMode::ROW_CONST_B && mA == FastBinMode::LAST_AXIS_B) {
                          const InT sB = bp[r % midB];
                          runFastCmpOutTyped<InT, uint8_t, false>(ap, &sB, zRow, effInner, singleCmpOp,
                                                                  FastBinMode::SCALAR_B, 1, effInner);
                        } else {
                          const InT* aPtr = (mA == FastBinMode::LAST_AXIS_B) ? ap : (mA == FastBinMode::ROW_CONST_B ? (ap + (r % midA)) : ap);
                          const InT* bPtr = (mB == FastBinMode::LAST_AXIS_B) ? bp : (mB == FastBinMode::ROW_CONST_B ? (bp + (r % midB)) : bp);
                          const bool aSc = (mA == FastBinMode::SCALAR_B || mA == FastBinMode::ROW_CONST_B);
                          const bool bSc = (mB == FastBinMode::SCALAR_B || mB == FastBinMode::ROW_CONST_B);
                          for (LongType j = 0; j < effInner; ++j) {
                            zRow[j] = evalFastCmpScalar<InT>(aSc ? aPtr[0] : aPtr[j], bSc ? bPtr[0] : bPtr[j], singleCmpOp);
                          }
                        }
                      }
                    });
                  };
                  if (aArr->dataType() == DataType::FLOAT32) {
                    execOuterCmp(static_cast<const float*>(aArr->bufferWithOffset(0)),
                                 static_cast<const float*>(bArr->bufferWithOffset(0)));
                  } else if (aArr->dataType() == DataType::INT64) {
                    execOuterCmp(static_cast<const int64_t*>(aArr->bufferWithOffset(0)),
                                 static_cast<const int64_t*>(bArr->bufferWithOffset(0)));
                  } else {
                    execOuterCmp(static_cast<const int32_t*>(aArr->bufferWithOffset(0)),
                                 static_cast<const int32_t*>(bArr->bufferWithOffset(0)));
                  }
                  recordSingleFast("fused:fast_cmp");
                  continue;
                }
              }
            }
          }
        }
        // Wave 119 CPU: Single-slot 1-input Where(cond) coordinate compaction fast path
        // (Piper Duration Predictor slots 1596, 2317: [1, 1, 256] BOOL -> [K, 3] INT64).
        if (zArr != nullptr && zArr->dataType() == DataType::INT64 && tritonCpuIsDenseC(zArr) &&
            !zArr->hasPaddedBuffer() && zArr->rankOf() == 2 && zArr->buffer() != nullptr &&
            w0.numInputs == 1 && s0.args.numIArgs == 0 && s0.args.numTArgs == 0 && s0.args.numDArgs == 0 &&
            (opName == "Where" || opName == "where") && s0.hasDynamicOutputSize() &&
            step.compactionTotalScratch >= 0 &&
            static_cast<size_t>(step.compactionTotalScratch) < scratch.size() &&
            step.compactionTotalByteOffset <= scratch[static_cast<size_t>(step.compactionTotalScratch)].size() &&
            scratch[static_cast<size_t>(step.compactionTotalScratch)].size() - step.compactionTotalByteOffset >= sizeof(LongType)) {
          NDArray* condArr = planSourceArray(w0.inputSourceIndices[0], externalInputs, numExternalInputs,
                                             outputSlots, totalOutputSlots);
          if (condArr != nullptr && condArr->dataType() == DataType::BOOL && tritonCpuIsDenseC(condArr) &&
              !condArr->hasPaddedBuffer() && condArr->buffer() != nullptr &&
              condArr->rankOf() >= 1 && condArr->rankOf() <= SD_MAX_RANK &&
              condArr->lengthOf() > 0 && zArr->sizeAt(0) >= condArr->lengthOf() &&
              zArr->sizeAt(1) == condArr->rankOf() && zArr->dataBuffer() != condArr->dataBuffer()) {
            const int rank = condArr->rankOf();
            const LongType* dims = shape::shapeOf(condArr->shapeInfo());
            const auto* cp = static_cast<const uint8_t*>(condArr->bufferWithOffset(0));
            auto* zp = static_cast<int64_t*>(zArr->bufferWithOffset(0));
            LongType kept = 0;
            if (rank == 1) {
              const LongType n = dims[0];
              for (LongType i = 0; i < n; ++i) {
                if (cp[i] != 0) zp[kept++] = static_cast<int64_t>(i);
              }
            } else {
              const LongType lastDim = dims[rank - 1];
              const LongType numRows = condArr->lengthOf() / lastDim;
              LongType coords[SD_MAX_RANK] = {};
              for (LongType r = 0; r < numRows; ++r) {
                const uint8_t* rowPtr = cp + r * lastDim;
                for (LongType c = 0; c < lastDim; ++c) {
                  if (rowPtr[c] != 0) {
                    int64_t* dst = zp + kept * rank;
                    for (int d = 0; d < rank - 1; ++d) dst[d] = static_cast<int64_t>(coords[d]);
                    dst[rank - 1] = static_cast<int64_t>(c);
                    ++kept;
                  }
                }
                for (int d = rank - 2; d >= 0; --d) {
                  if (++coords[d] < dims[d]) break;
                  coords[d] = 0;
                }
              }
            }
            auto& compBytes = scratch[static_cast<size_t>(step.compactionTotalScratch)];
            std::memcpy(compBytes.data() + step.compactionTotalByteOffset, &kept, sizeof(LongType));
            if (dynamicOutputResizer != nullptr) {
              const Status narrowStatus = narrowStepOutputs(step);
              if (narrowStatus != Status::OK) return narrowStatus;
            }
            recordSingleFast("fused:fast_where_coords");
            continue;
          }
        }
        // Single-slot Where(cond_bool, x, y) with general broadcast on cond, x, and y
        if (zArr != nullptr && tritonCpuIsDenseC(zArr) && !zArr->hasPaddedBuffer() &&
            zArr->lengthOf() > 0 && zArr->buffer() != nullptr && w0.numInputs == 3 &&
            s0.args.numIArgs == 0 && s0.args.numTArgs == 0 && s0.args.numDArgs == 0 &&
            (opName == "Where" || opName == "where")) {
          const DataType dt = zArr->dataType();
          if (dt == DataType::FLOAT32 || dt == DataType::INT64 || dt == DataType::INT32) {
            NDArray* condArr = planSourceArray(w0.inputSourceIndices[0], externalInputs, numExternalInputs,
                                               outputSlots, totalOutputSlots);
            NDArray* xArr = planSourceArray(w0.inputSourceIndices[1], externalInputs, numExternalInputs,
                                            outputSlots, totalOutputSlots);
            NDArray* yArr = planSourceArray(w0.inputSourceIndices[2], externalInputs, numExternalInputs,
                                            outputSlots, totalOutputSlots);
            if (condArr != nullptr && xArr != nullptr && yArr != nullptr &&
                condArr->dataType() == DataType::BOOL && xArr->dataType() == dt && yArr->dataType() == dt &&
                tritonCpuIsDenseC(condArr) && tritonCpuIsDenseC(xArr) && tritonCpuIsDenseC(yArr) &&
                !condArr->hasPaddedBuffer() && !xArr->hasPaddedBuffer() && !yArr->hasPaddedBuffer() &&
                condArr->buffer() != nullptr && xArr->buffer() != nullptr && yArr->buffer() != nullptr &&
                zArr->dataBuffer() != condArr->dataBuffer()) {
              FastBinMode cMode = FastBinMode::FLAT, xMode = FastBinMode::FLAT, yMode = FastBinMode::FLAT;
              LongType cMid = 1, cInner = zArr->lengthOf(), xMid = 1, xInner = zArr->lengthOf(), yMid = 1,
                       yInner = zArr->lengthOf();
              const bool cOk = condArr->isSameShape(zArr) ||
                               matchFastBroadcastSmallToFull(condArr, zArr, true, cMode, cMid, cInner);
              if (condArr->isSameShape(zArr)) cMode = FastBinMode::FLAT;
              const bool xOk = xArr->isSameShape(zArr) ||
                               matchFastBroadcastSmallToFull(xArr, zArr, true, xMode, xMid, xInner);
              if (xArr->isSameShape(zArr)) xMode = FastBinMode::FLAT;
              const bool yOk = yArr->isSameShape(zArr) ||
                               matchFastBroadcastSmallToFull(yArr, zArr, true, yMode, yMid, yInner);
              if (yArr->isSameShape(zArr)) yMode = FastBinMode::FLAT;
              const bool aliasOk =
                  (zArr->dataBuffer() != xArr->dataBuffer() ||
                   (xMode == FastBinMode::FLAT && zArr->bufferWithOffset(0) == xArr->bufferWithOffset(0))) &&
                  (zArr->dataBuffer() != yArr->dataBuffer() ||
                   (yMode == FastBinMode::FLAT && zArr->bufferWithOffset(0) == yArr->bufferWithOffset(0)));
              if (cOk && xOk && yOk && aliasOk) {
                const bool fastFlatWhere = (cMode == FastBinMode::FLAT) &&
                                           (xMode == FastBinMode::FLAT || xMode == FastBinMode::SCALAR_B) &&
                                           (yMode == FastBinMode::FLAT || yMode == FastBinMode::SCALAR_B);
                if (fastFlatWhere) {
                  const bool xScalar = (xMode == FastBinMode::SCALAR_B);
                  const bool yScalar = (yMode == FastBinMode::SCALAR_B);
                  const auto* cp = static_cast<const uint8_t*>(condArr->bufferWithOffset(0));
                  const LongType len = zArr->lengthOf();
                  if (dt == DataType::FLOAT32) {
                    const auto* xp = static_cast<const float*>(xArr->bufferWithOffset(0));
                    const auto* yp = static_cast<const float*>(yArr->bufferWithOffset(0));
                    auto* zp = static_cast<float*>(zArr->bufferWithOffset(0));
                    runFastWhereF32(cp, xp, yp, xScalar ? xp[0] : 0.0f, yScalar ? yp[0] : 0.0f, zp, len, xScalar, yScalar);
                  } else if (dt == DataType::INT64) {
                    const auto* xp = static_cast<const int64_t*>(xArr->bufferWithOffset(0));
                    const auto* yp = static_cast<const int64_t*>(yArr->bufferWithOffset(0));
                    auto* zp = static_cast<int64_t*>(zArr->bufferWithOffset(0));
                    const int64_t xs = xScalar ? xp[0] : 0;
                    const int64_t ys = yScalar ? yp[0] : 0;
                    for (LongType i = 0; i < len; ++i) zp[i] = (cp[i] != 0) ? (xScalar ? xs : xp[i]) : (yScalar ? ys : yp[i]);
                  } else {
                    const auto* xp = static_cast<const int32_t*>(xArr->bufferWithOffset(0));
                    const auto* yp = static_cast<const int32_t*>(yArr->bufferWithOffset(0));
                    auto* zp = static_cast<int32_t*>(zArr->bufferWithOffset(0));
                    const int32_t xs = xScalar ? xp[0] : 0;
                    const int32_t ys = yScalar ? yp[0] : 0;
                    for (LongType i = 0; i < len; ++i) zp[i] = (cp[i] != 0) ? (xScalar ? xs : xp[i]) : (yScalar ? ys : yp[i]);
                  }
                  recordSingleFast("fused:fast_where");
                  continue;
                }
                const bool cNeedsRow = (cMode == FastBinMode::ROW_CONST_B || cMode == FastBinMode::LAST_AXIS_B);
                const bool xNeedsRow = (xMode == FastBinMode::ROW_CONST_B || xMode == FastBinMode::LAST_AXIS_B);
                const bool yNeedsRow = (yMode == FastBinMode::ROW_CONST_B || yMode == FastBinMode::LAST_AXIS_B);
                LongType rowInner = zArr->lengthOf();
                bool innerCompat = true;
                bool hasRow = false;
                if (cNeedsRow) { rowInner = cInner; hasRow = true; }
                if (xNeedsRow) { if (hasRow && xInner != rowInner) innerCompat = false; else { rowInner = xInner; hasRow = true; } }
                if (yNeedsRow) { if (hasRow && yInner != rowInner) innerCompat = false; else { rowInner = yInner; hasRow = true; } }
                if (innerCompat && rowInner > 0) {
                  const auto* cp = static_cast<const uint8_t*>(condArr->bufferWithOffset(0));
                  if (dt == DataType::FLOAT32) {
                    runFastWhereGeneralTyped<float>(cp, cMode, cMid,
                                                    static_cast<const float*>(xArr->bufferWithOffset(0)), xMode, xMid,
                                                    static_cast<const float*>(yArr->bufferWithOffset(0)), yMode, yMid,
                                                    static_cast<float*>(zArr->bufferWithOffset(0)), zArr->lengthOf(),
                                                    rowInner);
                  } else if (dt == DataType::INT64) {
                    runFastWhereGeneralTyped<int64_t>(cp, cMode, cMid,
                                                      static_cast<const int64_t*>(xArr->bufferWithOffset(0)), xMode, xMid,
                                                      static_cast<const int64_t*>(yArr->bufferWithOffset(0)), yMode, yMid,
                                                      static_cast<int64_t*>(zArr->bufferWithOffset(0)), zArr->lengthOf(),
                                                      rowInner);
                  } else {
                    runFastWhereGeneralTyped<int32_t>(cp, cMode, cMid,
                                                      static_cast<const int32_t*>(xArr->bufferWithOffset(0)), xMode, xMid,
                                                      static_cast<const int32_t*>(yArr->bufferWithOffset(0)), yMode, yMid,
                                                      static_cast<int32_t*>(zArr->bufferWithOffset(0)), zArr->lengthOf(),
                                                      rowInner);
                  }
                  recordSingleFast("fused:fast_where");
                  continue;
                }
              }
            }
          }
        }
        if (zArr != nullptr && (zArr->dataType() == DataType::INT64 || zArr->dataType() == DataType::INT32) &&
            tritonCpuIsDenseC(zArr) && !zArr->hasPaddedBuffer() && zArr->lengthOf() > 0 && zArr->buffer() != nullptr &&
            w0.numInputs == 2 && s0.args.numIArgs == 0 && s0.args.numTArgs == 0 && s0.args.numDArgs == 0 &&
            (opName == "add" || opName == "subtract" || opName == "multiply")) {
          const DataType idt = zArr->dataType();
          NDArray* aArr = planSourceArray(w0.inputSourceIndices[0], externalInputs, numExternalInputs,
                                          outputSlots, totalOutputSlots);
          NDArray* bArr = planSourceArray(w0.inputSourceIndices[1], externalInputs, numExternalInputs,
                                          outputSlots, totalOutputSlots);
          if (aArr != nullptr && bArr != nullptr && aArr->dataType() == idt && bArr->dataType() == idt &&
              tritonCpuIsDenseC(aArr) && tritonCpuIsDenseC(bArr) && !aArr->hasPaddedBuffer() &&
              !bArr->hasPaddedBuffer() && aArr->buffer() != nullptr && bArr->buffer() != nullptr) {
            FastBinMode mode = FastBinMode::FLAT;
            LongType mid = 1, inner = zArr->lengthOf();
            bool matched = false;
            const bool aFull = aArr->isSameShape(zArr);
            const bool bFull = bArr->isSameShape(zArr);
            if (aFull && bFull) {
              matched = (zArr->dataBuffer() != aArr->dataBuffer() ||
                         zArr->bufferWithOffset(0) == aArr->bufferWithOffset(0)) &&
                        (zArr->dataBuffer() != bArr->dataBuffer() ||
                         zArr->bufferWithOffset(0) == bArr->bufferWithOffset(0));
              mode = FastBinMode::FLAT;
            } else if (aFull && zArr->dataBuffer() != bArr->dataBuffer() &&
                       (zArr->dataBuffer() != aArr->dataBuffer() ||
                        zArr->bufferWithOffset(0) == aArr->bufferWithOffset(0))) {
              matched = matchFastBroadcastSmallToFull(bArr, zArr, /*smallIsB=*/true, mode, mid, inner);
            } else if (bFull && zArr->dataBuffer() != aArr->dataBuffer() &&
                       (zArr->dataBuffer() != bArr->dataBuffer() ||
                        zArr->bufferWithOffset(0) == bArr->bufferWithOffset(0))) {
              matched = matchFastBroadcastSmallToFull(aArr, zArr, /*smallIsB=*/false, mode, mid, inner);
            }
            if (matched) {
              const LongType zLen = zArr->lengthOf();
              if (idt == DataType::INT64) {
                const auto* ap = static_cast<const int64_t*>(aArr->bufferWithOffset(0));
                const auto* bp = static_cast<const int64_t*>(bArr->bufferWithOffset(0));
                auto* zp = static_cast<int64_t*>(zArr->bufferWithOffset(0));
                if (opName == "add") runFastBinaryIntTyped<int64_t, FastBinOp::ADD>(ap, bp, zp, zLen, mode, mid, inner);
                else if (opName == "subtract") runFastBinaryIntTyped<int64_t, FastBinOp::SUB>(ap, bp, zp, zLen, mode, mid, inner);
                else runFastBinaryIntTyped<int64_t, FastBinOp::MUL>(ap, bp, zp, zLen, mode, mid, inner);
              } else {
                const auto* ap = static_cast<const int32_t*>(aArr->bufferWithOffset(0));
                const auto* bp = static_cast<const int32_t*>(bArr->bufferWithOffset(0));
                auto* zp = static_cast<int32_t*>(zArr->bufferWithOffset(0));
                if (opName == "add") runFastBinaryIntTyped<int32_t, FastBinOp::ADD>(ap, bp, zp, zLen, mode, mid, inner);
                else if (opName == "subtract") runFastBinaryIntTyped<int32_t, FastBinOp::SUB>(ap, bp, zp, zLen, mode, mid, inner);
                else runFastBinaryIntTyped<int32_t, FastBinOp::MUL>(ap, bp, zp, zLen, mode, mid, inner);
              }
              if (recordProfile) {
                const double us =
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                totalCompiledUs += us;
                const std::string label = "fused:fast_" + opName;
                auto& agg = opAgg[label];
                agg.totalUs += us;
                if (us > agg.maxUs) agg.maxUs = us;
                ++agg.count;
                topSteps.push_back({label, step.first, step.last, us});
              }
              continue;
            }
          }
        }
        if (zArr != nullptr && zArr->dataType() == DataType::FLOAT32 && tritonCpuIsDenseC(zArr) &&
            zArr->lengthOf() > 0 && zArr->buffer() != nullptr) {
          if (w0.numInputs == 2 && s0.args.numIArgs == 0 && s0.args.numTArgs == 0 && s0.args.numDArgs == 0 &&
              !zArr->hasPaddedBuffer() &&
              (opName == "add" || opName == "subtract" || opName == "multiply" || opName == "divide" ||
               opName == "realdiv")) {
            NDArray* aArr = planSourceArray(w0.inputSourceIndices[0], externalInputs, numExternalInputs,
                                            outputSlots, totalOutputSlots);
            NDArray* bArr = planSourceArray(w0.inputSourceIndices[1], externalInputs, numExternalInputs,
                                            outputSlots, totalOutputSlots);
            if (aArr != nullptr && bArr != nullptr && aArr->dataType() == DataType::FLOAT32 &&
                bArr->dataType() == DataType::FLOAT32 && !aArr->hasPaddedBuffer() && !bArr->hasPaddedBuffer() &&
                aArr->buffer() != nullptr && bArr->buffer() != nullptr) {
              FastBinMode mode = FastBinMode::FLAT;
              LongType mid = 1, inner = zArr->lengthOf();
              bool matched = false;
              const bool aDense = tritonCpuIsDenseC(aArr);
              const bool bDense = tritonCpuIsDenseC(bArr);
              const bool aFull = aArr->isSameShape(zArr);
              const bool bFull = bArr->isSameShape(zArr);
              bool copyA = false;
              bool copyB = false;
              if (aDense && bDense) {
                if (aFull && bFull) {
                  matched = (zArr->dataBuffer() != aArr->dataBuffer() ||
                             zArr->bufferWithOffset(0) == aArr->bufferWithOffset(0)) &&
                            (zArr->dataBuffer() != bArr->dataBuffer() ||
                             zArr->bufferWithOffset(0) == bArr->bufferWithOffset(0));
                  mode = FastBinMode::FLAT;
                } else if (aFull && zArr->dataBuffer() != bArr->dataBuffer() &&
                           (zArr->dataBuffer() != aArr->dataBuffer() ||
                            zArr->bufferWithOffset(0) == aArr->bufferWithOffset(0))) {
                  matched = matchFastBroadcastSmallToFull(bArr, zArr, /*smallIsB=*/true, mode, mid, inner);
                } else if (bFull && zArr->dataBuffer() != aArr->dataBuffer() &&
                           (zArr->dataBuffer() != bArr->dataBuffer() ||
                            zArr->bufferWithOffset(0) == bArr->bufferWithOffset(0))) {
                  matched = matchFastBroadcastSmallToFull(aArr, zArr, /*smallIsB=*/false, mode, mid, inner);
                }
              } else if (!aDense && bDense && aFull && zArr->dataBuffer() != aArr->dataBuffer() &&
                         zArr->dataBuffer() != bArr->dataBuffer() && aArr->rankOf() >= 0 &&
                         aArr->rankOf() <= SD_MAX_RANK) {
                if (bFull) {
                  mode = FastBinMode::FLAT;
                  matched = true;
                  copyA = true;
                } else if (matchFastBroadcastSmallToFull(bArr, zArr, /*smallIsB=*/true, mode, mid, inner)) {
                  matched = true;
                  copyA = true;
                }
              } else if (aDense && !bDense && bFull && zArr->dataBuffer() != aArr->dataBuffer() &&
                         zArr->dataBuffer() != bArr->dataBuffer() && bArr->rankOf() >= 0 &&
                         bArr->rankOf() <= SD_MAX_RANK) {
                if (aFull) {
                  mode = FastBinMode::FLAT;
                  matched = true;
                  copyB = true;
                } else if (matchFastBroadcastSmallToFull(aArr, zArr, /*smallIsB=*/false, mode, mid, inner)) {
                  matched = true;
                  copyB = true;
                }
              } else if (!aDense && !bDense && aFull && bFull &&
                         zArr->dataBuffer() != aArr->dataBuffer() &&
                         zArr->dataBuffer() != bArr->dataBuffer() &&
                         aArr->rankOf() >= 1 && aArr->rankOf() <= SD_MAX_RANK &&
                         bArr->rankOf() == aArr->rankOf()) {
                const FastBinOp binOp =
                    (opName == "add") ? FastBinOp::ADD
                    : (opName == "subtract") ? FastBinOp::SUB
                    : (opName == "multiply") ? FastBinOp::MUL
                    : FastBinOp::DIV;
                float* zPtr = static_cast<float*>(zArr->bufferWithOffset(0));
                runFastBinaryBothStridedF32(aArr, bArr, zPtr, binOp);
                recordSingleFast("fused:fast_" + opName);
                continue;
              }
              if (matched) {
                float* zPtr = static_cast<float*>(zArr->bufferWithOffset(0));
                const float* aPtr = nullptr;
                const float* bPtr = nullptr;
                if (copyA) {
                  tritonCpuCopyStridedToDenseF32(aArr, zPtr);
                  aPtr = zPtr;
                  bPtr = static_cast<const float*>(bArr->bufferWithOffset(0));
                } else if (copyB) {
                  tritonCpuCopyStridedToDenseF32(bArr, zPtr);
                  aPtr = static_cast<const float*>(aArr->bufferWithOffset(0));
                  bPtr = zPtr;
                } else {
                  aPtr = static_cast<const float*>(aArr->bufferWithOffset(0));
                  bPtr = static_cast<const float*>(bArr->bufferWithOffset(0));
                }
                const LongType zLen = zArr->lengthOf();
                if (opName == "add") {
                  runFastBinaryElemTypedF32<FastBinOp::ADD>(aPtr, bPtr, zPtr, zLen, mode, mid, inner);
                } else if (opName == "subtract") {
                  runFastBinaryElemTypedF32<FastBinOp::SUB>(aPtr, bPtr, zPtr, zLen, mode, mid, inner);
                } else if (opName == "multiply") {
                  runFastBinaryElemTypedF32<FastBinOp::MUL>(aPtr, bPtr, zPtr, zLen, mode, mid, inner);
                } else {
                  runFastBinaryElemTypedF32<FastBinOp::DIV>(aPtr, bPtr, zPtr, zLen, mode, mid, inner);
                }
                if (recordProfile) {
                  const double us =
                      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                  totalCompiledUs += us;
                  const std::string label = "fused:fast_" + opName;
                  auto& agg = opAgg[label];
                  agg.totalUs += us;
                  if (us > agg.maxUs) agg.maxUs = us;
                  ++agg.count;
                  topSteps.push_back({label, step.first, step.last, us});
                }
                continue;
              }
            }
          } else if (w0.numInputs == 1 && s0.args.numIArgs == 0 && s0.args.numDArgs == 0 &&
                     !zArr->hasPaddedBuffer()) {
            const bool isRelu =
                (opName == "relu" &&
                 (s0.args.numTArgs == 0 ||
                  (s0.args.numTArgs == 1 && s0.args.tArgs != nullptr && s0.args.tArgs[0] == 0.0)));
            const bool isLeakyRelu =
                (opName == "leakyrelu" &&
                 (s0.args.numTArgs == 0 || (s0.args.numTArgs == 1 && s0.args.tArgs != nullptr)));
            const bool noTArgs = (s0.args.numTArgs == 0);
            const bool isSin = noTArgs && (opName == "sin");
            const bool isCos = noTArgs && (opName == "cos");
            const bool isSoftplus = noTArgs && (opName == "softplus");
#if NOT_EXCLUDED(OP_fused_elementwise_chain)
            const bool isPreciseGelu = noTArgs && (opName == "precise_gelu" || opName == "PreciseGELU");
            const bool isTanh = noTArgs && (opName == "tanh");
            const bool isSigmoid = noTArgs && (opName == "sigmoid");
            const bool isExp = noTArgs && (opName == "exp");
            const bool isSqrt = noTArgs && (opName == "sqrt");
            const bool isRsqrt = noTArgs && (opName == "rsqrt");
            const bool isSquare = noTArgs && (opName == "square");
            const bool isNeg = noTArgs && (opName == "neg");
            const bool isFastChainUnary =
                isPreciseGelu || isTanh || isSigmoid || isExp || isSqrt || isRsqrt || isSquare || isNeg;
#else
            constexpr bool isFastChainUnary = false;
#endif
            if (isRelu || isLeakyRelu || isSin || isCos || isSoftplus || isFastChainUnary) {
              NDArray* xArr = planSourceArray(w0.inputSourceIndices[0], externalInputs, numExternalInputs,
                                              outputSlots, totalOutputSlots);
              if (xArr != nullptr && xArr->dataType() == DataType::FLOAT32 && xArr->isSameShape(zArr) &&
                  xArr->buffer() != nullptr && !xArr->hasPaddedBuffer()) {
                float* zPtr = static_cast<float*>(zArr->bufferWithOffset(0));
                const float* xPtr = nullptr;
                bool inputReady = false;
                if (tritonCpuIsDenseC(xArr)) {
                  if (zArr->dataBuffer() != xArr->dataBuffer() ||
                      zArr->bufferWithOffset(0) == xArr->bufferWithOffset(0)) {
                    xPtr = static_cast<const float*>(xArr->bufferWithOffset(0));
                    inputReady = true;
                  }
                } else if (zArr->dataBuffer() != xArr->dataBuffer() && xArr->rankOf() >= 0 &&
                           xArr->rankOf() <= SD_MAX_RANK) {
                  tritonCpuCopyStridedToDenseF32(xArr, zPtr);
                  xPtr = zPtr;
                  inputReady = true;
                }
                if (inputReady) {
                  const LongType zLen = zArr->lengthOf();
                  if (isRelu || isLeakyRelu) {
                    float alpha = 0.01f;
                    if (!isRelu && s0.args.numTArgs >= 1 && s0.args.tArgs != nullptr) {
                      alpha = static_cast<float>(s0.args.tArgs[0]);
                    }
                    runFastLeakyReluF32(xPtr, zPtr, zLen, isRelu, alpha);
                  } else if (isSin || isCos) {
                    runFastSinCosUnaryF32(xPtr, zPtr, zLen, isCos);
                  } else if (isSoftplus) {
                    runFastSoftplusF32(xPtr, nullptr, zPtr, zLen, /*hasAdd=*/false, FastBinMode::FLAT, 1, zLen);
                  }
#if NOT_EXCLUDED(OP_fused_elementwise_chain)
                  else if (isPreciseGelu) {
                    sd::ops::helpers::fusedUnaryPreciseGeluF32(xPtr, zPtr, zLen);
                  } else if (isTanh) {
                    sd::ops::helpers::fusedUnaryTanhF32(xPtr, zPtr, zLen);
                  } else if (isSigmoid) {
                    sd::ops::helpers::fusedUnarySigmoidF32(xPtr, zPtr, zLen);
                  } else if (isExp) {
                    sd::ops::helpers::fusedUnaryExpF32(xPtr, zPtr, zLen);
                  } else if (isSqrt) {
                    sd::ops::helpers::fusedUnarySqrtF32(xPtr, zPtr, zLen);
                  } else if (isRsqrt) {
                    sd::ops::helpers::fusedUnaryRsqrtF32(xPtr, zPtr, zLen);
                  } else if (isSquare) {
                    sd::ops::helpers::fusedUnarySquareF32(xPtr, zPtr, zLen);
                  } else {
                    sd::ops::helpers::fusedUnaryNegF32(xPtr, zPtr, zLen);
                  }
#endif
                  if (recordProfile) {
                    const double us =
                        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                    totalCompiledUs += us;
                    const std::string label = "fused:fast_" + opName;
                    auto& agg = opAgg[label];
                    agg.totalUs += us;
                    if (us > agg.maxUs) agg.maxUs = us;
                    ++agg.count;
                    topSteps.push_back({label, step.first, step.last, us});
                  }
                  continue;
                }
              }
            }
          }
        }
      }
    }

    bool sliceRoutedNative = false;
    if (!step.native && step.first == step.last && nativeExecutor_ != nullptr) {
      const NativeSlot& s0 = slots[step.first];
      if (s0.ident.opName == "matmul" && s0.wiring.numOutputs == 1 &&
          s0.wiring.outputSlotIndices != nullptr) {
        sd::LongType sliceRow = -1;
        if (s0.wiring.outputSlotIndices[0] >= 0 &&
            lookupOutputAxis1Slice(s0.wiring.outputSlotIndices[0], sliceRow)) {
          sliceRoutedNative = true;
        }
      }
    }
    if (step.native || sliceRoutedNative) {
      if (recordProfile) {
        for (int s = step.first; s <= step.last; ++s) {
          if (isSlotFrozenValid(s)) continue;
          const auto ts0 = std::chrono::steady_clock::now();
          const Status nativeStatus = nativeExecutor_(s, s);
          if (nativeStatus != Status::OK) {
            DSP_DIAG(EXECUTE, "TritonCpuGraphBackend: native slot [%d] of segment [%d-%d] failed with status %d",
                     s, seg.def.startSlot, seg.def.endSlot, static_cast<int>(nativeStatus));
            return nativeStatus;
          }
          const double us =
              std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();
          totalNativeUs += us;
          const std::string label = "native:" + slots[s].ident.opName;
          auto& agg = opAgg[label];
          agg.totalUs += us;
          if (us > agg.maxUs) agg.maxUs = us;
          ++agg.count;
          topSteps.push_back({label, s, s, us});
        }
      } else {
        int s = step.first;
        while (s <= step.last) {
          while (s <= step.last && isSlotFrozenValid(s)) ++s;
          if (s > step.last) break;
          const int runStart = s;
          while (s <= step.last && !isSlotFrozenValid(s)) ++s;
          const int runEnd = s - 1;
          const Status nativeStatus = nativeExecutor_(runStart, runEnd);
          if (nativeStatus != Status::OK) {
            DSP_DIAG(EXECUTE, "TritonCpuGraphBackend: native slots [%d-%d] of segment [%d-%d] failed with status %d",
                     runStart, runEnd, seg.def.startSlot, seg.def.endSlot, static_cast<int>(nativeStatus));
            return nativeStatus;
          }
        }
      }
      // A data-dependent slot the planner kept native wrote its own exact
      // extent (the native op sizes its output; there is no compaction scratch
      // to read back). A later compiled step was emitted for the grown extent,
      // so it is held to the same narrowed-operand check as a compiled
      // producer's consumers.
      for (int s = step.first; s <= step.last; ++s) {
        if (!slots[s].hasDynamicOutputSize()) continue;
        for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
          const int outputSlot = slots[s].wiring.outputSlotIndices[o];
          if (outputSlot >= 0) narrowedOutputs.push_back(outputSlot);
        }
      }
      continue;
    }
    bool stepComputeHeavy = false;
    bool stepHasMatmul = false;
    for (int s = step.first; s <= step.last; ++s) {
      const std::string& opName = slots[s].ident.opName;
      if (isComputeHeavyOp(opName)) {
        stepComputeHeavy = true;
      }
      if (opName == "matmul" || opName == "xw_plus_b" || opName == "ggml_qmatmul" || opName == "batchmatmul") {
        stepHasMatmul = true;
      }
    }
    for (size_t stageIndex = step.stageBegin; stageIndex < step.stageEnd; ++stageIndex) {
      const Status stageStatus = launchStage(compiledSeg->stages[stageIndex], stepComputeHeavy, stepHasMatmul);
      if (stageStatus != Status::OK) return stageStatus;
    }
    if (recordProfile) {
      const double us =
          std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      totalCompiledUs += us;
      std::string label = "compiled:";
      if (step.first == step.last) {
        label += slots[step.first].ident.opName;
      } else {
        label += slots[step.first].ident.opName + "+" + slots[step.last].ident.opName + "(" +
                 std::to_string(step.last - step.first + 1) + ")";
      }
      auto& agg = opAgg[label];
      agg.totalUs += us;
      if (us > agg.maxUs) agg.maxUs = us;
      ++agg.count;
      topSteps.push_back({label, step.first, step.last, us});
    }
    if (dynamicOutputResizer != nullptr) {
      const Status narrowStatus = narrowStepOutputs(step);
      if (narrowStatus != Status::OK) return narrowStatus;
    }
  }
  if (recordProfile) {
    const double sumUs = totalCompiledUs + totalNativeUs;
    DSP_DIAG(TIMING,
             "cpu_seg_profile SUMMARY seg=[%d-%d] steps=%zu total_ms=%.3f compiled_ms=%.3f (%.1f%%) native_ms=%.3f (%.1f%%)",
             seg.def.startSlot, seg.def.endSlot, compiledSeg->schedule.size(), sumUs / 1000.0,
             totalCompiledUs / 1000.0, sumUs > 0.0 ? 100.0 * totalCompiledUs / sumUs : 0.0,
             totalNativeUs / 1000.0, sumUs > 0.0 ? 100.0 * totalNativeUs / sumUs : 0.0);
    std::vector<std::pair<std::string, CpuOpAgg>> sorted(opAgg.begin(), opAgg.end());
    std::sort(sorted.begin(), sorted.end(),
              [](const auto& a, const auto& b) { return a.second.totalUs > b.second.totalUs; });
    for (size_t i = 0; i < std::min<size_t>(sorted.size(), 25); ++i) {
      const auto& kv = sorted[i];
      DSP_DIAG(TIMING, "cpu_seg_profile OP %-42s total_ms=%8.3f (%5.1f%%) count=%4d avg_us=%8.1f max_ms=%7.3f",
               kv.first.c_str(), kv.second.totalUs / 1000.0,
               sumUs > 0.0 ? 100.0 * kv.second.totalUs / sumUs : 0.0, kv.second.count,
               kv.second.totalUs / std::max(1, kv.second.count), kv.second.maxUs / 1000.0);
    }
    std::sort(topSteps.begin(), topSteps.end(), [](const auto& a, const auto& b) { return a.us > b.us; });
    for (size_t i = 0; i < std::min<size_t>(topSteps.size(), 20); ++i) {
      DSP_DIAG(TIMING, "cpu_seg_profile TOP[%zu] slots=[%d-%d] %-40s ms=%.3f", i, topSteps[i].first,
               topSteps[i].last, topSteps[i].label.c_str(), topSteps[i].us / 1000.0);
    }
  }

  // Publish every staged RUNTIME_STATE copy to its live generator now that the
  // whole segment executed successfully (RuntimeStateStaging::commit: "call
  // ONLY after the whole execution/segment ... has fully succeeded"). A
  // segment with no RUNTIME_STATE stage leaves `staging` empty; commit() on an
  // empty staging object is a no-op.
  staging.commit();
  // The whole segment executed: the first success is EXECUTED, a later run of the same program is CACHE_REUSED
  // (MlirCpuGraphBackend's rule), each published once.
  if (!compiledSeg->executionEvidencePublished->exchange(true)) {
    for (const auto& member : compiledSeg->evidenceMembers)
      kernelspec::recordCentralLaneEvidence(kernelspec::kEngineTriton, member,
                                            kernelspec::CentralLaneEvidenceStage::EXECUTED, compiledSeg->artifactIdentity);
  } else if (!compiledSeg->cacheEvidencePublished->exchange(true)) {
    for (const auto& member : compiledSeg->evidenceMembers)
      kernelspec::recordCentralLaneEvidence(kernelspec::kEngineTriton, member,
                                            kernelspec::CentralLaneEvidenceStage::CACHE_REUSED,
                                            compiledSeg->artifactIdentity);
  }
  return Status::OK;
}

// Stops sharing compiled programs with segments that compile from now on.
// Segments that already compiled keep the programs they own.
void TritonCpuGraphBackend::invalidateCache() {
  tritonCpuRangeTemplateEpoch().fetch_add(1, std::memory_order_acq_rel);
  std::unordered_map<SegmentCacheKey, std::shared_ptr<const CompiledSegment>, SegmentCacheKeyHash> drained;
  {
    std::lock_guard<std::mutex> lock(cacheMtx_);
    drained.swap(cache_);
    tritonCpuCacheLru().clear();
  }
}

thread_local GraphBackend::NativeSlotExecutor TritonCpuGraphBackend::nativeExecutor_ = nullptr;

void TritonCpuGraphBackend::setNativeSlotExecutor(NativeSlotExecutor executor) {
  nativeExecutor_ = std::move(executor);
}

void TritonCpuGraphBackend::clearNativeSlotExecutor() { nativeExecutor_ = nullptr; }

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON && HAVE_TRITON_CPU
