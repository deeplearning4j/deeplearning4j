/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

#include <ops/declarable/helpers/kv_scatter.h>
#include <ops/declarable/helpers/kv_window.h>
#include <array/DataTypeUtils.h>
#include <graph/kernelspec/NativeFloatStorage.h>
#include <execution/Threads.h>
#include <system/Environment.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <helpers/cpu/x86_cpu_features.h>
#include <immintrin.h>
#endif

namespace sd {
namespace detail {
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {

template <typename Fn>
static void kvRunSpinOrParallel_(LongType workItems, size_t totalBytes, Fn&& fn) {
  if (workItems <= 1 || totalBytes <= 65536) {
    if (workItems > 0) fn(0, workItems);
    return;
  }
  const LongType envMax = std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
  const LongType physMax = std::min<LongType>(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->total / c->workers;
    const LongType rem = c->total % c->workers;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalBytes <= 1048576) {
    const int workers = static_cast<int>(
        std::min<LongType>({workItems, physMax, 8, std::max<LongType>(2, static_cast<LongType>(totalBytes / 32768))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int workers = static_cast<int>(
        std::min<LongType>({workItems, physMax, std::max<LongType>(2, static_cast<LongType>(totalBytes / 65536))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto func = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_tad(func, 0, workItems, 1, std::min<LongType>(workItems, physMax));
}

}  // namespace

template <typename T>
static void kvScatter_(NDArray* present, NDArray* output,
                          LongType cachePos, LaunchContext* context) {
  auto lastPos = present->sizeAt(2) - 1;
  auto batch = present->sizeAt(0);
  auto heads = present->sizeAt(1);
  auto dim = present->sizeAt(3);

  auto srcSeqLen = present->sizeAt(2);
  auto dstSeqLen = output->sizeAt(2);

  const T* __restrict srcBuf = present->bufferAsT<T>();
  T* __restrict dstBuf = output->bufferAsT<T>();

  // Total number of (batch, head) slices to process — inline for small decode writes, spin pool otherwise
  auto numSlices = batch * heads;
  kvRunSpinOrParallel_(numSlices, static_cast<size_t>(numSlices) * static_cast<size_t>(dim) * sizeof(T),
                       [&](LongType start, LongType stop) {
    for (auto slice = start; slice < stop; slice++) {
      auto b = slice / heads;
      auto h = slice % heads;

      auto srcOffset = b * heads * srcSeqLen * dim + h * srcSeqLen * dim + lastPos * dim;
      auto dstOffset = b * heads * dstSeqLen * dim + h * dstSeqLen * dim + cachePos * dim;

      const T* __restrict src = srcBuf + srcOffset;
      T* __restrict dst = dstBuf + dstOffset;

      PRAGMA_OMP_SIMD
      for (LongType d = 0; d < dim; d++) {
        dst[d] = src[d];
      }
    }
  });
}

void kvScatter(NDArray* present, NDArray* output,
               LongType cachePos, LaunchContext* context) {
  const DataType dtype = present->dataType();
  if (dtype == DataType::FLOAT8 || dtype == DataType::FLOAT8_E5M2) {
    kvScatter_<uint8_t>(present, output, cachePos, context);
    return;
  }
  BUILD_SINGLE_SELECTOR(dtype, kvScatter_, (present, output, cachePos, context), SD_FLOAT_TYPES);
}

template <typename T>
static void kvScatterBatched_(const KvScatterEntry* entries, int numEntries) {
  // Compute total slices across all entries
  int totalSlices = 0;
  size_t totalBytes = 0;
  std::vector<int> sliceOffsets(numEntries + 1);
  sliceOffsets[0] = 0;
  for (int i = 0; i < numEntries; i++) {
    sliceOffsets[i + 1] = sliceOffsets[i] + static_cast<int>(entries[i].heads);
    totalBytes += static_cast<size_t>(entries[i].heads) * static_cast<size_t>(entries[i].dim) * sizeof(T);
  }
  totalSlices = sliceOffsets[numEntries];

  kvRunSpinOrParallel_(totalSlices, totalBytes, [&](LongType start, LongType stop) {
    for (auto globalSlice = start; globalSlice < stop; globalSlice++) {
      // Binary search for the entry this slice belongs to
      int lo = 0, hi = numEntries - 1;
      while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (sliceOffsets[mid + 1] <= globalSlice) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      const KvScatterEntry& e = entries[lo];
      auto h = static_cast<LongType>(globalSlice - sliceOffsets[lo]);

      auto srcOffset = h * e.srcSeqLen * e.dim + e.lastPos * e.dim;
      auto dstOffset = h * e.dstSeqLen * e.dim + e.cachePos * e.dim;

      const T* __restrict src = reinterpret_cast<const T*>(e.srcPtr) + srcOffset;
      T* __restrict dst = reinterpret_cast<T*>(e.dstPtr) + dstOffset;

      PRAGMA_OMP_SIMD
      for (LongType d = 0; d < e.dim; d++) {
        dst[d] = src[d];
      }
    }
  });
}

void kvScatterBatched(const KvScatterEntry* entries, int numEntries,
                       DataType dtype, LaunchContext* context) {
  if (numEntries == 0) return;
  if (dtype == DataType::FLOAT8 || dtype == DataType::FLOAT8_E5M2) {
    kvScatterBatched_<uint8_t>(entries, numEntries);
    return;
  }
  BUILD_SINGLE_SELECTOR(dtype, kvScatterBatched_, (entries, numEntries), SD_FLOAT_TYPES);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Checked KV scatter at a caller-owned cache position (CPU)
// ═══════════════════════════════════════════════════════════════════════════════
//
// Same contract as the device backends: the position is range-checked against
// every static's sequence length; a failure records the first out-of-range
// (position, limit) in the status words instead of writing out of bounds. On
// the host the position is plain memory, so the check and the advance read it
// directly.

namespace {

template <typename W>
void kvCheckedCopy(NDArray* staticBuf, NDArray* present, LongType pos) {
  const LongType batch = present->sizeAt(0);
  const LongType heads = present->sizeAt(1);
  const LongType dim = present->sizeAt(3);
  const LongType lastPos = present->sizeAt(2) - 1;
  const LongType ss0 = present->strideAt(0), ss1 = present->strideAt(1), ss2 = present->strideAt(2),
                 ss3 = present->strideAt(3);
  const LongType ds0 = staticBuf->strideAt(0), ds1 = staticBuf->strideAt(1), ds2 = staticBuf->strideAt(2),
                 ds3 = staticBuf->strideAt(3);
  const W* src = reinterpret_cast<const W*>(present->buffer());
  W* dst = reinterpret_cast<W*>(staticBuf->buffer());
  const LongType rows = batch * heads;
  kvRunSpinOrParallel_(rows, static_cast<size_t>(rows) * static_cast<size_t>(dim) * sizeof(W),
                       [&](LongType start, LongType stop) {
    for (auto row = start; row < stop; row++) {
      const LongType b = row / heads;
      const LongType h = row % heads;
      const W* s = src + b * ss0 + h * ss1 + lastPos * ss2;
      W* d = dst + b * ds0 + h * ds1 + pos * ds2;
      if (ss3 == 1 && ds3 == 1) {
        std::memcpy(d, s, static_cast<size_t>(dim) * sizeof(W));
      } else {
        for (LongType i = 0; i < dim; i++) d[i * ds3] = s[i * ss3];
      }
    }
  });
}

void kvCheckedCopyAny(NDArray* staticBuf, NDArray* present, LongType pos) {
  switch (DataTypeUtils::sizeOf(staticBuf->dataType())) {
    case 1: kvCheckedCopy<uint8_t>(staticBuf, present, pos); break;
    case 2: kvCheckedCopy<uint16_t>(staticBuf, present, pos); break;
    case 4: kvCheckedCopy<uint32_t>(staticBuf, present, pos); break;
    case 8: kvCheckedCopy<uint64_t>(staticBuf, present, pos); break;
    default:
      THROW_EXCEPTION("kv_scatter: unsupported element size for the checked scatter");
  }
}

void kvRecordOutOfRange(int32_t* words, LongType pos, LongType limit) {
  if (words[0] != KV_SCATTER_STATUS_OK) return;  // first failure is sticky
  const auto upos = static_cast<uint64_t>(pos);
  const auto ulim = static_cast<uint64_t>(limit);
  words[0] = KV_SCATTER_STATUS_POSITION_OUT_OF_RANGE;
  words[1] = static_cast<int32_t>(static_cast<uint32_t>(upos & 0xffffffffull));
  words[2] = static_cast<int32_t>(static_cast<uint32_t>(upos >> 32));
  words[3] = static_cast<int32_t>(static_cast<uint32_t>(ulim & 0xffffffffull));
  words[4] = static_cast<int32_t>(static_cast<uint32_t>(ulim >> 32));
}

void kvCheckedScatterHost(LongType pos, int32_t* words, NDArray** statics, NDArray** presents, int numPairs) {
  for (int i = 0; i < numPairs; ++i) {
    const LongType limit = statics[i]->sizeAt(2);
    if (pos < 0 || pos >= limit) {
      kvRecordOutOfRange(words, pos, limit);
      continue;
    }
    kvCheckedCopyAny(statics[i], presents[i], pos);
  }
}

}  // namespace

void kvScatterDynamic(NDArray* position, NDArray* status, NDArray** statics, NDArray** presents, int numPairs,
                      LaunchContext* context) {
  const LongType pos = *reinterpret_cast<const LongType*>(position->buffer());
  kvCheckedScatterHost(pos, reinterpret_cast<int32_t*>(status->buffer()), statics, presents, numPairs);
}

void kvScatterAdvance(NDArray* position, LaunchContext* context) {
  *reinterpret_cast<LongType*>(position->buffer()) += 1;
}

struct KvScatterRuntime {
  LongType* position = nullptr;
  int32_t words[KV_SCATTER_STATUS_WORDS] = {0, 0, 0, 0, 0};
  std::mutex mutex;
};

KvScatterRuntime* kvScatterRuntimeCreate(LongType* position, LaunchContext* context, std::string& error,
                                         const graph::GraphCompilationPolicy& policy) {
  if (position == nullptr) {
    error = "kv scatter position pointer is null";
    return nullptr;
  }
  if (reinterpret_cast<uintptr_t>(position) % alignof(LongType) != 0) {
    error = "kv scatter position pointer is not 8-byte aligned";
    return nullptr;
  }
  auto* runtime = new KvScatterRuntime();
  runtime->position = position;
  return runtime;
}

void kvScatterRuntimeDestroy(KvScatterRuntime* runtime) { delete runtime; }

void kvScatterRuntimeScatter(KvScatterRuntime* runtime, NDArray** statics, NDArray** presents, int numPairs,
                             LaunchContext* context) {
  std::lock_guard<std::mutex> lock(runtime->mutex);
  kvCheckedScatterHost(*runtime->position, runtime->words, statics, presents, numPairs);
  *runtime->position += 1;
}

bool kvScatterRuntimePoll(KvScatterRuntime* runtime, KvScatterStatusReport& report) {
  std::lock_guard<std::mutex> lock(runtime->mutex);
  report = decodeKernelStatus(runtime->words);
  return report.code != KV_SCATTER_STATUS_OK;
}

void kvScatterRuntimeReset(KvScatterRuntime* runtime, LongType position, LaunchContext* context) {
  std::lock_guard<std::mutex> lock(runtime->mutex);
  *runtime->position = position;
  for (int i = 0; i < KV_SCATTER_STATUS_WORDS; ++i) runtime->words[i] = 0;
}

LongType kvScatterRuntimeRead(KvScatterRuntime* runtime, LaunchContext* context, KvScatterStatusReport& report) {
  std::lock_guard<std::mutex> lock(runtime->mutex);
  report = decodeKernelStatus(runtime->words);
  return *runtime->position;
}

// ═══════════════════════════════════════════════════════════════════════════════
// In-place KV write (CPU): write newKv at cache_position into pastKv
// ═══════════════════════════════════════════════════════════════════════════════

template <typename T>
static void kvInPlaceWrite_(NDArray* pastKv, NDArray* newKv,
                             const void* cachePosPtr, LaunchContext* context,
                             LongType cachePosBatchStride) {
    // newKv is BSHD [batch, seqKV, numKvHeads, headDim]
    auto batch = newKv->sizeAt(0);
    auto seqKV = newKv->sizeAt(1);
    auto numKvHeads = newKv->sizeAt(2);
    auto headDim = newKv->sizeAt(3);

    const LongType* cachePosArr = reinterpret_cast<const LongType*>(cachePosPtr);

    const T* __restrict srcBuf = newKv->bufferAsT<T>();
    T* __restrict dstBuf = pastKv->bufferAsT<T>();

    // Partition along (batch, numKvHeads, seqChunk) so every worker writes sequentially
    // through contiguous BHSD destination rows without per-slice integer division or
    // head-interleaved strided write-combining stalls.
    const LongType totalElems = batch * seqKV * numKvHeads * headDim;
    const LongType totalHeads = batch * numKvHeads;
    const size_t rowBytes = static_cast<size_t>(headDim) * sizeof(T);
    const LongType srcBatchStride = newKv->strideAt(0);
    const LongType srcSeqStride = newKv->strideAt(1);
    const LongType srcHeadStride = newKv->strideAt(2);
    const LongType srcDimStride = newKv->strideAt(3);
    const LongType dstBatchStride = pastKv->strideAt(0);
    const LongType dstHeadStride = pastKv->strideAt(1);
    const LongType dstSeqStride = pastKv->strideAt(2);
    const LongType dstDimStride = pastKv->strideAt(3);
    const bool contigDim = (srcDimStride == 1 && dstDimStride == 1);

    auto copyHeadRange = [&](LongType bh, LongType sStart, LongType sStop) {
        const LongType b = bh / numKvHeads;
        const LongType h = bh % numKvHeads;
        const LongType cachePos = cachePosArr[b * cachePosBatchStride];
        const T* srcHead = srcBuf + b * srcBatchStride + h * srcHeadStride;
        T* dstHead = dstBuf + b * dstBatchStride + h * dstHeadStride + cachePos * dstSeqStride;
        if (contigDim) {
            for (LongType s = sStart; s < sStop; ++s) {
                std::memcpy(dstHead + s * dstSeqStride, srcHead + s * srcSeqStride, rowBytes);
            }
        } else {
            for (LongType s = sStart; s < sStop; ++s) {
                const T* srcRow = srcHead + s * srcSeqStride;
                T* dstRow = dstHead + s * dstSeqStride;
                for (LongType d = 0; d < headDim; ++d) {
                    dstRow[d * dstDimStride] = srcRow[d * srcDimStride];
                }
            }
        }
    };

    if (totalElems <= 4096 || (totalHeads <= 1 && seqKV <= 64)) {
        for (LongType bh = 0; bh < totalHeads; ++bh) {
            copyHeadRange(bh, 0, seqKV);
        }
    } else {
        const LongType maxThreads = std::min<LongType>(
            16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
        const LongType seqChunk = (totalHeads >= maxThreads) ? seqKV : std::max<LongType>(64, (seqKV + maxThreads - 1) / maxThreads);
        const LongType chunksPerHead = (seqKV + seqChunk - 1) / seqChunk;
        const LongType totalTasks = totalHeads * chunksPerHead;
        const LongType numThreads = std::min<LongType>(maxThreads, totalTasks);
        const int nW = static_cast<int>(numThreads);
        bool ranSpin = false;
        if (nW >= 2 && nW <= sd::detail::cpuWideSpinPoolMaxThreads()) {
            struct KvWideCtx {
                decltype(&copyHeadRange) fn;
                LongType totalTasks;
                LongType chunksPerHead;
                LongType seqChunk;
                LongType seqKV;
                int workers;
            } wctx{&copyHeadRange, totalTasks, chunksPerHead, seqChunk, seqKV, nW};
            auto spinFn = +[](int tid, void* raw) {
                auto* c = static_cast<KvWideCtx*>(raw);
                const LongType t0 = (static_cast<LongType>(tid) * c->totalTasks) / c->workers;
                const LongType t1 = (static_cast<LongType>(tid + 1) * c->totalTasks) / c->workers;
                for (LongType task = t0; task < t1; ++task) {
                    const LongType bh = task / c->chunksPerHead;
                    const LongType ch = task % c->chunksPerHead;
                    const LongType s0 = ch * c->seqChunk;
                    const LongType s1 = (s0 + c->seqChunk < c->seqKV) ? (s0 + c->seqChunk) : c->seqKV;
                    (*c->fn)(bh, s0, s1);
                }
            };
            ranSpin = sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &wctx);
        }
        if (!ranSpin) {
            auto func = PRAGMA_THREADS_FOR {
                for (LongType task = start; task < stop; task += increment) {
                    const LongType bh = task / chunksPerHead;
                    const LongType c = task % chunksPerHead;
                    const LongType s0 = c * seqChunk;
                    const LongType s1 = (s0 + seqChunk < seqKV) ? (s0 + seqChunk) : seqKV;
                    copyHeadRange(bh, s0, s1);
                }
            };
            samediff::Threads::parallel_tad(func, 0, totalTasks, 1, numThreads);
        }
    }
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
static bool kvCpuHasAvx2F16c_() {
  static const bool supported = []() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && cpuSupportsF16c();
  }();
  return supported;
}

static __attribute__((target("avx2,f16c"))) void kvCvtF32ToF16Avx2_(uint16_t* dst, const float* src, LongType n) {
  const LongType full = n - (n % 8);
  for (LongType i = 0; i < full; i += 8) {
    __m256 sv = _mm256_loadu_ps(src + i);
    __m128i dh = _mm256_cvtps_ph(sv, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), dh);
  }
  for (LongType i = full; i < n; ++i) {
    __m128 sv = _mm_set_ss(src[i]);
    __m128i dh = _mm_cvtps_ph(sv, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    dst[i] = static_cast<uint16_t>(_mm_cvtsi128_si32(dh));
  }
}

static __attribute__((target("avx2,f16c"))) void kvCvtF16ToF32Avx2_(float* dst, const uint16_t* src, LongType n) {
  const LongType full = n - (n % 8);
  for (LongType i = 0; i < full; i += 8) {
    __m128i sh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(sh));
  }
  for (LongType i = full; i < n; ++i) {
    dst[i] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(src[i]))));
  }
}

static __attribute__((target("avx2,f16c"))) void kvCvtBF16ToF32Avx2_(float* dst, const uint16_t* src, LongType n) {
  const LongType full = n - (n % 8);
  for (LongType i = 0; i < full; i += 8) {
    __m128i sb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(sb), 16)));
  }
  for (LongType i = full; i < n; ++i) {
    uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
    std::memcpy(dst + i, &bits, sizeof(float));
  }
}
#endif

template <typename SrcT, typename DstT>
static void kvConvertRow_(DstT* __restrict dst, const SrcT* __restrict src, LongType n) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
  if (kvCpuHasAvx2F16c_()) {
    if constexpr (std::is_same<SrcT, float>::value && std::is_same<DstT, float16>::value) {
      kvCvtF32ToF16Avx2_(reinterpret_cast<uint16_t*>(dst), src, n);
      return;
    } else if constexpr (std::is_same<SrcT, float16>::value && std::is_same<DstT, float>::value) {
      kvCvtF16ToF32Avx2_(dst, reinterpret_cast<const uint16_t*>(src), n);
      return;
    } else if constexpr (std::is_same<SrcT, bfloat16>::value && std::is_same<DstT, float>::value) {
      kvCvtBF16ToF32Avx2_(dst, reinterpret_cast<const uint16_t*>(src), n);
      return;
    }
  }
#endif
  PRAGMA_OMP_SIMD
  for (LongType i = 0; i < n; ++i) {
    dst[i] = static_cast<DstT>(src[i]);
  }
}

template <typename SrcT, typename DstT>
static void kvInPlaceWriteCast_(NDArray* pastKv, NDArray* newKv, const void* cachePosPtr,
                                LongType cachePosBatchStride) {
  auto batch = newKv->sizeAt(0);
  auto seqKV = newKv->sizeAt(1);
  auto numKvHeads = newKv->sizeAt(2);
  auto headDim = newKv->sizeAt(3);
  auto pastMaxSeqLen = pastKv->sizeAt(2);
  const LongType* cachePosArr = reinterpret_cast<const LongType*>(cachePosPtr);
  const SrcT* __restrict srcBuf = newKv->bufferAsT<SrcT>();
  DstT* __restrict dstBuf = pastKv->bufferAsT<DstT>();
  const LongType totalElems = batch * seqKV * numKvHeads * headDim;
  const LongType totalHeads = batch * numKvHeads;
  const LongType srcSeqStride = numKvHeads * headDim;
  const LongType srcBatchStride = seqKV * srcSeqStride;
  const LongType dstHeadStride = pastMaxSeqLen * headDim;
  const LongType dstBatchStride = numKvHeads * dstHeadStride;

  auto copyHeadRange = [&](LongType bh, LongType sStart, LongType sStop) {
    const LongType b = bh / numKvHeads;
    const LongType h = bh % numKvHeads;
    const LongType cachePos = cachePosArr[b * cachePosBatchStride];
    const SrcT* srcHead = srcBuf + b * srcBatchStride + h * headDim;
    DstT* dstHead = dstBuf + b * dstBatchStride + h * dstHeadStride + cachePos * headDim;
    for (LongType s = sStart; s < sStop; ++s) {
      kvConvertRow_<SrcT, DstT>(dstHead + s * headDim, srcHead + s * srcSeqStride, headDim);
    }
  };

  if (totalElems <= 16384 || (totalHeads <= 1 && seqKV <= 64)) {
    for (LongType bh = 0; bh < totalHeads; ++bh) {
      copyHeadRange(bh, 0, seqKV);
    }
  } else {
    const int maxThreads = std::max(1, sd::Environment::getInstance().maxMasterThreads());
    const int numThreads = std::min<int>(maxThreads, 16);
    const LongType seqChunks = (totalHeads < numThreads && seqKV >= 16)
                                   ? std::min<LongType>(seqKV, (numThreads + totalHeads - 1) / totalHeads)
                                   : 1;
    const LongType seqChunk = (seqKV + seqChunks - 1) / seqChunks;
    const LongType totalTasks = totalHeads * seqChunks;
    kvRunSpinOrParallel_(totalTasks, static_cast<size_t>(totalElems) * sizeof(DstT), [&](LongType start, LongType stop) {
      for (auto task = start; task < stop; ++task) {
        const LongType bh = task / seqChunks;
        const LongType chunkIdx = task % seqChunks;
        const LongType s0 = chunkIdx * seqChunk;
        if (s0 >= seqKV) continue;
        const LongType s1 = (s0 + seqChunk < seqKV) ? (s0 + seqChunk) : seqKV;
        copyHeadRange(bh, s0, s1);
      }
    });
  }
}

void kvInPlaceWrite(NDArray* pastKv, NDArray* newKv,
                     const void* cachePosPtr, LaunchContext* context,
                     LongType cachePosBatchStride) {
    // Whole-window admission: [cachePos, cachePos + rows) must fit the cache for every batch lane.
    const LongType* cachePosArr = reinterpret_cast<const LongType*>(cachePosPtr);
    const KvWindow window = describeKvWindow(KvWindowLayout::BHSD, pastKv, newKv->sizeAt(1));
    const LongType checkCount = cachePosBatchStride != 0 ? newKv->sizeAt(0) : 1;
    for (LongType b = 0; b < checkCount; ++b) {
      const LongType cp = cachePosArr[b * cachePosBatchStride];
      if (!window.admits(cp)) throwKernelStatus(window.refusal(cp));
    }
    // A newKv without rows (a call that adds no key) writes nothing.
    if (newKv->lengthOf() == 0) return;
    if (pastKv->dataType() == newKv->dataType()) {
      BUILD_SINGLE_SELECTOR(newKv->dataType(), kvInPlaceWrite_,
                            (pastKv, newKv, cachePosPtr, context, cachePosBatchStride), SD_FLOAT_TYPES);
      return;
    }
    if (newKv->ordering() == 'c' && !newKv->isView() &&
        pastKv->ordering() == 'c' && !pastKv->isView() &&
        kernelspec::isNativeFloatStorage(newKv->dataType()) &&
        kernelspec::isNativeFloatStorage(pastKv->dataType())) {
      BUILD_DOUBLE_SELECTOR(newKv->dataType(), pastKv->dataType(), kvInPlaceWriteCast_,
                            (pastKv, newKv, cachePosPtr, cachePosBatchStride), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
      return;
    }
    // Fallback auto-cast for views or non-standard float types.
    NDArray* castBuf = newKv->cast(pastKv->dataType());
    BUILD_SINGLE_SELECTOR(castBuf->dataType(), kvInPlaceWrite_,
                          (pastKv, castBuf, cachePosPtr, context, cachePosBatchStride), SD_FLOAT_TYPES);
    delete castBuf;
}

// ═══════════════════════════════════════════════════════════════════════════════
// BSHD→BSHD in-place KV write (for dot_product_attention_v2)
// ═══════════════════════════════════════════════════════════════════════════════

template <typename SrcT, typename DstT>
static void kvInPlaceWriteBSHDCast_(NDArray* cache, NDArray* newKv, const void* cachePosPtr,
                                    LongType cachePosBatchStride) {
  auto batch = newKv->sizeAt(0);
  auto seqKV = newKv->sizeAt(1);
  bool rank4 = newKv->rankOf() == 4;
  LongType outerDim = newKv->sizeAt(2);
  LongType innerDim = rank4 ? newKv->sizeAt(3) : 1;
  LongType innerSize = outerDim * innerDim;

  LongType srcStride0 = newKv->strideAt(0);
  LongType srcStride1 = newKv->strideAt(1);
  LongType srcStride2 = newKv->strideAt(2);
  LongType srcStride3 = rank4 ? newKv->strideAt(3) : 0;
  LongType dstStride0 = cache->strideAt(0);
  LongType dstStride1 = cache->strideAt(1);
  LongType dstStride2 = cache->strideAt(2);
  LongType dstStride3 = rank4 ? cache->strideAt(3) : 0;

  const LongType* cachePosArr = reinterpret_cast<const LongType*>(cachePosPtr);

  const SrcT* __restrict srcBuf = newKv->bufferAsT<SrcT>();
  DstT* __restrict dstBuf = cache->bufferAsT<DstT>();

  auto numSlices = batch * seqKV;
  const bool contigSlice =
      (!rank4 && srcStride2 == 1 && dstStride2 == 1) ||
      (rank4 && srcStride3 == 1 && dstStride3 == 1 &&
       (outerDim <= 1 || (srcStride2 == innerDim && dstStride2 == innerDim)));

  auto runSlices = [&](LongType sStart, LongType sStop) {
    if (contigSlice) {
      for (LongType slice = sStart; slice < sStop; ++slice) {
        auto s = slice % seqKV;
        auto b = slice / seqKV;
        auto dstSeq = cachePosArr[b * cachePosBatchStride] + s;
        kvConvertRow_<SrcT, DstT>(dstBuf + b * dstStride0 + dstSeq * dstStride1,
                                  srcBuf + b * srcStride0 + s * srcStride1, innerSize);
      }
      return;
    }
    for (LongType slice = sStart; slice < sStop; ++slice) {
      auto s = slice % seqKV;
      auto b = slice / seqKV;
      auto dstSeq = cachePosArr[b * cachePosBatchStride] + s;
      PRAGMA_OMP_SIMD
      for (LongType i = 0; i < innerSize; ++i) {
        LongType outer = i / innerDim;
        LongType inner = i - outer * innerDim;
        LongType srcOffset = b * srcStride0 + s * srcStride1 + outer * srcStride2 + inner * srcStride3;
        LongType dstOffset = b * dstStride0 + dstSeq * dstStride1 + outer * dstStride2 + inner * dstStride3;
        dstBuf[dstOffset] = static_cast<DstT>(srcBuf[srcOffset]);
      }
    }
  };

  kvRunSpinOrParallel_(numSlices, static_cast<size_t>(numSlices) * static_cast<size_t>(innerSize) * sizeof(DstT),
                       runSlices);
}

template <typename T>
static void kvInPlaceWriteBSHD_(NDArray* cache, NDArray* newKv,
                                 const void* cachePosPtr, LaunchContext* context,
                                 LongType cachePosBatchStride) {
    auto batch = newKv->sizeAt(0);
    auto seqKV = newKv->sizeAt(1);
    bool rank4 = newKv->rankOf() == 4;
    LongType outerDim = newKv->sizeAt(2);
    LongType innerDim = rank4 ? newKv->sizeAt(3) : 1;
    LongType innerSize = outerDim * innerDim;

    LongType srcStride0 = newKv->strideAt(0);
    LongType srcStride1 = newKv->strideAt(1);
    LongType srcStride2 = newKv->strideAt(2);
    LongType srcStride3 = rank4 ? newKv->strideAt(3) : 0;
    LongType dstStride0 = cache->strideAt(0);
    LongType dstStride1 = cache->strideAt(1);
    LongType dstStride2 = cache->strideAt(2);
    LongType dstStride3 = rank4 ? cache->strideAt(3) : 0;

    const LongType* cachePosArr = reinterpret_cast<const LongType*>(cachePosPtr);

    const T* __restrict srcBuf = newKv->bufferAsT<T>();
    T* __restrict dstBuf = cache->bufferAsT<T>();

    auto numSlices = batch * seqKV;
    const bool contigSlice =
        (!rank4 && srcStride2 == 1 && dstStride2 == 1) ||
        (rank4 && srcStride3 == 1 && dstStride3 == 1 &&
         (outerDim <= 1 || (srcStride2 == innerDim && dstStride2 == innerDim)));

    auto runSlices = [&](LongType sStart, LongType sStop) {
        if (contigSlice) {
            const size_t sliceBytes = static_cast<size_t>(innerSize) * sizeof(T);
            for (LongType slice = sStart; slice < sStop; slice++) {
                auto s = slice % seqKV;
                auto b = slice / seqKV;
                auto dstSeq = cachePosArr[b * cachePosBatchStride] + s;
                std::memcpy(dstBuf + b * dstStride0 + dstSeq * dstStride1,
                            srcBuf + b * srcStride0 + s * srcStride1, sliceBytes);
            }
            return;
        }
        for (LongType slice = sStart; slice < sStop; slice++) {
            auto s = slice % seqKV;
            auto b = slice / seqKV;
            // kvInPlaceWriteBSHD admitted the whole window, so every row lands inside the cache.
            auto dstSeq = cachePosArr[b * cachePosBatchStride] + s;

            PRAGMA_OMP_SIMD
            for (LongType i = 0; i < innerSize; i++) {
                LongType outer = i / innerDim;
                LongType inner = i - outer * innerDim;
                LongType srcOffset = b * srcStride0 + s * srcStride1
                                    + outer * srcStride2 + inner * srcStride3;
                LongType dstOffset = b * dstStride0 + dstSeq * dstStride1
                                    + outer * dstStride2 + inner * dstStride3;
                dstBuf[dstOffset] = srcBuf[srcOffset];
            }
        }
    };

    kvRunSpinOrParallel_(numSlices, static_cast<size_t>(numSlices) * static_cast<size_t>(innerSize) * sizeof(T),
                         runSlices);
}

void kvInPlaceWriteBSHD(NDArray* cache, NDArray* newKv,
                         const void* cachePosPtr, LaunchContext* context,
                         LongType cachePosBatchStride) {
    // Whole-window admission: [cachePos, cachePos + rows) must fit the cache for every batch lane.
    const LongType* cachePosArr = reinterpret_cast<const LongType*>(cachePosPtr);
    const KvWindow window = describeKvWindow(KvWindowLayout::BSHD, cache, newKv->sizeAt(1));
    const LongType checkCount = cachePosBatchStride != 0 ? newKv->sizeAt(0) : 1;
    for (LongType b = 0; b < checkCount; ++b) {
      const LongType cp = cachePosArr[b * cachePosBatchStride];
      if (!window.admits(cp)) throwKernelStatus(window.refusal(cp));
    }
    // A newKv without rows (a call that adds no key) writes nothing.
    if (newKv->lengthOf() == 0) return;
    if (cache->dataType() == newKv->dataType()) {
      BUILD_SINGLE_SELECTOR(newKv->dataType(), kvInPlaceWriteBSHD_,
                            (cache, newKv, cachePosPtr, context, cachePosBatchStride), SD_FLOAT_TYPES);
      return;
    }
    if (kernelspec::isNativeFloatStorage(newKv->dataType()) &&
        kernelspec::isNativeFloatStorage(cache->dataType())) {
      BUILD_DOUBLE_SELECTOR(newKv->dataType(), cache->dataType(), kvInPlaceWriteBSHDCast_,
                            (cache, newKv, cachePosPtr, cachePosBatchStride), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
      return;
    }
    // Fallback auto-cast for non-standard float types.
    NDArray* castBuf = newKv->cast(cache->dataType());
    BUILD_SINGLE_SELECTOR(castBuf->dataType(), kvInPlaceWriteBSHD_,
                          (cache, castBuf, cachePosPtr, context, cachePosBatchStride), SD_FLOAT_TYPES);
    delete castBuf;
}

void kvInPlaceWritePair(NDArray* pastK, NDArray* newK,
                        NDArray* pastV, NDArray* newV,
                        const void* cachePosPtr, LaunchContext* context,
                        LongType cachePosBatchStride) {
    kvInPlaceWrite(pastK, newK, cachePosPtr, context, cachePosBatchStride);
    kvInPlaceWrite(pastV, newV, cachePosPtr, context, cachePosBatchStride);
}

void kvInPlaceWriteBSHDPair(NDArray* cacheK, NDArray* newK,
                            NDArray* cacheV, NDArray* newV,
                            const void* cachePosPtr, LaunchContext* context,
                            LongType cachePosBatchStride) {
    kvInPlaceWriteBSHD(cacheK, newK, cachePosPtr, context, cachePosBatchStride);
    kvInPlaceWriteBSHD(cacheV, newV, cachePosPtr, context, cachePosBatchStride);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
