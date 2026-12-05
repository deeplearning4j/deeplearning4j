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
#include <execution/Threads.h>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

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

  // Total number of (batch, head) slices to process — parallelize over these
  auto numSlices = batch * heads;

  auto func = PRAGMA_THREADS_FOR {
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
  };

  samediff::Threads::parallel_for(func, 0, numSlices);
}

void kvScatter(NDArray* present, NDArray* output,
               LongType cachePos, LaunchContext* context) {
  BUILD_SINGLE_SELECTOR(present->dataType(), kvScatter_, (present, output, cachePos, context), SD_FLOAT_TYPES);
}

template <typename T>
static void kvScatterBatched_(const KvScatterEntry* entries, int numEntries) {
  // Compute total slices across all entries for a single parallel_for
  int totalSlices = 0;
  std::vector<int> sliceOffsets(numEntries + 1);
  sliceOffsets[0] = 0;
  for (int i = 0; i < numEntries; i++) {
    sliceOffsets[i + 1] = sliceOffsets[i] + static_cast<int>(entries[i].heads);
  }
  totalSlices = sliceOffsets[numEntries];

  auto func = PRAGMA_THREADS_FOR {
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
  };

  samediff::Threads::parallel_for(func, 0, totalSlices);
}

void kvScatterBatched(const KvScatterEntry* entries, int numEntries,
                       DataType dtype, LaunchContext* context) {
  if (numEntries == 0) return;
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
  auto func = PRAGMA_THREADS_FOR {
    for (auto row = start; row < stop; row++) {
      const LongType b = row / heads;
      const LongType h = row % heads;
      const W* s = src + b * ss0 + h * ss1 + lastPos * ss2;
      W* d = dst + b * ds0 + h * ds1 + pos * ds2;
      for (LongType i = 0; i < dim; i++) d[i * ds3] = s[i * ss3];
    }
  };
  samediff::Threads::parallel_for(func, 0, batch * heads);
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
                             const void* cachePosPtr, LaunchContext* context) {
    // newKv is BSHD [batch, seqKV, numKvHeads, headDim]
    auto batch = newKv->sizeAt(0);
    auto seqKV = newKv->sizeAt(1);
    auto numKvHeads = newKv->sizeAt(2);
    auto headDim = newKv->sizeAt(3);

    // pastKv is BHSD [batch, numKvHeads, maxSeqLen, headDim]
    auto pastMaxSeqLen = pastKv->sizeAt(2);

    // Read cache position from host pointer
    LongType cachePos = *reinterpret_cast<const LongType*>(cachePosPtr);

    const T* __restrict srcBuf = newKv->bufferAsT<T>();
    T* __restrict dstBuf = pastKv->bufferAsT<T>();

    // Total number of (batch, seqKV, head) slices to process
    auto numSlices = batch * seqKV * numKvHeads;

    auto func = PRAGMA_THREADS_FOR {
        for (auto slice = start; slice < stop; slice++) {
            auto bsh = slice;
            auto h = bsh % numKvHeads;
            bsh /= numKvHeads;
            auto s = bsh % seqKV;
            auto b = bsh / seqKV;

            // newKv BSHD offset
            auto srcOffset = b * seqKV * numKvHeads * headDim
                           + s * numKvHeads * headDim
                           + h * headDim;

            // pastKv BHSD offset
            auto dstOffset = b * numKvHeads * pastMaxSeqLen * headDim
                           + h * pastMaxSeqLen * headDim
                           + (cachePos + s) * headDim;

            const T* __restrict src = srcBuf + srcOffset;
            T* __restrict dst = dstBuf + dstOffset;

            PRAGMA_OMP_SIMD
            for (LongType d = 0; d < headDim; d++) {
                dst[d] = src[d];
            }
        }
    };

    samediff::Threads::parallel_for(func, 0, numSlices);
}

void kvInPlaceWrite(NDArray* pastKv, NDArray* newKv,
                     const void* cachePosPtr, LaunchContext* context) {
    // Whole-window admission: [cachePos, cachePos + rows) must fit the cache. The one window decode
    // (helpers/kv_window.h), shared with the device kernels, the op bodies and the plan's guard.
    const LongType cachePos = *reinterpret_cast<const LongType*>(cachePosPtr);
    const KvWindow window = describeKvWindow(KvWindowLayout::BHSD, pastKv, newKv->sizeAt(1));
    if (!window.admits(cachePos)) throwKernelStatus(window.refusal(cachePos));
    // A newKv without rows (a call that adds no key) writes nothing.
    if (newKv->lengthOf() == 0) return;
    // Auto-cast newKv to match cache dtype (e.g. FLOAT→HALF after FusedRoPE promotion).
    // Cache dtype is authoritative — it's the persistent storage format.
    NDArray* castBuf = nullptr;
    if (pastKv->dataType() != newKv->dataType()) {
        castBuf = newKv->cast(pastKv->dataType());
        newKv = castBuf;
    }
    BUILD_SINGLE_SELECTOR(newKv->dataType(), kvInPlaceWrite_,
                          (pastKv, newKv, cachePosPtr, context), SD_FLOAT_TYPES);
    delete castBuf;
}

// ═══════════════════════════════════════════════════════════════════════════════
// BSHD→BSHD in-place KV write (for dot_product_attention_v2)
// ═══════════════════════════════════════════════════════════════════════════════

template <typename T>
static void kvInPlaceWriteBSHD_(NDArray* cache, NDArray* newKv,
                                 const void* cachePosPtr, LaunchContext* context) {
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

    LongType cachePos = *reinterpret_cast<const LongType*>(cachePosPtr);

    const T* __restrict srcBuf = newKv->bufferAsT<T>();
    T* __restrict dstBuf = cache->bufferAsT<T>();

    auto numSlices = batch * seqKV;

    auto func = PRAGMA_THREADS_FOR {
        for (auto slice = start; slice < stop; slice++) {
            auto s = slice % seqKV;
            auto b = slice / seqKV;
            // kvInPlaceWriteBSHD admitted the whole window, so every row lands inside the cache.
            auto dstSeq = cachePos + s;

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

    samediff::Threads::parallel_for(func, 0, numSlices);
}

void kvInPlaceWriteBSHD(NDArray* cache, NDArray* newKv,
                         const void* cachePosPtr, LaunchContext* context) {
    // Whole-window admission: [cachePos, cachePos + rows) must fit the cache. The one window decode
    // (helpers/kv_window.h), shared with the device kernels, the op bodies and the plan's guard.
    const LongType cachePos = *reinterpret_cast<const LongType*>(cachePosPtr);
    const KvWindow window = describeKvWindow(KvWindowLayout::BSHD, cache, newKv->sizeAt(1));
    if (!window.admits(cachePos)) throwKernelStatus(window.refusal(cachePos));
    // A newKv without rows (a call that adds no key) writes nothing.
    if (newKv->lengthOf() == 0) return;
    // Auto-cast newKv to match cache dtype (e.g. FLOAT→HALF after FusedRoPE promotion).
    // Cache dtype is authoritative — it's the persistent storage format.
    NDArray* castBuf = nullptr;
    if (cache->dataType() != newKv->dataType()) {
        castBuf = newKv->cast(cache->dataType());
        newKv = castBuf;
    }
    BUILD_SINGLE_SELECTOR(newKv->dataType(), kvInPlaceWriteBSHD_,
                          (cache, newKv, cachePosPtr, context), SD_FLOAT_TYPES);
    delete castBuf;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
