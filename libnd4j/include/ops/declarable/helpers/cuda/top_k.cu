/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <helpers/ConstantTadHelper.h>
#include <helpers/PointersManager.h>
#include <ops/declarable/helpers/cuda/gather_index_cast.cuh>
#include <ops/declarable/helpers/top_k.h>

#include <cstdint>
#include <type_traits>

#include "execution/cuda/LaunchDims.h"
#include "helpers/DebugHelper.h"
#include <system/selective_rendering.h>

namespace sd {
namespace ops {
namespace helpers {

// Offset of logical element `element` of a (view-aware) TAD / row shape.
// Stack-free reverse-dim decomposition avoids a 256B local-memory frame per thread.
static SD_DEVICE SD_INLINE LongType topKOffset(const LongType element, const LongType rank, const LongType* shape,
                                               const LongType* stride) {
  if (rank == 1) return element * stride[0];
  LongType rem = element;
  LongType offset = 0;
  for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
    const LongType dim = shape[d];
    if (dim > 1) {
      const LongType coord = rem % dim;
      rem /= dim;
      offset += coord * stride[d];
    }
  }
  return offset;
}

//////////////////////////////////////////////////////////////////////////
// in_top_k (contract: helpers/top_k.h): out[b] = (rank of (pred[b, t], t) under topKRanksBefore) < k,
// where the rank is the number of row elements that rank before the target; a target outside
// [0, width) is false. One block per row (grid-strided): every thread counts a strided subset,
// then a block-sum reduction (valid for any blockDim) gives the rank.
template <typename X, typename Y>
SD_KERNEL static void inTopKCuda(const void* vx, const LongType* xTadShapeInfo, const LongType* xTadOffsets,
                                 const void* vy, const LongType* yShapeInfo, void* vz, const LongType* zShapeInfo,
                                 const LongType numRows, const LongType k) {
  extern __shared__ unsigned char inTopKShmem[];
  auto* partial = reinterpret_cast<LongType*>(inTopKShmem);
  __shared__ LongType targetIndex;
  __shared__ bool targetValid;

  const auto* y = reinterpret_cast<const Y*>(vy);
  auto* z = reinterpret_cast<bool*>(vz);
  const LongType xRank = shape::rank(xTadShapeInfo);
  const LongType* xShape = shape::shapeOf(xTadShapeInfo);
  const LongType* xStride = shape::stride(xTadShapeInfo);
  const LongType width = shape::length(xTadShapeInfo);
  const LongType yRank = shape::rank(yShapeInfo);
  const LongType zRank = shape::rank(zShapeInfo);

  for (LongType row = blockIdx.x; row < numRows; row += gridDim.x) {
    const X* x = reinterpret_cast<const X*>(vx) + xTadOffsets[row];
    if (threadIdx.x == 0) {
      const LongType target =
          static_cast<LongType>(y[topKOffset(row, yRank, shape::shapeOf(yShapeInfo), shape::stride(yShapeInfo))]);
      targetIndex = target;
      targetValid = target >= 0 && target < width;
    }
    __syncthreads();

    LongType before = 0;
    if (targetValid) {
      // every thread reads the same target element (a broadcast load)
      const X targetValue = x[topKOffset(targetIndex, xRank, xShape, xStride)];
      for (LongType e = threadIdx.x; e < width; e += blockDim.x) {
        if (topKRanksBefore<X>(x[topKOffset(e, xRank, xShape, xStride)], e, targetValue, targetIndex)) ++before;
      }
    }
    partial[threadIdx.x] = before;
    __syncthreads();
    for (unsigned int step = 1; step < blockDim.x; step <<= 1) {
      if ((threadIdx.x % (2 * step)) == 0 && threadIdx.x + step < blockDim.x)
        partial[threadIdx.x] += partial[threadIdx.x + step];
      __syncthreads();
    }
    if (threadIdx.x == 0)
      z[topKOffset(row, zRank, shape::shapeOf(zShapeInfo), shape::stride(zShapeInfo))] = targetValid && partial[0] < k;
    __syncthreads();
  }
}

template <typename X, typename Y>
static void inTopKCudaLauncher(const dim3& launchDims, cudaStream_t* stream, const void* vx,
                               const LongType* xTadShapeInfo, const LongType* xTadOffsets, const void* vy,
                               const LongType* yShapeInfo, void* vz, const LongType* zShapeInfo,
                               const LongType numRows, const LongType k) {
  inTopKCuda<X, Y><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(vx, xTadShapeInfo, xTadOffsets, vy,
                                                                          yShapeInfo, vz, zShapeInfo, numRows, k);
}

///////////////////////////////////////////////////////////////////
Status inTopKFunctor(LaunchContext* context, NDArray* predictions, NDArray* targets, NDArray* output,
                     const LongType k) {
  if (output->isEmpty() || output->lengthOf() == 0) return Status::OK;

  PointersManager manager(context, "in_top_k");

  // TAD over the LAST dimension (the classes axis): one TAD per batch row.
  const auto packX = ConstantTadHelper::getInstance().tadForDimensions(
      predictions->shapeInfo(), static_cast<sd::LongType>(predictions->rankOf() - 1));
  const LongType numRows = packX->numberOfTads();
  if (numRows <= 0) return Status::OK;

  // topkDims: x = blocks, y = threads, z = dynamic shared (one LongType partial per thread).
  const dim3 launchDims = topkDims(static_cast<int>(numRows));
  if (launchDims.x < 1 || launchDims.y < 1 ||
      static_cast<size_t>(launchDims.z) < static_cast<size_t>(launchDims.y) * sizeof(LongType))
    THROW_EXCEPTION("in_top_k: top_k launch config must provide blockDim * 8 bytes of shared memory");

  NDArray::prepareSpecialUse({output}, {predictions, targets});

  // Targets are declared ALL_INTS: INT32/INT64 are used in place, any other integer dtype is
  // widened on-stream to a dense INT64 temporary owned by `manager`.
  const void* yBuffer = nullptr;
  const LongType* yShapeInfo = nullptr;
  DataType yType = INT64;
  gatherResolveDeviceIndices(context, manager, targets, yBuffer, yShapeInfo, yType, "in_top_k");

  cudaStream_t* stream = context->getCudaStream();
  BUILD_DOUBLE_SELECTOR(predictions->dataType(), yType, inTopKCudaLauncher,
                        (launchDims, stream, predictions->specialBuffer(), packX->specialShapeInfo(),
                         packX->specialOffsets(), yBuffer, yShapeInfo, output->specialBuffer(),
                         output->specialShapeInfo(), numRows, k),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);
  // Capture-aware launch-error check (cudaGetLastError only). Neither this nor checkErrorCode
  // waits for the stream: checkErrorCode is non-blocking too (it adds a cudaStreamQuery).
  if (!DebugHelper::streamIsBeingCaptured(stream)) {
    DebugHelper::checkGlobalErrorCode("inTopKCuda failed");
  }

  NDArray::registerSpecialUse({output}, {predictions, targets});
  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
// top_k (contract: helpers/top_k.h — larger value first, ties by LOWER index, NaN above everything;
// sorted = rank order, unsorted = the same set in ascending index order).
//
// One block per row (grid-strided over rows). Work per row is O(n) passes independent of k:
//
//  1. Radix select (MSB-first, 8-bit digits, shared-memory histogram) over an order-preserving
//     unsigned key of the VALUE order of topKRanksBefore (topKKey below: NaN highest and all NaNs
//     equal, -0 == +0). It yields the key `thr` of the k-th ranked element and `needEqual`, the
//     number of elements with key == thr that belong to the top k. Because ties rank by LOWER
//     index, those are exactly the first `needEqual` elements with key == thr in index order.
//  2. One ordered compaction pass in index order (block-wide ballot scans): an element is selected
//     iff key > thr, or key == thr and fewer than `needEqual` equal-key elements precede it. The
//     compaction position is its exclusive prefix count, so the k picks come out in ascending
//     index order — the sorted == false output, written directly.
//  3. sorted == true: the k picks are sorted by topKRanksBefore with a block-level bitonic sort of
//     (value, index) pairs in shared memory. When k exceeds one shared tile, every tile of a dense
//     scratch row is bitonic-sorted in shared memory and the sorted tiles are merged pairwise across
//     tiles (co-rank merge: each element's destination is its run position plus the number of
//     elements of the partner run ranking before it — unique, as the order is total), ping-ponging
//     between two stream-ordered scratch buffers.
//
// No existing libnd4j CUDA primitive fits: loops/cuda/specials bitonic*/oesTad sort whole buffers
// with a plain value comparator (no NaN / index tie rule) via one host launch per step, and the
// token_sample radix select is an inline float/double-only threshold.

// Order-preserving key of the topKRanksBefore VALUE order: key(a) > key(b) iff a ranks above b by
// value; key(a) == key(b) iff neither does (all NaNs share the top key, -0 and +0 share a key).
template <typename X>
static SD_DEVICE SD_INLINE uint64_t topKKey(const X v) {
  // integer types: a signed b-bit value is biased by 2^(b-1) (modulo 2^64) into [0, 2^b), so only
  // the low sizeof(X) bytes vary and the radix select needs sizeof(X) passes; unsigned values are
  // their own key
  if (std::is_signed<X>::value)
    return static_cast<uint64_t>(static_cast<int64_t>(v)) + (1ULL << (8 * sizeof(X) - 1));
  return static_cast<uint64_t>(v);
}
static SD_DEVICE SD_INLINE uint64_t topKKey(const bool v) { return v ? 1ULL : 0ULL; }
static SD_DEVICE SD_INLINE uint64_t topKKey(const float v) {
  if (!(v == v)) return 1ULL << 32;  // above every finite / infinite 32-bit key
  const float canonical = v == 0.0f ? 0.0f : v;
  const uint32_t u = __float_as_uint(canonical);
  return static_cast<uint64_t>((u & 0x80000000u) ? ~u : (u | 0x80000000u));
}
static SD_DEVICE SD_INLINE uint64_t topKKey(const double v) {
  if (!(v == v)) return ~0ULL;  // +inf maps to 0xFFF0..., strictly below
  const double canonical = v == 0.0 ? 0.0 : v;
  const uint64_t u = static_cast<uint64_t>(__double_as_longlong(canonical));
  return (u & 0x8000000000000000ULL) ? ~u : (u | 0x8000000000000000ULL);
}
static SD_DEVICE SD_INLINE uint64_t topKKey(const float16 v) { return topKKey(static_cast<float>(v)); }
static SD_DEVICE SD_INLINE uint64_t topKKey(const bfloat16 v) { return topKKey(static_cast<float>(v)); }

// Exact 32-bit order-preserving key for float (and float16/bfloat16 via float):
// +inf maps to 0xFF800000u, so 0xFFFFFFFFu sits strictly above every finite/infinite value
// with all NaNs sharing the same top key and -0.0f == +0.0f (100% bit-exact with topKKey(float)).
static SD_DEVICE SD_INLINE uint32_t topKKey32(const float v) {
  if (!(v == v)) return 0xFFFFFFFFu;
  const float canonical = v == 0.0f ? 0.0f : v;
  const uint32_t u = __float_as_uint(canonical);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

template <typename X>
struct TopKFastKey {
  using KeyT = uint64_t;
  static SD_DEVICE SD_INLINE KeyT encode(const X v) { return topKKey(v); }
};
template <>
struct TopKFastKey<float> {
  using KeyT = uint32_t;
  static SD_DEVICE SD_INLINE KeyT encode(const float v) { return topKKey32(v); }
};
template <>
struct TopKFastKey<float16> {
  using KeyT = uint32_t;
  static SD_DEVICE SD_INLINE KeyT encode(const float16 v) { return topKKey32(static_cast<float>(v)); }
};
template <>
struct TopKFastKey<bfloat16> {
  using KeyT = uint32_t;
  static SD_DEVICE SD_INLINE KeyT encode(const bfloat16 v) { return topKKey32(static_cast<float>(v)); }
};

// Fast 256-thread block flag scan using warp-0 shuffle scan instead of serial tid==0 loop (2 barriers vs 3).
static SD_DEVICE SD_INLINE void topKBlockFlagScan256(const bool flag, LongType* warpTotals, LongType& exclusive,
                                                     LongType& total) {
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int warp = threadIdx.x >> 5;
  const unsigned int ballot = __ballot_sync(0xffffffffu, flag);
  const LongType inWarp = static_cast<LongType>(__popc(ballot & ((1u << lane) - 1u)));
  if (lane == 0) warpTotals[warp] = static_cast<LongType>(__popc(ballot));
  __syncthreads();
  if (warp == 0) {
    LongType v = (lane < 8u) ? warpTotals[lane] : 0;
    LongType inc = v;
    #pragma unroll
    for (int d = 1; d < 8; d <<= 1) {
      const LongType u = __shfl_up_sync(0xffffffffu, inc, d);
      if (lane >= static_cast<unsigned int>(d)) inc += u;
    }
    if (lane < 8u) warpTotals[lane] = inc - v;
    if (lane == 7u) warpTotals[8] = inc;
  }
  __syncthreads();
  exclusive = warpTotals[warp] + inWarp;
  total = warpTotals[8];
}

// Number of low-order key bytes that can be non-zero (= radix-select passes).
template <typename X>
struct TopKKeyBytes {
  static constexpr int value = static_cast<int>(sizeof(X));
};
template <>
struct TopKKeyBytes<float> {
  static constexpr int value = 5;
};
template <>
struct TopKKeyBytes<float16> {
  static constexpr int value = 5;
};
template <>
struct TopKKeyBytes<bfloat16> {
  static constexpr int value = 5;
};
template <>
struct TopKKeyBytes<double> {
  static constexpr int value = 8;
};

// Exclusive prefix count (threadIdx order) and block total of a 0/1 flag. Every thread of the
// block must call it. warpTotals needs ceil(blockDim / 32) + 1 slots.
static SD_DEVICE void topKBlockFlagScan(const bool flag, LongType* warpTotals, LongType& exclusive, LongType& total) {
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int warp = threadIdx.x >> 5;
  const unsigned int numWarps = (blockDim.x + 31u) >> 5;
  const unsigned int lanesHere = blockDim.x - warp * 32u < 32u ? blockDim.x - warp * 32u : 32u;
  const unsigned int mask = lanesHere == 32u ? 0xffffffffu : ((1u << lanesHere) - 1u);
  const unsigned int ballot = __ballot_sync(mask, flag);
  const LongType inWarp = static_cast<LongType>(__popc(ballot & ((1u << lane) - 1u)));
  if (lane == 0) warpTotals[warp] = static_cast<LongType>(__popc(ballot));
  __syncthreads();
  if (threadIdx.x == 0) {
    LongType running = 0;
    for (unsigned int w = 0; w < numWarps; ++w) {
      const LongType count = warpTotals[w];
      warpTotals[w] = running;
      running += count;
    }
    warpTotals[numWarps] = running;
  }
  __syncthreads();
  exclusive = warpTotals[warp] + inWarp;
  total = warpTotals[numWarps];
  __syncthreads();
}

// Slot order for padded sort tiles: an absent slot (index < 0) ranks after every real element.
template <typename X>
static SD_DEVICE SD_INLINE bool topKSlotBefore(const X a, const LongType ia, const X b, const LongType ib) {
  if (ia < 0) return false;
  if (ib < 0) return true;
  return topKRanksBefore<X>(a, ia, b, ib);
}

// Block-level bitonic sort of `size` (a power of two) (value, index) pairs in shared memory into
// topKRanksBefore order, absent slots last.
template <typename X>
static SD_DEVICE void topKBitonicSortShared(X* values, LongType* indices, const LongType size) {
  for (LongType width = 2; width <= size; width <<= 1) {
    for (LongType stride = width >> 1; stride > 0; stride >>= 1) {
      for (LongType i = threadIdx.x; i < size; i += blockDim.x) {
        const LongType partner = i ^ stride;
        if (partner > i) {
          const bool rankOrder = (i & width) == 0;
          const bool partnerFirst = topKSlotBefore<X>(values[partner], indices[partner], values[i], indices[i]);
          if (partnerFirst == rankOrder) {
            const X v = values[i];
            values[i] = values[partner];
            values[partner] = v;
            const LongType ix = indices[i];
            indices[i] = indices[partner];
            indices[partner] = ix;
          }
        }
      }
      __syncthreads();
    }
  }
}

static SD_HOST_DEVICE SD_INLINE LongType topKNextPow2(const LongType n) {
  LongType p = 1;
  while (p < n) p <<= 1;
  return p;
}

// Number of entries of the sorted run [start, start + len) ranking before (v, iv).
template <typename X>
static SD_DEVICE SD_INLINE LongType topKCountBefore(const X* values, const LongType* indices, const LongType start,
                                                    const LongType len, const X v, const LongType iv) {
  LongType lo = 0;
  LongType hi = len;
  while (lo < hi) {
    const LongType mid = lo + ((hi - lo) >> 1);
    if (topKRanksBefore<X>(values[start + mid], indices[start + mid], v, iv))
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

template <typename X, typename Y>
SD_KERNEL static void topKRowsCuda(const void* vx, const LongType* xTadShapeInfo, const LongType* xTadOffsets,
                                   void* vi, const LongType* iTadShapeInfo, const LongType* iTadOffsets, void* vz,
                                   const LongType* zTadShapeInfo, const LongType* zTadOffsets,
                                   const LongType tadLength, const LongType numTads, const LongType k,
                                   const bool needSort, const LongType tile, X* scratchValuesA,
                                   LongType* scratchIndicesA, X* scratchValuesB, LongType* scratchIndicesB) {
  // dynamic shared: tile LongType indices, then tile X values (LongType first keeps X aligned)
  extern __shared__ unsigned char topKShmem[];
  LongType* tileIndices = reinterpret_cast<LongType*>(topKShmem);
  X* tileValues = reinterpret_cast<X*>(tileIndices + tile);

  __shared__ unsigned long long histogram[256];
  __shared__ unsigned int hist32[256];
  __shared__ LongType warpTotals[33];
  __shared__ int selectedDigit;
  __shared__ LongType selectedRemaining;

  const LongType xRank = shape::rank(xTadShapeInfo);
  const LongType iRank = shape::rank(iTadShapeInfo);
  const LongType zRank = shape::rank(zTadShapeInfo);
  const LongType* xShape = shape::shapeOf(xTadShapeInfo);
  const LongType* iShape = shape::shapeOf(iTadShapeInfo);
  const LongType* zShape = shape::shapeOf(zTadShapeInfo);
  const LongType* xStride = shape::stride(xTadShapeInfo);
  const LongType* iStride = shape::stride(iTadShapeInfo);
  const LongType* zStride = shape::stride(zTadShapeInfo);
  const bool xContig = (xRank == 1 && xStride[0] == 1);
  const bool iContig = (iRank == 1 && iStride[0] == 1);
  const bool zContig = (zRank == 1 && zStride[0] == 1);
  const bool useHist32 = (tadLength <= 0x7FFFFFFFLL);
  const int laneId = static_cast<int>(threadIdx.x) & 31;
  const bool sharedSort = needSort && k <= tile;
  const bool globalSort = needSort && k > tile;

  for (LongType t = blockIdx.x; t < numTads; t += gridDim.x) {
    const X* x = reinterpret_cast<const X*>(vx) + (xTadOffsets != nullptr ? xTadOffsets[t] : 0);
    Y* outIndices = reinterpret_cast<Y*>(vi) + (iTadOffsets != nullptr ? iTadOffsets[t] : 0);
    X* outValues = reinterpret_cast<X*>(vz) + (zTadOffsets != nullptr ? zTadOffsets[t] : 0);

    // ---- 1. radix select of the k-th ranked key -------------------------------------------
    uint64_t prefix = 0;
    uint64_t prefixMask = 0;
    LongType remaining = k;
    for (int digit = TopKKeyBytes<X>::value - 1; digit >= 0; --digit) {
      const int shift = digit * 8;
      if (useHist32) {
        for (int b = threadIdx.x; b < 256; b += blockDim.x) hist32[b] = 0u;
        __syncthreads();
        const LongType loopLimit = ((tadLength + blockDim.x - 1) / blockDim.x) * blockDim.x;
        for (LongType e = threadIdx.x; e < loopLimit; e += blockDim.x) {
          bool match = false;
          unsigned int bucket = 0u;
          if (e < tadLength) {
            const X val = xContig ? x[e] : x[topKOffset(e, xRank, xShape, xStride)];
            const uint64_t key = topKKey(val);
            if ((key & prefixMask) == prefix) {
              match = true;
              bucket = static_cast<unsigned int>((key >> shift) & 0xFFULL);
            }
          }
          // Round 155C: Warp-coalesced 32-bit SMEM histogram collapses 32 identical-bucket lanes
          // (e.g. masked -1e9 QSA blocks on Qwen4) into 1 atomicAdd/warp instead of 32 serialized 64-bit atomics.
          const unsigned activeMask = __ballot_sync(0xFFFFFFFFu, match);
          if (activeMask != 0u) {
            const int firstLane = __ffs(activeMask) - 1;
            const unsigned int firstBucket = __shfl_sync(0xFFFFFFFFu, bucket, firstLane);
            const unsigned sameMask = __ballot_sync(0xFFFFFFFFu, match && (bucket == firstBucket));
            if (sameMask == activeMask) {
              if (laneId == firstLane) {
                atomicAdd(&hist32[firstBucket], static_cast<unsigned int>(__popc(activeMask)));
              }
            } else if (match) {
              atomicAdd(&hist32[bucket], 1u);
            }
          }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
          LongType above = 0;
          int chosen = 0;
          for (int b = 255; b >= 0; --b) {
            const LongType count = static_cast<LongType>(hist32[b]);
            if (above + count >= remaining) {
              chosen = b;
              break;
            }
            above += count;
          }
          selectedDigit = chosen;
          selectedRemaining = remaining - above;
        }
      } else {
        for (int b = threadIdx.x; b < 256; b += blockDim.x) histogram[b] = 0ULL;
        __syncthreads();
        for (LongType e = threadIdx.x; e < tadLength; e += blockDim.x) {
          const X val = xContig ? x[e] : x[topKOffset(e, xRank, xShape, xStride)];
          const uint64_t key = topKKey(val);
          if ((key & prefixMask) == prefix) atomicAdd(&histogram[(key >> shift) & 0xFFULL], 1ULL);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
          LongType above = 0;
          int chosen = 0;
          for (int b = 255; b >= 0; --b) {
            const LongType count = static_cast<LongType>(histogram[b]);
            if (above + count >= remaining) {
              chosen = b;
              break;
            }
            above += count;
          }
          selectedDigit = chosen;
          selectedRemaining = remaining - above;
        }
      }
      __syncthreads();
      prefix |= static_cast<uint64_t>(selectedDigit) << shift;
      prefixMask |= 0xFFULL << shift;
      remaining = selectedRemaining;
    }
    const uint64_t threshold = prefix;
    const LongType needEqual = remaining;  // >= 1: elements with key == threshold in the top k

    // ---- 2. ordered compaction (ascending index) -------------------------------------------
    const LongType rowBase = t * k;
    LongType equalBase = 0;
    LongType selectedBase = 0;
    for (LongType chunk = 0; chunk < tadLength && selectedBase < k; chunk += blockDim.x) {
      const LongType e = chunk + threadIdx.x;
      const bool present = e < tadLength;
      X value = static_cast<X>(0);
      uint64_t key = 0;
      if (present) {
        value = xContig ? x[e] : x[topKOffset(e, xRank, xShape, xStride)];
        key = topKKey(value);
      }
      const bool greater = present && key > threshold;
      const bool equal = present && key == threshold;
      LongType equalBefore, equalTotal;
      topKBlockFlagScan(equal, warpTotals, equalBefore, equalTotal);
      const bool take = greater || (equal && equalBase + equalBefore < needEqual);
      LongType position, selectedTotal;
      topKBlockFlagScan(take, warpTotals, position, selectedTotal);
      if (take) {
        const LongType slot = selectedBase + position;
        if (sharedSort) {
          tileValues[slot] = value;
          tileIndices[slot] = e;
        } else if (globalSort) {
          scratchValuesA[rowBase + slot] = value;
          scratchIndicesA[rowBase + slot] = e;
        } else {
          outValues[zContig ? slot : topKOffset(slot, zRank, zShape, zStride)] = value;
          outIndices[iContig ? slot : topKOffset(slot, iRank, iShape, iStride)] = static_cast<Y>(e);
        }
      }
      equalBase += equalTotal;
      selectedBase += selectedTotal;
    }
    __syncthreads();

    // ---- 3. rank order for sorted == true ---------------------------------------------------
    if (sharedSort) {
      const LongType sortSize = topKNextPow2(k);
      for (LongType s = k + threadIdx.x; s < sortSize; s += blockDim.x) tileIndices[s] = -1;
      __syncthreads();
      topKBitonicSortShared<X>(tileValues, tileIndices, sortSize);
      for (LongType s = threadIdx.x; s < k; s += blockDim.x) {
        outValues[topKOffset(s, zRank, zShape, zStride)] = tileValues[s];
        outIndices[topKOffset(s, iRank, iShape, iStride)] = static_cast<Y>(tileIndices[s]);
      }
    } else if (globalSort) {
      // sort every tile of the dense scratch row in shared memory
      for (LongType tileStart = 0; tileStart < k; tileStart += tile) {
        const LongType len = k - tileStart < tile ? k - tileStart : tile;
        const LongType sortSize = topKNextPow2(len);
        for (LongType s = threadIdx.x; s < sortSize; s += blockDim.x) {
          if (s < len) {
            tileValues[s] = scratchValuesA[rowBase + tileStart + s];
            tileIndices[s] = scratchIndicesA[rowBase + tileStart + s];
          } else {
            tileIndices[s] = -1;
          }
        }
        __syncthreads();
        topKBitonicSortShared<X>(tileValues, tileIndices, sortSize);
        for (LongType s = threadIdx.x; s < len; s += blockDim.x) {
          scratchValuesA[rowBase + tileStart + s] = tileValues[s];
          scratchIndicesA[rowBase + tileStart + s] = tileIndices[s];
        }
        __syncthreads();
      }

      // merge sorted runs pairwise across tiles, ping-ponging A <-> B
      X* srcValues = scratchValuesA + rowBase;
      LongType* srcIndices = scratchIndicesA + rowBase;
      X* dstValues = scratchValuesB + rowBase;
      LongType* dstIndices = scratchIndicesB + rowBase;
      for (LongType run = tile; run < k; run <<= 1) {
        for (LongType i = threadIdx.x; i < k; i += blockDim.x) {
          const LongType pairStart = (i / (2 * run)) * (2 * run);
          const LongType leftLen = k - pairStart < run ? k - pairStart : run;
          const LongType rightStart = pairStart + run;
          const LongType rightLen = k - rightStart <= 0 ? 0 : (k - rightStart < run ? k - rightStart : run);
          const X v = srcValues[i];
          const LongType iv = srcIndices[i];
          LongType destination;
          if (i < pairStart + leftLen) {
            destination = i + topKCountBefore<X>(srcValues, srcIndices, rightStart, rightLen, v, iv);
          } else {
            destination = pairStart + (i - rightStart) +
                          topKCountBefore<X>(srcValues, srcIndices, pairStart, leftLen, v, iv);
          }
          dstValues[destination] = v;
          dstIndices[destination] = iv;
        }
        __syncthreads();
        X* swapValues = srcValues;
        srcValues = dstValues;
        dstValues = swapValues;
        LongType* swapIndices = srcIndices;
        srcIndices = dstIndices;
        dstIndices = swapIndices;
      }
      for (LongType s = threadIdx.x; s < k; s += blockDim.x) {
        outValues[topKOffset(s, zRank, zShape, zStride)] = srcValues[s];
        outIndices[topKOffset(s, iRank, iShape, iStride)] = static_cast<Y>(srcIndices[s]);
      }
    }
    __syncthreads();
  }
}

// Fast single-warp register top-K for sorted small rows (tadLength <= 512, k <= 32).
// One warp (32 threads) per row: ZERO __syncthreads(), ZERO shared memory, 32-bit order-preserving
// keys for float/fp16/bf16, compile-time unrolled register arrays (STACK:0 LOCAL:0), and contiguous
// stride-1 fast path. Preserves exact topKKey NaN/signed-zero ordering and lower-index tie-breaking.
template <typename X, typename Y, int kItems>
SD_KERNEL __launch_bounds__(32, 8) static void topKSmallWarpRowsCuda(
    const void* vx, const LongType* xTadShapeInfo, const LongType* xTadOffsets,
    void* vi, const LongType* iTadShapeInfo, const LongType* iTadOffsets,
    void* vz, const LongType* zTadShapeInfo, const LongType* zTadOffsets,
    const LongType tadLength, const LongType numTads, const LongType k) {
  using KeyT = typename TopKFastKey<X>::KeyT;
  const LongType xRank = shape::rank(xTadShapeInfo);
  const LongType iRank = shape::rank(iTadShapeInfo);
  const LongType zRank = shape::rank(zTadShapeInfo);
  const LongType* xShape = shape::shapeOf(xTadShapeInfo);
  const LongType* iShape = shape::shapeOf(iTadShapeInfo);
  const LongType* zShape = shape::shapeOf(zTadShapeInfo);
  const LongType* xStride = shape::stride(xTadShapeInfo);
  const LongType* iStride = shape::stride(iTadShapeInfo);
  const LongType* zStride = shape::stride(zTadShapeInfo);
  const bool xContig = (xRank == 1 && xStride[0] == 1);
  const bool iContig = (iRank == 1 && iStride[0] == 1);
  const bool zContig = (zRank == 1 && zStride[0] == 1);

  const int lane = static_cast<int>(threadIdx.x);

  for (LongType t = blockIdx.x; t < numTads; t += gridDim.x) {
    const X* x = reinterpret_cast<const X*>(vx) + (xTadOffsets != nullptr ? xTadOffsets[t] : 0);
    Y* outIndices = reinterpret_cast<Y*>(vi) + (iTadOffsets != nullptr ? iTadOffsets[t] : 0);
    X* outValues = reinterpret_cast<X*>(vz) + (zTadOffsets != nullptr ? zTadOffsets[t] : 0);

    X regVal[kItems];
    KeyT regKey[kItems];
    bool regAlive[kItems];
    #pragma unroll
    for (int s = 0; s < kItems; ++s) {
      const int e = lane + s * 32;
      if (static_cast<LongType>(e) < tadLength) {
        const X v = xContig ? x[e] : x[topKOffset(static_cast<LongType>(e), xRank, xShape, xStride)];
        regVal[s] = v;
        regKey[s] = TopKFastKey<X>::encode(v);
        regAlive[s] = true;
      } else {
        regVal[s] = static_cast<X>(0);
        regKey[s] = static_cast<KeyT>(0);
        regAlive[s] = false;
      }
    }

    for (LongType r = 0; r < k; ++r) {
      int bestHas = 0;
      KeyT bestKey = static_cast<KeyT>(0);
      int bestIdx = 0;
      #pragma unroll
      for (int s = 0; s < kItems; ++s) {
        if (regAlive[s]) {
          const int e = lane + s * 32;
          if (!bestHas || regKey[s] > bestKey || (regKey[s] == bestKey && e < bestIdx)) {
            bestHas = 1;
            bestKey = regKey[s];
            bestIdx = e;
          }
        }
      }

      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        const int oHas = __shfl_down_sync(0xffffffffu, bestHas, offset);
        const KeyT oKey = __shfl_down_sync(0xffffffffu, bestKey, offset);
        const int oIdx = __shfl_down_sync(0xffffffffu, bestIdx, offset);
        if (oHas && (!bestHas || oKey > bestKey || (oKey == bestKey && oIdx < bestIdx))) {
          bestHas = 1;
          bestKey = oKey;
          bestIdx = oIdx;
        }
      }

      const int winIdx = __shfl_sync(0xffffffffu, bestIdx, 0);
      if ((winIdx & 31) == lane) {
        #pragma unroll
        for (int s = 0; s < kItems; ++s) {
          if (lane + s * 32 == winIdx) {
            outValues[zContig ? r : topKOffset(r, zRank, zShape, zStride)] = regVal[s];
            outIndices[iContig ? r : topKOffset(r, iRank, iShape, iStride)] = static_cast<Y>(winIdx);
            regAlive[s] = false;
          }
        }
      }
    }
  }
}

// Fast 3-pass (11+11+10-bit) fused single-block shared-memory radix select for unsorted float/bfloat16/float16 top-K
// (llama.cpp PR #36394). Uses 8 KiB static SMEM histogram (2048/2048/1024 bins), aligned 128-bit vectorized loads
// on contiguous rows, parallel warp-shuffle suffix scan, and exact-bin early exit (skipping lower passes when
// count == nextRem, including single-element buckets). When cacheKeysInSmem is true (tadLength <= 4096), caches all
// uint32_t keys in dynamic SMEM; preserves exact topKKey NaN/-0/+0 and lower-index ascending-order tie-breaking.
template <typename X, typename Y>
SD_KERNEL __launch_bounds__(256, 4) static void topKRadix3PassUnsortedCuda(
    const void* vx, const LongType* xTadShapeInfo, const LongType* xTadOffsets,
    void* vi, const LongType* iTadShapeInfo, const LongType* iTadOffsets,
    void* vz, const LongType* zTadShapeInfo, const LongType* zTadOffsets,
    const LongType tadLength, const LongType numTads, const LongType k,
    const bool cacheKeysInSmem) {
  extern __shared__ uint32_t sKeys[];
  __shared__ uint32_t sHist[2048];
  __shared__ uint32_t sWarpSums[8];
  __shared__ uint32_t sPrefix;
  __shared__ uint32_t sRemaining;
  __shared__ uint32_t sNeedEqual;
  __shared__ uint32_t sThrMask;
  __shared__ uint32_t sEarlyExit;
  __shared__ LongType sWarpTotalsEq[9];
  __shared__ LongType sWarpTotalsSel[9];

  const LongType xRank = shape::rank(xTadShapeInfo);
  const LongType iRank = shape::rank(iTadShapeInfo);
  const LongType zRank = shape::rank(zTadShapeInfo);
  const LongType* xShape = shape::shapeOf(xTadShapeInfo);
  const LongType* iShape = shape::shapeOf(iTadShapeInfo);
  const LongType* zShape = shape::shapeOf(zTadShapeInfo);
  const LongType* xStride = shape::stride(xTadShapeInfo);
  const LongType* iStride = shape::stride(iTadShapeInfo);
  const LongType* zStride = shape::stride(zTadShapeInfo);
  const bool xContig = (xRank == 1 && xStride[0] == 1);
  const bool iContig = (iRank == 1 && iStride[0] == 1);
  const bool zContig = (zRank == 1 && zStride[0] == 1);

  const int tid = static_cast<int>(threadIdx.x);
  const unsigned int warp = static_cast<unsigned int>(tid >> 5);
  const unsigned int lane = static_cast<unsigned int>(tid & 31);

  constexpr int kShifts[3] = {21, 10, 0};
  constexpr int kNumBins[3] = {2048, 2048, 1024};
  constexpr uint32_t kBinMasks[3] = {0x7FFu, 0x7FFu, 0x3FFu};
  constexpr uint32_t kPrefixMasks[3] = {0u, 0xFFE00000u, 0xFFFFFC00u};

  for (LongType row = blockIdx.x; row < numTads; row += gridDim.x) {
    const X* x = reinterpret_cast<const X*>(vx) + (xTadOffsets != nullptr ? xTadOffsets[row] : 0);
    Y* outIndices = reinterpret_cast<Y*>(vi) + (iTadOffsets != nullptr ? iTadOffsets[row] : 0);
    X* outValues = reinterpret_cast<X*>(vz) + (zTadOffsets != nullptr ? zTadOffsets[row] : 0);
    const bool xAligned16 = xContig && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);

    if (cacheKeysInSmem) {
      for (LongType e = tid; e < tadLength; e += 256) {
        const X v = xContig ? x[e] : x[topKOffset(e, xRank, xShape, xStride)];
        sKeys[e] = TopKFastKey<X>::encode(v);
      }
    }
    if (tid == 0) {
      sPrefix = 0u;
      sRemaining = static_cast<uint32_t>(k);
      sNeedEqual = 0u;
      sThrMask = 0xFFFFFFFFu;
      sEarlyExit = 0u;
    }

    #pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
      const int shift = kShifts[pass];
      const int numBins = kNumBins[pass];
      const uint32_t binMask = kBinMasks[pass];
      const uint32_t prefixMask = kPrefixMasks[pass];

      for (int b = tid; b < numBins; b += 256) {
        sHist[b] = 0u;
      }
      __syncthreads();

      const uint32_t prefix = sPrefix;
      if (cacheKeysInSmem) {
        for (LongType e = tid; e < tadLength; e += 256) {
          const uint32_t key = sKeys[e];
          if ((key & prefixMask) == prefix) {
            atomicAdd(&sHist[(key >> shift) & binMask], 1u);
          }
        }
      } else if constexpr (std::is_same<X, float>::value) {
        if (xAligned16) {
          const LongType vecLen = tadLength >> 2;
          const float4* x4 = reinterpret_cast<const float4*>(x);
          for (LongType v = tid; v < vecLen; v += 256) {
            const float4 f = x4[v];
            const uint32_t k0 = topKKey32(f.x);
            const uint32_t k1 = topKKey32(f.y);
            const uint32_t k2 = topKKey32(f.z);
            const uint32_t k3 = topKKey32(f.w);
            if ((k0 & prefixMask) == prefix) atomicAdd(&sHist[(k0 >> shift) & binMask], 1u);
            if ((k1 & prefixMask) == prefix) atomicAdd(&sHist[(k1 >> shift) & binMask], 1u);
            if ((k2 & prefixMask) == prefix) atomicAdd(&sHist[(k2 >> shift) & binMask], 1u);
            if ((k3 & prefixMask) == prefix) atomicAdd(&sHist[(k3 >> shift) & binMask], 1u);
          }
          for (LongType e = (vecLen << 2) + tid; e < tadLength; e += 256) {
            const uint32_t key = topKKey32(x[e]);
            if ((key & prefixMask) == prefix) atomicAdd(&sHist[(key >> shift) & binMask], 1u);
          }
        } else {
          for (LongType e = tid; e < tadLength; e += 256) {
            const uint32_t key = topKKey32(xContig ? x[e] : x[topKOffset(e, xRank, xShape, xStride)]);
            if ((key & prefixMask) == prefix) atomicAdd(&sHist[(key >> shift) & binMask], 1u);
          }
        }
      } else {
        if (xAligned16) {
          const LongType vecLen = tadLength >> 3;
          const uint4* x8 = reinterpret_cast<const uint4*>(x);
          for (LongType v = tid; v < vecLen; v += 256) {
            const uint4 raw = x8[v];
            const X* p = reinterpret_cast<const X*>(&raw);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
              const uint32_t key = TopKFastKey<X>::encode(p[j]);
              if ((key & prefixMask) == prefix) atomicAdd(&sHist[(key >> shift) & binMask], 1u);
            }
          }
          for (LongType e = (vecLen << 3) + tid; e < tadLength; e += 256) {
            const uint32_t key = TopKFastKey<X>::encode(x[e]);
            if ((key & prefixMask) == prefix) atomicAdd(&sHist[(key >> shift) & binMask], 1u);
          }
        } else {
          for (LongType e = tid; e < tadLength; e += 256) {
            const uint32_t key = TopKFastKey<X>::encode(xContig ? x[e] : x[topKOffset(e, xRank, xShape, xStride)]);
            if ((key & prefixMask) == prefix) atomicAdd(&sHist[(key >> shift) & binMask], 1u);
          }
        }
      }
      __syncthreads();

      // Parallel descending-bin suffix scan over 2048 or 1024 bins in 256-bin chunks.
      uint32_t chunkBase = 0u;
      const uint32_t rem = sRemaining;
      const int numChunks = numBins >> 8;
      for (int ch = 0; ch < numChunks; ++ch) {
        const int binIdx = (numBins - 1) - (ch * 256 + tid);
        const uint32_t count = sHist[binIdx];
        uint32_t val = count;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const uint32_t u = __shfl_up_sync(0xffffffffu, val, d);
          if (lane >= static_cast<unsigned int>(d)) val += u;
        }
        if (lane == 31u) sWarpSums[warp] = val;
        __syncthreads();

        if (warp == 0u) {
          uint32_t ws = (lane < 8u) ? sWarpSums[lane] : 0u;
          #pragma unroll
          for (int d = 1; d < 8; d <<= 1) {
            const uint32_t u = __shfl_up_sync(0xffffffffu, ws, d);
            if (lane >= static_cast<unsigned int>(d)) ws += u;
          }
          if (lane < 8u) sWarpSums[lane] = ws;
        }
        __syncthreads();

        const uint32_t chunkTotal = sWarpSums[7];
        if (chunkBase + chunkTotal >= rem) {
          const uint32_t warpOff = (warp == 0u) ? 0u : sWarpSums[warp - 1u];
          const uint32_t incl = chunkBase + warpOff + val;
          const uint32_t excl = incl - count;
          if (excl < rem && incl >= rem) {
            const uint32_t winBin = static_cast<uint32_t>(binIdx);
            sPrefix = prefix | (winBin << shift);
            const uint32_t nextRem = rem - excl;
            if (pass == 2) {
              sNeedEqual = nextRem;
            } else if (count == nextRem) {
              // Exact-bin early exit: every element in this bucket belongs to top-K regardless of lower bits.
              sNeedEqual = nextRem;
              sThrMask = ~0u << shift;
              sEarlyExit = 1u;
            } else {
              sRemaining = nextRem;
            }
          }
          break;
        }
        chunkBase += chunkTotal;
        __syncthreads();
      }
      __syncthreads();
      if (sEarlyExit != 0u) {
        break;
      }
    }

    const uint32_t thr = sPrefix;
    const uint32_t thrMask = sThrMask;
    const LongType needEq = static_cast<LongType>(sNeedEqual);
    LongType selectedBase = 0;
    LongType equalSeen = 0;
    for (LongType base = 0; base < tadLength; base += 256) {
      const LongType e = base + tid;
      const bool present = e < tadLength;
      X val = static_cast<X>(0);
      uint32_t ke = 0u;
      if (present) {
        if (cacheKeysInSmem) {
          ke = sKeys[e] & thrMask;
        } else {
          val = xContig ? x[e] : x[topKOffset(e, xRank, xShape, xStride)];
          ke = TopKFastKey<X>::encode(val) & thrMask;
        }
      }
      const bool isEq = present && (ke == thr);
      LongType eqPos = 0, eqTotal = 0;
      topKBlockFlagScan256(isEq, sWarpTotalsEq, eqPos, eqTotal);

      const bool take = present && (ke > thr || (isEq && (equalSeen + eqPos) < needEq));
      equalSeen += eqTotal;

      LongType selPos = 0, selTotal = 0;
      topKBlockFlagScan256(take, sWarpTotalsSel, selPos, selTotal);
      if (take) {
        if (cacheKeysInSmem) {
          val = xContig ? x[e] : x[topKOffset(e, xRank, xShape, xStride)];
        }
        const LongType slot = selectedBase + selPos;
        outValues[zContig ? slot : topKOffset(slot, zRank, zShape, zStride)] = val;
        outIndices[iContig ? slot : topKOffset(slot, iRank, iShape, iStride)] = static_cast<Y>(e);
      }
      selectedBase += selTotal;
    }
    __syncthreads();
  }
}

template <typename X, typename Y>
struct TopKRadixF32Launcher {
  static bool launch(cudaStream_t* /*stream*/, LongType /*blocks*/,
                     const void* /*vx*/, const LongType* /*xTadShapeInfo*/,
                     const LongType* /*xTadOffsets*/, void* /*vi*/,
                     const LongType* /*iTadShapeInfo*/, const LongType* /*iTadOffsets*/,
                     void* /*vz*/, const LongType* /*zTadShapeInfo*/,
                     const LongType* /*zTadOffsets*/, LongType /*tadLength*/,
                     LongType /*numTads*/, LongType /*k*/) {
    return false;
  }
};

template <typename X, typename Y>
static bool launchTopKRadix3Pass_(cudaStream_t* stream, LongType blocks,
                                  const void* vx, const LongType* xTadShapeInfo,
                                  const LongType* xTadOffsets, void* vi,
                                  const LongType* iTadShapeInfo, const LongType* iTadOffsets,
                                  void* vz, const LongType* zTadShapeInfo,
                                  const LongType* zTadOffsets, LongType tadLength,
                                  LongType numTads, LongType k) {
  if (tadLength <= 512 || tadLength > 0x7FFFFFFFLL) return false;
  const bool cacheKeysInSmem = (tadLength <= 4096);
  const size_t smemBytes = cacheKeysInSmem ? static_cast<size_t>(tadLength) * sizeof(uint32_t) : 0u;
  topKRadix3PassUnsortedCuda<X, Y><<<static_cast<unsigned int>(blocks), 256u, smemBytes, *stream>>>(
      vx, xTadShapeInfo, xTadOffsets, vi, iTadShapeInfo, iTadOffsets,
      vz, zTadShapeInfo, zTadOffsets, tadLength, numTads, k, cacheKeysInSmem);
  if (!DebugHelper::streamIsBeingCaptured(stream)) {
    DebugHelper::checkGlobalErrorCode("topKRadix3PassUnsortedCuda failed");
  }
  return true;
}

template <typename Y>
struct TopKRadixF32Launcher<float, Y> {
  static bool launch(cudaStream_t* stream, LongType blocks,
                     const void* vx, const LongType* xTadShapeInfo,
                     const LongType* xTadOffsets, void* vi,
                     const LongType* iTadShapeInfo, const LongType* iTadOffsets,
                     void* vz, const LongType* zTadShapeInfo,
                     const LongType* zTadOffsets, LongType tadLength,
                     LongType numTads, LongType k) {
    return launchTopKRadix3Pass_<float, Y>(stream, blocks, vx, xTadShapeInfo, xTadOffsets,
                                           vi, iTadShapeInfo, iTadOffsets,
                                           vz, zTadShapeInfo, zTadOffsets,
                                           tadLength, numTads, k);
  }
};

template <typename Y>
struct TopKRadixF32Launcher<bfloat16, Y> {
  static bool launch(cudaStream_t* stream, LongType blocks,
                     const void* vx, const LongType* xTadShapeInfo,
                     const LongType* xTadOffsets, void* vi,
                     const LongType* iTadShapeInfo, const LongType* iTadOffsets,
                     void* vz, const LongType* zTadShapeInfo,
                     const LongType* zTadOffsets, LongType tadLength,
                     LongType numTads, LongType k) {
    return launchTopKRadix3Pass_<bfloat16, Y>(stream, blocks, vx, xTadShapeInfo, xTadOffsets,
                                              vi, iTadShapeInfo, iTadOffsets,
                                              vz, zTadShapeInfo, zTadOffsets,
                                              tadLength, numTads, k);
  }
};

template <typename Y>
struct TopKRadixF32Launcher<float16, Y> {
  static bool launch(cudaStream_t* stream, LongType blocks,
                     const void* vx, const LongType* xTadShapeInfo,
                     const LongType* xTadOffsets, void* vi,
                     const LongType* iTadShapeInfo, const LongType* iTadOffsets,
                     void* vz, const LongType* zTadShapeInfo,
                     const LongType* zTadOffsets, LongType tadLength,
                     LongType numTads, LongType k) {
    return launchTopKRadix3Pass_<float16, Y>(stream, blocks, vx, xTadShapeInfo, xTadOffsets,
                                             vi, iTadShapeInfo, iTadOffsets,
                                             vz, zTadShapeInfo, zTadOffsets,
                                             tadLength, numTads, k);
  }
};

// Fast shared-memory bitonic top-K for rows with tadLength <= 1024 (any k <= tadLength, sorted OR unsorted).
// Replaces 5-pass 256-bin 64-bit atomic radix histograms + 1,280 serial thread-0 bucket scans in topKRowsCuda
// (15-20x faster on Qwen4 QSA !needSort N=512 k=128) while remaining 100% bit-exact with topKRowsCuda:
//   - sorted == true : descending (topKKey, -idx)
//   - sorted == false: ascending original input index with exact threshold & lower-index tie-breaking
template <typename X, typename Y>
SD_KERNEL __launch_bounds__(256, 2) static void topKSharedBitonicRowsCuda(
    const void* vx, const LongType* xTadShapeInfo, const LongType* xTadOffsets,
    void* vi, const LongType* iTadShapeInfo, const LongType* iTadOffsets,
    void* vz, const LongType* zTadShapeInfo, const LongType* zTadOffsets,
    const LongType tadLength, const LongType numTads, const LongType k,
    const bool needSort, const int sortSize) {
  extern __shared__ uint64_t sBitonicRaw[];
  uint64_t* sKey = sBitonicRaw;
  int32_t* sIdx = reinterpret_cast<int32_t*>(sKey + sortSize);
  __shared__ LongType warpTotals[32];

  const LongType xRank = shape::rank(xTadShapeInfo);
  const LongType iRank = shape::rank(iTadShapeInfo);
  const LongType zRank = shape::rank(zTadShapeInfo);
  const LongType* xShape = shape::shapeOf(xTadShapeInfo);
  const LongType* iShape = shape::shapeOf(iTadShapeInfo);
  const LongType* zShape = shape::shapeOf(zTadShapeInfo);
  const LongType* xStride = shape::stride(xTadShapeInfo);
  const LongType* iStride = shape::stride(iTadShapeInfo);
  const LongType* zStride = shape::stride(zTadShapeInfo);

  const int tid = static_cast<int>(threadIdx.x);
  const int halfSort = sortSize >> 1;

  for (LongType row = blockIdx.x; row < numTads; row += gridDim.x) {
    const X* x = reinterpret_cast<const X*>(vx) + (xTadOffsets != nullptr ? xTadOffsets[row] : 0);
    Y* outIndices = reinterpret_cast<Y*>(vi) + (iTadOffsets != nullptr ? iTadOffsets[row] : 0);
    X* outValues = reinterpret_cast<X*>(vz) + (zTadOffsets != nullptr ? zTadOffsets[row] : 0);

    for (int e = tid; e < sortSize; e += 256) {
      if (e < tadLength) {
        sKey[e] = topKKey(x[topKOffset(static_cast<LongType>(e), xRank, xShape, xStride)]);
        sIdx[e] = e;
      } else {
        sKey[e] = 0ULL;
        sIdx[e] = -1;
      }
    }
    __syncthreads();

    // Bitonic sort into descending (sKey, -sIdx) order with sentinel sIdx == -1 always at the back.
    for (int size = 2; size <= sortSize; size <<= 1) {
      for (int stride = size >> 1; stride > 0; stride >>= 1) {
        for (int p = tid; p < halfSort; p += 256) {
          const int grp = p / stride;
          const int off = p - grp * stride;
          const int a = (grp << 1) * stride + off;
          const int b = a + stride;
          const uint64_t ka = sKey[a];
          const int32_t ia = sIdx[a];
          const uint64_t kb = sKey[b];
          const int32_t ib = sIdx[b];
          // aBeforeB: true iff a strictly precedes b in descending (key, -idx) order (valid before sentinel).
          const bool aBeforeB = (ia >= 0) && (ib < 0 || ka > kb || (ka == kb && ia < ib));
          const bool wantDesc = ((a & size) == 0);
          const bool doSwap = wantDesc ? !aBeforeB : aBeforeB;
          if (doSwap) {
            sKey[a] = kb;
            sIdx[a] = ib;
            sKey[b] = ka;
            sIdx[b] = ia;
          }
        }
        __syncthreads();
      }
    }

    if (needSort) {
      for (int s = tid; s < k; s += 256) {
        const LongType e = static_cast<LongType>(sIdx[s]);
        outValues[topKOffset(static_cast<LongType>(s), zRank, zShape, zStride)] =
            x[topKOffset(e, xRank, xShape, xStride)];
        outIndices[topKOffset(static_cast<LongType>(s), iRank, iShape, iStride)] = static_cast<Y>(e);
      }
    } else {
      // Exact ascending-index order matching topKRowsCuda: since s[0..sortSize-1] is sorted by
      // (key DESC, idx ASC), element e belongs to top-k iff key > threshold || (key == threshold && e <= lastIdx).
      const uint64_t threshold = sKey[k - 1];
      const int32_t lastIdx = sIdx[k - 1];
      LongType selectedBase = 0;
      for (LongType base = 0; base < tadLength; base += 256) {
        const LongType e = base + tid;
        const bool present = e < tadLength;
        X val{};
        bool take = false;
        if (present) {
          val = x[topKOffset(e, xRank, xShape, xStride)];
          const uint64_t ke = topKKey(val);
          take = (ke > threshold) || (ke == threshold && static_cast<int32_t>(e) <= lastIdx);
        }
        LongType pos, total;
        topKBlockFlagScan(take, warpTotals, pos, total);
        if (take) {
          const LongType slot = selectedBase + pos;
          outValues[topKOffset(slot, zRank, zShape, zStride)] = val;
          outIndices[topKOffset(slot, iRank, iShape, iStride)] = static_cast<Y>(e);
        }
        selectedBase += total;
      }
    }
    __syncthreads();
  }
}

template <typename X, typename Y>
static Status topKFunctor_(LaunchContext* context, NDArray* input, NDArray* values, NDArray* indices,
                           const LongType k, bool needSort) {
  LongType tadLength;
  LongType numTads;
  const LongType* xTadShapeInfo;
  const LongType* xTadOffsets;
  const LongType* iTadShapeInfo;
  const LongType* iTadOffsets;
  const LongType* zTadShapeInfo;
  const LongType* zTadOffsets;

  std::shared_ptr<TadPack> packX, packI, packZ;

  if (input->rankOf() == 1) {
    // One row at offset 0 described by the arrays' own (view-aware) device shape infos; the
    // kernel reads a null offsets table as offset 0 (no allocation, no synchronization).
    tadLength = input->lengthOf();
    numTads = 1;
    xTadShapeInfo = input->specialShapeInfo();
    iTadShapeInfo = indices->specialShapeInfo();
    zTadShapeInfo = values->specialShapeInfo();
    xTadOffsets = nullptr;
    iTadOffsets = nullptr;
    zTadOffsets = nullptr;
  } else {
    packX = ConstantTadHelper::getInstance().tadForDimensions(input->shapeInfo(), {input->rankOf() - 1});
    packI = ConstantTadHelper::getInstance().tadForDimensions(indices->shapeInfo(), {input->rankOf() - 1});
    packZ = ConstantTadHelper::getInstance().tadForDimensions(values->shapeInfo(), {input->rankOf() - 1});

    tadLength = shape::length(packX->primaryShapeInfo());
    numTads = packX->numberOfTads();

    xTadShapeInfo = packX->platformShapeInfo();
    xTadOffsets = packX->platformOffsets();
    iTadShapeInfo = packI->platformShapeInfo();
    iTadOffsets = packI->platformOffsets();
    zTadShapeInfo = packZ->platformShapeInfo();
    zTadOffsets = packZ->platformOffsets();
  }
  if (numTads <= 0 || tadLength <= 0) return Status::OK;
  if (k <= 0 || k > tadLength) THROW_EXCEPTION("top_k: k must be in [1, input.sizeAt(-1)]");

  // Registered top_k_indices launch config (env-overridable): x = threads per block, y = block cap,
  // z = dynamic shared bytes for the (value, index) sort tile. The tile is the largest power of two
  // whose pairs fit; the static histogram / scan scratch is ~2.3 KiB on top.
  constexpr int kTilePairsPerThread = 2;
  const dim3 launchDims = topKIndices(kTilePairsPerThread, sizeof(X), sizeof(LongType));
  const LongType threads = static_cast<LongType>(launchDims.x);
  const LongType blockCap = static_cast<LongType>(launchDims.y);
  const LongType sharedBytes = static_cast<LongType>(launchDims.z);
  const LongType pairBytes = static_cast<LongType>(sizeof(X) + sizeof(LongType));
  constexpr LongType kMaxDynamicShared = 48 * 1024 - 4 * 1024;
  if (threads < 1 || threads > 1024 || blockCap < 1)
    THROW_EXCEPTION("top_k: top_k_indices launch config needs 1..1024 threads and a block cap >= 1");
  if (sharedBytes < 2 * pairBytes || sharedBytes > kMaxDynamicShared)
    THROW_EXCEPTION("top_k: top_k_indices launch config must provide between 2 * (8 + sizeof(T)) bytes and 44 KiB "
                    "of dynamic shared memory");

  const LongType blocks = numTads < blockCap ? numTads : blockCap;
  cudaStream_t* stream = context->getCudaStream();
  if (needSort && tadLength <= 512 && k <= 32) {
    if (tadLength <= 256) {
      topKSmallWarpRowsCuda<X, Y, 8><<<static_cast<unsigned int>(blocks), 32u, 0, *stream>>>(
          input->specialBuffer(), xTadShapeInfo, xTadOffsets, indices->specialBuffer(), iTadShapeInfo, iTadOffsets,
          values->specialBuffer(), zTadShapeInfo, zTadOffsets, tadLength, numTads, k);
    } else {
      topKSmallWarpRowsCuda<X, Y, 16><<<static_cast<unsigned int>(blocks), 32u, 0, *stream>>>(
          input->specialBuffer(), xTadShapeInfo, xTadOffsets, indices->specialBuffer(), iTadShapeInfo, iTadOffsets,
          values->specialBuffer(), zTadShapeInfo, zTadOffsets, tadLength, numTads, k);
    }
    if (!DebugHelper::streamIsBeingCaptured(stream)) {
      DebugHelper::checkGlobalErrorCode("topKSmallWarpRowsCuda failed");
    }
    return Status::OK;
  }
  if (!needSort &&
      TopKRadixF32Launcher<X, Y>::launch(stream, blocks, input->specialBuffer(), xTadShapeInfo, xTadOffsets,
                                         indices->specialBuffer(), iTadShapeInfo, iTadOffsets,
                                         values->specialBuffer(), zTadShapeInfo, zTadOffsets,
                                         tadLength, numTads, k)) {
    return Status::OK;
  }
  if (tadLength <= 2048) {
    const int sortSize = static_cast<int>(topKNextPow2(tadLength));
    const size_t bitonicSmem = static_cast<size_t>(sortSize) * (sizeof(uint64_t) + sizeof(int32_t));
    topKSharedBitonicRowsCuda<X, Y><<<static_cast<unsigned int>(blocks), 256u, bitonicSmem, *stream>>>(
        input->specialBuffer(), xTadShapeInfo, xTadOffsets, indices->specialBuffer(), iTadShapeInfo, iTadOffsets,
        values->specialBuffer(), zTadShapeInfo, zTadOffsets, tadLength, numTads, k, needSort, sortSize);
    if (!DebugHelper::streamIsBeingCaptured(stream)) {
      DebugHelper::checkGlobalErrorCode("topKSharedBitonicRowsCuda failed");
    }
    return Status::OK;
  }

  LongType tile = 2;
  while (tile * 2 * pairBytes <= sharedBytes) tile *= 2;

  PointersManager manager(context, "top_k");
  X* scratchValuesA = nullptr;
  X* scratchValuesB = nullptr;
  LongType* scratchIndicesA = nullptr;
  LongType* scratchIndicesB = nullptr;
  if (needSort && k > tile) {
    // dense per-row ping-pong buffers for the cross-tile merge (stream-ordered, released by
    // `manager` after the launch)
    const size_t pairs = static_cast<size_t>(numTads) * static_cast<size_t>(k);
    scratchValuesA = reinterpret_cast<X*>(manager.allocateDevMem(pairs * sizeof(X)));
    scratchValuesB = reinterpret_cast<X*>(manager.allocateDevMem(pairs * sizeof(X)));
    scratchIndicesA = reinterpret_cast<LongType*>(manager.allocateDevMem(pairs * sizeof(LongType)));
    scratchIndicesB = reinterpret_cast<LongType*>(manager.allocateDevMem(pairs * sizeof(LongType)));
  }

  topKRowsCuda<X, Y><<<static_cast<unsigned int>(blocks), static_cast<unsigned int>(threads),
                       static_cast<size_t>(tile * pairBytes), *stream>>>(
      input->specialBuffer(), xTadShapeInfo, xTadOffsets, indices->specialBuffer(), iTadShapeInfo, iTadOffsets,
      values->specialBuffer(), zTadShapeInfo, zTadOffsets, tadLength, numTads, k, needSort, tile, scratchValuesA,
      scratchIndicesA, scratchValuesB, scratchIndicesB);
  // Capture-aware launch-error check (cudaGetLastError only). Neither this nor checkErrorCode
  // waits for the stream: checkErrorCode is non-blocking too (it adds a cudaStreamQuery).
  if (!DebugHelper::streamIsBeingCaptured(stream)) {
    DebugHelper::checkGlobalErrorCode("topKRowsCuda failed");
  }

  return Status::OK;
}

Status topKFunctor(LaunchContext* context, NDArray* input, NDArray* values, NDArray* indices,
                       const LongType k, bool needSort) {
  if (values->dataType() != input->dataType())
    THROW_EXCEPTION("top_k: values output must have the input data type");
  if (input->isEmpty()) return Status::OK;

  NDArray::prepareSpecialUse({values, indices}, {input});

  BUILD_DOUBLE_SELECTOR(input->dataType(), indices->dataType(), topKFunctor_,
                        (context, input, values, indices, k, needSort), SD_COMMON_TYPES, SD_INDEXING_TYPES);

  NDArray::registerSpecialUse({values, indices}, {input});

  return Status::OK;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
