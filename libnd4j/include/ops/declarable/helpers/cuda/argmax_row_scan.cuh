/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_HELPERS_CUDA_ARGMAX_ROW_SCAN_CUH
#define LIBND4J_HELPERS_CUDA_ARGMAX_ROW_SCAN_CUH

#include <array/DataTypeUtils.h>
#include <system/common.h>

#include <cstdint>

namespace sd {
namespace ops {
namespace helpers {

// 16-byte loads each thread keeps in flight per iteration of the vectorized row
// scan: a ~250K-entry logits row is bound by memory-level parallelism, not
// bandwidth (one scalar load per iteration took ~110 us for a 1 MB FP32 row on
// GB10, 8 float4 loads ~30 us).
static constexpr int kArgmaxRowLoadsInFlight = 8;
// For 2-byte storage types (FP16/BF16), 4 x 16-byte uint4 loads hold 32 elements
// per thread per iteration with half the register footprint of 8 x uint4.
static constexpr int kArgmaxRowLoadsInFlight16 = 4;

/**
 * One thread's share of a block-cooperative argmax over columns [begin, end) of
 * a logits row of total length vocabSize, under the CPU argmax contract
 * (cpu/token_sample.cpp: maxVal = the dtype mask sentinel, maxIdx = 0, strict >).
 *
 * The thread visits its elements in ascending index order and replaces its
 * candidate only on a strictly larger value, so it ends with its lowest-index
 * maximum; the caller's block/split merge must apply the same rule (larger value,
 * then smaller index, absent never wins). The candidate starts ABSENT
 * (value -maskSentinelOrMax<T>: -inf for float/double, -65504 for half, -max for
 * bfloat16, index vocabSize): NaN never compares larger, so NaN is never
 * selected, a masked column is never a candidate, and a slice with no value above
 * the sentinel leaves every candidate absent.
 *
 * A unit-stride slice of 4-byte (float4) or 2-byte (uint4) elements whose start
 * (row + begin) is 16-byte aligned is read in 16-byte vectorized groups in
 * ascending index order per thread; the remainder, and every other layout, is
 * read element by element. The alignment test is on (row + begin), so it is
 * uniform across the block. With trackNan the thread also reports whether it saw
 * a NaN anywhere in [begin, end).
 */
template <typename T, typename V>
SD_DEVICE inline void argmaxScanRange(const T* row, LongType begin, LongType end, LongType vocabSize,
                                      LongType elemStride, V& localMax, LongType& localIdx,
                                      bool trackNan, bool& sawNan) {
  // The candidate starts at the mask sentinel of the STORAGE type T (-inf for float/double, the finite -65504 for half,
  // -max for bfloat16), which only a strictly larger value replaces: a masked column is never a candidate. The
  // sentinel of the accumulator type V would be -inf for a half/bfloat16 row read as float and let a masked column win.
  localMax = -static_cast<V>(DataTypeUtils::maskSentinelOrMax<T>());
  localIdx = vocabSize;  // ABSENT
  if (begin >= end) return;
  auto visit = [&](V val, LongType v) {
    if (trackNan && val != val) sawNan = true;
    if (val > localMax) {
      localMax = val;
      localIdx = v;
    }
  };
  LongType scalarStart = begin;
  const LongType len = end - begin;
  if constexpr (sizeof(T) == 4) {
    if (elemStride == 1 && (reinterpret_cast<uintptr_t>(row + begin) & 15) == 0) {
      constexpr int L = kArgmaxRowLoadsInFlight;
      const auto groups = reinterpret_cast<const float4*>(row + begin);
      const LongType groupCount = len / 4;
      const LongType span = static_cast<LongType>(blockDim.x) * L;
      for (LongType first = 0; first < groupCount; first += span) {
        float4 loaded[L];
#pragma unroll
        for (int u = 0; u < L; ++u) {
          const LongType q = first + static_cast<LongType>(u) * blockDim.x + threadIdx.x;
          if (q < groupCount) loaded[u] = groups[q];
        }
#pragma unroll
        for (int u = 0; u < L; ++u) {
          const LongType q = first + static_cast<LongType>(u) * blockDim.x + threadIdx.x;
          if (q < groupCount) {
            const T* lanes = reinterpret_cast<const T*>(&loaded[u]);
            const LongType baseIdx = begin + 4 * q;
            visit(static_cast<V>(lanes[0]), baseIdx);
            visit(static_cast<V>(lanes[1]), baseIdx + 1);
            visit(static_cast<V>(lanes[2]), baseIdx + 2);
            visit(static_cast<V>(lanes[3]), baseIdx + 3);
          }
        }
      }
      scalarStart = begin + groupCount * 4;
    }
  } else if constexpr (sizeof(T) == 2) {
    if (elemStride == 1 && (reinterpret_cast<uintptr_t>(row + begin) & 15) == 0) {
      constexpr int L = kArgmaxRowLoadsInFlight16;
      const auto groups = reinterpret_cast<const uint4*>(row + begin);
      const LongType groupCount = len / 8;
      const LongType span = static_cast<LongType>(blockDim.x) * L;
      for (LongType first = 0; first < groupCount; first += span) {
        uint4 loaded[L];
#pragma unroll
        for (int u = 0; u < L; ++u) {
          const LongType q = first + static_cast<LongType>(u) * blockDim.x + threadIdx.x;
          if (q < groupCount) loaded[u] = groups[q];
        }
#pragma unroll
        for (int u = 0; u < L; ++u) {
          const LongType q = first + static_cast<LongType>(u) * blockDim.x + threadIdx.x;
          if (q < groupCount) {
            const T* lanes = reinterpret_cast<const T*>(&loaded[u]);
            const LongType baseIdx = begin + 8 * q;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              visit(static_cast<V>(lanes[j]), baseIdx + j);
            }
          }
        }
      }
      scalarStart = begin + groupCount * 8;
    }
  }
  for (LongType v = scalarStart + threadIdx.x; v < end; v += blockDim.x)
    visit(static_cast<V>(row[v * elemStride]), v);
}

/**
 * Full-row convenience wrapper over argmaxScanRange for [0, vocabSize).
 */
template <typename T, typename V>
SD_DEVICE inline void argmaxScanRow(const T* row, LongType vocabSize, LongType elemStride,
                                    V& localMax, LongType& localIdx, bool trackNan, bool& sawNan) {
  argmaxScanRange<T, V>(row, 0, vocabSize, vocabSize, elemStride, localMax, localIdx, trackNan, sawNan);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_CUDA_ARGMAX_ROW_SCAN_CUH
