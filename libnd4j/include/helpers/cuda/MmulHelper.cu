/*
*  ******************************************************************************
*  *
*  *
*  * This program and the accompanying materials are made available under the
*  * terms of the Apache License, Version 2.0 which is available at
*  * https://www.apache.org/licenses/LICENSE-2.0.
*  *
*  * See the NOTICE file distributed with this work for additional
*  * information regarding copyright ownership.
*  * Unless required by applicable law or agreed to in writing, software
*  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
*  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
*  * License for the specific language governing permissions and limitations
*  * under the License.
*  *
*  * SPDX-License-Identifier: Apache-2.0
*  *****************************************************************************
*/

//
// @author raver119@gmail.com
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <helpers/BlasDelegation.h>
#include <helpers/PointersManager.h>
#include <string>
#include <helpers/ShapeUtils.h>
#include <ops/specials_cuda.h>
#include <ops/op_types.h>
#include <ops/declarable/helpers/matmul.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/dispatch/MatmulContractSlot.h>
#include <graph/kernelspec/MatmulEpilogueBinding.h>

#include <algorithm>
#include <atomic>
#include <graph/DspDiagnostics.h>
#include <graph/DspVerifyUtils.h>
#include <helpers/DebugHelper.h>
#include <graph/gpu/CapturedDeviceScratch.h>
#include <execution/ZludaRuntime.h>
#include <memory>
#include <mutex>
#include <numeric>
#include <unordered_map>
#include <utility>

#include "../MmulHelper.h"
#include "../cublasHelper.h"
#include "execution/cuda/LaunchDims.h"
#include <system/env_functions.h>
#include <system/Environment.h>
#include <config.h>
#if HAVE_CUTLASS
#include <helpers/CutlassGemmHelper.h>
#include <helpers/CutlassHelper.h>
#endif

// Declared in NativeDynamicShapePlan_batchgemm.cu — true when cuBLAS stream+workspace
// already configured for DSP gap loop. When true, skip cublasSetStream +
// reapplyCublasWorkspace + prepareSpecialUse/registerSpecialUse (arrays device-resident).
extern SD_TLS_EXPORT thread_local bool tl_cublasGapStreamReady;

namespace sd { namespace graph {
int recordActiveMmulFingerprintTriplet(const void* aPtr, size_t aBytes,
                                       const void* bPtr, size_t bBytes,
                                       const void* cPtr, size_t cBytes,
                                       cudaStream_t intendedStream,
                                       cudaStream_t handleStream,
                                       int mathMode, int pointerMode, int atomicsMode,
                                       bool deterministicWindow, bool ltDisabled,
                                       const void* workspacePtr, size_t workspaceBytes);
void recordActiveMmulOutputFingerprint(int ordinal, const void* cPtr, size_t cBytes,
                                       cudaStream_t handleStream);
} }

namespace sd {

template <typename X, typename Y, typename Z>
static SD_KERNEL void serialGemmKernel(const X* x, const Y* y, Z* z,
    const LongType* xs, const LongType* ys, const LongType* zs,
    LongType length, bool tx, bool ty, double alpha, double beta) {
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < length; i += static_cast<LongType>(gridDim.x) * blockDim.x)
    ops::helpers::matmulSerialElement(i, x, y, z, xs, ys, zs, tx, ty, alpha, beta);
}

// Fixed algorithm geometry, not runtime tuning knobs. Padding avoids shared-bank
// conflicts both for contiguous-K staging and output-parallel consumption.
// SERIAL_FMA tiled schedule parity: these constants and the
// layout predicate below now forward to the shared kernelspec copy
// (graph/kernelspec/MatmulContract.h/.cpp) instead of defining their own --
// Vulkan's recorder-side planner (VulkanSegmentRecorder.cpp) calls the exact
// same kernelspec::matmulSerialTileLayout/kMatmulSerialTile* so the
// tiled-vs-general schedule decision can never diverge between backends.
// Every downstream use in this file (serialGemmTiledKernel,
// launchSerialGemmTiled, MmulHelper::matmulSerial) is unchanged.
static constexpr LongType serialTileK = kernelspec::kMatmulSerialTileK;
static constexpr LongType serialTileN = kernelspec::kMatmulSerialTileN;
static constexpr LongType serialTileRows = kernelspec::kMatmulSerialTileRows;
static constexpr LongType serialTileSharedElements = kernelspec::kMatmulSerialTileSharedElements;

// High-M 2D register-tiled ordered-FMA schedule (64x64 output tile, 4x4 per thread across
// 256 threads, K-slab=32). Cuts B HBM re-reads by 16x vs 4-row staging while preserving the
// exact bit-identical strictly-ascending k = 0..K-1 matmulFma recurrence.
static constexpr LongType serialTile2DM = 64;
static constexpr LongType serialTile2DN = 64;
static constexpr LongType serialTile2DK = 32;
static constexpr LongType serialTile2DRegM = 4;
static constexpr LongType serialTile2DRegN = 4;
static constexpr LongType serialTile2DThreads =
    (serialTile2DM / serialTile2DRegM) * (serialTile2DN / serialTile2DRegN);
static constexpr LongType serialTile2DSharedElements =
    serialTile2DM * (serialTile2DK + 1) + serialTile2DN * (serialTile2DK + 1);

// Vectorized 128-bit warp-per-row dense GEMV for M=1 decode projections ([1,K] x [N,K]^T -> [1,N]):
// 4 warps/block (128 threads = 4 output rows/block), 8 FP16/BF16 elements per lane per load (uint4 __ldg),
// 2x K-unrolled (1 KB in flight per warp) with dual FP32 accumulators. Replaces cuBLAS gemvx blk=16
// slowpaths on large-N lm_head (HALF/BF16 -> FLOAT) and medium-N decode projections.
template <typename InT>
SD_DEVICE SD_INLINE float denseRowVecDot8(const uint4 a, const uint4 b, float acc) {
#if defined(HAS_FLOAT16)
  if constexpr (std::is_same<InT, float16>::value) {
    const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&a.x));
    const float2 b01 = __half22float2(*reinterpret_cast<const __half2*>(&b.x));
    acc = fmaf(a01.x, b01.x, acc);
    acc = fmaf(a01.y, b01.y, acc);
    const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&a.y));
    const float2 b23 = __half22float2(*reinterpret_cast<const __half2*>(&b.y));
    acc = fmaf(a23.x, b23.x, acc);
    acc = fmaf(a23.y, b23.y, acc);
    const float2 a45 = __half22float2(*reinterpret_cast<const __half2*>(&a.z));
    const float2 b45 = __half22float2(*reinterpret_cast<const __half2*>(&b.z));
    acc = fmaf(a45.x, b45.x, acc);
    acc = fmaf(a45.y, b45.y, acc);
    const float2 a67 = __half22float2(*reinterpret_cast<const __half2*>(&a.w));
    const float2 b67 = __half22float2(*reinterpret_cast<const __half2*>(&b.w));
    acc = fmaf(a67.x, b67.x, acc);
    acc = fmaf(a67.y, b67.y, acc);
    return acc;
  }
#endif
#if defined(HAS_BFLOAT16)
  if constexpr (std::is_same<InT, bfloat16>::value) {
    acc = fmaf(__uint_as_float((a.x & 0xFFFFu) << 16), __uint_as_float((b.x & 0xFFFFu) << 16), acc);
    acc = fmaf(__uint_as_float(a.x & 0xFFFF0000u),      __uint_as_float(b.x & 0xFFFF0000u),      acc);
    acc = fmaf(__uint_as_float((a.y & 0xFFFFu) << 16), __uint_as_float((b.y & 0xFFFFu) << 16), acc);
    acc = fmaf(__uint_as_float(a.y & 0xFFFF0000u),      __uint_as_float(b.y & 0xFFFF0000u),      acc);
    acc = fmaf(__uint_as_float((a.z & 0xFFFFu) << 16), __uint_as_float((b.z & 0xFFFFu) << 16), acc);
    acc = fmaf(__uint_as_float(a.z & 0xFFFF0000u),      __uint_as_float(b.z & 0xFFFF0000u),      acc);
    acc = fmaf(__uint_as_float((a.w & 0xFFFFu) << 16), __uint_as_float((b.w & 0xFFFFu) << 16), acc);
    acc = fmaf(__uint_as_float(a.w & 0xFFFF0000u),      __uint_as_float(b.w & 0xFFFF0000u),      acc);
    return acc;
  }
#endif
  return acc;
}

template <typename InT>
SD_DEVICE SD_INLINE void denseRowVecUnpack8(const uint4 a, float (&af)[8]) {
#if defined(HAS_FLOAT16)
  if constexpr (std::is_same<InT, float16>::value) {
    const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&a.x));
    const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&a.y));
    const float2 a45 = __half22float2(*reinterpret_cast<const __half2*>(&a.z));
    const float2 a67 = __half22float2(*reinterpret_cast<const __half2*>(&a.w));
    af[0] = a01.x; af[1] = a01.y; af[2] = a23.x; af[3] = a23.y;
    af[4] = a45.x; af[5] = a45.y; af[6] = a67.x; af[7] = a67.y;
    return;
  }
#endif
#if defined(HAS_BFLOAT16)
  if constexpr (std::is_same<InT, bfloat16>::value) {
    af[0] = __uint_as_float((a.x & 0xFFFFu) << 16);
    af[1] = __uint_as_float(a.x & 0xFFFF0000u);
    af[2] = __uint_as_float((a.y & 0xFFFFu) << 16);
    af[3] = __uint_as_float(a.y & 0xFFFF0000u);
    af[4] = __uint_as_float((a.z & 0xFFFFu) << 16);
    af[5] = __uint_as_float(a.z & 0xFFFF0000u);
    af[6] = __uint_as_float((a.w & 0xFFFFu) << 16);
    af[7] = __uint_as_float(a.w & 0xFFFF0000u);
    return;
  }
#endif
}

template <typename InT>
SD_DEVICE SD_INLINE float denseRowVecDot8Preunpacked(const float (&af)[8], const uint4 b, float acc) {
#if defined(HAS_FLOAT16)
  if constexpr (std::is_same<InT, float16>::value) {
    const float2 b01 = __half22float2(*reinterpret_cast<const __half2*>(&b.x));
    acc = fmaf(af[0], b01.x, acc);
    acc = fmaf(af[1], b01.y, acc);
    const float2 b23 = __half22float2(*reinterpret_cast<const __half2*>(&b.y));
    acc = fmaf(af[2], b23.x, acc);
    acc = fmaf(af[3], b23.y, acc);
    const float2 b45 = __half22float2(*reinterpret_cast<const __half2*>(&b.z));
    acc = fmaf(af[4], b45.x, acc);
    acc = fmaf(af[5], b45.y, acc);
    const float2 b67 = __half22float2(*reinterpret_cast<const __half2*>(&b.w));
    acc = fmaf(af[6], b67.x, acc);
    acc = fmaf(af[7], b67.y, acc);
    return acc;
  }
#endif
#if defined(HAS_BFLOAT16)
  if constexpr (std::is_same<InT, bfloat16>::value) {
    acc = fmaf(af[0], __uint_as_float((b.x & 0xFFFFu) << 16), acc);
    acc = fmaf(af[1], __uint_as_float(b.x & 0xFFFF0000u),      acc);
    acc = fmaf(af[2], __uint_as_float((b.y & 0xFFFFu) << 16), acc);
    acc = fmaf(af[3], __uint_as_float(b.y & 0xFFFF0000u),      acc);
    acc = fmaf(af[4], __uint_as_float((b.z & 0xFFFFu) << 16), acc);
    acc = fmaf(af[5], __uint_as_float(b.z & 0xFFFF0000u),      acc);
    acc = fmaf(af[6], __uint_as_float((b.w & 0xFFFFu) << 16), acc);
    acc = fmaf(af[7], __uint_as_float(b.w & 0xFFFF0000u),      acc);
    return acc;
  }
#endif
  return acc;
}

template <typename OutT>
SD_DEVICE SD_INLINE OutT denseRowVecConvertOut(float sum) {
#if defined(HAS_BFLOAT16) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  if constexpr (std::is_same<OutT, bfloat16>::value) {
    uint16_t bits;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(sum));
    bfloat16 out;
    out._data = bits;
    return out;
  }
#endif
  return static_cast<OutT>(sum);
}

// 1-row-per-warp (4 output rows/block) 4x-unrolled 128-bit streaming GEMV: keeps 2 KB of
// contiguous __ldcs weight row in flight per warp for maximal DRAM row-buffer locality on GB10
// (~250 GB/s on N<=8192 projections and float lm_head; N>8192 same-type BF16 routes to cuBLAS gemvx).
template <typename InT, typename OutT>
SD_KERNEL __launch_bounds__(128, 6) void denseRowVecGemv128Kernel(
    const InT* __restrict__ a,
    const InT* __restrict__ b,
    OutT* __restrict__ c,
    LongType N,
    LongType K,
    LongType lda) {
  const int warpId = static_cast<int>(threadIdx.x) >> 5;
  const int laneId = static_cast<int>(threadIdx.x) & 31;
  const LongType n = static_cast<LongType>(blockIdx.x) * 4 + warpId;
  if (n >= N) return;

  const uint4* aVec = reinterpret_cast<const uint4*>(a);
  const LongType kVec = K >> 3;
  const LongType ldaVec = lda >> 3;
  const uint4* bVec = reinterpret_cast<const uint4*>(b) + n * ldaVec;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;
  LongType kv = laneId;
  for (; kv + 96 < kVec; kv += 128) {
    const uint4 a0 = __ldg(aVec + kv);
    const uint4 b0 = __ldcs(bVec + kv);
    const uint4 a1 = __ldg(aVec + kv + 32);
    const uint4 b1 = __ldcs(bVec + kv + 32);
    const uint4 a2 = __ldg(aVec + kv + 64);
    const uint4 b2 = __ldcs(bVec + kv + 64);
    const uint4 a3 = __ldg(aVec + kv + 96);
    const uint4 b3 = __ldcs(bVec + kv + 96);
    acc0 = denseRowVecDot8<InT>(a0, b0, acc0);
    acc1 = denseRowVecDot8<InT>(a1, b1, acc1);
    acc2 = denseRowVecDot8<InT>(a2, b2, acc2);
    acc3 = denseRowVecDot8<InT>(a3, b3, acc3);
  }
  for (; kv < kVec; kv += 32) {
    const uint4 av = __ldg(aVec + kv);
    const uint4 bv = __ldcs(bVec + kv);
    acc0 = denseRowVecDot8<InT>(av, bv, acc0);
  }
  const float sum = sd::device::warpReduceSum<float>((acc0 + acc1) + (acc2 + acc3));
  if (laneId == 0) {
    c[n] = denseRowVecConvertOut<OutT>(sum);
  }
}

using SerialTileLayout = kernelspec::MatmulSerialTileLayout;

static bool serialTileLayout(NDArray* x, NDArray* y, NDArray* z, bool tx, bool ty,
                             SerialTileLayout& layout) {
  return kernelspec::matmulSerialTileLayout(x, y, z, tx, ty, layout);
}

template <typename T>
SD_DEVICE SD_INLINE void serialUnpack8ToFloat(const uint4 raw, float out[8]) {
#if defined(HAS_FLOAT16)
  if constexpr (std::is_same<T, float16>::value) {
    const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    const float2 a45 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
    const float2 a67 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
    out[0] = a01.x; out[1] = a01.y; out[2] = a23.x; out[3] = a23.y;
    out[4] = a45.x; out[5] = a45.y; out[6] = a67.x; out[7] = a67.y;
    return;
  }
#endif
#if defined(HAS_BFLOAT16)
  if constexpr (std::is_same<T, bfloat16>::value) {
    out[0] = __uint_as_float((raw.x & 0xFFFFu) << 16);
    out[1] = __uint_as_float(raw.x & 0xFFFF0000u);
    out[2] = __uint_as_float((raw.y & 0xFFFFu) << 16);
    out[3] = __uint_as_float(raw.y & 0xFFFF0000u);
    out[4] = __uint_as_float((raw.z & 0xFFFFu) << 16);
    out[5] = __uint_as_float(raw.z & 0xFFFF0000u);
    out[6] = __uint_as_float((raw.w & 0xFFFFu) << 16);
    out[7] = __uint_as_float(raw.w & 0xFFFF0000u);
    return;
  }
#endif
}

// Warp-per-column bit-exact SERIAL_FMA kernel for narrow-N, low-M projections (e.g. Qwen3.6
// GDN ssm_alpha/ssm_beta M=1..32, N=48, K=5120): launches 1 warp (32 threads) per output
// column so all N columns run in parallel across SMs, cooperatively staging 256-element K slabs
// of Y via 128-bit uint4/float4 __ldg loads while each lane r < M executes the strictly ascending
// k = 0..K-1 matmulFma recurrence (100% bit-identical to serialGemmKernel).
template <typename X, typename Y, typename Z>
static SD_KERNEL __launch_bounds__(32, 8) void serialGemmNarrowWarpKernel(
    const X* __restrict__ x, const Y* __restrict__ y, Z* __restrict__ z,
    SerialTileLayout layout, double alpha, double beta) {
  __shared__ float sY[256];
  const int lane = static_cast<int>(threadIdx.x);
  const bool activeRow = (lane < layout.m);
  const X* xRow = activeRow ? (x + static_cast<LongType>(lane) * layout.aRow) : x;
  const bool xAligned16 = activeRow && ((reinterpret_cast<uintptr_t>(xRow) & 15u) == 0u);

  for (LongType col = static_cast<LongType>(blockIdx.x); col < layout.n; col += static_cast<LongType>(gridDim.x)) {
    const Y* yRow = y + col * layout.k;
    const bool yAligned16 = ((reinterpret_cast<uintptr_t>(yRow) & 15u) == 0u);
    float sum = 0.0f;

    for (LongType firstK = 0; firstK < layout.k; firstK += 256) {
      const int activeK = static_cast<int>(layout.k - firstK < 256 ? layout.k - firstK : 256);
      if constexpr (std::is_same<Y, float16>::value || std::is_same<Y, bfloat16>::value) {
        if (activeK == 256 && yAligned16) {
          const uint4 raw = __ldg(reinterpret_cast<const uint4*>(yRow + firstK) + lane);
          float yv[8];
          serialUnpack8ToFloat<Y>(raw, yv);
          const int base = lane << 3;
          #pragma unroll
          for (int j = 0; j < 8; ++j) sY[base + j] = yv[j];
        } else {
          for (int k = lane; k < activeK; k += 32) sY[k] = static_cast<float>(yRow[firstK + k]);
        }
      } else if constexpr (std::is_same<Y, float>::value) {
        if (activeK == 256 && yAligned16) {
          const auto* yVec = reinterpret_cast<const float4*>(yRow + firstK);
          const float4 v0 = __ldg(yVec + lane);
          const float4 v1 = __ldg(yVec + 32 + lane);
          const int b0 = lane << 2;
          sY[b0 + 0] = v0.x; sY[b0 + 1] = v0.y; sY[b0 + 2] = v0.z; sY[b0 + 3] = v0.w;
          const int b1 = (32 + lane) << 2;
          sY[b1 + 0] = v1.x; sY[b1 + 1] = v1.y; sY[b1 + 2] = v1.z; sY[b1 + 3] = v1.w;
        } else {
          for (int k = lane; k < activeK; k += 32) sY[k] = static_cast<float>(yRow[firstK + k]);
        }
      } else {
        for (int k = lane; k < activeK; k += 32) sY[k] = static_cast<float>(yRow[firstK + k]);
      }
      __syncwarp();

      if (activeRow) {
        if constexpr (std::is_same<X, float16>::value || std::is_same<X, bfloat16>::value) {
          if (activeK == 256 && xAligned16) {
            const auto* xVec = reinterpret_cast<const uint4*>(xRow + firstK);
            for (int kv = 0; kv < 32; ++kv) {
              const uint4 raw = __ldg(xVec + kv);
              float xv[8];
              serialUnpack8ToFloat<X>(raw, xv);
              const int kb = kv << 3;
              #pragma unroll
              for (int j = 0; j < 8; ++j) {
                sum = ops::helpers::matmulFma(xv[j], sY[kb + j], sum);
              }
            }
          } else {
            for (int k = 0; k < activeK; ++k) {
              sum = ops::helpers::matmulFma(static_cast<float>(xRow[firstK + k]), sY[k], sum);
            }
          }
        } else if constexpr (std::is_same<X, float>::value) {
          if (activeK == 256 && xAligned16) {
            const auto* xVec = reinterpret_cast<const float4*>(xRow + firstK);
            for (int kv = 0; kv < 64; ++kv) {
              const float4 xv = __ldg(xVec + kv);
              const int kb = kv << 2;
              sum = ops::helpers::matmulFma(xv.x, sY[kb + 0], sum);
              sum = ops::helpers::matmulFma(xv.y, sY[kb + 1], sum);
              sum = ops::helpers::matmulFma(xv.z, sY[kb + 2], sum);
              sum = ops::helpers::matmulFma(xv.w, sY[kb + 3], sum);
            }
          } else {
            for (int k = 0; k < activeK; ++k) {
              sum = ops::helpers::matmulFma(static_cast<float>(xRow[firstK + k]), sY[k], sum);
            }
          }
        } else {
          for (int k = 0; k < activeK; ++k) {
            sum = ops::helpers::matmulFma(static_cast<float>(xRow[firstK + k]), sY[k], sum);
          }
        }
      }
      __syncwarp();
    }

    if (activeRow) {
      const LongType offset = static_cast<LongType>(lane) * layout.cRow + col * layout.cCol;
      float result = ops::helpers::matmulMultiply(static_cast<float>(alpha), sum);
      if (beta != 0.0)
        result = ops::helpers::matmulFma(static_cast<float>(beta), static_cast<float>(z[offset]), result);
      z[offset] = static_cast<Z>(result);
    }
  }
}

template <typename X, typename Y, typename Z, int TileM = static_cast<int>(serialTile2DM)>
static SD_KERNEL __launch_bounds__(256, 2) void serialGemmTiled2DKernel(
    const X* __restrict__ x, const Y* __restrict__ y, Z* __restrict__ z,
    SerialTileLayout layout, double alpha, double beta) {
  using AccT = typename simdOps::AggregateType<Z>::type;
  constexpr int RegM = TileM / 16;
  constexpr int TileN = static_cast<int>(serialTile2DN);
  constexpr int TileK = static_cast<int>(serialTile2DK);
  const LongType nTiles = (layout.n - 1) / TileN + 1;
  const LongType mTiles = (layout.m - 1) / TileM + 1;
  const LongType tiles = mTiles * nTiles;
  const int tid = threadIdx.x;
  const int ty = tid >> 4;
  const int tx = tid & 15;
  const int vecRow = tid >> 2;
  const int vecK0 = (tid & 3) << 3;
  extern __shared__ unsigned char sharedStorage[];

  if constexpr (std::is_same<AccT, float>::value && TileM == 64 && TileN == 64 && TileK == 32 &&
                RegM == 4 && static_cast<int>(serialTile2DRegN) == 4) {
    // Double-buffered 64x64x32 SMEM with XOR-swizzled stride=64 (32,768 B total, exact 16B
    // alignment for float4 LDS.128, ZERO bank conflicts on BOTH 8-element transposed STS.32
    // stores and float4 LDS.128 reads!). Register double-buffering (av/bv prefetch) hides
    // LDS.128 latency behind the 16 FMAs, while accumulating k = 0..K-1 in strictly ascending
    // matmulFma order (100% bit-exact).
    constexpr int kStride = 64;
    constexpr int kStageMat = TileK * kStride;       // 2,048 floats (8,192 B)
    constexpr int kStagePair = 2 * kStageMat;        // 4,096 floats (16,384 B)
    float* smemBase = reinterpret_cast<float*>(sharedStorage);
    const float alphaF = static_cast<float>(alpha);
    const float betaF = static_cast<float>(beta);
    const int swzVecRow = vecRow ^ ((tid & 3) << 3);

    auto loadFullStage = [&](int stage, LongType firstRow, LongType firstCol, LongType firstK, int activeK) {
      float* aTile = smemBase + stage * kStagePair;
      float* bTile = aTile + kStageMat;
      if constexpr (std::is_same<X, float16>::value || std::is_same<X, bfloat16>::value) {
        if (activeK == TileK) {
          if (firstRow + vecRow < layout.m) {
            const X* xPtr = x + (firstRow + vecRow) * layout.aRow + firstK + vecK0;
            if ((reinterpret_cast<uintptr_t>(xPtr) & 15u) == 0u) {
              float xv[8];
              serialUnpack8ToFloat<X>(__ldg(reinterpret_cast<const uint4*>(xPtr)), xv);
              #pragma unroll
              for (int j = 0; j < 8; ++j) aTile[(vecK0 + j) * kStride + swzVecRow] = xv[j];
            } else {
              #pragma unroll
              for (int j = 0; j < 8; ++j) aTile[(vecK0 + j) * kStride + swzVecRow] = static_cast<float>(xPtr[j]);
            }
          } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) aTile[(vecK0 + j) * kStride + swzVecRow] = 0.0f;
          }
        } else {
          for (int i = tid; i < TileM * activeK; i += blockDim.x) {
            const int r = i / activeK, k = i - r * activeK;
            aTile[k * kStride + (r ^ (((k >> 3) & 3) << 3))] = (firstRow + r < layout.m)
                ? static_cast<float>(x[(firstRow + r) * layout.aRow + firstK + k]) : 0.0f;
          }
        }
      } else if constexpr (std::is_same<X, float>::value) {
        if (activeK == TileK) {
          const int f4K0 = (tid & 7) << 2;
          const int f4RowBase = tid >> 3;
          const int f4Swz = ((tid >> 1) & 3) << 3;
          #pragma unroll
          for (int pass = 0; pass < TileM; pass += 32) {
            const int r = f4RowBase + pass;
            const int swzR = r ^ f4Swz;
            if (firstRow + r < layout.m) {
              const float* xPtr = x + (firstRow + r) * layout.aRow + firstK + f4K0;
              if ((reinterpret_cast<uintptr_t>(xPtr) & 15u) == 0u) {
                const float4 fv = __ldg(reinterpret_cast<const float4*>(xPtr));
                aTile[(f4K0 + 0) * kStride + swzR] = fv.x;
                aTile[(f4K0 + 1) * kStride + swzR] = fv.y;
                aTile[(f4K0 + 2) * kStride + swzR] = fv.z;
                aTile[(f4K0 + 3) * kStride + swzR] = fv.w;
              } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) aTile[(f4K0 + j) * kStride + swzR] = __ldg(xPtr + j);
              }
            } else {
              #pragma unroll
              for (int j = 0; j < 4; ++j) aTile[(f4K0 + j) * kStride + swzR] = 0.0f;
            }
          }
        } else {
          for (int i = tid; i < TileM * activeK; i += blockDim.x) {
            const int r = i / activeK, k = i - r * activeK;
            aTile[k * kStride + (r ^ (((k >> 3) & 3) << 3))] = (firstRow + r < layout.m)
                ? __ldg(x + (firstRow + r) * layout.aRow + firstK + k) : 0.0f;
          }
        }
      } else {
        for (int i = tid; i < TileM * activeK; i += blockDim.x) {
          const int r = i / activeK, k = i - r * activeK;
          aTile[k * kStride + (r ^ (((k >> 3) & 3) << 3))] = (firstRow + r < layout.m)
              ? static_cast<float>(x[(firstRow + r) * layout.aRow + firstK + k]) : 0.0f;
        }
      }

      if constexpr (std::is_same<Y, float16>::value || std::is_same<Y, bfloat16>::value) {
        if (activeK == TileK) {
          if (firstCol + vecRow < layout.n) {
            const Y* yPtr = y + (firstCol + vecRow) * layout.k + firstK + vecK0;
            if ((reinterpret_cast<uintptr_t>(yPtr) & 15u) == 0u) {
              float yv[8];
              serialUnpack8ToFloat<Y>(__ldg(reinterpret_cast<const uint4*>(yPtr)), yv);
              #pragma unroll
              for (int j = 0; j < 8; ++j) bTile[(vecK0 + j) * kStride + swzVecRow] = yv[j];
            } else {
              #pragma unroll
              for (int j = 0; j < 8; ++j) bTile[(vecK0 + j) * kStride + swzVecRow] = static_cast<float>(yPtr[j]);
            }
          } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) bTile[(vecK0 + j) * kStride + swzVecRow] = 0.0f;
          }
        } else {
          for (int i = tid; i < TileN * activeK; i += blockDim.x) {
            const int n = i / activeK, k = i - n * activeK;
            bTile[k * kStride + (n ^ (((k >> 3) & 3) << 3))] = (firstCol + n < layout.n)
                ? static_cast<float>(y[(firstCol + n) * layout.k + firstK + k]) : 0.0f;
          }
        }
      } else if constexpr (std::is_same<Y, float>::value) {
        if (activeK == TileK) {
          const int f4K0 = (tid & 7) << 2;
          const int f4ColBase = tid >> 3;
          const int f4Swz = ((tid >> 1) & 3) << 3;
          #pragma unroll
          for (int pass = 0; pass < TileN; pass += 32) {
            const int n = f4ColBase + pass;
            const int swzN = n ^ f4Swz;
            if (firstCol + n < layout.n) {
              const float* yPtr = y + (firstCol + n) * layout.k + firstK + f4K0;
              if ((reinterpret_cast<uintptr_t>(yPtr) & 15u) == 0u) {
                const float4 fv = __ldg(reinterpret_cast<const float4*>(yPtr));
                bTile[(f4K0 + 0) * kStride + swzN] = fv.x;
                bTile[(f4K0 + 1) * kStride + swzN] = fv.y;
                bTile[(f4K0 + 2) * kStride + swzN] = fv.z;
                bTile[(f4K0 + 3) * kStride + swzN] = fv.w;
              } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) bTile[(f4K0 + j) * kStride + swzN] = __ldg(yPtr + j);
              }
            } else {
              #pragma unroll
              for (int j = 0; j < 4; ++j) bTile[(f4K0 + j) * kStride + swzN] = 0.0f;
            }
          }
        } else {
          for (int i = tid; i < TileN * activeK; i += blockDim.x) {
            const int n = i / activeK, k = i - n * activeK;
            bTile[k * kStride + (n ^ (((k >> 3) & 3) << 3))] = (firstCol + n < layout.n)
                ? __ldg(y + (firstCol + n) * layout.k + firstK + k) : 0.0f;
          }
        }
      } else {
        for (int i = tid; i < TileN * activeK; i += blockDim.x) {
          const int n = i / activeK, k = i - n * activeK;
          bTile[k * kStride + (n ^ (((k >> 3) & 3) << 3))] = (firstCol + n < layout.n)
              ? static_cast<float>(y[(firstCol + n) * layout.k + firstK + k]) : 0.0f;
        }
      }
    };

    const bool fastAligned16 =
        ((layout.k & 7) == 0) && ((layout.aRow & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u);
    const int ty4 = ty << 2;
    const int tx4 = tx << 2;

    for (LongType tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
      const LongType firstRow = (tile / nTiles) * TileM;
      const LongType firstCol = (tile % nTiles) * TileN;
      float sums[4][4] = {};

      if (layout.k > 0) {
        int curStage = 0;
        const int firstActiveK = static_cast<int>(layout.k < TileK ? layout.k : TileK);
        loadFullStage(0, firstRow, firstCol, 0, firstActiveK);
        __syncthreads();

        for (LongType firstK = 0; firstK < layout.k;) {
          const int activeK = static_cast<int>(layout.k - firstK < TileK ? (layout.k - firstK) : TileK);
          const LongType nextK = firstK + activeK;
          const bool hasNext = (nextK < layout.k);
          const int nextActiveK = hasNext ? static_cast<int>(layout.k - nextK < TileK ? (layout.k - nextK) : TileK) : 0;
          const int nextStage = curStage ^ 1;

          // Register-pipelined global LDG.128 prefetch for 16-bit operands: overlaps next K-tile
          // global load latency 100% with the 512 FMAs of the current tile!
          bool prefetched16 = false;
          uint4 prefA{}, prefB{};
          if constexpr ((std::is_same<X, float16>::value || std::is_same<X, bfloat16>::value) &&
                        (std::is_same<Y, float16>::value || std::is_same<Y, bfloat16>::value)) {
            if (hasNext && nextActiveK == TileK && fastAligned16) {
              prefetched16 = true;
              if (firstRow + vecRow < layout.m) {
                prefA = __ldg(reinterpret_cast<const uint4*>(x + (firstRow + vecRow) * layout.aRow + nextK + vecK0));
              }
              if (firstCol + vecRow < layout.n) {
                prefB = __ldg(reinterpret_cast<const uint4*>(y + (firstCol + vecRow) * layout.k + nextK + vecK0));
              }
            }
          }

          const float* aStage = smemBase + curStage * kStagePair;
          const float* bStage = aStage + kStageMat;
          auto accum4x4 = [&](float4 av, float4 bv) {
            sums[0][0] = ops::helpers::matmulFma(av.x, bv.x, sums[0][0]);
            sums[0][1] = ops::helpers::matmulFma(av.x, bv.y, sums[0][1]);
            sums[0][2] = ops::helpers::matmulFma(av.x, bv.z, sums[0][2]);
            sums[0][3] = ops::helpers::matmulFma(av.x, bv.w, sums[0][3]);
            sums[1][0] = ops::helpers::matmulFma(av.y, bv.x, sums[1][0]);
            sums[1][1] = ops::helpers::matmulFma(av.y, bv.y, sums[1][1]);
            sums[1][2] = ops::helpers::matmulFma(av.y, bv.z, sums[1][2]);
            sums[1][3] = ops::helpers::matmulFma(av.y, bv.w, sums[1][3]);
            sums[2][0] = ops::helpers::matmulFma(av.z, bv.x, sums[2][0]);
            sums[2][1] = ops::helpers::matmulFma(av.z, bv.y, sums[2][1]);
            sums[2][2] = ops::helpers::matmulFma(av.z, bv.z, sums[2][2]);
            sums[2][3] = ops::helpers::matmulFma(av.z, bv.w, sums[2][3]);
            sums[3][0] = ops::helpers::matmulFma(av.w, bv.x, sums[3][0]);
            sums[3][1] = ops::helpers::matmulFma(av.w, bv.y, sums[3][1]);
            sums[3][2] = ops::helpers::matmulFma(av.w, bv.z, sums[3][2]);
            sums[3][3] = ops::helpers::matmulFma(av.w, bv.w, sums[3][3]);
          };

          if (activeK == TileK) {
            float4 avCur = *reinterpret_cast<const float4*>(aStage + ty4);
            float4 bvCur = *reinterpret_cast<const float4*>(bStage + tx4);
            #pragma unroll
            for (int kg = 0; kg < 4; ++kg) {
              const int aOff = ty4 ^ (kg << 3);
              const int bOff = tx4 ^ (kg << 3);
              const int aNextGrp = ty4 ^ (((kg + 1) & 3) << 3);
              const int bNextGrp = tx4 ^ (((kg + 1) & 3) << 3);
              #pragma unroll
              for (int kj = 0; kj < 8; ++kj) {
                const int k = (kg << 3) + kj;
                float4 avNxt, bvNxt;
                if (k + 1 < TileK) {
                  const int nAOff = (kj < 7) ? aOff : aNextGrp;
                  const int nBOff = (kj < 7) ? bOff : bNextGrp;
                  avNxt = *reinterpret_cast<const float4*>(aStage + (k + 1) * kStride + nAOff);
                  bvNxt = *reinterpret_cast<const float4*>(bStage + (k + 1) * kStride + nBOff);
                }
                accum4x4(avCur, bvCur);
                if (k + 1 < TileK) {
                  avCur = avNxt;
                  bvCur = bvNxt;
                }
              }
            }
          } else {
            for (int k = 0; k < activeK; ++k) {
              const int swz = ((k >> 3) & 3) << 3;
              const float4 av = *reinterpret_cast<const float4*>(aStage + k * kStride + (ty4 ^ swz));
              const float4 bv = *reinterpret_cast<const float4*>(bStage + k * kStride + (tx4 ^ swz));
              accum4x4(av, bv);
            }
          }

          if (hasNext) {
            if constexpr ((std::is_same<X, float16>::value || std::is_same<X, bfloat16>::value) &&
                          (std::is_same<Y, float16>::value || std::is_same<Y, bfloat16>::value)) {
              if (prefetched16) {
                float* aNext = smemBase + nextStage * kStagePair;
                float* bNext = aNext + kStageMat;
                if (firstRow + vecRow < layout.m) {
                  float xv[8];
                  serialUnpack8ToFloat<X>(prefA, xv);
                  #pragma unroll
                  for (int j = 0; j < 8; ++j) aNext[(vecK0 + j) * kStride + swzVecRow] = xv[j];
                } else {
                  #pragma unroll
                  for (int j = 0; j < 8; ++j) aNext[(vecK0 + j) * kStride + swzVecRow] = 0.0f;
                }
                if (firstCol + vecRow < layout.n) {
                  float yv[8];
                  serialUnpack8ToFloat<Y>(prefB, yv);
                  #pragma unroll
                  for (int j = 0; j < 8; ++j) bNext[(vecK0 + j) * kStride + swzVecRow] = yv[j];
                } else {
                  #pragma unroll
                  for (int j = 0; j < 8; ++j) bNext[(vecK0 + j) * kStride + swzVecRow] = 0.0f;
                }
              } else {
                loadFullStage(nextStage, firstRow, firstCol, nextK, nextActiveK);
              }
            } else {
              loadFullStage(nextStage, firstRow, firstCol, nextK, nextActiveK);
            }
            __syncthreads();
            curStage = nextStage;
          }
          firstK = nextK;
        }
      }

      const LongType col0 = firstCol + tx * 4;
      const bool fullCol4 = (layout.cCol == 1) && (col0 + 3 < layout.n);
      #pragma unroll
      for (int rm = 0; rm < 4; ++rm) {
        const LongType row = firstRow + ty * 4 + rm;
        if (row < layout.m) {
          if constexpr (std::is_same<Z, float>::value) {
            float* zPtr = z + row * layout.cRow + col0;
            if (fullCol4 && ((reinterpret_cast<uintptr_t>(zPtr) & 15u) == 0u)) {
              float r0 = ops::helpers::matmulMultiply(alphaF, sums[rm][0]);
              float r1 = ops::helpers::matmulMultiply(alphaF, sums[rm][1]);
              float r2 = ops::helpers::matmulMultiply(alphaF, sums[rm][2]);
              float r3 = ops::helpers::matmulMultiply(alphaF, sums[rm][3]);
              if (beta != 0.0) {
                const float4 prev = *reinterpret_cast<const float4*>(zPtr);
                r0 = ops::helpers::matmulFma(betaF, prev.x, r0);
                r1 = ops::helpers::matmulFma(betaF, prev.y, r1);
                r2 = ops::helpers::matmulFma(betaF, prev.z, r2);
                r3 = ops::helpers::matmulFma(betaF, prev.w, r3);
              }
              *reinterpret_cast<float4*>(zPtr) = make_float4(r0, r1, r2, r3);
              continue;
            }
          }
          #pragma unroll
          for (int rn = 0; rn < 4; ++rn) {
            const LongType col = col0 + rn;
            if (col < layout.n) {
              const LongType offset = row * layout.cRow + col * layout.cCol;
              float result = ops::helpers::matmulMultiply(alphaF, sums[rm][rn]);
              if (beta != 0.0)
                result = ops::helpers::matmulFma(betaF, static_cast<float>(z[offset]), result);
              z[offset] = static_cast<Z>(result);
            }
          }
        }
      }
      if (tile + gridDim.x < tiles) {
        __syncthreads();
      }
    }
    return;
  }

  constexpr int aStride = TileM + 1;
  constexpr int bStride = TileN + 1;
  auto* aTile = reinterpret_cast<AccT*>(sharedStorage);
  AccT* bTile = aTile + TileK * aStride;
  for (LongType tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    const LongType firstRow = (tile / nTiles) * TileM;
    const LongType firstCol = (tile % nTiles) * TileN;
    AccT sums[RegM][serialTile2DRegN] = {};
    for (LongType firstK = 0; firstK < layout.k;) {
      const int activeK = static_cast<int>(layout.k - firstK < TileK ?
                                           layout.k - firstK : TileK);
      for (int i = tid; i < TileM * activeK; i += blockDim.x) {
        const int r = i / activeK, k = i % activeK;
        aTile[k * aStride + r] = (firstRow + r < layout.m)
            ? static_cast<AccT>(x[(firstRow + r) * layout.aRow + firstK + k]) : static_cast<AccT>(0);
      }
      for (int i = tid; i < TileN * activeK; i += blockDim.x) {
        const int n = i / activeK, k = i % activeK;
        bTile[k * bStride + n] = (firstCol + n < layout.n)
            ? static_cast<AccT>(y[(firstCol + n) * layout.k + firstK + k]) : static_cast<AccT>(0);
      }
      __syncthreads();
      #pragma unroll 4
      for (int k = 0; k < activeK; ++k) {
        const AccT* aRowK = aTile + k * aStride + ty * RegM;
        const AccT* bRowK = bTile + k * bStride + tx;
        AccT aVals[RegM];
        AccT bVals[serialTile2DRegN];
        #pragma unroll
        for (int rm = 0; rm < RegM; ++rm) aVals[rm] = aRowK[rm];
        #pragma unroll
        for (int rn = 0; rn < serialTile2DRegN; ++rn) bVals[rn] = bRowK[rn * 16];
        #pragma unroll
        for (int rm = 0; rm < RegM; ++rm) {
          #pragma unroll
          for (int rn = 0; rn < serialTile2DRegN; ++rn) {
            sums[rm][rn] = ops::helpers::matmulFma(aVals[rm], bVals[rn], sums[rm][rn]);
          }
        }
      }
      __syncthreads();
      firstK += activeK;
    }
    #pragma unroll
    for (int rm = 0; rm < RegM; ++rm) {
      const LongType row = firstRow + ty * RegM + rm;
      if (row < layout.m) {
        #pragma unroll
        for (int rn = 0; rn < serialTile2DRegN; ++rn) {
          const LongType col = firstCol + tx + rn * 16;
          if (col < layout.n) {
            const LongType offset = row * layout.cRow + col * layout.cCol;
            AccT result = ops::helpers::matmulMultiply(static_cast<AccT>(alpha), sums[rm][rn]);
            if (beta != 0.0)
              result = ops::helpers::matmulFma(static_cast<AccT>(beta), static_cast<AccT>(z[offset]), result);
            z[offset] = static_cast<Z>(result);
          }
        }
      }
    }
  }
}

template <typename T>
static SD_DEVICE SD_INLINE float4 serialUnpack4ToFloat4(uint2 packed) {
  if constexpr (std::is_same<T, float16>::value) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&packed.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&packed.y));
    return make_float4(f0.x, f0.y, f1.x, f1.y);
  } else {
    return make_float4(
        __uint_as_float((packed.x & 0xFFFFu) << 16),
        __uint_as_float(packed.x & 0xFFFF0000u),
        __uint_as_float((packed.y & 0xFFFFu) << 16),
        __uint_as_float(packed.y & 0xFFFF0000u));
  }
}

// Bit-exact narrow-N 16x16x64 tiled serial-FMA kernel with 256 threads/block (8 warps/CTA,
// 1 output per thread, row-major [16][68] float4 SMEM) for tall-skinny matrices (layout.n <= 64,
// e.g. M=256..2048, N=48, K=5120 in Qwen3.6 in_proj_a/in_proj_b). Keeps all 4 warp schedulers
// active even at M=256 (g=48, 8 warps/SM vs 2), cuts register usage from 96 -> ~32 (~40 warps/SM
// at M=2048), uses 128-bit coalesced uint2 loads + STS.128/LDS.128 (0.5 LDS/FMA), and accumulates
// k = 0..K-1 in strictly ascending matmulFma order.
template <typename X, typename Y, typename Z>
static SD_KERNEL __launch_bounds__(256, 4) void serialGemmTiled2DNarrowKernel(
    const X* __restrict__ x, const Y* __restrict__ y, Z* __restrict__ z,
    SerialTileLayout layout, double alpha, double beta) {
  using AccT = typename simdOps::AggregateType<Z>::type;
  constexpr int kTileM = 16;
  constexpr int kTileN = 16;
  constexpr int kTileK = 64;
  constexpr int kRowStride = 68;  // 64 + 4 padding (16B aligned for float4 STS.128/LDS.128): 2 * 16 * 68 * 4 = 8704B
  extern __shared__ unsigned char sharedStorage[];
  auto* aTile = reinterpret_cast<AccT*>(sharedStorage);
  AccT* bTile = aTile + kTileM * kRowStride;
  const LongType nTiles = (layout.n - 1) / kTileN + 1;
  const LongType mTiles = (layout.m - 1) / kTileM + 1;
  const LongType tiles = mTiles * nTiles;
  const int tid = threadIdx.x;          // 0..255
  const int ty = tid >> 4;              // 0..15 (output row)
  const int tx = tid & 15;              // 0..15 (output col)
  const int loadRow = ty;               // 0..15
  const int loadK0 = tx << 2;           // 0, 4, ..., 60 (4 elems/thread = 128B coalesced per half-warp)

  for (LongType tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    const LongType firstRow = (tile / nTiles) * kTileM;
    const LongType firstCol = (tile % nTiles) * kTileN;
    AccT sum = static_cast<AccT>(0);
    for (LongType firstK = 0; firstK < layout.k;) {
      const int activeK = static_cast<int>(layout.k - firstK < kTileK ? layout.k - firstK : kTileK);
      if constexpr ((std::is_same<X, float16>::value || std::is_same<X, bfloat16>::value) &&
                    (std::is_same<Y, float16>::value || std::is_same<Y, bfloat16>::value) &&
                    std::is_same<AccT, float>::value) {
        if (activeK == kTileK) {
          float4 aVec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          if (firstRow + loadRow < layout.m) {
            const X* xPtr = x + (firstRow + loadRow) * layout.aRow + firstK + loadK0;
            if ((reinterpret_cast<uintptr_t>(xPtr) & 7u) == 0u) {
              aVec = serialUnpack4ToFloat4<X>(__ldg(reinterpret_cast<const uint2*>(xPtr)));
            } else {
              aVec = make_float4(static_cast<float>(xPtr[0]), static_cast<float>(xPtr[1]),
                                 static_cast<float>(xPtr[2]), static_cast<float>(xPtr[3]));
            }
          }
          float4 bVec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          if (firstCol + loadRow < layout.n) {
            const Y* yPtr = y + (firstCol + loadRow) * layout.k + firstK + loadK0;
            if ((reinterpret_cast<uintptr_t>(yPtr) & 7u) == 0u) {
              bVec = serialUnpack4ToFloat4<Y>(__ldg(reinterpret_cast<const uint2*>(yPtr)));
            } else {
              bVec = make_float4(static_cast<float>(yPtr[0]), static_cast<float>(yPtr[1]),
                                 static_cast<float>(yPtr[2]), static_cast<float>(yPtr[3]));
            }
          }
          *reinterpret_cast<float4*>(aTile + loadRow * kRowStride + loadK0) = aVec;
          *reinterpret_cast<float4*>(bTile + loadRow * kRowStride + loadK0) = bVec;
          __syncthreads();
          const float* aRow = aTile + ty * kRowStride;
          const float* bRow = bTile + tx * kRowStride;
          #pragma unroll 4
          for (int k = 0; k < kTileK; k += 4) {
            const float4 a4 = *reinterpret_cast<const float4*>(aRow + k);
            const float4 b4 = *reinterpret_cast<const float4*>(bRow + k);
            sum = ops::helpers::matmulFma(a4.x, b4.x, sum);
            sum = ops::helpers::matmulFma(a4.y, b4.y, sum);
            sum = ops::helpers::matmulFma(a4.z, b4.z, sum);
            sum = ops::helpers::matmulFma(a4.w, b4.w, sum);
          }
          __syncthreads();
          firstK += kTileK;
          continue;
        }
      }
      for (int i = tid; i < kTileM * activeK; i += 256) {
        const int r = i / activeK;
        const int k = i % activeK;
        aTile[r * kRowStride + k] = (firstRow + r < layout.m)
            ? static_cast<AccT>(x[(firstRow + r) * layout.aRow + firstK + k]) : static_cast<AccT>(0);
        bTile[r * kRowStride + k] = (firstCol + r < layout.n)
            ? static_cast<AccT>(y[(firstCol + r) * layout.k + firstK + k]) : static_cast<AccT>(0);
      }
      __syncthreads();
      const AccT* aRow = aTile + ty * kRowStride;
      const AccT* bRow = bTile + tx * kRowStride;
      #pragma unroll 8
      for (int k = 0; k < activeK; ++k) {
        sum = ops::helpers::matmulFma(aRow[k], bRow[k], sum);
      }
      __syncthreads();
      firstK += activeK;
    }
    const LongType row = firstRow + ty;
    const LongType col = firstCol + tx;
    if (row < layout.m && col < layout.n) {
      const LongType offset = row * layout.cRow + col * layout.cCol;
      AccT result = ops::helpers::matmulMultiply(static_cast<AccT>(alpha), sum);
      if (beta != 0.0)
        result = ops::helpers::matmulFma(static_cast<AccT>(beta), static_cast<AccT>(z[offset]), result);
      z[offset] = static_cast<Z>(result);
    }
  }
}

// Bit-exact 32x32x64 2x2 register-blocked, 2-stage double-buffered uint16_t SMEM narrow-N serial-FMA
// kernel (256 threads = 16x16 grid, 4 outputs/thread, 1 uint4 LDG.128 per thread for A and B per 64-K step,
// 18 KB SMEM = 4 CTAs/SM, 1 __syncthreads() per 64-K step, 4x fewer SMEM loads & 2x less DRAM traffic vs 16x16).
template <typename X, typename Y, typename Z>
static SD_KERNEL __launch_bounds__(256, 4) void serialGemmTiled2DNarrow32Kernel(
    const X* __restrict__ x, const Y* __restrict__ y, Z* __restrict__ z,
    SerialTileLayout layout, double alpha, double beta) {
  static_assert((std::is_same<X, float16>::value || std::is_same<X, bfloat16>::value) &&
                (std::is_same<Y, float16>::value || std::is_same<Y, bfloat16>::value),
                "serialGemmTiled2DNarrow32Kernel requires 16-bit X and Y");
  constexpr int kTileM = 32;
  constexpr int kTileN = 32;
  constexpr int kTileK = 64;
  constexpr int kRowStrideU4 = 9;          // 9 uint4 = 72 elems (64 + 8 pad, bank-conflict-free)
  constexpr int kMatU4 = kTileM * kRowStrideU4;  // 288 uint4 = 4,608 B
  constexpr int kStageU4 = 2 * kMatU4;     // 576 uint4 = 9,216 B per stage (18,432 B for 2 stages)
  extern __shared__ unsigned char sharedStorage[];
  auto* sBase = reinterpret_cast<uint4*>(sharedStorage);

  const LongType nTiles = (layout.n - 1) / kTileN + 1;
  const LongType mTiles = (layout.m - 1) / kTileM + 1;
  const LongType tiles = mTiles * nTiles;
  const LongType numSteps = layout.k >> 6;  // k / 64 (caller verifies k % 64 == 0 && k >= 64)
  const LongType aRowU4 = layout.aRow >> 3;
  const LongType bRowU4 = layout.k >> 3;
  const auto* xU4 = reinterpret_cast<const uint4*>(x);
  const auto* yU4 = reinterpret_cast<const uint4*>(y);

  const int tid = static_cast<int>(threadIdx.x);
  const int ty = tid >> 4;        // 0..15 (rows ty and ty+16)
  const int tx = tid & 15;        // 0..15 (cols tx and tx+16)
  const int loadRow = tid >> 3;   // 0..31
  const int loadK8 = tid & 7;     // 0..7 (8 elems = 16 B = 1 uint4)
  const uint4 zeroU4 = make_uint4(0u, 0u, 0u, 0u);

  for (LongType tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    const LongType firstRow = (tile / nTiles) * kTileM;
    const LongType firstCol = (tile % nTiles) * kTileN;
    const bool loadAValid = (firstRow + loadRow < layout.m);
    const bool loadBValid = (firstCol + loadRow < layout.n);
    const uint4* aLoadBase = xU4 + (firstRow + loadRow) * aRowU4 + loadK8;
    const uint4* bLoadBase = yU4 + (firstCol + loadRow) * bRowU4 + loadK8;

    // Prologue: load stage 0
    sBase[loadRow * kRowStrideU4 + loadK8] = loadAValid ? __ldg(aLoadBase) : zeroU4;
    sBase[kMatU4 + loadRow * kRowStrideU4 + loadK8] = loadBValid ? __ldg(bLoadBase) : zeroU4;
    __syncthreads();

    float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
    for (LongType step = 0; step < numSteps; ++step) {
      const int cur = static_cast<int>(step & 1);
      const int nxt = cur ^ 1;
      const bool hasNext = (step + 1 < numSteps);
      uint4 aNext = zeroU4;
      uint4 bNext = zeroU4;
      if (hasNext) {
        const LongType nextOffU4 = (step + 1) << 3;
        if (loadAValid) aNext = __ldg(aLoadBase + nextOffU4);
        if (loadBValid) bNext = __ldg(bLoadBase + nextOffU4);
      }

      const uint4* sACur = sBase + cur * kStageU4;
      const uint4* sBCur = sACur + kMatU4;
      const uint4* aRow0 = sACur + ty * kRowStrideU4;
      const uint4* aRow1 = sACur + (ty + 16) * kRowStrideU4;
      const uint4* bRow0 = sBCur + tx * kRowStrideU4;
      const uint4* bRow1 = sBCur + (tx + 16) * kRowStrideU4;

      #pragma unroll 2
      for (int k8 = 0; k8 < 8; ++k8) {
        const uint4 a0u = aRow0[k8];
        const uint4 a1u = aRow1[k8];
        const uint4 b0u = bRow0[k8];
        const uint4 b1u = bRow1[k8];

        const float4 a0Lo = serialUnpack4ToFloat4<X>(make_uint2(a0u.x, a0u.y));
        const float4 a1Lo = serialUnpack4ToFloat4<X>(make_uint2(a1u.x, a1u.y));
        const float4 b0Lo = serialUnpack4ToFloat4<Y>(make_uint2(b0u.x, b0u.y));
        const float4 b1Lo = serialUnpack4ToFloat4<Y>(make_uint2(b1u.x, b1u.y));
        s00 = ops::helpers::matmulFma(a0Lo.x, b0Lo.x, s00);
        s01 = ops::helpers::matmulFma(a0Lo.x, b1Lo.x, s01);
        s10 = ops::helpers::matmulFma(a1Lo.x, b0Lo.x, s10);
        s11 = ops::helpers::matmulFma(a1Lo.x, b1Lo.x, s11);
        s00 = ops::helpers::matmulFma(a0Lo.y, b0Lo.y, s00);
        s01 = ops::helpers::matmulFma(a0Lo.y, b1Lo.y, s01);
        s10 = ops::helpers::matmulFma(a1Lo.y, b0Lo.y, s10);
        s11 = ops::helpers::matmulFma(a1Lo.y, b1Lo.y, s11);
        s00 = ops::helpers::matmulFma(a0Lo.z, b0Lo.z, s00);
        s01 = ops::helpers::matmulFma(a0Lo.z, b1Lo.z, s01);
        s10 = ops::helpers::matmulFma(a1Lo.z, b0Lo.z, s10);
        s11 = ops::helpers::matmulFma(a1Lo.z, b1Lo.z, s11);
        s00 = ops::helpers::matmulFma(a0Lo.w, b0Lo.w, s00);
        s01 = ops::helpers::matmulFma(a0Lo.w, b1Lo.w, s01);
        s10 = ops::helpers::matmulFma(a1Lo.w, b0Lo.w, s10);
        s11 = ops::helpers::matmulFma(a1Lo.w, b1Lo.w, s11);

        const float4 a0Hi = serialUnpack4ToFloat4<X>(make_uint2(a0u.z, a0u.w));
        const float4 a1Hi = serialUnpack4ToFloat4<X>(make_uint2(a1u.z, a1u.w));
        const float4 b0Hi = serialUnpack4ToFloat4<Y>(make_uint2(b0u.z, b0u.w));
        const float4 b1Hi = serialUnpack4ToFloat4<Y>(make_uint2(b1u.z, b1u.w));
        s00 = ops::helpers::matmulFma(a0Hi.x, b0Hi.x, s00);
        s01 = ops::helpers::matmulFma(a0Hi.x, b1Hi.x, s01);
        s10 = ops::helpers::matmulFma(a1Hi.x, b0Hi.x, s10);
        s11 = ops::helpers::matmulFma(a1Hi.x, b1Hi.x, s11);
        s00 = ops::helpers::matmulFma(a0Hi.y, b0Hi.y, s00);
        s01 = ops::helpers::matmulFma(a0Hi.y, b1Hi.y, s01);
        s10 = ops::helpers::matmulFma(a1Hi.y, b0Hi.y, s10);
        s11 = ops::helpers::matmulFma(a1Hi.y, b1Hi.y, s11);
        s00 = ops::helpers::matmulFma(a0Hi.z, b0Hi.z, s00);
        s01 = ops::helpers::matmulFma(a0Hi.z, b1Hi.z, s01);
        s10 = ops::helpers::matmulFma(a1Hi.z, b0Hi.z, s10);
        s11 = ops::helpers::matmulFma(a1Hi.z, b1Hi.z, s11);
        s00 = ops::helpers::matmulFma(a0Hi.w, b0Hi.w, s00);
        s01 = ops::helpers::matmulFma(a0Hi.w, b1Hi.w, s01);
        s10 = ops::helpers::matmulFma(a1Hi.w, b0Hi.w, s10);
        s11 = ops::helpers::matmulFma(a1Hi.w, b1Hi.w, s11);
      }

      if (hasNext) {
        uint4* sANxt = sBase + nxt * kStageU4;
        sANxt[loadRow * kRowStrideU4 + loadK8] = aNext;
        sANxt[kMatU4 + loadRow * kRowStrideU4 + loadK8] = bNext;
        __syncthreads();
      }
    }

    auto storeOut = [&](LongType r, LongType c, float acc) {
      if (r < layout.m && c < layout.n) {
        const LongType offset = r * layout.cRow + c * layout.cCol;
        float result = ops::helpers::matmulMultiply(static_cast<float>(alpha), acc);
        if (beta != 0.0)
          result = ops::helpers::matmulFma(static_cast<float>(beta), static_cast<float>(z[offset]), result);
        z[offset] = static_cast<Z>(result);
      }
    };
    storeOut(firstRow + ty,      firstCol + tx,      s00);
    storeOut(firstRow + ty,      firstCol + tx + 16, s01);
    storeOut(firstRow + ty + 16, firstCol + tx,      s10);
    storeOut(firstRow + ty + 16, firstCol + tx + 16, s11);

    if (tile + gridDim.x < tiles) {
      __syncthreads();
    }
  }
}

template <typename X, typename Y, typename Z>
static void launchSerialGemmTiled2D(dim3 dims, cudaStream_t* stream, NDArray* x, NDArray* y, NDArray* z,
                                    SerialTileLayout layout, double alpha, double beta) {
  using AccT = typename simdOps::AggregateType<Z>::type;
  if (dims.z != serialTile2DSharedElements * sizeof(AccT))
    THROW_EXCEPTION("MATMUL SERIAL_FMA 2D: shared memory does not match accumulator dtype");
  const auto* a = static_cast<const X*>(x->specialBuffer());
  const auto* b = static_cast<const Y*>(y->specialBuffer());
  auto* c = static_cast<Z*>(z->specialBuffer());
  const LongType nTiles = (layout.n - 1) / serialTile2DN + 1;
  const LongType tiles64 = nTiles * ((layout.m - 1) / serialTile2DM + 1);
  if (layout.n <= 2 * serialTile2DN && layout.m >= 64 && tiles64 < 96) {
    if constexpr ((std::is_same<X, float16>::value || std::is_same<X, bfloat16>::value) &&
                  (std::is_same<Y, float16>::value || std::is_same<Y, bfloat16>::value) &&
                  std::is_same<AccT, float>::value) {
      if (layout.m >= 1024 && layout.k >= 64 && ((layout.k & 63) == 0) && ((layout.aRow & 7) == 0) &&
          ((reinterpret_cast<uintptr_t>(a) & 15u) == 0u) &&
          ((reinterpret_cast<uintptr_t>(b) & 15u) == 0u)) {
        const LongType narrow32Tiles = ((layout.n - 1) / 32 + 1) * ((layout.m - 1) / 32 + 1);
        const unsigned int blocks = static_cast<unsigned int>(std::min<LongType>(dims.x, narrow32Tiles));
        constexpr size_t kNarrow32Smem = static_cast<size_t>(2 * 2 * 32 * 9) * sizeof(uint4);  // 18,432 B
        serialGemmTiled2DNarrow32Kernel<X, Y, Z><<<blocks, 256, kNarrow32Smem, *stream>>>(a, b, c, layout, alpha, beta);
        return;
      }
    }
    const LongType narrowNTiles = (layout.n - 1) / 16 + 1;
    const LongType narrowTiles = narrowNTiles * ((layout.m - 1) / 16 + 1);
    const unsigned int blocks = static_cast<unsigned int>(std::min<LongType>(dims.x, narrowTiles));
    const size_t narrowSmem = static_cast<size_t>(2 * 16 * 68) * sizeof(AccT);
    serialGemmTiled2DNarrowKernel<X, Y, Z><<<blocks, 256, narrowSmem, *stream>>>(a, b, c, layout, alpha, beta);
    return;
  }
  const unsigned int blocks = static_cast<unsigned int>(std::min<LongType>(dims.x, tiles64));
  const size_t smemBytes = (std::is_same<AccT, float>::value)
      ? static_cast<size_t>(2 * 2 * serialTile2DK * 64) * sizeof(float)
      : static_cast<size_t>(dims.z);
  serialGemmTiled2DKernel<X, Y, Z, static_cast<int>(serialTile2DM)><<<blocks, dims.y, smemBytes, *stream>>>(
      a, b, c, layout, alpha, beta);
}

template <typename X, typename Y, typename Z, int Rows>
static SD_KERNEL void serialGemmTiledKernel(const X* x, const Y* y, Z* z,
                                           SerialTileLayout layout, double alpha, double beta) {
  using AccT = typename simdOps::AggregateType<Z>::type;
  extern __shared__ unsigned char sharedStorage[];
  auto* staged = reinterpret_cast<AccT*>(sharedStorage);
  AccT* aTile = staged + serialTileN * (serialTileK + 1);
  const LongType nTiles = (layout.n - 1) / serialTileN + 1;
  const LongType tiles = nTiles * ((layout.m - 1) / Rows + 1);
  const int lane = threadIdx.x;
  for (LongType tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    const LongType firstRow = (tile / nTiles) * Rows;
    const LongType firstCol = (tile % nTiles) * serialTileN;
    const LongType col = firstCol + lane;
    // A single persistent accumulator per output: tiles stage operands only.
    AccT sums[Rows] = {};
    for (LongType firstK = 0; firstK < layout.k;) {
      const int activeK = static_cast<int>(layout.k - firstK < serialTileK ?
                                           layout.k - firstK : serialTileK);
      // Adjacent lanes load adjacent K, not widely separated output columns.
      for (int i = lane; i < serialTileN * serialTileK; i += blockDim.x) {
        const int n = i / serialTileK, k = i % serialTileK;
        if (firstCol + n < layout.n && k < activeK)
          staged[n * (serialTileK + 1) + k] = static_cast<AccT>(y[(firstCol + n) * layout.k + firstK + k]);
      }
      for (int i = lane; i < Rows * serialTileK; i += blockDim.x) {
        const int r = i / serialTileK, k = i % serialTileK;
        if (firstRow + r < layout.m && k < activeK)
          aTile[i] = static_cast<AccT>(x[(firstRow + r) * layout.aRow + firstK + k]);
      }
      __syncthreads();
      if (col < layout.n) {
        for (int k = 0; k < activeK; ++k) {
          const AccT weight = staged[lane * (serialTileK + 1) + k];
          for (int r = 0; r < Rows; ++r)
            if (firstRow + r < layout.m)
              sums[r] = ops::helpers::matmulFma(aTile[r * serialTileK + k], weight, sums[r]);
        }
      }
      // Tail output lanes participate too; no thread can overwrite the next
      // tile before every consumer finishes. No padded K values enter an FMA.
      __syncthreads();
      firstK += activeK;
    }
    if (col < layout.n) {
      for (int r = 0; r < Rows; ++r) {
        if (firstRow + r < layout.m) {
          const LongType offset = (firstRow + r) * layout.cRow + col * layout.cCol;
          AccT result = ops::helpers::matmulMultiply(static_cast<AccT>(alpha), sums[r]);
          if (beta != 0.0)
            result = ops::helpers::matmulFma(static_cast<AccT>(beta), static_cast<AccT>(z[offset]), result);
          z[offset] = static_cast<Z>(result);
        }
      }
    }
  }
}

template <typename X, typename Y, typename Z>
static void launchSerialGemmTiled(dim3 dims, cudaStream_t* stream, NDArray* x, NDArray* y, NDArray* z,
                                  SerialTileLayout layout, double alpha, double beta) {
  using AccT = typename simdOps::AggregateType<Z>::type;
  if (dims.z != serialTileSharedElements * sizeof(AccT))
    THROW_EXCEPTION("MATMUL SERIAL_FMA: shared memory does not match accumulator dtype");
  const auto* a = static_cast<const X*>(x->specialBuffer());
  const auto* b = static_cast<const Y*>(y->specialBuffer());
  auto* c = static_cast<Z*>(z->specialBuffer());
  if constexpr (std::is_same<AccT, float>::value) {
    if (layout.m <= 32 && layout.n <= 1024 && layout.k >= 256) {
      const unsigned int blocks = static_cast<unsigned int>(std::min<LongType>(dims.x, layout.n));
      serialGemmNarrowWarpKernel<X, Y, Z><<<blocks, 32, 0, *stream>>>(a, b, c, layout, alpha, beta);
      return;
    }
  }
  const int rows = layout.m == 1 ? 1 : serialTileRows;
  const LongType tiles = ((layout.n - 1) / serialTileN + 1) * ((layout.m - 1) / rows + 1);
  const unsigned int blocks = static_cast<unsigned int>(std::min<LongType>(dims.x, tiles));
  if (rows == 1)
    serialGemmTiledKernel<X, Y, Z, 1><<<blocks, dims.y, dims.z, *stream>>>(a, b, c, layout, alpha, beta);
  else
    serialGemmTiledKernel<X, Y, Z, serialTileRows><<<blocks, dims.y, dims.z, *stream>>>(a, b, c, layout, alpha, beta);
}

struct SerialGeneralTileLayout {
  LongType batch = 1;
  LongType m = 0, n = 0, k = 0;
  LongType aBatchStride = 0, aRow = 0, aK = 0;
  LongType bBatchStride = 0, bK = 0, bCol = 0;
  LongType cBatchStride = 0, cRow = 0, cCol = 0;
};

static bool cudaSerialGeneralTileLayout(NDArray* x, NDArray* y, NDArray* z, bool tx, bool ty,
                                        SerialGeneralTileLayout& layout) {
  if (z->dataType() != DataType::FLOAT32 && z->dataType() != DataType::HALF &&
      z->dataType() != DataType::BFLOAT16) return false;
  const int xr = x->rankOf(), yr = y->rankOf(), zr = z->rankOf();
  if (xr < 2 || yr < 2 || zr != std::max(xr, yr) || zr > 4) return false;
  const LongType* xs = shape::stride(x->shapeInfo());
  const LongType* ys = shape::stride(y->shapeInfo());
  const LongType* zs = shape::stride(z->shapeInfo());
  const int xm = xr - (tx ? 1 : 2), xk = xr - (tx ? 2 : 1);
  const int yk = yr - (ty ? 1 : 2), yn = yr - (ty ? 2 : 1);
  layout = {};
  layout.m = x->sizeAt(xm);
  layout.n = y->sizeAt(yn);
  layout.k = x->sizeAt(xk);
  if (layout.m <= 0 || layout.n <= 0 || layout.k <= 0 || y->sizeAt(yk) != layout.k ||
      z->sizeAt(zr - 2) != layout.m || z->sizeAt(zr - 1) != layout.n) return false;
  layout.aRow = xs[xm];
  layout.aK = xs[xk];
  layout.bK = ys[yk];
  layout.bCol = ys[yn];
  layout.cRow = zs[zr - 2];
  layout.cCol = zs[zr - 1];
  if (zr == 2) {
    layout.batch = 1;
    return true;
  }
  if (zr == 3) {
    const LongType b = z->sizeAt(0);
    if (b <= 0) return false;
    const LongType xb = (xr == 3) ? x->sizeAt(0) : 1;
    const LongType yb = (yr == 3) ? y->sizeAt(0) : 1;
    if ((xb != b && xb != 1) || (yb != b && yb != 1)) return false;
    layout.batch = b;
    layout.aBatchStride = (xr == 3 && xb == b) ? xs[0] : 0;
    layout.bBatchStride = (yr == 3 && yb == b) ? ys[0] : 0;
    layout.cBatchStride = zs[0];
    return true;
  }
  // zr == 4: handle singleton dim-0 batch (e.g. [1, H, M, K]) cleanly without 64-bit coord decoding.
  if (z->sizeAt(0) != 1) return false;
  if ((xr == 4 && x->sizeAt(0) != 1) || (yr == 4 && y->sizeAt(0) != 1)) return false;
  const LongType b = z->sizeAt(1);
  if (b <= 0) return false;
  const LongType xb = (xr >= 3) ? x->sizeAt(xr - 3) : 1;
  const LongType yb = (yr >= 3) ? y->sizeAt(yr - 3) : 1;
  if ((xb != b && xb != 1) || (yb != b && yb != 1)) return false;
  layout.batch = b;
  layout.aBatchStride = (xr >= 3 && xb == b) ? xs[xr - 3] : 0;
  layout.bBatchStride = (yr >= 3 && yb == b) ? ys[yr - 3] : 0;
  layout.cBatchStride = zs[1];
  return true;
}

template <typename X, typename Y, typename Z>
static SD_KERNEL __launch_bounds__(256, 2) void serialGemmTiled2DGeneralKernel(
    const X* __restrict__ x, const Y* __restrict__ y, Z* __restrict__ z,
    SerialGeneralTileLayout layout, double alpha, double beta) {
  constexpr int TileM = static_cast<int>(serialTile2DM);
  constexpr int TileN = static_cast<int>(serialTile2DN);
  constexpr int TileK = static_cast<int>(serialTile2DK);
  constexpr int kStride = 68;
  constexpr int kStageMat = TileK * kStride;
  constexpr int kStagePair = 2 * kStageMat;
  extern __shared__ unsigned char sharedStorage[];
  float* smemBase = reinterpret_cast<float*>(sharedStorage);
  const float alphaF = static_cast<float>(alpha);
  const float betaF = static_cast<float>(beta);

  const LongType nTiles = (layout.n - 1) / TileN + 1;
  const LongType mTiles = (layout.m - 1) / TileM + 1;
  const LongType tilesPerBatch = mTiles * nTiles;
  const LongType totalTiles = layout.batch * tilesPerBatch;
  const int tid = threadIdx.x;
  const int ty = tid >> 4;
  const int tx = tid & 15;
  const int row64 = tid >> 2;
  const int k8 = (tid & 3) << 3;
  const int bKRow = tid >> 3;
  const int bNCol = (tid & 7) << 3;

  auto loadGeneralStage = [&](int stage, const X* xB, const Y* yB, LongType firstRow, LongType firstCol,
                              LongType firstK, int activeK) {
    float* aTile = smemBase + stage * kStagePair;
    float* bTile = aTile + kStageMat;
    // Stage A[k][r]
    if (activeK == TileK && layout.aK == 1) {
      if constexpr (std::is_same<X, float16>::value || std::is_same<X, bfloat16>::value) {
        if (firstRow + row64 < layout.m) {
          const X* xPtr = xB + (firstRow + row64) * layout.aRow + firstK + k8;
          if ((reinterpret_cast<uintptr_t>(xPtr) & 15u) == 0u) {
            float xv[8];
            serialUnpack8ToFloat<X>(__ldg(reinterpret_cast<const uint4*>(xPtr)), xv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) aTile[(k8 + j) * kStride + row64] = xv[j];
          } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) aTile[(k8 + j) * kStride + row64] = static_cast<float>(xPtr[j]);
          }
        } else {
          #pragma unroll
          for (int j = 0; j < 8; ++j) aTile[(k8 + j) * kStride + row64] = 0.0f;
        }
      } else if constexpr (std::is_same<X, float>::value) {
        const int f4K0 = (tid & 7) << 2;
        const int f4RowBase = tid >> 3;
        #pragma unroll
        for (int pass = 0; pass < TileM; pass += 32) {
          const int r = f4RowBase + pass;
          if (firstRow + r < layout.m) {
            const float* xPtr = xB + (firstRow + r) * layout.aRow + firstK + f4K0;
            if ((reinterpret_cast<uintptr_t>(xPtr) & 15u) == 0u) {
              const float4 fv = __ldg(reinterpret_cast<const float4*>(xPtr));
              aTile[(f4K0 + 0) * kStride + r] = fv.x;
              aTile[(f4K0 + 1) * kStride + r] = fv.y;
              aTile[(f4K0 + 2) * kStride + r] = fv.z;
              aTile[(f4K0 + 3) * kStride + r] = fv.w;
            } else {
              #pragma unroll
              for (int j = 0; j < 4; ++j) aTile[(f4K0 + j) * kStride + r] = __ldg(xPtr + j);
            }
          } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) aTile[(f4K0 + j) * kStride + r] = 0.0f;
          }
        }
      } else {
        for (int i = tid; i < TileM * activeK; i += blockDim.x) {
          const int r = i >> 5, k = i & 31;
          aTile[k * kStride + r] = (firstRow + r < layout.m)
              ? static_cast<float>(xB[(firstRow + r) * layout.aRow + (firstK + k) * layout.aK]) : 0.0f;
        }
      }
    } else {
      for (int i = tid; i < TileM * activeK; i += blockDim.x) {
        const int r = i / activeK, k = i - r * activeK;
        aTile[k * kStride + r] = (firstRow + r < layout.m)
            ? static_cast<float>(xB[(firstRow + r) * layout.aRow + (firstK + k) * layout.aK]) : 0.0f;
      }
    }

    // Stage B[k][n] (supports both bK == 1 [N,K]^T and bCol == 1 [K,N] with 128-bit LDG/STS!)
    if (activeK == TileK && layout.bK == 1) {
      if constexpr (std::is_same<Y, float16>::value || std::is_same<Y, bfloat16>::value) {
        if (firstCol + row64 < layout.n) {
          const Y* yPtr = yB + (firstCol + row64) * layout.bCol + firstK + k8;
          if ((reinterpret_cast<uintptr_t>(yPtr) & 15u) == 0u) {
            float yv[8];
            serialUnpack8ToFloat<Y>(__ldg(reinterpret_cast<const uint4*>(yPtr)), yv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) bTile[(k8 + j) * kStride + row64] = yv[j];
          } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) bTile[(k8 + j) * kStride + row64] = static_cast<float>(yPtr[j]);
          }
        } else {
          #pragma unroll
          for (int j = 0; j < 8; ++j) bTile[(k8 + j) * kStride + row64] = 0.0f;
        }
      } else if constexpr (std::is_same<Y, float>::value) {
        const int f4K0 = (tid & 7) << 2;
        const int f4ColBase = tid >> 3;
        #pragma unroll
        for (int pass = 0; pass < TileN; pass += 32) {
          const int n = f4ColBase + pass;
          if (firstCol + n < layout.n) {
            const float* yPtr = yB + (firstCol + n) * layout.bCol + firstK + f4K0;
            if ((reinterpret_cast<uintptr_t>(yPtr) & 15u) == 0u) {
              const float4 fv = __ldg(reinterpret_cast<const float4*>(yPtr));
              bTile[(f4K0 + 0) * kStride + n] = fv.x;
              bTile[(f4K0 + 1) * kStride + n] = fv.y;
              bTile[(f4K0 + 2) * kStride + n] = fv.z;
              bTile[(f4K0 + 3) * kStride + n] = fv.w;
            } else {
              #pragma unroll
              for (int j = 0; j < 4; ++j) bTile[(f4K0 + j) * kStride + n] = __ldg(yPtr + j);
            }
          } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) bTile[(f4K0 + j) * kStride + n] = 0.0f;
          }
        }
      } else {
        for (int i = tid; i < TileN * activeK; i += blockDim.x) {
          const int n = i >> 5, k = i & 31;
          bTile[k * kStride + n] = (firstCol + n < layout.n)
              ? static_cast<float>(yB[(firstK + k) * layout.bK + (firstCol + n) * layout.bCol]) : 0.0f;
        }
      }
    } else if (activeK == TileK && layout.bCol == 1) {
      if constexpr (std::is_same<Y, float16>::value || std::is_same<Y, bfloat16>::value) {
        const Y* yPtr = yB + (firstK + bKRow) * layout.bK + firstCol + bNCol;
        float* dst = bTile + bKRow * kStride + bNCol;
        if (firstCol + bNCol + 7 < layout.n && ((reinterpret_cast<uintptr_t>(yPtr) & 15u) == 0u)) {
          float yv[8];
          serialUnpack8ToFloat<Y>(__ldg(reinterpret_cast<const uint4*>(yPtr)), yv);
          *reinterpret_cast<float4*>(dst) = make_float4(yv[0], yv[1], yv[2], yv[3]);
          *reinterpret_cast<float4*>(dst + 4) = make_float4(yv[4], yv[5], yv[6], yv[7]);
        } else {
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            dst[j] = (firstCol + bNCol + j < layout.n) ? static_cast<float>(yPtr[j]) : 0.0f;
          }
        }
      } else if constexpr (std::is_same<Y, float>::value) {
        const int f4N0 = (tid & 15) << 2;
        const int f4KBase = tid >> 4;
        #pragma unroll
        for (int pass = 0; pass < TileK; pass += 16) {
          const int k = f4KBase + pass;
          const float* yPtr = yB + (firstK + k) * layout.bK + firstCol + f4N0;
          float* dst = bTile + k * kStride + f4N0;
          if (firstCol + f4N0 + 3 < layout.n && ((reinterpret_cast<uintptr_t>(yPtr) & 15u) == 0u)) {
            *reinterpret_cast<float4*>(dst) = __ldg(reinterpret_cast<const float4*>(yPtr));
          } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              dst[j] = (firstCol + f4N0 + j < layout.n) ? __ldg(yPtr + j) : 0.0f;
            }
          }
        }
      } else {
        for (int i = tid; i < activeK * TileN; i += blockDim.x) {
          const int k = i >> 6, n = i & 63;
          bTile[k * kStride + n] = (firstCol + n < layout.n)
              ? static_cast<float>(yB[(firstK + k) * layout.bK + firstCol + n]) : 0.0f;
        }
      }
    } else if (layout.bCol == 1) {
      for (int i = tid; i < activeK * TileN; i += blockDim.x) {
        const int k = i >> 6;
        const int n = i & 63;
        bTile[k * kStride + n] = (firstCol + n < layout.n)
            ? static_cast<float>(yB[(firstK + k) * layout.bK + firstCol + n]) : 0.0f;
      }
    } else {
      for (int i = tid; i < activeK * TileN; i += blockDim.x) {
        const int k = i >> 6;
        const int n = i & 63;
        bTile[k * kStride + n] = (firstCol + n < layout.n)
            ? static_cast<float>(yB[(firstK + k) * layout.bK + (firstCol + n) * layout.bCol]) : 0.0f;
      }
    }
  };

  for (LongType tile = blockIdx.x; tile < totalTiles; tile += gridDim.x) {
    const LongType bIdx = tile / tilesPerBatch;
    const LongType remTile = tile - bIdx * tilesPerBatch;
    const LongType firstRow = (remTile / nTiles) * TileM;
    const LongType firstCol = (remTile % nTiles) * TileN;
    const X* xB = x + bIdx * layout.aBatchStride;
    const Y* yB = y + bIdx * layout.bBatchStride;
    Z* zB = z + bIdx * layout.cBatchStride;

    float sums[4][4] = {};
    if (layout.k > 0) {
      int curStage = 0;
      const int firstActiveK = static_cast<int>(layout.k < TileK ? layout.k : TileK);
      loadGeneralStage(0, xB, yB, firstRow, firstCol, 0, firstActiveK);
      __syncthreads();

      for (LongType firstK = 0; firstK < layout.k;) {
        const int activeK = static_cast<int>(layout.k - firstK < TileK ? (layout.k - firstK) : TileK);
        const LongType nextK = firstK + activeK;
        const bool hasNext = (nextK < layout.k);
        const int nextActiveK = hasNext ? static_cast<int>(layout.k - nextK < TileK ? (layout.k - nextK) : TileK) : 0;
        const int nextStage = curStage ^ 1;

        const float* aCur = smemBase + curStage * kStagePair + ty * 4;
        const float* bCur = smemBase + curStage * kStagePair + kStageMat + tx * 4;
        #pragma unroll 4
        for (int k = 0; k < activeK; ++k) {
          const float4 av = *reinterpret_cast<const float4*>(aCur + k * kStride);
          const float4 bv = *reinterpret_cast<const float4*>(bCur + k * kStride);
          sums[0][0] = ops::helpers::matmulFma(av.x, bv.x, sums[0][0]);
          sums[0][1] = ops::helpers::matmulFma(av.x, bv.y, sums[0][1]);
          sums[0][2] = ops::helpers::matmulFma(av.x, bv.z, sums[0][2]);
          sums[0][3] = ops::helpers::matmulFma(av.x, bv.w, sums[0][3]);
          sums[1][0] = ops::helpers::matmulFma(av.y, bv.x, sums[1][0]);
          sums[1][1] = ops::helpers::matmulFma(av.y, bv.y, sums[1][1]);
          sums[1][2] = ops::helpers::matmulFma(av.y, bv.z, sums[1][2]);
          sums[1][3] = ops::helpers::matmulFma(av.y, bv.w, sums[1][3]);
          sums[2][0] = ops::helpers::matmulFma(av.z, bv.x, sums[2][0]);
          sums[2][1] = ops::helpers::matmulFma(av.z, bv.y, sums[2][1]);
          sums[2][2] = ops::helpers::matmulFma(av.z, bv.z, sums[2][2]);
          sums[2][3] = ops::helpers::matmulFma(av.z, bv.w, sums[2][3]);
          sums[3][0] = ops::helpers::matmulFma(av.w, bv.x, sums[3][0]);
          sums[3][1] = ops::helpers::matmulFma(av.w, bv.y, sums[3][1]);
          sums[3][2] = ops::helpers::matmulFma(av.w, bv.z, sums[3][2]);
          sums[3][3] = ops::helpers::matmulFma(av.w, bv.w, sums[3][3]);
        }

        if (hasNext) {
          loadGeneralStage(nextStage, xB, yB, firstRow, firstCol, nextK, nextActiveK);
          __syncthreads();
          curStage = nextStage;
        }
        firstK = nextK;
      }
    }

    const LongType col0 = firstCol + tx * 4;
    const bool fullCol4 = (layout.cCol == 1) && (col0 + 3 < layout.n);
    #pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
      const LongType row = firstRow + ty * 4 + rm;
      if (row < layout.m) {
        if constexpr (std::is_same<Z, float>::value) {
          float* zPtr = zB + row * layout.cRow + col0;
          if (fullCol4 && ((reinterpret_cast<uintptr_t>(zPtr) & 15u) == 0u)) {
            float r0 = ops::helpers::matmulMultiply(alphaF, sums[rm][0]);
            float r1 = ops::helpers::matmulMultiply(alphaF, sums[rm][1]);
            float r2 = ops::helpers::matmulMultiply(alphaF, sums[rm][2]);
            float r3 = ops::helpers::matmulMultiply(alphaF, sums[rm][3]);
            if (beta != 0.0) {
              const float4 prev = *reinterpret_cast<const float4*>(zPtr);
              r0 = ops::helpers::matmulFma(betaF, prev.x, r0);
              r1 = ops::helpers::matmulFma(betaF, prev.y, r1);
              r2 = ops::helpers::matmulFma(betaF, prev.z, r2);
              r3 = ops::helpers::matmulFma(betaF, prev.w, r3);
            }
            *reinterpret_cast<float4*>(zPtr) = make_float4(r0, r1, r2, r3);
            continue;
          }
        }
        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
          const LongType col = col0 + rn;
          if (col < layout.n) {
            const LongType offset = row * layout.cRow + col * layout.cCol;
            float result = ops::helpers::matmulMultiply(alphaF, sums[rm][rn]);
            if (beta != 0.0)
              result = ops::helpers::matmulFma(betaF, static_cast<float>(zB[offset]), result);
            zB[offset] = static_cast<Z>(result);
          }
        }
      }
    }
    if (tile + gridDim.x < totalTiles) {
      __syncthreads();
    }
  }
}

template <typename X, typename Y, typename Z>
static void launchSerialGemmTiled2DGeneral(dim3 dims, cudaStream_t* stream, NDArray* x, NDArray* y, NDArray* z,
                                           SerialGeneralTileLayout layout, double alpha, double beta) {
  const LongType nTiles = (layout.n - 1) / serialTile2DN + 1;
  const LongType mTiles = (layout.m - 1) / serialTile2DM + 1;
  const LongType totalTiles = layout.batch * mTiles * nTiles;
  const unsigned int blocks = static_cast<unsigned int>(std::min<LongType>(dims.x, totalTiles));
  constexpr size_t kGeneralDoubleSmem = static_cast<size_t>(2 * 2 * serialTile2DK * 68) * sizeof(float);
  serialGemmTiled2DGeneralKernel<X, Y, Z><<<blocks, dims.y, kGeneralDoubleSmem, *stream>>>(
      static_cast<const X*>(x->specialBuffer()), static_cast<const Y*>(y->specialBuffer()),
      static_cast<Z*>(z->specialBuffer()), layout, alpha, beta);
}

template <typename X, typename Y = X, typename Z = X>
static void launchSerialGemm(dim3 dims, cudaStream_t* stream, NDArray* x, NDArray* y, NDArray* z,
                            bool tx, bool ty, double alpha, double beta) {
  const auto* xs = x->specialShapeInfo();
  const auto* ys = y->specialShapeInfo();
  const auto* zs = z->specialShapeInfo();
  serialGemmKernel<X, Y, Z><<<dims.x, dims.y, 0, *stream>>>(
      static_cast<const X*>(x->specialBuffer()), static_cast<const Y*>(y->specialBuffer()),
      static_cast<Z*>(z->specialBuffer()), xs, ys, zs, z->lengthOf(), tx, ty, alpha, beta);
}

struct SerialMmulDeviceLimits {
  int maxGridX = 0;
  int maxThreadsPerBlock = 0;
  int maxThreadsDimX = 0;
  int sharedMemPerBlock = 0;
  int warpSize = 0;
};

static SerialMmulDeviceLimits serialMmulDeviceLimits(int deviceId) {
  static constexpr int kMaxCachedDevices = 64;
  static std::atomic<bool> cachedReady[kMaxCachedDevices]{};
  static SerialMmulDeviceLimits cachedLimits[kMaxCachedDevices]{};
  if (deviceId >= 0 && deviceId < kMaxCachedDevices &&
      cachedReady[deviceId].load(std::memory_order_acquire)) {
    return cachedLimits[deviceId];
  }
  SerialMmulDeviceLimits limits{};
  if (cudaDeviceGetAttribute(&limits.maxGridX, cudaDevAttrMaxGridDimX, deviceId) != cudaSuccess ||
      cudaDeviceGetAttribute(&limits.maxThreadsPerBlock, cudaDevAttrMaxThreadsPerBlock, deviceId) != cudaSuccess ||
      cudaDeviceGetAttribute(&limits.maxThreadsDimX, cudaDevAttrMaxBlockDimX, deviceId) != cudaSuccess ||
      cudaDeviceGetAttribute(&limits.sharedMemPerBlock, cudaDevAttrMaxSharedMemoryPerBlock, deviceId) != cudaSuccess ||
      cudaDeviceGetAttribute(&limits.warpSize, cudaDevAttrWarpSize, deviceId) != cudaSuccess) {
    THROW_EXCEPTION("MATMUL SERIAL_FMA: unable to query launch limits");
  }
  if (deviceId >= 0 && deviceId < kMaxCachedDevices) {
    cachedLimits[deviceId] = limits;
    cachedReady[deviceId].store(true, std::memory_order_release);
  }
  return limits;
}

void MmulHelper::matmulSerial(LaunchContext* context, NDArray* x, NDArray* y, NDArray* z,
                            bool tx, bool ty, double alpha, double beta) {
  if (!ops::helpers::matmulSerialStorageSupported(x->dataType(), y->dataType(), z->dataType()))
    THROW_EXCEPTION("MATMUL SERIAL_FMA: unsupported storage dtype combination");
  if (z->isEmpty()) return;
  if (x->getDataBuffer() == z->getDataBuffer() || y->getDataBuffer() == z->getDataBuffer())
    THROW_EXCEPTION("MATMUL SERIAL_FMA: output must not alias an input");
  SerialTileLayout layout{};
  const bool tiled = serialTileLayout(x, y, z, tx, ty, layout);
  const size_t accBytes = (z->dataType() == DataType::DOUBLE) ? sizeof(double) : sizeof(float);
  const bool tiled2d = tiled && layout.m >= 16 && layout.n >= 16 && accBytes == sizeof(float);
  SerialGeneralTileLayout generalLayout{};
  const bool generalTiled2d = (!tiled) && accBytes == sizeof(float) &&
                              cudaSerialGeneralTileLayout(x, y, z, tx, ty, generalLayout) &&
                              (generalLayout.m * generalLayout.n >= 256);
  const auto dims = getLaunchDims((tiled2d || generalTiled2d) ? "matmul_serial_fma_tiled_2d"
                                                              : (tiled ? "matmul_serial_fma_tiled" : "matmul_serial_fma"));
  // All paths use only existing device buffers and the supplied stream.
  const SerialMmulDeviceLimits limits = serialMmulDeviceLimits(context->getDeviceID());
  if (dims.x == 0 || dims.x > static_cast<unsigned int>(limits.maxGridX) ||
      dims.y == 0 || dims.y > static_cast<unsigned int>(limits.maxThreadsPerBlock) ||
      dims.y > static_cast<unsigned int>(limits.maxThreadsDimX))
    THROW_EXCEPTION("MATMUL SERIAL_FMA: invalid named launch dimensions");
  if (tiled2d || generalTiled2d) {
    if (dims.y != serialTile2DThreads || dims.z != serialTile2DSharedElements * accBytes ||
        dims.z > static_cast<unsigned int>(limits.sharedMemPerBlock))
      THROW_EXCEPTION("MATMUL SERIAL_FMA 2D: tiled launch requires 256 threads and 16896 shared bytes");
  } else if (tiled) {
    if (dims.y != serialTileN || dims.z != serialTileSharedElements * z->sizeOfT() ||
        dims.z > static_cast<unsigned int>(limits.sharedMemPerBlock) || limits.warpSize != serialTileK)
      THROW_EXCEPTION("MATMUL SERIAL_FMA: tiled launch requires 128 threads, 17408 shared bytes and 32-lane warps");
  } else if (dims.z != 0) {
    THROW_EXCEPTION("MATMUL SERIAL_FMA: general launch requires zero shared bytes");
  }
  if (beta != 0.0) NDArray::prepareSpecialUse({z}, {x, y, z});
  else NDArray::prepareSpecialUse({z}, {x, y});
  auto* stream = context->getCudaStream();
  if (tiled2d) {
    BUILD_TRIPLE_SELECTOR(x->dataType(), y->dataType(), z->dataType(), launchSerialGemmTiled2D,
                          (dims, stream, x, y, z, layout, alpha, beta),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  } else if (generalTiled2d) {
    BUILD_TRIPLE_SELECTOR(x->dataType(), y->dataType(), z->dataType(), launchSerialGemmTiled2DGeneral,
                          (dims, stream, x, y, z, generalLayout, alpha, beta),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  } else if (tiled) {
    BUILD_TRIPLE_SELECTOR(x->dataType(), y->dataType(), z->dataType(), launchSerialGemmTiled,
                          (dims, stream, x, y, z, layout, alpha, beta),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  } else {
    BUILD_TRIPLE_SELECTOR(x->dataType(), y->dataType(), z->dataType(), launchSerialGemm,
                          (dims, stream, x, y, z, tx, ty, alpha, beta),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  }
  NDArray::registerSpecialUse({z}, {x, y});
  if (!DebugHelper::streamIsBeingCaptured(stream))
    DebugHelper::checkGlobalErrorCode("MATMUL SERIAL_FMA launch failed");
}

// Re-apply cuBLAS workspace after cublasSetStream whenever DSP configured one.
// Skip during CUDA graph capture: workspace was pre-set by setCublasWorkspaceForCapture
// before cudaStreamBeginCapture.  Calling cublasSetWorkspace on a capturing stream may
// inject an internal host-callback node into the graph, serialising every replay on CPU.
//
// ADR-0159 B6 item (C): tl_cublasWorkspacePtr/Size being thread_local rules out two threads
// fighting over one HANDLE's workspace setting, but not, by itself, two threads writing
// through the same underlying BUFFER -- that requires the buffer itself to never be live on
// two threads at once. It is not: tl_cublasWorkspacePtr is only ever assigned from one
// NativeDynamicShapePlan's own cublasWorkspaceBuffer_ (NativeDynamicShapePlan.h), by
// setCublasWorkspaceForWarmup/Capture (NativeDynamicShapePlan_cublas.cu) running on the
// thread that is executing THAT plan. No plan instance ever executes on two threads at once:
// the native plan cache key includes threadId (NativePlanCache::Key, graph/NativePlanCache.h)
// so two threads requesting the same graph/shape get two distinct plan objects (a cache miss
// for a new threadId always builds a fresh plan via factory(), never hands out another
// thread's plan -- NativePlanCache::getOrInsert, graph/impl/NativePlanCache.cpp), and on the
// Java side DynamicShapePlanExecutor.nativeExecLock serializes every executeNative() call on
// one executor's plan end to end, dispatch through readback. So whichever single thread holds
// tl_cublasWorkspacePtr == this plan's buffer is the only thread that can be running GEMMs
// against it when this function re-applies it to a handle.
static inline void reapplyCublasWorkspace(cublasHandle_t handle) {
  cudaStream_t workspaceCaptureCandidate = DebugHelper::currentCaptureStream();
  const bool workspaceCapturing =
      workspaceCaptureCandidate != nullptr && DebugHelper::streamIsBeingCaptured(&workspaceCaptureCandidate);
  if (!workspaceCapturing && tl_cublasWorkspacePtr != nullptr && tl_cublasWorkspaceSize > 0) {
    // The DSP cuBLAS workspace is a SINGLE buffer allocated on the primary device (0). Applying it
    // to a cuBLAS handle on a SECONDARY device (multi-GPU op-segment sharding) makes the gemm fail
    // with CUBLAS_STATUS_EXECUTION_FAILED — the workspace must live on the handle's device. On a
    // secondary device, verify the workspace actually resides here; if not, skip it and let cuBLAS
    // use its own default per-handle workspace on the correct device. The primary-device hot path
    // (curDev == 0) is unchanged — no extra query, no behavioural difference.
    int curDev = 0;
    cudaGetDevice(&curDev);
    if (curDev != 0) {
      cudaPointerAttributes wa;
      if (cudaPointerGetAttributes(&wa, tl_cublasWorkspacePtr) == cudaSuccess &&
          wa.type == cudaMemoryTypeDevice && wa.device != curDev) {
        // Hygiene drain before cublasSetWorkspace; this whole block is gated by
        // !workspaceCapturing above, so there is no capture to protect.
        DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
            "MmulHelper.cu: reapplyCublasWorkspace skip-stale-workspace");
        // Actively RESET the handle's workspace to cuBLAS's own default (not just skip): the
        // device-1 handle may already carry a stale device-0 workspace from an earlier
        // setCublasWorkspaceForWarmup/Capture at curDev==1. Leaving it set makes the gemm fail.
        cublasSetWorkspace(handle, nullptr, 0);
        return;
      }
      DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
          "MmulHelper.cu: reapplyCublasWorkspace pre-cublasSetWorkspace");
    }
    cublasSetWorkspace(handle, tl_cublasWorkspacePtr, tl_cublasWorkspaceSize);
  }
}

// Map sd::DataType to the corresponding cudaDataType constant used by cublasGemmEx /
// cublasLtMatmulDescCreate.  Returns true when the type is supported, false otherwise.
// BFLOAT16 requires CUDA 11+ (CUDA_R_16BF).
static inline bool sdToCudaDataType(DataType dt, cudaDataType& out) {
  switch (dt) {
    case FLOAT32:   out = CUDA_R_32F;  return true;
    case DOUBLE:    out = CUDA_R_64F;  return true;
    case HALF:      out = CUDA_R_16F;  return true;
    case BFLOAT16:  out = CUDA_R_16BF; return true;
    case INT8:      out = CUDA_R_8I;   return true;
    case FLOAT8:      out = CUDA_R_8F_E4M3; return true;
    case FLOAT8_E5M2: out = CUDA_R_8F_E5M2; return true;
    default:        return false;
  }
}

// Per-operand cast cache state for CUDA graph capture.
// During non-capture execution, cast results are cached here.
// During capture, cached buffers are reused via assign() to avoid
// capture workspace allocations that may not replay correctly.
// Consolidates what was 14 separate thread-locals into two struct instances.
struct CastCacheSide {
  std::vector<NDArray*> cache;
  size_t index = 0;
  std::unordered_map<const NDArray*, NDArray*> captureCastReuse;
  const NDArray* lastCaptureCastSource = nullptr;
  NDArray* lastCaptureCastArray = nullptr;
  // Per-slot source buffer tracking for skip-assign optimization.
  // When the source NDArray's DataBuffer pointer hasn't changed since the last
  // assign to a given cache slot, we skip the copy — constant weights (frozen
  // in DSP) are the same every decode step.
  // HAZARD: the pointer is only a valid identity while the DataBuffer object
  // lives. Plan teardown frees constants and the heap reuses their addresses;
  // a new plan's same-shape constant can then alias a retired entry and skip
  // the refresh. bumpCastCacheEpoch() (called at plan destruction) invalidates
  // these guards lazily on every thread via the epoch check below.
  std::vector<const void*> sourcePtrs;
  // Content version of the source at the last assign, keyed like sourcePtrs:
  // (contentGeneration, lastWriteTick). A "constant" DataBuffer is not
  // necessarily immutable: SameDiff VARIABLE arrays are setCloseable(false),
  // which marks their buffers constant, yet callers mutate them in place
  // (GradCheckUtil putScalar, training updates) on the same DataBuffer. Pointer
  // identity alone would keep serving the pre-mutation cast.
  struct SourceVersion {
    uint64_t generation = 0;
    LongType writeTick = -1;
  };
  std::vector<SourceVersion> sourceVersions;
  uint64_t epoch = 0;

  void resetIndices() {
    index = 0;
    captureCastReuse.clear();
    lastCaptureCastSource = nullptr;
    lastCaptureCastArray = nullptr;
  }

  void resetIndicesTo(size_t hwm) {
    // hwm is the first cache slot NOT baked into a captured CUDA graph. If it
    // equals cache.size(), start appending; wrapping to zero would let live gap
    // matmuls overwrite captured graph inputs.
    index = std::min(hwm, cache.size());
    captureCastReuse.clear();
    lastCaptureCastSource = nullptr;
    lastCaptureCastArray = nullptr;
  }

  // Arrays a mismatching cast replaced while a captured graph could still read
  // them. They are freed with the side, once no graph that baked them can replay.
  std::vector<NDArray*> retired;

  void clear() {
    for (auto* p : cache) delete p;
    cache.clear();
    for (auto* p : retired) delete p;
    retired.clear();
    index = 0;
    captureCastReuse.clear();
    lastCaptureCastSource = nullptr;
    lastCaptureCastArray = nullptr;
    sourcePtrs.clear();
    sourceVersions.clear();
  }
};

// The A and B slots of one execution unit. A captured CUDA graph bakes the
// device addresses of the slots it used, so each DSP segment casts into a scope
// of its own (MmulHelper::enterCastCacheScope). One thread-wide slot list was
// shared by every segment of every plan: a segment on another device, or with
// other shapes, re-cast (retiring the old array for good) or migrated a slot that
// another segment's graph still read, on every decode step. Work outside a
// segment uses the calling thread's default scope.
struct CastCacheScope {
  CastCacheSide a;
  CastCacheSide b;

  void resetIndices() {
    a.resetIndices();
    b.resetIndices();
  }

  void clear() {
    a.clear();
    b.clear();
  }
};

struct CastCacheScopeKey {
  const void* owner;
  LongType unit;

  bool operator==(const CastCacheScopeKey& other) const {
    return owner == other.owner && unit == other.unit;
  }
};

struct CastCacheScopeKeyHash {
  std::size_t operator()(const CastCacheScopeKey& key) const {
    std::size_t h = std::hash<const void*>{}(key.owner);
    h ^= std::hash<LongType>{}(key.unit) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};

// Segment scopes belong to their owner (the plan), not to a thread: a plan can be
// torn down on another thread than the one that executed it.
struct CastCacheScopeRegistry {
  std::mutex mutex;
  std::unordered_map<CastCacheScopeKey, std::unique_ptr<CastCacheScope>, CastCacheScopeKeyHash> scopes;
};

// Never destroyed: plans can be torn down during process exit, after static
// destructors have run.
static CastCacheScopeRegistry& castScopeRegistry() {
  static auto* registry = new CastCacheScopeRegistry();
  return *registry;
}

// SWEPT for the thread-exit CUDA-call-in-destructor hazard (see
// helpers/cuda/ThreadCudaHandleRetirement.h): CastCacheScope/CastCacheSide have no custom
// destructor. Their members (vector<NDArray*>, unordered_map, plain scalars) are only ever
// `delete`d by the explicit clear() method, called from live code, never automatically — the
// implicit destructor at thread exit just destroys the containers of raw pointers without
// deleting the pointees (a leak of any still-cached NDArrays, not a CUDA driver call). Safe as-is;
// no retire-pattern fix needed.
static thread_local CastCacheScope tl_defaultCastScope;
static thread_local CastCacheScope* tl_activeCastScope = nullptr;

static CastCacheScope& activeCastScope() {
  return tl_activeCastScope != nullptr ? *tl_activeCastScope : tl_defaultCastScope;
}

static CastCacheSide& castSideA() { return activeCastScope().a; }
static CastCacheSide& castSideB() { return activeCastScope().b; }

static size_t castArrayBytes(const std::vector<NDArray*>& arrays) {
  size_t bytes = 0;
  for (auto* array : arrays) {
    if (array != nullptr) {
      bytes += static_cast<size_t>(array->lengthOf()) * array->sizeOfT();
    }
  }
  return bytes;
}

// Per-thread cuBLAS / cuBLASLt alpha/beta scalars.
// Every GEMM/GEMV in this file runs its handle in host pointer mode (CUBLAS_POINTER_MODE_HOST and
// the cuBLASLt default CUBLASLT_POINTER_MODE_HOST; cuBLAS handles are thread-local and nothing
// leaves them in device mode — batched_gemm restores the mode it changes). In host pointer mode
// cuBLAS reads alpha/beta on the host during the API call and launches its kernels with the
// values, so no H2D copy is enqueued and a captured graph bakes the values, not this address.
// Plain thread-local storage is therefore correct eagerly and under capture. The former lazily
// cudaHostAlloc'ed block bought nothing and its first use could fall on a capturing thread, where
// cudaHostAlloc is not a capture-safe call; its heap fallback hid that failure.
// Device pointer mode with device-resident constants was not chosen: alpha/beta change per call,
// so each call would need an extra upload or kernel ahead of the GEMM on the launch stream.
struct CublasScalarsPinned {
  float  alphaF;
  float  betaF;
  double alphaD;
  double betaD;
  __half alphaH;
  __half betaH;
};

static CublasScalarsPinned* getCublasScalars() {
  static thread_local CublasScalarsPinned scalars = [] {
    CublasScalarsPinned s;
    s.alphaF = 1.0f;
    s.betaF  = 0.0f;
    s.alphaD = 1.0;
    s.betaD  = 0.0;
    s.alphaH = __float2half(1.0f);
    s.betaH  = __float2half(0.0f);
    return s;
  }();
  return &scalars;
}

// cuBLAS Lt algorithm cache key: uniquely identifies a GEMM configuration
struct LtMatmulCacheKey {
  int deviceId;
  int M, N, K;
  cudaDataType aType, bType, cType;
  cublasOperation_t transA, transB;
  // The fused epilogue (claimCublasLtEpilogue's admission; DEFAULT: none).
  cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DEFAULT;
  size_t workspaceSizeHint;
  int graphCaptureEnabled;
  int scaledOperands = 0;  // 1 when A/B carry cuBLASLt scalar scale pointers
  int deterministic = 0;   // 1 when selection excluded every split-K reduction scheme
  int tf32 = 0;            // 1 when CUBLAS_COMPUTE_32F_FAST_TF32 was explicitly opted into
  int ldc = 0;             // output leading dimension (0 = packed/default N)
  int alphaMode = 0;       // 0 = host scalar, 1 = device scalar (CUBLASLT_POINTER_MODE_DEVICE)

  bool operator==(const LtMatmulCacheKey& other) const {
    return deviceId == other.deviceId && M == other.M && N == other.N && K == other.K &&
           aType == other.aType && bType == other.bType && cType == other.cType &&
           transA == other.transA && transB == other.transB &&
           epilogue == other.epilogue &&
           workspaceSizeHint == other.workspaceSizeHint &&
           graphCaptureEnabled == other.graphCaptureEnabled &&
           scaledOperands == other.scaledOperands && deterministic == other.deterministic &&
           tf32 == other.tf32 && ldc == other.ldc && alphaMode == other.alphaMode;
  }
};

// Hash function for LtMatmulCacheKey
struct LtMatmulCacheKeyHash {
  std::size_t operator()(const LtMatmulCacheKey& key) const {
    std::size_t h = 0;
    h ^= std::hash<int>{}(key.deviceId) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(key.M) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(key.N) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(key.K) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(key.aType) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(key.bType) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(key.cType) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(key.transA) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(key.transB) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(static_cast<int>(key.epilogue)) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<size_t>{}(key.workspaceSizeHint) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(key.graphCaptureEnabled) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(key.scaledOperands) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(key.deterministic) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(key.tf32) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(key.ldc) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(key.alphaMode) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};

// Cached cuBLAS Lt algorithm descriptor (found=false caches negative heuristic misses
// so repeated fallback calls skip cublasLtMatmulPreferenceCreate/AlgoGetHeuristic/Destroy).
struct LtMatmulAlgoCacheEntry {
  cublasLtMatmulAlgo_t algo{};
  size_t workspaceSize = 0;
  bool found = true;
};

// Bounded thread-local cache for cublasLtMatrixLayout_t keyed by (type, rows, cols, ld).
// Like CastCacheScope, does not invoke cublasLtMatrixLayoutDestroy in thread_local
// destructors so JVM/process teardown never calls into an already-unloaded cuBLASLt driver.
struct LtMatrixLayoutKey {
  int type;
  uint64_t rows;
  uint64_t cols;
  int64_t ld;
  bool operator==(const LtMatrixLayoutKey& o) const {
    return type == o.type && rows == o.rows && cols == o.cols && ld == o.ld;
  }
};

struct LtMatrixLayoutKeyHash {
  size_t operator()(const LtMatrixLayoutKey& k) const {
    size_t h = std::hash<int>{}(k.type);
    h ^= std::hash<uint64_t>{}(k.rows) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<uint64_t>{}(k.cols) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(k.ld) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};

static constexpr size_t kLtMatrixLayoutCacheMax = 256;
static thread_local std::unordered_map<LtMatrixLayoutKey, cublasLtMatrixLayout_t, LtMatrixLayoutKeyHash>
    tl_ltMatrixLayoutCache;

static cublasStatus_t getOrCreateLtMatrixLayout(cudaDataType type, uint64_t rows, uint64_t cols, int64_t ld,
                                                cublasLtMatrixLayout_t& out, bool& ownedTemp) {
  ownedTemp = false;
  const LtMatrixLayoutKey key{static_cast<int>(type), rows, cols, ld};
  auto it = tl_ltMatrixLayoutCache.find(key);
  if (it != tl_ltMatrixLayoutCache.end()) {
    out = it->second;
    return CUBLAS_STATUS_SUCCESS;
  }
  cublasLtMatrixLayout_t layout = nullptr;
  const cublasStatus_t st = cublasLtMatrixLayoutCreate(&layout, type, rows, cols, ld);
  if (st != CUBLAS_STATUS_SUCCESS) {
    out = nullptr;
    return st;
  }
  if (tl_ltMatrixLayoutCache.size() < kLtMatrixLayoutCacheMax) {
    tl_ltMatrixLayoutCache.emplace(key, layout);
  } else {
    ownedTemp = true;
  }
  out = layout;
  return CUBLAS_STATUS_SUCCESS;
}

// Thread-local cuBLAS Lt algorithm cache
static thread_local std::unordered_map<LtMatmulCacheKey, LtMatmulAlgoCacheEntry, LtMatmulCacheKeyHash> tl_ltAlgoCache;

// Read-only: see MmulHelper.h for the thread-local caveat. Does not clear or mutate the cache.
size_t MmulHelper::getLtAlgoCacheSize() { return tl_ltAlgoCache.size(); }

void MmulHelper::resetCastCacheIndices() {
  activeCastScope().resetIndices();
  // NOTE: tl_ltAlgoCache is intentionally NOT cleared here.
  // The algo cache is keyed by {M, N, K, types, flags} — different shapes have
  // separate entries, so there is no stale-key risk between steps.  Preserving
  // the cache ensures that capture and replay use the SAME algorithm as warmup
  // (selected with workspace=0).  Clearing it between warmup and capture forces
  // re-selection with a different workspace size, causing algorithm divergence
  // and numerical accuracy regression in merged CUDA graph replay.
}

void MmulHelper::resetCastCacheIndicesTo(size_t hwmA, size_t hwmB) {
  // Clamp to actual cache sizes — the high-water mark must not exceed them.
  // Clear per-call reuse maps: they were populated during capture and
  // are no longer valid for the current replay step's unmerged gap matmuls.
  auto& scope = activeCastScope();
  scope.a.resetIndicesTo(hwmA);
  scope.b.resetIndicesTo(hwmB);
  // NOTE: tl_ltAlgoCache is intentionally NOT cleared here — see resetCastCacheIndices().
}

std::pair<size_t, size_t> MmulHelper::getCastCacheHighWaterMark() {
  auto& scope = activeCastScope();
  return {scope.a.index, scope.b.index};
}

void MmulHelper::clearCastCache() {
  auto& scope = tl_defaultCastScope;
  DSP_DIAG(MEMORY,
           "CAST_CACHE_CLEAR arraysA=%zu arraysB=%zu retired=%zu bytesA=%zu bytesB=%zu retiredBytes=%zu",
           scope.a.cache.size(), scope.b.cache.size(),
           scope.a.retired.size() + scope.b.retired.size(),
           castArrayBytes(scope.a.cache), castArrayBytes(scope.b.cache),
           castArrayBytes(scope.a.retired) + castArrayBytes(scope.b.retired));
  scope.clear();
  tl_ltAlgoCache.clear();
}

void* MmulHelper::enterCastCacheScope(const void* owner, LongType unit) {
  CastCacheScope* previous = tl_activeCastScope;
  CastCacheScope* scope = nullptr;
  if (owner != nullptr) {
    auto& registry = castScopeRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    auto& entry = registry.scopes[CastCacheScopeKey{owner, unit}];
    if (entry == nullptr) entry = std::make_unique<CastCacheScope>();
    scope = entry.get();
  }
  // Re-entering the active scope keeps its position: a nested path of the same
  // unit must not rewind slots the enclosing pass already handed out.
  if (scope != previous) {
    tl_activeCastScope = scope;
    activeCastScope().resetIndices();
  }
  return previous;
}

void MmulHelper::restoreCastCacheScope(void* previous) {
  tl_activeCastScope = static_cast<CastCacheScope*>(previous);
}

void MmulHelper::releaseCastCacheScopes(const void* owner) {
  if (owner == nullptr) return;
  std::vector<std::unique_ptr<CastCacheScope>> released;
  {
    auto& registry = castScopeRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    for (auto it = registry.scopes.begin(); it != registry.scopes.end();) {
      if (it->first.owner == owner) {
        released.push_back(std::move(it->second));
        it = registry.scopes.erase(it);
      } else {
        ++it;
      }
    }
  }
  size_t arrays = 0, retiredArrays = 0, bytes = 0, retiredBytes = 0;
  for (auto& scope : released) {
    if (tl_activeCastScope == scope.get()) tl_activeCastScope = nullptr;
    for (CastCacheSide* side : {&scope->a, &scope->b}) {
      arrays += side->cache.size();
      bytes += castArrayBytes(side->cache);
      retiredArrays += side->retired.size();
      retiredBytes += castArrayBytes(side->retired);
    }
    scope->clear();
  }
  DSP_DIAG(MEMORY,
           "CAST_CACHE_RELEASE owner=%p scopes=%zu arrays=%zu retired=%zu bytes=%zu retiredBytes=%zu",
           owner, released.size(), arrays, retiredArrays, bytes, retiredBytes);
}

// Constant-free epoch: bumped whenever constant DataBuffers may have been
// freed (plan destruction). Each thread's cast cache lazily invalidates its
// skip-assign guards when it observes a newer epoch — pointer identity is
// not trustworthy across frees (heap/pool address reuse, ABA).
static std::atomic<uint64_t> g_castCacheEpoch{1};

void MmulHelper::bumpCastCacheEpoch() {
  uint64_t prev = g_castCacheEpoch.fetch_add(1, std::memory_order_relaxed);
  DSP_DIAG(MEMORY, "CAST_CACHE_EPOCH_BUMP: %llu -> %llu (constant DataBuffers freed — "
           "all threads' skip-assign guards invalidate at next cast)",
           (unsigned long long)prev, (unsigned long long)(prev + 1));
}

// Extern-linkage hook for array/cuda/DataBuffer.cu: a CONSTANT DataBuffer is being freed OUTSIDE plan
// teardown (e.g. Java-side SameDiff.close() closing weight arrays after the
// plan handle is already gone). Its object address can be heap-reused by the
// next graph's constant, so the pointer-keyed skip-assign guards must drop.
// Plan-teardown frees also route here — double bumps are harmless.
void notifyConstantBufferFreedForCastCache() {
  MmulHelper::bumpCastCacheEpoch();
}

static NDArray* castWithPersistentCache(CastCacheSide& side, NDArray* source, DataType targetType) {
  auto& cache = side.cache;
  auto& index = side.index;
  auto& srcPtrs = side.sourcePtrs;
  auto& srcVersions = side.sourceVersions;
  auto versionOf = [](const DataBuffer* db) {
    CastCacheSide::SourceVersion v;
    if (db != nullptr) {
      v.generation = db->contentGeneration();
      v.writeTick = db->lastWriteTick();
    }
    return v;
  };
  auto recordSource = [&](size_t slot, const DataBuffer* db) {
    if (slot >= srcPtrs.size()) srcPtrs.resize(slot + 1, nullptr);
    if (slot >= srcVersions.size()) srcVersions.resize(slot + 1);
    srcPtrs[slot] = db != nullptr ? static_cast<const void*>(db) : nullptr;
    srcVersions[slot] = versionOf(db);
  };

  // Epoch check: after any plan teardown, stop trusting recorded source
  // pointers (freed DataBuffer addresses get reused). Cached cast arrays
  // stay — their CONTENT refreshes via assign() once the guard is dropped.
  {
    uint64_t nowEpoch = g_castCacheEpoch.load(std::memory_order_relaxed);
    if (side.epoch != nowEpoch) {
      DSP_DIAG(MEMORY, "CAST_CACHE_EPOCH_SYNC: thread cast cache guards invalidated "
               "(epoch %llu -> %llu, %zu skip-assign guards dropped, %zu cached arrays kept)",
               (unsigned long long)side.epoch, (unsigned long long)nowEpoch,
               srcPtrs.size(), cache.size());
      std::fill(srcPtrs.begin(), srcPtrs.end(), nullptr);
      side.captureCastReuse.clear();
      side.lastCaptureCastSource = nullptr;
      side.lastCaptureCastArray = nullptr;
      side.epoch = nowEpoch;
    }
  }

  if (index < cache.size()) {
    NDArray* cached = cache[index];
    if (cached != nullptr && cached->dataType() == targetType && cached->isSameShape(source)) {
      // Only immutable buffers may skip the refresh. Decode activations keep
      // stable DataBuffer addresses while their values change every step; using
      // pointer stability alone causes CUDA graph capture to omit the cast node
      // and replay stale warmup values from the cached buffer.
      // A constant-flagged buffer may still be written in place (see
      // SourceVersion), so skipping also requires an unchanged content version.
      // A truly immutable weight never advances its version, so decode keeps
      // skipping every step; a written one refreshes exactly once per write.
      auto* sourceDb = source->dataBuffer();
      const void* srcBufPtr = sourceDb != nullptr ? static_cast<const void*>(sourceDb) : nullptr;
      const bool sourceIsConstant = sourceDb != nullptr && sourceDb->isConstant;
      bool sourceChanged = (index >= srcPtrs.size()) || (srcPtrs[index] != srcBufPtr);
      if (!sourceChanged && sourceIsConstant) {
        const auto now = versionOf(sourceDb);
        const auto& seen = index < srcVersions.size() ? srcVersions[index] : CastCacheSide::SourceVersion{};
        sourceChanged = index >= srcVersions.size() || seen.generation != now.generation ||
                        seen.writeTick != now.writeTick;
      }
      if (!sourceIsConstant || sourceChanged) {
        cached->assign(source);
        // Track the source pointer and content version for next time
        recordSource(index, sourceDb);
      }
      index++;
      return cached;
    }

    if (cached != nullptr) {
      if (tl_graphExecutionActive || tl_dspReplayActive) {
        side.retired.push_back(cached);
      } else {
        delete cached;
      }
    }
    cached = source->cast(targetType);
    cache[index] = cached;
    // Track source pointer and content version (after the cast's own input sync)
    recordSource(index, source->dataBuffer());
    index++;
    return cached;
  }

  NDArray* cached = source->cast(targetType);
  cache.push_back(cached);
  // Track source pointer and content version (after the cast's own input sync).
  // cache and srcPtrs grow together here; recordSource keeps srcVersions aligned.
  recordSource(cache.size() - 1, source->dataBuffer());
  index++;
  return cached;
}

// cuBLAS Lt matmul for decoder logits projection: [1,K] x [K,N] -> [1,N]
// ─── Shared cuBLASLt machinery ───────────────────────────────────────────────

// One cuBLASLt problem description: the operation descriptor plus the A, B and
// C/D layouts. Destroys whatever it created; `valid` is set by the builder once
// every descriptor and attribute was created successfully.
struct LtMatmulDescriptors {
  cublasLtMatmulDesc_t operation = nullptr;
  cublasLtMatrixLayout_t a = nullptr;
  cublasLtMatrixLayout_t b = nullptr;
  cublasLtMatrixLayout_t c = nullptr;
  bool ownsOperation = true;
  bool ownsA = true;
  bool ownsB = true;
  bool ownsC = true;
  bool valid = false;
  // The first failing cuBLASLt status of the builder (SUCCESS when valid), for the report.
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;

  ~LtMatmulDescriptors() {
    if (ownsC && c != nullptr) cublasLtMatrixLayoutDestroy(c);
    if (ownsB && b != nullptr) cublasLtMatrixLayoutDestroy(b);
    if (ownsA && a != nullptr) cublasLtMatrixLayoutDestroy(a);
    if (ownsOperation && operation != nullptr) cublasLtMatmulDescDestroy(operation);
  }
};

// The cuBLASLt numerics the row-major selection (tryLtMatmul) states, per the lane-translation rule (ADR-0184 Section
// 5, user ruling 2026-11-19): no split-K reduction (CUBLASLT_REDUCTION_SCHEME_NONE), so the chosen kernel sums each
// output's K sequence in one pass and is bit-reproducible from run to run, and the pedantic FP32 compute type (no
// reduced-precision reduction, no TF32). The selection also binds no workspace and keys on no execution-regime
// state, so eager, warmup, capture and replay select -- and a captured graph replays -- one algorithm
// (ltMatmulScaled's precedent). kLtComputeType is every cuBLASLt descriptor's compute type (tryLtMatmul and
// ltMatmulScaled), ZLUDA included: nothing shows its libcublaslt rejects the pedantic type, and a rejection is a
// reported descriptor status (DSP_DIAG BACKEND), never a silent 32F. ZLUDA's libcublaslt (v7-preview.8) does reject
// CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK with CUBLAS_STATUS_NOT_SUPPORTED (ZludaRuntime.h,
// supportsCublasLtReductionSchemeMask), so there every selection (tryLtMatmul, ltMatmulScaled) sets no scheme and
// hipBLASLt keeps its own; the algorithm is still pinned per problem by the regime-free key (ruling 2026-11-25).
static constexpr uint32_t kLtReductionSchemes =
    zluda::supportsCublasLtReductionSchemeMask() ? CUBLASLT_REDUCTION_SCHEME_NONE : CUBLASLT_REDUCTION_SCHEME_MASK;
static constexpr cublasComputeType_t kLtComputeType = CUBLAS_COMPUTE_32F_PEDANTIC;

// Returns the algorithm cached for `key`, running the heuristic on a miss.
// `reductionSchemes` is the CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK of the selection: the split-K reduction
// schemes the heuristic may pick. CUBLASLT_REDUCTION_SCHEME_NONE (0) restricts selection to algorithms without a
// split-K reduction: the chosen kernel is then bit-reproducible from run to run, which is what CUDA graph
// capture/replay and the DSP deterministic window require. CUBLASLT_REDUCTION_SCHEME_MASK (every scheme) is the
// vendor default and sets nothing. A caller names the schemes it accepts; a restriction the runtime rejects fails
// the selection.
static bool ltSelectAlgorithm(cublasLtHandle_t handle, const LtMatmulCacheKey& key,
                              const LtMatmulDescriptors& descriptors, size_t maxWorkspace,
                              uint32_t reductionSchemes, LtMatmulAlgoCacheEntry& entry) {
  auto cached = tl_ltAlgoCache.find(key);
  if (cached != tl_ltAlgoCache.end()) {
    if (!cached->second.found) return false;
    entry = cached->second;
    return true;
  }

  cublasLtMatmulPreference_t preference = nullptr;
  if (cublasLtMatmulPreferenceCreate(&preference) != CUBLAS_STATUS_SUCCESS) return false;
  cublasStatus_t status = cublasLtMatmulPreferenceSetAttribute(
      preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &maxWorkspace, sizeof(maxWorkspace));
  if (status == CUBLAS_STATUS_SUCCESS && reductionSchemes != CUBLASLT_REDUCTION_SCHEME_MASK) {
    status = cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                                  &reductionSchemes, sizeof(reductionSchemes));
  }
  cublasLtMatmulHeuristicResult_t result;
  int returned = 0;
  if (status == CUBLAS_STATUS_SUCCESS) {
    status = cublasLtMatmulAlgoGetHeuristic(handle, descriptors.operation, descriptors.a, descriptors.b,
                                            descriptors.c, descriptors.c, preference, 1, &result, &returned);
  }
  cublasLtMatmulPreferenceDestroy(preference);
  if (status != CUBLAS_STATUS_SUCCESS || returned == 0) {
    DSP_DIAG(BACKEND,
             "MmulHelper: cuBLASLt selected no algorithm: status=%d returned=%d M=%d N=%d K=%d a=%d b=%d c=%d "
             "epilogue=%d reductionSchemes=%u scaled=%d compute=%d",
             static_cast<int>(status), returned, key.M, key.N, key.K, static_cast<int>(key.aType),
             static_cast<int>(key.bType), static_cast<int>(key.cType), static_cast<int>(key.epilogue),
             reductionSchemes, key.scaledOperands, static_cast<int>(kLtComputeType));
    if (status != CUBLAS_STATUS_NOT_INITIALIZED && status != CUBLAS_STATUS_ALLOC_FAILED) {
      LtMatmulAlgoCacheEntry miss{};
      miss.found = false;
      tl_ltAlgoCache[key] = miss;
    }
    return false;
  }

  entry = {result.algo, result.workspaceSize, true};
  tl_ltAlgoCache[key] = entry;
  return true;
}

// Launches D = alpha * op(A) * op(B) + beta * D. The scalars live in the
// persistent thread-local pinned block (not stack locals) so the host addresses
// baked into a captured CUDA graph stay valid on replay.
static bool ltLaunch(cublasLtHandle_t handle, const LtMatmulDescriptors& descriptors,
                     const LtMatmulAlgoCacheEntry& entry, double alpha, double beta,
                     const void* a, const void* b, void* d, cudaStream_t stream) {
  getCublasScalars()->alphaF = static_cast<float>(alpha);
  getCublasScalars()->betaF = static_cast<float>(beta);
  // Every selection passes no workspace (tryLtMatmul, ltMatmulScaled), so the
  // algorithm's workspace size is 0 and none is bound here.
  void* workspace = nullptr;
  size_t workspaceSize = 0;
  if (entry.workspaceSize > 0 && tl_cublasWorkspacePtr != nullptr && entry.workspaceSize <= tl_cublasWorkspaceSize) {
    workspace = tl_cublasWorkspacePtr;
    workspaceSize = entry.workspaceSize;
  }
  return cublasLtMatmul(handle, descriptors.operation, &getCublasScalars()->alphaF, a, descriptors.a, b,
                        descriptors.b, &getCublasScalars()->betaF, d, descriptors.c, d, descriptors.c, &entry.algo,
                        workspace, workspaceSize, stream) == CUBLAS_STATUS_SUCCESS;
}

static bool ltLaunchDeviceAlpha(cublasLtHandle_t handle, const LtMatmulDescriptors& descriptors,
                                const LtMatmulAlgoCacheEntry& entry, const float* alphaDevice,
                                const float* betaPtr, const void* a, const void* b, void* d,
                                cudaStream_t stream) {
  void* workspace = nullptr;
  size_t workspaceSize = 0;
  if (entry.workspaceSize > 0 && tl_cublasWorkspacePtr != nullptr && entry.workspaceSize <= tl_cublasWorkspaceSize) {
    workspace = tl_cublasWorkspacePtr;
    workspaceSize = entry.workspaceSize;
  }
  return cublasLtMatmul(handle, descriptors.operation, alphaDevice, a, descriptors.a, b,
                        descriptors.b, betaPtr, d, descriptors.c, d, descriptors.c, &entry.algo,
                        workspace, workspaceSize, stream) == CUBLAS_STATUS_SUCCESS;
}

// cuBLASLt as a consumer of a DSP matmul epilogue offer
// (graph/kernelspec/MatmulEpilogueBinding.h, EpilogueDescriptor.h):
//   - bias: CUBLASLT_EPILOGUE_BIAS, D = alpha*A*B + beta*C + bias -- applied
//     after the linear part (appliesAfterLinear).
//   - RELU: CUBLASLT_EPILOGUE_RELU_BIAS, max(x, 0). cuBLASLt documents no NaN
//     or +0/-0 rule (activationPick: VendorPickRule::UNSPECIFIED); native relu
//     returns the element for NaN and -0.
//   - GELU_TANH: CUBLASLT_EPILOGUE_GELU_BIAS, the tanh approximation
//     0.5x(1 + tanh(sqrt(2/pi)(x + 0.044715x^3))) -- native's PreciseGELU
//     formula, evaluated with cuBLASLt's own tanh (approximateActivations).
//     GELU_SIGMOID (this framework's x*sigmoid(1.702x)) is a different
//     function and is not declared.
//   - numerics: Lt adds the bias and applies the activation on the fp32
//     accumulator and converts to C's type once; native stores the product to
//     C's type before the bias add and rounds to storage between activation
//     steps (the identity for FLOAT32). These, cuBLASLt's tanh and its RELU
//     pick rules are report facts held by parity-test tolerances
//     (DspMatmulEpilogueFusionParityTest#rowVectorChainMatchesNativeThroughCublasLt),
//     never admission inputs (user ruling 2026-11-25; admitEpilogue reads none
//     of them), so the profile declares no relaxation.
//   - storage: FLOAT32, HALF and BFLOAT16 -- sdToCudaDataType's CUDA_R_32F,
//     CUDA_R_16F and CUDA_R_16BF; the bias is in C's type (matmulBiasBindable),
//     Lt's default bias type for a 16-bit D.
//   - no residual stage: Lt's C operand is beta-scaled, not an epilogue add.
static const kernelspec::EpilogueConsumerProfile& cublasLtEpilogueProfile() {
  static const kernelspec::EpilogueConsumerProfile profile = [] {
    kernelspec::EpilogueConsumerProfile p;
    p.consumer = "cuBLASLt";
    p.bias = true;
    p.activations = kernelspec::epilogueActivationBit(kernelspec::EpilogueActivation::RELU) |
                    kernelspec::epilogueActivationBit(kernelspec::EpilogueActivation::GELU_TANH);
    p.approximateActivations = kernelspec::epilogueActivationBit(kernelspec::EpilogueActivation::GELU_TANH);
    p.appliesAfterLinear = true;
    p.storage = {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16};
    p.activationPick.primitive = "CUBLASLT_EPILOGUE_RELU_BIAS";
    p.activationPick.nan = kernelspec::VendorPickRule::UNSPECIFIED;
    p.activationPick.tie = kernelspec::VendorPickRule::UNSPECIFIED;
    return p;
  }();
  return profile;
}

// The one mapping of an admitted central epilogue onto a cuBLASLt epilogue:
// BIAS alone, or BIAS followed by the admitted activation. An admission this
// table does not cover is a profile/table mismatch and throws.
static cublasLtEpilogue_t cublasLtEpilogueOf(const kernelspec::EpilogueAdmission& admission) {
  if (admission.members == 1) return CUBLASLT_EPILOGUE_BIAS;
  if (admission.members == 2) {
    switch (admission.applied.activation) {
      case kernelspec::EpilogueActivation::RELU:
        return CUBLASLT_EPILOGUE_RELU_BIAS;
      case kernelspec::EpilogueActivation::GELU_TANH:
        return CUBLASLT_EPILOGUE_GELU_BIAS;
      default:
        break;
    }
  }
  THROW_EXCEPTION((std::string("MmulHelper: cuBLASLt has no epilogue for admitted ") +
                   kernelspec::epilogueDescriptorText(admission.applied))
                      .c_str());
}

// The cuBLASLt epilogue this call applies of an offered epilogue for C, and
// the members it covers (0: none, epilogue DEFAULT). Only when the operands
// are exactly the row-major dense layout buildRowMajorLtDescriptors
// describes, C itself is the Lt output (pC == C), and the bias is a
// contiguous rank-1 vector of C's type and length N.
// Whether x[rows, cols] is the dense row-major layout buildRowMajorLtDescriptors
// describes (unit column stride, row stride cols).
static bool ltRowMajorDense(NDArray* x, int rows, int cols) {
  return (cols == 1 || x->strideAt(1) == 1) && (rows == 1 || x->strideAt(0) == cols);
}

static bool ltColMajorDense(NDArray* x, int rows, int cols) {
  return (rows == 1 || x->strideAt(0) == 1) && (cols == 1 || x->strideAt(1) == rows);
}

static int claimCublasLtEpilogue(NDArray* C, NDArray* pA, NDArray* pB, NDArray* pC, int M, int N, int K,
                                 double alpha, double beta, kernelspec::EpilogueClaim& claim,
                                 cublasLtEpilogue_t& ltEpilogue) {
  ltEpilogue = CUBLASLT_EPILOGUE_DEFAULT;
  if (!kernelspec::anyEpilogueOffered() || pC != C) return 0;
  const bool bDense = ltRowMajorDense(pB, K, N) || ltColMajorDense(pB, K, N);
  if (!ltRowMajorDense(pA, M, K) || !bDense || !ltRowMajorDense(pC, M, N)) return 0;
  if (!kernelspec::claimEpilogue(kernelspec::EpilogueProducer::MATMUL, C, claim)) return 0;
  NDArray* bias = claim.bias;
  if (!kernelspec::matmulBiasBindable(bias, C->dataType(), N)) return 0;
  const kernelspec::EpilogueAdmission admission =
      kernelspec::admitEpilogue(claim.descriptor.withLinear(alpha, beta), cublasLtEpilogueProfile(), C->dataType());
  if (admission.members < 2 && !admission.reason.empty())
    DSP_DIAG(BACKEND, "MmulHelper: cuBLASLt epilogue applies %d member(s): %s", admission.members,
             admission.reason.c_str());
  if (admission.members == 0) return 0;
  ltEpilogue = cublasLtEpilogueOf(admission);
  return admission.members;
}

// Row-major C[M,N] = A[M,K] x B[K,N] expressed column-major as C^T = op(B_cm) x A^T:
// When B[K,N] is row-major (bColMajor=false), memory is B^T[N,K] column-major (ld N, TRANSA=OP_N).
// When B[K,N] is column-major (bColMajor=true, e.g. w[N,K].transpose()), memory is B[K,N] column-major (ld K, TRANSA=OP_T).
// A[M,K] row-major is A^T[K,M] column-major (ld K, TRANSB=OP_N).
// Optionally fuses a bias(+activation) epilogue (claimCublasLtEpilogue).
static int ltDeviceSmMajor(int deviceId) {
  static std::atomic<int> cache[64];
  if (deviceId >= 0 && deviceId < 64) {
    const int cached = cache[deviceId].load(std::memory_order_relaxed);
    if (cached > 0) return cached;
  }
  int major = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, deviceId) != cudaSuccess) {
    return 0;
  }
  if (deviceId >= 0 && deviceId < 64 && major > 0) {
    cache[deviceId].store(major, std::memory_order_relaxed);
  }
  return major;
}

static void buildRowMajorLtDescriptors(LtMatmulDescriptors& descriptors, int M, int N, int K,
                                       cudaDataType aType, cudaDataType bType, cudaDataType cType,
                                       cublasLtEpilogue_t epilogue, const void* biasPtr,
                                       bool bColMajor = false, bool useTf32 = false,
                                       bool useLowPrecisionTensorCore = false) {
  const cublasComputeType_t computeType =
      (useTf32 && aType == CUDA_R_32F && bType == CUDA_R_32F && cType == CUDA_R_32F)
          ? CUBLAS_COMPUTE_32F_FAST_TF32
          : (useLowPrecisionTensorCore && (aType == CUDA_R_16F || aType == CUDA_R_16BF) && aType == bType)
                ? CUBLAS_COMPUTE_32F
                : kLtComputeType;
  cublasStatus_t status = cublasLtMatmulDescCreate(&descriptors.operation, computeType, CUDA_R_32F);
  const cublasOperation_t transAOp = bColMajor ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t noTranspose = CUBLAS_OP_N;
  if (status == CUBLAS_STATUS_SUCCESS)
    status = cublasLtMatmulDescSetAttribute(descriptors.operation, CUBLASLT_MATMUL_DESC_TRANSA, &transAOp,
                                            sizeof(transAOp));
  if (status == CUBLAS_STATUS_SUCCESS)
    status = cublasLtMatmulDescSetAttribute(descriptors.operation, CUBLASLT_MATMUL_DESC_TRANSB, &noTranspose,
                                            sizeof(noTranspose));
  if (status == CUBLAS_STATUS_SUCCESS && epilogue != CUBLASLT_EPILOGUE_DEFAULT && biasPtr != nullptr) {
    status = cublasLtMatmulDescSetAttribute(descriptors.operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue,
                                            sizeof(epilogue));
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatmulDescSetAttribute(descriptors.operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &biasPtr,
                                              sizeof(biasPtr));
  }
  if (status == CUBLAS_STATUS_SUCCESS) {
    if (bColMajor)
      status = cublasLtMatrixLayoutCreate(&descriptors.a, bType, K, N, K);
    else
      status = cublasLtMatrixLayoutCreate(&descriptors.a, bType, N, K, N);
  }
  if (status == CUBLAS_STATUS_SUCCESS) status = cublasLtMatrixLayoutCreate(&descriptors.b, aType, K, M, K);
  if (status == CUBLAS_STATUS_SUCCESS) status = cublasLtMatrixLayoutCreate(&descriptors.c, cType, N, M, N);
  descriptors.status = status;
  descriptors.valid = status == CUBLAS_STATUS_SUCCESS;
}

// Narrow fast path targeting large N (vocab projection) with mixed precision.
// Returns true if Lt matmul was executed, false to fall back to standard cuBLAS.
static bool tryLtMatmul(NDArray* A, NDArray* B, NDArray* C, double alpha, double beta,
                       NDArray* pA, NDArray* pB, NDArray* pC,
                       int M, int N, int K,
                       bool transA, bool transB,
                       cudaDataType aType, cudaDataType bType, cudaDataType cType,
                       cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DEFAULT, const void* biasPtr = nullptr,
                       int64_t biasSize = 0, bool bColMajor = false) {
  // Deterministic by configuration (kLtReductionSchemes, kLtComputeType,
  // no workspace, a regime-free key), so the same call runs eagerly and in a plan's
  // warmup, capture and replay. The deterministic-cuBLAS window (tl_cublasLtDisabled)
  // selects only the column-major cuBLAS algorithm, never whether Lt runs.

  // When epilogue fusion is requested, relax the gating — cublasLt handles general matmul.
  // Without epilogue, keep tight gating for the decoder logits projection fast path.
  if (epilogue == CUBLASLT_EPILOGUE_DEFAULT) {
    if (M != 1) return false;
    if (cType != CUDA_R_32F) return false;
    const bool fp16Vocab = bType == CUDA_R_16F && (aType == CUDA_R_32F || aType == CUDA_R_16F);
    const bool bf16Vocab = bType == CUDA_R_16BF && aType == CUDA_R_16BF &&
                           ltDeviceSmMajor(AffinityManager::currentDeviceId()) >= 8;
    if (!fp16Vocab && !bf16Vocab) return false;
    if (N < 16384) return false;  // Only for large vocab projections
    // Expect row-major A [1,K] (transA==false) with either row-major B [K,N] (bColMajor==false, transB==true)
    // or col-major B [K,N] (bColMajor==true, transB==false, i.e. zero-copy w[N,K]^T).
    if (transA || (!bColMajor && !transB) || (bColMajor && transB)) return false;
    // Prefer our 128-bit vectorized denseRowVecGemv128Kernel (~245 GB/s on GB10/Blackwell) over
    // cuBLASLt gemvx (~175 GB/s) when operands match its exact guard (zero-copy B^T, alpha=1, beta=0,
    // 16-byte aligned, K>=256, K%8==0, HALF/BF16 -> FLOAT).
    if (bColMajor && alpha == 1.0 && beta == 0.0 && aType == bType &&
        (aType == CUDA_R_16F || aType == CUDA_R_16BF) && K >= 256 && (K & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(pA->specialBuffer()) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(pB->specialBuffer()) & 15u) == 0) &&
        (N == 1 || (pB->strideAt(1) >= K && (pB->strideAt(1) & 7) == 0))) {
      return false;
    }
  }

  auto ltHandlePtr = CublasHelper::getInstance().ltHandle();
  if (ltHandlePtr == nullptr) return false;
  auto ltHandle = reinterpret_cast<cublasLtHandle_t*>(ltHandlePtr);
  auto stream = A->getContext()->getCudaStream();

  LtMatmulCacheKey key;
  key.deviceId = AffinityManager::currentDeviceId();
  key.M = M;
  key.N = N;
  key.K = K;
  key.aType = aType;
  key.bType = bType;
  key.cType = cType;
  key.transA = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
  key.transB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
  key.epilogue = epilogue;
  // The algorithm is a pure function of the problem: selection binds no workspace and the
  // key carries no execution-regime state (workspace availability, capture mode), which
  // changes between warmup, capture and replay -- an algorithm that followed it would
  // change the reduction order, and the bits, of the same computation. A miss under
  // capture runs the host-only heuristic, which returns that same algorithm.
  const bool fastMathAllowed = Environment::getInstance().cublasTf32Enabled() &&
                               !tl_cublasLtDisabled &&
                               !zluda::isZludaRuntimeAvailable() &&
                               ltDeviceSmMajor(key.deviceId) >= 8;
  const bool useTf32 = fastMathAllowed && aType == CUDA_R_32F && bType == CUDA_R_32F && cType == CUDA_R_32F;
  const bool useLowPrecisionTensorCore =
      fastMathAllowed && (aType == CUDA_R_16F || aType == CUDA_R_16BF) && aType == bType;
  key.workspaceSizeHint = 0;
  key.graphCaptureEnabled = 0;
  key.deterministic = kLtReductionSchemes == CUBLASLT_REDUCTION_SCHEME_NONE ? 1 : 0;
  key.tf32 = useTf32 ? 1 : (useLowPrecisionTensorCore ? 2 : 0);

  LtMatmulDescriptors descriptors;
  buildRowMajorLtDescriptors(descriptors, M, N, K, aType, bType, cType, epilogue, biasPtr, bColMajor,
                             useTf32, useLowPrecisionTensorCore);
  if (!descriptors.valid) {
    DSP_DIAG(BACKEND, "MmulHelper: cuBLASLt rejected the row-major descriptors: status=%d M=%d N=%d K=%d a=%d b=%d "
             "c=%d epilogue=%d compute=%d", static_cast<int>(descriptors.status), M, N, K, static_cast<int>(aType),
             static_cast<int>(bType), static_cast<int>(cType), static_cast<int>(epilogue),
             static_cast<int>(kLtComputeType));
    return false;
  }

  LtMatmulAlgoCacheEntry entry;
  if (!ltSelectAlgorithm(*ltHandle, key, descriptors, 0, kLtReductionSchemes, entry))
    return false;
  const bool launched = ltLaunch(*ltHandle, descriptors, entry, alpha, beta, pB->specialBuffer(),
                                 pA->specialBuffer(), pC->specialBuffer(), *stream);
  DSP_DIAG(BACKEND, "MmulHelper: cuBLASLt row-major matmul M=%d N=%d K=%d epilogue=%d launched=%d", M, N, K,
           static_cast<int>(epilogue), launched ? 1 : 0);
  return launched;
}

// Largest row count of the decode class. Every call in the class runs the
// algorithm selected for exactly this width, so a row's reduction order — and
// therefore its bits — do not depend on how many rows the call carries.
// Speculative decoding relies on that: the same token position is computed in
// calls of different widths and must agree bit for bit with greedy decoding.
static constexpr LongType kLtDecodeClassRows = 16;

// Row-major z[rows, columns] = x[rows, depth] . w[columns, depth]^T is, column-major,
// z^T(columns x rows) = op_T(w: depth x columns, ld depth) * (x: depth x rows, ld depth)
// — the TN form low-precision cuBLASLt kernels require.
static void buildScaledLtDescriptors(LtMatmulDescriptors& descriptors, LongType rows, LongType columns,
                                     LongType depth, cudaDataType operandType, cudaDataType outputType,
                                     const float* xScale, const float* wScale, LongType ldc = 0,
                                     int alphaMode = 0) {
  // cuBLASLt FP8 tensor-core kernels require CUBLAS_COMPUTE_32F (CUBLAS_COMPUTE_32F_PEDANTIC is
  // rejected with CUBLAS_STATUS_NOT_SUPPORTED for CUDA_R_8F_E4M3 / CUDA_R_8F_E5M2 operands), and
  // FP16/BF16 quantized-linear prefill GEMMs (ModelOpt NVFP4/FP8-WO dequant-cublaslt) also need
  // CUBLAS_COMPUTE_32F so cuBLASLt selects full-FP32-accumulating Tensor Core kernels instead of
  // scalar SIMT FP32 fallback (~10x faster on Blackwell/Ampere while keeping deterministic
  // CUBLASLT_REDUCTION_SCHEME_NONE). Explicitly disable fast-accum on FP8 so cuBLASLt performs
  // full FP32 promotion between MMA tiles.
  const bool isFp8Operand = (operandType == CUDA_R_8F_E4M3 || operandType == CUDA_R_8F_E5M2);
  const bool isLowPrecisionTensorCore =
      isFp8Operand || operandType == CUDA_R_16F || operandType == CUDA_R_16BF;
  const cublasComputeType_t computeType = isLowPrecisionTensorCore ? CUBLAS_COMPUTE_32F : kLtComputeType;
  cublasStatus_t status = cublasLtMatmulDescCreate(&descriptors.operation, computeType, CUDA_R_32F);
  if (status == CUBLAS_STATUS_SUCCESS && alphaMode != 0) {
    const cublasLtPointerMode_t ptrMode = CUBLASLT_POINTER_MODE_DEVICE;
    status = cublasLtMatmulDescSetAttribute(descriptors.operation, CUBLASLT_MATMUL_DESC_POINTER_MODE, &ptrMode,
                                            sizeof(ptrMode));
  }
  if (status == CUBLAS_STATUS_SUCCESS && isFp8Operand) {
    const int8_t fastAccum = 0;
    status = cublasLtMatmulDescSetAttribute(descriptors.operation, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fastAccum,
                                            sizeof(fastAccum));
  }
  const cublasOperation_t transposeW = CUBLAS_OP_T;
  const cublasOperation_t noTranspose = CUBLAS_OP_N;
  if (status == CUBLAS_STATUS_SUCCESS)
    status = cublasLtMatmulDescSetAttribute(descriptors.operation, CUBLASLT_MATMUL_DESC_TRANSA, &transposeW,
                                            sizeof(transposeW));
  if (status == CUBLAS_STATUS_SUCCESS)
    status = cublasLtMatmulDescSetAttribute(descriptors.operation, CUBLASLT_MATMUL_DESC_TRANSB, &noTranspose,
                                            sizeof(noTranspose));
  if (status == CUBLAS_STATUS_SUCCESS && wScale != nullptr)
    status = cublasLtMatmulDescSetAttribute(descriptors.operation, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &wScale,
                                            sizeof(wScale));
  if (status == CUBLAS_STATUS_SUCCESS && xScale != nullptr)
    status = cublasLtMatmulDescSetAttribute(descriptors.operation, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &xScale,
                                            sizeof(xScale));
  if (status == CUBLAS_STATUS_SUCCESS)
    status = cublasLtMatrixLayoutCreate(&descriptors.a, operandType, depth, columns, depth);
  if (status == CUBLAS_STATUS_SUCCESS)
    status = cublasLtMatrixLayoutCreate(&descriptors.b, operandType, depth, rows, depth);
  const LongType outLd = ldc > 0 ? ldc : columns;
  if (status == CUBLAS_STATUS_SUCCESS)
    status = cublasLtMatrixLayoutCreate(&descriptors.c, outputType, columns, rows, outLd);
  descriptors.status = status;
  descriptors.valid = status == CUBLAS_STATUS_SUCCESS;
}

bool MmulHelper::ltMatmulScaled(LaunchContext* context, const void* x, const void* w, void* z,
                                LongType rows, LongType columns, LongType depth, DataType operandType,
                                DataType outputType, const float* xScale, const float* wScale,
                                LongType ldc, const float* alphaDevice, const float* betaDeviceZero) {
  cudaDataType operandCudaType, outputCudaType;
  if (!sdToCudaDataType(operandType, operandCudaType) || !sdToCudaDataType(outputType, outputCudaType))
    return false;
  int alphaMode = 0;
  if (alphaDevice != nullptr) {
    if (zluda::isZludaRuntimeAvailable() || betaDeviceZero == nullptr) return false;
    alphaMode = 1;
  }
  auto ltHandlePtr = CublasHelper::getInstance().ltHandle();
  if (ltHandlePtr == nullptr) return false;
  auto ltHandle = reinterpret_cast<cublasLtHandle_t*>(ltHandlePtr);

  const LongType outLd = ldc > 0 ? ldc : columns;
  LtMatmulDescriptors launch;
  buildScaledLtDescriptors(launch, rows, columns, depth, operandCudaType, outputCudaType, xScale, wScale, outLd,
                           alphaMode);
  if (!launch.valid) {
    DSP_DIAG(BACKEND, "MmulHelper: cuBLASLt rejected the scaled descriptors: status=%d rows=%lld columns=%lld "
             "depth=%lld ldc=%lld operand=%d output=%d compute=%d alphaMode=%d", static_cast<int>(launch.status),
             static_cast<long long>(rows), static_cast<long long>(columns), static_cast<long long>(depth),
             static_cast<long long>(outLd), static_cast<int>(operandCudaType), static_cast<int>(outputCudaType),
             static_cast<int>(kLtComputeType), alphaMode);
    return false;
  }

  // The algorithm is a pure function of the problem class. Selection uses no
  // workspace and the key carries no execution-regime state, because workspace
  // availability and capture mode change between warmup, capture and replay
  // and between plans; an algorithm that followed them would change the
  // reduction order, and the bits, of the same computation.
  const LongType selectionRows = rows <= kLtDecodeClassRows ? kLtDecodeClassRows : rows;
  LtMatmulCacheKey key;
  key.deviceId = AffinityManager::currentDeviceId();
  key.M = static_cast<int>(selectionRows);
  key.N = static_cast<int>(columns);
  key.K = static_cast<int>(depth);
  key.aType = operandCudaType;
  key.bType = operandCudaType;
  key.cType = outputCudaType;
  key.transA = CUBLAS_OP_T;
  key.transB = CUBLAS_OP_N;
  key.epilogue = CUBLASLT_EPILOGUE_DEFAULT;
  key.workspaceSizeHint = 0;
  key.graphCaptureEnabled = 0;
  key.scaledOperands = (xScale != nullptr || wScale != nullptr) ? 1 : 0;
  key.deterministic = kLtReductionSchemes == CUBLASLT_REDUCTION_SCHEME_NONE ? 1 : 0;
  key.ldc = (outLd != columns) ? static_cast<int>(outLd) : 0;
  key.alphaMode = alphaMode;

  LtMatmulAlgoCacheEntry entry;
  if (selectionRows == rows) {
    if (!ltSelectAlgorithm(*ltHandle, key, launch, 0, kLtReductionSchemes, entry)) return false;
  } else {
    LtMatmulDescriptors selection;
    buildScaledLtDescriptors(selection, selectionRows, columns, depth, operandCudaType, outputCudaType, xScale,
                             wScale, outLd, alphaMode);
    if (!selection.valid || !ltSelectAlgorithm(*ltHandle, key, selection, 0, kLtReductionSchemes, entry))
      return false;
    cublasLtMatmulHeuristicResult_t check;
    if (cublasLtMatmulAlgoCheck(*ltHandle, launch.operation, launch.a, launch.b, launch.c, launch.c, &entry.algo,
                                &check) != CUBLAS_STATUS_SUCCESS)
      THROW_EXCEPTION(("MmulHelper::ltMatmulScaled: the decode-class algorithm selected for " +
                       std::to_string(kLtDecodeClassRows) + " rows rejects " + std::to_string(rows) +
                       " rows; running it on another path would break bit-parity across decode widths")
                          .c_str());
  }
  if (alphaMode == 0) {
    return ltLaunch(*ltHandle, launch, entry, 1.0, 0.0, w, x, z, *context->getCudaStream());
  }
  return ltLaunchDeviceAlpha(*ltHandle, launch, entry, alphaDevice, betaDeviceZero, w, x, z, *context->getCudaStream());
}

bool MmulHelper::ltMatmulNvfp4(LaunchContext* context, const void* xFp4, const void* wFp4, void* z,
                               const void* xScaleSwizzled, const void* wScaleSwizzled,
                               LongType rows, LongType columns, LongType depth, DataType outputType,
                               const float* alphaDevice, const float* betaDeviceZero,
                               void* workspace, size_t workspaceBytes) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  if (zluda::isZludaRuntimeAvailable() || alphaDevice == nullptr || betaDeviceZero == nullptr) return false;
  const int deviceId = AffinityManager::currentDeviceId();
  if (ltDeviceSmMajor(deviceId) < 10) return false;
  cudaDataType outputCudaType;
  if (!sdToCudaDataType(outputType, outputCudaType)) return false;
  auto ltHandlePtr = CublasHelper::getInstance().ltHandle();
  if (ltHandlePtr == nullptr) return false;
  auto ltHandle = reinterpret_cast<cublasLtHandle_t*>(ltHandlePtr);

  // Reuse a thread-local NVFP4 MatmulDesc (static attributes set once; only per-call
  // A/B scale pointers updated) and bounded thread-local MatrixLayouts to eliminate 13
  // cuBLASLt create/set/destroy API calls per prefill GEMM (~7.6K calls/turn on Qwen3.6).
  static thread_local cublasLtMatmulDesc_t tl_nvfp4OpDesc = nullptr;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (tl_nvfp4OpDesc == nullptr) {
    cublasLtMatmulDesc_t desc = nullptr;
    status = cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (status == CUBLAS_STATUS_SUCCESS) {
      const cublasLtPointerMode_t ptrMode = CUBLASLT_POINTER_MODE_DEVICE;
      status = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &ptrMode, sizeof(ptrMode));
    }
    const cublasOperation_t transposeW = CUBLAS_OP_T;
    const cublasOperation_t noTranspose = CUBLAS_OP_N;
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &transposeW, sizeof(transposeW));
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &noTranspose, sizeof(noTranspose));
    const int32_t scaleMode = static_cast<int32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    if (status == CUBLAS_STATUS_SUCCESS) {
      tl_nvfp4OpDesc = desc;
    } else if (desc != nullptr) {
      cublasLtMatmulDescDestroy(desc);
    }
  }

  LtMatmulDescriptors launch;
  launch.operation = tl_nvfp4OpDesc;
  launch.ownsOperation = false;
  if (status == CUBLAS_STATUS_SUCCESS)
    status = cublasLtMatmulDescSetAttribute(launch.operation, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &wScaleSwizzled,
                                            sizeof(wScaleSwizzled));
  if (status == CUBLAS_STATUS_SUCCESS)
    status = cublasLtMatmulDescSetAttribute(launch.operation, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &xScaleSwizzled,
                                            sizeof(xScaleSwizzled));
  if (status == CUBLAS_STATUS_SUCCESS)
    status = getOrCreateLtMatrixLayout(CUDA_R_4F_E2M1, depth, columns, depth, launch.a, launch.ownsA);
  if (status == CUBLAS_STATUS_SUCCESS)
    status = getOrCreateLtMatrixLayout(CUDA_R_4F_E2M1, depth, rows, depth, launch.b, launch.ownsB);
  if (status == CUBLAS_STATUS_SUCCESS)
    status = getOrCreateLtMatrixLayout(outputCudaType, columns, rows, columns, launch.c, launch.ownsC);
  launch.status = status;
  launch.valid = (status == CUBLAS_STATUS_SUCCESS);
  if (!launch.valid) {
    DSP_DIAG(BACKEND, "MmulHelper::ltMatmulNvfp4 descriptor failed: status=%d rows=%lld columns=%lld depth=%lld out=%d",
             static_cast<int>(status), static_cast<long long>(rows), static_cast<long long>(columns),
             static_cast<long long>(depth), static_cast<int>(outputCudaType));
    return false;
  }

  LtMatmulCacheKey key;
  key.deviceId = deviceId;
  key.M = static_cast<int>(rows);
  key.N = static_cast<int>(columns);
  key.K = static_cast<int>(depth);
  key.aType = CUDA_R_4F_E2M1;
  key.bType = CUDA_R_4F_E2M1;
  key.cType = outputCudaType;
  key.transA = CUBLAS_OP_T;
  key.transB = CUBLAS_OP_N;
  key.epilogue = CUBLASLT_EPILOGUE_DEFAULT;
  key.workspaceSizeHint = workspaceBytes;
  key.graphCaptureEnabled = 0;
  key.scaledOperands = 2;  // distinct from FP8 per-tensor scaledOperands=1
  key.deterministic = 1;
  key.ldc = 0;
  key.alphaMode = 1;

  LtMatmulAlgoCacheEntry entry;
  bool selected = ltSelectAlgorithm(*ltHandle, key, launch, workspaceBytes, kLtReductionSchemes, entry);
  if (!selected && kLtReductionSchemes != CUBLASLT_REDUCTION_SCHEME_MASK) {
    key.deterministic = 0;
    selected = ltSelectAlgorithm(*ltHandle, key, launch, workspaceBytes, CUBLASLT_REDUCTION_SCHEME_MASK, entry);
  }
  if (!selected) return false;
  if (entry.workspaceSize > workspaceBytes) {
    DSP_DIAG(BACKEND, "MmulHelper::ltMatmulNvfp4 algo workspace %zu > avail %zu", entry.workspaceSize, workspaceBytes);
    return false;
  }
  void* ws = (entry.workspaceSize > 0 && workspace != nullptr) ? workspace : nullptr;
  const size_t wsBytes = ws != nullptr ? workspaceBytes : 0;
  const cublasStatus_t runStatus = cublasLtMatmul(
      *ltHandle, launch.operation, alphaDevice, wFp4, launch.a, xFp4, launch.b, betaDeviceZero, z, launch.c, z,
      launch.c, &entry.algo, ws, wsBytes, *context->getCudaStream());
  if (runStatus != CUBLAS_STATUS_SUCCESS) {
    DSP_DIAG(BACKEND, "MmulHelper::ltMatmulNvfp4 launch failed: status=%d rows=%lld columns=%lld depth=%lld",
             static_cast<int>(runStatus), static_cast<long long>(rows), static_cast<long long>(columns),
             static_cast<long long>(depth));
    return false;
  }
  return true;
#else
  (void)context; (void)xFp4; (void)wFp4; (void)z; (void)xScaleSwizzled; (void)wScaleSwizzled;
  (void)rows; (void)columns; (void)depth; (void)outputType; (void)alphaDevice; (void)betaDeviceZero;
  (void)workspace; (void)workspaceBytes;
  return false;
#endif
}

bool MmulHelper::ltMatmulFp8OuterVec(LaunchContext* context, const void* xFp8, const void* wFp8, void* z,
                                     const float* xRowScale, const float* wColScale,
                                     LongType rows, LongType columns, LongType depth, DataType outputType,
                                     void* workspace, size_t workspaceBytes) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  if (zluda::isZludaRuntimeAvailable() || xRowScale == nullptr || wColScale == nullptr) return false;
  const int deviceId = AffinityManager::currentDeviceId();
  if (ltDeviceSmMajor(deviceId) < 10) return false;
  cudaDataType outputCudaType;
  if (!sdToCudaDataType(outputType, outputCudaType)) return false;
  // Cache per-(device, outType) OUTER_VEC_32F support: sm_120/sm_121 (RTX 5090 / DGX Spark GB10)
  // lacks OUTER_VEC_32F cuBLASLt heuristics, so caching unsupported avoids rebuilding descriptors
  // hundreds of times per prefill chunk before falling through to Tier-2 RawFp32.
  static std::atomic<int8_t> sOuterVecSupport[64 * 4]{};
  const int outBucket = outputCudaType == CUDA_R_16F ? 0
      : (outputCudaType == CUDA_R_16BF ? 1 : (outputCudaType == CUDA_R_32F ? 2 : 3));
  const int supportSlot = (deviceId >= 0 && deviceId < 64) ? (deviceId * 4 + outBucket) : -1;
  if (supportSlot >= 0 && sOuterVecSupport[supportSlot].load(std::memory_order_relaxed) < 0) {
    return false;
  }
  auto ltHandlePtr = CublasHelper::getInstance().ltHandle();
  if (ltHandlePtr == nullptr) return false;
  auto ltHandle = reinterpret_cast<cublasLtHandle_t*>(ltHandlePtr);

  auto buildDesc = [&](LtMatmulDescriptors& launch, int8_t fastAccum) -> bool {
    cublasStatus_t status = cublasLtMatmulDescCreate(&launch.operation, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    const cublasOperation_t transposeW = CUBLAS_OP_T;
    const cublasOperation_t noTranspose = CUBLAS_OP_N;
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatmulDescSetAttribute(launch.operation, CUBLASLT_MATMUL_DESC_TRANSA, &transposeW,
                                              sizeof(transposeW));
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatmulDescSetAttribute(launch.operation, CUBLASLT_MATMUL_DESC_TRANSB, &noTranspose,
                                              sizeof(noTranspose));
    if (status == CUBLAS_STATUS_SUCCESS && fastAccum != 0)
      status = cublasLtMatmulDescSetAttribute(launch.operation, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fastAccum,
                                              sizeof(fastAccum));
    const int32_t scaleMode = static_cast<int32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F);
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatmulDescSetAttribute(launch.operation, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode,
                                              sizeof(scaleMode));
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatmulDescSetAttribute(launch.operation, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode,
                                              sizeof(scaleMode));
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatmulDescSetAttribute(launch.operation, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &wColScale,
                                              sizeof(wColScale));
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatmulDescSetAttribute(launch.operation, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &xRowScale,
                                              sizeof(xRowScale));
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatrixLayoutCreate(&launch.a, CUDA_R_8F_E4M3, depth, columns, depth);
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatrixLayoutCreate(&launch.b, CUDA_R_8F_E4M3, depth, rows, depth);
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatrixLayoutCreate(&launch.c, outputCudaType, columns, rows, columns);
    launch.status = status;
    launch.valid = (status == CUBLAS_STATUS_SUCCESS);
    return launch.valid;
  };

  LtMatmulDescriptors launch;
  LtMatmulAlgoCacheEntry entry;
  bool selected = false;
  // Prefer fastAccum=1 on sm_100+/Hopper FP8 Tensor Cores (up to 2x throughput vs FP32 accum),
  // falling back to fastAccum=0 if cuBLASLt lacks a fast-accum heuristic for the shape/dtype.
  constexpr int8_t kFastAccumOrder[2] = {1, 0};
  for (int i = 0; i < 2 && !selected; ++i) {
    const int8_t fastAccum = kFastAccumOrder[i];
    LtMatmulDescriptors candidate;
    if (!buildDesc(candidate, fastAccum)) {
      DSP_DIAG(BACKEND, "MmulHelper::ltMatmulFp8OuterVec descriptor failed: status=%d fastAccum=%d rows=%lld cols=%lld depth=%lld out=%d",
               static_cast<int>(candidate.status), static_cast<int>(fastAccum), static_cast<long long>(rows),
               static_cast<long long>(columns), static_cast<long long>(depth), static_cast<int>(outputCudaType));
      continue;
    }
    LtMatmulCacheKey key;
    key.deviceId = deviceId;
    key.M = static_cast<int>(rows);
    key.N = static_cast<int>(columns);
    key.K = static_cast<int>(depth);
    key.aType = CUDA_R_8F_E4M3;
    key.bType = CUDA_R_8F_E4M3;
    key.cType = outputCudaType;
    key.transA = CUBLAS_OP_T;
    key.transB = CUBLAS_OP_N;
    key.epilogue = CUBLASLT_EPILOGUE_DEFAULT;
    key.workspaceSizeHint = workspaceBytes;
    key.graphCaptureEnabled = 0;
    key.scaledOperands = fastAccum == 0 ? 3 : 4;  // distinct from scalar FP8 (1) and NVFP4 (2)
    key.deterministic = 1;
    key.ldc = 0;
    key.alphaMode = 0;

    selected = ltSelectAlgorithm(*ltHandle, key, candidate, workspaceBytes, kLtReductionSchemes, entry);
    if (!selected && kLtReductionSchemes != CUBLASLT_REDUCTION_SCHEME_MASK) {
      key.deterministic = 0;
      selected = ltSelectAlgorithm(*ltHandle, key, candidate, workspaceBytes, CUBLASLT_REDUCTION_SCHEME_MASK, entry);
    }
    if (selected) {
      launch.operation = candidate.operation; candidate.operation = nullptr;
      launch.a = candidate.a; candidate.a = nullptr;
      launch.b = candidate.b; candidate.b = nullptr;
      launch.c = candidate.c; candidate.c = nullptr;
      launch.status = candidate.status;
      launch.valid = true;
    }
  }
  if (!selected) {
    if (supportSlot >= 0 && rows >= 32 && (columns & 15) == 0 && (depth & 15) == 0 &&
        workspaceBytes >= (8ULL * 1024ULL * 1024ULL) &&
        sOuterVecSupport[supportSlot].load(std::memory_order_relaxed) == 0) {
      sOuterVecSupport[supportSlot].store(-1, std::memory_order_relaxed);
    }
    DSP_DIAG(BACKEND, "MmulHelper::ltMatmulFp8OuterVec no heuristic algo: rows=%lld cols=%lld depth=%lld out=%d",
             static_cast<long long>(rows), static_cast<long long>(columns), static_cast<long long>(depth),
             static_cast<int>(outputCudaType));
    return false;
  }
  if (supportSlot >= 0) {
    sOuterVecSupport[supportSlot].store(1, std::memory_order_relaxed);
  }
  if (entry.workspaceSize > workspaceBytes) {
    DSP_DIAG(BACKEND, "MmulHelper::ltMatmulFp8OuterVec algo workspace %zu > avail %zu", entry.workspaceSize,
             workspaceBytes);
    return false;
  }
  void* ws = (entry.workspaceSize > 0 && workspace != nullptr) ? workspace : nullptr;
  const size_t wsBytes = ws != nullptr ? workspaceBytes : 0;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const cublasStatus_t runStatus = cublasLtMatmul(
      *ltHandle, launch.operation, &alpha, wFp8, launch.a, xFp8, launch.b, &beta, z, launch.c, z, launch.c,
      &entry.algo, ws, wsBytes, *context->getCudaStream());
  if (runStatus != CUBLAS_STATUS_SUCCESS) {
    DSP_DIAG(BACKEND, "MmulHelper::ltMatmulFp8OuterVec launch failed: status=%d rows=%lld cols=%lld depth=%lld",
             static_cast<int>(runStatus), static_cast<long long>(rows), static_cast<long long>(columns),
             static_cast<long long>(depth));
    return false;
  }
  return true;
#else
  (void)context; (void)xFp8; (void)wFp8; (void)z; (void)xRowScale; (void)wColScale;
  (void)rows; (void)columns; (void)depth; (void)outputType; (void)workspace; (void)workspaceBytes;
  return false;
#endif
}

bool MmulHelper::ltMatmulFp8RawFp32(LaunchContext* context, const void* xFp8, const void* wFp8, float* zFp32,
                                    LongType rows, LongType columns, LongType depth,
                                    void* workspace, size_t workspaceBytes) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11080
  if (zluda::isZludaRuntimeAvailable() || xFp8 == nullptr || wFp8 == nullptr || zFp32 == nullptr) return false;
  const int deviceId = AffinityManager::currentDeviceId();
  if (ltDeviceSmMajor(deviceId) < 8) return false;
  auto ltHandlePtr = CublasHelper::getInstance().ltHandle();
  if (ltHandlePtr == nullptr) return false;
  auto ltHandle = reinterpret_cast<cublasLtHandle_t*>(ltHandlePtr);

  auto buildDesc = [&](LtMatmulDescriptors& launch, int8_t fastAccum) -> bool {
    cublasStatus_t status = cublasLtMatmulDescCreate(&launch.operation, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    const cublasOperation_t transposeW = CUBLAS_OP_T;
    const cublasOperation_t noTranspose = CUBLAS_OP_N;
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatmulDescSetAttribute(launch.operation, CUBLASLT_MATMUL_DESC_TRANSA, &transposeW,
                                              sizeof(transposeW));
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatmulDescSetAttribute(launch.operation, CUBLASLT_MATMUL_DESC_TRANSB, &noTranspose,
                                              sizeof(noTranspose));
    if (status == CUBLAS_STATUS_SUCCESS && fastAccum != 0)
      status = cublasLtMatmulDescSetAttribute(launch.operation, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fastAccum,
                                              sizeof(fastAccum));
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatrixLayoutCreate(&launch.a, CUDA_R_8F_E4M3, depth, columns, depth);
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatrixLayoutCreate(&launch.b, CUDA_R_8F_E4M3, depth, rows, depth);
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatrixLayoutCreate(&launch.c, CUDA_R_32F, columns, rows, columns);
    launch.status = status;
    launch.valid = (status == CUBLAS_STATUS_SUCCESS);
    return launch.valid;
  };

  LtMatmulDescriptors launch;
  LtMatmulAlgoCacheEntry entry;
  bool selected = false;
  // Prefer fastAccum=1 on sm_89+/Hopper/Blackwell FP8 Tensor Cores (up to 2x throughput vs FP32 accum),
  // falling back to fastAccum=0 if cuBLASLt lacks a fast-accum heuristic for the shape/dtype.
  constexpr int8_t kFastAccumOrder[2] = {1, 0};
  for (int i = 0; i < 2 && !selected; ++i) {
    const int8_t fastAccum = kFastAccumOrder[i];
    LtMatmulDescriptors candidate;
    if (!buildDesc(candidate, fastAccum)) continue;
    LtMatmulCacheKey key;
    key.deviceId = deviceId;
    key.M = static_cast<int>(rows);
    key.N = static_cast<int>(columns);
    key.K = static_cast<int>(depth);
    key.aType = CUDA_R_8F_E4M3;
    key.bType = CUDA_R_8F_E4M3;
    key.cType = CUDA_R_32F;
    key.transA = CUBLAS_OP_T;
    key.transB = CUBLAS_OP_N;
    key.epilogue = CUBLASLT_EPILOGUE_DEFAULT;
    key.workspaceSizeHint = workspaceBytes;
    key.graphCaptureEnabled = 0;
    key.scaledOperands = fastAccum == 0 ? 5 : 6;  // distinct from scalar/nvfp4/outervec keys
    key.deterministic = 1;
    key.ldc = 0;
    key.alphaMode = 0;

    selected = ltSelectAlgorithm(*ltHandle, key, candidate, workspaceBytes, kLtReductionSchemes, entry);
    if (!selected && kLtReductionSchemes != CUBLASLT_REDUCTION_SCHEME_MASK) {
      key.deterministic = 0;
      selected = ltSelectAlgorithm(*ltHandle, key, candidate, workspaceBytes, CUBLASLT_REDUCTION_SCHEME_MASK, entry);
    }
    if (selected) {
      launch.operation = candidate.operation; candidate.operation = nullptr;
      launch.a = candidate.a; candidate.a = nullptr;
      launch.b = candidate.b; candidate.b = nullptr;
      launch.c = candidate.c; candidate.c = nullptr;
      launch.status = candidate.status;
      launch.valid = true;
    }
  }
  if (!selected) return false;
  if (entry.workspaceSize > workspaceBytes) return false;
  void* ws = (entry.workspaceSize > 0 && workspace != nullptr) ? workspace : nullptr;
  const size_t wsBytes = ws != nullptr ? workspaceBytes : 0;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const cublasStatus_t runStatus = cublasLtMatmul(
      *ltHandle, launch.operation, &alpha, wFp8, launch.a, xFp8, launch.b, &beta, zFp32, launch.c, zFp32, launch.c,
      &entry.algo, ws, wsBytes, *context->getCudaStream());
  return runStatus == CUBLAS_STATUS_SUCCESS;
#else
  (void)context; (void)xFp8; (void)wFp8; (void)zFp32; (void)rows; (void)columns; (void)depth;
  (void)workspace; (void)workspaceBytes;
  return false;
#endif
}

static int ltMxfp8SupportSlot(int deviceId, DataType outputType) {
  int outSlot = -1;
  if (outputType == DataType::BFLOAT16) outSlot = 0;
  else if (outputType == DataType::HALF) outSlot = 1;
  else if (outputType == DataType::FLOAT32) outSlot = 2;
  if (deviceId < 0 || deviceId >= 64 || outSlot < 0) return -1;
  return deviceId * 4 + outSlot;
}

static std::atomic<int8_t>& ltMxfp8SupportFlag(int slot) {
  static std::atomic<int8_t> sMxfp8Support[64 * 4]{};
  return sMxfp8Support[slot];
}

bool MmulHelper::ltMatmulMxfp8KnownUnsupported(int deviceId, DataType outputType) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  if (zluda::isZludaRuntimeAvailable() || ltDeviceSmMajor(deviceId) < 10) return true;
  const int slot = ltMxfp8SupportSlot(deviceId, outputType);
  if (slot < 0) return true;
  return ltMxfp8SupportFlag(slot).load(std::memory_order_relaxed) < 0;
#else
  (void)deviceId; (void)outputType;
  return true;
#endif
}

bool MmulHelper::ltMatmulMxfp8(LaunchContext* context, const void* xFp8, const void* wFp8, void* z,
                               const void* xScaleSwizzled, const void* wScaleSwizzled,
                               LongType rows, LongType columns, LongType depth,
                               DataType outputType, void* workspace, size_t workspaceBytes) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  if (zluda::isZludaRuntimeAvailable() || xFp8 == nullptr || wFp8 == nullptr || z == nullptr ||
      xScaleSwizzled == nullptr || wScaleSwizzled == nullptr) return false;
  const int deviceId = AffinityManager::currentDeviceId();
  if (ltDeviceSmMajor(deviceId) < 10) return false;
  cudaDataType outputCudaType;
  if (!sdToCudaDataType(outputType, outputCudaType)) return false;
  const int supportSlot = ltMxfp8SupportSlot(deviceId, outputType);
  if (supportSlot >= 0 && ltMxfp8SupportFlag(supportSlot).load(std::memory_order_relaxed) < 0) {
    return false;
  }
  auto ltHandlePtr = CublasHelper::getInstance().ltHandle();
  if (ltHandlePtr == nullptr) return false;
  auto ltHandle = reinterpret_cast<cublasLtHandle_t*>(ltHandlePtr);

  // Reuse a thread-local MXFP8 MatmulDesc (static attributes set once; only per-call
  // A/B scale pointers updated) and bounded thread-local MatrixLayouts to eliminate 12
  // cuBLASLt create/set/destroy API calls per prefill GEMM (~10K calls/turn on Gemma-4).
  static thread_local cublasLtMatmulDesc_t tl_mxfp8OpDesc = nullptr;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (tl_mxfp8OpDesc == nullptr) {
    cublasLtMatmulDesc_t desc = nullptr;
    status = cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    const cublasOperation_t transposeW = CUBLAS_OP_T;
    const cublasOperation_t noTranspose = CUBLAS_OP_N;
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &transposeW, sizeof(transposeW));
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &noTranspose, sizeof(noTranspose));
    const int32_t scaleMode = static_cast<int32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    if (status == CUBLAS_STATUS_SUCCESS) {
      tl_mxfp8OpDesc = desc;
    } else if (desc != nullptr) {
      cublasLtMatmulDescDestroy(desc);
    }
  }

  LtMatmulDescriptors launch;
  launch.operation = tl_mxfp8OpDesc;
  launch.ownsOperation = false;
  if (status == CUBLAS_STATUS_SUCCESS)
    status = cublasLtMatmulDescSetAttribute(launch.operation, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &wScaleSwizzled,
                                            sizeof(wScaleSwizzled));
  if (status == CUBLAS_STATUS_SUCCESS)
    status = cublasLtMatmulDescSetAttribute(launch.operation, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &xScaleSwizzled,
                                            sizeof(xScaleSwizzled));
  if (status == CUBLAS_STATUS_SUCCESS)
    status = getOrCreateLtMatrixLayout(CUDA_R_8F_E4M3, depth, columns, depth, launch.a, launch.ownsA);
  if (status == CUBLAS_STATUS_SUCCESS)
    status = getOrCreateLtMatrixLayout(CUDA_R_8F_E4M3, depth, rows, depth, launch.b, launch.ownsB);
  if (status == CUBLAS_STATUS_SUCCESS)
    status = getOrCreateLtMatrixLayout(outputCudaType, columns, rows, columns, launch.c, launch.ownsC);
  launch.status = status;
  launch.valid = (status == CUBLAS_STATUS_SUCCESS);
  if (!launch.valid) {
    if (supportSlot >= 0 && status == CUBLAS_STATUS_NOT_SUPPORTED &&
        ltMxfp8SupportFlag(supportSlot).load(std::memory_order_relaxed) == 0) {
      ltMxfp8SupportFlag(supportSlot).store(-1, std::memory_order_relaxed);
    }
    DSP_DIAG(BACKEND, "MmulHelper::ltMatmulMxfp8 descriptor failed: status=%d rows=%lld cols=%lld depth=%lld out=%d",
             static_cast<int>(status), static_cast<long long>(rows), static_cast<long long>(columns),
             static_cast<long long>(depth), static_cast<int>(outputCudaType));
    return false;
  }

  LtMatmulCacheKey key;
  key.deviceId = deviceId;
  key.M = static_cast<int>(rows);
  key.N = static_cast<int>(columns);
  key.K = static_cast<int>(depth);
  key.aType = CUDA_R_8F_E4M3;
  key.bType = CUDA_R_8F_E4M3;
  key.cType = outputCudaType;
  key.transA = CUBLAS_OP_T;
  key.transB = CUBLAS_OP_N;
  key.epilogue = CUBLASLT_EPILOGUE_DEFAULT;
  key.workspaceSizeHint = workspaceBytes;
  key.graphCaptureEnabled = 0;
  key.scaledOperands = 7;  // distinct from scalar/nvfp4/outervec/rawfp32 keys
  key.deterministic = 1;
  key.ldc = 0;
  key.alphaMode = 0;

  LtMatmulAlgoCacheEntry entry;
  bool selected = ltSelectAlgorithm(*ltHandle, key, launch, workspaceBytes, kLtReductionSchemes, entry);
  if (!selected && kLtReductionSchemes != CUBLASLT_REDUCTION_SCHEME_MASK) {
    key.deterministic = 0;
    selected = ltSelectAlgorithm(*ltHandle, key, launch, workspaceBytes, CUBLASLT_REDUCTION_SCHEME_MASK, entry);
  }
  if (!selected) {
    if (supportSlot >= 0 && rows >= 32 && (columns & 15) == 0 && (depth & 31) == 0 &&
        workspaceBytes >= (8ULL * 1024ULL * 1024ULL) &&
        ltMxfp8SupportFlag(supportSlot).load(std::memory_order_relaxed) == 0) {
      ltMxfp8SupportFlag(supportSlot).store(-1, std::memory_order_relaxed);
    }
    DSP_DIAG(BACKEND, "MmulHelper::ltMatmulMxfp8 no heuristic algo: rows=%lld cols=%lld depth=%lld out=%d",
             static_cast<long long>(rows), static_cast<long long>(columns), static_cast<long long>(depth),
             static_cast<int>(outputCudaType));
    return false;
  }
  if (supportSlot >= 0) {
    ltMxfp8SupportFlag(supportSlot).store(1, std::memory_order_relaxed);
  }
  if (entry.workspaceSize > workspaceBytes) return false;
  void* ws = (entry.workspaceSize > 0 && workspace != nullptr) ? workspace : nullptr;
  const size_t wsBytes = ws != nullptr ? workspaceBytes : 0;
  static const float kAlphaOne = 1.0f;
  static const float kBetaZero = 0.0f;
  const cublasStatus_t runStatus = cublasLtMatmul(
      *ltHandle, launch.operation, &kAlphaOne, wFp8, launch.a, xFp8, launch.b, &kBetaZero, z, launch.c, z, launch.c,
      &entry.algo, ws, wsBytes, *context->getCudaStream());
  if (runStatus != CUBLAS_STATUS_SUCCESS) {
    DSP_DIAG(BACKEND, "MmulHelper::ltMatmulMxfp8 launch failed: status=%d rows=%lld cols=%lld depth=%lld",
             static_cast<int>(runStatus), static_cast<long long>(rows), static_cast<long long>(columns),
             static_cast<long long>(depth));
    return false;
  }
  return true;
#else
  (void)context; (void)xFp8; (void)wFp8; (void)z; (void)xScaleSwizzled; (void)wScaleSwizzled;
  (void)rows; (void)columns; (void)depth; (void)outputType; (void)workspace; (void)workspaceBytes;
  return false;
#endif
}

//////////////////////////////////////////////////////////////////////////////
// MXK x KxN = MxN              -> actual sequence of axes doesn't matter
template <typename T1, typename T2, typename T3>
static SD_KERNEL void usualCudaGemm(const void* vA, const LongType* aShapeInfo, const void* vB,
                                   const LongType* bShapeInfo, void* vC, const LongType* cShapeInfo,
                                   const int aMaxis, const int aKaxis, const int bKaxis, const int bNaxis,
                                   const int cMaxis, const int cNaxis, const double alpha, const double beta) {
 // The sums run in AggregateType<T3>'s wrapping twin (WrappingArithmeticOf): an integer product wraps
 // modulo the accumulator's width, never overflows a signed type.
 using AggT = typename simdOps::AggregateType<T3>::type;
 using AccT = WrappingArithmeticOf<AggT>;
 // Cache shape information in shared memory
 __shared__ LongType K;
 __shared__ LongType cLen;
 __shared__ LongType totalThreads;
 __shared__ bool betaPresent;
 __shared__ AccT alphaZ;
 __shared__ AccT betaZ;
 __shared__ const LongType* aShape;
 __shared__ const LongType* bShape;
 __shared__ const LongType* cShape;
 __shared__ const LongType* aStride;
 __shared__ const LongType* bStride;
 __shared__ const LongType* cStride;
 __shared__ LongType aRank;
 __shared__ LongType bRank;
 __shared__ LongType cRank;
 __shared__ LongType* coords;

 if (threadIdx.x == 0) {
   extern __shared__ unsigned char shmem[];
   coords = reinterpret_cast<LongType*>(shmem);

   // Cache all shape information at start
   aRank = shape::rank(aShapeInfo);
   bRank = shape::rank(bShapeInfo);
   cRank = shape::rank(cShapeInfo);

   aShape = shape::shapeOf(aShapeInfo);
   bShape = shape::shapeOf(bShapeInfo);
   cShape = shape::shapeOf(cShapeInfo);

   aStride = shape::stride(aShapeInfo);
   bStride = shape::stride(bShapeInfo);
   cStride = shape::stride(cShapeInfo);

   cLen = shape::length(cShapeInfo);
   K = aShape[aKaxis];
   betaPresent = beta != 0;
   totalThreads = static_cast<LongType>(gridDim.x) * blockDim.x;
   alphaZ = wrappingScalar<AggT>(alpha);
   betaZ = wrappingScalar<AggT>(beta);
 }
 __syncthreads();

 const T1* A = reinterpret_cast<const T1*>(vA);
 const T2* B = reinterpret_cast<const T2*>(vB);
 T3* C = reinterpret_cast<T3*>(vC);

 auto aCoords = coords + threadIdx.x * 6;  // 6 = (aRank + bRank + cRank)
 auto bCoords = aCoords + 2;
 auto cCoords = bCoords + 2;

 const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

 for (LongType i = tid; i < cLen; i += totalThreads) {
   // evaluate C coordinates
   INDEX2COORDS(i, cRank, cShape, cCoords);

   // evaluate A coordinates
   aCoords[aMaxis] = cCoords[cMaxis];
   aCoords[aKaxis] = 0;

   // evaluate B coordinates
   bCoords[bKaxis] = 0;
   bCoords[bNaxis] = cCoords[cNaxis];

   LongType aOffset, bOffset, cOffset;
   COORDS2INDEX(aRank, aStride, aCoords, aOffset);
   COORDS2INDEX(bRank, bStride, bCoords, bOffset);

   // Zero-initialized accumulator (matches BLAS/CUTLASS/cuBLAS and the SERIAL_FMA template):
   // seeding with the first product instead made an all-negative-zero K produce -0 here while
   // other paths produced +0 for the same inputs, and made K == 0 read A/B out of bounds. The
   // read/accumulate order for k >= 0 is unchanged.
   AccT val = static_cast<AccT>(0);
   for (LongType j = 0; j < K; ++j) {
     val = val + static_cast<AccT>(A[aOffset]) * static_cast<AccT>(B[bOffset]);
     aOffset += aStride[aKaxis];
     bOffset += bStride[bKaxis];
   }

   COORDS2INDEX(cRank, cStride, cCoords, cOffset);

   if (betaPresent)
     C[cOffset] = alphaZ * val + betaZ * static_cast<AccT>(C[cOffset]);
   else
     C[cOffset] = alphaZ * val;
 }
}

////////////////////////////////////////////////////////////////////////
template <typename T1, typename T2, typename T3>
SD_HOST static void usualGemm(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                             cudaStream_t* stream, const void* vA, const LongType* aShapeInfo, const void* vB,
                             const LongType* bShapeInfo, void* vC, const LongType* cShapeInfo,
                             const int aMaxis, const int aKaxis, const int bKaxis, const int bNaxis, const int cMaxis,
                             const int cNaxis, const double alpha, const double beta) {
 usualCudaGemm<T1, T2, T3><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(
     vA, aShapeInfo, vB, bShapeInfo, vC, cShapeInfo, aMaxis, aKaxis, bKaxis, bNaxis, cMaxis, cNaxis, alpha, beta);
 DebugHelper::checkGlobalErrorCode("MMUL cuda gemv case failed(...) failed");
}

////////////////////////////////////////////////////////////////////////
// MXN x N = M  -> actual sequence of {M,N} axes doesn't matter
template <typename T1, typename T2, typename T3>
static SD_KERNEL void usualCudaGemv(const void* vA, const LongType* aShapeInfo, const void* vX,
                                   const LongType* xShapeInfo, void* vY, const LongType* yShapeInfo,
                                   const int incx, const int incy, const int aMaxis, const double alpha,
                                   const double beta) {

 // The sums run in AggregateType<T3>'s wrapping twin (WrappingArithmeticOf), as in usualCudaGemm.
 using AggT = typename simdOps::AggregateType<T3>::type;
 using AccT = WrappingArithmeticOf<AggT>;
 // Cache shape information in shared memory
 __shared__ LongType M;
 __shared__ LongType N;
 __shared__ bool betaPresent;
 __shared__ LongType totalThreads;
 __shared__ LongType aNstride;
 __shared__ LongType aMstride;
 __shared__ AccT alphaZ;
 __shared__ AccT betaZ;
 __shared__ const LongType* aShape;
 __shared__ const LongType* aStride;
 __shared__ LongType aRank;

 if (threadIdx.x == 0) {
   N = shape::length(xShapeInfo);
   M = shape::length(yShapeInfo);
   aRank = shape::rank(aShapeInfo);

   aShape = shape::shapeOf(aShapeInfo);
   aStride = shape::stride(aShapeInfo);

   aMstride = aStride[aMaxis];
   aNstride = aStride[aMaxis == 0 ? 1 : 0];

   totalThreads = static_cast<LongType>(gridDim.x) * blockDim.x;
   betaPresent = beta != 0;
   alphaZ = wrappingScalar<AggT>(alpha);
   betaZ = wrappingScalar<AggT>(beta);
 }
 __syncthreads();

 const T1* A = reinterpret_cast<const T1*>(vA);
 const T2* X = reinterpret_cast<const T2*>(vX);
 T3* Y = reinterpret_cast<T3*>(vY);

 const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

 for (LongType i = tid; i < M; i += totalThreads) {
   // evaluate offsets
   auto aOffset = i * aMstride;
   auto xOffset = 0;

   // Zero-initialized accumulator: see usualCudaGemm above for why first-product seeding is
   // wrong (sign-of-zero divergence plus an N == 0 OOB read).
   AccT val = static_cast<AccT>(0);
   for (LongType j = 0; j < N; ++j) {
     val = val + static_cast<AccT>(A[aOffset]) * static_cast<AccT>(X[xOffset]);
     aOffset += aNstride;
     xOffset += incx;
   }

   auto yOffset = i * incy;

   if (betaPresent)
     Y[yOffset] = alphaZ * val + betaZ * static_cast<AccT>(Y[yOffset]);
   else
     Y[yOffset] = alphaZ * val;
 }
}

////////////////////////////////////////////////////////////////////////
template <typename T1, typename T2, typename T3>
SD_HOST static void usualGemv(const int blocksPerGrid, const int threadsPerBlock, cudaStream_t* stream, const void* vA,
                             const LongType* aShapeInfo, const void* vX, const LongType* xShapeInfo, void* vY,
                             const LongType* yShapeInfo, const int incx, const int incy, const int aMaxis,
                             const double alpha, const double beta) {
 usualCudaGemv<T1, T2, T3><<<blocksPerGrid, threadsPerBlock, 512, *stream>>>(
     vA, aShapeInfo, vX, xShapeInfo, vY, yShapeInfo, incx, incy, aMaxis, alpha, beta);
 DebugHelper::checkGlobalErrorCode("MMUL cuda gemv case failed(...) failed");
}

//////////////////////////////////////////////////////////////////////////////
template <typename T1, typename T2, typename T3>
static SD_KERNEL void usualCudaDot(const LongType length, const double alpha, const void* vX,
                                  const LongType incx, const void* vY, const LongType incy, const double beta,
                                  void* vZ) {
 // Widen low-precision storage only; integer and double contracts stay unchanged. The sums and the shared
 // partials run in the accumulator's wrapping twin (WrappingArithmeticOf), as in usualCudaGemm.
 using AggT = typename simdOps::AggregateType<T3>::type;
 using AccT = WrappingArithmeticOf<AggT>;
 extern __shared__ unsigned char shmem[];
 AccT* partials = reinterpret_cast<AccT*>(shmem);

 const T1* X = reinterpret_cast<const T1*>(vX);
 const T2* Y = reinterpret_cast<const T2*>(vY);
 T3* Z = reinterpret_cast<T3*>(vZ);

 // The launch is a single block, so its threads cover every product and one shared-memory
 // reduction adds them all.
 AccT sum = static_cast<AccT>(0);
 for (LongType i = threadIdx.x; i < length; i += blockDim.x)
   sum = sum + static_cast<AccT>(X[i * incx]) * static_cast<AccT>(Y[i * incy]);
 partials[threadIdx.x] = sum;
 __syncthreads();

 // Halving tree; the upper half of an odd count folds into the lower half.
 for (unsigned int active = blockDim.x; active > 1;) {
   const unsigned int half = (active + 1) / 2;
   if (threadIdx.x < active - half) partials[threadIdx.x] = partials[threadIdx.x] + partials[threadIdx.x + half];
   __syncthreads();
   active = half;
 }

 if (threadIdx.x == 0) {
   const AccT result = wrappingScalar<AggT>(alpha) * partials[0];
   if (beta != 0.0)
     *Z = static_cast<T3>(result + wrappingScalar<AggT>(beta) * static_cast<AccT>(*Z));
   else
     *Z = static_cast<T3>(result);
 }
}

////////////////////////////////////////////////////////////////////////
template <typename T1, typename T2, typename T3>
SD_HOST static void usualDot(const dim3& launchDims, cudaStream_t* stream,
                            const LongType length, const double alpha, const void* vX, const LongType incx,
                            const void* vY, const LongType incy, const double beta, void* vZ) {
 using AccT = WrappingArithmeticOf<typename simdOps::AggregateType<T3>::type>;
 // One block reduces the whole vector; its shared memory holds one partial sum per thread.
 usualCudaDot<T1, T2, T3><<<1, launchDims.y, launchDims.y * sizeof(AccT), *stream>>>(
     length, alpha, vX, incx, vY, incy, beta, vZ);
 DebugHelper::checkGlobalErrorCode("concat dot failed(...) failed");
}

////////////////////////////////////////////////////////////////////////
// [bS,M,K] x [bS,K,N] = [bS,M,N]
// [bS,M,K] x    [K,N] = [bS,M,N]
//    [M,K] x [bS,K,N] = [bS,M,N]
// bS could stand for several axes
template <typename T1, typename T2, typename T3>
static SD_KERNEL void batchedCudaGemm(const void* vA, const LongType* aShapeInfo, const void* vB,
                                     const LongType* bShapeInfo, void* vC, const LongType* cShapeInfo,
                                     const LongType* aBatchDims, const LongType* bBatchDims,
                                     const LongType* cBatchDims, const LongType aMaxis, const LongType aKaxis,
                                     const LongType bKaxis, const LongType bNaxis, const LongType cMaxis,
                                     const LongType cNaxis, const double alpha, const double beta) {

 // The sums run in AggregateType<T3>'s wrapping twin (WrappingArithmeticOf), as in usualCudaGemm.
 using AggT = typename simdOps::AggregateType<T3>::type;
 using AccT = WrappingArithmeticOf<AggT>;
 // Cache shape information in shared memory
 __shared__ struct {
   bool betaPresent;
   LongType aRank, bRank, cRank, K;
   LongType cLen, totalThreads;
   AccT alphaZ, betaZ;
   const LongType* aShape;
   const LongType* bShape;
   const LongType* cShape;
   const LongType* aStride;
   const LongType* bStride;
   const LongType* cStride;
   LongType* coords;
 } shared;

 if (threadIdx.x == 0) {
   extern __shared__ unsigned char shmem[];
   shared.coords = reinterpret_cast<LongType*>(shmem);
   shared.cLen = shape::length(cShapeInfo);

   shared.aRank = shape::rank(aShapeInfo);
   shared.bRank = shape::rank(bShapeInfo);
   shared.cRank = shape::rank(cShapeInfo);

   shared.aShape = shape::shapeOf(aShapeInfo);
   shared.bShape = shape::shapeOf(bShapeInfo);
   shared.cShape = shape::shapeOf(cShapeInfo);

   shared.aStride = shape::stride(aShapeInfo);
   shared.bStride = shape::stride(bShapeInfo);
   shared.cStride = shape::stride(cShapeInfo);

   shared.K = shared.aShape[aKaxis];
   shared.betaPresent = beta != 0;
   shared.totalThreads = static_cast<LongType>(gridDim.x) * blockDim.x;
   shared.alphaZ = wrappingScalar<AggT>(alpha);
   shared.betaZ = wrappingScalar<AggT>(beta);
 }
 __syncthreads();

 const T1* A = reinterpret_cast<const T1*>(vA);
 const T2* B = reinterpret_cast<const T2*>(vB);
 T3* C = reinterpret_cast<T3*>(vC);

 auto aCoords = shared.coords + threadIdx.x * (shared.aRank + shared.bRank + shared.cRank);
 auto bCoords = aCoords + shared.aRank;
 auto cCoords = bCoords + shared.bRank;

 const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

 for (LongType i = tid; i < shared.cLen; i += shared.totalThreads) {
   // evaluate C coordinates
   INDEX2COORDS(i, shared.cRank, shared.cShape, cCoords);

   // Copy batch coordinates directly from C to A and B.
   // Batch dimensions have matching shapes (validated in mmulNxN).
   // The old code computed a "batch index" using C's strides, then decomposed
   // it using A/B's shapes. That is wrong because stride-based offset != linear index
   // for non-contiguous arrays or when batch strides differ from shape products.
   if (aBatchDims != nullptr) {
     for (int d = 0; d < shared.aRank - 2; ++d) {
       aCoords[d] = cCoords[d];
     }
   }
   aCoords[aMaxis] = cCoords[cMaxis];
   aCoords[aKaxis] = 0;

   if (bBatchDims != nullptr) {
     for (int d = 0; d < shared.bRank - 2; ++d) {
       bCoords[d] = cCoords[d];
     }
   }
   bCoords[bKaxis] = 0;
   bCoords[bNaxis] = cCoords[cNaxis];

   LongType aOffset, bOffset, cOffset;
   COORDS2INDEX(shared.aRank, shared.aStride, aCoords, aOffset);
   COORDS2INDEX(shared.bRank, shared.bStride, bCoords, bOffset);

   // Zero-initialized accumulator: see usualCudaGemm above for why first-product seeding is
   // wrong (sign-of-zero divergence plus a K == 0 OOB read).
   AccT val = static_cast<AccT>(0);
   for (LongType j = 0; j < shared.K; ++j) {
     val = val + static_cast<AccT>(A[aOffset]) * static_cast<AccT>(B[bOffset]);
     aOffset += shared.aStride[aKaxis];
     bOffset += shared.bStride[bKaxis];
   }

   COORDS2INDEX(shared.cRank, shared.cStride, cCoords, cOffset);

   if (shared.betaPresent)
     C[cOffset] = shared.alphaZ * val + shared.betaZ * static_cast<AccT>(C[cOffset]);
   else
     C[cOffset] = shared.alphaZ * val;
 }
}

////////////////////////////////////////////////////////////////////////
template <typename T1, typename T2, typename T3>
SD_HOST static void batchedGemm(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                               cudaStream_t* stream, const void* vA, const LongType* aShapeInfo, const void* vB,
                               const LongType* bShapeInfo, void* vC, const LongType* cShapeInfo,
                               const LongType* aBatchDims, const LongType* bBatchDims, const LongType* cBatchDims,
                               const LongType aMaxis, const LongType aKaxis, const LongType bKaxis,
                               const LongType bNaxis, const LongType cMaxis, const LongType cNaxis, const double alpha,
                               const double beta) {
 batchedCudaGemm<T1, T2, T3><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(
     vA, aShapeInfo, vB, bShapeInfo, vC, cShapeInfo, aBatchDims, bBatchDims, cBatchDims, aMaxis, aKaxis, bKaxis,
     bNaxis, cMaxis, cNaxis, alpha, beta);
 DebugHelper::checkGlobalErrorCode("batch gemm failed(...) failed");
}

// Use the persistent cast cache while DSP owns graph/replay state or the cuBLAS workspace.
// Warmup fills the cache, capture records stable cache buffer addresses, and replay reuses
// the same buffers after resetCastCacheIndices(). Composite-replay gap matmuls are covered by
// tl_dspReplayActive (DspReplayGuard spans the whole gap block).
static bool matmulUsesCastCache() {
 return tl_graphExecutionActive || tl_dspReplayActive || tl_cublasWorkspacePtr != nullptr;
}

// source in computeType: source itself, a persistent cache buffer, or a new array that the
// caller owns through owned. A cast of C carries C's values, so beta keeps its meaning.
static NDArray* castForMixedGemm(CastCacheSide& side, NDArray* source, DataType computeType,
                                 std::vector<NDArray*>& owned) {
 if (source->dataType() == computeType) return source;
 if (matmulUsesCastCache()) return castWithPersistentCache(side, source, computeType);
 owned.push_back(source->cast(computeType));
 return owned.back();
}

//////////////////////////////////////////////////////////////////////////////
// Mixed GEMV (ops::helpers::MixedGemvLayout): both kernels load W, x and y in their storage
// types and sum in the accumulator type, so no operand is copied.

// The products a thread loads before it adds them, in its summation order: enough loads in
// flight that a decode-size GEMV (a few hundred to a few thousand rows) keeps memory busy.
static constexpr int mixedGemvStagedLoads = 8;

template <typename AccT, typename Y>
static SD_DEVICE SD_INLINE void storeMixedGemvRow(Y* output, AccT sum, double alpha, double beta) {
 AccT result = static_cast<AccT>(alpha) * sum;
 if (beta != 0.0) result += static_cast<AccT>(beta) * static_cast<AccT>(*output);
 *output = static_cast<Y>(result);
}

// Depth-major W: one warp per row. The lanes stride over the row's depth, so a warp loads 32
// adjacent weights, and the warp adds the lanes' sums.
template <typename W, typename X, typename Y>
static SD_KERNEL void mixedGemvRowKernel(const W* w, const X* x, Y* y, ops::helpers::MixedGemvLayout layout,
                                        double alpha, double beta) {
 using AccT = ops::helpers::ProductAccumulator<W, X, Y>;
 const int lane = threadIdx.x % sd::device::WARP_SIZE;
 const LongType warpsPerBlock = blockDim.x / sd::device::WARP_SIZE;
 // A row belongs to a whole warp, so all 32 lanes reach the shuffles of warpReduceSum.
 for (LongType row = blockIdx.x * warpsPerBlock + threadIdx.x / sd::device::WARP_SIZE; row < layout.rows;
      row += static_cast<LongType>(gridDim.x) * warpsPerBlock) {
   const W* weights = w + row * layout.rowStride;
   AccT sum = static_cast<AccT>(0);
   for (LongType first = lane; first < layout.depth; first += sd::device::WARP_SIZE * mixedGemvStagedLoads) {
     AccT products[mixedGemvStagedLoads];
#pragma unroll
     for (int j = 0; j < mixedGemvStagedLoads; j++) {
       const LongType k = first + j * sd::device::WARP_SIZE;
       products[j] = k < layout.depth
                         ? static_cast<AccT>(weights[k * layout.depthStride]) * static_cast<AccT>(x[k * layout.xStride])
                         : static_cast<AccT>(0);
     }
#pragma unroll
     for (int j = 0; j < mixedGemvStagedLoads; j++) sum += products[j];
   }
   sum = sd::device::warpReduceSum(sum);
   if (lane == 0) storeMixedGemvRow(y + row * layout.yStride, sum, alpha, beta);
 }
}

// Row-major W: lane i of each warp takes row 32 * tile + i, so a warp loads 32 adjacent weights,
// and the block's warps (threadIdx.y) split the depth. Thread row y == 0 adds the warps' sums in
// order.
template <typename W, typename X, typename Y>
static SD_KERNEL void mixedGemvColumnKernel(const W* w, const X* x, Y* y, ops::helpers::MixedGemvLayout layout,
                                           double alpha, double beta) {
 using AccT = ops::helpers::ProductAccumulator<W, X, Y>;
 extern __shared__ double mixedGemvShared[];
 AccT* partials = reinterpret_cast<AccT*>(mixedGemvShared);
 const LongType tiles = (layout.rows + sd::device::WARP_SIZE - 1) / sd::device::WARP_SIZE;
 // A tile belongs to the whole block, so every thread reaches both barriers.
 for (LongType tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
   const LongType row = tile * sd::device::WARP_SIZE + threadIdx.x;
   AccT sum = static_cast<AccT>(0);
   if (row < layout.rows) {
     const W* weights = w + row * layout.rowStride;
     const LongType step = blockDim.y;
     for (LongType first = threadIdx.y; first < layout.depth; first += step * mixedGemvStagedLoads) {
       AccT products[mixedGemvStagedLoads];
#pragma unroll
       for (int j = 0; j < mixedGemvStagedLoads; j++) {
         const LongType k = first + j * step;
         products[j] = k < layout.depth
                           ? static_cast<AccT>(weights[k * layout.depthStride]) * static_cast<AccT>(x[k * layout.xStride])
                           : static_cast<AccT>(0);
       }
#pragma unroll
       for (int j = 0; j < mixedGemvStagedLoads; j++) sum += products[j];
     }
   }
   partials[threadIdx.y * sd::device::WARP_SIZE + threadIdx.x] = sum;
   __syncthreads();
   if (threadIdx.y == 0 && row < layout.rows) {
     AccT total = static_cast<AccT>(0);
     for (unsigned int part = 0; part < blockDim.y; ++part) total += partials[part * sd::device::WARP_SIZE + threadIdx.x];
     storeMixedGemvRow(y + row * layout.yStride, total, alpha, beta);
   }
   __syncthreads();
 }
}

template <typename W>
struct MixedGemvVec2Loader {
  static constexpr bool supported = false;
  static SD_DEVICE SD_INLINE float2 unpack(uint32_t) { return make_float2(0.0f, 0.0f); }
};

template <>
struct MixedGemvVec2Loader<float16> {
  static constexpr bool supported = true;
  static SD_DEVICE SD_INLINE float2 unpack(uint32_t raw) {
    const __half2 h2 = *reinterpret_cast<const __half2*>(&raw);
    return __half22float2(h2);
  }
};

template <>
struct MixedGemvVec2Loader<bfloat16> {
  static constexpr bool supported = true;
  static SD_DEVICE SD_INLINE float2 unpack(uint32_t raw) {
    return make_float2(__uint_as_float((raw & 0xFFFFu) << 16), __uint_as_float(raw & 0xFFFF0000u));
  }
};

static SD_DEVICE SD_INLINE float mixedGemvLoadSplitPartial(const float* p) {
#if defined(__CUDA_ARCH__)
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
#else
  return *p;
#endif
}
static SD_DEVICE SD_INLINE double mixedGemvLoadSplitPartial(const double* p) {
#if defined(__CUDA_ARCH__)
  double v;
  asm volatile("ld.global.cg.f64 %0, [%1];" : "=d"(v) : "l"(p));
  return v;
#else
  return *p;
#endif
}
template <typename AccT>
static SD_DEVICE SD_INLINE AccT mixedGemvLoadSplitPartial(const AccT* p) {
  return *reinterpret_cast<const volatile AccT*>(p);
}

// Release/acquire grid-ticket arrival for single-kernel deterministic Split-K:
// caller must __syncthreads() after writing its splitOut slice before invoking.
static SD_DEVICE SD_INLINE bool mixedGemvArriveSplitTicket(unsigned int* __restrict__ tickets,
                                                           unsigned int tile, int splitK,
                                                           int& sharedLastArrival) {
  if (threadIdx.x == 0 && threadIdx.y == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned int ticket;
    asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(ticket)
                 : "l"(tickets + tile)
                 : "memory");
    sharedLastArrival = (ticket == static_cast<unsigned int>(splitK - 1)) ? 1 : 0;
    if (sharedLastArrival) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      tickets[tile] = 0u;
    }
#else
    __threadfence();
    const unsigned int ticket = atomicAdd(tickets + tile, 1u);
    sharedLastArrival = (ticket == static_cast<unsigned int>(splitK - 1)) ? 1 : 0;
    if (sharedLastArrival) {
      tickets[tile] = 0u;
    }
#endif
  }
  __syncthreads();
  return sharedLastArrival != 0;
}

template <typename X>
static SD_DEVICE SD_INLINE float mixedGemvLoadX(const X* __restrict__ ptr) {
  if constexpr (std::is_same<X, float>::value || std::is_same<X, double>::value) {
    return static_cast<float>(__ldg(ptr));
  } else if constexpr (std::is_same<X, float16>::value) {
    const unsigned short bits = __ldg(reinterpret_cast<const unsigned short*>(ptr));
    return __half2float(*reinterpret_cast<const __half*>(&bits));
  } else if constexpr (std::is_same<X, bfloat16>::value) {
    const unsigned short bits = __ldg(reinterpret_cast<const unsigned short*>(ptr));
    return __uint_as_float(static_cast<unsigned int>(bits) << 16);
  } else {
    return static_cast<float>(*ptr);
  }
}

template <typename Y>
static SD_DEVICE SD_INLINE void storeMixedGemvRow2(Y* __restrict__ output, LongType yStride,
                                                   float v0, float v1, double alpha, double beta) {
  if (beta == 0.0 && yStride == 1) {
    const float a = static_cast<float>(alpha);
    const float r0 = a * v0;
    const float r1 = a * v1;
    if constexpr (std::is_same<Y, float>::value) {
      if ((reinterpret_cast<uintptr_t>(output) & 7u) == 0u) {
        *reinterpret_cast<float2*>(output) = make_float2(r0, r1);
        return;
      }
    } else if constexpr (std::is_same<Y, float16>::value) {
      if ((reinterpret_cast<uintptr_t>(output) & 3u) == 0u) {
        const __half2 h01 = __floats2half2_rn(r0, r1);
        *reinterpret_cast<uint32_t*>(output) = *reinterpret_cast<const uint32_t*>(&h01);
        return;
      }
    }
  }
  storeMixedGemvRow(output, v0, alpha, beta);
  storeMixedGemvRow(output + yStride, v1, alpha, beta);
}

template <typename Y>
static SD_DEVICE SD_INLINE void storeMixedGemvRow4(Y* __restrict__ output, LongType yStride,
                                                   float v0, float v1, float v2, float v3,
                                                   double alpha, double beta) {
  if (beta == 0.0 && yStride == 1) {
    const float a = static_cast<float>(alpha);
    const float r0 = a * v0;
    const float r1 = a * v1;
    const float r2 = a * v2;
    const float r3 = a * v3;
    if constexpr (std::is_same<Y, float>::value) {
      if ((reinterpret_cast<uintptr_t>(output) & 15u) == 0u) {
        *reinterpret_cast<float4*>(output) = make_float4(r0, r1, r2, r3);
        return;
      }
    } else if constexpr (std::is_same<Y, float16>::value) {
      if ((reinterpret_cast<uintptr_t>(output) & 7u) == 0u) {
        const __half2 h01 = __floats2half2_rn(r0, r1);
        const __half2 h23 = __floats2half2_rn(r2, r3);
        uint2 pack;
        pack.x = *reinterpret_cast<const uint32_t*>(&h01);
        pack.y = *reinterpret_cast<const uint32_t*>(&h23);
        *reinterpret_cast<uint2*>(output) = pack;
        return;
      }
    }
  }
  storeMixedGemvRow(output, v0, alpha, beta);
  storeMixedGemvRow(output + yStride, v1, alpha, beta);
  storeMixedGemvRow(output + 2 * yStride, v2, alpha, beta);
  storeMixedGemvRow(output + 3 * yStride, v3, alpha, beta);
}

static SD_DEVICE SD_INLINE float2 mixedGemvLoadSplitPartial2(const float* p) {
#if defined(__CUDA_ARCH__)
  float2 v;
  asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p));
  return v;
#else
  return make_float2(p[0], p[1]);
#endif
}

static SD_DEVICE SD_INLINE float4 mixedGemvLoadSplitPartial4(const float* p) {
#if defined(__CUDA_ARCH__)
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
#else
  return make_float4(p[0], p[1], p[2], p[3]);
#endif
}

// Warp-0-only release/acquire grid-ticket arrival for single-kernel deterministic Split-K.
// Must be called by all 32 lanes of warp 0 (threadIdx.y == 0) after writing splitOut;
// non-zero warps exit after the first __syncthreads() without hitting two extra block barriers.
static SD_DEVICE SD_INLINE bool mixedGemvArriveSplitTicketWarp0(unsigned int* __restrict__ tickets,
                                                                unsigned int tile, int splitK) {
  __syncwarp(0xffffffffu);
  int isLast = 0;
  if (threadIdx.x == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned int ticket;
    asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(ticket)
                 : "l"(tickets + tile)
                 : "memory");
    isLast = (ticket == static_cast<unsigned int>(splitK - 1)) ? 1 : 0;
    if (isLast) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      tickets[tile] = 0u;
    }
#else
    __threadfence();
    const unsigned int ticket = atomicAdd(tickets + tile, 1u);
    isLast = (ticket == static_cast<unsigned int>(splitK - 1)) ? 1 : 0;
    if (isLast) {
      tickets[tile] = 0u;
    }
#endif
  }
  __syncwarp(0xffffffffu);
  return __shfl_sync(0xffffffffu, isLast, 0) != 0;
}

static constexpr int mixedGemvVec2StagedLoads = 4;
static constexpr int mixedGemvVec4StagedLoads = 4;

// Vectorized 4-column-per-thread (256B/warp coalesced LDG.64) row-major W GEMV for HALF/BFLOAT16 weights.
template <typename W, typename X, typename Y>
static SD_KERNEL void mixedGemvColumnVec4Kernel(const W* __restrict__ w, const X* __restrict__ x,
                                                Y* __restrict__ y, ops::helpers::MixedGemvLayout layout,
                                                double alpha, double beta) {
  extern __shared__ double mixedGemvVec4Shared[];
  float* partials = reinterpret_cast<float*>(mixedGemvVec4Shared);
  const LongType depthStrideQuads = layout.depthStride / 4;
  const uint2* __restrict__ wQuads = reinterpret_cast<const uint2*>(w);
  const LongType tiles = (layout.rows + 4 * sd::device::WARP_SIZE - 1) / (4 * sd::device::WARP_SIZE);
  const LongType step = blockDim.y;
  const LongType stepQuads = step * depthStrideQuads;
  const LongType unrollSpan = step * (mixedGemvVec4StagedLoads - 1);

  for (LongType tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    const LongType colQuad = tile * sd::device::WARP_SIZE + threadIdx.x;
    const LongType row0 = colQuad * 4;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;
    if (row0 < layout.rows) {
      LongType first = threadIdx.y;
      const uint2* wPtr = wQuads + first * depthStrideQuads + colQuad;
      for (; first + unrollSpan < layout.depth; first += step * mixedGemvVec4StagedLoads) {
        uint2 rawW[mixedGemvVec4StagedLoads];
        float xVal[mixedGemvVec4StagedLoads];
#pragma unroll
        for (int j = 0; j < mixedGemvVec4StagedLoads; ++j) {
          rawW[j] = __ldg(wPtr + j * stepQuads);
          xVal[j] = mixedGemvLoadX(x + first + j * step);
        }
        wPtr += mixedGemvVec4StagedLoads * stepQuads;
#pragma unroll
        for (int j = 0; j < mixedGemvVec4StagedLoads; ++j) {
          const float2 fw01 = MixedGemvVec2Loader<W>::unpack(rawW[j].x);
          const float2 fw23 = MixedGemvVec2Loader<W>::unpack(rawW[j].y);
          sum0 = fmaf(fw01.x, xVal[j], sum0);
          sum1 = fmaf(fw01.y, xVal[j], sum1);
          sum2 = fmaf(fw23.x, xVal[j], sum2);
          sum3 = fmaf(fw23.y, xVal[j], sum3);
        }
      }
      for (LongType k = first; k < layout.depth; k += step) {
        const uint2 raw = __ldg(wPtr);
        wPtr += stepQuads;
        const float2 fw01 = MixedGemvVec2Loader<W>::unpack(raw.x);
        const float2 fw23 = MixedGemvVec2Loader<W>::unpack(raw.y);
        const float xv = mixedGemvLoadX(x + k);
        sum0 = fmaf(fw01.x, xv, sum0);
        sum1 = fmaf(fw01.y, xv, sum1);
        sum2 = fmaf(fw23.x, xv, sum2);
        sum3 = fmaf(fw23.y, xv, sum3);
      }
    }
    // Bank-conflict-free SoA warp reduction: threadIdx.y == 0 keeps its partial in registers.
    if (threadIdx.y > 0) {
      const unsigned int base = (threadIdx.y - 1u) * (4u * sd::device::WARP_SIZE) + threadIdx.x;
      partials[base] = sum0;
      partials[base + sd::device::WARP_SIZE] = sum1;
      partials[base + 2u * sd::device::WARP_SIZE] = sum2;
      partials[base + 3u * sd::device::WARP_SIZE] = sum3;
    }
    __syncthreads();
    if (threadIdx.y == 0 && row0 < layout.rows) {
      float total0 = sum0;
      float total1 = sum1;
      float total2 = sum2;
      float total3 = sum3;
      for (unsigned int part = 1; part < blockDim.y; ++part) {
        const unsigned int base = (part - 1u) * (4u * sd::device::WARP_SIZE) + threadIdx.x;
        total0 += partials[base];
        total1 += partials[base + sd::device::WARP_SIZE];
        total2 += partials[base + 2u * sd::device::WARP_SIZE];
        total3 += partials[base + 3u * sd::device::WARP_SIZE];
      }
      storeMixedGemvRow4(y + row0 * layout.yStride, layout.yStride,
                         total0, total1, total2, total3, alpha, beta);
    }
    __syncthreads();
  }
}

// Single-kernel deterministic Split-K vectorized 4-column-per-thread GEMV for HALF/BFLOAT16 weights.
template <typename W, typename X, typename Y>
static SD_KERNEL void mixedGemvColumnVec4SplitKernel(
    const W* __restrict__ w, const X* __restrict__ x,
    float* __restrict__ splitOut, unsigned int* __restrict__ tickets,
    Y* __restrict__ y, ops::helpers::MixedGemvLayout layout, int splitK,
    double alpha, double beta) {
  extern __shared__ double mixedGemvVec4SplitShared[];
  float* partials = reinterpret_cast<float*>(mixedGemvVec4SplitShared);
  const LongType colQuad = static_cast<LongType>(blockIdx.x) * sd::device::WARP_SIZE + threadIdx.x;
  const LongType row0 = colQuad * 4;
  const int splitIdx = static_cast<int>(blockIdx.y);
  const LongType perSplit = (layout.depth + splitK - 1) / splitK;
  const LongType kStart = static_cast<LongType>(splitIdx) * perSplit;
  const LongType kEnd = (kStart + perSplit < layout.depth) ? (kStart + perSplit) : layout.depth;

  float sum0 = 0.0f;
  float sum1 = 0.0f;
  float sum2 = 0.0f;
  float sum3 = 0.0f;
  if (row0 < layout.rows && kStart < kEnd) {
    const LongType depthStrideQuads = layout.depthStride / 4;
    const uint2* __restrict__ wQuads = reinterpret_cast<const uint2*>(w);
    const LongType step = blockDim.y;
    const LongType stepQuads = step * depthStrideQuads;
    const LongType unrollSpan = step * (mixedGemvVec4StagedLoads - 1);
    LongType first = kStart + threadIdx.y;
    const uint2* wPtr = wQuads + first * depthStrideQuads + colQuad;
    for (; first + unrollSpan < kEnd; first += step * mixedGemvVec4StagedLoads) {
      uint2 rawW[mixedGemvVec4StagedLoads];
      float xVal[mixedGemvVec4StagedLoads];
#pragma unroll
      for (int j = 0; j < mixedGemvVec4StagedLoads; ++j) {
        rawW[j] = __ldg(wPtr + j * stepQuads);
        xVal[j] = mixedGemvLoadX(x + first + j * step);
      }
      wPtr += mixedGemvVec4StagedLoads * stepQuads;
#pragma unroll
      for (int j = 0; j < mixedGemvVec4StagedLoads; ++j) {
        const float2 fw01 = MixedGemvVec2Loader<W>::unpack(rawW[j].x);
        const float2 fw23 = MixedGemvVec2Loader<W>::unpack(rawW[j].y);
        sum0 = fmaf(fw01.x, xVal[j], sum0);
        sum1 = fmaf(fw01.y, xVal[j], sum1);
        sum2 = fmaf(fw23.x, xVal[j], sum2);
        sum3 = fmaf(fw23.y, xVal[j], sum3);
      }
    }
    for (LongType k = first; k < kEnd; k += step) {
      const uint2 raw = __ldg(wPtr);
      wPtr += stepQuads;
      const float2 fw01 = MixedGemvVec2Loader<W>::unpack(raw.x);
      const float2 fw23 = MixedGemvVec2Loader<W>::unpack(raw.y);
      const float xv = mixedGemvLoadX(x + k);
      sum0 = fmaf(fw01.x, xv, sum0);
      sum1 = fmaf(fw01.y, xv, sum1);
      sum2 = fmaf(fw23.x, xv, sum2);
      sum3 = fmaf(fw23.y, xv, sum3);
    }
  }
  if (threadIdx.y > 0) {
    const unsigned int base = (threadIdx.y - 1u) * (4u * sd::device::WARP_SIZE) + threadIdx.x;
    partials[base] = sum0;
    partials[base + sd::device::WARP_SIZE] = sum1;
    partials[base + 2u * sd::device::WARP_SIZE] = sum2;
    partials[base + 3u * sd::device::WARP_SIZE] = sum3;
  }
  __syncthreads();
  if (threadIdx.y != 0) return;

  if (row0 < layout.rows) {
    float total0 = sum0;
    float total1 = sum1;
    float total2 = sum2;
    float total3 = sum3;
    for (unsigned int part = 1; part < blockDim.y; ++part) {
      const unsigned int base = (part - 1u) * (4u * sd::device::WARP_SIZE) + threadIdx.x;
      total0 += partials[base];
      total1 += partials[base + sd::device::WARP_SIZE];
      total2 += partials[base + 2u * sd::device::WARP_SIZE];
      total3 += partials[base + 3u * sd::device::WARP_SIZE];
    }
    const LongType splitBase = static_cast<LongType>(splitIdx) * layout.rows + row0;
    *reinterpret_cast<float4*>(splitOut + splitBase) = make_float4(total0, total1, total2, total3);
  }
  if (mixedGemvArriveSplitTicketWarp0(tickets, blockIdx.x, splitK) && row0 < layout.rows) {
    float total0 = 0.0f;
    float total1 = 0.0f;
    float total2 = 0.0f;
    float total3 = 0.0f;
    const float* splitPtr = splitOut + row0;
    const LongType stride = layout.rows;
    int s = 0;
    for (; s + 7 < splitK; s += 8) {
      const float4 v0 = mixedGemvLoadSplitPartial4(splitPtr);
      const float4 v1 = mixedGemvLoadSplitPartial4(splitPtr + stride);
      const float4 v2 = mixedGemvLoadSplitPartial4(splitPtr + 2 * stride);
      const float4 v3 = mixedGemvLoadSplitPartial4(splitPtr + 3 * stride);
      const float4 v4 = mixedGemvLoadSplitPartial4(splitPtr + 4 * stride);
      const float4 v5 = mixedGemvLoadSplitPartial4(splitPtr + 5 * stride);
      const float4 v6 = mixedGemvLoadSplitPartial4(splitPtr + 6 * stride);
      const float4 v7 = mixedGemvLoadSplitPartial4(splitPtr + 7 * stride);
      splitPtr += 8 * stride;
      total0 += v0.x; total0 += v1.x; total0 += v2.x; total0 += v3.x;
      total0 += v4.x; total0 += v5.x; total0 += v6.x; total0 += v7.x;
      total1 += v0.y; total1 += v1.y; total1 += v2.y; total1 += v3.y;
      total1 += v4.y; total1 += v5.y; total1 += v6.y; total1 += v7.y;
      total2 += v0.z; total2 += v1.z; total2 += v2.z; total2 += v3.z;
      total2 += v4.z; total2 += v5.z; total2 += v6.z; total2 += v7.z;
      total3 += v0.w; total3 += v1.w; total3 += v2.w; total3 += v3.w;
      total3 += v4.w; total3 += v5.w; total3 += v6.w; total3 += v7.w;
    }
    if (s + 3 < splitK) {
      const float4 v0 = mixedGemvLoadSplitPartial4(splitPtr);
      const float4 v1 = mixedGemvLoadSplitPartial4(splitPtr + stride);
      const float4 v2 = mixedGemvLoadSplitPartial4(splitPtr + 2 * stride);
      const float4 v3 = mixedGemvLoadSplitPartial4(splitPtr + 3 * stride);
      splitPtr += 4 * stride;
      s += 4;
      total0 += v0.x; total0 += v1.x; total0 += v2.x; total0 += v3.x;
      total1 += v0.y; total1 += v1.y; total1 += v2.y; total1 += v3.y;
      total2 += v0.z; total2 += v1.z; total2 += v2.z; total2 += v3.z;
      total3 += v0.w; total3 += v1.w; total3 += v2.w; total3 += v3.w;
    }
    if (s + 1 < splitK) {
      const float4 v0 = mixedGemvLoadSplitPartial4(splitPtr);
      const float4 v1 = mixedGemvLoadSplitPartial4(splitPtr + stride);
      splitPtr += 2 * stride;
      s += 2;
      total0 += v0.x; total0 += v1.x;
      total1 += v0.y; total1 += v1.y;
      total2 += v0.z; total2 += v1.z;
      total3 += v0.w; total3 += v1.w;
    }
    if (s < splitK) {
      const float4 v = mixedGemvLoadSplitPartial4(splitPtr);
      total0 += v.x;
      total1 += v.y;
      total2 += v.z;
      total3 += v.w;
    }
    storeMixedGemvRow4(y + row0 * layout.yStride, layout.yStride,
                       total0, total1, total2, total3, alpha, beta);
  }
}

// Vectorized 2-column-per-thread (128B/warp coalesced) row-major W GEMV for HALF/BFLOAT16 weights.
template <typename W, typename X, typename Y>
static SD_KERNEL void mixedGemvColumnVec2Kernel(const W* __restrict__ w, const X* __restrict__ x,
                                                Y* __restrict__ y, ops::helpers::MixedGemvLayout layout,
                                                double alpha, double beta) {
  extern __shared__ double mixedGemvVec2Shared[];
  float* partials = reinterpret_cast<float*>(mixedGemvVec2Shared);
  const LongType depthStridePairs = layout.depthStride / 2;
  const uint32_t* __restrict__ wPairs = reinterpret_cast<const uint32_t*>(w);
  const LongType tiles = (layout.rows + 2 * sd::device::WARP_SIZE - 1) / (2 * sd::device::WARP_SIZE);
  const LongType step = blockDim.y;
  const LongType stepPairs = step * depthStridePairs;
  const LongType unrollSpan = step * (mixedGemvVec2StagedLoads - 1);

  for (LongType tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    const LongType colPair = tile * sd::device::WARP_SIZE + threadIdx.x;
    const LongType row0 = colPair * 2;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    if (row0 < layout.rows) {
      LongType first = threadIdx.y;
      const uint32_t* wPtr = wPairs + first * depthStridePairs + colPair;
      for (; first + unrollSpan < layout.depth; first += step * mixedGemvVec2StagedLoads) {
        uint32_t rawW[mixedGemvVec2StagedLoads];
        float xVal[mixedGemvVec2StagedLoads];
#pragma unroll
        for (int j = 0; j < mixedGemvVec2StagedLoads; ++j) {
          rawW[j] = __ldg(wPtr + j * stepPairs);
          xVal[j] = mixedGemvLoadX(x + first + j * step);
        }
        wPtr += mixedGemvVec2StagedLoads * stepPairs;
#pragma unroll
        for (int j = 0; j < mixedGemvVec2StagedLoads; ++j) {
          const float2 fw = MixedGemvVec2Loader<W>::unpack(rawW[j]);
          sum0 = fmaf(fw.x, xVal[j], sum0);
          sum1 = fmaf(fw.y, xVal[j], sum1);
        }
      }
      for (LongType k = first; k < layout.depth; k += step) {
        const float2 fw = MixedGemvVec2Loader<W>::unpack(__ldg(wPtr));
        wPtr += stepPairs;
        const float xv = mixedGemvLoadX(x + k);
        sum0 = fmaf(fw.x, xv, sum0);
        sum1 = fmaf(fw.y, xv, sum1);
      }
    }
    if (threadIdx.y > 0) {
      const unsigned int base = (threadIdx.y - 1u) * (2u * sd::device::WARP_SIZE) + threadIdx.x;
      partials[base] = sum0;
      partials[base + sd::device::WARP_SIZE] = sum1;
    }
    __syncthreads();
    if (threadIdx.y == 0 && row0 < layout.rows) {
      float total0 = sum0;
      float total1 = sum1;
      for (unsigned int part = 1; part < blockDim.y; ++part) {
        const unsigned int base = (part - 1u) * (2u * sd::device::WARP_SIZE) + threadIdx.x;
        total0 += partials[base];
        total1 += partials[base + sd::device::WARP_SIZE];
      }
      storeMixedGemvRow2(y + row0 * layout.yStride, layout.yStride, total0, total1, alpha, beta);
    }
    __syncthreads();
  }
}

// Single-kernel deterministic Split-K vectorized 2-column-per-thread GEMV for HALF/BFLOAT16 weights.
// Uses per-tile release/acquire tickets so the last arriving split reduces s=0..splitK-1 in order
// without launching a separate combine kernel.
template <typename W, typename X, typename Y>
static SD_KERNEL void mixedGemvColumnVec2SplitKernel(
    const W* __restrict__ w, const X* __restrict__ x,
    float* __restrict__ splitOut, unsigned int* __restrict__ tickets,
    Y* __restrict__ y, ops::helpers::MixedGemvLayout layout, int splitK,
    double alpha, double beta) {
  extern __shared__ double mixedGemvVec2SplitShared[];
  float* partials = reinterpret_cast<float*>(mixedGemvVec2SplitShared);
  const LongType colPair = static_cast<LongType>(blockIdx.x) * sd::device::WARP_SIZE + threadIdx.x;
  const LongType row0 = colPair * 2;
  const int splitIdx = static_cast<int>(blockIdx.y);
  const LongType perSplit = (layout.depth + splitK - 1) / splitK;
  const LongType kStart = static_cast<LongType>(splitIdx) * perSplit;
  const LongType kEnd = (kStart + perSplit < layout.depth) ? (kStart + perSplit) : layout.depth;

  float sum0 = 0.0f;
  float sum1 = 0.0f;
  if (row0 < layout.rows && kStart < kEnd) {
    const LongType depthStridePairs = layout.depthStride / 2;
    const uint32_t* __restrict__ wPairs = reinterpret_cast<const uint32_t*>(w);
    const LongType step = blockDim.y;
    const LongType stepPairs = step * depthStridePairs;
    const LongType unrollSpan = step * (mixedGemvVec2StagedLoads - 1);
    LongType first = kStart + threadIdx.y;
    const uint32_t* wPtr = wPairs + first * depthStridePairs + colPair;
    for (; first + unrollSpan < kEnd; first += step * mixedGemvVec2StagedLoads) {
      uint32_t rawW[mixedGemvVec2StagedLoads];
      float xVal[mixedGemvVec2StagedLoads];
#pragma unroll
      for (int j = 0; j < mixedGemvVec2StagedLoads; ++j) {
        rawW[j] = __ldg(wPtr + j * stepPairs);
        xVal[j] = mixedGemvLoadX(x + first + j * step);
      }
      wPtr += mixedGemvVec2StagedLoads * stepPairs;
#pragma unroll
      for (int j = 0; j < mixedGemvVec2StagedLoads; ++j) {
        const float2 fw = MixedGemvVec2Loader<W>::unpack(rawW[j]);
        sum0 = fmaf(fw.x, xVal[j], sum0);
        sum1 = fmaf(fw.y, xVal[j], sum1);
      }
    }
    for (LongType k = first; k < kEnd; k += step) {
      const float2 fw = MixedGemvVec2Loader<W>::unpack(__ldg(wPtr));
      wPtr += stepPairs;
      const float xv = mixedGemvLoadX(x + k);
      sum0 = fmaf(fw.x, xv, sum0);
      sum1 = fmaf(fw.y, xv, sum1);
    }
  }
  if (threadIdx.y > 0) {
    const unsigned int base = (threadIdx.y - 1u) * (2u * sd::device::WARP_SIZE) + threadIdx.x;
    partials[base] = sum0;
    partials[base + sd::device::WARP_SIZE] = sum1;
  }
  __syncthreads();
  if (threadIdx.y != 0) return;

  if (row0 < layout.rows) {
    float total0 = sum0;
    float total1 = sum1;
    for (unsigned int part = 1; part < blockDim.y; ++part) {
      const unsigned int base = (part - 1u) * (2u * sd::device::WARP_SIZE) + threadIdx.x;
      total0 += partials[base];
      total1 += partials[base + sd::device::WARP_SIZE];
    }
    const LongType splitBase = static_cast<LongType>(splitIdx) * layout.rows + row0;
    *reinterpret_cast<float2*>(splitOut + splitBase) = make_float2(total0, total1);
  }
  if (mixedGemvArriveSplitTicketWarp0(tickets, blockIdx.x, splitK) && row0 < layout.rows) {
    float total0 = 0.0f;
    float total1 = 0.0f;
    const float* splitPtr = splitOut + row0;
    const LongType stride = layout.rows;
    int s = 0;
    for (; s + 7 < splitK; s += 8) {
      const float2 v0 = mixedGemvLoadSplitPartial2(splitPtr);
      const float2 v1 = mixedGemvLoadSplitPartial2(splitPtr + stride);
      const float2 v2 = mixedGemvLoadSplitPartial2(splitPtr + 2 * stride);
      const float2 v3 = mixedGemvLoadSplitPartial2(splitPtr + 3 * stride);
      const float2 v4 = mixedGemvLoadSplitPartial2(splitPtr + 4 * stride);
      const float2 v5 = mixedGemvLoadSplitPartial2(splitPtr + 5 * stride);
      const float2 v6 = mixedGemvLoadSplitPartial2(splitPtr + 6 * stride);
      const float2 v7 = mixedGemvLoadSplitPartial2(splitPtr + 7 * stride);
      splitPtr += 8 * stride;
      total0 += v0.x; total0 += v1.x; total0 += v2.x; total0 += v3.x;
      total0 += v4.x; total0 += v5.x; total0 += v6.x; total0 += v7.x;
      total1 += v0.y; total1 += v1.y; total1 += v2.y; total1 += v3.y;
      total1 += v4.y; total1 += v5.y; total1 += v6.y; total1 += v7.y;
    }
    if (s + 3 < splitK) {
      const float2 v0 = mixedGemvLoadSplitPartial2(splitPtr);
      const float2 v1 = mixedGemvLoadSplitPartial2(splitPtr + stride);
      const float2 v2 = mixedGemvLoadSplitPartial2(splitPtr + 2 * stride);
      const float2 v3 = mixedGemvLoadSplitPartial2(splitPtr + 3 * stride);
      splitPtr += 4 * stride;
      s += 4;
      total0 += v0.x; total0 += v1.x; total0 += v2.x; total0 += v3.x;
      total1 += v0.y; total1 += v1.y; total1 += v2.y; total1 += v3.y;
    }
    if (s + 1 < splitK) {
      const float2 v0 = mixedGemvLoadSplitPartial2(splitPtr);
      const float2 v1 = mixedGemvLoadSplitPartial2(splitPtr + stride);
      splitPtr += 2 * stride;
      s += 2;
      total0 += v0.x; total0 += v1.x;
      total1 += v0.y; total1 += v1.y;
    }
    if (s < splitK) {
      const float2 v = mixedGemvLoadSplitPartial2(splitPtr);
      total0 += v.x;
      total1 += v.y;
    }
    storeMixedGemvRow2(y + row0 * layout.yStride, layout.yStride, total0, total1, alpha, beta);
  }
}

// Single-kernel deterministic Split-K variant of mixedGemvColumnKernel for decode-shape row-major W
// where tiles = ceil(rows / 32) under-utilizes the GPU's SMs (e.g. N=192..1536 on 128 SMs).
template <typename W, typename X, typename Y>
static SD_KERNEL void mixedGemvColumnSplitKernel(
    const W* __restrict__ w, const X* __restrict__ x,
    ops::helpers::ProductAccumulator<W, X, Y>* __restrict__ splitOut,
    unsigned int* __restrict__ tickets, Y* __restrict__ y,
    ops::helpers::MixedGemvLayout layout, int splitK,
    double alpha, double beta) {
  using AccT = ops::helpers::ProductAccumulator<W, X, Y>;
  extern __shared__ double mixedGemvSplitShared[];
  __shared__ int isLastBlock;
  AccT* partials = reinterpret_cast<AccT*>(mixedGemvSplitShared);
  const LongType row = static_cast<LongType>(blockIdx.x) * sd::device::WARP_SIZE + threadIdx.x;
  const int splitIdx = static_cast<int>(blockIdx.y);
  const LongType perSplit = (layout.depth + splitK - 1) / splitK;
  const LongType kStart = static_cast<LongType>(splitIdx) * perSplit;
  const LongType kEnd = (kStart + perSplit < layout.depth) ? (kStart + perSplit) : layout.depth;

  AccT sum = static_cast<AccT>(0);
  if (row < layout.rows && kStart < kEnd) {
    const W* weights = w + row * layout.rowStride;
    const LongType step = blockDim.y;
    for (LongType first = kStart + threadIdx.y; first < kEnd; first += step * mixedGemvStagedLoads) {
      AccT products[mixedGemvStagedLoads];
#pragma unroll
      for (int j = 0; j < mixedGemvStagedLoads; j++) {
        const LongType k = first + j * step;
        products[j] = k < kEnd
                          ? static_cast<AccT>(weights[k * layout.depthStride]) * static_cast<AccT>(x[k * layout.xStride])
                          : static_cast<AccT>(0);
      }
#pragma unroll
      for (int j = 0; j < mixedGemvStagedLoads; j++) sum += products[j];
    }
  }
  partials[threadIdx.y * sd::device::WARP_SIZE + threadIdx.x] = sum;
  __syncthreads();
  if (threadIdx.y == 0 && row < layout.rows) {
    AccT total = static_cast<AccT>(0);
    for (unsigned int part = 0; part < blockDim.y; ++part) {
      total += partials[part * sd::device::WARP_SIZE + threadIdx.x];
    }
    splitOut[static_cast<LongType>(splitIdx) * layout.rows + row] = total;
  }
  __syncthreads();
  if (mixedGemvArriveSplitTicket(tickets, blockIdx.x, splitK, isLastBlock) &&
      threadIdx.y == 0 && row < layout.rows) {
    AccT total = static_cast<AccT>(0);
    for (int s = 0; s < splitK; ++s) {
      total += mixedGemvLoadSplitPartial(splitOut + static_cast<LongType>(s) * layout.rows + row);
    }
    storeMixedGemvRow(y + row * layout.yStride, total, alpha, beta);
  }
}

struct MixedGemvSplitScratchSlot {
  void* ptr = nullptr;
  size_t bytes = 0;
  unsigned int* tickets = nullptr;
  size_t ticketCount = 0;
};

static int mixedGemvDeviceSmCount(int device) {
  static int cachedSmCount[16] = {};
  if (device < 0 || device >= 16) return 64;
  int sm = cachedSmCount[device];
  if (sm <= 0) {
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || sm <= 0) {
      DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "mixedGemvDeviceSmCount");
      sm = 64;
    }
    cachedSmCount[device] = sm;
  }
  return sm;
}

static bool ensureMixedGemvSplitScratch(int device, size_t neededBytes, size_t neededTiles,
                                        cudaStream_t* stream, void*& outScratch,
                                        unsigned int*& outTickets) {
  static thread_local MixedGemvSplitScratchSlot tl_scratch[16] = {};
  if (device < 0 || device >= 16) return false;
  auto& slot = tl_scratch[device];
  const bool dataOk = slot.ptr != nullptr && slot.bytes >= neededBytes;
  const bool ticketsOk = slot.tickets != nullptr && slot.ticketCount >= neededTiles;
  if (dataOk && ticketsOk) {
    sd::cuda::retainCapturedDeviceScratch(slot.ptr, stream);
    sd::cuda::retainCapturedDeviceScratch(slot.tickets, stream);
    outScratch = slot.ptr;
    outTickets = slot.tickets;
    return true;
  }
  if (DebugHelper::streamIsBeingCaptured(stream)) return false;
  if (!dataOk) {
    if (slot.ptr != nullptr) {
      sd::cuda::retireCapturedDeviceScratch(slot.ptr, stream);
      slot.ptr = nullptr;
      slot.bytes = 0;
    }
    const size_t allocBytes = neededBytes > (512 * 1024) ? neededBytes : (512 * 1024);
    void* p = nullptr;
    if (cudaMalloc(&p, allocBytes) != cudaSuccess || p == nullptr) {
      DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "ensureMixedGemvSplitScratch");
      return false;
    }
    slot.ptr = p;
    slot.bytes = allocBytes;
  }
  if (!ticketsOk) {
    if (slot.tickets != nullptr) {
      sd::cuda::retireCapturedDeviceScratch(slot.tickets, stream);
      slot.tickets = nullptr;
      slot.ticketCount = 0;
    }
    const size_t allocTickets = neededTiles > 4096 ? neededTiles : 4096;
    unsigned int* t = nullptr;
    if (cudaMalloc(&t, allocTickets * sizeof(unsigned int)) != cudaSuccess || t == nullptr) {
      DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "ensureMixedGemvSplitScratch(tickets)");
      return false;
    }
    if (cudaMemset(t, 0, allocTickets * sizeof(unsigned int)) != cudaSuccess) {
      DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "ensureMixedGemvSplitScratch(memset)");
      cudaFree(t);
      return false;
    }
    slot.tickets = t;
    slot.ticketCount = allocTickets;
  }
  outScratch = slot.ptr;
  outTickets = slot.tickets;
  return true;
}

template <typename W, typename X, typename Y>
static void launchMixedGemv(dim3 dims, cudaStream_t* stream, const void* w, const void* x, void* y,
                           ops::helpers::MixedGemvLayout layout, double alpha, double beta) {
 using AccT = ops::helpers::ProductAccumulator<W, X, Y>;
 const auto* weights = static_cast<const W*>(w);
 const auto* vector = static_cast<const X*>(x);
 auto* output = static_cast<Y*>(y);
 int dev = 0;
 const bool haveDev = (cudaGetDevice(&dev) == cudaSuccess);
 const int smCount = haveDev ? mixedGemvDeviceSmCount(dev) : 64;
 const unsigned int warps = dims.y / sd::device::WARP_SIZE;
 if (layout.depthMajor()) {
   const unsigned int effWarps = (layout.rows < static_cast<LongType>(smCount) * 8 && warps > 4) ? 4u : warps;
   const unsigned int effThreads = effWarps * sd::device::WARP_SIZE;
   const auto blocks = static_cast<unsigned int>(std::min<LongType>(dims.x, (layout.rows + effWarps - 1) / effWarps));
   mixedGemvRowKernel<W, X, Y><<<blocks, effThreads, 0, *stream>>>(weights, vector, output, layout, alpha, beta);
 } else {
   const unsigned int splitWarps = warps >= 4u ? 4u : warps;
   const bool canVec4 = MixedGemvVec2Loader<W>::supported &&
                        std::is_same<AccT, float>::value &&
                        layout.rowStride == 1 && layout.xStride == 1 &&
                        (layout.depthStride % 4 == 0) && (layout.rows % 4 == 0) &&
                        layout.rows >= 128 &&
                        (reinterpret_cast<uintptr_t>(w) % 8 == 0);
   if (canVec4) {
     const LongType vec4Tiles = (layout.rows + 4 * sd::device::WARP_SIZE - 1) / (4 * sd::device::WARP_SIZE);
     const int baseMaxVec4ByDepth = static_cast<int>(layout.depth / 64 < 32 ? layout.depth / 64 : 32);
     const int maxVec4SplitByDepth = (vec4Tiles * baseMaxVec4ByDepth < (smCount * 3) / 4)
         ? static_cast<int>(layout.depth / 32 < 32 ? layout.depth / 32 : 32)
         : baseMaxVec4ByDepth;
     if (haveDev && vec4Tiles >= 1 && vec4Tiles < smCount && vec4Tiles <= 65535 &&
         layout.depth >= 256 && vec4Tiles * maxVec4SplitByDepth >= (smCount * 2) / 3) {
       const int desired = static_cast<int>((smCount * 2) / vec4Tiles);
       const int splitK = desired < maxVec4SplitByDepth ? desired : maxVec4SplitByDepth;
       if (splitK >= 2) {
         const size_t scratchBytes = static_cast<size_t>(splitK) * static_cast<size_t>(layout.rows) * sizeof(float);
         void* scratch = nullptr;
         unsigned int* tickets = nullptr;
         if (ensureMixedGemvSplitScratch(dev, scratchBytes, static_cast<size_t>(vec4Tiles),
                                         stream, scratch, tickets)) {
           auto* splitOut = reinterpret_cast<float*>(scratch);
           const size_t splitShared = static_cast<size_t>(4 * sd::device::WARP_SIZE * splitWarps) * sizeof(float);
           const dim3 splitGrid(static_cast<unsigned int>(vec4Tiles), static_cast<unsigned int>(splitK), 1u);
           mixedGemvColumnVec4SplitKernel<W, X, Y><<<splitGrid, dim3(sd::device::WARP_SIZE, splitWarps), splitShared, *stream>>>(
               weights, vector, splitOut, tickets, output, layout, splitK, alpha, beta);
           return;
         }
       }
     }
     if (vec4Tiles >= smCount) {
       const unsigned int vec4Warps = warps >= 8u ? 8u : warps;
       const auto blocks = static_cast<unsigned int>(std::min<LongType>(dims.x, vec4Tiles));
       const size_t shared = std::max<size_t>(dims.z, static_cast<size_t>(4 * sd::device::WARP_SIZE * vec4Warps) * sizeof(float));
       mixedGemvColumnVec4Kernel<W, X, Y><<<blocks, dim3(sd::device::WARP_SIZE, vec4Warps), shared, *stream>>>(
           weights, vector, output, layout, alpha, beta);
       return;
     }
   }
   const bool canVec2 = MixedGemvVec2Loader<W>::supported &&
                        std::is_same<AccT, float>::value &&
                        layout.rowStride == 1 && layout.xStride == 1 &&
                        (layout.depthStride % 2 == 0) && (layout.rows % 2 == 0) &&
                        layout.rows >= 64 &&
                        (reinterpret_cast<uintptr_t>(w) % 4 == 0);
   if (canVec2) {
     const LongType vec2Tiles = (layout.rows + 2 * sd::device::WARP_SIZE - 1) / (2 * sd::device::WARP_SIZE);
     if (haveDev && vec2Tiles >= 1 && vec2Tiles < smCount && vec2Tiles <= 65535 &&
         layout.depth >= 256) {
       const int baseMaxByDepth = static_cast<int>(layout.depth / 64 < 16 ? layout.depth / 64 : 16);
       const int maxByDepth = (vec2Tiles * baseMaxByDepth < smCount)
                                  ? static_cast<int>(layout.depth / 32 < 16 ? layout.depth / 32 : 16)
                                  : baseMaxByDepth;
       const int desired = static_cast<int>((smCount * 2) / vec2Tiles);
       const int splitK = desired < maxByDepth ? desired : maxByDepth;
       if (splitK >= 2) {
         const size_t scratchBytes = static_cast<size_t>(splitK) * static_cast<size_t>(layout.rows) * sizeof(float);
         void* scratch = nullptr;
         unsigned int* tickets = nullptr;
         if (ensureMixedGemvSplitScratch(dev, scratchBytes, static_cast<size_t>(vec2Tiles),
                                         stream, scratch, tickets)) {
           auto* splitOut = reinterpret_cast<float*>(scratch);
           const size_t splitShared = static_cast<size_t>(2 * sd::device::WARP_SIZE * splitWarps) * sizeof(float);
           const dim3 splitGrid(static_cast<unsigned int>(vec2Tiles), static_cast<unsigned int>(splitK), 1u);
           mixedGemvColumnVec2SplitKernel<W, X, Y><<<splitGrid, dim3(sd::device::WARP_SIZE, splitWarps), splitShared, *stream>>>(
               weights, vector, splitOut, tickets, output, layout, splitK, alpha, beta);
           return;
         }
       }
     }
     const unsigned int vec2Warps = warps >= 8u ? 8u : warps;
     const auto blocks = static_cast<unsigned int>(std::min<LongType>(dims.x, vec2Tiles));
     const size_t shared = std::max<size_t>(dims.z, static_cast<size_t>(2 * sd::device::WARP_SIZE * vec2Warps) * sizeof(float));
     mixedGemvColumnVec2Kernel<W, X, Y><<<blocks, dim3(sd::device::WARP_SIZE, vec2Warps), shared, *stream>>>(
         weights, vector, output, layout, alpha, beta);
     return;
   }

   const LongType tiles = (layout.rows + sd::device::WARP_SIZE - 1) / sd::device::WARP_SIZE;
   if (haveDev && tiles >= 1 && tiles < smCount && tiles <= 65535 &&
       layout.depth >= 256 && layout.rows >= 32) {
     const int maxByDepth = static_cast<int>(layout.depth / 64 < 16 ? layout.depth / 64 : 16);
     const int desired = static_cast<int>((smCount * 2) / tiles);
     const int splitK = desired < maxByDepth ? desired : maxByDepth;
     if (splitK >= 2) {
       const size_t scratchBytes = static_cast<size_t>(splitK) * static_cast<size_t>(layout.rows) * sizeof(AccT);
       void* scratch = nullptr;
       unsigned int* tickets = nullptr;
       if (ensureMixedGemvSplitScratch(dev, scratchBytes, static_cast<size_t>(tiles),
                                       stream, scratch, tickets)) {
         auto* splitOut = reinterpret_cast<AccT*>(scratch);
         const size_t splitShared = static_cast<size_t>(sd::device::WARP_SIZE * splitWarps) * sizeof(AccT);
         const dim3 splitGrid(static_cast<unsigned int>(tiles), static_cast<unsigned int>(splitK), 1u);
         mixedGemvColumnSplitKernel<W, X, Y><<<splitGrid, dim3(sd::device::WARP_SIZE, splitWarps), splitShared, *stream>>>(
             weights, vector, splitOut, tickets, output, layout, splitK, alpha, beta);
         return;
       }
     }
   }
   const auto blocks = static_cast<unsigned int>(std::min<LongType>(dims.x, tiles));
   const size_t shared = std::max<size_t>(dims.z, static_cast<size_t>(dims.y) * sizeof(AccT));
   mixedGemvColumnKernel<W, X, Y><<<blocks, dim3(sd::device::WARP_SIZE, warps), shared, *stream>>>(
       weights, vector, output, layout, alpha, beta);
 }
}

// y = alpha * w x + beta * y through layout on the context's stream; the caller admits the types
// with ops::helpers::mixedGemvApplies.
static void mixedGemv(LaunchContext* context, NDArray* w, NDArray* x, NDArray* y,
                      const ops::helpers::MixedGemvLayout& layout, double alpha, double beta) {
 const dim3 dims = getLaunchDims(layout.depthMajor() ? "mixed_gemv_rows" : "mixed_gemv_columns");
 if (dims.x == 0 || dims.y == 0 || dims.y % sd::device::WARP_SIZE != 0 || dims.y > SD_MAX_NUM_THREADS)
   THROW_EXCEPTION("MmulHelper mixed GEMV: the named launch needs a grid and a block of whole warps");
 NDArray::prepareSpecialUse({y}, {w, x, beta != 0.0 ? y : nullptr});
 auto* stream = context->getCudaStream();
 BUILD_TRIPLE_SELECTOR(w->dataType(), x->dataType(), y->dataType(), launchMixedGemv,
                       (dims, stream, w->specialBuffer(), x->specialBuffer(), y->specialBuffer(), layout, alpha, beta),
                       SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
 NDArray::registerSpecialUse({y}, {w, x});
 if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("MmulHelper mixed GEMV failed");
}

// The mixed GEMV writes the plain product and claims no epilogue: an output
// with an open epilogue offer goes to the GEMM paths below, where cuBLASLt
// may claim it (a decline there leaves the chain's members to execute).
static bool mixedGemvAdmitted(NDArray* output, DataType matrix, DataType vector) {
 return !kernelspec::epilogueOffered(kernelspec::EpilogueProducer::MATMUL, output) &&
        ops::helpers::mixedGemvApplies(matrix, vector, output->dataType());
}

//////////////////////////////////////////////////////////////////////////////
// MXK x KxN = MxN
NDArray* MmulHelper::mmulMxM(NDArray* A, NDArray* B, NDArray* C, double alpha, double beta,
                            const char outOrder) {
 if (A->rankOf() != 2) THROW_EXCEPTION("MmulHelper::mmulMxM cuda: rank of A array is not equal 2 !");
 if (B->rankOf() != 2) THROW_EXCEPTION("MmulHelper::mmulMxM cuda: rank of B array is not equal 2 !");

 const auto M = A->sizeAt(0);
 const auto K = A->sizeAt(1);
 const auto N = B->sizeAt(1);

 if (C != nullptr && C->rankOf() != 2)
   THROW_EXCEPTION("MmulHelper::mmulMxM cuda: rank of C array is not equal 2 !");
 if (B->sizeAt(0) != K) THROW_EXCEPTION("MmulHelper::mmulMxM cuda: B array has wrong number of rows !");
 if (C != nullptr && C->sizeAt(0) != M)
   THROW_EXCEPTION("MmulHelper::mmulMxM cuda: C array has wrong number of rows !");
 if (C != nullptr && C->sizeAt(1) != N)
   THROW_EXCEPTION("MmulHelper::mmulMxM cuda: C array has wrong number of columns !");

 std::vector<LongType> cShape = {M, N};
 if (C == nullptr)
   C = new NDArray(outOrder, cShape, ops::helpers::matmulOutputType(A->dataType(), B->dataType()),
                   A->getContext());

 if (C->isEmpty()) return C;

 // ADR-0131: a K == 1 GEMM is the outer product C[m,n] = alpha * (0 + A[m,0] *
 // B[0,n]). The native contract (usualCudaGemm below; OpenBLAS/MKL for K >= 2; the CPU
 // zero-seeded guard in BlasHelper.cpp's needsZeroSeededOuterProduct) seeds the sum with +0, so
 // a (+0) * (-0) product stores +0 regardless of alpha's sign. CUTLASS and cuBLAS (cublasLt,
 // cublasGemmEx/Sgemm/Dgemm) take a K == 1, beta == 0 shortcut on at least some code paths that
 // returns the raw scaled product instead, reporting -0. Route this degenerate case to the
 // already zero-seeded in-house kernel (usualGemm/usualCudaGemm) for every dtype/layout instead
 // of patching each shortcutting vendor path individually. alpha == 0 is excluded: vendor GEMMs
 // already special-case alpha == 0 by skipping the A/B read entirely and returning beta * C,
 // which is already correct and must not be routed through this bypass.
 const bool needsZeroSeededOuterProduct = K == 1 && beta == 0.0 && alpha != 0.0;

 // CUTLASS, cuBLAS and cuBLAS-Lt are vendor GEMMs: SD_BLAS_FALLBACK, or a BlasHelper::ThreadDelegationOff on this
 // thread (the reference harness's native baseline), turns them off exactly as it turns host BLAS off, and the
 // in-house zero-seeded serial fold (usualGemm) runs every dtype instead (ContractionUlpBounds.h ContractionOrder).
 const bool vendorGemm = !sd::blasDelegationOff();

 const int major = sd::env_deviceCapabilityMajor(AffinityManager::currentDeviceId());

#if HAVE_CUTLASS
 // Try CUTLASS dispatch before cuBLAS path.
 // CUTLASS is preferred for: M > 1 with matching types on SM80+,
 // and FP8 inputs on SM89+ (Ada Lovelace).
 // Skipped for the K == 1, beta == 0 zero-seeded outer product (see above) so that case always
 // reaches the in-house kernel instead of CUTLASS's own K == 1 epilogue path.
 // Also skipped when a DSP MATMUL epilogue is offered for C (same guard as mixedGemvAdmitted),
 // because CUTLASS does not consume DSP matmul epilogues and would preempt cuBLASLt fusion.
 if (!needsZeroSeededOuterProduct && vendorGemm &&
     !kernelspec::epilogueOffered(kernelspec::EpilogueProducer::MATMUL, C)) {
   int smVersion = CutlassHelper::getSmVersion(AffinityManager::currentDeviceId());
   if (CutlassGemmHelper::shouldUseCutlass(M, N, K, A->dataType(), B->dataType(), smVersion)) {
     if (CutlassGemmHelper::gemm(A, B, C, alpha, beta)) {
       return C;
     }
     // CUTLASS failed (e.g., unsupported config) — fall through to cuBLAS
   }
 }
#endif

 // One output row or column against a matrix whose storage type is not the vector's: the mixed
 // GEMV reads the matrix in place instead of widening it.
 if (M == 1 || N == 1) {
   NDArray* matrix = M == 1 ? B : A;
   NDArray* vector = M == 1 ? A : B;
   if (mixedGemvAdmitted(C, matrix->dataType(), vector->dataType())) {
     mixedGemv(A->getContext(), matrix, vector, C, ops::helpers::mixedGemvLayoutOfGemm(A, B, C), alpha, beta);
     return C;
   }
 }

 const auto aType = A->dataType();
 const auto bType = B->dataType();
 const auto cType = C->dataType();

 // Mixed-precision handling: when one input is FLOAT32 and the other is HALF,
 // Mixed-type handling: when one operand is HALF and the other is FLOAT32
 // (common with FP16 weight pre-casting via GraphOptimizer), upcast the HALF
 // operand to FLOAT32 so both match. This preserves activation precision
 // (no downcast of FLOAT32→HALF which loses bits and compounds across layers)
 // while cuBLAS gets same-type inputs it requires.
 //
 // NOTE: cuBLAS does NOT support mixed A/B types (CUDA_R_16F × CUDA_R_32F) —
 // it returns CUBLAS_STATUS_NOT_SUPPORTED. Both must match.
 //
 NDArray* castA = nullptr;
 NDArray* castB = nullptr;
 NDArray* effA = const_cast<NDArray*>(A);
 NDArray* effB = const_cast<NDArray*>(B);

 bool useCastCache = matmulUsesCastCache();

 // NOTE: FP16 autocast for FP32×FP32 matmul REMOVED.
 // Casting FP32 inputs to HALF loses precision on the input data itself,
 // causing incorrect results for models that require FP32 fidelity (e.g.,
 // gdn_qkv output was 7x attenuated vs CPU reference). FP32 accumulation
 // only helps during the dot product — it cannot recover precision lost
 // at the cast step. Use cublasSgemm (pure FP32) for FP32 model weights.

 // Mixed HALF×FLOAT32: upcast the HALF operand to FLOAT32 (preserves precision).
 // NEVER downcast FLOAT32→HALF — that loses activation precision across 30+ layers.
 // The upcast is always done here so the cublasGemmEx fallback path works correctly.
 // The cublasLt path (tryLtMatmul) uses origAType/origBType for descriptors but
 // the upcast data is harmless since Lt will handle the type mismatch via its API.
 if (cType == FLOAT32 && A->dataType() != B->dataType() && major >= 6) {
   if (A->dataType() == HALF && B->dataType() == FLOAT32) {
     // Weight is HALF, activation is FLOAT32 → upcast weight to FLOAT32
     if (useCastCache) {
       effA = castWithPersistentCache(castSideA(), effA, FLOAT32);
     } else {
       castA = effA->cast(FLOAT32);
       effA = castA;
     }
   } else if (A->dataType() == FLOAT32 && B->dataType() == HALF) {
     // Activation is FLOAT32, weight is HALF → upcast weight to FLOAT32
     if (useCastCache) {
       effB = castWithPersistentCache(castSideB(), effB, FLOAT32);
     } else {
       castB = effB->cast(FLOAT32);
       effB = castB;
     }
   }
 }

 // cuBLAS GEMM paths require the buffers passed for A, B and C to match the
 // descriptor types.  The generic fallback below is type-homogeneous too
 // (BUILD_SINGLE_SELECTOR_THRICE), so mixed FLOAT32/DOUBLE inputs with DOUBLE
 // output must be normalized before dispatch.  Otherwise the fallback can
 // reinterpret a FLOAT32 weight buffer as DOUBLE and produce NaNs.
 if (cType == DOUBLE && (effA->dataType() != DOUBLE || effB->dataType() != DOUBLE)) {
   const auto currentAType = effA->dataType();
   const auto currentBType = effB->dataType();
   const bool supportedA = currentAType == DOUBLE || currentAType == FLOAT32 || currentAType == HALF;
   const bool supportedB = currentBType == DOUBLE || currentBType == FLOAT32 || currentBType == HALF;
   if (supportedA && supportedB) {
     if (currentAType != DOUBLE) {
       if (useCastCache) {
         effA = castWithPersistentCache(castSideA(), effA, DOUBLE);
       } else {
         castA = effA->cast(DOUBLE);
         effA = castA;
       }
     }
     if (currentBType != DOUBLE) {
       if (useCastCache) {
         effB = castWithPersistentCache(castSideB(), effB, DOUBLE);
       } else {
         castB = effB->cast(DOUBLE);
         effB = castB;
       }
     }
   }
 }

 const auto effAType = effA->dataType();
 const auto effBType = effB->dataType();

 const bool AB(effAType == effBType), AC(effAType == cType), ABC(AB && AC);

 // See needsZeroSeededOuterProduct above: force every same-type cuBLAS path (Double/Float/
 // Half/Bfloat) off for the K == 1, beta == 0 outer product so the ABC fallback further below
 // (BUILD_SINGLE_SELECTOR_THRICE -> usualGemm) runs instead of cublasLt/cublasGemmEx/
 // cublasSgemm/cublasDgemm. ABC guarantees A, B and C all share effAType here, so usualGemm's
 // single-type selector stays valid for every one of these four. typeHalfFloat (HALF x HALF ->
 // FLOAT32, ABC false) is forced off too, so it takes the mixed-storage path below: A and B widen
 // exactly to mixedGemmComputeType's FLOAT32 -- the same 32F compute type cublasGemmEx used --
 // and the recursive same-type FLOAT32 call reaches usualGemm's +0 seed. typeIntFloat stays on
 // cuBLAS: an INT8 x INT8 product is an integer, which never converts to -0.
 // vendorGemm off (delegation off) takes the same routes: every same-type path reaches usualGemm, and the two
 // mixed ones (INT8 x INT8 -> FLOAT32, HALF x HALF -> FLOAT32) widen exactly through the mixed-storage path below.
 const bool vendorSameType = vendorGemm && !needsZeroSeededOuterProduct;
 const bool typeDouble = ABC && effAType == DOUBLE && vendorSameType;
 const bool typeFloat = ABC && effAType == FLOAT32 && vendorSameType;
 const bool typeHalf = ABC && effAType == HALF && major >= 6 && vendorSameType;
 const bool typeBfloat = ABC && effAType == BFLOAT16 && major >= 8 && vendorSameType;
 const bool typeIntFloat = AB && effAType == INT8 && cType == FLOAT32 && major >= 6 && vendorGemm;
 const bool typeHalfFloat = AB && effAType == HALF && cType == FLOAT32 && major >= 6 && vendorSameType;
 const bool typeBfloatFloat = AB && effAType == BFLOAT16 && cType == FLOAT32 && major >= 8 && vendorSameType;

 // The generic kernel below is instantiated on A's type for all three operands, so storage
 // no typed cuBLAS path covers (e.g. FLOAT32 x BFLOAT16 -> BFLOAT16) would be read and
 // written with A's element size. Compute it in one type instead and assign into C.
 // This runs before the device lock, which the same-type call takes itself.
 if (!ABC && !typeIntFloat && !typeHalfFloat && !typeBfloatFloat) {
   const DataType computeType = ops::helpers::mixedGemmComputeType(effAType, effBType, cType);
   std::vector<NDArray*> owned;
   NDArray* computeA = castForMixedGemm(castSideA(), effA, computeType, owned);
   NDArray* computeB = castForMixedGemm(castSideB(), effB, computeType, owned);
   NDArray* computeC = castForMixedGemm(castSideB(), C, computeType, owned);
   mmulMxM(computeA, computeB, computeC, alpha, beta, outOrder);
   if (computeC != C) C->assign(computeC);
   for (auto* array : owned) deleteTemporary(array);
   deleteTemporary(castA);
   deleteTemporary(castB);
   return C;
 }

 // ADR-0159 B6 item (B): no deviceMutex() lock here. A lock was needed when
 // getCublasHandle() returned one handle shared by every thread on a device
 // (LaunchContext::_contexts[e], one per device); cuBLAS handles are now
 // thread-local -- CublasHelper::handle() returns a per-(thread,device) handle
 // (tl_cublas), so the race a lock would guard no longer exists. Checked for
 // other shared state reached in this scope: the cuBLAS-Lt algorithm cache
 // (tl_ltAlgoCache) and the cast-cache scopes (castSideA/castSideB) are
 // thread_local; the cublasLtMatmulDesc_t/cublasLtMatmulPreference_t objects
 // built in the Lt path below are stack-local, created and destroyed per
 // call. None of it needs a mutex.
 auto handle = reinterpret_cast<cublasHandle_t*>(A->getContext()->getCublasHandle());
 auto stream = A->getContext()->getCudaStream();


  // N107: Skip cublasSetStream + workspace when DSP gap stream already configured.
  // The gap loop's CublasGapStreamGuard sets the cuBLAS handle stream+workspace once
  // at gap-loop start. Skipping here eliminates 2 cuBLAS host-API calls × 91 matmuls/step.
  // Also preserve the preconfigured handle throughout the outer composite-capture
  // scope. Native gaps can run before the first cudaStreamBeginCapture; resetting
  // the handle there sends GEMMs to the array context stream while the following
  // gap kernels use the composite stream, creating an intra-gap data race.
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (!tl_cublasGapStreamReady && !DebugHelper::inCaptureRegion() && DebugHelper::currentCaptureStream() == nullptr) {
    status = cublasSetStream_v2(*handle, *stream);
    if (status != CUBLAS_STATUS_SUCCESS) {
      std::string msg = "MmulHelper::mmulMxM cuda failed [cublasSetStream]; Error code: [" + std::to_string(status) + "]";
      THROW_EXCEPTION(msg.c_str());
    }
    reapplyCublasWorkspace(*handle);
  }

 if (!typeDouble && !typeFloat && !typeHalf && !typeBfloat && !typeIntFloat && !typeHalfFloat && !typeBfloatFloat) {
   dim3 dims = getMMulDims(C->lengthOf(),DataTypeUtils::sizeOf(cType));
   // beta reads C, so C's current values must reach the device first.
   NDArray::prepareSpecialUse({C}, {effA, effB, beta != 0.0 ? C : nullptr});
   // effAType, not aType: the buffers passed below are effA/effB (post mixed-precision
   // upcast), and needsZeroSeededOuterProduct can now route a K == 1 HALF-upcast-to-FLOAT32
   // case here too (typeFloat forced off above) where aType (A's pre-upcast dtype, HALF)
   // would mismatch the actual FLOAT32 buffers and reinterpret them as the narrower type.
   BUILD_SINGLE_SELECTOR_THRICE(effAType, usualGemm,
                                (dims.x, dims.y, dims.z, stream, effA->specialBuffer(),
                                 effA->specialShapeInfo(), effB->specialBuffer(), effB->specialShapeInfo(), C->specialBuffer(),
                                 C->specialShapeInfo(), 0, 1, 0, 1, 0, 1, alpha, beta),
                                SD_NUMERIC_TYPES)
   NDArray::registerSpecialUse({C}, {effA, effB});

 } else {
   std::vector<NDArray*> toDelete;

   NDArray *pA(const_cast<NDArray*>(effA)), *pB(const_cast<NDArray*>(effB)), *pC(const_cast<NDArray*>(C));

   bool aMcont = M == 1 || effA->strideAt(0) == 1;
   bool aKcont = K == 1 || effA->strideAt(1) == 1;
   bool bKcont = K == 1 || effB->strideAt(0) == 1;
   bool bNcont = N == 1 || effB->strideAt(1) == 1;
   bool cMcont = M == 1 || C->strideAt(0) == 1;
   bool cNcont = N == 1 || C->strideAt(1) == 1;

   // One cuBLASLt attempt over (ltA, ltB, ltC), which buildRowMajorLtDescriptors
   // reads as row-major (C^T = B^T x A^T, B passed first). The Lt descriptors use
   // the effective types effAType/effBType (post-upcast): after a HALF upcast the
   // buffers hold FLOAT32 data, which Lt told CUDA_R_16F would read as HALF. A DSP
   // matmul epilogue offer for C (MatmulEpilogueBinding.h) is admitted against
   // cublasLtEpilogueProfile and recorded only after Lt launched it; when Lt does
   // not run, the members execute as their own ops.
   const auto launchLt = [&](NDArray* ltA, NDArray* ltB, NDArray* ltC, bool ltTransA, bool ltTransB,
                             bool ltBColMajor = false) {
     cudaDataType ltAType = CUDA_R_32F, ltBType = CUDA_R_32F, ltCType = CUDA_R_32F;
     sdToCudaDataType(effAType, ltAType);
     sdToCudaDataType(effBType, ltBType);
     sdToCudaDataType(cType, ltCType);
     kernelspec::EpilogueClaim ltClaim;
     cublasLtEpilogue_t ltEpilogue = CUBLASLT_EPILOGUE_DEFAULT;
     const int ltEpilogueMembers =
         claimCublasLtEpilogue(C, ltA, ltB, ltC, M, N, K, alpha, beta, ltClaim, ltEpilogue);
     const void* ltBiasPtr = nullptr;
     int64_t ltBiasBytes = 0;
     if (ltEpilogueMembers > 0) {
       std::vector<NDArray*> biasReads{ltClaim.bias};
       NDArray::prepareSpecialUse({}, biasReads);
       ltBiasPtr = ltClaim.bias->specialBuffer();
       ltBiasBytes = ltClaim.bias->lengthOf() * ltClaim.bias->sizeOfT();
       NDArray::registerSpecialUse({}, biasReads);
     }
     if (!tryLtMatmul(effA, effB, C, alpha, beta, ltA, ltB, ltC, M, N, K, ltTransA, ltTransB, ltAType, ltBType,
                      ltCType, ltEpilogue, ltBiasPtr, ltBiasBytes, ltBColMajor))
       return false;
     if (ltEpilogueMembers > 0) kernelspec::consumeEpilogue(C, ltEpilogueMembers);
     return true;
   };

   // Dense row-major A and C with either row-major or column-major (transposed) B
   // are buildRowMajorLtDescriptors' operands as they are, so Lt writes C itself --
   // which claimCublasLtEpilogue requires (pC == C).
   // The column-major paths below copy a c-order C with M > 1 to f-order, after
   // which no epilogue can be claimed, so for such operands this attempt runs
   // before that copy and is their only Lt attempt.
   const bool bRowMajorLt = ltRowMajorDense(effB, K, N);
   const bool bColMajorLt = !bRowMajorLt && ltColMajorDense(effB, K, N);
   const bool rowMajorLt = ltRowMajorDense(effA, M, K) && (bRowMajorLt || bColMajorLt) && ltRowMajorDense(C, M, N);
   if (rowMajorLt) {
     NDArray::prepareSpecialUse({C}, {effA, effB, beta != 0.0 ? C : nullptr});
     if (launchLt(effA, effB, C, !aMcont, !bKcont, bColMajorLt)) {
       NDArray::registerSpecialUse({C}, {effA, effB});
       deleteTemporary(castA);
       deleteTemporary(castB);
       return C;
     }
   }

   if (!aMcont && !aKcont) {
     pA = effA->dup('f');
     toDelete.push_back(pA);
     aMcont = true;
   }
   if (!bKcont && !bNcont) {
     pB = effB->dup('f');
     toDelete.push_back(pB);
     bKcont = true;
   }

   // When C is row-major (!cMcont, C->strideAt(1) == 1, C->strideAt(0) >= N), compute
   // C^T = alpha * B^T * A^T + beta * C^T directly in column-major cuBLAS instead of
   // copying C to F-order (pC = C->dup('f')) and assigning back. This avoids O(M*N)
   // temporary allocations per matmul (e.g. 478 MB across 210 prefill matmuls during
   // CUDA graph capture, exhausting tl_captureWorkspace) and eliminates the transpose copy.
   bool useRowMajorGemm = false;
   cublasOperation_t rowOpB = CUBLAS_OP_N;
   cublasOperation_t rowOpA = CUBLAS_OP_N;
   int rowLdb = 0;
   int rowLda = 0;
   int rowLdc = 0;
   if (!cMcont && (N == 1 || C->strideAt(1) == 1) && C->strideAt(0) >= N) {
     bool bRowOk = false;
     if ((N == 1 || pB->strideAt(1) == 1) && (K == 1 || pB->strideAt(0) >= N)) {
       rowOpB = CUBLAS_OP_N;
       rowLdb = static_cast<int>(K == 1 ? N : pB->strideAt(0));
       bRowOk = true;
     } else if ((K == 1 || pB->strideAt(0) == 1) && (N == 1 || pB->strideAt(1) >= K)) {
       rowOpB = CUBLAS_OP_T;
       rowLdb = static_cast<int>(N == 1 ? K : pB->strideAt(1));
       bRowOk = true;
     }
     bool aRowOk = false;
     if ((K == 1 || pA->strideAt(1) == 1) && (M == 1 || pA->strideAt(0) >= K)) {
       rowOpA = CUBLAS_OP_N;
       rowLda = static_cast<int>(M == 1 ? K : pA->strideAt(0));
       aRowOk = true;
     } else if ((M == 1 || pA->strideAt(0) == 1) && (K == 1 || pA->strideAt(1) >= M)) {
       rowOpA = CUBLAS_OP_T;
       rowLda = static_cast<int>(K == 1 ? M : pA->strideAt(1));
       aRowOk = true;
     }
     if (bRowOk && aRowOk) {
       useRowMajorGemm = true;
       rowLdc = static_cast<int>(C->strideAt(0));
     }
   }

   if (!cMcont && !useRowMajorGemm) {
     pC = C->dup('f');
     toDelete.push_back(pC);
     cMcont = true;
   }

   const bool transA = !aMcont;
   const bool transB = !bKcont;

   const int lda = (aMcont && aKcont) ? M : transA ? pA->strideAt(0) : pA->strideAt(1);
   const int ldb = (bKcont && bNcont) ? K : transB ? pB->strideAt(0) : pB->strideAt(1);
   const int ldc = (cMcont && cNcont) ? M : pC->strideAt(1);

   const cublasOperation_t transAblas = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
   const cublasOperation_t transBblas = transB ? CUBLAS_OP_T : CUBLAS_OP_N;

   NDArray::prepareSpecialUse({pC}, {pA, pB, beta != 0.0 ? pC : nullptr});

   // cuBLAS Lt for the operands above (a copy where one was dense neither way):
   // the decoder logits projection [1,K] x [K,N] -> [1,N] fast path, or an
   // epilogue claim. Skipped when the row-major attempt already ran for them,
   // or when pC is row-major (direct row-major cublasGemmEx handles it below).
   if (!rowMajorLt && !useRowMajorGemm && launchLt(pA, pB, pC, transA, transB)) {
     NDArray::registerSpecialUse({pC}, {pA, pB});
     if (C != pC) C->assign(pC);
     for (int i = toDelete.size() - 1; i >= 0; --i) deleteTemporary(toDelete[i]);
     deleteTemporary(castA);
     deleteTemporary(castB);
     return C;
   }

   // Decode-phase projections are dominated by row-vector GEMMs [1,K] x [K,N].
   // Map the row-major problem to cuBLAS's column-major view as [N,K] x [K,1] = [N,1]
   // so the library can use a better algorithm than the generic m=1, n=N path.
   // Use stride-based contiguity check instead of ews() which is deprecated/unreliable.
   // ews() returns 0 for arrays created by DSP pre-allocation even when strides are contiguous.
   const bool aContiguous = shape::strideDescendingCAscendingF(pA->shapeInfo());
   const bool cContiguous = shape::strideDescendingCAscendingF(pC->shapeInfo());
   const bool bRowFast = transB && (N == 1 || pB->strideAt(1) == 1) && (K == 1 || pB->strideAt(0) >= N);
   const bool bColFast = !transB && (K == 1 || pB->strideAt(0) == 1) && (N == 1 || pB->strideAt(1) >= K);
   const bool rowVectorFastPath =
       !useRowMajorGemm && M == 1 && !transA && (bRowFast || bColFast) &&
       aContiguous && cContiguous;

   const int gemmM = useRowMajorGemm ? N : M;
   const int gemmN = useRowMajorGemm ? M : N;
   NDArray* gemmA = useRowMajorGemm ? pB : pA;
   NDArray* gemmB = useRowMajorGemm ? pA : pB;
   const cublasOperation_t gemmTransA = useRowMajorGemm ? rowOpB : transAblas;
   const cublasOperation_t gemmTransB = useRowMajorGemm ? rowOpA : transBblas;
   const int gemmLda = useRowMajorGemm ? rowLdb : lda;
   const int gemmLdb = useRowMajorGemm ? rowLda : ldb;
   const int gemmLdc = useRowMajorGemm ? rowLdc : ldc;

   // When tl_cublasLtDisabled is true (deterministic cuBLAS for DSP modes),
   // use CUBLAS_GEMM_DEFAULT — under CUBLAS_PEDANTIC_MATH (set by
   // platformBeginExecution), DEFAULT selects deterministic non-tensor-core
   // algorithms that produce identical results inside/outside CUDA graph
   // capture. ALGO0 silently produces zeros for FP16 input with no
   // workspace on some GPUs. DEFAULT + PEDANTIC_MATH is the supported
   // combination for deterministic results across all precisions.
   // When tl_cublasLtDisabled is false, use CUBLAS_GEMM_DEFAULT_TENSOR_OP
   // for performance (standard execution outside DSP).
   const cublasGemmAlgo_t gemmAlgo = tl_cublasLtDisabled
       ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;

   if (rowVectorFastPath && (typeDouble || typeFloat || typeHalf || typeBfloat || typeHalfFloat || typeBfloatFloat)) {
     const cublasOperation_t opBFast = bColFast ? CUBLAS_OP_T : CUBLAS_OP_N;
     const int ldaFast = bColFast
         ? static_cast<int>(N == 1 ? K : pB->strideAt(1))
         : static_cast<int>(K == 1 ? N : pB->strideAt(0));
     const int ldbFast = K;
     const int ldcFast = N;

     const bool alignedRowVec16 =
         ((reinterpret_cast<uintptr_t>(pA->specialBuffer()) & 15u) == 0) &&
         ((reinterpret_cast<uintptr_t>(pB->specialBuffer()) & 15u) == 0);
     const bool useDenseGemv128 =
         bColFast && alpha == 1.0 && beta == 0.0 && alignedRowVec16 &&
         K >= 256 && (K & 7) == 0 && (ldaFast & 7) == 0 && N >= 2048 &&
         (typeHalfFloat || typeBfloatFloat || ((typeHalf || typeBfloat) && N <= 8192));

     if (useDenseGemv128) {
       cudaStream_t gemvStream = *stream;
       if (DebugHelper::currentCaptureStream() != nullptr) {
         gemvStream = DebugHelper::currentCaptureStream();
       } else if (tl_cublasGapStreamReady) {
         cublasGetStream_v2(*handle, &gemvStream);
       }
       const dim3 gemvGrid(static_cast<unsigned int>((N + 3) / 4), 1, 1);
       const dim3 gemvBlock(128, 1, 1);
#if defined(HAS_FLOAT16)
       if (typeHalfFloat) {
         denseRowVecGemv128Kernel<float16, float><<<gemvGrid, gemvBlock, 0, gemvStream>>>(
             static_cast<const float16*>(pA->specialBuffer()),
             static_cast<const float16*>(pB->specialBuffer()),
             static_cast<float*>(pC->specialBuffer()),
             N, K, ldaFast);
       } else if (typeHalf) {
         denseRowVecGemv128Kernel<float16, float16><<<gemvGrid, gemvBlock, 0, gemvStream>>>(
             static_cast<const float16*>(pA->specialBuffer()),
             static_cast<const float16*>(pB->specialBuffer()),
             static_cast<float16*>(pC->specialBuffer()),
             N, K, ldaFast);
       } else
#endif
#if defined(HAS_BFLOAT16)
       if (typeBfloatFloat) {
         denseRowVecGemv128Kernel<bfloat16, float><<<gemvGrid, gemvBlock, 0, gemvStream>>>(
             static_cast<const bfloat16*>(pA->specialBuffer()),
             static_cast<const bfloat16*>(pB->specialBuffer()),
             static_cast<float*>(pC->specialBuffer()),
             N, K, ldaFast);
       } else if (typeBfloat) {
         denseRowVecGemv128Kernel<bfloat16, bfloat16><<<gemvGrid, gemvBlock, 0, gemvStream>>>(
             static_cast<const bfloat16*>(pA->specialBuffer()),
             static_cast<const bfloat16*>(pB->specialBuffer()),
             static_cast<bfloat16*>(pC->specialBuffer()),
             N, K, ldaFast);
       } else
#endif
       {
         status = CUBLAS_STATUS_NOT_SUPPORTED;
       }
     } else if (typeDouble) {
       getCublasScalars()->alphaD = alpha;
       getCublasScalars()->betaD  = beta;
       status = cublasGemmEx(*handle, opBFast, CUBLAS_OP_N, N, 1, K, &getCublasScalars()->alphaD,
                            pB->specialBuffer(), CUDA_R_64F, ldaFast,
                            pA->specialBuffer(), CUDA_R_64F, ldbFast,
                            &getCublasScalars()->betaD, pC->specialBuffer(), CUDA_R_64F, ldcFast,
                            CUBLAS_COMPUTE_64F, gemmAlgo);
     } else if (typeFloat) {
       getCublasScalars()->alphaF = static_cast<float>(alpha);
       getCublasScalars()->betaF  = static_cast<float>(beta);
       status = cublasGemmEx(*handle, opBFast, CUBLAS_OP_N, N, 1, K, &getCublasScalars()->alphaF,
                            pB->specialBuffer(), CUDA_R_32F, ldaFast,
                            pA->specialBuffer(), CUDA_R_32F, ldbFast,
                            &getCublasScalars()->betaF, pC->specialBuffer(), CUDA_R_32F, ldcFast,
                            CUBLAS_COMPUTE_32F, gemmAlgo);
     } else if (typeHalf) {
       // Use GemmEx with FP32 accumulation for row-vector path (decode phase).
       // cublasHgemm accumulates in FP16 — catastrophic for K=1024 transformer matmuls.
       getCublasScalars()->alphaF = static_cast<float>(alpha);
       getCublasScalars()->betaF  = static_cast<float>(beta);
       status = cublasGemmEx(*handle, opBFast, CUBLAS_OP_N, N, 1, K, &getCublasScalars()->alphaF,
                             pB->specialBuffer(), CUDA_R_16F, ldaFast,
                             pA->specialBuffer(), CUDA_R_16F, ldbFast,
                             &getCublasScalars()->betaF,
                             pC->specialBuffer(), CUDA_R_16F, ldcFast,
                             CUBLAS_COMPUTE_32F, gemmAlgo);
     } else if (typeBfloat) {
       getCublasScalars()->alphaF = static_cast<float>(alpha);
       getCublasScalars()->betaF  = static_cast<float>(beta);
       status = cublasGemmEx(*handle, opBFast, CUBLAS_OP_N, N, 1, K, &getCublasScalars()->alphaF,
                             pB->specialBuffer(), CUDA_R_16BF, ldaFast,
                             pA->specialBuffer(), CUDA_R_16BF, ldbFast,
                             &getCublasScalars()->betaF,
                             pC->specialBuffer(), CUDA_R_16BF, ldcFast,
                             CUBLAS_COMPUTE_32F, gemmAlgo);
     } else if (typeHalfFloat) {
       // HALF inputs with FP32 output, row-vector fast path
       getCublasScalars()->alphaF = static_cast<float>(alpha);
       getCublasScalars()->betaF  = static_cast<float>(beta);
       status = cublasGemmEx(*handle, opBFast, CUBLAS_OP_N,
                             N, 1, K, &getCublasScalars()->alphaF,
                             pB->specialBuffer(), CUDA_R_16F, ldaFast,
                             pA->specialBuffer(), CUDA_R_16F, ldbFast,
                             &getCublasScalars()->betaF,
                             pC->specialBuffer(), CUDA_R_32F, ldcFast,
                             CUBLAS_COMPUTE_32F, gemmAlgo);
     } else if (typeBfloatFloat) {
       // BFLOAT16 inputs with FP32 output, row-vector fast path
       getCublasScalars()->alphaF = static_cast<float>(alpha);
       getCublasScalars()->betaF  = static_cast<float>(beta);
       status = cublasGemmEx(*handle, opBFast, CUBLAS_OP_N,
                             N, 1, K, &getCublasScalars()->alphaF,
                             pB->specialBuffer(), CUDA_R_16BF, ldaFast,
                             pA->specialBuffer(), CUDA_R_16BF, ldbFast,
                             &getCublasScalars()->betaF,
                             pC->specialBuffer(), CUDA_R_32F, ldcFast,
                             CUBLAS_COMPUTE_32F, gemmAlgo);
     }
   } else if (typeDouble) {
     getCublasScalars()->alphaD = alpha;
     getCublasScalars()->betaD  = beta;
     status = cublasGemmEx(*handle, gemmTransA, gemmTransB, gemmM, gemmN, K, &getCublasScalars()->alphaD,
                          gemmA->specialBuffer(), CUDA_R_64F, gemmLda,
                          gemmB->specialBuffer(), CUDA_R_64F, gemmLdb,
                          &getCublasScalars()->betaD, pC->specialBuffer(), CUDA_R_64F, gemmLdc,
                          CUBLAS_COMPUTE_64F, gemmAlgo);
   } else if (typeFloat) {
     getCublasScalars()->alphaF = static_cast<float>(alpha);
     getCublasScalars()->betaF  = static_cast<float>(beta);
     status = cublasGemmEx(*handle, gemmTransA, gemmTransB, gemmM, gemmN, K, &getCublasScalars()->alphaF,
                          gemmA->specialBuffer(), CUDA_R_32F, gemmLda,
                          gemmB->specialBuffer(), CUDA_R_32F, gemmLdb,
                          &getCublasScalars()->betaF, pC->specialBuffer(), CUDA_R_32F, gemmLdc,
                          CUBLAS_COMPUTE_32F, gemmAlgo);
   } else if (typeHalf) {
     // Use GemmEx with FP32 accumulation instead of cublasHgemm (FP16 accumulation).
     // cublasHgemm accumulates dot products in FP16, causing catastrophic precision loss
     // for large K (e.g., K=1024 in transformer matmuls). FP32 accumulation matches CPU.
     getCublasScalars()->alphaF = static_cast<float>(alpha);
     getCublasScalars()->betaF  = static_cast<float>(beta);
     status = cublasGemmEx(*handle, gemmTransA, gemmTransB, gemmM, gemmN, K, &getCublasScalars()->alphaF,
                           gemmA->specialBuffer(), CUDA_R_16F, gemmLda,
                           gemmB->specialBuffer(), CUDA_R_16F, gemmLdb,
                           &getCublasScalars()->betaF,
                           pC->specialBuffer(), CUDA_R_16F, gemmLdc,
                           CUBLAS_COMPUTE_32F, gemmAlgo);
   } else if (typeBfloat) {
     getCublasScalars()->alphaF = static_cast<float>(alpha);
     getCublasScalars()->betaF = static_cast<float>(beta);
     status = cublasGemmEx(*handle, gemmTransA, gemmTransB, gemmM, gemmN, K, &getCublasScalars()->alphaF,
                          gemmA->specialBuffer(), CUDA_R_16BF, gemmLda,
                          gemmB->specialBuffer(), CUDA_R_16BF, gemmLdb,
                          &getCublasScalars()->betaF, pC->specialBuffer(), CUDA_R_16BF, gemmLdc,
                          CUBLAS_COMPUTE_32F, gemmAlgo);
   } else if (typeIntFloat) {
     getCublasScalars()->alphaF = static_cast<float>(alpha);
     getCublasScalars()->betaF  = static_cast<float>(beta);
     status = cublasGemmEx(*handle, gemmTransA, gemmTransB, gemmM, gemmN, K, &getCublasScalars()->alphaF,
                           gemmA->specialBuffer(), CUDA_R_8I, gemmLda,
                           gemmB->specialBuffer(), CUDA_R_8I, gemmLdb,
                           &getCublasScalars()->betaF, pC->specialBuffer(), CUDA_R_32F, gemmLdc,
                           CUBLAS_COMPUTE_32F, gemmAlgo);
   } else if (typeHalfFloat) {
     getCublasScalars()->alphaF = static_cast<float>(alpha);
     getCublasScalars()->betaF  = static_cast<float>(beta);
     status = cublasGemmEx(*handle, gemmTransA, gemmTransB, gemmM, gemmN, K, &getCublasScalars()->alphaF,
                           gemmA->specialBuffer(), CUDA_R_16F, gemmLda,
                           gemmB->specialBuffer(), CUDA_R_16F, gemmLdb,
                           &getCublasScalars()->betaF, pC->specialBuffer(), CUDA_R_32F, gemmLdc,
                           CUBLAS_COMPUTE_32F, gemmAlgo);
   } else if (typeBfloatFloat) {
     getCublasScalars()->alphaF = static_cast<float>(alpha);
     getCublasScalars()->betaF  = static_cast<float>(beta);
     status = cublasGemmEx(*handle, gemmTransA, gemmTransB, gemmM, gemmN, K, &getCublasScalars()->alphaF,
                           gemmA->specialBuffer(), CUDA_R_16BF, gemmLda,
                           gemmB->specialBuffer(), CUDA_R_16BF, gemmLdb,
                           &getCublasScalars()->betaF, pC->specialBuffer(), CUDA_R_32F, gemmLdc,
                           CUBLAS_COMPUTE_32F, gemmAlgo);
   }

   if (status != CUBLAS_STATUS_SUCCESS) {
     std::string msg = "MmulHelper::mmulMxM cuda failed [cublasGemmEx-general]; Error code: [" + std::to_string(status) + "]";
     THROW_EXCEPTION(msg.c_str());
   }

   NDArray::registerSpecialUse({pC}, {pA, pB});

   if (C != pC) C->assign(pC);

   for (int i = toDelete.size() - 1; i >= 0; --i) deleteTemporary(toDelete[i]);
 }

 // CUDA kernels and cuBLAS consume cast operands asynchronously.
 deleteTemporary(castA);
 deleteTemporary(castB);

 return C;
}////////////////////////////////////////////////////////////////////////////
// MXN x N = M
NDArray* MmulHelper::mmulMxV(NDArray* A, NDArray* X, NDArray* Y, const double alpha, const double beta,
                            const char outOrder) {
 LongType xLenDim, yLenDim(0);

 if (A->rankOf() != 2) THROW_EXCEPTION("MmulHelper::mmulMxV cuda: rank of A array is not equal 2 !");
 if (!shape::isCommonVector(X->shapeInfo(), xLenDim))
   THROW_EXCEPTION("MmulHelper::mmulMxV cuda: X array must be vector !");

 const auto M = A->sizeAt(0);
 const auto N = A->sizeAt(1);

 if (Y != nullptr && !shape::isCommonVector(Y->shapeInfo(), yLenDim))
   THROW_EXCEPTION("MmulHelper::mmulMxV cuda: Y array must be vector !");
 if (X->lengthOf() != N) THROW_EXCEPTION("MmulHelper::mmulMxV cuda: X vector has wrong length !");
 if (Y != nullptr && Y->lengthOf() != M)
   THROW_EXCEPTION("MmulHelper::mmulMxV cuda: Y array has wrong length !");

 std::vector<LongType> yShape = {M};
 if (Y == nullptr)
   Y = new NDArray(outOrder, yShape, ops::helpers::matmulOutputType(A->dataType(), X->dataType()),
                   A->getContext());

 if (Y->isEmpty()) return Y;

 // A matrix whose storage type is not the vector's: the mixed GEMV reads it in place instead of
 // widening it.
 if (ops::helpers::mixedGemvApplies(A->dataType(), X->dataType(), Y->dataType())) {
   mixedGemv(A->getContext(), A, X, Y,
             {M, N, A->strideAt(0), A->strideAt(1), X->strideAt(xLenDim), Y->strideAt(yLenDim)}, alpha, beta);
   return Y;
 }

 const int incy = Y->strideAt(yLenDim);

 const int major = sd::env_deviceCapabilityMajor(AffinityManager::currentDeviceId());

 // Mixed float storage took the mixed GEMV above, so A and X share a type here or one of them
 // is an integer type.
 const auto aType = A->dataType();
 const auto xType = X->dataType();
 const auto yType = Y->dataType();
 const int incx = X->strideAt(xLenDim);

 const bool AX(aType == xType), AY(aType == yType), AXY(AX && AY);

 // See MmulHelper::mmulMxM's needsZeroSeededOuterProduct (same ADR-0131
 // contract). For GEMV the contraction dimension is N (A is [M,N], X has length N), so an
 // N == 1, beta == 0 GEMV is the same (+0) * (-0) outer-product degenerate case. Force the
 // same-type cuBLAS paths (cublasDgemv/cublasSgemv) off so the fallback further below
 // (BUILD_SINGLE_SELECTOR_THRICE -> usualGemv) runs instead. typeHalfFloat (HALF x HALF ->
 // FLOAT32) is forced off as well, so it takes the mixed-storage path below, which widens A and
 // X exactly to FLOAT32 (cublasGemmEx's own 32F compute type) and reaches usualGemv's +0 seed.
 const bool needsZeroSeededOuterProduct = N == 1 && beta == 0.0 && alpha != 0.0;
 // Delegation off (SD_BLAS_FALLBACK or BlasHelper::ThreadDelegationOff, as in mmulMxM) keeps cuBLAS off too:
 // usualGemv runs, and HALF x HALF -> FLOAT32 widens through the mixed-storage path below.
 const bool vendorSameType = !sd::blasDelegationOff() && !needsZeroSeededOuterProduct;

 const bool typeDouble = AXY && aType == DOUBLE && vendorSameType;
 const bool typeFloat = AXY && aType == FLOAT32 && vendorSameType;
 // cublasGemmEx takes X and Y as [N,1] and [M,1] matrices, so both must be contiguous.
 const bool typeHalfFloat = AX && aType == HALF && yType == FLOAT32 && major >= 6 && incx == 1 && incy == 1
                            && vendorSameType;

 // usualGemv reads and writes A, X and Y through one element type, so a mix that no cuBLAS
 // path covers is computed in one type and assigned into Y, as in mmulMxM. This runs
 // before the device lock, which the same-type call takes itself.
 if (!AXY && !typeHalfFloat) {
   const DataType computeType = ops::helpers::mixedGemmComputeType(aType, xType, yType);
   std::vector<NDArray*> owned;
   NDArray* computeA = castForMixedGemm(castSideA(), A, computeType, owned);
   NDArray* computeX = castForMixedGemm(castSideB(), X, computeType, owned);
   NDArray* computeY = castForMixedGemm(castSideB(), Y, computeType, owned);
   mmulMxV(computeA, computeX, computeY, alpha, beta, outOrder);
   if (computeY != Y) Y->assign(computeY);
   for (auto* array : owned) deleteTemporary(array);
   return Y;
 }

 // ADR-0159 B6 item (B): no lock here -- see the matching comment in mmulMxM above (same commit
 // history, same now-thread-local handle, same step-2 shared-state check).
 auto handle = reinterpret_cast<cublasHandle_t*>(A->getContext()->getCublasHandle());
 auto stream = A->getContext()->getCudaStream();

  // N107: Skip cublasSetStream + workspace when DSP gap stream already configured (same as mmulMxM).
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (!tl_cublasGapStreamReady && !DebugHelper::inCaptureRegion() && DebugHelper::currentCaptureStream() == nullptr) {
    status = cublasSetStream_v2(*handle, *stream);
    if (status != CUBLAS_STATUS_SUCCESS) {
      std::string msg = "MmulHelper::mmulMxV cuda failed !; Error code: [" + std::to_string(status) + "]";
      THROW_EXCEPTION(msg.c_str());
    }
    reapplyCublasWorkspace(*handle);
  }

 if (!typeDouble && !typeFloat && !typeHalfFloat) {
   dim3 dims = getGemVDims(M);
   // beta reads Y, so Y's current values must reach the device first.
   NDArray::prepareSpecialUse({Y}, {A, X, beta != 0.0 ? Y : nullptr});

   const int blocksPerGrid = dims.x;
   const int threadsPerBlock = dims.y;
   BUILD_SINGLE_SELECTOR_THRICE(
       xType, usualGemv,
       (blocksPerGrid,threadsPerBlock,stream, A->specialBuffer(), A->specialShapeInfo(), X->specialBuffer(),
        X->specialShapeInfo(), Y->specialBuffer(), Y->specialShapeInfo(), incx, incy, 0, alpha, beta),
       SD_NUMERIC_TYPES)
   NDArray::registerSpecialUse({Y}, {A, X});

 } else {
   NDArray* pA(A);

   bool aMcont = M == 1 || A->strideAt(0) == 1;
   bool aNcont = N == 1 || A->strideAt(1) == 1;

   if (!aMcont && !aNcont) {
     pA = A->dup('f');
     aMcont = true;
   }

   const bool transA = !aMcont;

   const int lda = (aMcont && aNcont) ? M : transA ? pA->strideAt(0) : pA->strideAt(1);

   const cublasOperation_t transAblas = transA ? CUBLAS_OP_T : CUBLAS_OP_N;

   NDArray::prepareSpecialUse({Y}, {pA, X, beta != 0.0 ? Y : nullptr});

   if (typeDouble) {
     getCublasScalars()->alphaD = alpha;
     getCublasScalars()->betaD  = beta;
     status = cublasDgemv(*handle, transAblas, transA ? N : M, transA ? M : N, &getCublasScalars()->alphaD, (double*)pA->specialBuffer(),
                          lda, (double*)X->specialBuffer(), incx, &getCublasScalars()->betaD, (double*)Y->specialBuffer(), incy);
   } else if (typeFloat) {
     getCublasScalars()->alphaF = static_cast<float>(alpha);
     getCublasScalars()->betaF  = static_cast<float>(beta);
     status = cublasSgemv(*handle, transAblas, transA ? N : M, transA ? M : N, &getCublasScalars()->alphaF, (float*)pA->specialBuffer(),
                          lda, (float*)X->specialBuffer(), incx, &getCublasScalars()->betaF, (float*)Y->specialBuffer(), incy);
   } else if (typeHalfFloat) {
     // FP16 GEMV via cublasGemmEx: treat vector X as [N,1] matrix → GEMM [M,N] × [N,1] = [M,1]
     // HALF inputs with FP32 output and FP32 accumulation for precision.
     getCublasScalars()->alphaF = static_cast<float>(alpha);
     getCublasScalars()->betaF  = static_cast<float>(beta);
     // op(A) is the logical [M,N] matrix whichever way A is stored; only gemv takes the
     // stored matrix's dimensions.
     status = cublasGemmEx(*handle, transAblas, CUBLAS_OP_N,
                           M,               // m (rows of op(A))
                           1,               // n = 1 (vector)
                           N,               // k
                           &getCublasScalars()->alphaF,
                           pA->specialBuffer(), CUDA_R_16F, lda,
                           X->specialBuffer(), CUDA_R_16F, N,  // ldb = N (contiguous vector)
                           &getCublasScalars()->betaF,
                           Y->specialBuffer(), CUDA_R_32F, M,    // ldc = M
                           CUBLAS_COMPUTE_32F,
                           tl_cublasLtDisabled ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP);
   }

   if (status != CUBLAS_STATUS_SUCCESS) {
     std::string msg = "MmulHelper::mmulMxV cuda failed !; Error code: [" + std::to_string(status) + "]";
     THROW_EXCEPTION(msg.c_str());
   }

   NDArray::registerSpecialUse({Y}, {pA, X});

   if (pA != A) deleteTemporary(pA);
 }

 return Y;
}////////////////////////////////////////////////////////////////////////////
// (X * Y) = Z[0]
NDArray* MmulHelper::dot(NDArray* X, NDArray* Y, NDArray* Z, const double alpha, const double beta) {
 LongType xLenDim(0), yLenDim(0);

 if (!shape::isCommonVector(X->shapeInfo(), xLenDim))
   THROW_EXCEPTION("MmulHelper::dot cuda: X array must be vector !");
 if (!shape::isCommonVector(Y->shapeInfo(), yLenDim))
   THROW_EXCEPTION("MmulHelper::dot cuda: Y array must be vector !");
 if (Z != nullptr && Z->lengthOf() > 1) {
   THROW_EXCEPTION("MmulHelper::dot: Z array must be scalar !");
 }

 const auto length = X->lengthOf();

 if (Y->lengthOf() != length)
   THROW_EXCEPTION("MmulHelper::dot cuda: lengths of input vectors are different !");

 if (Z == nullptr)
   Z = new NDArray(ops::helpers::matmulOutputType(X->dataType(), Y->dataType()), X->getContext());

 // usualDot reads and writes X, Y and Z through X's element type, so mixed storage is
 // computed in one type and assigned into Z, as in mmulMxM.
 if (Y->dataType() != X->dataType() || Z->dataType() != X->dataType()) {
   const DataType computeType = ops::helpers::mixedGemmComputeType(X->dataType(), Y->dataType(), Z->dataType());
   std::vector<NDArray*> owned;
   NDArray* computeX = castForMixedGemm(castSideA(), X, computeType, owned);
   NDArray* computeY = castForMixedGemm(castSideB(), Y, computeType, owned);
   NDArray* computeZ = castForMixedGemm(castSideB(), Z, computeType, owned);
   dot(computeX, computeY, computeZ, alpha, beta);
   if (computeZ != Z) Z->assign(computeZ);
   for (auto* array : owned) deleteTemporary(array);
   return Z;
 }

 const LongType incx = X->strideAt(xLenDim);
 const LongType incy = Y->strideAt(yLenDim);

 const auto xType = X->dataType();
 const auto yType = Y->dataType();
 const auto zType = Z->dataType();

 if (!X->isActualOnDeviceSide()) X->syncToDevice();
 if (!Y->isActualOnDeviceSide()) Y->syncToDevice();
 if (!Z->isActualOnDeviceSide()) Z->syncToDevice();

 cudaStream_t* stream = X->getContext()->getCudaStream();

 dim3 dims = getMMulDims(length,DataTypeUtils::sizeOf(zType));

 NDArray::prepareSpecialUse({Z}, {X, Y});


 BUILD_SINGLE_SELECTOR_THRICE(xType, usualDot,
                              (dims, stream, length, alpha, X->specialBuffer(), incx,
                               Y->specialBuffer(), incy, beta, Z->specialBuffer()),
                              SD_NUMERIC_TYPES);

 NDArray::registerSpecialUse({Z}, {X, Y});
 // Don't sync - let CUDA operations run asynchronously

 return Z;
}
///////////////////////////////////////////////////////////////////
NDArray* MmulHelper::mmulNxN(NDArray* A, NDArray* B, NDArray* C, double alpha, double beta,
                            const char outOrder) {
 const LongType aRank = A->rankOf();
 const LongType bRank = B->rankOf();

 // input ranks validation
 if (aRank > bRank && bRank != 2) {
   THROW_EXCEPTION("MmulHelper::mmulNxN: rank of B array should be equal 2 !");
 }
 else if (bRank > aRank && aRank != 2) {
   THROW_EXCEPTION("MmulHelper::mmulNxN: rank of A array should be equal 2 !");
 }
 else if (aRank == bRank) {
   for (int i = 0; i < aRank - 2; ++i)
     if (A->sizeAt(i) != B->sizeAt(i))
       THROW_EXCEPTION(
           "MmulHelper::mmulNxN: shapes of A and B arrays are not suitable for matrix multiplication !");
 }

 if (A->sizeAt(-1) != B->sizeAt(-2)) {
   THROW_EXCEPTION("MmulHelper::mmulNxN: shapes of A and B arrays are not suitable for matrix multiplication !");
 }
 // validation of C array
 auto* cExpectedShapePtr = aRank > bRank ? A->getShapeAsVector() : B->getShapeAsVector();
 std::vector<LongType> cExpectedShape = *cExpectedShapePtr;
 delete cExpectedShapePtr;
 cExpectedShape[cExpectedShape.size() - 2] = A->sizeAt(-2);
 cExpectedShape[cExpectedShape.size() - 1] = B->sizeAt(-1);

 if (C != nullptr) {
   if (!C->isSameShape(cExpectedShape))
     THROW_EXCEPTION("MmulHelper::mmulNxN: shape of C array is not suitable for AxB matrix multiplication !");
 } else
   C = new NDArray(outOrder, cExpectedShape, ops::helpers::matmulOutputType(A->dataType(), B->dataType()),
                   A->getContext());

 if (C->isEmpty()) return C;

 // Try cuBLAS strided batch GEMM first for 3D tensors - much faster than custom kernel
 if (aRank == 3 && bRank == 3) {
   if (tryBlasStridedBatched(A, B, C, alpha, beta)) {
     return C;
   }
 }

 // Mixed-precision path: when A and B have different types, the batchedGemm
 // custom kernel can't handle it (BUILD_SINGLE_SELECTOR_THRICE assumes all
 // types match). Reshape higher-rank A to 2D and delegate to mmulMxM, which
 // normalizes mixed FLOAT32/HALF and FLOAT32/DOUBLE inputs before cuBLAS.
 // Folding A's batch into rows needs one B shared by every batch, so B must be 2D.
 if (bRank == 2 && A->dataType() != B->dataType()) {
   const auto aType = A->dataType();
   const auto bType = B->dataType();
   const bool isMixedHalfFloat = ((aType == FLOAT32 && bType == HALF) || (aType == HALF && bType == FLOAT32));
   const bool isMixedDoubleFloat = ((aType == DOUBLE && bType == FLOAT32) || (aType == FLOAT32 && bType == DOUBLE));
   const bool isMixedDoubleHalf = ((aType == DOUBLE && bType == HALF) || (aType == HALF && bType == DOUBLE));

   if (isMixedHalfFloat || isMixedDoubleFloat || isMixedDoubleHalf) {
     // For [B0, B1, ..., M, K] × [K, N], reshape A to [B0*B1*...*M, K] (2D),
     // call mmulMxM, then result is [B0*B1*...*M, N] which we reshape to C's shape.
     // This works because each row of A is independently multiplied by B.
     // A and C must fold their rows in the same order, so both are reshaped in logical 'c'
     // order; reshape returns a view when the strides allow one and a copy otherwise.
     const LongType K = A->sizeAt(-1);
     const LongType N = B->sizeAt(-1);

     // Compute total rows = product of all dims except last
     LongType totalRows = 1;
     for (int i = 0; i < aRank - 1; ++i) {
       totalRows *= A->sizeAt(i);
     }

     // Reshape A to 2D [totalRows, K]
     std::vector<LongType> a2dShape = {totalRows, K};
     NDArray* a2d = A->reshape('c', a2dShape, false);
     NDArray* effA2d = a2d;
     NDArray* b2d = B;
     NDArray* effB2d = b2d;

     // During graph capture, decoder projections frequently reuse the same
     // activation tensor across multiple matmuls (for example q/k/v and gate/up).
     // Reuse the first casted HALF buffer for repeated sources, but still
     // advance the cache index so warmup and capture consume buffers in the
     // same order.
     if (tl_graphExecutionActive) {
       if (aType == FLOAT32 && bType == HALF) {
         CastCacheSide& sideA = castSideA();
         auto reuseIt = sideA.captureCastReuse.find(A);
         if (reuseIt != sideA.captureCastReuse.end()) {
           if (sideA.index < sideA.cache.size()) sideA.index++;
           effA2d = reuseIt->second;
         } else if (sideA.index < sideA.cache.size()
                    && sideA.cache[sideA.index]->dataType() == HALF
                    && sideA.cache[sideA.index]->isSameShape(a2d)) {
           NDArray* cached = sideA.cache[sideA.index++];
           cached->assign(a2d);
           sideA.captureCastReuse.emplace(A, cached);
           effA2d = cached;
         }
       } else if (aType == HALF && bType == FLOAT32) {
         CastCacheSide& sideB = castSideB();
         auto reuseIt = sideB.captureCastReuse.find(B);
         if (reuseIt != sideB.captureCastReuse.end()) {
           if (sideB.index < sideB.cache.size()) sideB.index++;
           effB2d = reuseIt->second;
         } else if (sideB.index < sideB.cache.size()
                    && sideB.cache[sideB.index]->dataType() == HALF
                    && sideB.cache[sideB.index]->isSameShape(b2d)) {
           NDArray* cached = sideB.cache[sideB.index++];
           cached->assign(b2d);
           sideB.captureCastReuse.emplace(B, cached);
           effB2d = cached;
         }
       }
     }

     // Reshape C to 2D [totalRows, N]
     std::vector<LongType> c2dShape = {totalRows, N};
     NDArray* c2d = C->reshape('c', c2dShape, false);

     mmulMxM(effA2d, effB2d, c2d, alpha, beta, c2d->ordering());

     const bool cCopied = c2d->getDataBuffer() != C->getDataBuffer();
     if (cCopied) {
       // C has no 'c' view of its folded rows, so the product went to a copy. Write it back
       // through a view of the copy in C's own shape, which keeps the row order.
       std::vector<LongType>* cShape = C->getShapeAsVector();
       NDArray* unfolded = c2d->reshape('c', *cShape, false);
       delete cShape;
       C->assign(unfolded);
       delete unfolded;
     }
     // Copies are retired behind the stream that still reads them; views only drop their wrapper.
     if (a2d->getDataBuffer() != A->getDataBuffer())
       deleteTemporary(a2d);
     else
       delete a2d;
     if (cCopied)
       deleteTemporary(c2d);
     else
       delete c2d;

     return C;
   }
 }

 // Every other mixed storage (BFLOAT16, a batched B, or a C of another type) would be
 // read and written by batchedGemm with A's element size. Compute it in one type, as
 // mmulMxM does, and assign the result into C.
 if (B->dataType() != A->dataType() || C->dataType() != A->dataType()) {
   const DataType computeType = ops::helpers::mixedGemmComputeType(A->dataType(), B->dataType(), C->dataType());
   std::vector<NDArray*> owned;
   NDArray* computeA = castForMixedGemm(castSideA(), A, computeType, owned);
   NDArray* computeB = castForMixedGemm(castSideB(), B, computeType, owned);
   NDArray* computeC = castForMixedGemm(castSideB(), C, computeType, owned);
   mmulNxN(computeA, computeB, computeC, alpha, beta, outOrder);
   if (computeC != C) C->assign(computeC);
   for (auto* array : owned) deleteTemporary(array);
   return C;
 }

 const LongType cRank = C->rankOf();

 const LongType aMaxis(aRank - 2), aKaxis(aRank - 1), bKaxis(bRank - 2), bNaxis(bRank - 1), cMaxis(cRank - 2),
     cNaxis(cRank - 1);

 const int threadsPerBlock = SD_MAX_NUM_THREADS / 8;
 const int blocksPerGrid = (C->lengthOf() + threadsPerBlock - 1) / threadsPerBlock;
 const int sharedMem = threadsPerBlock * sizeof(LongType) * (aRank + bRank + cRank) + 128;

 PointersManager manager(A->getContext(), "MmulHelper::mmulNxN");

 const LongType *aBatchDims(nullptr), *bBatchDims(nullptr), *cBatchDims(nullptr);

 std::vector<LongType> aDimsVec = {aMaxis,aKaxis};
 std::vector<LongType> *aDims = ShapeUtils::evalDimsToExclude(aRank, 2,aDimsVec.data());

 std::vector<LongType> bDimsVec = {bKaxis, bNaxis};
 std::vector<LongType> *bDims =  ShapeUtils::evalDimsToExclude(bRank,2, bDimsVec.data());


 std::vector<LongType> cDimsVec = {cMaxis, cNaxis};
 std::vector<LongType> *cDims = ShapeUtils::evalDimsToExclude(cRank, cDimsVec.size(),cDimsVec.data());
 if (aRank > 2)
   aBatchDims = reinterpret_cast<LongType*>(manager.replicatePointer(
       aDims->data(), (aRank - 2) * sizeof(LongType)));
 if (bRank > 2)
   bBatchDims = reinterpret_cast<LongType*>(manager.replicatePointer(
       bDims->data(), (bRank - 2) * sizeof(LongType)));
 if (cRank > 2)
   cBatchDims = reinterpret_cast<LongType*>(manager.replicatePointer(
       cDims->data(), (cRank - 2) * sizeof(LongType)));

 // beta reads C, so C's current values must reach the device first.
 NDArray::prepareSpecialUse({C}, {A, B, beta != 0.0 ? C : nullptr});
 BUILD_SINGLE_SELECTOR_THRICE(
     A->dataType(), batchedGemm,
     (blocksPerGrid, threadsPerBlock, sharedMem, A->getContext()->getCudaStream(), A->specialBuffer(),
      A->specialShapeInfo(), B->specialBuffer(), B->specialShapeInfo(), C->specialBuffer(), C->specialShapeInfo(),
      aBatchDims, bBatchDims, cBatchDims, aMaxis, aKaxis, bKaxis, bNaxis, cMaxis, cNaxis, alpha, beta),
     SD_NUMERIC_TYPES)
 NDArray::registerSpecialUse({C}, {A, B});
 // Don't sync explicitly - manager destructor handles it if needed

 delete aDims;
 delete bDims;
 delete cDims;

 return C;
}

//////////////////////////////////////////////////////////////////////////
// cuBLAS Strided Batch GEMM - most efficient for contiguous batched data on GPU
// Uses cublasSgemmStridedBatched/cublasDgemmStridedBatched/cublasHgemmStridedBatched
// This avoids kernel launch overhead for each batch element
// Supports 2D [M, K], 3D [batch, M, K], and
// 4D [batch0, batch1, M, K] tensors.
//////////////////////////////////////////////////////////////////////////
bool MmulHelper::tryBlasStridedBatched(NDArray* A, NDArray* B, NDArray* C,
                                        double alpha, double beta,
                                        bool transA, bool transB) {
  // Map row-major transpose requests directly onto the swapped column-major
  // cuBLAS operands. This avoids materializing asynchronous permute+dup temporaries
  // whose storage could otherwise be recycled while GEMM is still reading it.

  const int aRank = A->rankOf();
  const int bRank = B->rankOf();
  const int cRank = C->rankOf();

  // Handle 2D, 3D, and 4D tensors with matching ranks. Rank-2 is the
  // batch-count-1 case and is especially important for transpose requests:
  // keeping the transpose in cuBLAS avoids an asynchronous permute+dup
  // temporary between a producer kernel and GEMM.
  if (aRank != bRank || bRank != cRank ||
      (aRank != 2 && aRank != 3 && aRank != 4)) {
    return false;
  }
  // A vendor GEMM, off under delegation off as in mmulMxM (the host's hasStridedBatchGEMM declines the same way):
  // every caller then runs the in-house batched kernel.
  if (sd::blasDelegationOff()) return false;

  const auto xType = A->dataType();
  const auto yType = B->dataType();
  const auto zType = C->dataType();

  // Types must match for cuBLAS strided batched
  if (xType != yType || yType != zType) {
    return false;
  }

  // Only float, double, and half supported
  if (xType != DataType::FLOAT32 && xType != DataType::DOUBLE && xType != DataType::HALF) {
    return false;
  }

  // Validate buffers
  if (A->specialBuffer() == nullptr || B->specialBuffer() == nullptr || C->specialBuffer() == nullptr) {
    return false;
  }

  // For 4D tensors, flatten the first two batch dimensions. The stored
  // row/column sizes remain distinct from logical M/K/N when a transpose is requested.
  const LongType aRows = A->sizeAt(-2);
  const LongType aCols = A->sizeAt(-1);
  const LongType bRows = B->sizeAt(-2);
  const LongType bCols = B->sizeAt(-1);
  const LongType M = transA ? aCols : aRows;
  const LongType K = transA ? aRows : aCols;
  const LongType kFromB = transB ? bCols : bRows;
  const LongType N = transB ? bRows : bCols;
  LongType batchSize;

  if (aRank == 2) {
    batchSize = 1;
  } else if (aRank == 3) {
    if (A->sizeAt(0) != B->sizeAt(0) || A->sizeAt(0) != C->sizeAt(0)) {
      return false;
    }
    batchSize = A->sizeAt(0);
  } else {  // aRank == 4
    if (A->sizeAt(0) != B->sizeAt(0) || A->sizeAt(1) != B->sizeAt(1) ||
        A->sizeAt(0) != C->sizeAt(0) || A->sizeAt(1) != C->sizeAt(1)) {
      return false;
    }
    batchSize = A->sizeAt(0) * A->sizeAt(1);
  }

  if (M <= 0 || K <= 0 || N <= 0 || batchSize <= 0 || K != kFromB) {
    return false;
  }

  // ADR-0131: a K == 1, beta == 0 batch is a batch of outer products, which cuBLAS stores as the
  // raw scaled product (-0) instead of the native +0-seeded sum (mmulMxM's
  // needsZeroSeededOuterProduct). Decline so the caller reaches the zero-seeded in-house kernels.
  if (K == 1 && beta == 0.0 && alpha != 0.0) {
    return false;
  }

  // Check C dimensions match expected output
  if (C->sizeAt(-2) != M || C->sizeAt(-1) != N) {
    return false;
  }

  // cuBLAS is column-major, so we need to check for compatible memory layouts
  // For row-major [..., M, K]: stride[-1]=1, stride[-2]=K
  // We'll use the trick: C = A*B in row-major is equivalent to C^T = B^T * A^T in col-major
  // So we swap A and B and compute B * A instead

  // Check the stored row-major layout, independent of logical transposition.
  const bool aRowMajor = (A->strideAt(-1) == 1) && (A->strideAt(-2) == aCols);
  const bool bRowMajor = (B->strideAt(-1) == 1) && (B->strideAt(-2) == bCols);
  const bool cRowMajor = (C->strideAt(-1) == 1) && (C->strideAt(-2) == N);

  if (!aRowMajor || !bRowMajor || !cRowMajor) {
    return false;
  }

  // Calculate strides for batched operation
  // For 3D: stride between batches is stride[0]
  // For 4D: stride between batches is stride[1] (stride within b0), and we need contiguous b0*b1
  long long strideA, strideB, strideC;

  if (aRank == 2) {
    // Strides are ignored by cuBLAS when batchSize == 1, but valid matrix
    // extents keep the call well-defined and make this path equivalent to GEMM.
    strideA = aRows * aCols;
    strideB = bRows * bCols;
    strideC = M * N;
  } else if (aRank == 3) {
    const LongType expectedStrideA = aRows * aCols;
    const LongType expectedStrideB = bRows * bCols;
    const LongType expectedStrideC = M * N;

    if (A->strideAt(0) < expectedStrideA || B->strideAt(0) < expectedStrideB || C->strideAt(0) < expectedStrideC) {
      return false;
    }

    strideA = A->strideAt(0);
    strideB = B->strideAt(0);
    strideC = C->strideAt(0);
  } else {  // aRank == 4
    // For 4D, we need the stride between individual batch elements
    // Each batch element is M*K for A, K*N for B, M*N for C
    const LongType expectedStrideA = aRows * aCols;
    const LongType expectedStrideB = bRows * bCols;
    const LongType expectedStrideC = M * N;

    // Check that the 4D tensor is laid out as contiguous batches
    // stride[1] should be M*K (stride between b1 elements)
    // stride[0] should be b1*M*K (stride between b0 elements)
    // cuBLAS addresses flattened batch element f = i0 * b1 + i1 at f * stride, which equals the
    // operand's own i0 * stride(0) + i1 * stride(1) only when the two batch axes collapse:
    // stride(0) == b1 * stride(1), or an axis of extent 1 whose stride never multiplies a
    // nonzero index. A view sliced along b1 out of a larger parent (stride(0) wider than
    // b1 * stride(1)) is no single cuBLAS batch; declining lets the caller materialize it.
    auto collapsedBatchStride = [](NDArray* x, LongType& stride) {
      const LongType b0 = x->sizeAt(0);
      const LongType b1 = x->sizeAt(1);
      if (b1 == 1) {
        stride = x->strideAt(0);
        return true;
      }
      if (b0 == 1 || x->strideAt(0) == b1 * x->strideAt(1)) {
        stride = x->strideAt(1);
        return true;
      }
      return false;
    };
    LongType batchStrideA = 0, batchStrideB = 0, batchStrideC = 0;
    if (!collapsedBatchStride(A, batchStrideA) || !collapsedBatchStride(B, batchStrideB) ||
        !collapsedBatchStride(C, batchStrideC)) {
      return false;
    }
    if (batchStrideA < expectedStrideA || batchStrideB < expectedStrideB || batchStrideC < expectedStrideC) {
      return false;
    }

    strideA = batchStrideA;
    strideB = batchStrideB;
    strideC = batchStrideC;
  }

  // Get cuBLAS handle
  auto handle = reinterpret_cast<cublasHandle_t*>(A->getContext()->getCublasHandle());
  auto stream = A->getContext()->getCudaStream();
  // Skip cublasSetStream during both an active graph capture and its outer
  // composite scope (see mmulMxM comment above).
  if (!DebugHelper::inCaptureRegion() && DebugHelper::currentCaptureStream() == nullptr) {
    cublasSetStream(*handle, *stream);
  }
  reapplyCublasWorkspace(*handle);

  // beta reads C, so C's current values must reach the device first.
  NDArray::prepareSpecialUse({C}, {A, B, beta != 0.0 ? C : nullptr});

  cudaStream_t intendedStream = stream != nullptr ? *stream : nullptr;
  cudaStream_t handleStream = intendedStream;
  cublasMath_t handleMathMode = CUBLAS_DEFAULT_MATH;
  cublasPointerMode_t handlePointerMode = CUBLAS_POINTER_MODE_HOST;
  cublasAtomicsMode_t handleAtomicsMode = CUBLAS_ATOMICS_NOT_ALLOWED;
  cublasStatus_t status;
  const cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t opA = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
  const int ldB = static_cast<int>(bCols);
  const int ldA = static_cast<int>(aCols);

  // cuBLAS sees each row-major operand as its column-major transpose.
  // Compute C^T = op(B)^T * op(A)^T by swapping operands and mirroring
  // each requested row-major transpose into the corresponding cuBLAS op.

  int activeMmulFpOrdinal = -1;
  // The handle-state reads below are diagnostic probes, not execution
  // requirements. Keep them completely off the production path: live DSP gaps
  // execute 90 matmuls per SmolDocling token, so querying four cuBLAS handle
  // properties for every GEMM materially reduces steady-state throughput.
  if (!tl_graphExecutionActive && DSP_DIAG_ENABLED(MEMORY)) {
    if (cublasGetStream(*handle, &handleStream) != CUBLAS_STATUS_SUCCESS) {
      handleStream = intendedStream;
    }
    cublasGetMathMode(*handle, &handleMathMode);
    cublasGetPointerMode(*handle, &handlePointerMode);
    cublasGetAtomicsMode(*handle, &handleAtomicsMode);
    activeMmulFpOrdinal = graph::recordActiveMmulFingerprintTriplet(
        DSP_BUF(A), static_cast<size_t>(A->lengthOf()) * A->sizeOfT(),
        DSP_BUF(B), static_cast<size_t>(B->lengthOf()) * B->sizeOfT(),
        DSP_BUF(C), static_cast<size_t>(C->lengthOf()) * C->sizeOfT(),
        intendedStream, handleStream,
        static_cast<int>(handleMathMode), static_cast<int>(handlePointerMode),
        static_cast<int>(handleAtomicsMode), CublasHelper::inDeterministicWindow(),
        tl_cublasLtDisabled, tl_cublasWorkspacePtr, tl_cublasWorkspaceSize);
    if (activeMmulFpOrdinal == 1 || activeMmulFpOrdinal == 3 ||
        activeMmulFpOrdinal == 5 || activeMmulFpOrdinal == 7) {
      const void* alphaPtr = xType == DataType::DOUBLE
          ? static_cast<const void*>(&getCublasScalars()->alphaD)
          : static_cast<const void*>(&getCublasScalars()->alphaF);
      const void* betaPtr = xType == DataType::DOUBLE
          ? static_cast<const void*>(&getCublasScalars()->betaD)
          : static_cast<const void*>(&getCublasScalars()->betaF);
      DSP_DIAG(MEMORY,
               "BUF_FP_MMUL_ARGS ordinal=%d cublasHandle=%p rank=%d M=%lld N=%lld K=%lld batch=%lld strideA=%lld strideB=%lld strideC=%lld transA=%d transB=%d opA=%d opB=%d ldA=%d ldB=%d alpha=%.17g beta=%.17g alphaPtr=%p betaPtr=%p",
               activeMmulFpOrdinal, (void*)*handle, aRank,
               static_cast<long long>(M), static_cast<long long>(N), static_cast<long long>(K),
               static_cast<long long>(batchSize), strideA, strideB, strideC,
               static_cast<int>(transA), static_cast<int>(transB),
               static_cast<int>(opA), static_cast<int>(opB), ldA, ldB,
               alpha, beta, alphaPtr, betaPtr);
    }
  }

  if (xType == DataType::DOUBLE) {
    getCublasScalars()->alphaD = alpha;
    getCublasScalars()->betaD  = beta;
    status = cublasDgemmStridedBatched(
        *handle,
        opB, opA,
        N, M, K,  // Swapped M,N for row-major
        &getCublasScalars()->alphaD,
        reinterpret_cast<const double*>(B->specialBuffer()), ldB, strideB,
        reinterpret_cast<const double*>(A->specialBuffer()), ldA, strideA,
        &getCublasScalars()->betaD,
        reinterpret_cast<double*>(C->specialBuffer()), N, strideC,
        batchSize);
  } else if (xType == DataType::FLOAT32) {
    getCublasScalars()->alphaF = static_cast<float>(alpha);
    getCublasScalars()->betaF  = static_cast<float>(beta);
    status = cublasSgemmStridedBatched(
        *handle,
        opB, opA,
        N, M, K,  // Swapped M,N for row-major
        &getCublasScalars()->alphaF,
        reinterpret_cast<const float*>(B->specialBuffer()), ldB, strideB,
        reinterpret_cast<const float*>(A->specialBuffer()), ldA, strideA,
        &getCublasScalars()->betaF,
        reinterpret_cast<float*>(C->specialBuffer()), N, strideC,
        batchSize);
  } else if (xType == DataType::HALF) {
    // Use GemmStridedBatchedEx with FP32 accumulation instead of cublasHgemmStridedBatched.
    // FP16 accumulation is catastrophic for K=64-1024 in multi-head attention matmuls.
    getCublasScalars()->alphaF = static_cast<float>(alpha);
    getCublasScalars()->betaF  = static_cast<float>(beta);
    status = cublasGemmStridedBatchedEx(
        *handle,
        opB, opA,
        N, M, K,
        &getCublasScalars()->alphaF,
        B->specialBuffer(), CUDA_R_16F, ldB, strideB,
        A->specialBuffer(), CUDA_R_16F, ldA, strideA,
        &getCublasScalars()->betaF,
        C->specialBuffer(), CUDA_R_16F, N, strideC,
        batchSize,
        CUBLAS_COMPUTE_32F,
        tl_cublasLtDisabled ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  } else {
    NDArray::registerSpecialUse({C}, {A, B});
    return false;
  }

  if (status != CUBLAS_STATUS_SUCCESS) {
    NDArray::registerSpecialUse({C}, {A, B});
    return false;
  }

  if (!tl_graphExecutionActive) {
    graph::recordActiveMmulOutputFingerprint(
        activeMmulFpOrdinal, DSP_BUF(C),
        static_cast<size_t>(C->lengthOf()) * C->sizeOfT(), handleStream);
  }

  NDArray::registerSpecialUse({C}, {A, B});
  // Don't sync - let CUDA operations run asynchronously

  return true;
}

} // namespace sd
