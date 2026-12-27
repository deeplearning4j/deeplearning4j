/* ******************************************************************************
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

#include <ops/declarable/helpers/broadcastableFused.h>
#include <helpers/DebugHelper.h>
#include <execution/cuda/LaunchDims.h>
#include <math/templatemath.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstring>

namespace sd {
namespace ops {
namespace helpers {

//////////////////////////////////////////////////////////////////////////
// CUDA kernel implementations for same-shape contiguous operations.
// Every index is 64-bit: blockIdx.x * blockDim.x in unsigned int wraps past 2^32 threads.
// Fast path uses 128-bit uint4 vectorized loads/stores (8x 16-bit or 4x 32-bit elements per
// transaction) with hardware packed __hadd2/__hsub2/__hmul2 for FP16/BF16 (IEEE round-to-nearest-
// even, 100% bit-exact with FP32-promoted scalar arithmetic) and 6 CTAs/SM occupancy.

template <typename T>
SD_KERNEL __launch_bounds__(256, 6) static void addContiguousKernel(const void* vx, const void* vy, void* vz, sd::LongType len) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);

  const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;

  if constexpr (sizeof(T) == 2 || sizeof(T) == 4) {
    constexpr sd::LongType kVec = static_cast<sd::LongType>(16 / sizeof(T));
    if (len >= kVec &&
        ((reinterpret_cast<uintptr_t>(vx) | reinterpret_cast<uintptr_t>(vy) |
          reinterpret_cast<uintptr_t>(vz)) & 15u) == 0u) {
      const sd::LongType vecLen = len / kVec;
      const uint4* xVec = reinterpret_cast<const uint4*>(vx);
      const uint4* yVec = reinterpret_cast<const uint4*>(vy);
      uint4* zVec = reinterpret_cast<uint4*>(vz);
      const uintptr_t xAddr = reinterpret_cast<uintptr_t>(vx);
      const uintptr_t yAddr = reinterpret_cast<uintptr_t>(vy);
      const uintptr_t zAddr = reinterpret_cast<uintptr_t>(vz);
      const size_t totalBytes = static_cast<size_t>(len) * sizeof(T);
      auto exactOrDisjoint = [&](uintptr_t a, uintptr_t b) -> bool {
        if (a == b) return true;
        return (a > b) ? ((a - b) >= totalBytes) : ((b - a) >= totalBytes);
      };
      const bool aliased = (vx == vz) || (vy == vz);
      // Only use streaming __ldcs/__stcs when each operand is >= 16 MiB (working set >= 48 MiB,
      // exceeding GB10's 24 MiB L2). Smaller intermediates (128 KiB - 16 MiB) are immediately
      // consumed by the next op and must stay write-allocated in L2 rather than evicted-first.
      const bool streamLarge = (vecLen >= 1048576LL) && exactOrDisjoint(xAddr, zAddr) && exactOrDisjoint(yAddr, zAddr);
#if defined(HAS_FLOAT16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
      if constexpr (std::is_same<T, float16>::value) {
        if (streamLarge) {
          for (sd::LongType i = tid; i < vecLen; i += step) {
            const uint4 rx = __ldcs(xVec + i);
            const uint4 ry = __ldcs(yVec + i);
            const __half2 r0 = __hadd2(*reinterpret_cast<const __half2*>(&rx.x), *reinterpret_cast<const __half2*>(&ry.x));
            const __half2 r1 = __hadd2(*reinterpret_cast<const __half2*>(&rx.y), *reinterpret_cast<const __half2*>(&ry.y));
            const __half2 r2 = __hadd2(*reinterpret_cast<const __half2*>(&rx.z), *reinterpret_cast<const __half2*>(&ry.z));
            const __half2 r3 = __hadd2(*reinterpret_cast<const __half2*>(&rx.w), *reinterpret_cast<const __half2*>(&ry.w));
            uint4 out;
            out.x = *reinterpret_cast<const uint32_t*>(&r0);
            out.y = *reinterpret_cast<const uint32_t*>(&r1);
            out.z = *reinterpret_cast<const uint32_t*>(&r2);
            out.w = *reinterpret_cast<const uint32_t*>(&r3);
            __stcs(zVec + i, out);
          }
        } else {
          for (sd::LongType i = tid; i < vecLen; i += step) {
            const uint4 rx = aliased ? xVec[i] : __ldg(xVec + i);
            const uint4 ry = aliased ? yVec[i] : __ldg(yVec + i);
            const __half2 r0 = __hadd2(*reinterpret_cast<const __half2*>(&rx.x), *reinterpret_cast<const __half2*>(&ry.x));
            const __half2 r1 = __hadd2(*reinterpret_cast<const __half2*>(&rx.y), *reinterpret_cast<const __half2*>(&ry.y));
            const __half2 r2 = __hadd2(*reinterpret_cast<const __half2*>(&rx.z), *reinterpret_cast<const __half2*>(&ry.z));
            const __half2 r3 = __hadd2(*reinterpret_cast<const __half2*>(&rx.w), *reinterpret_cast<const __half2*>(&ry.w));
            uint4 out;
            out.x = *reinterpret_cast<const uint32_t*>(&r0);
            out.y = *reinterpret_cast<const uint32_t*>(&r1);
            out.z = *reinterpret_cast<const uint32_t*>(&r2);
            out.w = *reinterpret_cast<const uint32_t*>(&r3);
            zVec[i] = out;
          }
        }
        for (sd::LongType j = vecLen * kVec + tid; j < len; j += step) z[j] = x[j] + y[j];
        return;
      }
#endif
#if defined(HAS_BFLOAT16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      if constexpr (std::is_same<T, bfloat16>::value) {
        if (streamLarge) {
          for (sd::LongType i = tid; i < vecLen; i += step) {
            const uint4 rx = __ldcs(xVec + i);
            const uint4 ry = __ldcs(yVec + i);
            const __nv_bfloat162 r0 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rx.x), *reinterpret_cast<const __nv_bfloat162*>(&ry.x));
            const __nv_bfloat162 r1 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rx.y), *reinterpret_cast<const __nv_bfloat162*>(&ry.y));
            const __nv_bfloat162 r2 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rx.z), *reinterpret_cast<const __nv_bfloat162*>(&ry.z));
            const __nv_bfloat162 r3 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rx.w), *reinterpret_cast<const __nv_bfloat162*>(&ry.w));
            uint4 out;
            out.x = *reinterpret_cast<const uint32_t*>(&r0);
            out.y = *reinterpret_cast<const uint32_t*>(&r1);
            out.z = *reinterpret_cast<const uint32_t*>(&r2);
            out.w = *reinterpret_cast<const uint32_t*>(&r3);
            __stcs(zVec + i, out);
          }
        } else {
          for (sd::LongType i = tid; i < vecLen; i += step) {
            const uint4 rx = aliased ? xVec[i] : __ldg(xVec + i);
            const uint4 ry = aliased ? yVec[i] : __ldg(yVec + i);
            const __nv_bfloat162 r0 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rx.x), *reinterpret_cast<const __nv_bfloat162*>(&ry.x));
            const __nv_bfloat162 r1 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rx.y), *reinterpret_cast<const __nv_bfloat162*>(&ry.y));
            const __nv_bfloat162 r2 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rx.z), *reinterpret_cast<const __nv_bfloat162*>(&ry.z));
            const __nv_bfloat162 r3 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rx.w), *reinterpret_cast<const __nv_bfloat162*>(&ry.w));
            uint4 out;
            out.x = *reinterpret_cast<const uint32_t*>(&r0);
            out.y = *reinterpret_cast<const uint32_t*>(&r1);
            out.z = *reinterpret_cast<const uint32_t*>(&r2);
            out.w = *reinterpret_cast<const uint32_t*>(&r3);
            zVec[i] = out;
          }
        }
        for (sd::LongType j = vecLen * kVec + tid; j < len; j += step) z[j] = x[j] + y[j];
        return;
      }
#endif
      if constexpr (std::is_same<T, float>::value) {
        const float4* xf = reinterpret_cast<const float4*>(vx);
        const float4* yf = reinterpret_cast<const float4*>(vy);
        float4* zf = reinterpret_cast<float4*>(vz);
        if (streamLarge) {
          for (sd::LongType i = tid; i < vecLen; i += step) {
            const float4 a = __ldcs(xf + i);
            const float4 b = __ldcs(yf + i);
            __stcs(zf + i, make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w));
          }
        } else if (vecLen <= 0x7fffffffLL) {
          const uint32_t vlen32 = static_cast<uint32_t>(vecLen);
          const uint32_t step32 = static_cast<uint32_t>(step);
          for (uint32_t i = static_cast<uint32_t>(tid); i < vlen32; i += step32) {
            const float4 a = aliased ? xf[i] : __ldg(xf + i);
            const float4 b = aliased ? yf[i] : __ldg(yf + i);
            zf[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
          }
        } else {
          for (sd::LongType i = tid; i < vecLen; i += step) {
            const float4 a = aliased ? xf[i] : __ldg(xf + i);
            const float4 b = aliased ? yf[i] : __ldg(yf + i);
            zf[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
          }
        }
        for (sd::LongType j = vecLen * kVec + tid; j < len; j += step) z[j] = x[j] + y[j];
        return;
      }
      union Vec128 {
        uint4 u4;
        T v[kVec];
        SD_DEVICE Vec128() {}
        SD_DEVICE ~Vec128() {}
      };
      if (streamLarge) {
        for (sd::LongType i = tid; i < vecLen; i += step) {
          Vec128 x0, y0, z0;
          x0.u4 = __ldcs(xVec + i);
          y0.u4 = __ldcs(yVec + i);
          #pragma unroll
          for (int k = 0; k < static_cast<int>(kVec); ++k) {
            z0.v[k] = x0.v[k] + y0.v[k];
          }
          __stcs(zVec + i, z0.u4);
        }
      } else {
        for (sd::LongType i = tid; i < vecLen; i += step) {
          Vec128 x0, y0, z0;
          x0.u4 = aliased ? xVec[i] : __ldg(xVec + i);
          y0.u4 = aliased ? yVec[i] : __ldg(yVec + i);
          #pragma unroll
          for (int k = 0; k < static_cast<int>(kVec); ++k) {
            z0.v[k] = x0.v[k] + y0.v[k];
          }
          zVec[i] = z0.u4;
        }
      }
      for (sd::LongType j = vecLen * kVec + tid; j < len; j += step) {
        z[j] = x[j] + y[j];
      }
      return;
    }
  }

  for (sd::LongType i = tid; i < len; i += step) {
    z[i] = x[i] + y[i];
  }
}

template <typename T>
SD_KERNEL __launch_bounds__(256, 6) static void subtractContiguousKernel(const void* vx, const void* vy, void* vz, sd::LongType len) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);

  const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;

  if constexpr (sizeof(T) == 2 || sizeof(T) == 4) {
    constexpr sd::LongType kVec = static_cast<sd::LongType>(16 / sizeof(T));
    if (len >= kVec &&
        ((reinterpret_cast<uintptr_t>(vx) | reinterpret_cast<uintptr_t>(vy) |
          reinterpret_cast<uintptr_t>(vz)) & 15u) == 0u) {
      const sd::LongType vecLen = len / kVec;
      const uint4* xVec = reinterpret_cast<const uint4*>(vx);
      const uint4* yVec = reinterpret_cast<const uint4*>(vy);
      uint4* zVec = reinterpret_cast<uint4*>(vz);
      const bool aliased = (vx == vz) || (vy == vz);
#if defined(HAS_FLOAT16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
      if constexpr (std::is_same<T, float16>::value) {
        for (sd::LongType i = tid; i < vecLen; i += step) {
          const uint4 rx = aliased ? xVec[i] : __ldg(xVec + i);
          const uint4 ry = aliased ? yVec[i] : __ldg(yVec + i);
          const __half2 r0 = __hsub2(*reinterpret_cast<const __half2*>(&rx.x), *reinterpret_cast<const __half2*>(&ry.x));
          const __half2 r1 = __hsub2(*reinterpret_cast<const __half2*>(&rx.y), *reinterpret_cast<const __half2*>(&ry.y));
          const __half2 r2 = __hsub2(*reinterpret_cast<const __half2*>(&rx.z), *reinterpret_cast<const __half2*>(&ry.z));
          const __half2 r3 = __hsub2(*reinterpret_cast<const __half2*>(&rx.w), *reinterpret_cast<const __half2*>(&ry.w));
          uint4 out;
          out.x = *reinterpret_cast<const uint32_t*>(&r0);
          out.y = *reinterpret_cast<const uint32_t*>(&r1);
          out.z = *reinterpret_cast<const uint32_t*>(&r2);
          out.w = *reinterpret_cast<const uint32_t*>(&r3);
          zVec[i] = out;
        }
        for (sd::LongType j = vecLen * kVec + tid; j < len; j += step) z[j] = x[j] - y[j];
        return;
      }
#endif
#if defined(HAS_BFLOAT16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      if constexpr (std::is_same<T, bfloat16>::value) {
        for (sd::LongType i = tid; i < vecLen; i += step) {
          const uint4 rx = aliased ? xVec[i] : __ldg(xVec + i);
          const uint4 ry = aliased ? yVec[i] : __ldg(yVec + i);
          const __nv_bfloat162 r0 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&rx.x), *reinterpret_cast<const __nv_bfloat162*>(&ry.x));
          const __nv_bfloat162 r1 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&rx.y), *reinterpret_cast<const __nv_bfloat162*>(&ry.y));
          const __nv_bfloat162 r2 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&rx.z), *reinterpret_cast<const __nv_bfloat162*>(&ry.z));
          const __nv_bfloat162 r3 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&rx.w), *reinterpret_cast<const __nv_bfloat162*>(&ry.w));
          uint4 out;
          out.x = *reinterpret_cast<const uint32_t*>(&r0);
          out.y = *reinterpret_cast<const uint32_t*>(&r1);
          out.z = *reinterpret_cast<const uint32_t*>(&r2);
          out.w = *reinterpret_cast<const uint32_t*>(&r3);
          zVec[i] = out;
        }
        for (sd::LongType j = vecLen * kVec + tid; j < len; j += step) z[j] = x[j] - y[j];
        return;
      }
#endif
      if constexpr (std::is_same<T, float>::value) {
        const float4* xf = reinterpret_cast<const float4*>(vx);
        const float4* yf = reinterpret_cast<const float4*>(vy);
        float4* zf = reinterpret_cast<float4*>(vz);
        if (vecLen <= 0x7fffffffLL) {
          const uint32_t vlen32 = static_cast<uint32_t>(vecLen);
          const uint32_t step32 = static_cast<uint32_t>(step);
          for (uint32_t i = static_cast<uint32_t>(tid); i < vlen32; i += step32) {
            const float4 a = aliased ? xf[i] : __ldg(xf + i);
            const float4 b = aliased ? yf[i] : __ldg(yf + i);
            zf[i] = make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
          }
        } else {
          for (sd::LongType i = tid; i < vecLen; i += step) {
            const float4 a = aliased ? xf[i] : __ldg(xf + i);
            const float4 b = aliased ? yf[i] : __ldg(yf + i);
            zf[i] = make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
          }
        }
        for (sd::LongType j = vecLen * kVec + tid; j < len; j += step) z[j] = x[j] - y[j];
        return;
      }
      union Vec128 {
        uint4 u4;
        T v[kVec];
        SD_DEVICE Vec128() {}
        SD_DEVICE ~Vec128() {}
      };
      for (sd::LongType i = tid; i < vecLen; i += step) {
        Vec128 x0, y0, z0;
        x0.u4 = aliased ? xVec[i] : __ldg(xVec + i);
        y0.u4 = aliased ? yVec[i] : __ldg(yVec + i);
        #pragma unroll
        for (int k = 0; k < static_cast<int>(kVec); ++k) {
          z0.v[k] = x0.v[k] - y0.v[k];
        }
        zVec[i] = z0.u4;
      }
      for (sd::LongType j = vecLen * kVec + tid; j < len; j += step) {
        z[j] = x[j] - y[j];
      }
      return;
    }
  }

  for (sd::LongType i = tid; i < len; i += step) {
    z[i] = x[i] - y[i];
  }
}

template <typename T>
SD_KERNEL __launch_bounds__(256, 6) static void multiplyContiguousKernel(const void* vx, const void* vy, void* vz, sd::LongType len) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);

  const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;

  if constexpr (sizeof(T) == 2 || sizeof(T) == 4) {
    constexpr sd::LongType kVec = static_cast<sd::LongType>(16 / sizeof(T));
    if (len >= kVec &&
        ((reinterpret_cast<uintptr_t>(vx) | reinterpret_cast<uintptr_t>(vy) |
          reinterpret_cast<uintptr_t>(vz)) & 15u) == 0u) {
      const sd::LongType vecLen = len / kVec;
      const uint4* xVec = reinterpret_cast<const uint4*>(vx);
      const uint4* yVec = reinterpret_cast<const uint4*>(vy);
      uint4* zVec = reinterpret_cast<uint4*>(vz);
      const uintptr_t xAddr = reinterpret_cast<uintptr_t>(vx);
      const uintptr_t yAddr = reinterpret_cast<uintptr_t>(vy);
      const uintptr_t zAddr = reinterpret_cast<uintptr_t>(vz);
      const size_t totalBytes = static_cast<size_t>(len) * sizeof(T);
      auto exactOrDisjoint = [&](uintptr_t a, uintptr_t b) -> bool {
        if (a == b) return true;
        return (a > b) ? ((a - b) >= totalBytes) : ((b - a) >= totalBytes);
      };
      const bool aliased = (vx == vz) || (vy == vz);
      // Only use streaming __ldcs/__stcs when each operand is >= 16 MiB (working set >= 48 MiB,
      // exceeding GB10's 24 MiB L2). Smaller intermediates (128 KiB - 16 MiB) are immediately
      // consumed by the next op and must stay write-allocated in L2 rather than evicted-first.
      const bool streamLarge = (vecLen >= 1048576LL) && exactOrDisjoint(xAddr, zAddr) && exactOrDisjoint(yAddr, zAddr);
#if defined(HAS_FLOAT16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
      if constexpr (std::is_same<T, float16>::value) {
        if (streamLarge) {
          for (sd::LongType i = tid; i < vecLen; i += step) {
            const uint4 rx = __ldcs(xVec + i);
            const uint4 ry = __ldcs(yVec + i);
            const __half2 r0 = __hmul2(*reinterpret_cast<const __half2*>(&rx.x), *reinterpret_cast<const __half2*>(&ry.x));
            const __half2 r1 = __hmul2(*reinterpret_cast<const __half2*>(&rx.y), *reinterpret_cast<const __half2*>(&ry.y));
            const __half2 r2 = __hmul2(*reinterpret_cast<const __half2*>(&rx.z), *reinterpret_cast<const __half2*>(&ry.z));
            const __half2 r3 = __hmul2(*reinterpret_cast<const __half2*>(&rx.w), *reinterpret_cast<const __half2*>(&ry.w));
            uint4 out;
            out.x = *reinterpret_cast<const uint32_t*>(&r0);
            out.y = *reinterpret_cast<const uint32_t*>(&r1);
            out.z = *reinterpret_cast<const uint32_t*>(&r2);
            out.w = *reinterpret_cast<const uint32_t*>(&r3);
            __stcs(zVec + i, out);
          }
        } else {
          for (sd::LongType i = tid; i < vecLen; i += step) {
            const uint4 rx = aliased ? xVec[i] : __ldg(xVec + i);
            const uint4 ry = aliased ? yVec[i] : __ldg(yVec + i);
            const __half2 r0 = __hmul2(*reinterpret_cast<const __half2*>(&rx.x), *reinterpret_cast<const __half2*>(&ry.x));
            const __half2 r1 = __hmul2(*reinterpret_cast<const __half2*>(&rx.y), *reinterpret_cast<const __half2*>(&ry.y));
            const __half2 r2 = __hmul2(*reinterpret_cast<const __half2*>(&rx.z), *reinterpret_cast<const __half2*>(&ry.z));
            const __half2 r3 = __hmul2(*reinterpret_cast<const __half2*>(&rx.w), *reinterpret_cast<const __half2*>(&ry.w));
            uint4 out;
            out.x = *reinterpret_cast<const uint32_t*>(&r0);
            out.y = *reinterpret_cast<const uint32_t*>(&r1);
            out.z = *reinterpret_cast<const uint32_t*>(&r2);
            out.w = *reinterpret_cast<const uint32_t*>(&r3);
            zVec[i] = out;
          }
        }
        for (sd::LongType j = vecLen * kVec + tid; j < len; j += step) z[j] = x[j] * y[j];
        return;
      }
#endif
#if defined(HAS_BFLOAT16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      if constexpr (std::is_same<T, bfloat16>::value) {
        if (streamLarge) {
          for (sd::LongType i = tid; i < vecLen; i += step) {
            const uint4 rx = __ldcs(xVec + i);
            const uint4 ry = __ldcs(yVec + i);
            const __nv_bfloat162 r0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&rx.x), *reinterpret_cast<const __nv_bfloat162*>(&ry.x));
            const __nv_bfloat162 r1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&rx.y), *reinterpret_cast<const __nv_bfloat162*>(&ry.y));
            const __nv_bfloat162 r2 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&rx.z), *reinterpret_cast<const __nv_bfloat162*>(&ry.z));
            const __nv_bfloat162 r3 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&rx.w), *reinterpret_cast<const __nv_bfloat162*>(&ry.w));
            uint4 out;
            out.x = *reinterpret_cast<const uint32_t*>(&r0);
            out.y = *reinterpret_cast<const uint32_t*>(&r1);
            out.z = *reinterpret_cast<const uint32_t*>(&r2);
            out.w = *reinterpret_cast<const uint32_t*>(&r3);
            __stcs(zVec + i, out);
          }
        } else {
          for (sd::LongType i = tid; i < vecLen; i += step) {
            const uint4 rx = aliased ? xVec[i] : __ldg(xVec + i);
            const uint4 ry = aliased ? yVec[i] : __ldg(yVec + i);
            const __nv_bfloat162 r0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&rx.x), *reinterpret_cast<const __nv_bfloat162*>(&ry.x));
            const __nv_bfloat162 r1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&rx.y), *reinterpret_cast<const __nv_bfloat162*>(&ry.y));
            const __nv_bfloat162 r2 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&rx.z), *reinterpret_cast<const __nv_bfloat162*>(&ry.z));
            const __nv_bfloat162 r3 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&rx.w), *reinterpret_cast<const __nv_bfloat162*>(&ry.w));
            uint4 out;
            out.x = *reinterpret_cast<const uint32_t*>(&r0);
            out.y = *reinterpret_cast<const uint32_t*>(&r1);
            out.z = *reinterpret_cast<const uint32_t*>(&r2);
            out.w = *reinterpret_cast<const uint32_t*>(&r3);
            zVec[i] = out;
          }
        }
        for (sd::LongType j = vecLen * kVec + tid; j < len; j += step) z[j] = x[j] * y[j];
        return;
      }
#endif
      if constexpr (std::is_same<T, float>::value) {
        const float4* xf = reinterpret_cast<const float4*>(vx);
        const float4* yf = reinterpret_cast<const float4*>(vy);
        float4* zf = reinterpret_cast<float4*>(vz);
        if (streamLarge) {
          for (sd::LongType i = tid; i < vecLen; i += step) {
            const float4 a = __ldcs(xf + i);
            const float4 b = __ldcs(yf + i);
            __stcs(zf + i, make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w));
          }
        } else if (vecLen <= 0x7fffffffLL) {
          const uint32_t vlen32 = static_cast<uint32_t>(vecLen);
          const uint32_t step32 = static_cast<uint32_t>(step);
          for (uint32_t i = static_cast<uint32_t>(tid); i < vlen32; i += step32) {
            const float4 a = aliased ? xf[i] : __ldg(xf + i);
            const float4 b = aliased ? yf[i] : __ldg(yf + i);
            zf[i] = make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
          }
        } else {
          for (sd::LongType i = tid; i < vecLen; i += step) {
            const float4 a = aliased ? xf[i] : __ldg(xf + i);
            const float4 b = aliased ? yf[i] : __ldg(yf + i);
            zf[i] = make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
          }
        }
        for (sd::LongType j = vecLen * kVec + tid; j < len; j += step) z[j] = x[j] * y[j];
        return;
      }
      union Vec128 {
        uint4 u4;
        T v[kVec];
        SD_DEVICE Vec128() {}
        SD_DEVICE ~Vec128() {}
      };
      if (streamLarge) {
        for (sd::LongType i = tid; i < vecLen; i += step) {
          Vec128 x0, y0, z0;
          x0.u4 = __ldcs(xVec + i);
          y0.u4 = __ldcs(yVec + i);
          #pragma unroll
          for (int k = 0; k < static_cast<int>(kVec); ++k) {
            z0.v[k] = x0.v[k] * y0.v[k];
          }
          __stcs(zVec + i, z0.u4);
        }
      } else {
        for (sd::LongType i = tid; i < vecLen; i += step) {
          Vec128 x0, y0, z0;
          x0.u4 = aliased ? xVec[i] : __ldg(xVec + i);
          y0.u4 = aliased ? yVec[i] : __ldg(yVec + i);
          #pragma unroll
          for (int k = 0; k < static_cast<int>(kVec); ++k) {
            z0.v[k] = x0.v[k] * y0.v[k];
          }
          zVec[i] = z0.u4;
        }
      }
      for (sd::LongType j = vecLen * kVec + tid; j < len; j += step) {
        z[j] = x[j] * y[j];
      }
      return;
    }
  }

  for (sd::LongType i = tid; i < len; i += step) {
    z[i] = x[i] * y[i];
  }
}

// sd_quotient, as the CPU kernel: integer x / 0 = 0 and MIN / -1 = MIN, where C's / is undefined.
template <typename T>
SD_KERNEL static void divideContiguousKernel(const void* vx, const void* vy, void* vz, sd::LongType len) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);

  const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;

  for (sd::LongType i = tid; i < len; i += step) {
    z[i] = sd::math::sd_quotient<T>(x[i], y[i]);
  }
}

//////////////////////////////////////////////////////////////////////////
// CUDA kernel implementations for 1D broadcast along last dimension

// Vectorized 128-bit helpers (OpKind: 0=Add, 1=Sub, 2=Mul) matching contiguous kernels bit-for-bit.
template <typename T, int OpKind>
static SD_DEVICE SD_INLINE uint4 bfVecBinary128(const uint4 rx, const uint4 ry) {
#if defined(HAS_FLOAT16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
  if constexpr (std::is_same<T, float16>::value) {
    auto apply2 = [](uint32_t a, uint32_t b) -> uint32_t {
      const __half2 ha = *reinterpret_cast<const __half2*>(&a);
      const __half2 hb = *reinterpret_cast<const __half2*>(&b);
      __half2 hr;
      if constexpr (OpKind == 0) hr = __hadd2(ha, hb);
      else if constexpr (OpKind == 1) hr = __hsub2(ha, hb);
      else hr = __hmul2(ha, hb);
      return *reinterpret_cast<const uint32_t*>(&hr);
    };
    uint4 out;
    out.x = apply2(rx.x, ry.x);
    out.y = apply2(rx.y, ry.y);
    out.z = apply2(rx.z, ry.z);
    out.w = apply2(rx.w, ry.w);
    return out;
  }
#endif
#if defined(HAS_BFLOAT16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (std::is_same<T, bfloat16>::value) {
    auto apply2 = [](uint32_t a, uint32_t b) -> uint32_t {
      const __nv_bfloat162 ha = *reinterpret_cast<const __nv_bfloat162*>(&a);
      const __nv_bfloat162 hb = *reinterpret_cast<const __nv_bfloat162*>(&b);
      __nv_bfloat162 hr;
      if constexpr (OpKind == 0) hr = __hadd2(ha, hb);
      else if constexpr (OpKind == 1) hr = __hsub2(ha, hb);
      else hr = __hmul2(ha, hb);
      return *reinterpret_cast<const uint32_t*>(&hr);
    };
    uint4 out;
    out.x = apply2(rx.x, ry.x);
    out.y = apply2(rx.y, ry.y);
    out.z = apply2(rx.z, ry.z);
    out.w = apply2(rx.w, ry.w);
    return out;
  }
#endif
  constexpr int kN = static_cast<int>(16 / sizeof(T));
  const T* xa = reinterpret_cast<const T*>(&rx);
  const T* ya = reinterpret_cast<const T*>(&ry);
  uint4 out;
  T* za = reinterpret_cast<T*>(&out);
  #pragma unroll
  for (int k = 0; k < kN; ++k) {
    if constexpr (OpKind == 0) za[k] = xa[k] + ya[k];
    else if constexpr (OpKind == 1) za[k] = xa[k] - ya[k];
    else za[k] = xa[k] * ya[k];
  }
  return out;
}

template <typename T, int OpKind>
static SD_DEVICE SD_INLINE uint4 bfVecScalar128(const uint4 rx, const T s) {
  uint4 sy;
  if constexpr (sizeof(T) == 2) {
    uint16_t raw;
    memcpy(&raw, &s, 2);
    const uint32_t pair = static_cast<uint32_t>(raw) | (static_cast<uint32_t>(raw) << 16);
    sy.x = pair; sy.y = pair; sy.z = pair; sy.w = pair;
  } else {
    uint32_t raw;
    memcpy(&raw, &s, 4);
    sy.x = raw; sy.y = raw; sy.z = raw; sy.w = raw;
  }
  return bfVecBinary128<T, OpKind>(rx, sy);
}

template <typename T, int OpKind>
static SD_DEVICE SD_INLINE void bf1DLastBody(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);
  const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;
  const sd::LongType totalLen = numRows * lastDim;

  if constexpr (sizeof(T) == 2 || sizeof(T) == 4) {
    constexpr sd::LongType kVec = static_cast<sd::LongType>(16 / sizeof(T));
    if (lastDim >= kVec && (lastDim % kVec) == 0 &&
        ((reinterpret_cast<uintptr_t>(vx) | reinterpret_cast<uintptr_t>(vy) |
          reinterpret_cast<uintptr_t>(vz)) & 15u) == 0u) {
      const sd::LongType vecLen = totalLen / kVec;
      const sd::LongType lastVec = lastDim / kVec;
      const uint4* xVec = reinterpret_cast<const uint4*>(vx);
      const uint4* yVec = reinterpret_cast<const uint4*>(vy);
      uint4* zVec = reinterpret_cast<uint4*>(vz);
      const bool aliased = (vx == vz) || (vy == vz);
      if (vecLen <= 0x7fffffffLL) {
        const uint32_t vlen32 = static_cast<uint32_t>(vecLen);
        const uint32_t step32 = static_cast<uint32_t>(step);
        const uint32_t lvec32 = static_cast<uint32_t>(lastVec);
        if ((lvec32 & (lvec32 - 1u)) == 0u) {
          const uint32_t mask = lvec32 - 1u;
          for (uint32_t i = static_cast<uint32_t>(tid); i < vlen32; i += step32) {
            const uint32_t col = i & mask;
            const uint4 rx = aliased ? xVec[i] : __ldg(xVec + i);
            const uint4 ry = aliased ? yVec[col] : __ldg(yVec + col);
            zVec[i] = bfVecBinary128<T, OpKind>(rx, ry);
          }
        } else {
          for (uint32_t i = static_cast<uint32_t>(tid); i < vlen32; i += step32) {
            const uint32_t col = i % lvec32;
            const uint4 rx = aliased ? xVec[i] : __ldg(xVec + i);
            const uint4 ry = aliased ? yVec[col] : __ldg(yVec + col);
            zVec[i] = bfVecBinary128<T, OpKind>(rx, ry);
          }
        }
      } else {
        for (sd::LongType i = tid; i < vecLen; i += step) {
          const sd::LongType col = i % lastVec;
          const uint4 rx = aliased ? xVec[i] : __ldg(xVec + i);
          const uint4 ry = aliased ? yVec[col] : __ldg(yVec + col);
          zVec[i] = bfVecBinary128<T, OpKind>(rx, ry);
        }
      }
      return;
    }
  }
  if (totalLen <= 0x7fffffffLL) {
    const uint32_t len32 = static_cast<uint32_t>(totalLen);
    const uint32_t step32 = static_cast<uint32_t>(step);
    const uint32_t ldim32 = static_cast<uint32_t>(lastDim);
    for (uint32_t i = static_cast<uint32_t>(tid); i < len32; i += step32) {
      const uint32_t col = i % ldim32;
      if constexpr (OpKind == 0) z[i] = x[i] + y[col];
      else if constexpr (OpKind == 1) z[i] = x[i] - y[col];
      else z[i] = x[i] * y[col];
    }
  } else {
    for (sd::LongType i = tid; i < totalLen; i += step) {
      const sd::LongType col = i % lastDim;
      if constexpr (OpKind == 0) z[i] = x[i] + y[col];
      else if constexpr (OpKind == 1) z[i] = x[i] - y[col];
      else z[i] = x[i] * y[col];
    }
  }
}

template <typename T, int OpKind>
static SD_DEVICE SD_INLINE void bfRowBroadcastBody(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);
  const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;
  const sd::LongType totalLen = numRows * lastDim;

  if constexpr (sizeof(T) == 2 || sizeof(T) == 4) {
    constexpr sd::LongType kVec = static_cast<sd::LongType>(16 / sizeof(T));
    if (lastDim >= kVec && (lastDim % kVec) == 0 &&
        ((reinterpret_cast<uintptr_t>(vx) | reinterpret_cast<uintptr_t>(vz)) & 15u) == 0u) {
      const sd::LongType vecLen = totalLen / kVec;
      const sd::LongType lastVec = lastDim / kVec;
      const uint4* xVec = reinterpret_cast<const uint4*>(vx);
      uint4* zVec = reinterpret_cast<uint4*>(vz);
      const bool aliased = (vx == vz) || (vy == vz);
      if (vecLen <= 0x7fffffffLL) {
        const uint32_t vlen32 = static_cast<uint32_t>(vecLen);
        const uint32_t step32 = static_cast<uint32_t>(step);
        const uint32_t lvec32 = static_cast<uint32_t>(lastVec);
        if ((lvec32 & (lvec32 - 1u)) == 0u) {
          const uint32_t shift = static_cast<uint32_t>(__ffs(static_cast<int>(lvec32)) - 1);
          for (uint32_t i = static_cast<uint32_t>(tid); i < vlen32; i += step32) {
            const uint32_t row = i >> shift;
            const uint4 rx = aliased ? xVec[i] : __ldg(xVec + i);
            zVec[i] = bfVecScalar128<T, OpKind>(rx, y[row]);
          }
        } else {
          for (uint32_t i = static_cast<uint32_t>(tid); i < vlen32; i += step32) {
            const uint32_t row = i / lvec32;
            const uint4 rx = aliased ? xVec[i] : __ldg(xVec + i);
            zVec[i] = bfVecScalar128<T, OpKind>(rx, y[row]);
          }
        }
      } else {
        for (sd::LongType i = tid; i < vecLen; i += step) {
          const sd::LongType row = i / lastVec;
          const uint4 rx = aliased ? xVec[i] : __ldg(xVec + i);
          zVec[i] = bfVecScalar128<T, OpKind>(rx, y[row]);
        }
      }
      return;
    }
  }
  if (totalLen <= 0x7fffffffLL) {
    const uint32_t len32 = static_cast<uint32_t>(totalLen);
    const uint32_t step32 = static_cast<uint32_t>(step);
    const uint32_t ldim32 = static_cast<uint32_t>(lastDim);
    for (uint32_t i = static_cast<uint32_t>(tid); i < len32; i += step32) {
      const uint32_t row = i / ldim32;
      if constexpr (OpKind == 0) z[i] = x[i] + y[row];
      else if constexpr (OpKind == 1) z[i] = x[i] - y[row];
      else z[i] = x[i] * y[row];
    }
  } else {
    for (sd::LongType i = tid; i < totalLen; i += step) {
      const sd::LongType row = i / lastDim;
      if constexpr (OpKind == 0) z[i] = x[i] + y[row];
      else if constexpr (OpKind == 1) z[i] = x[i] - y[row];
      else z[i] = x[i] * y[row];
    }
  }
}

template <typename T>
SD_KERNEL __launch_bounds__(256, 6) static void add1DLastKernel(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  bf1DLastBody<T, 0>(vx, vy, vz, numRows, lastDim);
}

template <typename T>
SD_KERNEL __launch_bounds__(256, 6) static void subtract1DLastKernel(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  bf1DLastBody<T, 1>(vx, vy, vz, numRows, lastDim);
}

template <typename T>
SD_KERNEL __launch_bounds__(256, 6) static void multiply1DLastKernel(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  bf1DLastBody<T, 2>(vx, vy, vz, numRows, lastDim);
}

template <typename T>
SD_KERNEL static void divide1DLastKernel(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);

  const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;

  sd::LongType totalLen = numRows * lastDim;
  if (totalLen <= 0x7fffffffLL) {
    const uint32_t len32 = static_cast<uint32_t>(totalLen);
    const uint32_t step32 = static_cast<uint32_t>(step);
    const uint32_t ldim32 = static_cast<uint32_t>(lastDim);
    for (uint32_t i = static_cast<uint32_t>(tid); i < len32; i += step32) {
      z[i] = sd::math::sd_quotient<T>(x[i], y[i % ldim32]);
    }
  } else {
    for (sd::LongType i = tid; i < totalLen; i += step) {
      sd::LongType col = i % lastDim;
      z[i] = sd::math::sd_quotient<T>(x[i], y[col]);
    }
  }
}

template <typename T>
SD_KERNEL __launch_bounds__(256, 6) static void addRowBroadcastKernel(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  bfRowBroadcastBody<T, 0>(vx, vy, vz, numRows, lastDim);
}

template <typename T>
SD_KERNEL __launch_bounds__(256, 6) static void subtractRowBroadcastKernel(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  bfRowBroadcastBody<T, 1>(vx, vy, vz, numRows, lastDim);
}

template <typename T>
SD_KERNEL __launch_bounds__(256, 6) static void multiplyRowBroadcastKernel(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  bfRowBroadcastBody<T, 2>(vx, vy, vz, numRows, lastDim);
}

template <typename T>
SD_KERNEL static void divideRowBroadcastKernel(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);
  const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;
  const sd::LongType totalLen = numRows * lastDim;
  for (sd::LongType i = tid; i < totalLen; i += step) {
    z[i] = sd::math::sd_quotient<T>(x[i], y[i / lastDim]);
  }
}

//////////////////////////////////////////////////////////////////////////
// Template launcher functions. Launch dimensions come from the "broadcastable_fused"
// LaunchDims entry: x = blocks, y = threads, z = shared memory.

template <typename T>
static dim3 contiguousVecLaunchDims(const void* vx, const void* vy, const void* vz, sd::LongType len) {
  sd::LongType workItems = len;
  if constexpr (sizeof(T) == 2 || sizeof(T) == 4) {
    constexpr sd::LongType kVec = static_cast<sd::LongType>(16 / sizeof(T));
    if (len >= kVec &&
        ((reinterpret_cast<uintptr_t>(vx) | reinterpret_cast<uintptr_t>(vy) |
          reinterpret_cast<uintptr_t>(vz)) & 15u) == 0u) {
      const sd::LongType vecLen = (len + kVec - 1) / kVec;
      workItems = vecLen;
    }
  }
  return getGridStrideLaunchDims("broadcastable_fused", workItems);
}

template <typename T>
static void addContiguousLauncher(const void* vx, const void* vy, void* vz, sd::LongType len, cudaStream_t* stream) {
  const dim3 dims = contiguousVecLaunchDims<T>(vx, vy, vz, len);
  addContiguousKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(vx, vy, vz, len);
}

template <typename T>
static void subtractContiguousLauncher(const void* vx, const void* vy, void* vz, sd::LongType len, cudaStream_t* stream) {
  const dim3 dims = contiguousVecLaunchDims<T>(vx, vy, vz, len);
  subtractContiguousKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(vx, vy, vz, len);
}

template <typename T>
static void multiplyContiguousLauncher(const void* vx, const void* vy, void* vz, sd::LongType len, cudaStream_t* stream) {
  const dim3 dims = contiguousVecLaunchDims<T>(vx, vy, vz, len);
  multiplyContiguousKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(vx, vy, vz, len);
}

template <typename T>
static void divideContiguousLauncher(const void* vx, const void* vy, void* vz, sd::LongType len, cudaStream_t* stream) {
  const dim3 dims = getGridStrideLaunchDims("broadcastable_fused", len);
  divideContiguousKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(vx, vy, vz, len);
}

template <typename T>
static dim3 vec1DLastLaunchDims(const void* vx, const void* vy, const void* vz, sd::LongType numRows, sd::LongType lastDim, bool checkY) {
  sd::LongType workItems = numRows * lastDim;
  if constexpr (sizeof(T) == 2 || sizeof(T) == 4) {
    constexpr sd::LongType kVec = static_cast<sd::LongType>(16 / sizeof(T));
    const uintptr_t mask = checkY
        ? (reinterpret_cast<uintptr_t>(vx) | reinterpret_cast<uintptr_t>(vy) | reinterpret_cast<uintptr_t>(vz))
        : (reinterpret_cast<uintptr_t>(vx) | reinterpret_cast<uintptr_t>(vz));
    if (lastDim >= kVec && (lastDim % kVec) == 0 && (mask & 15u) == 0u) {
      workItems = workItems / kVec;
    }
  }
  return getGridStrideLaunchDims("broadcastable_fused", workItems);
}

template <typename T>
static void add1DLastLauncher(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim, cudaStream_t* stream) {
  const dim3 dims = vec1DLastLaunchDims<T>(vx, vy, vz, numRows, lastDim, true);
  add1DLastKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(vx, vy, vz, numRows, lastDim);
}

template <typename T>
static void subtract1DLastLauncher(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim, cudaStream_t* stream) {
  const dim3 dims = vec1DLastLaunchDims<T>(vx, vy, vz, numRows, lastDim, true);
  subtract1DLastKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(vx, vy, vz, numRows, lastDim);
}

template <typename T>
static void multiply1DLastLauncher(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim, cudaStream_t* stream) {
  const dim3 dims = vec1DLastLaunchDims<T>(vx, vy, vz, numRows, lastDim, true);
  multiply1DLastKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(vx, vy, vz, numRows, lastDim);
}

template <typename T>
static void divide1DLastLauncher(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim, cudaStream_t* stream) {
  const dim3 dims = getGridStrideLaunchDims("broadcastable_fused", numRows * lastDim);
  divide1DLastKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(vx, vy, vz, numRows, lastDim);
}

template <typename T>
static void addRowBroadcastLauncher(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim, cudaStream_t* stream) {
  const dim3 dims = vec1DLastLaunchDims<T>(vx, vy, vz, numRows, lastDim, false);
  addRowBroadcastKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(vx, vy, vz, numRows, lastDim);
}

template <typename T>
static void subtractRowBroadcastLauncher(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim, cudaStream_t* stream) {
  const dim3 dims = vec1DLastLaunchDims<T>(vx, vy, vz, numRows, lastDim, false);
  subtractRowBroadcastKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(vx, vy, vz, numRows, lastDim);
}

template <typename T>
static void multiplyRowBroadcastLauncher(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim, cudaStream_t* stream) {
  const dim3 dims = vec1DLastLaunchDims<T>(vx, vy, vz, numRows, lastDim, false);
  multiplyRowBroadcastKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(vx, vy, vz, numRows, lastDim);
}

template <typename T>
static void divideRowBroadcastLauncher(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim, cudaStream_t* stream) {
  const dim3 dims = getGridStrideLaunchDims("broadcastable_fused", numRows * lastDim);
  divideRowBroadcastKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(vx, vy, vz, numRows, lastDim);
}

//////////////////////////////////////////////////////////////////////////
// Public API implementations

void fusedAddContiguous(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType len = x.lengthOf();
  // Guard: empty arrays have null special (device) buffers. Skip kernel launch
  // to avoid passing null device pointers, which is undefined behavior in CUDA
  // even when the kernel loop body would not execute (i < len check).
  if (len == 0 || x.isEmpty() || y.isEmpty()) return;
  auto stream = x.getContext()->getCudaStream();

  NDArray::prepareSpecialUse({&z}, {&x, &y});
  BUILD_SINGLE_SELECTOR(x.dataType(), addContiguousLauncher,
    (x.specialBuffer(), y.specialBuffer(), z.specialBuffer(), len, stream), SD_COMMON_TYPES);
  NDArray::registerSpecialUse({&z}, {&x, &y});

  sd::DebugHelper::checkErrorCode(stream, "fusedAddContiguous failed");
}

void fusedSubtractContiguous(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType len = x.lengthOf();
  if (len == 0 || x.isEmpty() || y.isEmpty()) return;
  auto stream = x.getContext()->getCudaStream();

  NDArray::prepareSpecialUse({&z}, {&x, &y});
  BUILD_SINGLE_SELECTOR(x.dataType(), subtractContiguousLauncher,
    (x.specialBuffer(), y.specialBuffer(), z.specialBuffer(), len, stream), SD_COMMON_TYPES);
  NDArray::registerSpecialUse({&z}, {&x, &y});

  sd::DebugHelper::checkErrorCode(stream, "fusedSubtractContiguous failed");
}

void fusedMultiplyContiguous(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType len = x.lengthOf();
  if (len == 0 || x.isEmpty() || y.isEmpty()) return;
  auto stream = x.getContext()->getCudaStream();

  NDArray::prepareSpecialUse({&z}, {&x, &y});
  BUILD_SINGLE_SELECTOR(x.dataType(), multiplyContiguousLauncher,
    (x.specialBuffer(), y.specialBuffer(), z.specialBuffer(), len, stream), SD_COMMON_TYPES);
  NDArray::registerSpecialUse({&z}, {&x, &y});

  sd::DebugHelper::checkErrorCode(stream, "fusedMultiplyContiguous failed");
}

void fusedDivideContiguous(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType len = x.lengthOf();
  if (len == 0 || x.isEmpty() || y.isEmpty()) return;
  auto stream = x.getContext()->getCudaStream();

  NDArray::prepareSpecialUse({&z}, {&x, &y});
  BUILD_SINGLE_SELECTOR(x.dataType(), divideContiguousLauncher,
    (x.specialBuffer(), y.specialBuffer(), z.specialBuffer(), len, stream), SD_COMMON_TYPES);
  NDArray::registerSpecialUse({&z}, {&x, &y});

  sd::DebugHelper::checkErrorCode(stream, "fusedDivideContiguous failed");
}

void fusedAdd1DLast(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType lastDim = y.lengthOf();
  // Guard lastDim before the division to avoid UB (divide-by-zero) on empty arrays.
  if (lastDim == 0 || x.isEmpty() || y.isEmpty() || (x.lengthOf() % lastDim) != 0) return;
  const sd::LongType numRows = x.lengthOf() / lastDim;
  if (numRows == 0) return;
  auto stream = x.getContext()->getCudaStream();

  NDArray::prepareSpecialUse({&z}, {&x, &y});
  BUILD_SINGLE_SELECTOR(x.dataType(), add1DLastLauncher,
    (x.specialBuffer(), y.specialBuffer(), z.specialBuffer(), numRows, lastDim, stream), SD_COMMON_TYPES);
  NDArray::registerSpecialUse({&z}, {&x, &y});

  sd::DebugHelper::checkErrorCode(stream, "fusedAdd1DLast failed");
}

void fusedSubtract1DLast(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType lastDim = y.lengthOf();
  if (lastDim == 0 || x.isEmpty() || y.isEmpty() || (x.lengthOf() % lastDim) != 0) return;
  const sd::LongType numRows = x.lengthOf() / lastDim;
  if (numRows == 0) return;
  auto stream = x.getContext()->getCudaStream();

  NDArray::prepareSpecialUse({&z}, {&x, &y});
  BUILD_SINGLE_SELECTOR(x.dataType(), subtract1DLastLauncher,
    (x.specialBuffer(), y.specialBuffer(), z.specialBuffer(), numRows, lastDim, stream), SD_COMMON_TYPES);
  NDArray::registerSpecialUse({&z}, {&x, &y});

  sd::DebugHelper::checkErrorCode(stream, "fusedSubtract1DLast failed");
}

void fusedMultiply1DLast(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType lastDim = y.lengthOf();
  // Guard lastDim before the division to avoid UB (divide-by-zero) on empty arrays.
  if (lastDim == 0 || x.isEmpty() || y.isEmpty() || (x.lengthOf() % lastDim) != 0) return;
  const sd::LongType numRows = x.lengthOf() / lastDim;
  if (numRows == 0) return;
  auto stream = x.getContext()->getCudaStream();

  NDArray::prepareSpecialUse({&z}, {&x, &y});
  BUILD_SINGLE_SELECTOR(x.dataType(), multiply1DLastLauncher,
    (x.specialBuffer(), y.specialBuffer(), z.specialBuffer(), numRows, lastDim, stream), SD_COMMON_TYPES);
  NDArray::registerSpecialUse({&z}, {&x, &y});

  sd::DebugHelper::checkErrorCode(stream, "fusedMultiply1DLast failed");
}

void fusedDivide1DLast(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType lastDim = y.lengthOf();
  if (lastDim == 0 || x.isEmpty() || y.isEmpty() || (x.lengthOf() % lastDim) != 0) return;
  const sd::LongType numRows = x.lengthOf() / lastDim;
  if (numRows == 0) return;
  auto stream = x.getContext()->getCudaStream();

  NDArray::prepareSpecialUse({&z}, {&x, &y});
  BUILD_SINGLE_SELECTOR(x.dataType(), divide1DLastLauncher,
    (x.specialBuffer(), y.specialBuffer(), z.specialBuffer(), numRows, lastDim, stream), SD_COMMON_TYPES);
  NDArray::registerSpecialUse({&z}, {&x, &y});

  sd::DebugHelper::checkErrorCode(stream, "fusedDivide1DLast failed");
}

void fusedAddRowBroadcast(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType lastDim = x.sizeAt(-1);
  if (lastDim == 0 || x.isEmpty() || y.isEmpty()) return;
  const sd::LongType numRows = x.lengthOf() / lastDim;
  if (numRows == 0) return;
  auto stream = x.getContext()->getCudaStream();
  NDArray::prepareSpecialUse({&z}, {&x, &y});
  BUILD_SINGLE_SELECTOR(x.dataType(), addRowBroadcastLauncher,
    (x.specialBuffer(), y.specialBuffer(), z.specialBuffer(), numRows, lastDim, stream), SD_COMMON_TYPES);
  NDArray::registerSpecialUse({&z}, {&x, &y});
  sd::DebugHelper::checkErrorCode(stream, "fusedAddRowBroadcast failed");
}

void fusedSubtractRowBroadcast(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType lastDim = x.sizeAt(-1);
  if (lastDim == 0 || x.isEmpty() || y.isEmpty()) return;
  const sd::LongType numRows = x.lengthOf() / lastDim;
  if (numRows == 0) return;
  auto stream = x.getContext()->getCudaStream();
  NDArray::prepareSpecialUse({&z}, {&x, &y});
  BUILD_SINGLE_SELECTOR(x.dataType(), subtractRowBroadcastLauncher,
    (x.specialBuffer(), y.specialBuffer(), z.specialBuffer(), numRows, lastDim, stream), SD_COMMON_TYPES);
  NDArray::registerSpecialUse({&z}, {&x, &y});
  sd::DebugHelper::checkErrorCode(stream, "fusedSubtractRowBroadcast failed");
}

void fusedMultiplyRowBroadcast(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType lastDim = x.sizeAt(-1);
  if (lastDim == 0 || x.isEmpty() || y.isEmpty()) return;
  const sd::LongType numRows = x.lengthOf() / lastDim;
  if (numRows == 0) return;
  auto stream = x.getContext()->getCudaStream();
  NDArray::prepareSpecialUse({&z}, {&x, &y});
  BUILD_SINGLE_SELECTOR(x.dataType(), multiplyRowBroadcastLauncher,
    (x.specialBuffer(), y.specialBuffer(), z.specialBuffer(), numRows, lastDim, stream), SD_COMMON_TYPES);
  NDArray::registerSpecialUse({&z}, {&x, &y});
  sd::DebugHelper::checkErrorCode(stream, "fusedMultiplyRowBroadcast failed");
}

void fusedDivideRowBroadcast(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType lastDim = x.sizeAt(-1);
  if (lastDim == 0 || x.isEmpty() || y.isEmpty()) return;
  const sd::LongType numRows = x.lengthOf() / lastDim;
  if (numRows == 0) return;
  auto stream = x.getContext()->getCudaStream();
  NDArray::prepareSpecialUse({&z}, {&x, &y});
  BUILD_SINGLE_SELECTOR(x.dataType(), divideRowBroadcastLauncher,
    (x.specialBuffer(), y.specialBuffer(), z.specialBuffer(), numRows, lastDim, stream), SD_COMMON_TYPES);
  NDArray::registerSpecialUse({&z}, {&x, &y});
  sd::DebugHelper::checkErrorCode(stream, "fusedDivideRowBroadcast failed");
}

bool tryFusedAddBroadcastGeneral(NDArray&, NDArray&, NDArray&) { return false; }
bool tryFusedSubtractBroadcastGeneral(NDArray&, NDArray&, NDArray&) { return false; }
bool tryFusedMultiplyBroadcastGeneral(NDArray&, NDArray&, NDArray&) { return false; }
bool tryFusedDivideBroadcastGeneral(NDArray&, NDArray&, NDArray&) { return false; }

}  // namespace helpers
}  // namespace ops
}  // namespace sd
