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
      // Exact in-place (vx == vz or vy == vz) is strictly read-before-write per thread at index i,
      // so streaming __ldcs/__stcs is safe whenever buffers do not partially overlap at a non-zero offset.
      const bool streamLarge = (vecLen >= 8192) && exactOrDisjoint(xAddr, zAddr) && exactOrDisjoint(yAddr, zAddr);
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
      // Exact in-place (vx == vz or vy == vz) is strictly read-before-write per thread at index i,
      // so streaming __ldcs/__stcs is safe whenever buffers do not partially overlap at a non-zero offset.
      const bool streamLarge = (vecLen >= 8192) && exactOrDisjoint(xAddr, zAddr) && exactOrDisjoint(yAddr, zAddr);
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

template <typename T>
SD_KERNEL static void add1DLastKernel(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);

  const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;

  sd::LongType totalLen = numRows * lastDim;
  for (sd::LongType i = tid; i < totalLen; i += step) {
    sd::LongType col = i % lastDim;
    z[i] = x[i] + y[col];
  }
}

template <typename T>
SD_KERNEL static void subtract1DLastKernel(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);

  const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;

  sd::LongType totalLen = numRows * lastDim;
  for (sd::LongType i = tid; i < totalLen; i += step) {
    sd::LongType col = i % lastDim;
    z[i] = x[i] - y[col];
  }
}

template <typename T>
SD_KERNEL static void multiply1DLastKernel(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);

  const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;

  sd::LongType totalLen = numRows * lastDim;
  for (sd::LongType i = tid; i < totalLen; i += step) {
    sd::LongType col = i % lastDim;
    z[i] = x[i] * y[col];
  }
}

template <typename T>
SD_KERNEL static void divide1DLastKernel(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);

  const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;

  sd::LongType totalLen = numRows * lastDim;
  for (sd::LongType i = tid; i < totalLen; i += step) {
    sd::LongType col = i % lastDim;
    z[i] = sd::math::sd_quotient<T>(x[i], y[col]);
  }
}

template <typename T>
SD_KERNEL static void addRowBroadcastKernel(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);
  const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;
  const sd::LongType totalLen = numRows * lastDim;
  for (sd::LongType i = tid; i < totalLen; i += step) {
    z[i] = x[i] + y[i / lastDim];
  }
}

template <typename T>
SD_KERNEL static void subtractRowBroadcastKernel(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);
  const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;
  const sd::LongType totalLen = numRows * lastDim;
  for (sd::LongType i = tid; i < totalLen; i += step) {
    z[i] = x[i] - y[i / lastDim];
  }
}

template <typename T>
SD_KERNEL static void multiplyRowBroadcastKernel(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);
  const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;
  const sd::LongType totalLen = numRows * lastDim;
  for (sd::LongType i = tid; i < totalLen; i += step) {
    z[i] = x[i] * y[i / lastDim];
  }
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
static void add1DLastLauncher(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim, cudaStream_t* stream) {
  const dim3 dims = getGridStrideLaunchDims("broadcastable_fused", numRows * lastDim);
  add1DLastKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(vx, vy, vz, numRows, lastDim);
}

template <typename T>
static void subtract1DLastLauncher(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim, cudaStream_t* stream) {
  const dim3 dims = getGridStrideLaunchDims("broadcastable_fused", numRows * lastDim);
  subtract1DLastKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(vx, vy, vz, numRows, lastDim);
}

template <typename T>
static void multiply1DLastLauncher(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim, cudaStream_t* stream) {
  const dim3 dims = getGridStrideLaunchDims("broadcastable_fused", numRows * lastDim);
  multiply1DLastKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(vx, vy, vz, numRows, lastDim);
}

template <typename T>
static void divide1DLastLauncher(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim, cudaStream_t* stream) {
  const dim3 dims = getGridStrideLaunchDims("broadcastable_fused", numRows * lastDim);
  divide1DLastKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(vx, vy, vz, numRows, lastDim);
}

template <typename T>
static void addRowBroadcastLauncher(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim, cudaStream_t* stream) {
  const dim3 dims = getGridStrideLaunchDims("broadcastable_fused", numRows * lastDim);
  addRowBroadcastKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(vx, vy, vz, numRows, lastDim);
}

template <typename T>
static void subtractRowBroadcastLauncher(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim, cudaStream_t* stream) {
  const dim3 dims = getGridStrideLaunchDims("broadcastable_fused", numRows * lastDim);
  subtractRowBroadcastKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(vx, vy, vz, numRows, lastDim);
}

template <typename T>
static void multiplyRowBroadcastLauncher(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim, cudaStream_t* stream) {
  const dim3 dims = getGridStrideLaunchDims("broadcastable_fused", numRows * lastDim);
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
