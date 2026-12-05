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

/*
 * This set of methods provides dataType conversions in all possible directions supported:
 *  FP8, FP16, FLOAT, DOUBLE, INT8, UINT8, UINT16,
 *
 * @author raver119@gmail.com
 */

#ifndef LIBND4J_TYPE_CONVERSIONS_H
#define LIBND4J_TYPE_CONVERSIONS_H


#include <math/templatemath.h>
#include <ops/ops.h>
#include <types/float16.h>
#include <types/float8.h>
#include <types/int16.h>
#include <types/int8.h>
#include <types/saturating_cast.h>
#include <types/uint16.h>
#include <types/uint8.h>
#include <execution/Threads.h>

#include <cstring>
#include <type_traits>

#define LOG_NUM_BANKS 4
#define NUM_BANKS 256
namespace sd {

typedef union {
  float f_;
  int i_;
} FloatBits;

class SD_LIB_HIDDEN TypeCast {
 public:
  // An element of S as T. Built-in types convert directly, which keeps every double and every
  // 32/64-bit integer exact (an int64 -> int32 constant above 2^24 must not round through float);
  // the framework's own 8- and 16-bit float types (classes: float16, bfloat16, float8, ...)
  // convert through float, which each of them converts to and from. A double or a wide integer
  // narrows through the float rounded to odd, so it rounds once (types/round_to_odd.h), as the
  // types' own constructors do. std::is_arithmetic cannot tell the classes apart: float16 and
  // bfloat16 specialize it.
  template <typename S, typename T>
  static SD_INLINE SD_HOST_DEVICE T convertElement(S value) {
    // float/double and every narrow float storage class (half, bfloat16, FP8) -> integer routes
    // through the one shared saturating rule (types/saturating_cast.h) instead of a raw
    // static_cast, which is undefined for NaN, +-inf and out-of-range values. Every other pair
    // below is unchanged: non-class S/T convert directly, class-involving pairs narrow through
    // floatForNarrowing's round-to-odd float (round_to_odd.h) exactly as before.
    if constexpr (sd::IsRuleIntDestination<T>::value &&
                  (std::is_same<S, float>::value || std::is_same<S, double>::value)) {
      return sd::saturatingFloatToInt<S, T>(value);
    } else if constexpr (sd::IsRuleIntDestination<T>::value && sd::IsNarrowFloatStorage<S>::value) {
      return sd::saturatingFloatToInt<float, T>(static_cast<float>(value));
    } else if constexpr (!std::is_class<S>::value && !std::is_class<T>::value) {
      return static_cast<T>(value);
    } else {
      return static_cast<T>(floatForNarrowing(value));
    }
  }

  template <typename S, typename T>
  static SD_INLINE SD_HOST void convertGeneric(Pointer *extras, void *dx, LongType N, void *dz) {
    if (N <= 0) return;
    auto x = reinterpret_cast<S *>(dx);
    auto z = reinterpret_cast<T *>(dz);

    if constexpr (std::is_same<S, T>::value) {
      // Same-type conversion is a copy: never round-trip through float (double/int precision).
      if (dx != dz) std::memcpy(dz, dx, static_cast<size_t>(N) * sizeof(T));
    } else {
      auto func = PRAGMA_THREADS_FOR {
        for (auto i = start; i < stop; i++) {
          z[i] = convertElement<S, T>(x[i]);
        }
      };
      samediff::Threads::parallel_for(func, 0, N);
    }
  }

  template <typename T>
  static SD_HOST void convertToThreshold(Pointer *extras, void *dx, LongType N, void *dz);

  template <typename T>
  static SD_HOST void convertFromThreshold(Pointer *extras, const void *dx, LongType N, void *dz);

  SD_INLINE static SD_HOST LongType estimateQuantizedSize(LongType rawSize) {
    if (rawSize <= 0) THROW_EXCEPTION("Input size for quantization can't be <= 0");

    // 2 fp32 values for max/min, and rawSize number of BYTES
    return 8 + rawSize;
  }

  template <typename T>
  static SD_HOST void convertToQuantized(Pointer *extras, void *dx, LongType N, void *dz);

  template <typename T>
  static SD_HOST void convertFromQuantized(Pointer *extras, void *dx, LongType N, void *dz);

#if defined(__CUDACC__) || defined(SD_CUDA)
  // Declaration must stay visible to plain host TUs built as part of the CUDA backend (e.g.
  // legacy/impl/NativeOpsHelpers_TypeConversions.cpp, compiled by the host compiler, not nvcc) so
  // they can dispatch device-side type conversions without duplicating the dispatcher into a .cu
  // file. The template is explicitly instantiated in loops/cuda/type_conversions.cu; this is just
  // the prototype the linker resolves against.
  // Device-side element conversion on the caller's stream (extras[1], or the default LaunchContext
  // stream when extras is null). Asynchronous: no host synchronization outside of error checks.
  template <typename S, typename T>
  static SD_HOST void convertGenericCuda(Pointer *extras, void *dx, LongType N, void *dz);

  // Device-side THRESHOLD decode (int32 wire format, see convertToThreshold) accumulating into the
  // device buffer dz of N elements, on the caller's stream. Instantiated for SD_FLOAT_TYPES.
  template <typename T>
  static SD_HOST void convertFromThresholdCuda(Pointer *extras, const void *dx, LongType N, void *dz);

  // Device-side THRESHOLD (flexible=false) / FTHRESHOLD (flexible=true: dz[2] holds a ratio, the
  // effective threshold becomes max|x| - max|x| * ratio) encode into the device int32 buffer dz,
  // updating the residual in dx. Same wire format as convertToThreshold. Stream-ordered, no sync.
  template <typename T>
  static SD_HOST void convertToThresholdCuda(Pointer *extras, void *dx, LongType N, void *dz, bool flexible);

  // Residency classification for convertTypes: returns true for device or managed memory
  // dereferenceable by kernels on the current device, false for pageable/pinned host memory.
  // Throws when ptr is device memory owned by a device other than the current one.
  static SD_HOST bool isDeviceResident(const void *ptr, const char *operandName);
#endif
};

SD_INLINE SD_HOST_DEVICE bool isPowerOfTwo(int n) { return ((n & (n - 1)) == 0); }

SD_INLINE SD_HOST_DEVICE int floorPow2(int n) {
#ifdef WIN32
  // method 2
  return 1 << sd::sd_cast<float, int>(logb(static_cast<float>(n)));
#else
  // method 1
  // float nf = (float)n;
  // return 1 << (((*(int*)&nf) >> 23) - 127);
  int exp;
  frexp(static_cast<float>(n), &exp);
  return 1 << (exp - 1);
#endif
}

#ifdef __CUDACC__
SD_DEVICE __inline__ int pow2i(int e) { return 1 << e; }

template <typename T>
SD_HOST void encoderKernelP1Generic(dim3 &launchDims, cudaStream_t *stream, const void *dx, LongType N, void *dz,
                                    float threshold);

template <typename T>
SD_HOST void encoderKernelP3Generic(dim3 &launchDims, cudaStream_t *stream, void *dx, int *offsets, LongType N,
                                    void *dz);




SD_KERNEL void uniformAdd(int *g_data, int *uniforms, int n, int blockOffset, int baseIndex);

template <bool storeSum, bool isNP2>
SD_KERNEL void prescan(int *g_odata, const int *g_idata, int *g_blockSums, int n, int blockIndex, int baseIndex);

template <bool storeSum, bool isNP2>
SD_HOST void prescanLauncher(dim3 &blocks, dim3 &threads, int shmem, cudaStream_t *stream, int *g_odata,
                             const int *g_idata, int *g_blockSums, int n, int blockIndex, int baseIndex);

template <typename S, typename T>
SD_KERNEL void convertKernel(void *dx, LongType N, void *dz);
#endif

}  // namespace sd

#endif  // LIBND4J_TYPE_CONVERSIONS_H
