/* SPDX-License-Identifier: Apache-2.0 */
// Single-source HIP build shim: maps <cuda_fp16.h> to <hip/hip_fp16.h>.
// Placed on the include path ONLY when SD_HIP=ON.
#pragma once
#include <gpu/HipRuntimeCompat.h>
#include <hip/hip_fp16.h>

#if defined(__HIPCC__)
__device__ __forceinline__ __half2 __hmax2(__half2 a, __half2 b) {
    return __halves2half2(__hmax(__low2half(a), __low2half(b)),
                          __hmax(__high2half(a), __high2half(b)));
}
__device__ __forceinline__ __half2 __hmin2(__half2 a, __half2 b) {
    return __halves2half2(__hmin(__low2half(a), __low2half(b)),
                          __hmin(__high2half(a), __high2half(b)));
}
#endif
