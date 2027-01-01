/* SPDX-License-Identifier: Apache-2.0 */
// Single-source HIP build shim: maps <cuda_fp8.h> to <hip/hip_fp8.h>.
// Placed on the include path ONLY when SD_HIP=ON.
#pragma once
#include <gpu/HipRuntimeCompat.h>
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc++11-narrowing"
#endif
#include <hip/hip_fp8.h>
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#ifndef __NV_SATFINITE
#define __NV_SATFINITE __HIP_SATFINITE
#endif
#ifndef __NV_E4M3
#define __NV_E4M3 __HIP_E4M3
#endif
#ifndef __NV_E5M2
#define __NV_E5M2 __HIP_E5M2
#endif

using __nv_fp8_storage_t   = __hip_fp8_storage_t;
using __nv_fp8x2_storage_t = __hip_fp8x2_storage_t;
using __nv_fp8x4_storage_t = __hip_fp8x4_storage_t;
using __nv_fp8_e4m3        = __hip_fp8_e4m3;
using __nv_fp8_e5m2        = __hip_fp8_e5m2;

inline __host__ __device__ __nv_fp8_storage_t __nv_cvt_float_to_fp8(
    float x, __hip_saturation_t sat, __hip_fp8_interpretation_t interp) {
    return __hip_cvt_float_to_fp8(x, sat, interp);
}
inline __host__ __device__ __nv_fp8x2_storage_t __nv_cvt_float2_to_fp8x2(
    float2 x, __hip_saturation_t sat, __hip_fp8_interpretation_t interp) {
    return __hip_cvt_float2_to_fp8x2(x, sat, interp);
}
inline __host__ __device__ __nv_fp8_storage_t __nv_cvt_double_to_fp8(
    double x, __hip_saturation_t sat, __hip_fp8_interpretation_t interp) {
    return __hip_cvt_double_to_fp8(x, sat, interp);
}
inline __host__ __device__ __half_raw __nv_cvt_fp8_to_halfraw(
    __nv_fp8_storage_t x, __hip_fp8_interpretation_t interp) {
    return __hip_cvt_fp8_to_halfraw(x, interp);
}
inline __host__ __device__ __half2_raw __nv_cvt_fp8x2_to_halfraw2(
    __nv_fp8x2_storage_t x, __hip_fp8_interpretation_t interp) {
    return __hip_cvt_fp8x2_to_halfraw2(x, interp);
}
