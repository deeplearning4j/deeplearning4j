/* SPDX-License-Identifier: Apache-2.0 */
// Single-source HIP build shim: maps <cuda_bf16.h> to <hip/hip_bf16.h>.
// Placed on the include path ONLY when SD_HIP=ON.
#pragma once
#include <gpu/HipRuntimeCompat.h>
#include <hip/hip_bf16.h>

using __nv_bfloat16  = __hip_bfloat16;
using __nv_bfloat162 = __hip_bfloat162;
