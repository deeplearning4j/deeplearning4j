/* SPDX-License-Identifier: Apache-2.0 */
// Single-source HIP build shim: redirects <cuda_runtime.h> to HipRuntimeCompat.h.
// Placed on the include path ONLY when SD_HIP=ON.
#pragma once
#include <gpu/HipRuntimeCompat.h>
