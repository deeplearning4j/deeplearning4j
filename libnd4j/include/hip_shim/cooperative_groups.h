/* SPDX-License-Identifier: Apache-2.0 */
// Single-source HIP build shim: redirects <cooperative_groups.h> to HIP.
// Placed on the include path ONLY when SD_HIP=ON.
#pragma once
#include <hip/hip_cooperative_groups.h>
