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

//
// @author Adam Gibson
//
// Metal Performance Shaders (MPS) helper utilities for Apple GPU acceleration
// Provides GPU-accelerated operations on Apple Silicon and AMD GPUs in Macs
//

#ifndef SD_MPSUTILS_H
#define SD_MPSUTILS_H

#include <array/NDArray.h>
#include <graph/Context.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/platform_boilerplate.h>
#include "MpsVersionProvider.h"
static sd::ops::platforms::VersionProviderRegistrar legacyMpsVersion(
    sd::ops::platforms::HelperNames::MPS,
    sd::ops::platforms::mps::MpsVersionProvider::getInfo);
#include <system/RequirementsHelper.h>
#include <ConstMessages.h>

#ifdef HAVE_MPS
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#endif

// IS_USE_MPS_MSG is declared as extern const char* in ConstMessages.h and
// defined in ConstMessages.cpp.  The #include <ConstMessages.h> above makes
// it available to all translation units that include this header.

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {
// No file-level SD_NS wrap: DECLARE_PLATFORM opens it per declaration
// (platform_boilerplate.h); wrapping the list again nests SD_NS in itself.

/**
 * Platform helper declarations for Apple Metal Performance Shaders (MPS).
 *
 * Every MPS helper copies its operands into Metal buffers, waits for the device and
 * copies the result back, so only compute-bound ops can beat native: memory-bound
 * elementwise/reduction/shape helpers cannot (inference from memory traffic). Each CHECK
 * admits only cases computed exactly like native and above a work threshold.
 */

// GEMM via one batched MPSMatrixMultiplication (mps_blas.mm).
DECLARE_PLATFORM(matmul, ENGINE_MPS);
DECLARE_PLATFORM(batched_gemm, ENGINE_MPS);

// conv2d forward via MPSGraph convolution2D (mps_conv.mm).
DECLARE_PLATFORM(conv2d, ENGINE_MPS);

// Attention via MPSGraph (mps_attention.mm).
DECLARE_PLATFORM(dot_product_attention, ENGINE_MPS);
DECLARE_PLATFORM(multi_head_dot_product_attention, ENGINE_MPS);

}  // namespace platforms

SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
namespace mpsUtils {

// ============================================================================
// These declarations are available regardless of HAVE_MPS so that
// PLATFORM_CHECK implementations compile on all platforms.
// ============================================================================

/**
 * Check if MPS helper is available at runtime.
 * Returns false when HAVE_MPS is not defined.
 */
bool hasMPSSupport();

/**
 * Returns true when the NDArray is contiguous in C order (row-major).
 * Available unconditionally so PLATFORM_CHECK can call it on any platform.
 */
bool isContiguous(sd::NDArray& arr);

/**
 * Singleton device manager for MPS / Metal.
 *
 * On non-Apple platforms (or when HAVE_MPS is not defined) all methods
 * are no-ops / return nullptr / false so the rest of the code compiles
 * unconditionally.
 */
class MPSDeviceManager {
public:
    static MPSDeviceManager& getInstance();

    bool initialize();
    void shutdown();

    /** Returns true only when a Metal device was successfully acquired. */
    bool isAvailable() const { return _initialized && _available; }

#ifdef HAVE_MPS
    id<MTLDevice>        getDevice()       const { return _device; }
    id<MTLCommandQueue>  getCommandQueue() const { return _commandQueue; }
    id<MTLCommandBuffer> createCommandBuffer();
    std::string          getDeviceName()   const;
    size_t               getMaxMemory()    const;
    bool                 supportsFamily(MTLGPUFamily family) const;
#else
    void* getDevice()       const { return nullptr; }
    void* getCommandQueue() const { return nullptr; }
#endif

private:
    MPSDeviceManager();
    ~MPSDeviceManager();
    MPSDeviceManager(const MPSDeviceManager&) = delete;
    MPSDeviceManager& operator=(const MPSDeviceManager&) = delete;

    bool _initialized = false;
    bool _available   = false;

#ifdef HAVE_MPS
    id<MTLDevice>       _device       = nil;
    id<MTLCommandQueue> _commandQueue = nil;
#endif
};

}  // namespace mpsUtils
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd

#endif  // SD_MPSUTILS_H
