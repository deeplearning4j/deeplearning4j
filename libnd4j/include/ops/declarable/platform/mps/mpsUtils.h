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
#include <graph/kernelspec/EpilogueDescriptor.h>
#include <graph/kernelspec/MpsElements.h>
#include <graph/kernelspec/VendorAdmission.h>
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

// No GEMM helpers: matmul (CONTRACT/1, CONTRACT_EPILOGUE/1 LINEAR) and batched_gemm (CONTRACT_LIST/1)
// are derived delegation rows on mps.matmul (mps_blas.mm, mpsBlasOps). The matmul declaration had
// already lost its PLATFORM_IMPL/CHECK; batched_gemm's pair was retired (ADR-0159 G5).

// conv2d (forward, via MPSGraph convolution2D) is now the mps.conv CONV_IM2COL_GEMM
// windowRegionMapping row (mps_conv.mm's mpsConvolutionRows/MpsConvolutionPrimitive, mpsPrimitives.h);
// its PLATFORM_IMPL/PLATFORM_CHECK pair is deleted, so no DECLARE_PLATFORM entry remains here.

// No attention helper: MPSGraph attention would be several MPSGraph nodes (projection matmuls, QK^T matmul,
// scale multiply, softmax, PV matmul, output-projection matmul) composed for one op, so
// dot_product_attention and multi_head_dot_product_attention run natively on MPS.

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
 * Delegates to the central kernelspec::VendorTensorLayout -- every MPS helper reads a
 * dense C-order buffer, the same proof every other vendor delegation (oneDNN/ACL/
 * Accelerate/cuDNN/MIOpen) now makes from one layout computation.
 */
bool isContiguous(sd::NDArray& arr);

/**
 * The central MPS operand admission (kernelspec::mpsOperandRule + vendorOperandRejection):
 * "" when every operand is non-null, non-empty, of a type in mpsStorage() and (by default)
 * dense C-order; otherwise the first reason, naming the operand ordinal. A caller that names no
 * compute types admits exactly mpsStorage(). Mirrors armOperandRejection's
 * shape, plus the `layout` override every call site needs: most MPS helpers stage a
 * row-major packed buffer (the default VendorLayoutRule::DENSE_C), but batched_gemm's
 * MPSMatrix import (MpsBatchedGemmPrimitive) reads its operands column-major and keeps its
 * own packedF check instead -- pass VendorLayoutRule::STRIDED there to fold only the dtype
 * admission. Available unconditionally (kernelspec::MpsElements has no Apple SDK
 * dependency) so admission code can call it from any build; the real device helpers it
 * backs still only compile under HAVE_MPS.
 */
std::string mpsOperandRejection(std::initializer_list<NDArray*> operands,
                                 std::initializer_list<DataType> computeTypes = {},
                                 kernelspec::VendorLayoutRule layout = kernelspec::VendorLayoutRule::DENSE_C);
std::string mpsOperandRejection(const std::vector<NDArray*>& operands,
                                 std::initializer_list<DataType> computeTypes = {},
                                 kernelspec::VendorLayoutRule layout = kernelspec::VendorLayoutRule::DENSE_C);

/**
 * The one MPS element table: the sd types the MPS helpers stage -- every operand is built as an
 * MPSMatrix / MPSGraph placeholder of MPSDataTypeFloat32 -- and therefore the types every MPS row
 * (mps_blas.mm, mps_conv.mm) is registered for, the matmul epilogue profile lists as
 * storage, and mpsOperandRejection admits when its caller names no compute types. The central operand
 * rule (kernelspec::mpsStorageMapped, graph/kernelspec/MpsElements.h) must map every listed type; the
 * first use throws if it does not. Excluded, once: HALF (MPS does not document the accumulator
 * precision of its float16 GEMM, which native fixes at FLOAT32 -- AggregateType -- so a HALF row would
 * assert a contract this vendor cannot be shown to meet) and every other type (no MPSDataType staging
 * is built for it). A type added here needs the staging code in the .mm files mapped to its
 * MPSDataType and element size first.
 */
const std::vector<DataType>& mpsStorage();

/** True when `type` is one of mpsStorage(). */
bool mpsStores(DataType type);

/** The element types of mpsStorage() as a decline reason names them ("FLOAT32"). */
std::string mpsStorageNames();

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

    /**
     * Returns true when the Metal device shares physical memory with the host CPU
     * (Apple Silicon unified memory / APU, MTLDevice.hasUnifiedMemory).
     */
    bool isUnifiedMemory() const { return _initialized && _available && _unifiedMemory; }

    /** Recommended Metal working-set ceiling in bytes (0 when unavailable). */
    size_t getMaxMemory() const;

    /**
     * Effective free memory in bytes for Metal operations (0 when unavailable).
     * On Apple Silicon unified-memory APUs, bounds Metal working-set headroom by
     * MemoryUtils::getSystemFreeMemoryBytes() because host buffers and Metal
     * share one physical RAM pool.
     */
    size_t getFreeMemory() const;

#ifdef HAVE_MPS
    id<MTLDevice>        getDevice()       const { return _device; }
    id<MTLCommandQueue>  getCommandQueue() const { return _commandQueue; }
    id<MTLCommandBuffer> createCommandBuffer();
    std::string          getDeviceName()   const;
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
    bool _unifiedMemory = false;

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
