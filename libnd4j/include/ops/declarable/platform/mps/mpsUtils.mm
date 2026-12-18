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
// Metal Performance Shaders (MPS) helper utilities implementation
//

#include "mpsUtils.h"
#include <algorithm>
#include <ConstMessages.h>
#include <graph/DspDiagnostics.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <graph/kernelspec/VendorTensorLayoutSlot.h>
#include <memory/MemoryUtils.h>
#include <system/Environment.h>
#include <helpers/shape.h>

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
namespace mpsUtils {

// ---------------------------------------------------------------------------
// hasMPSSupport / isContiguous — always compiled, no #ifdef guards
// ---------------------------------------------------------------------------

bool hasMPSSupport() {
    return MPSDeviceManager::getInstance().isAvailable();
}

bool isContiguous(sd::NDArray& arr) {
    // Packed row-major proof from the central kernelspec layout computation (never ews()): MPS
    // reads every buffer as a dense c-order block, so an 'f'-packed array must not pass. Size-1
    // dimensions carry no layout (VendorTensorLayout.h's size-1-axis rule).
    return kernelspec::vendorTensorLayoutOf(arr).isDenseC();
}

const std::vector<DataType>& mpsStorage() {
    static const std::vector<DataType> storage = [] {
        // The types the helpers stage: every operand is an MPSMatrix / MPSGraph placeholder of
        // MPSDataTypeFloat32.
        std::vector<DataType> types = {DataType::FLOAT32};
        for (DataType type : types)
            if (!kernelspec::mpsStorageMapped(type))
                THROW_EXCEPTION(("MPS element table lists " + DataTypeUtils::asString(type) +
                                 ", which the central MPS operand rule does not map (graph/kernelspec/MpsElements.h)")
                                    .c_str());
        return types;
    }();
    return storage;
}

bool mpsStores(DataType type) {
    const std::vector<DataType>& storage = mpsStorage();
    return std::find(storage.begin(), storage.end(), type) != storage.end();
}

std::string mpsStorageNames() {
    std::string names;
    for (DataType type : mpsStorage()) {
        if (!names.empty()) names += " or ";
        names += DataTypeUtils::asString(type);
    }
    return names;
}

std::string mpsOperandRejection(std::initializer_list<NDArray*> operands,
                                 std::initializer_list<DataType> computeTypes,
                                 kernelspec::VendorLayoutRule layout) {
    kernelspec::VendorOperandRule rule = kernelspec::mpsOperandRule();
    if (computeTypes.size() == 0) rule.computeTypes = mpsStorage();
    else rule.computeTypes.assign(computeTypes.begin(), computeTypes.end());
    rule.layout = layout;
    return kernelspec::vendorOperandRejection(rule, operands);
}

std::string mpsOperandRejection(const std::vector<NDArray*>& operands,
                                 std::initializer_list<DataType> computeTypes,
                                 kernelspec::VendorLayoutRule layout) {
    kernelspec::VendorOperandRule rule = kernelspec::mpsOperandRule();
    if (computeTypes.size() == 0) rule.computeTypes = mpsStorage();
    else rule.computeTypes.assign(computeTypes.begin(), computeTypes.end());
    rule.layout = layout;
    return kernelspec::vendorOperandRejection(rule, operands);
}

// ---------------------------------------------------------------------------
// MPSDeviceManager — constructor/destructor always compiled
// ---------------------------------------------------------------------------

MPSDeviceManager::MPSDeviceManager()
    : _initialized(false), _available(false), _unifiedMemory(false)
#ifdef HAVE_MPS
    , _device(nil), _commandQueue(nil)
#endif
{}

MPSDeviceManager::~MPSDeviceManager() {
    shutdown();
}

MPSDeviceManager& MPSDeviceManager::getInstance() {
    static MPSDeviceManager instance;
    if (!instance._initialized) {
        instance.initialize();
    }
    return instance;
}

bool MPSDeviceManager::initialize() {
    if (_initialized) return _available;

#ifdef HAVE_MPS
    @autoreleasepool {
        _device = MTLCreateSystemDefaultDevice();
        if (_device == nil) {
            _initialized = true;
            _available   = false;
            return false;
        }

        // Require at least Apple1 (iOS) or Mac1 (macOS) GPU family for MPS.
        if (![_device supportsFamily:MTLGPUFamilyApple1] &&
            ![_device supportsFamily:MTLGPUFamilyMac1]) {
            _device      = nil;
            _initialized = true;
            _available   = false;
            return false;
        }

        _commandQueue = [_device newCommandQueue];
        if (_commandQueue == nil) {
            _device      = nil;
            _initialized = true;
            _available   = false;
            return false;
        }

        _unifiedMemory = ([_device hasUnifiedMemory] == YES);
        _available   = true;
        _initialized = true;
        DSP_DIAG(MEMORY,
                 "MPS_DEVICE_INITIALIZED: name=%s unified=%d workingSetMB=%zu",
                 [[_device name] UTF8String], _unifiedMemory ? 1 : 0,
                 static_cast<size_t>([_device recommendedMaxWorkingSetSize]) / (1024 * 1024));
        return true;
    }
#else
    _unifiedMemory = false;
    _initialized = true;
    _available   = false;
    return false;
#endif
}

void MPSDeviceManager::shutdown() {
#ifdef HAVE_MPS
    @autoreleasepool {
        _commandQueue = nil;
        _device       = nil;
    }
#endif
    _initialized = false;
    _available   = false;
    _unifiedMemory = false;
}

size_t MPSDeviceManager::getMaxMemory() const {
#ifdef HAVE_MPS
    if (_device == nil) {
        return 0;
    }
    return static_cast<size_t>([_device recommendedMaxWorkingSetSize]);
#else
    return 0;
#endif
}

size_t MPSDeviceManager::getFreeMemory() const {
#ifdef HAVE_MPS
    if (_device == nil) {
        return 0;
    }
    const size_t maxMem = static_cast<size_t>([_device recommendedMaxWorkingSetSize]);
    const size_t currentAllocated = static_cast<size_t>([_device currentAllocatedSize]);
    const size_t metalHeadroom = maxMem > currentAllocated ? (maxMem - currentAllocated) : 0;
    if (_unifiedMemory) {
        // Apple Silicon APU: host RAM and Metal share one physical pool, so ND4J host
        // weight buffers and OS processes consume the same memory as Metal buffers.
        const size_t sysFree = sd::memory::MemoryUtils::getSystemFreeMemoryBytes();
        if (sysFree > 0 && sysFree < metalHeadroom) {
            return sysFree;
        }
    }
    return metalHeadroom;
#else
    return 0;
#endif
}

// ---------------------------------------------------------------------------
// Methods that reference Metal objects: only compiled under HAVE_MPS.
// On Apple platforms without MPS this header-declared section is omitted.
// ---------------------------------------------------------------------------

#ifdef HAVE_MPS

id<MTLCommandBuffer> MPSDeviceManager::createCommandBuffer() {
    if (_commandQueue == nil) {
        return nil;
    }
    return [_commandQueue commandBuffer];
}

std::string MPSDeviceManager::getDeviceName() const {
    if (_device == nil) {
        return "No Metal device";
    }
    return std::string([[_device name] UTF8String]);
}

bool MPSDeviceManager::supportsFamily(MTLGPUFamily family) const {
    if (_device == nil) {
        return false;
    }
    return [_device supportsFamily:family];
}

#endif  // HAVE_MPS

}  // namespace mpsUtils
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops

namespace memory {

bool appleMetalIsUnifiedMemory() {
    auto& mgr = sd::ops::mpsUtils::MPSDeviceManager::getInstance();
    return mgr.isAvailable() && mgr.isUnifiedMemory();
}

size_t appleMetalTotalMemoryBytes() {
    auto& mgr = sd::ops::mpsUtils::MPSDeviceManager::getInstance();
    return mgr.isAvailable() ? mgr.getMaxMemory() : 0;
}

size_t appleMetalFreeMemoryBytes() {
    auto& mgr = sd::ops::mpsUtils::MPSDeviceManager::getInstance();
    return mgr.isAvailable() ? mgr.getFreeMemory() : 0;
}

}  // namespace memory
}  // namespace sd
