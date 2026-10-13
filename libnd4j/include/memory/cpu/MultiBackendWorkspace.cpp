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

#include <memory/MultiBackendWorkspace.h>
#include <helpers/logger.h>
#include <system/common.h>
#include <stdexcept>
#include <cstring>
#include <algorithm>

namespace sd {
namespace memory {

namespace {
// The CPU build has one device: every allocation is host memory on CPU:0.
void validateDescriptor(const DeviceDescriptor& device) {
    if (device.deviceType != DeviceType::CPU) {
        THROW_EXCEPTION("CPU MultiBackendWorkspace supports only the CPU descriptor");
    }
    if (device.deviceIndex != 0) {
        THROW_EXCEPTION("MultiBackendWorkspace CPU device index must be zero");
    }
}
}  // namespace

// ========================
// Constructors / Destructor
// ========================

MultiBackendWorkspace::MultiBackendWorkspace(const MultiBackendWorkspaceConfig& config,
                                             const std::string& id)
    : _id(id.empty() ? "mbw_" + std::to_string(reinterpret_cast<uintptr_t>(this)) : id),
      _config(config),
      _primaryDevice(config.primaryDevice),
      _globalVersion(0),
      _scopeDepth(0),
      _scopeActive(false),
      _totalAllocations(0),
      _totalDeallocations(0),
      _totalTransfers(0) {

    // Initialize primary device workspace if initial size > 0
    if (config.initialSize > 0) {
        initDeviceWorkspace(_primaryDevice, config.initialSize);
    }
}

MultiBackendWorkspace::MultiBackendWorkspace(sd::LongType initialSize,
                                             const DeviceDescriptor& primaryDevice)
    : _id("mbw_" + std::to_string(reinterpret_cast<uintptr_t>(this))),
      _primaryDevice(primaryDevice),
      _globalVersion(0),
      _scopeDepth(0),
      _scopeActive(false),
      _totalAllocations(0),
      _totalDeallocations(0),
      _totalTransfers(0) {

    _config.initialSize = initialSize;
    _config.primaryDevice = primaryDevice;

    if (initialSize > 0) {
        initDeviceWorkspace(_primaryDevice, initialSize);
    }
}

MultiBackendWorkspace::~MultiBackendWorkspace() {
    destroy();
}

MultiBackendWorkspace::MultiBackendWorkspace(MultiBackendWorkspace&& other) noexcept
    : _id(std::move(other._id)),
      _config(std::move(other._config)),
      _deviceAllocations(std::move(other._deviceAllocations)),
      _primaryDevice(std::move(other._primaryDevice)),
      _globalVersion(other._globalVersion.load()),
      _scopeDepth(other._scopeDepth.load()),
      _scopeActive(other._scopeActive.load()),
      _totalAllocations(other._totalAllocations.load()),
      _totalDeallocations(other._totalDeallocations.load()),
      _totalTransfers(other._totalTransfers.load()) {
    // Clear the source
    other._deviceAllocations.clear();
}

MultiBackendWorkspace& MultiBackendWorkspace::operator=(MultiBackendWorkspace&& other) noexcept {
    if (this != &other) {
        // Clean up current state
        destroy();

        // Move from other
        _id = std::move(other._id);
        _config = std::move(other._config);
        _deviceAllocations = std::move(other._deviceAllocations);
        _primaryDevice = std::move(other._primaryDevice);
        _globalVersion = other._globalVersion.load();
        _scopeDepth = other._scopeDepth.load();
        _scopeActive = other._scopeActive.load();
        _totalAllocations = other._totalAllocations.load();
        _totalDeallocations = other._totalDeallocations.load();
        _totalTransfers = other._totalTransfers.load();

        other._deviceAllocations.clear();
    }
    return *this;
}

// ========================
// Internal Helpers
// ========================

void MultiBackendWorkspace::initDeviceWorkspace(const DeviceDescriptor& device, sd::LongType size) {
    validateDescriptor(device);
    if (size < 0) {
        THROW_EXCEPTION("MultiBackendWorkspace size must be non-negative");
    }
    auto it = _deviceAllocations.find(device);
    if (it != _deviceAllocations.end() && it->second.workspace != nullptr) {
        // Already exists, expand if needed
        sd::LongType currentSize = it->second.workspace->getCurrentSize();
        if (currentSize < size) {
            sd::LongType primaryExpand = size;
            sd::LongType secondaryExpand = 0;
            it->second.workspace->expandTo(primaryExpand, secondaryExpand);
        }
        return;
    }

    // Create new workspace
    DeviceAllocation allocation;
    sd::LongType primarySize = size;
    sd::LongType secondarySize = 0;
    allocation.workspace = new Workspace(primarySize, secondarySize);
    // A fresh region holds none of the data: while another device holds a valid copy it
    // must be filled by a transfer before it is valid.
    bool validElsewhere = false;
    for (const auto& pair : _deviceAllocations) {
        if (pair.first != device && pair.second.coherenceState != CoherenceState::INVALID) {
            validElsewhere = true;
            break;
        }
    }
    allocation.coherenceState = validElsewhere ? CoherenceState::INVALID : CoherenceState::EXCLUSIVE;
    allocation.version = _globalVersion.load();
    allocation.isOwned = true;

    _deviceAllocations[device] = allocation;
}

void MultiBackendWorkspace::freeDeviceWorkspace(const DeviceDescriptor& device) {
    std::lock_guard<std::mutex> lock(_mutex);

    auto it = _deviceAllocations.find(device);
    if (it != _deviceAllocations.end()) {
        if (it->second.isOwned && it->second.workspace != nullptr) {
            delete it->second.workspace;
            _totalDeallocations++;
        }
        _deviceAllocations.erase(it);
    }
}

void MultiBackendWorkspace::invalidateOtherDevices(const DeviceDescriptor& exceptDevice) {
    for (auto& pair : _deviceAllocations) {
        if (pair.first != exceptDevice) {
            pair.second.coherenceState = CoherenceState::INVALID;
        }
    }
}

// ========================
// Device Management
// ========================

void MultiBackendWorkspace::setPrimaryDevice(const DeviceDescriptor& device) {
    std::lock_guard<std::mutex> lock(_mutex);
    _primaryDevice = device;
}

std::vector<DeviceDescriptor> MultiBackendWorkspace::getActiveDevices() const {
    std::lock_guard<std::mutex> lock(_mutex);
    std::vector<DeviceDescriptor> devices;
    devices.reserve(_deviceAllocations.size());
    for (const auto& pair : _deviceAllocations) {
        devices.push_back(pair.first);
    }
    return devices;
}

bool MultiBackendWorkspace::hasDeviceAllocation(const DeviceDescriptor& device) const {
    std::lock_guard<std::mutex> lock(_mutex);
    return _deviceAllocations.find(device) != _deviceAllocations.end();
}

// ========================
// Allocation
// ========================

void* MultiBackendWorkspace::allocateBytes(sd::LongType numBytes) {
    DeviceDescriptor primary;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        primary = _primaryDevice;
    }
    return allocateBytes(primary, numBytes);
}

void* MultiBackendWorkspace::allocateBytes(const DeviceDescriptor& device, sd::LongType numBytes) {
    // Default to DEVICE for CUDA, HOST for everything else
    MemoryType defaultType = (device.deviceType == DeviceType::CUDA_GPU) ? MemoryType::DEVICE : MemoryType::HOST;
    return allocateBytes(device, defaultType, numBytes);
}

void* MultiBackendWorkspace::allocateBytes(const DeviceDescriptor& device, MemoryType type,
                                            sd::LongType numBytes) {
    if (numBytes < 0) {
        THROW_EXCEPTION("MultiBackendWorkspace allocation size must be non-negative");
    }
    if (numBytes == 0) {
        return nullptr;
    }
    validateDescriptor(device);
    if (type != MemoryType::HOST) {
        THROW_EXCEPTION("CPU workspace cannot allocate DEVICE memory");
    }

    std::lock_guard<std::mutex> lock(_mutex);

    // Ensure workspace exists on device
    auto it = _deviceAllocations.find(device);
    if (it == _deviceAllocations.end() || it->second.workspace == nullptr) {
        // Create workspace with at least the requested size
        sd::LongType size = std::max(numBytes, _config.initialSize);
        initDeviceWorkspace(device, size);
        it = _deviceAllocations.find(device);
    }

    // Allocate from workspace
    void* ptr = it->second.workspace->allocateBytes(type, numBytes);
    _totalAllocations++;

    it->second.version = ++_globalVersion;

    if (!_config.crossDeviceMirroring) {
        // This device holds the only valid copy
        it->second.coherenceState = CoherenceState::EXCLUSIVE;
        invalidateOtherDevices(device);
    } else {
        // Mirroring keeps the other copies valid, so none may claim sole ownership: every
        // valid copy is SHARED, and this one is EXCLUSIVE only when no other is valid.
        bool shared = false;
        for (auto& pair : _deviceAllocations) {
            if (pair.first != device && pair.second.coherenceState != CoherenceState::INVALID) {
                pair.second.coherenceState = CoherenceState::SHARED;
                shared = true;
            }
        }
        it->second.coherenceState = shared ? CoherenceState::SHARED : CoherenceState::EXCLUSIVE;
    }

    return ptr;
}

Workspace* MultiBackendWorkspace::getDeviceWorkspace(const DeviceDescriptor& device) {
    std::lock_guard<std::mutex> lock(_mutex);
    auto it = _deviceAllocations.find(device);
    if (it != _deviceAllocations.end()) {
        return it->second.workspace;
    }
    return nullptr;
}

void MultiBackendWorkspace::ensureWorkspaceOnDevice(const DeviceDescriptor& device,
                                                     sd::LongType minSize) {
    std::lock_guard<std::mutex> lock(_mutex);
    sd::LongType size = std::max(minSize, _config.initialSize);
    initDeviceWorkspace(device, size);
}

// ========================
// Scope Management
// ========================

void MultiBackendWorkspace::scopeIn() {
    std::lock_guard<std::mutex> lock(_mutex);

    _scopeActive = true;
    // Only the outermost scope recycles the workspaces. A nested scope runs while the
    // outer scope's allocations and spills are live: freeing the spills or regrowing a
    // region under them would release or move memory still in use.
    if (++_scopeDepth > 1) {
        return;
    }

    // Call scopeIn on all device workspaces
    for (auto& pair : _deviceAllocations) {
        if (pair.second.workspace != nullptr) {
            pair.second.workspace->scopeIn();
        }
    }
}

void MultiBackendWorkspace::scopeOut() {
    std::lock_guard<std::mutex> lock(_mutex);

    if (_scopeDepth > 0) {
        _scopeDepth--;
    }

    // Leaving a nested scope keeps the outer scope's allocations: only the outermost
    // exit resets the offsets.
    if (_scopeDepth != 0) {
        return;
    }
    _scopeActive = false;

    // Call scopeOut on all device workspaces
    for (auto& pair : _deviceAllocations) {
        if (pair.second.workspace != nullptr) {
            pair.second.workspace->scopeOut();
        }
    }
}

// ========================
// Coherence Management
// ========================

CoherenceState MultiBackendWorkspace::getCoherenceState(const DeviceDescriptor& device) const {
    std::lock_guard<std::mutex> lock(_mutex);
    auto it = _deviceAllocations.find(device);
    if (it != _deviceAllocations.end()) {
        return it->second.coherenceState;
    }
    return CoherenceState::INVALID;
}

void MultiBackendWorkspace::setCoherenceState(const DeviceDescriptor& device,
                                               CoherenceState state) {
    std::lock_guard<std::mutex> lock(_mutex);
    auto it = _deviceAllocations.find(device);
    if (it != _deviceAllocations.end()) {
        it->second.coherenceState = state;
    }
}

void MultiBackendWorkspace::setCrossDeviceMirroring(bool enabled) {
    std::lock_guard<std::mutex> lock(_mutex);
    _config.crossDeviceMirroring = enabled;
}

bool MultiBackendWorkspace::isCrossDeviceMirroring() const {
    std::lock_guard<std::mutex> lock(_mutex);
    return _config.crossDeviceMirroring;
}

void MultiBackendWorkspace::markModified(const DeviceDescriptor& device) {
    std::lock_guard<std::mutex> lock(_mutex);

    auto it = _deviceAllocations.find(device);
    if (it != _deviceAllocations.end()) {
        it->second.coherenceState = CoherenceState::MODIFIED;
        it->second.version = ++_globalVersion;
        invalidateOtherDevices(device);
    }
}

void MultiBackendWorkspace::invalidateDevice(const DeviceDescriptor& device) {
    std::lock_guard<std::mutex> lock(_mutex);
    auto it = _deviceAllocations.find(device);
    if (it != _deviceAllocations.end()) {
        it->second.coherenceState = CoherenceState::INVALID;
    }
}

void MultiBackendWorkspace::invalidateAllExcept(const DeviceDescriptor& device) {
    std::lock_guard<std::mutex> lock(_mutex);
    invalidateOtherDevices(device);
}

sd::LongType MultiBackendWorkspace::getDeviceVersion(const DeviceDescriptor& device) const {
    std::lock_guard<std::mutex> lock(_mutex);
    auto it = _deviceAllocations.find(device);
    if (it != _deviceAllocations.end()) {
        return it->second.version;
    }
    return 0;
}

// ========================
// Transfers
// ========================

void MultiBackendWorkspace::transferTo(const DeviceDescriptor& source,
                                        const DeviceDescriptor& target) {
    validateDescriptor(source);
    validateDescriptor(target);
    if (source == target) {
        return;
    }
    std::scoped_lock<std::mutex, std::mutex> lock(_transferMutex, _mutex);
    transferToLocked(source, target);
}

void MultiBackendWorkspace::transferToLocked(const DeviceDescriptor& source,
                                              const DeviceDescriptor& target) {
    // CPU:0 is the only valid descriptor in this build, so every transfer reaching here is
    // a self-transfer, which holds the data already.
    if (source != target) {
        THROW_EXCEPTION("CPU MultiBackendWorkspace supports only the CPU descriptor");
    }
}

void MultiBackendWorkspace::ensureValidOn(const DeviceDescriptor& device) {
    validateDescriptor(device);
    // Both locks, in transferTo's order; transferTo itself would re-lock _mutex.
    std::scoped_lock<std::mutex, std::mutex> lock(_transferMutex, _mutex);

    auto it = _deviceAllocations.find(device);
    if (it != _deviceAllocations.end() &&
        it->second.coherenceState != CoherenceState::INVALID) {
        return;  // Already valid
    }

    // No other device can hold a copy. Only a workspace that holds nothing yet may start
    // fresh; an invalidated CPU workspace has lost its data, and growing it in place would
    // leave it INVALID while pretending to restore it.
    if (!_deviceAllocations.empty()) {
        THROW_EXCEPTION("MultiBackendWorkspace has no valid copy to restore");
    }
    initDeviceWorkspace(device, _config.initialSize);
}

void MultiBackendWorkspace::syncDevice(const DeviceDescriptor& device) {
    validateDescriptor(device);
    // CPU work is synchronous: nothing is queued.
}

void MultiBackendWorkspace::syncAllDevices() {
    // CPU work is synchronous: nothing is queued.
}

// ========================
// Size and Statistics
// ========================

sd::LongType MultiBackendWorkspace::getTotalAllocatedSize() const {
    std::lock_guard<std::mutex> lock(_mutex);
    sd::LongType total = 0;
    for (const auto& pair : _deviceAllocations) {
        if (pair.second.workspace != nullptr) {
            total += pair.second.workspace->getAllocatedSize();
            total += pair.second.workspace->getAllocatedSecondarySize();
        }
    }
    return total;
}

sd::LongType MultiBackendWorkspace::getAllocatedSizeOnDevice(const DeviceDescriptor& device) const {
    std::lock_guard<std::mutex> lock(_mutex);
    auto it = _deviceAllocations.find(device);
    if (it != _deviceAllocations.end() && it->second.workspace != nullptr) {
        sd::LongType total = it->second.workspace->getAllocatedSize();
        total += it->second.workspace->getAllocatedSecondarySize();
        return total;
    }
    return 0;
}

sd::LongType MultiBackendWorkspace::getCurrentOffset() const {
    DeviceDescriptor primary;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        primary = _primaryDevice;
    }
    return getCurrentOffsetOnDevice(primary);
}

sd::LongType MultiBackendWorkspace::getCurrentOffsetOnDevice(const DeviceDescriptor& device) const {
    std::lock_guard<std::mutex> lock(_mutex);
    auto it = _deviceAllocations.find(device);
    if (it != _deviceAllocations.end() && it->second.workspace != nullptr) {
        return it->second.workspace->getCurrentOffset();
    }
    return 0;
}

sd::LongType MultiBackendWorkspace::getSpilledSize() const {
    std::lock_guard<std::mutex> lock(_mutex);
    auto it = _deviceAllocations.find(_primaryDevice);
    if (it != _deviceAllocations.end() && it->second.workspace != nullptr) {
        return it->second.workspace->getSpilledSize()
            + it->second.workspace->getSpilledSecondarySize();
    }
    return 0;
}

// ========================
// Cleanup
// ========================

void MultiBackendWorkspace::destroy() {
    std::lock_guard<std::mutex> lock(_mutex);

    for (auto& pair : _deviceAllocations) {
        if (pair.second.isOwned && pair.second.workspace != nullptr) {
            delete pair.second.workspace;
            pair.second.workspace = nullptr;
            _totalDeallocations++;
        }
    }
    _deviceAllocations.clear();
    _scopeActive = false;
    _scopeDepth = 0;
}

void MultiBackendWorkspace::releaseOnDevice(const DeviceDescriptor& device) {
    freeDeviceWorkspace(device);
}

void MultiBackendWorkspace::resetStatistics() {
    _totalAllocations = 0;
    _totalDeallocations = 0;
    _totalTransfers = 0;
}

MultiBackendWorkspace* MultiBackendWorkspace::clone() const {
    std::lock_guard<std::mutex> lock(_mutex);
    return new MultiBackendWorkspace(_config, _id + "_clone");
}

// ========================
// C-style API Implementation
// ========================

extern "C" {

MultiBackendWorkspaceHandle createMultiBackendWorkspace(
    sd::LongType initialSize,
    int primaryDeviceType,
    int primaryDeviceIndex) {

    DeviceDescriptor device(static_cast<DeviceType>(primaryDeviceType), primaryDeviceIndex);
    return new MultiBackendWorkspace(initialSize, device);
}

MultiBackendWorkspaceHandle createMultiBackendWorkspaceWithConfig(
    sd::LongType initialSize,
    sd::LongType maxSize,
    bool crossDeviceMirroring,
    bool asyncTransfers,
    int primaryDeviceType,
    int primaryDeviceIndex,
    const char* id) {

    MultiBackendWorkspaceConfig config;
    config.initialSize = initialSize;
    config.maxSize = maxSize;
    config.crossDeviceMirroring = crossDeviceMirroring;
    config.asyncTransfers = asyncTransfers;
    config.primaryDevice = DeviceDescriptor(static_cast<DeviceType>(primaryDeviceType),
                                             primaryDeviceIndex);

    std::string idStr = (id != nullptr) ? id : "";
    return new MultiBackendWorkspace(config, idStr);
}

void destroyMultiBackendWorkspace(MultiBackendWorkspaceHandle handle) {
    if (handle != nullptr) {
        handle->destroy();
        delete handle;
    }
}

void* mbwAllocateBytes(MultiBackendWorkspaceHandle handle, sd::LongType numBytes) {
    if (handle == nullptr) return nullptr;
    return handle->allocateBytes(numBytes);
}

void* mbwAllocateBytesOnDevice(
    MultiBackendWorkspaceHandle handle,
    sd::LongType numBytes,
    int deviceType,
    int deviceIndex) {

    if (handle == nullptr) return nullptr;
    DeviceDescriptor device(static_cast<DeviceType>(deviceType), deviceIndex);
    return handle->allocateBytes(device, numBytes);
}

void mbwScopeIn(MultiBackendWorkspaceHandle handle) {
    if (handle != nullptr) {
        handle->scopeIn();
    }
}

void mbwScopeOut(MultiBackendWorkspaceHandle handle) {
    if (handle != nullptr) {
        handle->scopeOut();
    }
}

bool mbwIsScopeActive(MultiBackendWorkspaceHandle handle) {
    if (handle == nullptr) return false;
    return handle->isScopeActive();
}

int mbwGetCoherenceState(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex) {

    if (handle == nullptr) return static_cast<int>(CoherenceState::INVALID);
    DeviceDescriptor device(static_cast<DeviceType>(deviceType), deviceIndex);
    return static_cast<int>(handle->getCoherenceState(device));
}

void mbwSetCoherenceState(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex,
    int state) {

    if (handle == nullptr) return;
    DeviceDescriptor device(static_cast<DeviceType>(deviceType), deviceIndex);
    handle->setCoherenceState(device, static_cast<CoherenceState>(state));
}

void mbwSetCrossDeviceMirroring(MultiBackendWorkspaceHandle handle, bool enabled) {
    if (handle == nullptr) return;
    handle->setCrossDeviceMirroring(enabled);
}

void mbwMarkModified(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex) {

    if (handle == nullptr) return;
    DeviceDescriptor device(static_cast<DeviceType>(deviceType), deviceIndex);
    handle->markModified(device);
}

void mbwInvalidateDevice(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex) {

    if (handle == nullptr) return;
    DeviceDescriptor device(static_cast<DeviceType>(deviceType), deviceIndex);
    handle->invalidateDevice(device);
}

void mbwInvalidateAllExcept(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex) {

    if (handle == nullptr) return;
    DeviceDescriptor device(static_cast<DeviceType>(deviceType), deviceIndex);
    handle->invalidateAllExcept(device);
}

void mbwTransferTo(
    MultiBackendWorkspaceHandle handle,
    int srcDeviceType, int srcDeviceIndex,
    int dstDeviceType, int dstDeviceIndex) {

    if (handle == nullptr) return;
    DeviceDescriptor src(static_cast<DeviceType>(srcDeviceType), srcDeviceIndex);
    DeviceDescriptor dst(static_cast<DeviceType>(dstDeviceType), dstDeviceIndex);
    handle->transferTo(src, dst);
}

void mbwEnsureValidOn(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex) {

    if (handle == nullptr) return;
    DeviceDescriptor device(static_cast<DeviceType>(deviceType), deviceIndex);
    handle->ensureValidOn(device);
}

void mbwSetFailNextTransfer(MultiBackendWorkspaceHandle handle, bool fail) {
    // CPU's transferToLocked only ever sees a self-transfer (see above), so this flag is
    // stored but never consulted: there is no cross-device copy path to fail here.
    if (handle == nullptr) return;
    handle->setFailNextTransfer(fail);
}

void mbwEnsureWorkspaceOnDevice(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex,
    sd::LongType minSize) {

    if (handle == nullptr) return;
    DeviceDescriptor device(static_cast<DeviceType>(deviceType), deviceIndex);
    handle->ensureWorkspaceOnDevice(device, minSize);
}

sd::LongType mbwGetTotalAllocatedSize(MultiBackendWorkspaceHandle handle) {
    if (handle == nullptr) return 0;
    return handle->getTotalAllocatedSize();
}

sd::LongType mbwGetAllocatedSizeOnDevice(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex) {

    if (handle == nullptr) return 0;
    DeviceDescriptor device(static_cast<DeviceType>(deviceType), deviceIndex);
    return handle->getAllocatedSizeOnDevice(device);
}

sd::LongType mbwGetCurrentOffset(MultiBackendWorkspaceHandle handle) {
    if (handle == nullptr) return 0;
    return handle->getCurrentOffset();
}

sd::LongType mbwGetCurrentOffsetOnDevice(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex) {

    if (handle == nullptr) return 0;
    DeviceDescriptor device(static_cast<DeviceType>(deviceType), deviceIndex);
    return handle->getCurrentOffsetOnDevice(device);
}

void mbwReleaseOnDevice(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex) {

    if (handle == nullptr) return;
    DeviceDescriptor device(static_cast<DeviceType>(deviceType), deviceIndex);
    handle->releaseOnDevice(device);
}

void mbwSyncDevice(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex) {

    if (handle == nullptr) return;
    DeviceDescriptor device(static_cast<DeviceType>(deviceType), deviceIndex);
    handle->syncDevice(device);
}

void mbwSyncAllDevices(MultiBackendWorkspaceHandle handle) {
    if (handle != nullptr) {
        handle->syncAllDevices();
    }
}

int mbwGetActiveDeviceCount(MultiBackendWorkspaceHandle handle) {
    if (handle == nullptr) return 0;
    return static_cast<int>(handle->getActiveDevices().size());
}

bool mbwHasDeviceAllocation(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex) {

    if (handle == nullptr) return false;
    DeviceDescriptor device(static_cast<DeviceType>(deviceType), deviceIndex);
    return handle->hasDeviceAllocation(device);
}

const char* mbwGetId(MultiBackendWorkspaceHandle handle) {
    if (handle == nullptr) return "";
    return handle->getId().c_str();
}

}  // extern "C"

}  // namespace memory
}  // namespace sd
