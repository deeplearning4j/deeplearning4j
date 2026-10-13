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
// Multi-backend workspace for device-aware memory management
//

#ifndef LIBND4J_MULTI_BACKEND_WORKSPACE_H
#define LIBND4J_MULTI_BACKEND_WORKSPACE_H

#include <memory/Workspace.h>
#include <memory/MemoryType.h>
#include <system/common.h>

#include <atomic>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <string>
#include <memory>

namespace sd {
namespace memory {

/**
 * Coherence state for multi-device memory (MSI-like protocol)
 */
enum class CoherenceState : int {
    INVALID = 0,    // Data is stale/not present
    SHARED = 1,     // Data is valid for reading, shared with other devices
    EXCLUSIVE = 2,  // Data is valid, only copy
    MODIFIED = 3    // Data has been modified, only valid copy
};

/**
 * Device type enumeration
 */
enum class DeviceType : int {
    CPU = 0,
    CUDA_GPU = 1,
    ROCM_GPU = 2,
    TPU = 3,
    VULKAN_GPU = 4,
    UNKNOWN = 99
};

/**
 * Device descriptor - identifies a specific compute device
 */
struct SD_LIB_EXPORT DeviceDescriptor {
    DeviceType deviceType;
    int deviceIndex;
    std::string deviceId;

    DeviceDescriptor() : deviceType(DeviceType::CPU), deviceIndex(0), deviceId("cpu:0") {}
    DeviceDescriptor(DeviceType type, int index)
        : deviceType(type), deviceIndex(index) {
        const char* prefix = type == DeviceType::CPU ? "cpu:" :
                             type == DeviceType::CUDA_GPU ? "cuda:" :
                             type == DeviceType::VULKAN_GPU ? "vulkan:" : "device:";
        deviceId = std::string(prefix) + std::to_string(index);
    }

    bool operator==(const DeviceDescriptor& other) const {
        return deviceType == other.deviceType && deviceIndex == other.deviceIndex;
    }

    bool operator!=(const DeviceDescriptor& other) const {
        return !(*this == other);
    }
};

/**
 * Hash function for DeviceDescriptor (for use in unordered_map)
 */
struct DeviceDescriptorHash {
    std::size_t operator()(const DeviceDescriptor& d) const {
        return std::hash<int>()(static_cast<int>(d.deviceType)) ^
               (std::hash<int>()(d.deviceIndex) << 1);
    }
};

/**
 * Per-device workspace allocation info
 */
struct DeviceAllocation {
    Workspace* workspace;           // The underlying workspace
    CoherenceState coherenceState;  // Current coherence state
    sd::LongType version;           // Version number for coherence
    bool isOwned;                   // Whether we own the workspace (for cleanup)

    DeviceAllocation()
        : workspace(nullptr), coherenceState(CoherenceState::INVALID),
          version(0), isOwned(false) {}
};

/**
 * Configuration for multi-backend workspace
 */
struct SD_LIB_EXPORT MultiBackendWorkspaceConfig {
    sd::LongType initialSize;
    sd::LongType maxSize;
    bool crossDeviceMirroring;
    bool asyncTransfers;
    DeviceDescriptor primaryDevice;

    MultiBackendWorkspaceConfig()
        : initialSize(0), maxSize(LLONG_MAX),
          crossDeviceMirroring(false), asyncTransfers(true) {}
};

/**
 * Multi-backend workspace that manages memory across multiple devices.
 * Provides coherence tracking and cross-device transfers.
 */
class SD_LIB_EXPORT MultiBackendWorkspace {
protected:
    std::string _id;
    MultiBackendWorkspaceConfig _config;

    // Per-device workspaces
    std::unordered_map<DeviceDescriptor, DeviceAllocation, DeviceDescriptorHash> _deviceAllocations;

    // Primary device (owner of authoritative data)
    DeviceDescriptor _primaryDevice;

    // Global version counter for coherence
    std::atomic<sd::LongType> _globalVersion;

    // Scope tracking
    std::atomic<int> _scopeDepth;
    std::atomic<bool> _scopeActive;

    // Thread safety
    mutable std::mutex _mutex;
    mutable std::mutex _transferMutex;

    // Statistics
    std::atomic<sd::LongType> _totalAllocations;
    std::atomic<sd::LongType> _totalDeallocations;
    std::atomic<sd::LongType> _totalTransfers;

    // Test-only fault injection: when true, the next transferToLocked attempt throws right
    // after the target is marked INVALID and before any byte moves, then clears itself. A
    // single-device backend (CPU) never reaches the check because transferToLocked only
    // ever sees a self-transfer there.
    std::atomic<bool> _failNextTransfer{false};

    // Internal helpers
    void initDeviceWorkspace(const DeviceDescriptor& device, sd::LongType size);
    void freeDeviceWorkspace(const DeviceDescriptor& device);
    void invalidateOtherDevices(const DeviceDescriptor& exceptDevice);
    // transferTo body; the caller holds _transferMutex and _mutex (in that order).
    void transferToLocked(const DeviceDescriptor& source, const DeviceDescriptor& target);

public:
    /**
     * Constructor with configuration
     */
    explicit MultiBackendWorkspace(const MultiBackendWorkspaceConfig& config,
                                    const std::string& id = "");

    /**
     * Constructor with simple parameters
     */
    MultiBackendWorkspace(sd::LongType initialSize = 0,
                          const DeviceDescriptor& primaryDevice = DeviceDescriptor());

    /**
     * Destructor - cleans up all device allocations
     */
    ~MultiBackendWorkspace();

    // Prevent copying
    MultiBackendWorkspace(const MultiBackendWorkspace&) = delete;
    MultiBackendWorkspace& operator=(const MultiBackendWorkspace&) = delete;

    // Allow moving
    MultiBackendWorkspace(MultiBackendWorkspace&& other) noexcept;
    MultiBackendWorkspace& operator=(MultiBackendWorkspace&& other) noexcept;

    // ========================
    // Identification
    // ========================

    const std::string& getId() const { return _id; }
    void setId(const std::string& id) { _id = id; }

    // ========================
    // Device Management
    // ========================

    /**
     * Get the primary device. Returned by value: setPrimaryDevice may replace it.
     */
    DeviceDescriptor getPrimaryDevice() const {
        std::lock_guard<std::mutex> lock(_mutex);
        return _primaryDevice;
    }

    /**
     * Set the primary device
     */
    void setPrimaryDevice(const DeviceDescriptor& device);

    /**
     * Get all devices with allocations
     */
    std::vector<DeviceDescriptor> getActiveDevices() const;

    /**
     * Check if device has an allocation
     */
    bool hasDeviceAllocation(const DeviceDescriptor& device) const;

    // ========================
    // Allocation
    // ========================

    /**
     * Allocate bytes on the primary device
     */
    void* allocateBytes(sd::LongType numBytes);

    /**
     * Allocate bytes on a specific device.
     *
     * Every allocation makes its device the only valid copy (EXCLUSIVE at a new version)
     * and invalidates the others, unless crossDeviceMirroring is set. It does not fetch
     * anything first: a caller that continues data held on another device must call
     * ensureValidOn for this device before allocating.
     *
     * A region that holds allocations is never reallocated (reallocation does not copy): an
     * allocation that does not fit spills, and the next scopeIn sizes the region for the
     * whole cycle.
     */
    void* allocateBytes(const DeviceDescriptor& device, sd::LongType numBytes);

    /**
     * Allocate bytes with memory type specification
     */
    void* allocateBytes(const DeviceDescriptor& device, MemoryType type, sd::LongType numBytes);

    /**
     * Get the underlying workspace for a device
     */
    Workspace* getDeviceWorkspace(const DeviceDescriptor& device);

    /**
     * Ensure workspace exists on device with minimum size.
     *
     * An empty region grows to minSize; a region that holds allocations is not
     * reallocated (reallocation does not copy). A new workspace is INVALID while
     * another device holds a valid copy, and EXCLUSIVE otherwise.
     */
    void ensureWorkspaceOnDevice(const DeviceDescriptor& device, sd::LongType minSize = 0);

    // ========================
    // Scope Management
    // ========================

    /**
     * Enter workspace scope
     */
    void scopeIn();

    /**
     * Exit workspace scope
     */
    void scopeOut();

    /**
     * Check if scope is active
     */
    bool isScopeActive() const { return _scopeActive.load(); }

    /**
     * Get current scope depth
     */
    int getScopeDepth() const { return _scopeDepth.load(); }

    // ========================
    // Coherence Management
    // ========================

    /**
     * Get coherence state for a device
     */
    CoherenceState getCoherenceState(const DeviceDescriptor& device) const;

    /**
     * Set coherence state for a device
     */
    void setCoherenceState(const DeviceDescriptor& device, CoherenceState state);

    /**
     * Enable or disable crossDeviceMirroring after construction: when true, allocateBytes keeps
     * every other device that already holds a valid copy SHARED instead of invalidating it (see
     * the constructor docs). Every read of this flag (in allocateBytes) takes the same lock this
     * setter takes, so there is no window where a reader observes a torn value. Takes effect on
     * the next allocateBytes call; it does not retroactively change the coherence state of copies
     * that already exist.
     */
    void setCrossDeviceMirroring(bool enabled);

    /**
     * Get the current crossDeviceMirroring flag.
     */
    bool isCrossDeviceMirroring() const;

    /**
     * Mark data as modified on a device (invalidates others)
     */
    void markModified(const DeviceDescriptor& device);

    /**
     * Invalidate data on a device
     */
    void invalidateDevice(const DeviceDescriptor& device);

    /**
     * Invalidate all devices except the specified one
     */
    void invalidateAllExcept(const DeviceDescriptor& device);

    /**
     * Get the current global version
     */
    sd::LongType getGlobalVersion() const { return _globalVersion.load(); }

    /**
     * Get the version on a specific device
     */
    sd::LongType getDeviceVersion(const DeviceDescriptor& device) const;

    // ========================
    // Transfers
    // ========================

    /**
     * Mirror the allocated prefix of the source workspace onto the target (synchronous).
     *
     * Offsets line up across devices: a CPU allocation at HOST offset k and a device
     * allocation at DEVICE offset k are the same allocation (on Vulkan, DEVICE offset k is
     * byte k of the DEVICE allocations concatenated in allocation order). A device target
     * receives the source DEVICE bytes, or a CPU source's HOST bytes, in its DEVICE region,
     * and a device source's HOST bytes in its HOST region. A CPU target receives a device
     * source's DEVICE bytes in its HOST region; device HOST allocations have no CPU
     * counterpart, so mirroring them onto a CPU workspace is refused.
     *
     * The source must hold a valid copy. A shorter target prefix is extended to the mirrored
     * length so later allocations land after the mirrored data. A longer target prefix,
     * spilled allocations on either side, a target region that would have to be reallocated
     * while it holds allocations (reallocation does not copy), or two devices with no copy
     * path between them (Vulkan devices that share no memory) is refused before anything
     * changes. The target is INVALID while bytes move, so a failed copy leaves it INVALID;
     * afterwards both devices are SHARED at the source version. A self-transfer is a no-op.
     */
    void transferTo(const DeviceDescriptor& source, const DeviceDescriptor& target);

    /**
     * Make the device hold a valid copy: nothing to do if it already does, otherwise mirror
     * the newest valid copy onto it (see transferTo), preferring among copies of that version
     * one with a copy path to the device. A workspace that holds nothing yet
     * starts fresh on the device. When every copy has been invalidated this throws rather
     * than pass an empty workspace off as the lost data.
     */
    void ensureValidOn(const DeviceDescriptor& device);

    /**
     * Make the workspace's data valid ahead of use on a device without disturbing the
     * primary device or any coherence state beyond what ensureValidOn already defines: a
     * no-op if the device already holds a valid copy, otherwise the same mirror that
     * ensureValidOn performs. This is the public "prefetch" entry point; it exists so
     * callers can warm a device before switching to it without naming ensureValidOn's
     * restore-from-loss contract explicitly.
     */
    void prefetchTo(const DeviceDescriptor& device) { ensureValidOn(device); }

    /**
     * Test-only fault injection: make the next transferToLocked copy on this workspace
     * throw after the target has been marked INVALID but before any byte moves. The source
     * is left untouched (still whatever valid state it had), the target stays INVALID, and a
     * following real transfer attempt is unaffected (the flag is consumed on first use). CPU
     * is single-device and transferToLocked there only ever sees a self-transfer, so this
     * flag has no observable effect on the CPU backend.
     */
    void setFailNextTransfer(bool fail) { _failNextTransfer.store(fail); }

    /**
     * Synchronize a device (wait for pending operations)
     */
    void syncDevice(const DeviceDescriptor& device);

    /**
     * Synchronize all devices
     */
    void syncAllDevices();

    // ========================
    // Size and Statistics
    // ========================

    /**
     * Get total allocated size across all devices
     */
    sd::LongType getTotalAllocatedSize() const;

    /**
     * Get allocated size on a specific device
     */
    sd::LongType getAllocatedSizeOnDevice(const DeviceDescriptor& device) const;

    /**
     * Get current offset on primary device
     */
    sd::LongType getCurrentOffset() const;

    /**
     * Get current offset on a specific device
     */
    sd::LongType getCurrentOffsetOnDevice(const DeviceDescriptor& device) const;

    /**
     * Get spilled size on primary device
     */
    sd::LongType getSpilledSize() const;

    /**
     * Get total allocation count
     */
    sd::LongType getTotalAllocationCount() const { return _totalAllocations.load(); }

    /**
     * Get total transfer count
     */
    sd::LongType getTotalTransferCount() const { return _totalTransfers.load(); }

    // ========================
    // Cleanup
    // ========================

    /**
     * Destroy the workspace and free all memory
     */
    void destroy();

    /**
     * Release memory on a specific device
     */
    void releaseOnDevice(const DeviceDescriptor& device);

    /**
     * Reset statistics
     */
    void resetStatistics();

    /**
     * Clone the workspace configuration (not the data)
     */
    MultiBackendWorkspace* clone() const;
};

/**
 * Opaque handle for external bindings (Java/Python)
 */
typedef MultiBackendWorkspace* MultiBackendWorkspaceHandle;

// ========================
// C-style API for opaque bindings
// ========================

extern "C" {

/**
 * Create a new multi-backend workspace
 */
SD_LIB_EXPORT MultiBackendWorkspaceHandle createMultiBackendWorkspace(
    sd::LongType initialSize,
    int primaryDeviceType,
    int primaryDeviceIndex);

/**
 * Create workspace with full configuration
 */
SD_LIB_EXPORT MultiBackendWorkspaceHandle createMultiBackendWorkspaceWithConfig(
    sd::LongType initialSize,
    sd::LongType maxSize,
    bool crossDeviceMirroring,
    bool asyncTransfers,
    int primaryDeviceType,
    int primaryDeviceIndex,
    const char* id);

/**
 * Destroy a multi-backend workspace and free all memory
 */
SD_LIB_EXPORT void destroyMultiBackendWorkspace(MultiBackendWorkspaceHandle handle);

/**
 * Allocate bytes on the primary device
 */
SD_LIB_EXPORT void* mbwAllocateBytes(MultiBackendWorkspaceHandle handle, sd::LongType numBytes);

/**
 * Allocate bytes on a specific device
 */
SD_LIB_EXPORT void* mbwAllocateBytesOnDevice(
    MultiBackendWorkspaceHandle handle,
    sd::LongType numBytes,
    int deviceType,
    int deviceIndex);

/**
 * Enter workspace scope
 */
SD_LIB_EXPORT void mbwScopeIn(MultiBackendWorkspaceHandle handle);

/**
 * Exit workspace scope
 */
SD_LIB_EXPORT void mbwScopeOut(MultiBackendWorkspaceHandle handle);

/**
 * Check if scope is active
 */
SD_LIB_EXPORT bool mbwIsScopeActive(MultiBackendWorkspaceHandle handle);

/**
 * Get coherence state for a device
 */
SD_LIB_EXPORT int mbwGetCoherenceState(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex);

/**
 * Set coherence state for a device
 */
SD_LIB_EXPORT void mbwSetCoherenceState(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex,
    int state);

/**
 * Enable or disable crossDeviceMirroring after construction. See
 * MultiBackendWorkspace::setCrossDeviceMirroring for the safety contract.
 */
SD_LIB_EXPORT void mbwSetCrossDeviceMirroring(
    MultiBackendWorkspaceHandle handle,
    bool enabled);

/**
 * Mark data as modified on a device
 */
SD_LIB_EXPORT void mbwMarkModified(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex);

/**
 * Mark a device's copy stale
 */
SD_LIB_EXPORT void mbwInvalidateDevice(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex);

/**
 * Invalidate every device's copy except the one given.
 */
SD_LIB_EXPORT void mbwInvalidateAllExcept(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex);

/**
 * Transfer data between devices
 */
SD_LIB_EXPORT void mbwTransferTo(
    MultiBackendWorkspaceHandle handle,
    int srcDeviceType, int srcDeviceIndex,
    int dstDeviceType, int dstDeviceIndex);

/**
 * Ensure data is valid on a device
 */
SD_LIB_EXPORT void mbwEnsureValidOn(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex);

/**
 * Test-only fault injection: make the next transferTo on this workspace fail after the
 * target is marked INVALID and before any byte moves. The source is left untouched, the
 * target stays INVALID, and the flag is consumed (cleared) by the first transfer attempt
 * that follows, whether or not that attempt was the one that failed. CPU is single-device
 * and never reaches the check, so this is a documented no-op there.
 */
SD_LIB_EXPORT void mbwSetFailNextTransfer(
    MultiBackendWorkspaceHandle handle,
    bool fail);

/**
 * Ensure a workspace exists on a device with at least minSize bytes. A region
 * that holds allocations is not reallocated; a new workspace is INVALID while
 * another device holds a valid copy.
 */
SD_LIB_EXPORT void mbwEnsureWorkspaceOnDevice(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex,
    sd::LongType minSize);

/**
 * Get total allocated size
 */
SD_LIB_EXPORT sd::LongType mbwGetTotalAllocatedSize(MultiBackendWorkspaceHandle handle);

/**
 * Get allocated size on a device
 */
SD_LIB_EXPORT sd::LongType mbwGetAllocatedSizeOnDevice(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex);

/**
 * Get current offset
 */
SD_LIB_EXPORT sd::LongType mbwGetCurrentOffset(MultiBackendWorkspaceHandle handle);

/**
 * Get current offset on a specific device.
 */
SD_LIB_EXPORT sd::LongType mbwGetCurrentOffsetOnDevice(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex);

/**
 * Release memory on a specific device
 */
SD_LIB_EXPORT void mbwReleaseOnDevice(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex);

/**
 * Synchronize a device
 */
SD_LIB_EXPORT void mbwSyncDevice(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex);

/**
 * Synchronize all devices
 */
SD_LIB_EXPORT void mbwSyncAllDevices(MultiBackendWorkspaceHandle handle);

/**
 * Get number of active devices
 */
SD_LIB_EXPORT int mbwGetActiveDeviceCount(MultiBackendWorkspaceHandle handle);

/**
 * Check if device has allocation
 */
SD_LIB_EXPORT bool mbwHasDeviceAllocation(
    MultiBackendWorkspaceHandle handle,
    int deviceType,
    int deviceIndex);

/**
 * Get workspace ID
 */
SD_LIB_EXPORT const char* mbwGetId(MultiBackendWorkspaceHandle handle);

}  // extern "C"

}  // namespace memory
}  // namespace sd

#endif  // LIBND4J_MULTI_BACKEND_WORKSPACE_H
