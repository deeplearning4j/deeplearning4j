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
#include <memory/cuda/CudaMemoryPool.h>
#include <execution/LaunchContext.h>
#include <helpers/logger.h>
#include <system/common.h>
#include <stdexcept>
#include <algorithm>
#include <cstring>
#include <cuda_runtime.h>

namespace sd {
namespace memory {

namespace {
inline void checkCuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        std::string errorMsg = std::string(msg) + ": " + cudaGetErrorString(err);
        THROW_EXCEPTION(errorMsg.c_str());
    }
}

// The current device's default launch-context stream (the one Workspace allocates,
// memsets and frees on); nullptr selects the legacy default stream.
inline cudaStream_t currentCudaStream() {
    auto stream = LaunchContext::defaultContext()->getCudaStream();
    return stream != nullptr ? *stream : nullptr;
}

inline void syncStream() {
    auto stream = LaunchContext::defaultContext()->getCudaStream();
    if (stream != nullptr) {
        checkCuda(cudaStreamSynchronize(*stream), "cudaStreamSynchronize failed");
    }
}

inline bool isCuda(const DeviceDescriptor& device) {
    return device.deviceType == DeviceType::CUDA_GPU;
}

inline bool isCpu(const DeviceDescriptor& device) {
    return device.deviceType == DeviceType::CPU;
}

// The CUDA build hosts CPU (plain-malloc host memory) and CUDA_GPU workspaces only.
void validateDescriptor(const DeviceDescriptor& device) {
    if (isCpu(device)) {
        if (device.deviceIndex != 0) {
            THROW_EXCEPTION("MultiBackendWorkspace CPU device index must be zero");
        }
        return;
    }
    if (!isCuda(device)) {
        THROW_EXCEPTION("CUDA MultiBackendWorkspace supports CPU and CUDA_GPU descriptors");
    }
    int deviceCount = 0;
    checkCuda(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount failed");
    if (device.deviceIndex < 0 || device.deviceIndex >= deviceCount) {
        THROW_EXCEPTION("CUDA MultiBackendWorkspace device index is out of range");
    }
}

// Makes a CUDA device current for the guard's lifetime and restores the caller's device.
// LaunchContext::defaultContext() is keyed by the current device, so Workspace allocations,
// frees and syncStream() issued under the guard use that device and its stream. Without
// peer access, pool memory is addressable only while its own device is current.
class CudaDeviceGuard {
public:
    // Cleanup paths pass throwOnError=false so host memory is still released when the
    // device cannot be selected (for example during CUDA teardown).
    explicit CudaDeviceGuard(const DeviceDescriptor& device, bool throwOnError = true) {
        if (!isCuda(device)) {
            return;
        }
        cudaError_t err = cudaGetDevice(&_previous);
        if (err == cudaSuccess && _previous != device.deviceIndex) {
            err = cudaSetDevice(device.deviceIndex);
            _restore = (err == cudaSuccess);
        }
        if (err != cudaSuccess && throwOnError) {
            checkCuda(err, "MultiBackendWorkspace could not select CUDA device");
        }
    }

    ~CudaDeviceGuard() {
        if (_restore) {
            cudaSetDevice(_previous);
        }
    }

    CudaDeviceGuard(const CudaDeviceGuard&) = delete;
    CudaDeviceGuard& operator=(const CudaDeviceGuard&) = delete;

private:
    int _previous = 0;
    bool _restore = false;
};

// Waits for the work queued on a device's default launch-context stream.
void syncDeviceStream(const DeviceDescriptor& device) {
    if (!isCuda(device)) {
        return;
    }
    CudaDeviceGuard guard(device);
    syncStream();
}

inline unsigned char* bytePointer(void* ptr) {
    return static_cast<unsigned char*>(ptr);
}

// One region of a mirror target: [0, bytes) must become its allocated prefix so the
// target's offsets match the source layout. 'reserved' is the prefix it already has.
struct MirrorRegion {
    MemoryType type;
    sd::LongType bytes;
    sd::LongType reserved;
};

// A shorter prefix (an empty region, or an earlier mirror of a source that has grown since)
// is extended by applyMirrorRegion; a longer prefix is a different layout and is refused.
sd::LongType checkMirrorPrefix(Workspace* target, MemoryType type, sd::LongType bytes) {
    const bool device = (type == MemoryType::DEVICE);
    const sd::LongType reserved =
        device ? target->getCurrentOffset() : target->getCurrentSecondaryOffset();
    if (reserved > bytes) {
        THROW_EXCEPTION(device ? "DEVICE mirror allocation layout does not match source"
                               : "HOST mirror allocation layout does not match source");
    }
    return reserved;
}

// Validates a target region without touching it.
MirrorRegion planMirrorRegion(Workspace* target, MemoryType type, sd::LongType bytes) {
    const bool device = (type == MemoryType::DEVICE);
    const sd::LongType reserved = checkMirrorPrefix(target, type, bytes);
    const sd::LongType capacity =
        device ? target->getCurrentSize() : target->getCurrentSecondarySize();
    if (bytes > capacity) {
        THROW_EXCEPTION("MultiBackendWorkspace mirror target is smaller than the source layout");
    }
    if (bytes > 0 && (device ? target->getDevicePointer() : target->getHostPointer()) == nullptr) {
        THROW_EXCEPTION("MultiBackendWorkspace mirror target pointer is null");
    }
    return MirrorRegion{type, bytes, reserved};
}

// Caller holds a CudaDeviceGuard for the target device (spills would land on the current one).
void applyMirrorRegion(Workspace* target, const MirrorRegion& region) {
    if (region.bytes == region.reserved) {
        return;
    }
    const bool device = (region.type == MemoryType::DEVICE);
    unsigned char* base =
        bytePointer(device ? target->getDevicePointer() : target->getHostPointer());
    void* ptr = target->allocateBytes(region.type, region.bytes - region.reserved);
    if (ptr != base + region.reserved) {
        THROW_EXCEPTION("MultiBackendWorkspace mirror requires contiguous workspace storage");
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
        // Already exists: grow each region that is short. Workspace::init frees and
        // reallocates on the CURRENT device with its stream, so select the owning device.
        // Reallocation does not copy, so a region that holds allocations keeps its storage.
        Workspace* workspace = it->second.workspace;
        const bool growDevice = !isCpu(device) && workspace->getCurrentSize() < size &&
                                workspace->getCurrentOffset() == 0;
        const bool growHost = workspace->getCurrentSecondarySize() < size &&
                              workspace->getCurrentSecondaryOffset() == 0;
        if (growDevice || growHost) {
            CudaDeviceGuard guard(device);
            // The regrown device region's zero fill is generation 0 of its storage: later users
            // wait for it on the GPU (workspace ledger), so no host barrier is needed here.
            workspace->expandTo(isCpu(device) ? 0 : std::max(size, workspace->getCurrentSize()),
                                std::max(size, workspace->getCurrentSecondarySize()));
        }
        return;
    }

    // Create new workspace
    // For CUDA devices, allocate both device (primary) and host (secondary) memory.
    // The Workspace constructor takes (primarySize, secondarySize) where on CUDA:
    //   primary = device memory (CudaMemoryPool), secondary = host (pinned) memory.
    // For CPU devices, allocate only secondary memory via plain malloc (no CUDA context
    // required and no GPU device memory).  The secondaryUsePlainMalloc flag routes the
    // secondary alloc through malloc/free instead of cudaHostAlloc/cudaFreeHost.
    DeviceAllocation allocation;
    bool isCpu = (device.deviceType == DeviceType::CPU);
    sd::LongType primarySize = isCpu ? 0 : size;
    sd::LongType secondarySize = size;
    bool secondaryUsePlainMalloc = isCpu;
    // The Workspace constructor allocates its primary on the current device.
    CudaDeviceGuard guard(device);
    allocation.workspace = new Workspace(primarySize, secondarySize, secondaryUsePlainMalloc);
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
    // The device region's zero fill is generation 0 of its storage: later users wait for it on
    // the GPU (workspace ledger).
}

void MultiBackendWorkspace::freeDeviceWorkspace(const DeviceDescriptor& device) {
    std::lock_guard<std::mutex> lock(_mutex);

    auto it = _deviceAllocations.find(device);
    if (it != _deviceAllocations.end()) {
        if (it->second.isOwned && it->second.workspace != nullptr) {
            // ~Workspace frees its device memory with the current device's stream.
            CudaDeviceGuard guard(device, false);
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
    // A CPU workspace has no device region: a DEVICE request would spill into the pool
    // of whichever GPU happens to be current.
    if (isCpu(device) && type != MemoryType::HOST) {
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

    // Allocate from workspace. Spills come from the current device's pool.
    void* ptr = nullptr;
    {
        CudaDeviceGuard guard(device);
        ptr = it->second.workspace->allocateBytes(type, numBytes);
    }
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

    // Call scopeIn on all device workspaces; scopeIn may regrow on the current device, and a
    // regrown region's zero fill orders its later users on the GPU (workspace ledger).
    for (auto& pair : _deviceAllocations) {
        if (pair.second.workspace != nullptr) {
            CudaDeviceGuard guard(pair.first);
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
            CudaDeviceGuard guard(pair.first);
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
    auto srcIt = _deviceAllocations.find(source);
    if (srcIt == _deviceAllocations.end() || srcIt->second.workspace == nullptr) {
        THROW_EXCEPTION("Source device has no workspace allocation");
    }
    // An allocation elsewhere invalidated this copy; mirroring it would overwrite newer data.
    if (srcIt->second.coherenceState == CoherenceState::INVALID) {
        THROW_EXCEPTION("MultiBackendWorkspace transfer source holds no valid copy");
    }

    // Spilled allocations are not contiguous with the workspace regions and cannot be
    // mirrored without per-allocation metadata.
    Workspace* src = srcIt->second.workspace;
    if (src->getSpilledSize() > 0 || src->getSpilledSecondarySize() > 0) {
        THROW_EXCEPTION("MultiBackendWorkspace cannot mirror spilled allocations");
    }

    // Source bytes are the allocated prefixes (offsets), not capacities. A CPU workspace
    // allocates HOST memory only, so its data is entirely in the secondary region.
    const bool srcCuda = isCuda(source);
    const bool tgtCuda = isCuda(target);
    const sd::LongType hostBytes = src->getCurrentSecondaryOffset();
    const sd::LongType deviceBytes = srcCuda ? src->getCurrentOffset() : 0;
    if (hostBytes > 0 && src->getHostPointer() == nullptr) {
        THROW_EXCEPTION("MultiBackendWorkspace HOST mirror pointer is null");
    }
    if (deviceBytes > 0 && src->getDevicePointer() == nullptr) {
        THROW_EXCEPTION("MultiBackendWorkspace DEVICE mirror pointer is null");
    }

    // Target layout, per the transferTo contract in MultiBackendWorkspace.h: CPU offset k and
    // CUDA DEVICE offset k hold the same allocation. A CUDA target mirrors the source DEVICE
    // region (a CPU source's HOST region) into its DEVICE region and a CUDA source's HOST
    // region into its HOST region; a CPU target mirrors a CUDA source's DEVICE region into its
    // HOST region. CUDA HOST allocations have no CPU counterpart.
    if (srcCuda && !tgtCuda && hostBytes > 0) {
        THROW_EXCEPTION("MultiBackendWorkspace cannot mirror CUDA HOST allocations onto a CPU workspace");
    }
    const sd::LongType targetDeviceBytes = tgtCuda ? (srcCuda ? deviceBytes : hostBytes) : 0;
    const sd::LongType targetHostBytes = tgtCuda ? (srcCuda ? hostBytes : 0) : deviceBytes;
    // A created or grown target region takes the capacity of the source region it mirrors.
    const sd::LongType deviceCapacity =
        tgtCuda ? (srcCuda ? src->getCurrentSize() : src->getCurrentSecondarySize()) : 0;
    const sd::LongType hostCapacity =
        tgtCuda ? (srcCuda ? src->getCurrentSecondarySize() : 0) : src->getCurrentSize();

    auto existing = _deviceAllocations.find(target);
    if (existing == _deviceAllocations.end() || existing->second.workspace == nullptr) {
        initDeviceWorkspace(target, std::max({deviceCapacity, hostCapacity, targetDeviceBytes,
                                              targetHostBytes, _config.initialSize}));
    } else {
        // A longer target prefix, or a target allocation that spilled outside the regions, is
        // a different layout. Growing a region reallocates it without copying, which would
        // leave its allocations pointing at freed memory, so only an empty region may grow.
        // All of these are refused before anything changes.
        Workspace* grown = existing->second.workspace;
        if (grown->getSpilledSize() > 0 || grown->getSpilledSecondarySize() > 0) {
            THROW_EXCEPTION("MultiBackendWorkspace mirror target holds spilled allocations");
        }
        const sd::LongType reservedDevice =
            checkMirrorPrefix(grown, MemoryType::DEVICE, targetDeviceBytes);
        const sd::LongType reservedHost = checkMirrorPrefix(grown, MemoryType::HOST, targetHostBytes);
        const bool growDevice = targetDeviceBytes > grown->getCurrentSize();
        const bool growHost = targetHostBytes > grown->getCurrentSecondarySize();
        if ((growDevice && reservedDevice > 0) || (growHost && reservedHost > 0)) {
            THROW_EXCEPTION("MultiBackendWorkspace mirror target is smaller than the source layout");
        }
        if (growDevice || growHost) {
            // Workspace::init reallocates on the current device and leaves a region alone
            // unless it is asked for more than it has.
            CudaDeviceGuard guard(target);
            grown->expandTo(growDevice ? std::max(targetDeviceBytes, deviceCapacity) : 0,
                            growHost ? std::max(targetHostBytes, hostCapacity) : 0);
        }
    }

    // initDeviceWorkspace may have inserted into the map, which invalidates iterators.
    srcIt = _deviceAllocations.find(source);
    auto dstIt = _deviceAllocations.find(target);
    Workspace* dst = dstIt->second.workspace;

    // Every size, pointer and target layout is validated before the first byte moves.
    const MirrorRegion deviceRegion = planMirrorRegion(dst, MemoryType::DEVICE, targetDeviceBytes);
    const MirrorRegion hostRegion = planMirrorRegion(dst, MemoryType::HOST, targetHostBytes);

    // Drain the producers of the source regions and the consumers of the target regions.
    syncDeviceStream(source);
    syncDeviceStream(target);
    {
        CudaDeviceGuard guard(target);
        applyMirrorRegion(dst, deviceRegion);
        applyMirrorRegion(dst, hostRegion);
    }
    // A failed copy leaves partial data: the target holds no valid copy until every byte moved.
    dstIt->second.coherenceState = CoherenceState::INVALID;

    // Test-only fault injection: fail here, before any byte moves, so the source (untouched
    // above) keeps whatever coherence state it already had and the target stays INVALID.
    if (_failNextTransfer.exchange(false)) {
        THROW_EXCEPTION("MultiBackendWorkspace test-injected transfer failure");
    }

    // Each copy runs on the device that can address its device-side memory, on that device's
    // launch-context stream, and is drained before the next step.
    if (srcCuda && tgtCuda) {
        if (hostBytes > 0) {
            std::memcpy(dst->getHostPointer(), src->getHostPointer(), static_cast<size_t>(hostBytes));
        }
        if (deviceBytes > 0) {
            // The peer API also works without peer access (the driver stages through host
            // memory); a plain copy cannot address another device's pool memory.
            CudaDeviceGuard guard(target);
            // The pool wrappers order reused workspace storage after the users of its earlier
            // generations and record the copy as an access of the current one.
            checkCuda(CudaMemoryPool::memcpyPeerAsync(dst->getDevicePointer(), target.deviceIndex,
                                                      src->getDevicePointer(), source.deviceIndex,
                                                      static_cast<size_t>(deviceBytes), currentCudaStream()),
                      "cudaMemcpyPeerAsync failed");
            syncStream();
        }
    } else if (srcCuda) {
        if (deviceBytes > 0) {
            CudaDeviceGuard guard(source);
            checkCuda(CudaMemoryPool::memcpyAsync(dst->getHostPointer(), src->getDevicePointer(),
                                                  static_cast<size_t>(deviceBytes), cudaMemcpyDeviceToHost,
                                                  currentCudaStream()),
                      "cudaMemcpyAsync DeviceToHost failed");
            syncStream();
        }
    } else if (tgtCuda) {
        if (hostBytes > 0) {
            CudaDeviceGuard guard(target);
            checkCuda(CudaMemoryPool::memcpyAsync(dst->getDevicePointer(), src->getHostPointer(),
                                                  static_cast<size_t>(hostBytes), cudaMemcpyHostToDevice,
                                                  currentCudaStream()),
                      "cudaMemcpyAsync HostToDevice failed");
            syncStream();
        }
    }

    dstIt->second.coherenceState = CoherenceState::SHARED;
    dstIt->second.version = srcIt->second.version;
    srcIt->second.coherenceState = CoherenceState::SHARED;
    _totalTransfers++;
}

void MultiBackendWorkspace::ensureValidOn(const DeviceDescriptor& device) {
    validateDescriptor(device);
    // Both locks are held across the source choice and the copy, so no other thread can
    // invalidate the chosen source in between (transferTo would re-lock: use the locked body).
    std::scoped_lock<std::mutex, std::mutex> lock(_transferMutex, _mutex);

    auto it = _deviceAllocations.find(device);
    if (it != _deviceAllocations.end() &&
        it->second.coherenceState != CoherenceState::INVALID) {
        return;  // Already valid
    }

    // Mirror the newest valid copy.
    bool found = false;
    DeviceDescriptor source;
    sd::LongType newest = 0;
    for (const auto& pair : _deviceAllocations) {
        if (pair.first != device && pair.second.workspace != nullptr &&
            pair.second.coherenceState != CoherenceState::INVALID &&
            (!found || pair.second.version > newest)) {
            source = pair.first;
            newest = pair.second.version;
            found = true;
        }
    }

    if (found) {
        transferToLocked(source, device);
        return;
    }
    // Only a workspace that holds nothing yet may start fresh; otherwise every copy was
    // invalidated and an empty workspace would pass for the lost data.
    if (!_deviceAllocations.empty()) {
        THROW_EXCEPTION("MultiBackendWorkspace has no valid copy to restore");
    }
    initDeviceWorkspace(device, _config.initialSize);
}

void MultiBackendWorkspace::syncDevice(const DeviceDescriptor& device) {
    validateDescriptor(device);
    // Restores the caller's device; a CPU workspace has nothing queued.
    syncDeviceStream(device);
}

void MultiBackendWorkspace::syncAllDevices() {
    // Snapshot under the lock; syncing must not hold it.
    for (const auto& device : getActiveDevices()) {
        syncDevice(device);
    }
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
        if (device.deviceType == DeviceType::CPU) {
            return it->second.workspace->getCurrentSecondaryOffset();
        }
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
            // ~Workspace frees its device memory with the current device's stream.
            CudaDeviceGuard guard(pair.first, false);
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
