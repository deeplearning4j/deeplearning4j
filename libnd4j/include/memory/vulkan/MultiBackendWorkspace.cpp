/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <memory/MultiBackendWorkspace.h>
#include <system/common.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <execution/vulkan/VulkanExecutionStream.h>
#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanDeviceManager.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <helpers/logger.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace sd {
namespace memory {
namespace {

bool isVulkan(const DeviceDescriptor& device) {
  return device.deviceType == DeviceType::VULKAN_GPU;
}

bool isHost(const DeviceDescriptor& device) {
  return device.deviceType == DeviceType::CPU;
}

// Two Vulkan devices copy directly when they share memory, or stage through host memory
// otherwise (VulkanExecutionStream::enqueueCopyThroughHost). A copy is refused only when
// cross-device transfer is unavailable (invalid or lost Vulkan device context).
bool vulkanCopyRefused(const DeviceDescriptor& source, const DeviceDescriptor& target,
                       std::string* reason) {
  return isVulkan(source) && isVulkan(target) &&
         source.deviceIndex != target.deviceIndex &&
         !graph::VulkanExecutionStream::isCrossDeviceTransferAvailable(
             source.deviceIndex, target.deviceIndex, reason);
}

bool vulkanCopyIsDirect(const DeviceDescriptor& source, const DeviceDescriptor& target) {
  return !isVulkan(source) || !isVulkan(target) ||
         source.deviceIndex == target.deviceIndex ||
         graph::VulkanExecutionStream::isCrossDeviceCopySupported(
             source.deviceIndex, target.deviceIndex, nullptr);
}

void validateDescriptor(const DeviceDescriptor& device) {
  if (isHost(device)) {
    if (device.deviceIndex != 0)
      THROW_EXCEPTION("MultiBackendWorkspace CPU device index must be zero");
    return;
  }
  if (!isVulkan(device))
    THROW_EXCEPTION("Vulkan MultiBackendWorkspace supports CPU and VULKAN_GPU descriptors");

  auto& manager = graph::VulkanDeviceManager::getInstance();
  if (!manager.initialize() || device.deviceIndex < 0 ||
      device.deviceIndex >= manager.deviceCount())
    THROW_EXCEPTION("Vulkan MultiBackendWorkspace device descriptor is unavailable");
  if (graph::VulkanDeviceContext::getContext(device.deviceIndex) == nullptr)
    THROW_EXCEPTION("Vulkan MultiBackendWorkspace could not create device context");
}

class CurrentDeviceGuard {
 public:
  explicit CurrentDeviceGuard(const DeviceDescriptor& device)
      : manager_(graph::VulkanDeviceManager::getInstance()),
        previous_(graph::VulkanDeviceManager::currentDeviceId()), changed_(false) {
    if (isVulkan(device)) {
      changed_ = previous_ != device.deviceIndex;
      if (changed_ && !manager_.setCurrentDevice(device.deviceIndex))
        THROW_EXCEPTION("Vulkan MultiBackendWorkspace could not select device");
    }
  }
  ~CurrentDeviceGuard() {
    if (changed_ && previous_ >= 0 && previous_ < manager_.deviceCount())
      manager_.setCurrentDevice(previous_);
  }
 private:
  graph::VulkanDeviceManager& manager_;
  int previous_;
  bool changed_;
};

graph::VulkanExecutionStream* copyStream(int deviceId) {
  auto* stream = graph::VulkanExecutionStream::defaultCopy(deviceId);
  if (stream == nullptr)
    THROW_EXCEPTION("Vulkan MultiBackendWorkspace could not acquire copy stream");
  return stream;
}

void synchronizeVulkan(int deviceId) {
  if (!graph::VulkanExecutionStream::synchronizeDevice(deviceId))
    THROW_EXCEPTION("Vulkan MultiBackendWorkspace device synchronization failed");
}

sd::LongType allocationBytes(void* token, int expectedDevice) {
  graph::VulkanAllocRecord record;
  if (!graph::VulkanMemoryPool::getInstance().queryRecord(token, record) ||
      record.deviceId != expectedDevice)
    THROW_EXCEPTION("Vulkan MultiBackendWorkspace encountered an invalid allocation token");
  if (record.logicalSize >
      static_cast<VkDeviceSize>(std::numeric_limits<sd::LongType>::max()))
    THROW_EXCEPTION("Vulkan MultiBackendWorkspace allocation size exceeds LongType");
  return static_cast<sd::LongType>(record.logicalSize);
}

sd::LongType checkedAdd(sd::LongType left, sd::LongType right,
                        const char* message) {
  if (left < 0 || right < 0 ||
      left > std::numeric_limits<sd::LongType>::max() - right)
    THROW_EXCEPTION(message);
  return left + right;
}

std::vector<sd::LongType> tokenSizes(const std::vector<void*>& tokens,
                                     int deviceId,
                                     sd::LongType* total = nullptr) {
  std::vector<sd::LongType> sizes;
  sizes.reserve(tokens.size());
  sd::LongType sum = 0;
  for (void* token : tokens) {
    const sd::LongType bytes = allocationBytes(token, deviceId);
    if (bytes <= 0)
      THROW_EXCEPTION("Vulkan MultiBackendWorkspace allocation token has invalid size");
    sum = checkedAdd(sum, bytes,
                     "Vulkan MultiBackendWorkspace allocation size overflow");
    sizes.push_back(bytes);
  }
  if (total != nullptr) *total = sum;
  return sizes;
}

void validateConfiguredSize(const MultiBackendWorkspaceConfig& config,
                            sd::LongType size) {
  if (size < 0)
    THROW_EXCEPTION("MultiBackendWorkspace size must be non-negative");
  if (config.maxSize < 0)
    THROW_EXCEPTION("MultiBackendWorkspace maximum size must be non-negative");
  if (config.maxSize > 0 && size > config.maxSize)
    THROW_EXCEPTION("MultiBackendWorkspace maximum size exceeded");
}

// The DEVICE allocations a Vulkan workspace offset counts, in allocation order.
struct TokenRun {
  std::vector<void*> tokens;
  std::vector<sd::LongType> sizes;
  sd::LongType bytes = 0;
};

// Every Vulkan DEVICE allocation is its own pool token, and scopeIn frees them all. scopeOut
// resets the offset but keeps the scope's tokens, so when no DEVICE allocation has spilled
// since the last scopeIn, the allocations the offset counts are the newest tokens: the
// shortest suffix whose sizes add up to the offset. Callers check the spill size first.
TokenRun liveTokens(const std::vector<void*>& tokens, sd::LongType offset,
                    int deviceId) {
  TokenRun run;
  size_t first = tokens.size();
  while (run.bytes < offset && first > 0) {
    --first;
    const sd::LongType bytes = allocationBytes(tokens[first], deviceId);
    if (bytes <= 0)
      THROW_EXCEPTION("Vulkan MultiBackendWorkspace allocation token has invalid size");
    run.bytes = checkedAdd(run.bytes, bytes,
                           "Vulkan MultiBackendWorkspace allocation size overflow");
    run.sizes.push_back(bytes);
  }
  if (run.bytes != offset)
    THROW_EXCEPTION("Vulkan MultiBackendWorkspace allocations do not match its offset");
  run.tokens.assign(tokens.begin() + first, tokens.end());
  std::reverse(run.sizes.begin(), run.sizes.end());
  return run;
}

}  // namespace

MultiBackendWorkspace::MultiBackendWorkspace(
    const MultiBackendWorkspaceConfig& config, const std::string& id)
    : _id(id.empty() ? "mbw_" +
                           std::to_string(reinterpret_cast<uintptr_t>(this))
                     : id),
      _config(config),
      _primaryDevice(config.primaryDevice),
      _globalVersion(0),
      _scopeDepth(0),
      _scopeActive(false),
      _totalAllocations(0),
      _totalDeallocations(0),
      _totalTransfers(0) {
  validateConfiguredSize(_config, config.initialSize);
  validateDescriptor(_primaryDevice);
  if (config.initialSize > 0)
    initDeviceWorkspace(_primaryDevice, config.initialSize);
}

MultiBackendWorkspace::MultiBackendWorkspace(
    sd::LongType initialSize, const DeviceDescriptor& primaryDevice)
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
  validateConfiguredSize(_config, initialSize);
  validateDescriptor(_primaryDevice);
  if (initialSize > 0) initDeviceWorkspace(_primaryDevice, initialSize);
}

MultiBackendWorkspace::~MultiBackendWorkspace() {
  try {
    destroy();
  } catch (...) {
    safeSetErrorContext(1, "Vulkan MultiBackendWorkspace: destroying the workspace failed with an unknown exception");
    std::lock_guard<std::mutex> lock(_mutex);
    for (auto& entry : _deviceAllocations) {
      if (entry.second.isOwned && entry.second.workspace != nullptr) {
        delete entry.second.workspace;
        entry.second.workspace = nullptr;
      }
    }
    _deviceAllocations.clear();
  }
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
  other._deviceAllocations.clear();
}

MultiBackendWorkspace& MultiBackendWorkspace::operator=(
    MultiBackendWorkspace&& other) noexcept {
  if (this == &other) return *this;
  try {
    destroy();
  } catch (...) {
    safeSetErrorContext(1, "Vulkan MultiBackendWorkspace: destroying the previous workspace during move assignment failed with an unknown exception");
    std::lock_guard<std::mutex> lock(_mutex);
    for (auto& entry : _deviceAllocations) {
      if (entry.second.isOwned && entry.second.workspace != nullptr)
        delete entry.second.workspace;
    }
    _deviceAllocations.clear();
  }
  std::scoped_lock<std::mutex, std::mutex> lock(_mutex, other._mutex);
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
  return *this;
}

void MultiBackendWorkspace::initDeviceWorkspace(
    const DeviceDescriptor& device, sd::LongType size) {
  validateConfiguredSize(_config, size);
  validateDescriptor(device);
  auto it = _deviceAllocations.find(device);
  if (it != _deviceAllocations.end() && it->second.workspace != nullptr) {
    Workspace* workspace = it->second.workspace;
    sd::LongType current = isHost(device)
                               ? workspace->getCurrentSecondarySize()
                               : workspace->getCurrentSize();
    if (current < size) {
      CurrentDeviceGuard guard(device);
      workspace->expandTo(isVulkan(device) ? size : 0, size);
    }
    return;
  }

  CurrentDeviceGuard guard(device);
  DeviceAllocation allocation;
  allocation.workspace =
      new Workspace(isVulkan(device) ? size : 0, size, isHost(device));
  // A fresh region holds none of the data: while another device holds a valid
  // copy it must be filled by a transfer before it is valid.
  bool validElsewhere = false;
  for (const auto& entry : _deviceAllocations)
    if (entry.first != device &&
        entry.second.coherenceState != CoherenceState::INVALID) {
      validElsewhere = true;
      break;
    }
  allocation.coherenceState =
      validElsewhere ? CoherenceState::INVALID : CoherenceState::EXCLUSIVE;
  allocation.version = _globalVersion.load();
  allocation.isOwned = true;
  _deviceAllocations[device] = allocation;
}

void MultiBackendWorkspace::freeDeviceWorkspace(
    const DeviceDescriptor& device) {
  std::lock_guard<std::mutex> lock(_mutex);
  auto it = _deviceAllocations.find(device);
  if (it == _deviceAllocations.end()) return;
  if (it->second.isOwned && it->second.workspace != nullptr) {
    delete it->second.workspace;
    ++_totalDeallocations;
  }
  _deviceAllocations.erase(it);
}

void MultiBackendWorkspace::invalidateOtherDevices(
    const DeviceDescriptor& exceptDevice) {
  for (auto& entry : _deviceAllocations)
    if (entry.first != exceptDevice)
      entry.second.coherenceState = CoherenceState::INVALID;
}

void MultiBackendWorkspace::setPrimaryDevice(
    const DeviceDescriptor& device) {
  validateDescriptor(device);
  std::lock_guard<std::mutex> lock(_mutex);
  _primaryDevice = device;
}

std::vector<DeviceDescriptor> MultiBackendWorkspace::getActiveDevices() const {
  std::lock_guard<std::mutex> lock(_mutex);
  std::vector<DeviceDescriptor> devices;
  devices.reserve(_deviceAllocations.size());
  for (const auto& entry : _deviceAllocations) devices.push_back(entry.first);
  return devices;
}

bool MultiBackendWorkspace::hasDeviceAllocation(
    const DeviceDescriptor& device) const {
  std::lock_guard<std::mutex> lock(_mutex);
  return _deviceAllocations.find(device) != _deviceAllocations.end();
}

void* MultiBackendWorkspace::allocateBytes(sd::LongType numBytes) {
  DeviceDescriptor primary;
  {
    std::lock_guard<std::mutex> lock(_mutex);
    primary = _primaryDevice;
  }
  return allocateBytes(primary, numBytes);
}

void* MultiBackendWorkspace::allocateBytes(
    const DeviceDescriptor& device, sd::LongType numBytes) {
  return allocateBytes(device, isVulkan(device) ? MemoryType::DEVICE
                                                : MemoryType::HOST,
                       numBytes);
}

void* MultiBackendWorkspace::allocateBytes(
    const DeviceDescriptor& device, MemoryType type, sd::LongType numBytes) {
  if (numBytes < 0)
    THROW_EXCEPTION("MultiBackendWorkspace allocation size must be non-negative");
  if (numBytes == 0) return nullptr;
  validateDescriptor(device);
  if (isHost(device) && type != MemoryType::HOST)
    THROW_EXCEPTION("CPU workspace cannot allocate Vulkan DEVICE memory");
  if (isVulkan(device) && type != MemoryType::DEVICE &&
      type != MemoryType::HOST)
    THROW_EXCEPTION("Unsupported Vulkan workspace memory type");

  std::lock_guard<std::mutex> lock(_mutex);
  auto it = _deviceAllocations.find(device);
  if (it == _deviceAllocations.end() || it->second.workspace == nullptr) {
    initDeviceWorkspace(device, std::max(numBytes, _config.initialSize));
    it = _deviceAllocations.find(device);
  }

  Workspace* workspace = it->second.workspace;
  const sd::LongType used =
      checkedAdd(workspace->getCurrentOffset(),
                 workspace->getCurrentSecondaryOffset(),
                 "MultiBackendWorkspace used-size overflow");
  validateConfiguredSize(
      _config, checkedAdd(used, numBytes,
                          "MultiBackendWorkspace allocation size overflow"));
  const sd::LongType requiredDevice =
      type == MemoryType::DEVICE
          ? checkedAdd(workspace->getCurrentOffset(), numBytes,
                       "MultiBackendWorkspace DEVICE size overflow")
          : workspace->getCurrentSize();
  const sd::LongType requiredHost =
      type == MemoryType::HOST
          ? checkedAdd(workspace->getCurrentSecondaryOffset(), numBytes,
                       "MultiBackendWorkspace HOST size overflow")
          : workspace->getCurrentSecondarySize();
  CurrentDeviceGuard guard(device);
  // Growing the HOST region reallocates it without copying, so a region that holds
  // allocations is never grown here: the allocation spills instead, and the next scopeIn
  // sizes the region for the whole cycle. DEVICE capacity is only accounting.
  const bool growDevice = requiredDevice > workspace->getCurrentSize();
  const bool growHost = requiredHost > workspace->getCurrentSecondarySize() &&
                        workspace->getCurrentSecondaryOffset() == 0;
  if (growDevice || growHost)
    workspace->expandTo(growDevice ? requiredDevice : 0, growHost ? requiredHost : 0);
  void* ptr = workspace->allocateBytes(type, numBytes);
  ++_totalAllocations;
  it->second.version = ++_globalVersion;
  if (!_config.crossDeviceMirroring) {
    // This device holds the only valid copy
    it->second.coherenceState = CoherenceState::EXCLUSIVE;
    invalidateOtherDevices(device);
  } else {
    // Mirroring keeps the other copies valid, so none may claim sole ownership:
    // every valid copy is SHARED, and this one is EXCLUSIVE only when no other is.
    bool shared = false;
    for (auto& entry : _deviceAllocations)
      if (entry.first != device &&
          entry.second.coherenceState != CoherenceState::INVALID) {
        entry.second.coherenceState = CoherenceState::SHARED;
        shared = true;
      }
    it->second.coherenceState =
        shared ? CoherenceState::SHARED : CoherenceState::EXCLUSIVE;
  }
  return ptr;
}

Workspace* MultiBackendWorkspace::getDeviceWorkspace(
    const DeviceDescriptor& device) {
  std::lock_guard<std::mutex> lock(_mutex);
  auto it = _deviceAllocations.find(device);
  return it == _deviceAllocations.end() ? nullptr : it->second.workspace;
}

void MultiBackendWorkspace::ensureWorkspaceOnDevice(
    const DeviceDescriptor& device, sd::LongType minSize) {
  std::lock_guard<std::mutex> lock(_mutex);
  initDeviceWorkspace(device, std::max(minSize, _config.initialSize));
}

void MultiBackendWorkspace::scopeIn() {
  std::lock_guard<std::mutex> lock(_mutex);
  _scopeActive = true;
  // Only the outermost scope recycles the workspaces. A nested scope runs while
  // the outer scope's allocations are live: scopeIn releases every DEVICE token
  // and may regrow the HOST region, which would free or move memory in use.
  if (++_scopeDepth > 1) return;
  for (auto& entry : _deviceAllocations) {
    CurrentDeviceGuard guard(entry.first);
    if (entry.second.workspace != nullptr) entry.second.workspace->scopeIn();
  }
}

void MultiBackendWorkspace::scopeOut() {
  std::lock_guard<std::mutex> lock(_mutex);
  if (_scopeDepth > 0) --_scopeDepth;
  // Leaving a nested scope keeps the outer scope's allocations: only the
  // outermost exit resets the offsets.
  if (_scopeDepth != 0) return;
  _scopeActive = false;
  for (auto& entry : _deviceAllocations) {
    CurrentDeviceGuard guard(entry.first);
    if (entry.second.workspace != nullptr) entry.second.workspace->scopeOut();
  }
}

CoherenceState MultiBackendWorkspace::getCoherenceState(
    const DeviceDescriptor& device) const {
  std::lock_guard<std::mutex> lock(_mutex);
  auto it = _deviceAllocations.find(device);
  return it == _deviceAllocations.end() ? CoherenceState::INVALID
                                        : it->second.coherenceState;
}

void MultiBackendWorkspace::setCoherenceState(
    const DeviceDescriptor& device, CoherenceState state) {
  std::lock_guard<std::mutex> lock(_mutex);
  auto it = _deviceAllocations.find(device);
  if (it != _deviceAllocations.end()) it->second.coherenceState = state;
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
  if (it == _deviceAllocations.end()) return;
  it->second.coherenceState = CoherenceState::MODIFIED;
  it->second.version = ++_globalVersion;
  invalidateOtherDevices(device);
}

void MultiBackendWorkspace::invalidateDevice(
    const DeviceDescriptor& device) {
  setCoherenceState(device, CoherenceState::INVALID);
}

void MultiBackendWorkspace::invalidateAllExcept(
    const DeviceDescriptor& device) {
  std::lock_guard<std::mutex> lock(_mutex);
  invalidateOtherDevices(device);
}

sd::LongType MultiBackendWorkspace::getDeviceVersion(
    const DeviceDescriptor& device) const {
  std::lock_guard<std::mutex> lock(_mutex);
  auto it = _deviceAllocations.find(device);
  return it == _deviceAllocations.end() ? 0 : it->second.version;
}

void MultiBackendWorkspace::transferTo(
    const DeviceDescriptor& source, const DeviceDescriptor& target) {
  validateDescriptor(source);
  validateDescriptor(target);
  if (source == target) return;

  std::scoped_lock<std::mutex, std::mutex> lock(_transferMutex, _mutex);
  transferToLocked(source, target);
}

void MultiBackendWorkspace::transferToLocked(
    const DeviceDescriptor& source, const DeviceDescriptor& target) {
  auto srcIt = _deviceAllocations.find(source);
  if (srcIt == _deviceAllocations.end() || srcIt->second.workspace == nullptr)
    THROW_EXCEPTION("Source device has no workspace allocation");
  // An allocation elsewhere invalidated this copy; mirroring it would overwrite newer data.
  if (srcIt->second.coherenceState == CoherenceState::INVALID)
    THROW_EXCEPTION("MultiBackendWorkspace transfer source holds no valid copy");
  // Refused before anything changes: the copy itself would fail after the target was
  // created or extended.
  std::string peerReason;
  if (vulkanCopyRefused(source, target, &peerReason)) {
    const std::string message =
        "Vulkan MultiBackendWorkspace cross-device copy is unsupported: " + peerReason;
    THROW_EXCEPTION(message.c_str());
  }

  Workspace* src = srcIt->second.workspace;
  if (src->getSpilledSize() > 0 ||
      src->getSpilledSecondarySize() > 0)
    THROW_EXCEPTION("MultiBackendWorkspace cannot mirror spilled allocations");

  const sd::LongType hostBytes = src->getCurrentSecondaryOffset();
  if (hostBytes > 0 && src->getHostPointer() == nullptr)
    THROW_EXCEPTION("MultiBackendWorkspace HOST mirror pointer is null");
  const TokenRun srcRun =
      isVulkan(source) ? liveTokens(src->snapshotPrimaryAllocations(),
                                    src->getCurrentOffset(), source.deviceIndex)
                       : TokenRun();

  // Target layout, per the transferTo contract in MultiBackendWorkspace.h: CPU HOST
  // offset k and byte k of the Vulkan DEVICE allocations, concatenated in allocation
  // order, hold the same allocation. A Vulkan target mirrors the source DEVICE
  // allocations (a CPU source's HOST region) into its DEVICE allocations and a Vulkan
  // source's HOST region into its HOST region; a CPU target mirrors a Vulkan source's
  // DEVICE allocations into its HOST region. Vulkan HOST allocations have no CPU
  // counterpart.
  if (isVulkan(source) && isHost(target) && hostBytes > 0)
    THROW_EXCEPTION("MultiBackendWorkspace cannot mirror Vulkan HOST allocations onto a CPU workspace");
  const sd::LongType targetDeviceBytes =
      isVulkan(target) ? (isVulkan(source) ? srcRun.bytes : hostBytes) : 0;
  const sd::LongType targetHostBytes =
      isVulkan(target) ? (isVulkan(source) ? hostBytes : 0) : srcRun.bytes;
  validateConfiguredSize(
      _config, checkedAdd(targetDeviceBytes, targetHostBytes,
                          "MultiBackendWorkspace mirror size overflow"));
  // A created or grown target region takes the capacity of the source region it mirrors.
  const sd::LongType deviceCapacity =
      isVulkan(target) ? (isVulkan(source) ? src->getCurrentSize()
                                           : src->getCurrentSecondarySize())
                       : 0;
  const sd::LongType hostCapacity =
      isVulkan(target)
          ? (isVulkan(source) ? src->getCurrentSecondarySize() : 0)
          : src->getCurrentSize();

  // Every target layout is checked before anything changes. A target prefix that is a
  // prefix of the mirrored layout (empty, or an earlier mirror of a source that has grown
  // since) is extended; any other layout is refused.
  auto existing = _deviceAllocations.find(target);
  Workspace* current =
      existing == _deviceAllocations.end() ? nullptr : existing->second.workspace;
  // A target spill lies outside the mirrored layout, and a spilled DEVICE token would make
  // the tokens the offset counts impossible to tell apart.
  if (current != nullptr &&
      (current->getSpilledSize() > 0 || current->getSpilledSecondarySize() > 0))
    THROW_EXCEPTION("MultiBackendWorkspace mirror target holds spilled allocations");
  TokenRun dstRun =
      current != nullptr && isVulkan(target)
          ? liveTokens(current->snapshotPrimaryAllocations(),
                       current->getCurrentOffset(), target.deviceIndex)
          : TokenRun();
  std::vector<sd::LongType> missingTokens;
  if (isVulkan(source) && isVulkan(target)) {
    if (dstRun.bytes > srcRun.bytes)
      THROW_EXCEPTION("Vulkan mirror allocation layout does not match source");
    if (dstRun.sizes.size() <= srcRun.sizes.size() &&
        std::equal(dstRun.sizes.begin(), dstRun.sizes.end(),
                   srcRun.sizes.begin())) {
      missingTokens.assign(srcRun.sizes.begin() + dstRun.sizes.size(),
                           srcRun.sizes.end());
    } else if (dstRun.bytes < srcRun.bytes) {
      missingTokens.push_back(srcRun.bytes - dstRun.bytes);
    }
  } else if (isVulkan(target)) {
    if (dstRun.bytes > hostBytes)
      THROW_EXCEPTION("Vulkan mirror allocation layout does not match CPU source");
    if (dstRun.bytes < hostBytes)
      missingTokens.push_back(hostBytes - dstRun.bytes);
  }
  if (current == nullptr) {
    initDeviceWorkspace(target,
                        std::max({deviceCapacity, hostCapacity, targetDeviceBytes,
                                  targetHostBytes, _config.initialSize}));
  } else {
    // Growing the HOST region reallocates it without copying, which would leave its
    // allocations pointing at freed memory, so only an empty HOST region may grow.
    // DEVICE capacity is only accounting: every DEVICE allocation is its own token.
    const sd::LongType reservedHost = current->getCurrentSecondaryOffset();
    if (reservedHost > targetHostBytes)
      THROW_EXCEPTION("HOST mirror allocation layout does not match source");
    const bool growDevice = targetDeviceBytes > current->getCurrentSize();
    const bool growHost = targetHostBytes > current->getCurrentSecondarySize();
    if (growHost && reservedHost > 0)
      THROW_EXCEPTION("MultiBackendWorkspace mirror target is smaller than the source layout");
    if (growDevice || growHost) {
      CurrentDeviceGuard guard(target);
      current->expandTo(growDevice ? std::max(targetDeviceBytes, deviceCapacity) : 0,
                        growHost ? std::max(targetHostBytes, hostCapacity) : 0);
    }
  }

  // initDeviceWorkspace may have inserted into the map, which invalidates iterators.
  srcIt = _deviceAllocations.find(source);
  auto dstIt = _deviceAllocations.find(target);
  Workspace* dst = dstIt->second.workspace;
  unsigned char* targetHost =
      static_cast<unsigned char*>(dst->getHostPointer());
  const sd::LongType targetHostOffset = dst->getCurrentSecondaryOffset();
  if (targetHostBytes > 0 && targetHost == nullptr)
    THROW_EXCEPTION("MultiBackendWorkspace HOST mirror pointer is null");

  // Device copies are ordered on each device's canonical queue. Only a host
  // mirror needs completion before the caller may read its bytes.

  if (!missingTokens.empty()) {
    CurrentDeviceGuard guard(target);
    for (sd::LongType bytes : missingTokens)
      dst->allocateBytes(MemoryType::DEVICE, bytes);
    dstRun = liveTokens(dst->snapshotPrimaryAllocations(),
                        dst->getCurrentOffset(), target.deviceIndex);
  }
  // The extended target must now hold exactly the mirrored layout.
  if (isVulkan(target) &&
      (isVulkan(source) ? dstRun.bytes != srcRun.bytes
                        : dstRun.bytes != hostBytes))
    THROW_EXCEPTION("Vulkan mirror allocation layout does not match source");
  if (targetHostOffset < targetHostBytes) {
    void* next = dst->allocateBytes(MemoryType::HOST,
                                    targetHostBytes - targetHostOffset);
    if (next != targetHost + targetHostOffset)
      THROW_EXCEPTION("HOST mirror requires contiguous workspace storage");
  }
  // A failed copy leaves partial data: the target holds no valid copy until every byte moved.
  dstIt->second.coherenceState = CoherenceState::INVALID;

  // Test-only fault injection: fail here, before any byte moves, so the source (untouched
  // above) keeps whatever coherence state it already had and the target stays INVALID.
  if (_failNextTransfer.exchange(false)) {
    THROW_EXCEPTION("MultiBackendWorkspace test-injected transfer failure");
  }

  if (isVulkan(source) && isVulkan(target) && hostBytes > 0)
    std::memcpy(targetHost, src->getHostPointer(),
                static_cast<size_t>(hostBytes));

  if (isVulkan(source) && isVulkan(target)) {
    auto* stream = copyStream(target.deviceIndex);
    size_t srcIdx = 0;
    size_t dstIdx = 0;
    sd::LongType srcOff = 0;
    sd::LongType dstOff = 0;
    while (srcIdx < srcRun.tokens.size() && dstIdx < dstRun.tokens.size()) {
      const sd::LongType srcRem = srcRun.sizes[srcIdx] - srcOff;
      const sd::LongType dstRem = dstRun.sizes[dstIdx] - dstOff;
      const sd::LongType chunk = std::min(srcRem, dstRem);
      if (!stream->enqueueCopy(
              dstRun.tokens[dstIdx], srcRun.tokens[srcIdx],
              static_cast<VkDeviceSize>(chunk), 3,
              static_cast<VkDeviceSize>(dstOff),
              static_cast<VkDeviceSize>(srcOff)))
        THROW_EXCEPTION("Vulkan MultiBackendWorkspace copy submission failed");
      srcOff = checkedAdd(srcOff, chunk,
                          "MultiBackendWorkspace mirror offset overflow");
      dstOff = checkedAdd(dstOff, chunk,
                          "MultiBackendWorkspace mirror offset overflow");
      if (srcOff == srcRun.sizes[srcIdx]) {
        ++srcIdx;
        srcOff = 0;
      }
      if (dstOff == dstRun.sizes[dstIdx]) {
        ++dstIdx;
        dstOff = 0;
      }
    }
  } else if (isVulkan(source)) {
    sd::LongType deviceOffset = 0;
    auto* stream = copyStream(source.deviceIndex);
    for (size_t i = 0; i < srcRun.tokens.size(); ++i) {
      if (!stream->enqueueCopy(
              static_cast<void*>(targetHost + deviceOffset), srcRun.tokens[i],
              static_cast<VkDeviceSize>(srcRun.sizes[i]), 2))
        THROW_EXCEPTION("Vulkan MultiBackendWorkspace copy submission failed");
      deviceOffset =
          checkedAdd(deviceOffset, srcRun.sizes[i],
                     "MultiBackendWorkspace mirror offset overflow");
    }
    if (!stream->synchronize())
      THROW_EXCEPTION("Vulkan MultiBackendWorkspace host readback failed");
  } else if (hostBytes > 0) {
    sd::LongType hostOffset = 0;
    auto* stream = copyStream(target.deviceIndex);
    for (size_t i = 0; i < dstRun.tokens.size(); ++i) {
      if (!stream->enqueueCopy(
              dstRun.tokens[i],
              static_cast<unsigned char*>(src->getHostPointer()) + hostOffset,
              static_cast<VkDeviceSize>(dstRun.sizes[i]), 1))
        THROW_EXCEPTION("CPU to Vulkan workspace copy submission failed");
      hostOffset =
          checkedAdd(hostOffset, dstRun.sizes[i],
                     "MultiBackendWorkspace mirror offset overflow");
    }
  }

  dstIt->second.coherenceState = CoherenceState::SHARED;
  dstIt->second.version = srcIt->second.version;
  srcIt->second.coherenceState = CoherenceState::SHARED;
  ++_totalTransfers;
}

void MultiBackendWorkspace::ensureValidOn(
    const DeviceDescriptor& device) {
  validateDescriptor(device);
  // Both locks are held across the source choice and the copy, so the chosen
  // source cannot be invalidated in between.
  std::scoped_lock<std::mutex, std::mutex> lock(_transferMutex, _mutex);
  auto it = _deviceAllocations.find(device);
  if (it != _deviceAllocations.end() &&
      it->second.coherenceState != CoherenceState::INVALID)
    return;
  DeviceDescriptor source;
  bool found = false;
  bool sourceReachable = false;
  bool sourceDirect = false;
  sd::LongType highestVersion = std::numeric_limits<sd::LongType>::min();
  for (const auto& entry : _deviceAllocations) {
    if (entry.first == device || entry.second.workspace == nullptr ||
        entry.second.coherenceState == CoherenceState::INVALID)
      continue;
    // The newest copy wins; between copies of the same version, prefer one that is
    // reachable, and among reachable copies prefer a direct path (CPU or direct peer)
    // over host-staged cross-GPU transfer.
    const bool reachable = !vulkanCopyRefused(entry.first, device, nullptr);
    const bool direct = reachable && vulkanCopyIsDirect(entry.first, device);
    const bool betterAtSameVersion =
        entry.second.version == highestVersion &&
        ((reachable && !sourceReachable) ||
         (reachable == sourceReachable && direct && !sourceDirect));
    if (!found || entry.second.version > highestVersion || betterAtSameVersion) {
      source = entry.first;
      highestVersion = entry.second.version;
      sourceReachable = reachable;
      sourceDirect = direct;
      found = true;
    }
  }
  if (found) {
    transferToLocked(source, device);
    return;
  }
  // Only a workspace that holds nothing yet may start fresh; otherwise every copy was
  // invalidated and an empty workspace would pass for the lost data.
  if (!_deviceAllocations.empty())
    THROW_EXCEPTION("MultiBackendWorkspace has no valid copy to restore");
  initDeviceWorkspace(device, _config.initialSize);
}

void MultiBackendWorkspace::syncDevice(const DeviceDescriptor& device) {
  validateDescriptor(device);
  if (isVulkan(device)) synchronizeVulkan(device.deviceIndex);
}

void MultiBackendWorkspace::syncAllDevices() {
  const auto devices = getActiveDevices();
  for (const auto& device : devices) syncDevice(device);
}

sd::LongType MultiBackendWorkspace::getTotalAllocatedSize() const {
  std::lock_guard<std::mutex> lock(_mutex);
  sd::LongType total = 0;
  for (const auto& entry : _deviceAllocations) {
    if (entry.second.workspace == nullptr) continue;
    sd::LongType deviceBytes = entry.second.workspace->getAllocatedSize();
    if (isVulkan(entry.first)) {
      const auto tokens = entry.second.workspace->snapshotPrimaryAllocations();
      tokenSizes(tokens, entry.first.deviceIndex, &deviceBytes);
    }
    const sd::LongType allocationBytes =
        checkedAdd(deviceBytes,
                   entry.second.workspace->getAllocatedSecondarySize(),
                   "MultiBackendWorkspace allocated-size overflow");
    total = checkedAdd(total, allocationBytes,
                       "MultiBackendWorkspace total allocated-size overflow");
  }
  return total;
}

sd::LongType MultiBackendWorkspace::getAllocatedSizeOnDevice(
    const DeviceDescriptor& device) const {
  std::lock_guard<std::mutex> lock(_mutex);
  auto it = _deviceAllocations.find(device);
  if (it == _deviceAllocations.end() || it->second.workspace == nullptr)
    return 0;
  sd::LongType deviceBytes = it->second.workspace->getAllocatedSize();
  if (isVulkan(device)) {
    const auto tokens = it->second.workspace->snapshotPrimaryAllocations();
    tokenSizes(tokens, device.deviceIndex, &deviceBytes);
  }
  return checkedAdd(deviceBytes,
                    it->second.workspace->getAllocatedSecondarySize(),
                    "MultiBackendWorkspace allocated-size overflow");
}

sd::LongType MultiBackendWorkspace::getCurrentOffset() const {
  DeviceDescriptor primary;
  {
    std::lock_guard<std::mutex> lock(_mutex);
    primary = _primaryDevice;
  }
  return getCurrentOffsetOnDevice(primary);
}

sd::LongType MultiBackendWorkspace::getCurrentOffsetOnDevice(
    const DeviceDescriptor& device) const {
  std::lock_guard<std::mutex> lock(_mutex);
  auto it = _deviceAllocations.find(device);
  if (it == _deviceAllocations.end() || it->second.workspace == nullptr)
    return 0;
  return isHost(device) ? it->second.workspace->getCurrentSecondaryOffset()
                        : it->second.workspace->getCurrentOffset();
}

sd::LongType MultiBackendWorkspace::getSpilledSize() const {
  std::lock_guard<std::mutex> lock(_mutex);
  auto it = _deviceAllocations.find(_primaryDevice);
  return it == _deviceAllocations.end() || it->second.workspace == nullptr
             ? 0
             : it->second.workspace->getSpilledSize() +
                   it->second.workspace->getSpilledSecondarySize();
}

void MultiBackendWorkspace::destroy() {
  std::lock_guard<std::mutex> lock(_mutex);
  for (auto& entry : _deviceAllocations) {
    if (entry.second.isOwned && entry.second.workspace != nullptr) {
      delete entry.second.workspace;
      entry.second.workspace = nullptr;
      ++_totalDeallocations;
    }
  }
  _deviceAllocations.clear();
  _scopeActive = false;
  _scopeDepth = 0;
}

void MultiBackendWorkspace::releaseOnDevice(
    const DeviceDescriptor& device) {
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

extern "C" {

MultiBackendWorkspaceHandle createMultiBackendWorkspace(
    sd::LongType initialSize, int primaryDeviceType, int primaryDeviceIndex) {
  return new MultiBackendWorkspace(
      initialSize,
      DeviceDescriptor(static_cast<DeviceType>(primaryDeviceType),
                       primaryDeviceIndex));
}

MultiBackendWorkspaceHandle createMultiBackendWorkspaceWithConfig(
    sd::LongType initialSize, sd::LongType maxSize,
    bool crossDeviceMirroring, bool asyncTransfers, int primaryDeviceType,
    int primaryDeviceIndex, const char* id) {
  MultiBackendWorkspaceConfig config;
  config.initialSize = initialSize;
  config.maxSize = maxSize;
  config.crossDeviceMirroring = crossDeviceMirroring;
  config.asyncTransfers = asyncTransfers;
  config.primaryDevice =
      DeviceDescriptor(static_cast<DeviceType>(primaryDeviceType),
                       primaryDeviceIndex);
  return new MultiBackendWorkspace(config, id == nullptr ? "" : id);
}

void destroyMultiBackendWorkspace(MultiBackendWorkspaceHandle handle) {
  if (handle != nullptr) delete handle;
}

void* mbwAllocateBytes(MultiBackendWorkspaceHandle h, sd::LongType n) {
  return h == nullptr ? nullptr : h->allocateBytes(n);
}
void* mbwAllocateBytesOnDevice(MultiBackendWorkspaceHandle h, sd::LongType n,
                               int t, int i) {
  return h == nullptr ? nullptr
                      : h->allocateBytes(
                            DeviceDescriptor(static_cast<DeviceType>(t), i), n);
}
void mbwScopeIn(MultiBackendWorkspaceHandle h) { if (h != nullptr) h->scopeIn(); }
void mbwScopeOut(MultiBackendWorkspaceHandle h) { if (h != nullptr) h->scopeOut(); }
bool mbwIsScopeActive(MultiBackendWorkspaceHandle h) {
  return h != nullptr && h->isScopeActive();
}
int mbwGetCoherenceState(MultiBackendWorkspaceHandle h, int t, int i) {
  return h == nullptr
             ? static_cast<int>(CoherenceState::INVALID)
             : static_cast<int>(h->getCoherenceState(
                   DeviceDescriptor(static_cast<DeviceType>(t), i)));
}
void mbwSetCoherenceState(MultiBackendWorkspaceHandle h, int t, int i, int s) {
  if (h != nullptr)
    h->setCoherenceState(DeviceDescriptor(static_cast<DeviceType>(t), i),
                         static_cast<CoherenceState>(s));
}
void mbwSetCrossDeviceMirroring(MultiBackendWorkspaceHandle h, bool enabled) {
  if (h != nullptr) h->setCrossDeviceMirroring(enabled);
}
void mbwMarkModified(MultiBackendWorkspaceHandle h, int t, int i) {
  if (h != nullptr)
    h->markModified(DeviceDescriptor(static_cast<DeviceType>(t), i));
}
void mbwInvalidateDevice(MultiBackendWorkspaceHandle h, int t, int i) {
  if (h != nullptr)
    h->invalidateDevice(DeviceDescriptor(static_cast<DeviceType>(t), i));
}
void mbwInvalidateAllExcept(MultiBackendWorkspaceHandle h, int t, int i) {
  if (h != nullptr)
    h->invalidateAllExcept(DeviceDescriptor(static_cast<DeviceType>(t), i));
}
void mbwTransferTo(MultiBackendWorkspaceHandle h, int st, int si, int dt, int di) {
  if (h != nullptr)
    h->transferTo(DeviceDescriptor(static_cast<DeviceType>(st), si),
                  DeviceDescriptor(static_cast<DeviceType>(dt), di));
}
void mbwEnsureValidOn(MultiBackendWorkspaceHandle h, int t, int i) {
  if (h != nullptr)
    h->ensureValidOn(DeviceDescriptor(static_cast<DeviceType>(t), i));
}
void mbwSetFailNextTransfer(MultiBackendWorkspaceHandle h, bool fail) {
  if (h != nullptr)
    h->setFailNextTransfer(fail);
}
void mbwEnsureWorkspaceOnDevice(MultiBackendWorkspaceHandle h, int t, int i,
                                sd::LongType minSize) {
  if (h != nullptr)
    h->ensureWorkspaceOnDevice(DeviceDescriptor(static_cast<DeviceType>(t), i),
                               minSize);
}
sd::LongType mbwGetTotalAllocatedSize(MultiBackendWorkspaceHandle h) {
  return h == nullptr ? 0 : h->getTotalAllocatedSize();
}
sd::LongType mbwGetAllocatedSizeOnDevice(MultiBackendWorkspaceHandle h, int t,
                                         int i) {
  return h == nullptr
             ? 0
             : h->getAllocatedSizeOnDevice(
                   DeviceDescriptor(static_cast<DeviceType>(t), i));
}
sd::LongType mbwGetCurrentOffset(MultiBackendWorkspaceHandle h) {
  return h == nullptr ? 0 : h->getCurrentOffset();
}
sd::LongType mbwGetCurrentOffsetOnDevice(MultiBackendWorkspaceHandle h, int t,
                                         int i) {
  return h == nullptr
             ? 0
             : h->getCurrentOffsetOnDevice(
                   DeviceDescriptor(static_cast<DeviceType>(t), i));
}
void mbwReleaseOnDevice(MultiBackendWorkspaceHandle h, int t, int i) {
  if (h != nullptr)
    h->releaseOnDevice(DeviceDescriptor(static_cast<DeviceType>(t), i));
}
void mbwSyncDevice(MultiBackendWorkspaceHandle h, int t, int i) {
  if (h != nullptr)
    h->syncDevice(DeviceDescriptor(static_cast<DeviceType>(t), i));
}
void mbwSyncAllDevices(MultiBackendWorkspaceHandle h) {
  if (h != nullptr) h->syncAllDevices();
}
int mbwGetActiveDeviceCount(MultiBackendWorkspaceHandle h) {
  return h == nullptr ? 0 : static_cast<int>(h->getActiveDevices().size());
}
bool mbwHasDeviceAllocation(MultiBackendWorkspaceHandle h, int t, int i) {
  return h != nullptr &&
         h->hasDeviceAllocation(DeviceDescriptor(static_cast<DeviceType>(t), i));
}
const char* mbwGetId(MultiBackendWorkspaceHandle h) {
  return h == nullptr ? "" : h->getId().c_str();
}

}  // extern "C"
}  // namespace memory
}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
