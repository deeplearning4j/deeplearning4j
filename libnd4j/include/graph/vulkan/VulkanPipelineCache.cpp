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

#if defined(HAVE_VULKAN) && HAVE_VULKAN

#include <graph/vulkan/VulkanPipelineCache.h>
#include <graph/vulkan/VulkanSpirvLowering.h>
#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanSpirvDiskCache.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspHashUtils.h>
#include <graph/dispatch/ArtifactCacheWitness.h>
#include <graph/dispatch/RuntimeOracleReplay.h>
#include <graph/kernelspec/DeviceProfileOverride.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <helpers/logger.h>
#include <helpers/ContentDigest.h>
#include <system/Environment.h>
#include <system/config/VulkanConfig.h>
#include <iomanip>
#include <sstream>
#include <unordered_map>

#include <graph/KernelArtifactStore.h>

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <list>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace graph {

#ifdef HAVE_VULKAN
#define SD_VULKAN_PIPELINE_CACHE_ENABLED 1
#else
#define SD_VULKAN_PIPELINE_CACHE_ENABLED 0
#endif
#if SD_VULKAN_PIPELINE_CACHE_ENABLED
std::mutex VulkanPipelineCache::registryMutex_;
std::unordered_set<VulkanPipelineCache*> VulkanPipelineCache::instances_;
std::atomic<uint64_t> VulkanPipelineCache::totalKernelLaunches_{0};
std::atomic<uint64_t> VulkanPipelineCache::totalCacheHits_{0};
std::atomic<uint64_t> VulkanPipelineCache::totalPipelineCompiles_{0};
std::atomic<uint64_t> VulkanPipelineCache::totalSpirvCompiles_{0};
std::atomic<uint64_t> VulkanPipelineCache::nextPipelineId_{1};

namespace {

// Verify the bytecode-side interface even on bundle/disk hits, where MLIR
// reflection is skipped. Metadata cannot turn a physical shader into a direct
// descriptor shader, or silently bind a different set-zero interface.
bool vulkanArtifactInterfaceMatches(const std::vector<uint32_t>& words,
                                    const std::vector<uint32_t>& logicalBindings,
                                    bool physical) {
  if (words.size() < 5 || words[0] != 0x07230203u) return false;
  struct SmallIdMap {
    struct Entry { uint32_t key; uint32_t val; };
    enum : size_t { kInlineCap = 16 };
    Entry inlineEntries[kInlineCap];
    size_t inlineCount = 0;
    std::vector<Entry> overflow;

    bool insertUnique(uint32_t key, uint32_t val) {
      for (size_t i = 0; i < inlineCount; ++i) {
        if (inlineEntries[i].key == key) return false;
      }
      for (const auto& e : overflow) {
        if (e.key == key) return false;
      }
      if (inlineCount < kInlineCap) {
        inlineEntries[inlineCount++] = {key, val};
      } else {
        overflow.push_back({key, val});
      }
      return true;
    }

    const uint32_t* find(uint32_t key) const noexcept {
      for (size_t i = 0; i < inlineCount; ++i) {
        if (inlineEntries[i].key == key) return &inlineEntries[i].val;
      }
      for (const auto& e : overflow) {
        if (e.key == key) return &e.val;
      }
      return nullptr;
    }

    size_t size() const noexcept { return inlineCount + overflow.size(); }
  };
  SmallIdMap binding, descriptorSet;
  bool memoryModelSeen = false;
  bool physicalAddresses = false;
  const uint32_t* const wordData = words.data();
  const size_t wordCount = words.size();
  for (size_t cursor = 5; cursor < wordCount;) {
    const uint32_t header = wordData[cursor];
    const uint32_t length = header >> 16;
    const uint32_t opcode = header & 0xffffu;
    if (length == 0 || length > wordCount - cursor) return false;
    if (opcode == 14u) {  // OpMemoryModel
      if (length != 3 || memoryModelSeen) return false;
      memoryModelSeen = true;
      physicalAddresses = wordData[cursor + 1] == 5348u;  // PhysicalStorageBuffer64
    } else if (opcode == 71u && length == 4) {  // OpDecorate
      const uint32_t target = wordData[cursor + 1];
      const uint32_t decoration = wordData[cursor + 2];
      if (decoration == 33u) {  // Binding
        if (!binding.insertUnique(target, wordData[cursor + 3])) return false;
      } else if (decoration == 34u) {  // DescriptorSet
        if (!descriptorSet.insertUnique(target, wordData[cursor + 3])) return false;
      }
    }
    cursor += length;
  }
  if (!memoryModelSeen || physicalAddresses != physical ||
      binding.size() != descriptorSet.size()) return false;
  const size_t expectedCount = (physical && !logicalBindings.empty()) ? 1u : logicalBindings.size();
  if (binding.size() != expectedCount) return false;
  uint32_t actualInline[SmallIdMap::kInlineCap];
  std::vector<uint32_t> actualOverflow;
  uint32_t* actualPtr = actualInline;
  if (expectedCount > SmallIdMap::kInlineCap) {
    actualOverflow.resize(expectedCount);
    actualPtr = actualOverflow.data();
  }
  size_t outIdx = 0;
  for (size_t i = 0; i < binding.inlineCount; ++i) {
    const uint32_t* setVal = descriptorSet.find(binding.inlineEntries[i].key);
    if (setVal == nullptr || *setVal != 0) return false;
    actualPtr[outIdx++] = binding.inlineEntries[i].val;
  }
  for (const auto& entry : binding.overflow) {
    const uint32_t* setVal = descriptorSet.find(entry.key);
    if (setVal == nullptr || *setVal != 0) return false;
    actualPtr[outIdx++] = entry.val;
  }
  std::sort(actualPtr, actualPtr + expectedCount);
  // Empty metadata is valid only for bytecode with no buffer decorations;
  // it cannot hide an ordinary shader's actual descriptor interface.
  if (physical && !logicalBindings.empty()) {
    return expectedCount == 1u && actualPtr[0] == 0u;
  }
  for (size_t i = 0; i < expectedCount; ++i) {
    if (actualPtr[i] != logicalBindings[i]) return false;
  }
  return true;
}

// opName is NOT part of the key: VulkanSpirvDiskCache.cpp's own identity rule
// ("opName in .meta is informational only: per-shader entries are portable
// across ops, slots, plans and shapes, ADR-0115, so an op name is no
// identity") applies here too. mlirModuleStr is the row-dispatch carrier text
// (vulkanRowDispatchCarrier), which already encodes every operand type, the
// row program and the stage -- two different op names that lower to
// byte-identical carrier text and push-constant layout are the same shader,
// and must warm-reuse the same in-memory pipeline the disk cache would
// already recognize as one entry.
//
// A device-profile override that removes capabilities (kernelspec/DeviceProfileOverride.h) changes the passes the
// module is lowered through -- the soft binary64, the word-pair integers, the packed 16-bit storage -- so the key
// carries what it removes. With no override it is exactly what it always was.
std::string pipelineCacheKeyParts(const std::string& source,
                                  const char* suffix, size_t suffixLen,
                                  const std::string& removed,
                                  uint32_t pushConstantBytes) {
  sd::ContentDigest digest;
  if (!removed.empty()) {
    digest.update("override=", 9);
    digest.update(removed.data(), removed.size());
    digest.update("|", 1);
  }
  char pushBuf[32];
  const int pushLen = std::snprintf(pushBuf, sizeof(pushBuf), "push=%u|", pushConstantBytes);
  if (pushLen > 0) {
    digest.update(pushBuf, static_cast<size_t>(pushLen));
  }
  digest.update(source.data(), source.size());
  if (suffix != nullptr && suffixLen > 0) {
    digest.update(suffix, suffixLen);
  }
  return digest.hexDigest();
}

std::string pipelineCacheKey(const std::string& mlirModuleStr,
                             uint32_t pushConstantBytes) {
  const std::string removed = kernelspec::deviceProfileOverrideActive()
                                  ? kernelspec::deviceProfileOverrideKey(kernelspec::kEngineVulkan)
                                  : std::string();
  return pipelineCacheKeyParts(mlirModuleStr, nullptr, 0, removed, pushConstantBytes);
}

// Bound the retained SPIR-V table for evicted pipelines so long parity sweeps
// never accumulate gigabytes of host RAM. Hot reloads stay in-memory up to
// 64 MiB per device; older entries fall back to VulkanSpirvDiskCache.
#if defined(__ANDROID__)
constexpr size_t kMaxEvictedSpirvBytes = 16ULL * 1024 * 1024;
#else
constexpr size_t kMaxEvictedSpirvBytes = 64ULL * 1024 * 1024;
#endif

struct EvictedSpirvTracker {
  std::list<std::pair<std::string, size_t>> order;
  std::unordered_map<std::string, std::list<std::pair<std::string, size_t>>::iterator> index;
  size_t totalBytes = 0;
};

std::mutex& evictedTrackerMutex() {
  static std::mutex m;
  return m;
}

std::unordered_map<const VulkanPipelineCache*, EvictedSpirvTracker>& evictedTrackers() {
  static std::unordered_map<const VulkanPipelineCache*, EvictedSpirvTracker> map;
  return map;
}

void trackEvictedRemove(const VulkanPipelineCache* cache, const std::string& key) {
  std::lock_guard<std::mutex> guard(evictedTrackerMutex());
  auto it = evictedTrackers().find(cache);
  if (it == evictedTrackers().end()) return;
  auto& tracker = it->second;
  auto found = tracker.index.find(key);
  if (found == tracker.index.end()) return;
  tracker.totalBytes -= found->second->second;
  tracker.order.erase(found->second);
  tracker.index.erase(found);
}

struct SourceKeyMemoEntry {
  std::shared_ptr<const std::string> source;
  uint32_t pushConstantBytes = 0;
  std::string cacheKey;
  bool physicalInterface = false;
};

uint64_t hashSourceKeyMemo(const std::string& source, uint32_t pushConstantBytes) {
  uint64_t h = static_cast<uint64_t>(std::hash<std::string>{}(source));
  h ^= static_cast<uint64_t>(pushConstantBytes) * 0x9e3779b97f4a7c15ULL;
  h ^= (h >> 30);
  h *= 0xbf58476d1ce4e5b9ULL;
  h ^= (h >> 27);
  return h;
}

#if defined(__ANDROID__)
constexpr size_t kMaxSourceKeyMemoEntries = 512u;
#else
constexpr size_t kMaxSourceKeyMemoEntries = 4096u;
#endif

struct SourceKeyMemoBucket {
  std::string overrideKey;
  std::unordered_map<uint64_t, SourceKeyMemoEntry> entries;
};

struct SourceKeyMemoRegistry {
  std::mutex mutex;
  std::unordered_map<const VulkanPipelineCache*, SourceKeyMemoBucket> byCache;
};

std::atomic<uint64_t> gSourceKeyMemoEpoch{1};

SourceKeyMemoRegistry& sourceKeyMemos() {
  static auto* reg = new SourceKeyMemoRegistry();
  return *reg;
}

struct TlsSourceKeyMemo {
  const VulkanPipelineCache* cache = nullptr;
  uint64_t epoch = 0;
  std::string overrideKey;
  std::unordered_map<uint64_t, SourceKeyMemoEntry> entries;
};

thread_local TlsSourceKeyMemo tlsSourceKeyMemo;

const std::string* lookupSourceKeyMemo(const VulkanPipelineCache* cache, const std::string& overrideKey,
                                       const std::string& source, uint32_t pushConstantBytes,
                                       uint64_t& outHash, bool& outPhysical) {
  outHash = hashSourceKeyMemo(source, pushConstantBytes);
  const uint64_t epoch = gSourceKeyMemoEpoch.load(std::memory_order_acquire);
  auto& tlsMemo = tlsSourceKeyMemo;
  if (tlsMemo.cache != cache || tlsMemo.epoch != epoch ||
      tlsMemo.overrideKey != overrideKey) {
    tlsMemo.entries.clear();
    tlsMemo.cache = cache;
    tlsMemo.epoch = epoch;
    tlsMemo.overrideKey = overrideKey;
  } else {
    auto tlsIt = tlsMemo.entries.find(outHash);
    if (tlsIt != tlsMemo.entries.end() &&
        tlsIt->second.pushConstantBytes == pushConstantBytes &&
        tlsIt->second.source != nullptr && *tlsIt->second.source == source) {
      outPhysical = tlsIt->second.physicalInterface;
      return &tlsIt->second.cacheKey;
    }
  }
  auto& reg = sourceKeyMemos();
  std::lock_guard<std::mutex> lock(reg.mutex);
  auto cit = reg.byCache.find(cache);
  if (cit == reg.byCache.end() || cit->second.overrideKey != overrideKey) return nullptr;
  auto it = cit->second.entries.find(outHash);
  if (it == cit->second.entries.end() ||
      it->second.pushConstantBytes != pushConstantBytes ||
      it->second.source == nullptr || *it->second.source != source) {
    return nullptr;
  }
  outPhysical = it->second.physicalInterface;
  if (tlsMemo.entries.size() >= kMaxSourceKeyMemoEntries) tlsMemo.entries.clear();
  auto [insertedIt, _] = tlsMemo.entries.insert_or_assign(outHash, it->second);
  return &insertedIt->second.cacheKey;
}

void storeSourceKeyMemo(const VulkanPipelineCache* cache, const std::string& overrideKey,
                        const std::string& source, uint32_t pushConstantBytes, uint64_t sourceHash,
                        const std::string& cacheKey, bool physicalInterface) {
  const uint64_t epoch = gSourceKeyMemoEpoch.load(std::memory_order_acquire);
  SourceKeyMemoEntry entry{std::make_shared<const std::string>(source), pushConstantBytes, cacheKey,
                           physicalInterface};
  {
    auto& reg = sourceKeyMemos();
    std::lock_guard<std::mutex> lock(reg.mutex);
    auto& bucket = reg.byCache[cache];
    if (bucket.overrideKey != overrideKey) {
      bucket.entries.clear();
      bucket.overrideKey = overrideKey;
    }
    if (bucket.entries.size() >= kMaxSourceKeyMemoEntries) bucket.entries.clear();
    bucket.entries[sourceHash] = entry;
  }
  if (tlsSourceKeyMemo.cache == cache && tlsSourceKeyMemo.epoch == epoch &&
      tlsSourceKeyMemo.overrideKey == overrideKey) {
    if (tlsSourceKeyMemo.entries.size() >= kMaxSourceKeyMemoEntries) tlsSourceKeyMemo.entries.clear();
    tlsSourceKeyMemo.entries[sourceHash] = std::move(entry);
  }
}

void clearSourceKeyMemo(const VulkanPipelineCache* cache, bool dropCache = false) {
  auto& reg = sourceKeyMemos();
  std::lock_guard<std::mutex> lock(reg.mutex);
  if (dropCache) {
    reg.byCache.erase(cache);
  } else {
    auto cit = reg.byCache.find(cache);
    if (cit != reg.byCache.end()) cit->second.entries.clear();
  }
  gSourceKeyMemoEpoch.fetch_add(1, std::memory_order_release);
}

void trackEvictedClear(const VulkanPipelineCache* cache, bool dropCache = false) {
  std::lock_guard<std::mutex> guard(evictedTrackerMutex());
  if (dropCache) {
    evictedTrackers().erase(cache);
    return;
  }
  auto it = evictedTrackers().find(cache);
  if (it == evictedTrackers().end()) return;
  it->second.order.clear();
  it->second.index.clear();
  it->second.totalBytes = 0;
}

std::vector<std::string> trackEvictedInsertAndTrim(const VulkanPipelineCache* cache,
                                                   const std::string& key,
                                                   size_t spirvBytes) {
  std::vector<std::string> dropped;
  std::lock_guard<std::mutex> guard(evictedTrackerMutex());
  auto& tracker = evictedTrackers()[cache];
  auto existing = tracker.index.find(key);
  if (existing != tracker.index.end()) {
    tracker.totalBytes -= existing->second->second;
    tracker.order.erase(existing->second);
    tracker.index.erase(existing);
  }
  tracker.order.emplace_back(key, spirvBytes);
  tracker.index[key] = std::prev(tracker.order.end());
  tracker.totalBytes += spirvBytes;
  while (tracker.totalBytes > kMaxEvictedSpirvBytes && tracker.order.size() > 1) {
    auto front = tracker.order.begin();
    dropped.push_back(front->first);
    tracker.totalBytes -= front->second;
    tracker.index.erase(front->first);
    tracker.order.erase(front);
  }
  return dropped;
}

// The device features the lowering sees: the hardware's, minus what the device-profile override removes from the
// Vulkan engine. VulkanSoftFloat64Pass, VulkanWideIntegerPass and the packed 16-bit storage are chosen from these raw
// features, not from the DeviceProfile, so the override reaches them here; every reader of the profile reaches the
// same override through the registry. Only the features vulkanLowerMlirToSpirv and the SPIR-V disk-cache key read.
void applyDeviceProfileOverride(VulkanDeviceCaps& caps) {
  if (!kernelspec::deviceProfileOverrideActive()) return;
  using kernelspec::DeviceCapability;
  const auto removed = [](DeviceCapability capability) {
    return kernelspec::deviceProfileOverrideRemoves(kernelspec::kEngineVulkan, capability);
  };
  if (removed(DeviceCapability::FP16)) {
    caps.fp16 = false;
    caps.hardwareDenormPreserveOps &= ~0x0040u;
  }
  if (removed(DeviceCapability::FP64)) {
    caps.fp64 = false;
    caps.hardwareDenormPreserveOps &= ~0xFF00u;
  }
  if (removed(DeviceCapability::INT64)) caps.int64 = false;
  if (removed(DeviceCapability::INT8)) caps.int8 = false;
  if (removed(DeviceCapability::STORAGE16)) {
    caps.storage16 = false;
    caps.int16 = false;
    caps.hardwareDenormPreserveOps &= ~0x0040u;
  }
  if (removed(DeviceCapability::SUBGROUP)) {
    caps.subgroupSize = 0;
    caps.subgroupSupportedStages = 0;
    caps.subgroupSupportedOperations = 0;
  }
}

// Content identity of the exact SPIR-V words a pipeline was created from.
uint64_t spirvWordsHash(const std::vector<uint32_t>& words) {
  uint64_t hash = dsp::FNV1A64_OFFSET_BASIS;
  if (!words.empty()) {
    dsp::fnv1aMix(hash, words.data(), words.size() * sizeof(uint32_t));
  }
  return hash;
}

// Spec-defined VK_PIPELINE_CACHE_HEADER_VERSION_ONE prefix of pipeline-cache
// data: four uint32 fields + the 16-byte pipelineCacheUUID = 32 bytes.
struct PipelineCacheDataHeader {
  uint32_t headerSize;
  uint32_t headerVersion;
  uint32_t vendorID;
  uint32_t deviceID;
  uint8_t pipelineCacheUUID[VK_UUID_SIZE];
};

// Tier-2 device identity: vendorID/deviceID/driverVersion/pipelineCacheUUID.
// A driver update changes the tag, so binaries built by the old driver are
// never fed to the new one (they are reported stale and purged), and binaries
// are never shared across physical devices.
std::string pipelineBinaryDeviceTag(const VkPhysicalDeviceProperties& props) {
  static constexpr const char* VULKAN_PIPELINE_BINARY_ABI = "vulkan-driver-pipeline-binary-v1";
  uint64_t hash = dsp::FNV1A64_OFFSET_BASIS;
  dsp::fnv1aMix(hash, VULKAN_PIPELINE_BINARY_ABI, std::strlen(VULKAN_PIPELINE_BINARY_ABI));
  dsp::fnv1aMix(hash, &props.vendorID, sizeof(props.vendorID));
  dsp::fnv1aMix(hash, &props.deviceID, sizeof(props.deviceID));
  dsp::fnv1aMix(hash, &props.driverVersion, sizeof(props.driverVersion));
  dsp::fnv1aMix(hash, props.pipelineCacheUUID, VK_UUID_SIZE);
  static constexpr char kHex[] = "0123456789abcdef";
  char buf[16];
  for (int i = 15; i >= 0; --i) {
    buf[i] = kHex[hash & 0xFu];
    hash >>= 4;
  }
  return std::string(buf, 16);
}

struct CachedPhysicalDeviceIdentity {
  VkPhysicalDeviceProperties props{};
  std::string deviceTag;
};

CachedPhysicalDeviceIdentity cachedPhysicalDeviceIdentity(VkPhysicalDevice physicalDevice) {
  static std::mutex cacheMtx;
  static std::unordered_map<VkPhysicalDevice, CachedPhysicalDeviceIdentity> cache;
  {
    std::lock_guard<std::mutex> lk(cacheMtx);
    auto it = cache.find(physicalDevice);
    if (it != cache.end()) return it->second;
  }
  CachedPhysicalDeviceIdentity id;
  vkGetPhysicalDeviceProperties(physicalDevice, &id.props);
  id.deviceTag = pipelineBinaryDeviceTag(id.props);
  {
    std::lock_guard<std::mutex> lk(cacheMtx);
    auto& slot = cache[physicalDevice];
    slot = id;
  }
  return id;
}

// Validate the driver header against the current device before handing the
// data to vkCreatePipelineCache. The spec obliges drivers to tolerate invalid
// data, but do not rely on that (Android driver quality).
bool pipelineBinaryMatchesDevice(const std::vector<char>& data, const VkPhysicalDeviceProperties& props) {
  if (data.size() < sizeof(PipelineCacheDataHeader)) return false;
  PipelineCacheDataHeader header{};
  std::memcpy(&header, data.data(), sizeof(header));
  if (header.headerSize < sizeof(PipelineCacheDataHeader)) return false;
  if (header.headerVersion != VK_PIPELINE_CACHE_HEADER_VERSION_ONE) return false;
  if (header.vendorID != props.vendorID || header.deviceID != props.deviceID) return false;
  return std::memcmp(header.pipelineCacheUUID, props.pipelineCacheUUID, VK_UUID_SIZE) == 0;
}

// Whether retained words may be reused under the current emission-oracle stamp. Proven at `validatedStamp`: yes.
// Otherwise the words' tape is replayed (as the disk tiers replay on every load, under the same mutex); a current
// tape advances `validatedStamp`, a stale one leaves `why` naming the oracle that now answers differently.
bool oracleTapeCurrent(uint64_t& validatedStamp, const std::string& tape, uint64_t stamp, std::string& why) {
  if (validatedStamp == stamp) return true;
  if (!kernelspec::emissionOraclesCurrent(tape, why)) return false;
  validatedStamp = stamp;
  return true;
}

struct PipelineCacheLifecycleState {
  size_t activeAcquires = 0;
  bool shuttingDown = false;
};

struct PipelineCacheLifecycleRegistry {
  std::mutex mutex;
  std::condition_variable cv;
  std::unordered_map<const VulkanPipelineCache*, PipelineCacheLifecycleState> states;
};

PipelineCacheLifecycleRegistry& pipelineCacheLifecycle() {
  static auto* registry = new PipelineCacheLifecycleRegistry();
  return *registry;
}

class AcquireLifecycleGuard {
 public:
  explicit AcquireLifecycleGuard(const VulkanPipelineCache* cache) : cache_(cache) {
    auto& reg = pipelineCacheLifecycle();
    std::lock_guard<std::mutex> lk(reg.mutex);
    auto it = reg.states.find(cache_);
    if (it != reg.states.end() && !it->second.shuttingDown) {
      ++it->second.activeAcquires;
      acquired_ = true;
    }
  }

  ~AcquireLifecycleGuard() {
    if (!acquired_) return;
    auto& reg = pipelineCacheLifecycle();
    std::lock_guard<std::mutex> lk(reg.mutex);
    auto it = reg.states.find(cache_);
    if (it != reg.states.end()) {
      if (it->second.activeAcquires > 0) --it->second.activeAcquires;
      if (it->second.activeAcquires == 0 && it->second.shuttingDown) {
        reg.cv.notify_all();
      }
    }
  }

  bool acquired() const { return acquired_; }

 private:
  const VulkanPipelineCache* cache_;
  bool acquired_ = false;
};

bool isPipelineCacheShuttingDown(const VulkanPipelineCache* cache) {
  auto& reg = pipelineCacheLifecycle();
  std::lock_guard<std::mutex> lk(reg.mutex);
  auto it = reg.states.find(cache);
  return it == reg.states.end() || it->second.shuttingDown;
}

struct PipelineCacheTeardownTimeoutRegistry {
  std::mutex mutex;
  std::unordered_set<int> timedOutDevices;
};

PipelineCacheTeardownTimeoutRegistry& teardownTimeoutRegistry() {
  static auto* reg = new PipelineCacheTeardownTimeoutRegistry();
  return *reg;
}

int shutdownDrainTimeoutMs() {
  if (const char* env = std::getenv("ND4J_VULKAN_SHUTDOWN_TIMEOUT_MS")) {
    char* end = nullptr;
    const long parsed = std::strtol(env, &end, 10);
    if (end != env && parsed >= 0 && parsed <= 60000) {
      return static_cast<int>(parsed);
    }
  }
  return 3000;
}

}  // namespace

void vulkanPipelineCacheBeginShutdown(VulkanPipelineCache* cache) {
  if (cache == nullptr) return;
  auto& life = pipelineCacheLifecycle();
  std::lock_guard<std::mutex> lifeLock(life.mutex);
  auto it = life.states.find(cache);
  if (it != life.states.end()) {
    it->second.shuttingDown = true;
  }
}

void vulkanPipelineCacheBeginAllShutdowns() {
  auto& life = pipelineCacheLifecycle();
  std::lock_guard<std::mutex> lifeLock(life.mutex);
  for (auto& kv : life.states) {
    kv.second.shuttingDown = true;
  }
}

bool vulkanPipelineCacheTeardownTimedOut(int deviceId) {
  auto& reg = teardownTimeoutRegistry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  return reg.timedOutDevices.find(deviceId) != reg.timedOutDevices.end();
}

void vulkanPipelineCacheClearTeardownTimedOut(int deviceId) {
  auto& reg = teardownTimeoutRegistry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  reg.timedOutDevices.erase(deviceId);
}

namespace {

}  // namespace

std::string VulkanPipelineCache::deviceTagOf(VkPhysicalDevice physicalDevice) {
  return cachedPhysicalDeviceIdentity(physicalDevice).deviceTag;
}

// ── Constructor / Destructor ─────────────────────────────────────────────────

VulkanPipelineCache::VulkanPipelineCache(VkDevice device, VkPhysicalDevice physDevice,
                                         const VulkanDeviceCaps& caps, int deviceId,
                                         VkPipelineCache driverPipelineCache)
    : device_(device),
      physDevice_(physDevice),
      deviceId_(deviceId),
      driverPipelineCache_(driverPipelineCache),
      apiVersion_(caps.apiVersion),
      fp16_(caps.fp16),
      storage16_(caps.storage16),
      fp64_(caps.fp64),
      denormPreserveMask_(caps.denormPreserveMask),
      hardwareDenormPreserveMask_(caps.hardwareDenormPreserveMask),
      hardwareDenormPreserveOps_(caps.hardwareDenormPreserveOps),
      signedZeroInfNanPreserveMask_(caps.signedZeroInfNanPreserveMask),
      int64_(caps.int64),
      int8_(caps.int8),
      int16_(caps.int16),
      bufferDeviceAddress_(caps.bufferDeviceAddress),
      subgroupSize_(caps.subgroupSize),
      subgroupSupportedStages_(caps.subgroupSupportedStages),
      subgroupSupportedOperations_(caps.subgroupSupportedOperations) {
  {
    auto& life = pipelineCacheLifecycle();
    std::lock_guard<std::mutex> lifeGuard(life.mutex);
    life.states[this] = PipelineCacheLifecycleState{};
  }
  std::lock_guard<std::mutex> guard(registryMutex_);
  instances_.insert(this);
}

VulkanPipelineCache::~VulkanPipelineCache() {
  // Gate new acquire() calls and drain any in-flight unlocked MLIR lowering or
  // vkCreateComputePipelines() calls before destroying pipelines or returning
  // to VulkanDeviceContext::destroy() (which calls vkDestroyDevice).
  // Bound the wait so SIGTERM / JVM shutdown hooks cannot deadlock forever on
  // a thread stuck inside MLIR lowering or Vulkan driver compilation.
  bool timedOut = false;
  size_t remainingAcquires = 0;
  {
    auto& life = pipelineCacheLifecycle();
    std::unique_lock<std::mutex> lifeLock(life.mutex);
    auto it = life.states.find(this);
    if (it != life.states.end()) {
      it->second.shuttingDown = true;
      const int timeoutMs = shutdownDrainTimeoutMs();
      const bool drained = life.cv.wait_for(
          lifeLock, std::chrono::milliseconds(timeoutMs), [&]() {
            auto cur = life.states.find(this);
            return cur == life.states.end() || cur->second.activeAcquires == 0;
          });
      auto cur = life.states.find(this);
      if (drained || cur == life.states.end() || cur->second.activeAcquires == 0) {
        if (cur != life.states.end()) life.states.erase(cur);
      } else {
        timedOut = true;
        remainingAcquires = cur->second.activeAcquires;
      }
    }
  }
  {
    std::lock_guard<std::mutex> guard(registryMutex_);
    instances_.erase(this);
  }
  if (timedOut) {
    {
      auto& reg = teardownTimeoutRegistry();
      std::lock_guard<std::mutex> lock(reg.mutex);
      reg.timedOutDevices.insert(deviceId_);
    }
    sd_printf("VulkanPipelineCache::~VulkanPipelineCache: timed out waiting for %zu "
              "in-flight acquire(s) on device=%d during shutdown; skipping pipeline/device "
              "destruction so process teardown completes cleanly.\n",
              remainingAcquires, deviceId_);
    return;
  }

  // The owning device context proves its device work complete (and has torn
  // down every replay handle, releasing their pins) before destroying the
  // cache, so every resident pipeline — pinned or not — is reclaimable here.
  // Pin sets released later find this cache gone from instances_ and no-op.
  // Deferred pin sets die with the pipelines they refer to.
  {
    std::lock_guard<std::mutex> deferredGuard(deferredMutex_);
    deferredPins_.clear();
    deferredPinSets_.store(0, std::memory_order_release);
  }
  std::lock_guard<std::mutex> guard(mutex_);
  for (auto& entry : pipelines_) {
    destroyCachedPipeline(entry.second);
  }
  pipelines_.clear();
  pipelineCache_.clear();
  lru_.clear();
  evictedPipelines_.clear();
  trackEvictedClear(this, /*dropCache=*/true);
  clearSourceKeyMemo(this, /*dropCache=*/true);
  residentModuleBytes_ = 0;
}

// ── Residency pins ──────────────────────────────────────────────────────────────

VulkanPipelinePins::~VulkanPipelinePins() { releaseAll(); }

VulkanPipelinePins::VulkanPipelinePins(VulkanPipelinePins&& other) noexcept
    : cache_(other.cache_), ids_(std::move(other.ids_)) {
  other.ids_.clear();
}

VulkanPipelinePins& VulkanPipelinePins::operator=(
    VulkanPipelinePins&& other) noexcept {
  if (this != &other) {
    releaseAll();
    cache_ = other.cache_;
    ids_ = std::move(other.ids_);
    other.ids_.clear();
  }
  return *this;
}

void VulkanPipelinePins::releaseAll() {
  VulkanPipelineCache::releasePins(cache_, ids_);
}

void VulkanPipelineCache::releasePins(VulkanPipelineCache* cache,
                                      std::unordered_set<uint64_t>& ids) {
  if (ids.empty()) return;
  {
    // The registry outlives every cache: a cache is unregistered (under this
    // mutex) before its handles are destroyed, so a pin set that outlived its
    // cache — or a recycled address — never reaches a dead object. Ids are
    // process-unique, so a recycled address cannot match a stale id.
    std::lock_guard<std::mutex> registryGuard(registryMutex_);
    if (cache != nullptr && instances_.count(cache) != 0) {
      std::lock_guard<std::mutex> guard(cache->mutex_);
      cache->unpinLocked(ids);
    }
  }
  ids.clear();
}

void VulkanPipelineCache::unpinLocked(const std::unordered_set<uint64_t>& ids) {
  bool becameEvictable = false;
  for (uint64_t id : ids) {
    auto found = pipelines_.find(id);
    if (found == pipelines_.end()) continue;
    CachedPipeline& cp = found->second;
    if (cp.pinCount > 0) --cp.pinCount;
    if (cp.pinCount > 0) continue;
    if (cp.retired) {
      // Retired by clear()/bundle rebuild while a command buffer still held
      // it; that buffer can no longer execute, so reclaim it now.
      destroyResidentLocked(id);
    } else {
      becameEvictable = true;
    }
  }
  if (becameEvictable) enforceBudgetLocked();
}

// ── Stream-ordered (deferred) pin release ──────────────────────────────────────
//
// Lock order: registryMutex_ -> deferredMutex_ (leaf). The stream query below
// runs retirement callbacks under the stream's own lock, and those callbacks
// may destroy replay handles whose pins release registry -> cache, so no
// cache, registry or deferred lock is ever held across it.

bool VulkanPipelineCache::deferredSubmissionRetired(const DeferredPinRelease& entry) {
  if (entry.sequence == 0 || entry.stream == nullptr) return true;
  auto* stream = VulkanExecutionStream::fromOpaque(entry.stream, false);
  // A destroyed stream synchronized (or, on device loss, discarded) every
  // submission it carried before going away; the unique id rejects a new
  // stream that reuses the address.
  if (stream == nullptr || stream->uniqueId() != entry.streamId) return true;
  return stream->isComplete(entry.sequence);
}

void VulkanPipelineCache::deferPinRelease(VulkanPipelinePins& pins, void* stream,
                                          uint64_t streamId, uint64_t sequence) {
  if (pins.ids_.empty()) return;
  DeferredPinRelease entry;
  entry.ids = std::move(pins.ids_);
  pins.ids_.clear();
  entry.stream = stream;
  entry.streamId = streamId;
  entry.sequence = sequence;
  std::lock_guard<std::mutex> registryGuard(registryMutex_);
  VulkanPipelineCache* cache = pins.cache_;
  // A cache already destroyed took its pipelines (and these pins) with it.
  if (cache == nullptr || instances_.count(cache) == 0) return;
  std::lock_guard<std::mutex> deferredGuard(cache->deferredMutex_);
  cache->deferredPins_.push_back(std::move(entry));
  cache->deferredPinSets_.store(cache->deferredPins_.size(), std::memory_order_release);
}

void VulkanPipelineCache::pollDeferredPinReleases() {
  if (deferredPinSets_.load(std::memory_order_acquire) == 0) return;
  std::vector<DeferredPinRelease> batch;
  {
    std::lock_guard<std::mutex> deferredGuard(deferredMutex_);
    batch.swap(deferredPins_);
    deferredPinSets_.store(0, std::memory_order_release);
  }
  std::vector<DeferredPinRelease> pending;
  for (auto& entry : batch) {
    if (deferredSubmissionRetired(entry)) {
      // Unpin; enforceBudgetLocked() then evicts them if over budget.
      releasePins(this, entry.ids);
    } else {
      pending.push_back(std::move(entry));
    }
  }
  if (pending.empty()) return;
  std::lock_guard<std::mutex> deferredGuard(deferredMutex_);
  for (auto& entry : pending) deferredPins_.push_back(std::move(entry));
  deferredPinSets_.store(deferredPins_.size(), std::memory_order_release);
}

void VulkanPipelineCache::pollDeferredPinReleasesForDevice(int deviceId) {
  std::vector<std::pair<VulkanPipelineCache*, DeferredPinRelease>> batch;
  {
    std::lock_guard<std::mutex> registryGuard(registryMutex_);
    for (VulkanPipelineCache* cache : instances_) {
      if (deviceId >= 0 && cache->deviceId_ != deviceId) continue;
      if (cache->deferredPinSets_.load(std::memory_order_acquire) == 0) continue;
      std::lock_guard<std::mutex> deferredGuard(cache->deferredMutex_);
      for (auto& entry : cache->deferredPins_) batch.emplace_back(cache, std::move(entry));
      cache->deferredPins_.clear();
      cache->deferredPinSets_.store(0, std::memory_order_release);
    }
  }
  for (auto& item : batch) {
    if (deferredSubmissionRetired(item.second)) {
      // releasePins() re-checks that the cache is still alive.
      releasePins(item.first, item.second.ids);
      continue;
    }
    std::lock_guard<std::mutex> registryGuard(registryMutex_);
    if (instances_.count(item.first) == 0) continue;
    std::lock_guard<std::mutex> deferredGuard(item.first->deferredMutex_);
    item.first->deferredPins_.push_back(std::move(item.second));
    item.first->deferredPinSets_.store(item.first->deferredPins_.size(),
                                       std::memory_order_release);
  }
}

size_t VulkanPipelineCache::deferredPinReleaseCount() const {
  std::lock_guard<std::mutex> deferredGuard(deferredMutex_);
  return deferredPins_.size();
}

// ── Residency LRU ───────────────────────────────────────────────────────────────

VulkanPipelineCache::CachedPipeline& VulkanPipelineCache::insertLiveLocked(
    const std::string& cacheKey, CachedPipeline cp) {
  cp.id = nextPipelineId_.fetch_add(1, std::memory_order_relaxed);
  cp.cacheKey = cacheKey;
  cp.pinCount = 0;
  cp.retired = false;
  lru_.push_front(cp.id);
  cp.lruPos = lru_.begin();
  residentModuleBytes_ += cp.residentBytes;
  const uint64_t id = cp.id;
  CachedPipeline& slot = pipelines_.emplace(id, std::move(cp)).first->second;
  pipelineCache_[cacheKey] = id;
  return slot;
}

void VulkanPipelineCache::touchLocked(CachedPipeline& cp) {
  if (!cp.retired && cp.lruPos != lru_.begin()) {
    lru_.splice(lru_.begin(), lru_, cp.lruPos);
  }
}

void VulkanPipelineCache::pinAndResolveLocked(CachedPipeline& cp,
                                              VulkanPipelinePins& pins,
                                              VulkanResolvedPipeline& out) {
  if (pins.ids_.insert(cp.id).second) ++cp.pinCount;
  out.pipeline = cp.pipeline;
  out.layout = cp.layout;
  out.descSetLayout = cp.descSetLayout;
  out.descriptorBindings = cp.descriptorBindings;
  out.bufferAddresses = cp.bufferAddresses;
  out.artifactIdentity = cp.evidenceIdentity;
}

void VulkanPipelineCache::retireLocked(uint64_t id) {
  auto found = pipelines_.find(id);
  if (found == pipelines_.end()) return;
  CachedPipeline& cp = found->second;
  if (!cp.retired) {
    auto lookup = pipelineCache_.find(cp.cacheKey);
    if (lookup != pipelineCache_.end() && lookup->second == id) {
      pipelineCache_.erase(lookup);
    }
    lru_.erase(cp.lruPos);
    cp.retired = true;
  }
  if (cp.pinCount == 0) {
    destroyResidentLocked(id);
    return;
  }
  // Pinned: a recorded command buffer may still execute it. The words are
  // only needed for lookups/exports, which a retired entry no longer serves.
  cp.bytecode.clear();
  cp.bytecode.shrink_to_fit();
}

void VulkanPipelineCache::destroyResidentLocked(uint64_t id) {
  auto found = pipelines_.find(id);
  if (found == pipelines_.end()) return;
  destroyCachedPipeline(found->second);
  residentModuleBytes_ -= found->second.residentBytes;
  pipelines_.erase(found);
}

void VulkanPipelineCache::enforceBudgetLocked() {
  auto& knobs = sd::Environment::getInstance().triton();
  const int64_t budget = knobs.moduleResidencyBudgetBytes();
  if (budget <= 0 || residentModuleBytes_ <= budget) return;

  // Least recently used first (lru_ back). Pinned pipelines are referenced by
  // a recorded command buffer that may still execute and are skipped.
  for (auto it = lru_.end(); it != lru_.begin() && residentModuleBytes_ > budget;) {
    --it;
    const uint64_t id = *it;
    auto found = pipelines_.find(id);
    if (found == pipelines_.end()) {
      it = lru_.erase(it);
      continue;
    }
    CachedPipeline& cp = found->second;
    if (cp.pinCount > 0) continue;

    const int64_t bytes = cp.residentBytes;
    DSP_DIAG(MEMORY,
             "VulkanPipelineCache: evicting LRU pipeline id=%llu (%lld bytes) on "
             "device %d (resident=%lld budget=%lld)",
             static_cast<unsigned long long>(id), static_cast<long long>(bytes),
             deviceId_, static_cast<long long>(residentModuleBytes_),
             static_cast<long long>(budget));
    // Keep the exact words so the next acquire rebuilds this pipeline
    // without lowering MLIR or touching disk (the Tier-1/bundle files are
    // never modified by eviction).
    EvictedPipeline evicted;
    evicted.bytecode = std::move(cp.bytecode);
    evicted.descriptorBindings = cp.descriptorBindings;
    evicted.artifactKey = cp.artifactKey;
    evicted.targetCaps = cp.targetCaps;
    evicted.emissionOracles = cp.emissionOracles;
    evicted.oracleStamp = cp.oracleStamp;
    evicted.bufferAddresses = cp.bufferAddresses;
    evicted.opName = cp.opName;
    if (!evicted.bytecode.empty()) {
      const size_t spirvBytes = evicted.bytecode.size() * sizeof(uint32_t);
      const std::string evictedKey = cp.cacheKey;
      evictedPipelines_[evictedKey] = std::move(evicted);
      for (const auto& droppedKey : trackEvictedInsertAndTrim(this, evictedKey, spirvBytes)) {
        evictedPipelines_.erase(droppedKey);
      }
    }
    pipelineCache_.erase(cp.cacheKey);
    it = lru_.erase(it);
    destroyResidentLocked(id);
    knobs.recordModuleEviction(bytes);
  }

  if (residentModuleBytes_ > budget) {
    residencyWarn_.checkPinnedOverBudget(
        "VulkanPipelineCache", deviceId_, residentModuleBytes_, budget,
        "Every resident pipeline is pinned by a live recorded replay; raise "
        "the module-residency budget or free compiled DSP plans.");
  }
}

// ── Public API ───────────────────────────────────────────────────────────────

bool VulkanPipelineCache::acquire(
    const std::string& opName, const std::string& source,
    VkDevice device, const GraphCompilationPolicy& compilationPolicy,
    uint32_t pushConstantBytes, VulkanPipelinePins& pins,
    VulkanResolvedPipeline& out) {
  out = VulkanResolvedPipeline{};
  AcquireLifecycleGuard lifecycleGuard(this);
  if (!lifecycleGuard.acquired()) {
    vulkanRecordCompileFailure("VulkanPipelineCache is shutting down (device teardown in progress)");
    return false;
  }
  // Stream-ordered release point (before mutex_: the completion query may
  // run stream callbacks that release pins): pins of handles destroyed with
  // a replay in flight become evictable once that replay retired, so the
  // budget check after this acquire can reclaim them.
  pollDeferredPinReleases();
  // A pin set describes pipelines of one cache. Rebinding releases the old
  // pins first, before mutex_ is taken (release locks registry -> cache).
  if (pins.cache_ != this) {
    pins.releaseAll();
    pins.cache_ = this;
  }
  // unique_lock, not lock_guard: a fresh MLIR lowering below runs with the
  // lock released (see the freshlyLowered block).
  std::unique_lock<std::mutex> guard(mutex_);
  vulkanCompileFailureReason().clear();

  char floatControlsBuf[96];
  size_t floatControlsLen = 0;
  auto ensureFloatControlsSuffix = [&]() -> size_t {
    if (floatControlsLen == 0) {
      int n = std::snprintf(floatControlsBuf, sizeof(floatControlsBuf),
                            "\n// nd4j.float_controls=%u/%u",
                            static_cast<unsigned>(denormPreserveMask_),
                            static_cast<unsigned>(signedZeroInfNanPreserveMask_));
      if (n > 0 && static_cast<size_t>(n) < sizeof(floatControlsBuf)) {
        floatControlsLen = static_cast<size_t>(n);
        if (hardwareDenormPreserveMask_ != 0) {
          const int m = std::snprintf(floatControlsBuf + floatControlsLen,
                                      sizeof(floatControlsBuf) - floatControlsLen,
                                      "/%u", static_cast<unsigned>(hardwareDenormPreserveMask_));
          if (m > 0 && floatControlsLen + static_cast<size_t>(m) < sizeof(floatControlsBuf)) {
            floatControlsLen += static_cast<size_t>(m);
          }
        }
        if (hardwareDenormPreserveOps_ != 0) {
          const int m = std::snprintf(floatControlsBuf + floatControlsLen,
                                      sizeof(floatControlsBuf) - floatControlsLen,
                                      "/op%u", static_cast<unsigned>(hardwareDenormPreserveOps_));
          if (m > 0 && floatControlsLen + static_cast<size_t>(m) < sizeof(floatControlsBuf)) {
            floatControlsLen += static_cast<size_t>(m);
          }
        }
        if (floatControlsLen + 1 < sizeof(floatControlsBuf)) {
          floatControlsBuf[floatControlsLen++] = '\n';
          floatControlsBuf[floatControlsLen] = '\0';
        }
      }
    }
    return floatControlsLen;
  };

  std::string mlirModuleStrStorage;
  auto ensureMlirModuleStr = [&]() -> const std::string& {
    if (mlirModuleStrStorage.empty()) {
      // Modes affect the serialized program, so both in-memory and deployed
      // artifact identities include the actually queried per-width contract.
      const size_t sufLen = ensureFloatControlsSuffix();
      mlirModuleStrStorage.reserve(source.size() + sufLen);
      mlirModuleStrStorage.append(source);
      mlirModuleStrStorage.append(floatControlsBuf, sufLen);
    }
    return mlirModuleStrStorage;
  };

  const std::string overrideKey =
      kernelspec::deviceProfileOverrideActive()
          ? kernelspec::deviceProfileOverrideKey(kernelspec::kEngineVulkan)
          : std::string();
  std::string cacheKeyStorage;
  bool physicalInterface = false;
  uint64_t sourceHash = 0;
  const std::string* memoKeyPtr =
      lookupSourceKeyMemo(this, overrideKey, source, pushConstantBytes, sourceHash, physicalInterface);
  if (memoKeyPtr == nullptr) {
    physicalInterface = source.find("nd4j.buffer_device_address") != std::string::npos;
    // The Vulkan pipeline layout is part of pipeline identity. Stream source +
    // float-controls suffix directly into ContentDigest to avoid copying the
    // full multi-KB MLIR carrier string on memory/bundle hits.
    const size_t sufLen = ensureFloatControlsSuffix();
    cacheKeyStorage = pipelineCacheKeyParts(source, floatControlsBuf, sufLen, overrideKey, pushConstantBytes);
    storeSourceKeyMemo(this, overrideKey, source, pushConstantBytes, sourceHash, cacheKeyStorage, physicalInterface);
    memoKeyPtr = &cacheKeyStorage;
  }
  const std::string& cacheKey = *memoKeyPtr;
  if (physicalInterface && !bufferDeviceAddress_) {
    vulkanRecordCompileFailure("buffer-address kernel requested on a logical device without enabled bufferDeviceAddress");
    return false;
  }

  // Named fields, never aggregate order: the key carries every input vulkanLowerMlirToSpirv lowers against,
  // the float-controls masks included (INC-35b88cdc0bb9). Built lazily on cache misses so in-memory hits
  // pay zero override/caps-snapshot overhead.
  bool capsKeyBuilt = false;
  VulkanSpirvDiskCache::DeviceCapsKey capsKeyStorage{};
  auto ensureCapsKey = [&]() -> const VulkanSpirvDiskCache::DeviceCapsKey& {
    if (!capsKeyBuilt) {
      VulkanDeviceCaps seen;
      seen.fp16 = fp16_;
      seen.storage16 = storage16_;
      seen.fp64 = fp64_;
      seen.int64 = int64_;
      seen.int8 = int8_;
      seen.int16 = int16_;
      applyDeviceProfileOverride(seen);
      capsKeyStorage.apiVersion = apiVersion_;
      capsKeyStorage.fp16 = seen.fp16;
      capsKeyStorage.storage16 = seen.storage16;
      capsKeyStorage.fp64 = seen.fp64;
      capsKeyStorage.int64 = seen.int64;
      capsKeyStorage.int8 = seen.int8;
      capsKeyStorage.int16 = seen.int16;
      capsKeyStorage.denormPreserveMask = denormPreserveMask_;
      capsKeyStorage.signedZeroInfNanPreserveMask = signedZeroInfNanPreserveMask_;
      capsKeyBuilt = true;
    }
    return capsKeyStorage;
  };
  const bool allowRuntimeCompilation =
      compilationPolicy.runtimeCompilationAllowed;
  const std::string& artifactDirectory =
      compilationPolicy.runtimeArtifactDirectory;
  const std::string& outputDirectory =
      compilationPolicy.artifactOutputDirectory;
  const bool diskCacheActive =
      allowRuntimeCompilation && VulkanSpirvDiskCache::active();
  // The settings every retained entry is checked against, taken before any lowering or load below so an entry made
  // here is stamped with the settings it was produced under (ADR-0192 section 4).
  const uint64_t oracleStamp = kernelspec::emissionOracleStamp();

  // Offline bundle generation publishes the exact words behind the returned
  // pipeline, whichever source produced it; a failed write fails the lookup.
  // On success the pipeline is pinned and resolved into `out` BEFORE the
  // budget is enforced, so the pipeline being returned can never be its
  // victim; everything else unpinned is fair game, least recently used first.
  auto publish = [&](CachedPipeline& pipeline, bool cacheReused, const char* tier) -> bool {
    if (!outputDirectory.empty() &&
        !exportPipelineArtifact(outputDirectory, opName, pipeline,
                                ensureMlirModuleStr())) {
      enforceBudgetLocked();
      return false;
    }
    pinAndResolveLocked(pipeline, pins, out);
    out.cacheReused = cacheReused;
    out.cacheTier = tier;
    enforceBudgetLocked();
    // Shared module-residency warning (same knobs, latch and fire counter as
    // Triton's CUmodule residency). Checked on every resolution, hits
    // included, so a re-armed latch reports modules that are already
    // resident. One atomic load while the threshold is disabled.
    residencyWarn_.check(
        "VulkanPipelineCache", deviceId_, residentModuleBytes_,
        sd::Environment::getInstance().triton().moduleResidencyBudgetBytes(),
        "Lower the module-residency budget to evict unpinned pipelines, or "
        "raise ND4J_TRITON_MODULE_RESIDENCY_WARN_BYTES to silence.");
    return true;
  };

  if (!allowRuntimeCompilation) {
    // A precompiled-only caller must prove a device-compatible bundle artifact
    // exists, and must execute exactly those words, even when another context
    // (JIT or a different bundle) already populated the in-memory cache.
    if (artifactDirectory.empty()) {
      vulkanCompileFailureReason() =
          "precompiled-only MISS for op '" + opName +
          "' (bundle artifact directory is empty)";
      DSP_DIAG(COMPILE, "VulkanPipelineCache: %s",
               vulkanCompileFailureReason().c_str());
      return false;
    }
    const std::string verifiedKey = artifactDirectory + '\n' + cacheKey;
    auto verified = verifiedBundleArtifacts_.find(verifiedKey);
    if (verified == verifiedBundleArtifacts_.end()) {
      VerifiedBundleArtifact artifact;
      const std::string& mlirModuleStr = ensureMlirModuleStr();
      const auto& capsKey = ensureCapsKey();
      if (!VulkanSpirvDiskCache::loadCompatibleFromDirectory(
              artifactDirectory, mlirModuleStr, pushConstantBytes, capsKey,
              opName, artifact.spirv.bytecode,
              artifact.spirv.descriptorBindings, &artifact.artifactKey,
              &artifact.targetCaps, &artifact.spirv.emissionOracles)) {
        const std::string exactKey = VulkanSpirvDiskCache::computeKey(mlirModuleStr, pushConstantBytes, capsKey);
        vulkanCompileFailureReason() =
            "precompiled-only MISS for op '" + opName + "' exactKey=" + exactKey +
            " directory=" + artifactDirectory +
            " (compatible targets also checked)";
        // ADR-0194 phase-4 witness (ArtifactCacheWitness.h, vulkan): the bundle directory holds no compatible
        // artifact; the SPIR-V keys are the emitted module's own content.
        sd::kernelspec::witnessContentAddressedLookup(sd::kernelspec::kEngineVulkan, false,
                                                      sd::kernelspec::ArtifactCacheTier::DISK, exactKey,
                                                      vulkanCompileFailureReason().c_str());
        return false;
      }
      if (!vulkanArtifactInterfaceMatches(artifact.spirv.bytecode,
                                          artifact.spirv.descriptorBindings,
                                          physicalInterface)) {
        vulkanRecordCompileFailure(
            "precompiled-only MISS for op '%s': bundle artifact %s in %s "
            "disagrees with the recorded operand addressing/interface ABI",
            opName.c_str(), artifact.artifactKey.c_str(),
            artifactDirectory.c_str());
        return false;
      }
      artifact.spirvHash = spirvWordsHash(artifact.spirv.bytecode);
      // The load replayed the artifact's tape under the current settings.
      artifact.oracleStamp = oracleStamp;
      sd::kernelspec::witnessContentAddressedLookup(sd::kernelspec::kEngineVulkan, true,
                                                    sd::kernelspec::ArtifactCacheTier::DISK, artifact.artifactKey);
      verified =
          verifiedBundleArtifacts_.emplace(verifiedKey, std::move(artifact))
              .first;
    }
    std::string staleWhy;
    if (!oracleTapeCurrent(verified->second.oracleStamp, verified->second.spirv.emissionOracles, oracleStamp,
                           staleWhy)) {
      // A precompiled-only caller cannot re-lower: the bundle's words were lowered under settings this process no
      // longer has, so the lookup fails closed and no pipeline built from them is reused.
      const std::string staleKey = verified->second.artifactKey;
      verifiedBundleArtifacts_.erase(verified);
      auto stale = pipelineCache_.find(cacheKey);
      if (stale != pipelineCache_.end()) retireLocked(stale->second);
      vulkanCompileFailureReason() = "precompiled-only MISS for op '" + opName + "': bundle artifact " + staleKey +
                                     " in " + artifactDirectory +
                                     " was lowered under settings this process no longer has (" + staleWhy + ")";
      DSP_DIAG(COMPILE, "VulkanPipelineCache: %s", vulkanCompileFailureReason().c_str());
      return false;
    }
    const VerifiedBundleArtifact& bundle = verified->second;

    auto it = pipelineCache_.find(cacheKey);
    if (it != pipelineCache_.end()) {
      CachedPipeline& live = pipelines_.at(it->second);
      if (live.spirvHash == bundle.spirvHash &&
          live.bytecode.size() == bundle.spirv.bytecode.size()) {
        totalCacheHits_.fetch_add(1, std::memory_order_relaxed);
        // A resident module reused by content (Environment
        // moduleResidencySharedHitCount, shared with Triton).
        sd::Environment::getInstance().triton().recordModuleSharedHit();
        sd::kernelspec::witnessContentAddressedLookup(sd::kernelspec::kEngineVulkan, true,
                                                      sd::kernelspec::ArtifactCacheTier::MEMORY, cacheKey);
        touchLocked(live);
        return publish(live, true, "memory");
      }
      // Same MLIR identity, different words (JIT output or another bundle):
      // retire the lookup entry — destroyed now if unpinned, else when the
      // last recorded command buffer holding it releases its pin — and
      // rebuild from the verified bundle bytes.
      if (sd::kernelspec::artifactCacheWitnessEnabled()) {
        const std::string why = "the in-memory pipeline was not built from bundle artifact " + bundle.artifactKey;
        sd::kernelspec::witnessContentAddressedLookup(sd::kernelspec::kEngineVulkan, false,
                                                      sd::kernelspec::ArtifactCacheTier::MEMORY, cacheKey, why.c_str());
      }
      retireLocked(it->second);
    } else {
      sd::kernelspec::witnessContentAddressedLookup(sd::kernelspec::kEngineVulkan, false,
                                                    sd::kernelspec::ArtifactCacheTier::MEMORY, cacheKey);
    }

    // The bundle bytes are authoritative here; an evicted copy of the same
    // words makes this rebuild a reload rather than a fresh build.
    bool reloaded = false;
    auto evicted = evictedPipelines_.find(cacheKey);
    if (evicted != evictedPipelines_.end()) {
      reloaded = spirvWordsHash(evicted->second.bytecode) == bundle.spirvHash;
      evictedPipelines_.erase(evicted);
      trackEvictedRemove(this, cacheKey);
    }

    totalPipelineCompiles_.fetch_add(1, std::memory_order_relaxed);
    CachedPipeline cp;
    if (!buildCachedPipeline(opName, bundle.spirv, physicalInterface, device,
                             pushConstantBytes, bundle.artifactKey,
                             bundle.targetCaps, cp)) {
      return false;
    }
    cp.oracleStamp = bundle.oracleStamp;
    // The words came from the on-disk bundle artifact (no lowering): a disk
    // load, unless the evicted tier already held exactly these words.
    if (reloaded) {
      sd::Environment::getInstance().triton().recordModuleReload();
    } else {
      sd::Environment::getInstance().triton().recordModuleDiskLoad();
    }
    CachedPipeline& inserted = insertLiveLocked(cacheKey, std::move(cp));
    DSP_DIAG(COMPILE,
             "VulkanPipelineCache: cached bundle pipeline for op '%s' "
             "(artifact=%s total=%zu reload=%d)",
             opName.c_str(), inserted.artifactKey.c_str(),
             pipelineCache_.size(), reloaded ? 1 : 0);
    return publish(inserted, true, reloaded ? "evicted" : "bundle");
  }

  // ADR-0194 phase-4 witness (ArtifactCacheWitness.h, vulkan): the memory tier, keyed by the module's own content
  // (pipelineCacheKey); a stale entry found is a MISS naming why.
  std::string memoryMissReason;
  auto it = pipelineCache_.find(cacheKey);
  if (it != pipelineCache_.end()) {
    CachedPipeline& live = pipelines_.at(it->second);
    std::string staleWhy;
    if (oracleTapeCurrent(live.oracleStamp, live.emissionOracles, oracleStamp, staleWhy)) {
      totalCacheHits_.fetch_add(1, std::memory_order_relaxed);
      sd::Environment::getInstance().triton().recordModuleSharedHit();
      sd::kernelspec::witnessContentAddressedLookup(sd::kernelspec::kEngineVulkan, true,
                                                    sd::kernelspec::ArtifactCacheTier::MEMORY, cacheKey);
      DSP_DIAG(COMPILE, "VulkanPipelineCache: cache HIT for op '%s'", opName.c_str());
      DspDiagnostics::getInstance().recordLiveCompileProgress(opName.c_str(), true);
      touchLocked(live);
      return publish(live, true, "memory");
    }
    // A setting its lowering read changed since it was made: retire it (destroyed now if unpinned, else when the
    // last recorded command buffer holding it releases its pin) and lower again below.
    memoryMissReason = "stale pipeline retired: " + staleWhy;
    retireLocked(it->second);
  }

  sd::kernelspec::witnessContentAddressedLookup(sd::kernelspec::kEngineVulkan, false,
                                                sd::kernelspec::ArtifactCacheTier::MEMORY, cacheKey,
                                                memoryMissReason.empty() ? nullptr : memoryMissReason.c_str());
  DSP_DIAG(COMPILE, "VulkanPipelineCache: cache MISS for op '%s'", opName.c_str());
  DspDiagnostics::getInstance().recordLiveCompileProgress(opName.c_str(), false);
  totalPipelineCompiles_.fetch_add(1, std::memory_order_relaxed);

  // Evicted under the residency budget: rebuild from the exact words this
  // cache already validated and ran — no MLIR lowering, no disk I/O. A
  // reload, not a SPIR-V compile.
  auto evicted = evictedPipelines_.find(cacheKey);
  if (evicted != evictedPipelines_.end()) {
    std::string staleWhy;
    if (!oracleTapeCurrent(evicted->second.oracleStamp, evicted->second.emissionOracles, oracleStamp, staleWhy)) {
      DSP_DIAG(COMPILE, "VulkanPipelineCache: dropping stale evicted SPIR-V for op '%s': %s", opName.c_str(),
               staleWhy.c_str());
      evictedPipelines_.erase(evicted);
      trackEvictedRemove(this, cacheKey);
      evicted = evictedPipelines_.end();
    }
  }
  if (evicted != evictedPipelines_.end()) {
    SpirvModule words;
    words.bytecode = std::move(evicted->second.bytecode);
    words.descriptorBindings = std::move(evicted->second.descriptorBindings);
    words.emissionOracles = std::move(evicted->second.emissionOracles);
    const std::string evictedArtifactKey = evicted->second.artifactKey;
    const VulkanSpirvDiskCache::DeviceCapsKey evictedCaps =
        evicted->second.targetCaps;
    const uint64_t evictedStamp = evicted->second.oracleStamp;
    evictedPipelines_.erase(evicted);
    trackEvictedRemove(this, cacheKey);
    CachedPipeline cp;
    if (!buildCachedPipeline(opName, std::move(words), physicalInterface,
                             device, pushConstantBytes, evictedArtifactKey,
                             evictedCaps, cp)) {
      return false;
    }
    cp.oracleStamp = evictedStamp;
    sd::Environment::getInstance().triton().recordModuleReload();
    CachedPipeline& inserted = insertLiveLocked(cacheKey, std::move(cp));
    DSP_DIAG(COMPILE,
             "VulkanPipelineCache: rebuilt evicted pipeline for op '%s' from "
             "retained SPIR-V (total=%zu)",
             opName.c_str(), pipelineCache_.size());
    return publish(inserted, true, "evicted");
  }

  // Prefer bundle-owned artifacts. Development/JVM callers may then consult the
  // process cache and finally lower MLIR on a miss. The artifact key and target
  // caps follow the words actually used, so an export republishes a compatible
  // (lower-target) bundle artifact under its own target, never the device's.
  const std::string& mlirModuleStr = ensureMlirModuleStr();
  const auto& capsKey = ensureCapsKey();
  SpirvModule spirv;
  std::string artifactKey;
  VulkanSpirvDiskCache::DeviceCapsKey targetCaps = capsKey;
  bool loaded = false;
  // Which tier `loaded` came from, for VulkanResolvedPipeline::cacheTier.
  const char* loadedTier = "lowered";
  if (!artifactDirectory.empty()) {
    loaded = VulkanSpirvDiskCache::loadCompatibleFromDirectory(
        artifactDirectory, mlirModuleStr, pushConstantBytes, capsKey, opName,
        spirv.bytecode, spirv.descriptorBindings, &artifactKey, &targetCaps,
        &spirv.emissionOracles);
    if (loaded) {
      loadedTier = "bundle";
      sd::kernelspec::witnessContentAddressedLookup(sd::kernelspec::kEngineVulkan, true,
                                                    sd::kernelspec::ArtifactCacheTier::DISK, artifactKey);
    } else {
      targetCaps = capsKey;
      if (sd::kernelspec::artifactCacheWitnessEnabled())
        sd::kernelspec::witnessContentAddressedLookup(
            sd::kernelspec::kEngineVulkan, false, sd::kernelspec::ArtifactCacheTier::DISK,
            VulkanSpirvDiskCache::computeKey(mlirModuleStr, pushConstantBytes, capsKey));
    }
  }
  if (!loaded) {
    artifactKey =
        VulkanSpirvDiskCache::computeKey(mlirModuleStr, pushConstantBytes, capsKey);
  }
  if (!loaded && diskCacheActive) {
    loaded = VulkanSpirvDiskCache::load(
        artifactKey, VulkanSpirvDiskCache::computeContentDigest(mlirModuleStr, pushConstantBytes, capsKey), opName,
        spirv.bytecode, spirv.descriptorBindings, &spirv.emissionOracles);
    if (loaded) loadedTier = "disk";
    sd::kernelspec::witnessContentAddressedLookup(sd::kernelspec::kEngineVulkan, loaded,
                                                  sd::kernelspec::ArtifactCacheTier::DISK, artifactKey);
  }
  const bool freshlyLowered = !loaded;
  if (freshlyLowered) {
    totalSpirvCompiles_.fetch_add(1, std::memory_order_relaxed);
    // The lowering runs WITHOUT mutex_. Its rewrite patterns run arbitrary
    // host code: row dispatch materializes describer arrays, whose device
    // copies submit on the execution stream, and a submission drains
    // completed work, whose retirement callbacks may destroy replay handles
    // that release their pins (registry -> this cache's mutex_). Holding
    // mutex_ here self-deadlocked (same invariant as
    // pollDeferredPinReleases: no completion query under mutex_). The
    // lowering reads only the device caps this cache was constructed with
    // (mlirToSpirv -> vulkanLowerMlirToSpirv), never guarded state.
    guard.unlock();
    spirv = mlirToSpirv(mlirModuleStr, pushConstantBytes);
    guard.lock();
    if (isPipelineCacheShuttingDown(this)) {
      vulkanRecordCompileFailure("VulkanPipelineCache shutting down during MLIR lowering for op '%s'",
                                 opName.c_str());
      return false;
    }
    // Another thread may have lowered and inserted the same module while the
    // lock was released: the live entry wins and this lowering is dropped.
    auto raced = pipelineCache_.find(cacheKey);
    if (raced != pipelineCache_.end()) {
      CachedPipeline& live = pipelines_.at(raced->second);
      std::string staleWhy;
      if (oracleTapeCurrent(live.oracleStamp, live.emissionOracles, oracleStamp, staleWhy)) {
        totalCacheHits_.fetch_add(1, std::memory_order_relaxed);
        sd::Environment::getInstance().triton().recordModuleSharedHit();
        // The memory tier again, after the unlocked lowering: another thread inserted this module meanwhile.
        sd::kernelspec::witnessContentAddressedLookup(sd::kernelspec::kEngineVulkan, true,
                                                      sd::kernelspec::ArtifactCacheTier::MEMORY, cacheKey);
        touchLocked(live);
        return publish(live, true, "memory");
      }
      // The racing entry was lowered under other settings than this lowering: this one replaces it.
      DSP_DIAG(COMPILE, "VulkanPipelineCache: retiring stale racing pipeline for op '%s': %s", opName.c_str(),
               staleWhy.c_str());
      retireLocked(raced->second);
    }
    if (spirv.empty()) {
      // The key names the artifact a precompiled bundle must hold: a build
      // without the MLIR compiler fails closed here with what it looked for.
      const std::string cause = vulkanCompileFailureReason();
      vulkanRecordCompileFailure("mlirToSpirv failed for op '%s' (artifact key %s, directory '%s'): %s", opName.c_str(),
                           artifactKey.c_str(), artifactDirectory.c_str(),
                           cause.empty() ? "no diagnostic" : cause.c_str());
      return false;
    }
  }

  const bool unlockedPipelineBuild =
      !artifactKey.empty() && VulkanSpirvDiskCache::pipelineBinariesActive();
  CachedPipeline cp;
  if (unlockedPipelineBuild) {
    // Tier-2 per-entry VkPipelineCache and atomic Tier-1/Tier-2 disk writes touch no
    // cache-guarded state; release mutex_ so parallel precompile threads can run
    // vkCreateComputePipelines concurrently across CPU cores (crucial on Pi 4B V3D).
    guard.unlock();
  }
  const bool builtOk = buildCachedPipeline(opName, std::move(spirv), physicalInterface, device,
                                           pushConstantBytes, artifactKey, targetCaps, cp);
  if (builtOk && diskCacheActive && freshlyLowered && unlockedPipelineBuild) {
    VulkanSpirvDiskCache::store(artifactKey, opName, cp.bytecode,
                                cp.descriptorBindings, pushConstantBytes,
                                targetCaps, mlirModuleStr, cp.emissionOracles);
  }
  if (unlockedPipelineBuild) {
    guard.lock();
  }
  if (isPipelineCacheShuttingDown(this)) {
    if (builtOk) {
      destroyCachedPipeline(cp);
    }
    vulkanRecordCompileFailure("VulkanPipelineCache shutting down during pipeline creation for op '%s'",
                               opName.c_str());
    return false;
  }
  if (!builtOk) {
    return false;
  }
  if (unlockedPipelineBuild) {
    auto raced = pipelineCache_.find(cacheKey);
    if (raced != pipelineCache_.end()) {
      CachedPipeline& live = pipelines_.at(raced->second);
      std::string staleWhy;
      if (oracleTapeCurrent(live.oracleStamp, live.emissionOracles, oracleStamp, staleWhy)) {
        destroyCachedPipeline(cp);
        totalCacheHits_.fetch_add(1, std::memory_order_relaxed);
        sd::Environment::getInstance().triton().recordModuleSharedHit();
        touchLocked(live);
        return publish(live, true, "memory");
      }
      retireLocked(raced->second);
    }
  }
  // Lowered here, or loaded from a tier that replayed its tape on load, under the settings stamped at entry.
  cp.oracleStamp = oracleStamp;
  // Environment moduleResidencyCompileCount / moduleResidencyDiskLoadCount
  // (shared with Triton): a module lowered here vs. words read from a bundle
  // artifact or the Tier-1 disk cache. Counted once the pipeline exists.
  if (freshlyLowered) {
    sd::Environment::getInstance().triton().recordModuleCompile();
    // Emit periodic progress during large cold shader compilations (e.g. Raspberry Pi 4B
    // Broadcom V3D cold start) so operators never mistake an active compile for a stall.
    static std::atomic<uint64_t> sColdCompiled{0};
    static std::atomic<int64_t> sFirstCompileMs{0};
    static std::atomic<int64_t> sLastProgressMs{0};
    const uint64_t count = sColdCompiled.fetch_add(1, std::memory_order_relaxed) + 1;
    const int64_t nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    int64_t expectedZero = 0;
    sFirstCompileMs.compare_exchange_strong(expectedZero, nowMs, std::memory_order_relaxed);
    int64_t lastMs = sLastProgressMs.load(std::memory_order_relaxed);
    if (count >= 25 && ((count % 50) == 0 || (nowMs - lastMs) >= 5000)) {
      if (sLastProgressMs.compare_exchange_strong(lastMs, nowMs, std::memory_order_relaxed)) {
        const double elapsedSec = (nowMs - sFirstCompileMs.load(std::memory_order_relaxed)) / 1000.0;
        std::fprintf(stderr,
                     "[Vulkan] Shader compile progress: %llu compiled in %.1fs (live pipelines=%zu, last op=%s)\n",
                     static_cast<unsigned long long>(count), elapsedSec,
                     pipelineCache_.size() + 1, opName.c_str());
        std::fflush(stderr);
      }
    }
  } else {
    sd::Environment::getInstance().triton().recordModuleDiskLoad();
  }

  // The process-wide Tier-1 cache only receives words this process lowered.
  if (diskCacheActive && freshlyLowered && !unlockedPipelineBuild) {
    VulkanSpirvDiskCache::store(artifactKey, opName, cp.bytecode,
                                cp.descriptorBindings, pushConstantBytes,
                                targetCaps, mlirModuleStr, cp.emissionOracles);
  }

  CachedPipeline& inserted = insertLiveLocked(cacheKey, std::move(cp));
  DSP_DIAG(COMPILE,
           "VulkanPipelineCache: cached new pipeline for op '%s' (total=%zu)",
           opName.c_str(), pipelineCache_.size());
  return publish(inserted, loaded, loaded ? loadedTier : "lowered");
}

bool VulkanPipelineCache::buildCachedPipeline(
    const std::string& opName, SpirvModule spirv, bool physicalInterface,
    VkDevice device, uint32_t pushConstantBytes, const std::string& artifactKey,
    const VulkanSpirvDiskCache::DeviceCapsKey& targetCaps, CachedPipeline& out) {
  if (!vulkanArtifactInterfaceMatches(spirv.bytecode, spirv.descriptorBindings,
                                      physicalInterface)) {
    vulkanRecordCompileFailure(
        "SPIR-V bytecode addressing/interface for op '%s' (artifact %s) "
        "disagrees with the recorded operand ABI",
        opName.c_str(), artifactKey.c_str());
    return false;
  }

  CachedPipeline cp;
  cp.descriptorBindings = std::move(spirv.descriptorBindings);
  cp.pushConstantBytes = pushConstantBytes;
  cp.opName = opName;
  cp.bufferAddresses = physicalInterface && !cp.descriptorBindings.empty();
  static const std::vector<uint32_t> kPhysicalDeviceBindings{0u};
  const std::vector<uint32_t>& deviceBindings =
      cp.bufferAddresses ? kPhysicalDeviceBindings : cp.descriptorBindings;
  cp.pipeline = createComputePipeline(
      opName, artifactKey, spirv.bytecode, deviceBindings, device,
      pushConstantBytes, cp.layout, cp.descSetLayout);
  if (cp.pipeline == VK_NULL_HANDLE) {
    const std::string cause = vulkanCompileFailureReason();
    vulkanRecordCompileFailure("createComputePipeline failed for op '%s': %s",
                         opName.c_str(),
                         cause.empty() ? "no diagnostic" : cause.c_str());
    return false;
  }
  cp.spirvHash = spirvWordsHash(spirv.bytecode);
  {
    const std::string shaHex =
        sd::sha256Hex(spirv.bytecode.data(), spirv.bytecode.size() * sizeof(uint32_t));
    char pushSuffix[32];
    const int suffixLen = std::snprintf(pushSuffix, sizeof(pushSuffix), ":push=%u", pushConstantBytes);
    cp.evidenceIdentity.reserve(13u + shaHex.size() + (suffixLen > 0 ? static_cast<size_t>(suffixLen) : 0u));
    cp.evidenceIdentity.append("vulkan-spirv:", 13u);
    cp.evidenceIdentity.append(shaHex);
    if (suffixLen > 0) {
      cp.evidenceIdentity.append(pushSuffix, static_cast<size_t>(suffixLen));
    }
  }
  // Account for both the retained SPIR-V bytecode and the driver's host-resident compiled VkPipeline/ISA overhead
  // (~256 KiB per live VkPipeline on NVIDIA); counting only SPIR-V (~4 KiB) lets tens of thousands of unpinned
  // pipelines accumulate multi-GB RSS before reaching the default 512 MiB residency budget.
  static constexpr int64_t kVulkanPipelineDriverOverheadBytes = 262144LL;
  cp.residentBytes =
      static_cast<int64_t>(spirv.bytecode.size() * sizeof(uint32_t)) +
      kVulkanPipelineDriverOverheadBytes;
  cp.bytecode = std::move(spirv.bytecode);
  cp.artifactKey = artifactKey;
  cp.targetCaps = targetCaps;
  cp.emissionOracles = std::move(spirv.emissionOracles);
  // Residency is accounted when the caller inserts it (insertLiveLocked).
  out = std::move(cp);
  return true;
}

bool VulkanPipelineCache::exportPipelineArtifact(
    const std::string& outputDirectory, const std::string& opName,
    const CachedPipeline& pipeline, const std::string& mlirModuleStr) {
  const std::string exportKey = outputDirectory + '\n' + pipeline.artifactKey;
  if (exportedArtifacts_.count(exportKey) != 0) return true;
  if (!VulkanSpirvDiskCache::storeToDirectory(
          outputDirectory, pipeline.artifactKey, opName, pipeline.bytecode,
          pipeline.descriptorBindings, pipeline.pushConstantBytes,
          pipeline.targetCaps, mlirModuleStr, VulkanSpirvDiskCache::loweringAbi(),
          pipeline.emissionOracles)) {
    vulkanRecordCompileFailure(
        "bundle export failed for op '%s': could not write artifact %s to %s",
        opName.c_str(), pipeline.artifactKey.c_str(), outputDirectory.c_str());
    return false;
  }
  exportedArtifacts_.insert(exportKey);
  DSP_DIAG(COMPILE,
           "VulkanPipelineCache: exported artifact %s for op '%s' to %s",
           pipeline.artifactKey.c_str(), opName.c_str(),
           outputDirectory.c_str());
  return true;
}

void VulkanPipelineCache::clear() {
  std::lock_guard<std::mutex> guard(mutex_);
  // Vulkan command buffers retain raw pipeline/layout handles, and every
  // holder of such a buffer that may still execute holds a pin. Unpinned
  // pipelines are therefore reclaimed now; pinned ones are retired and
  // reclaimed when their last pin is released.
  std::vector<uint64_t> live;
  live.reserve(pipelineCache_.size());
  for (const auto& entry : pipelineCache_) live.push_back(entry.second);
  for (uint64_t id : live) retireLocked(id);
  pipelineCache_.clear();
  lru_.clear();
  // Invalidation means "rebuild from source": evicted words are dropped too.
  evictedPipelines_.clear();
  trackEvictedClear(this);
  clearSourceKeyMemo(this);
  // Bundle files may have been replaced since they were verified/exported.
  verifiedBundleArtifacts_.clear();
  exportedArtifacts_.clear();
}

size_t VulkanPipelineCache::size() const {
  std::lock_guard<std::mutex> guard(mutex_);
  return pipelineCache_.size();
}

size_t VulkanPipelineCache::pinnedCount() const {
  std::lock_guard<std::mutex> guard(mutex_);
  size_t pinned = 0;
  for (const auto& entry : pipelines_) {
    if (entry.second.pinCount > 0) ++pinned;
  }
  return pinned;
}

int64_t VulkanPipelineCache::residentModuleBytes() const {
  std::lock_guard<std::mutex> guard(mutex_);
  return residentModuleBytes_;
}

int64_t VulkanPipelineCache::residentBytesForDevice(int deviceId) {
  std::lock_guard<std::mutex> registryGuard(registryMutex_);
  int64_t total = 0;
  for (auto* cache : instances_) {
    if (cache == nullptr || cache->deviceId_ != deviceId) continue;
    std::lock_guard<std::mutex> guard(cache->mutex_);
    total += cache->residentModuleBytes_;
  }
  return total;
}

int64_t VulkanPipelineCache::pinnedBytesForDevice(int deviceId) {
  std::lock_guard<std::mutex> registryGuard(registryMutex_);
  int64_t total = 0;
  for (auto* cache : instances_) {
    if (cache == nullptr || cache->deviceId_ != deviceId) continue;
    std::lock_guard<std::mutex> guard(cache->mutex_);
    for (const auto& entry : cache->pipelines_) {
      if (entry.second.pinCount > 0) total += static_cast<int64_t>(entry.second.residentBytes);
    }
  }
  return total;
}

std::string VulkanPipelineCache::residentModuleKeysForDevice(int deviceId) {
  std::vector<std::string> lines;
  {
    std::lock_guard<std::mutex> registryGuard(registryMutex_);
    for (auto* cache : instances_) {
      if (cache == nullptr || cache->deviceId_ != deviceId) continue;
      std::lock_guard<std::mutex> guard(cache->mutex_);
      for (const auto& entry : cache->pipelines_) {
        const CachedPipeline& cp = entry.second;
        char line[96];
        std::snprintf(line, sizeof(line), "%016llx/%u pinned=%d",
                      static_cast<unsigned long long>(cp.spirvHash),
                      static_cast<unsigned>(cp.pushConstantBytes), cp.pinCount > 0 ? 1 : 0);
        lines.emplace_back(line);
      }
    }
  }
  std::sort(lines.begin(), lines.end());
  std::string out;
  for (const auto& line : lines) {
    out += line;
    out += '\n';
  }
  return out;
}

int64_t VulkanPipelineCache::enforceBudgetForDevice(int deviceId) {
  // Stream-ordered pin releases first (outside every cache lock: the
  // completion query may run retirement callbacks), so pipelines whose last
  // recorded submission retired are evictable by the sweep below.
  pollDeferredPinReleasesForDevice(deviceId);
  {
    std::lock_guard<std::mutex> registryGuard(registryMutex_);
    for (auto* cache : instances_) {
      if (cache == nullptr || cache->deviceId_ != deviceId) continue;
      std::lock_guard<std::mutex> guard(cache->mutex_);
      cache->enforceBudgetLocked();
    }
  }
  return residentBytesForDevice(deviceId);
}

std::string VulkanPipelineCache::withBufferAddresses(const std::string& source) {
  if (source.find("nd4j.buffer_device_address") != std::string::npos) return source;
  std::string marked = source;
  const auto plain = marked.find("module {");
  if (plain != std::string::npos) {
    marked.insert(plain + 6, " attributes {nd4j.buffer_device_address}");
    return marked;
  }
  const auto attributes = marked.find("module attributes {");
  if (attributes != std::string::npos) {
    marked.insert(attributes + std::string("module attributes {").size(),
                  "nd4j.buffer_device_address, ");
    return marked;
  }
  return {};
}

uint64_t VulkanPipelineCache::totalKernelLaunches() {
  return totalKernelLaunches_.load(std::memory_order_relaxed);
}

uint64_t VulkanPipelineCache::totalCacheHits() {
  return totalCacheHits_.load(std::memory_order_relaxed);
}

const std::string& VulkanPipelineCache::lastCompileFailureReason() {
  return vulkanCompileFailureReason();
}

void VulkanPipelineCache::recordKernelLaunches(uint64_t launches) {
  totalKernelLaunches_.fetch_add(launches, std::memory_order_relaxed);
}

void VulkanPipelineCache::resetCounters() {
  totalKernelLaunches_.store(0, std::memory_order_relaxed);
  totalCacheHits_.store(0, std::memory_order_relaxed);
  resetCompileCounters();
}

uint64_t VulkanPipelineCache::totalPipelineCompiles() {
  return totalPipelineCompiles_.load(std::memory_order_relaxed);
}

uint64_t VulkanPipelineCache::totalSpirvCompiles() {
  return totalSpirvCompiles_.load(std::memory_order_relaxed);
}

void VulkanPipelineCache::resetCompileCounters() {
  totalPipelineCompiles_.store(0, std::memory_order_relaxed);
  totalSpirvCompiles_.store(0, std::memory_order_relaxed);
}

void VulkanPipelineCache::invalidateAll() {
  std::lock_guard<std::mutex> registryGuard(registryMutex_);
  for (auto* cache : instances_) {
    if (cache != nullptr) cache->clear();
  }
}

namespace {
// invalidateNamed's match: `name` is `prefix`, or extends it at a ':' boundary, so "rowdispatch:K:1" names stage 1
// alone and never stage 10.
bool pipelineNameMatches(const std::string& name, const std::string& prefix) {
  if (prefix.empty() || name.size() < prefix.size() || name.compare(0, prefix.size(), prefix) != 0) return false;
  return name.size() == prefix.size() || prefix.back() == ':' || name[prefix.size()] == ':';
}
}  // namespace

void VulkanPipelineCache::retireNamedLocked(const std::string& prefix, std::unordered_set<std::string>& retiredKeys,
                                            std::unordered_set<std::string>& artifactKeys) {
  std::vector<uint64_t> live;
  for (const auto& entry : pipelineCache_) {
    const auto found = pipelines_.find(entry.second);
    if (found != pipelines_.end() && pipelineNameMatches(found->second.opName, prefix)) live.push_back(entry.second);
  }
  for (uint64_t id : live) {
    const CachedPipeline& cp = pipelines_.at(id);
    retiredKeys.insert(cp.cacheKey);
    if (!cp.artifactKey.empty()) artifactKeys.insert(cp.artifactKey);
    evictedPipelines_.erase(cp.cacheKey);
    trackEvictedRemove(this, cp.cacheKey);
    // Destroyed now if unpinned, else when the last recorded command buffer holding it releases its pin.
    retireLocked(id);
  }
  for (auto it = evictedPipelines_.begin(); it != evictedPipelines_.end();) {
    if (!pipelineNameMatches(it->second.opName, prefix)) {
      ++it;
      continue;
    }
    retiredKeys.insert(it->first);
    if (!it->second.artifactKey.empty()) artifactKeys.insert(it->second.artifactKey);
    trackEvictedRemove(this, it->first);
    it = evictedPipelines_.erase(it);
  }
}

int VulkanPipelineCache::invalidateNamed(const std::string& opNamePrefix) {
  if (opNamePrefix.empty()) return 0;
  std::unordered_set<std::string> retiredKeys;
  std::unordered_set<std::string> artifactKeys;
  {
    std::lock_guard<std::mutex> registryGuard(registryMutex_);
    for (auto* cache : instances_) {
      if (cache == nullptr) continue;
      std::lock_guard<std::mutex> guard(cache->mutex_);
      cache->retireNamedLocked(opNamePrefix, retiredKeys, artifactKeys);
    }
  }
  // Tier-1, outside every cache lock: single directory pass over layout.cacheDir so evicting
  // thousands of matching entries is O(N) instead of O(N^2) directory re-scans.
  const KernelArtifactLayout layout = VulkanSpirvDiskCache::layout();
  int diskOnly = 0;
  if (!layout.cacheDir.empty()) {
    std::string cacheDir = layout.cacheDir;
    while (cacheDir.size() > 1 && (cacheDir.back() == '/' || cacheDir.back() == '\\')) cacheDir.pop_back();
    std::error_code dirEc;
    if (std::filesystem::is_directory(cacheDir, dirEc) && !dirEc) {
      std::unordered_map<std::string, std::vector<std::string>> filesByKey;
      std::filesystem::directory_iterator it(cacheDir, dirEc);
      const std::filesystem::directory_iterator end;
      for (; !dirEc && it != end; it.increment(dirEc)) {
        std::error_code fileEc;
        if (!it->is_regular_file(fileEc) || fileEc) continue;
        const std::string name = it->path().filename().string();
        if (name.size() <= layout.filePrefix.size() ||
            name.compare(0, layout.filePrefix.size(), layout.filePrefix) != 0) {
          continue;
        }
        const size_t begin = layout.filePrefix.size();
        size_t keyEnd = begin;
        while (keyEnd < name.size() &&
               ((name[keyEnd] >= '0' && name[keyEnd] <= '9') || (name[keyEnd] >= 'a' && name[keyEnd] <= 'f'))) {
          ++keyEnd;
        }
        if (keyEnd - begin < 8 || keyEnd >= name.size() || name[keyEnd] != '.') continue;
        filesByKey[name.substr(begin, keyEnd - begin)].push_back(it->path().string());
      }
      for (const auto& kv : filesByKey) {
        const std::string& key = kv.first;
        const bool alreadyRetired = artifactKeys.count(key) != 0;
        bool shouldRemove = alreadyRetired;
        if (!shouldRemove) {
          const std::string metaPath = KernelArtifactStore::basePath(layout, cacheDir, key) + ".meta";
          const KernelArtifactFields fields = KernelArtifactStore::readFields(metaPath);
          const auto opIt = fields.find(layout.opNameField);
          if (opIt != fields.end() && pipelineNameMatches(opIt->second, opNamePrefix)) {
            shouldRemove = true;
          }
        }
        if (!shouldRemove) continue;
        bool removedAny = false;
        for (const std::string& path : kv.second) {
          std::error_code rmEc;
          if (std::filesystem::remove(path, rmEc) && !rmEc) removedAny = true;
        }
        if (removedAny && !alreadyRetired) ++diskOnly;
      }
    }
  }
  DSP_DIAG(COMPILE, "VulkanPipelineCache: invalidated %zu pipelines named '%s' (+%d Tier-1 entries on disk only)",
           retiredKeys.size(), opNamePrefix.c_str(), diskOnly);
  return static_cast<int>(retiredKeys.size()) + diskOnly;
}

// ── Private helpers ──────────────────────────────────────────────────────────

VulkanPipelineCache::SpirvModule VulkanPipelineCache::mlirToSpirv(
    const std::string& mlirModuleStr, uint32_t pushConstantBytes) {
  VulkanDeviceCaps caps;
  caps.apiVersion = apiVersion_;
  caps.fp16 = fp16_;
  caps.storage16 = storage16_;
  caps.fp64 = fp64_;
  caps.denormPreserveMask = denormPreserveMask_;
  caps.hardwareDenormPreserveMask = hardwareDenormPreserveMask_;
  caps.hardwareDenormPreserveOps = hardwareDenormPreserveOps_;
  caps.signedZeroInfNanPreserveMask = signedZeroInfNanPreserveMask_;
  caps.int64 = int64_;
  caps.int8 = int8_;
  caps.int16 = int16_;
  caps.subgroupSize = subgroupSize_;
  caps.subgroupSupportedStages = subgroupSupportedStages_;
  caps.subgroupSupportedOperations = subgroupSupportedOperations_;
  // What the device-profile override removes is lowered as a device without it would be: the soft binary64 pass, the
  // word-pair integers and the packed 16-bit storage run on a device that has the feature natively.
  applyDeviceProfileOverride(caps);
  SpirvModule spirv = vulkanLowerMlirToSpirv(mlirModuleStr, pushConstantBytes, caps);
  if (spirv.pipelineFailed) {
    // The failing input module is kept in a content-addressed file, written only on failure, so repeated failures
    // of one module share it.
    const std::string digest = sd::sha256Hex(mlirModuleStr.data(), mlirModuleStr.size());
    const std::string directory = VulkanSpirvDiskCache::configuredOrDefaultDir(std::string(), "failed_modules");
    const std::string modulePath = directory + "/" + digest + ".mlir";
    const bool moduleSaved = KernelArtifactStore::ensureDir(directory) &&
                             KernelArtifactStore::atomicWrite(modulePath, mlirModuleStr.data(), mlirModuleStr.size());
    const std::string moduleLocation =
        moduleSaved ? "saved to " + modulePath : "not saved (could not write " + modulePath + ")";
    DSP_DIAG(JIT, "VulkanPipelineCache: MLIR pass pipeline failed pass=%s digest=%s module=%s",
             spirv.failedPass.c_str(), digest.c_str(), moduleSaved ? modulePath.c_str() : "<not saved>");
    vulkanRecordCompileFailure(
        "MLIR pass pipeline failed (stages=VulkanOpLowerings+GPU2SPIRV) in pass '%s'; input module sha256=%s %s: %s",
        spirv.failedPass.c_str(), digest.c_str(), moduleLocation.c_str(), spirv.failureReason.c_str());
  }
  return spirv;
}

VkPipeline VulkanPipelineCache::createComputePipeline(
    const std::string& opName, const std::string& artifactKey,
    const std::vector<uint32_t>& spirvBytecode,
    const std::vector<uint32_t>& descriptorBindings, VkDevice device,
    uint32_t pushConstantBytes, VkPipelineLayout& outLayout,
    VkDescriptorSetLayout& outDescLayout) {
  outLayout = VK_NULL_HANDLE;
  outDescLayout = VK_NULL_HANDLE;

  if (device == VK_NULL_HANDLE || device != device_ ||
      (pushConstantBytes & 3u) != 0u) {
    vulkanRecordCompileFailure("invalid device or push-constant alignment "
              "(bytes=%u)",
              pushConstantBytes);
    return VK_NULL_HANDLE;
  }

  const CachedPhysicalDeviceIdentity deviceIdentity = cachedPhysicalDeviceIdentity(physDevice_);
  const VkPhysicalDeviceProperties& properties = deviceIdentity.props;
  if (pushConstantBytes > properties.limits.maxPushConstantsSize) {
    vulkanRecordCompileFailure("push-constant interface exceeds device "
              "limit (requested=%u limit=%u)",
              pushConstantBytes, properties.limits.maxPushConstantsSize);
    return VK_NULL_HANDLE;
  }
  // Every binding is one compute-stage STORAGE_BUFFER in the single set, so
  // the layout must fit both the per-stage and the per-set storage-buffer
  // limits. Reject a too-wide interface with its cause instead of letting
  // vkCreateDescriptorSetLayout/vkCreatePipelineLayout fail opaquely.
  const uint64_t storageBufferBindings = descriptorBindings.size();
  if (storageBufferBindings >
          properties.limits.maxPerStageDescriptorStorageBuffers ||
      storageBufferBindings > properties.limits.maxDescriptorSetStorageBuffers) {
    vulkanRecordCompileFailure("storage-buffer interface exceeds device descriptor "
              "limits (bindings=%llu maxPerStage=%u maxPerSet=%u)",
              static_cast<unsigned long long>(storageBufferBindings),
              properties.limits.maxPerStageDescriptorStorageBuffers,
              properties.limits.maxDescriptorSetStorageBuffers);
    return VK_NULL_HANDLE;
  }

  // --- 1. Create VkShaderModule ---
  VkShaderModuleCreateInfo shaderInfo = {};
  shaderInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  shaderInfo.codeSize = spirvBytecode.size() * sizeof(uint32_t);
  shaderInfo.pCode = spirvBytecode.data();

  VkShaderModule shaderModule = VK_NULL_HANDLE;
  VkResult result = vkCreateShaderModule(device, &shaderInfo, nullptr, &shaderModule);
  if (result != VK_SUCCESS) {
    vulkanRecordCompileFailure("vkCreateShaderModule failed (result=%d)",
              static_cast<int>(result));
    return VK_NULL_HANDLE;
  }

  // --- 2. Create VkDescriptorSetLayout ---
  // The bindings come from the lowered SPIR-V GlobalVariable interface. This
  // makes the Vulkan layout identical to the shader ABI for every kernel.
  std::vector<VkDescriptorSetLayoutBinding> bindings(descriptorBindings.size());
  for (size_t i = 0; i < descriptorBindings.size(); ++i) {
    bindings[i].binding = descriptorBindings[i];
    bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[i].descriptorCount = 1;
    bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[i].pImmutableSamplers = nullptr;
  }

  VkDescriptorSetLayoutCreateInfo descLayoutInfo = {};
  descLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  descLayoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
  descLayoutInfo.pBindings = bindings.data();

  result = vkCreateDescriptorSetLayout(device, &descLayoutInfo, nullptr, &outDescLayout);
  if (result != VK_SUCCESS) {
    vulkanRecordCompileFailure("vkCreateDescriptorSetLayout failed (result=%d)",
              static_cast<int>(result));
    vkDestroyShaderModule(device, shaderModule, nullptr);
    outDescLayout = VK_NULL_HANDLE;
    return VK_NULL_HANDLE;
  }

  // --- 3. Create VkPipelineLayout ---
  VkPushConstantRange pushConstantRange{};
  pushConstantRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  pushConstantRange.offset = 0;
  pushConstantRange.size = pushConstantBytes;

  VkPipelineLayoutCreateInfo layoutInfo = {};
  layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  layoutInfo.setLayoutCount = 1;
  layoutInfo.pSetLayouts = &outDescLayout;
  layoutInfo.pushConstantRangeCount = pushConstantBytes == 0 ? 0u : 1u;
  layoutInfo.pPushConstantRanges =
      pushConstantBytes == 0 ? nullptr : &pushConstantRange;

  result = vkCreatePipelineLayout(device, &layoutInfo, nullptr, &outLayout);
  if (result != VK_SUCCESS) {
    vulkanRecordCompileFailure("vkCreatePipelineLayout failed (result=%d)",
              static_cast<int>(result));
    vkDestroyShaderModule(device, shaderModule, nullptr);
    vkDestroyDescriptorSetLayout(device, outDescLayout, nullptr);
    outDescLayout = VK_NULL_HANDLE;
    outLayout = VK_NULL_HANDLE;
    return VK_NULL_HANDLE;
  }

  // --- 4. Create VkComputePipeline ---
  VkComputePipelineCreateInfo pipelineInfo = {};
  pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipelineInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  pipelineInfo.stage.module = shaderModule;
  pipelineInfo.stage.pName = "main";
  pipelineInfo.layout = outLayout;
  pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;
  pipelineInfo.basePipelineIndex = -1;

  VkPipeline pipeline = VK_NULL_HANDLE;
  // Tier 2 (ADR 0115): the driver's SPIR-V -> ISA compile is the dominant cold
  // cost (thousands of seconds for one cold polygamma sweep), so every
  // pipeline persists its own driver binary. The pipeline is created through
  // a VkPipelineCache holding only this entry's data: seeded from
  // <key>.<deviceTag>.vkpc when that file was built from exactly these
  // inputs, and written back when the creation added driver data (a compile).
  // Per-entry files obey the shared KernelArtifactStore LRU budget
  // (Environment::dspKernelArtifactCacheMaxBytes) and hit-recency refresh,
  // matching Triton and Tier-1 SPIR-V, and are purged and reported with the
  // other cache tiers. With binaries off, the device-lifetime in-memory cache
  // serves (VK_NULL_HANDLE when absent).
  const bool persistBinary =
      !artifactKey.empty() && VulkanSpirvDiskCache::pipelineBinariesActive();
  std::string deviceTag;
  uint64_t pipelineInputHash = dsp::FNV1A64_OFFSET_BASIS;
  size_t seededBytes = 0;
  VkPipelineCache entryCache = VK_NULL_HANDLE;
  if (persistBinary) {
    deviceTag = deviceIdentity.deviceTag;
    dsp::fnv1aMix(pipelineInputHash, spirvBytecode.data(), spirvBytecode.size() * sizeof(uint32_t));
    if (!descriptorBindings.empty()) {
      dsp::fnv1aMix(pipelineInputHash, descriptorBindings.data(),
                    descriptorBindings.size() * sizeof(uint32_t));
    }
    dsp::fnv1aMix(pipelineInputHash, &pushConstantBytes, sizeof(pushConstantBytes));
    std::vector<char> seed;
    if (VulkanSpirvDiskCache::loadPipelineBinary(artifactKey, deviceTag, pipelineInputHash, seed) &&
        !pipelineBinaryMatchesDevice(seed, properties)) {
      DSP_DIAG(BACKEND, "VulkanPipelineCache: pipeline binary for op '%s' (artifact %s) has a foreign "
               "driver header - recompiling", opName.c_str(), artifactKey.c_str());
      seed.clear();
    }
    VkPipelineCacheCreateInfo cacheInfo = {};
    cacheInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    cacheInfo.initialDataSize = seed.size();
    cacheInfo.pInitialData = seed.empty() ? nullptr : seed.data();
    VkResult cacheResult = vkCreatePipelineCache(device, &cacheInfo, nullptr, &entryCache);
    if (cacheResult != VK_SUCCESS && !seed.empty()) {
      // The driver refused the seed: compile from an empty cache and rewrite.
      entryCache = VK_NULL_HANDLE;
      seed.clear();
      cacheInfo.initialDataSize = 0;
      cacheInfo.pInitialData = nullptr;
      cacheResult = vkCreatePipelineCache(device, &cacheInfo, nullptr, &entryCache);
    }
    if (cacheResult != VK_SUCCESS) {
      vulkanRecordCompileFailure("vkCreatePipelineCache failed for op '%s' (result=%d)", opName.c_str(),
                           static_cast<int>(cacheResult));
      vkDestroyShaderModule(device, shaderModule, nullptr);
      vkDestroyPipelineLayout(device, outLayout, nullptr);
      vkDestroyDescriptorSetLayout(device, outDescLayout, nullptr);
      outLayout = VK_NULL_HANDLE;
      outDescLayout = VK_NULL_HANDLE;
      return VK_NULL_HANDLE;
    }
    seededBytes = seed.size();
    if (seededBytes > 0) sd::config::VulkanConfig::getInstance().incrementPipelineBlobLoads();
  }
  result = vkCreateComputePipelines(device, persistBinary ? entryCache : driverPipelineCache_, 1,
                                    &pipelineInfo, nullptr, &pipeline);

  if (persistBinary) {
    // A seeded cache the driver served unchanged reports the seeded size; any
    // other size means this creation compiled and the entry is rewritten.
    size_t dataSize = 0;
    if (result == VK_SUCCESS &&
        vkGetPipelineCacheData(device, entryCache, &dataSize, nullptr) == VK_SUCCESS &&
        dataSize > 0 && dataSize != seededBytes) {
      std::vector<char> data(dataSize);
      if (vkGetPipelineCacheData(device, entryCache, &dataSize, data.data()) == VK_SUCCESS &&
          VulkanSpirvDiskCache::storePipelineBinary(artifactKey, deviceTag, opName, pipelineInputHash,
                                                    data.data(), dataSize)) {
        sd::config::VulkanConfig::getInstance().incrementPipelineBlobSaves();
        DSP_DIAG(BACKEND, "VulkanPipelineCache: pipeline binary stored for op '%s' (artifact %s, %zu bytes)",
                 opName.c_str(), artifactKey.c_str(), dataSize);
      }
    }
    vkDestroyPipelineCache(device, entryCache, nullptr);
  }

  // --- 5. Always destroy the shader module ---
  // The compiled shader code is baked into the VkPipeline; the VkShaderModule
  // object is no longer needed after pipeline creation.
  vkDestroyShaderModule(device, shaderModule, nullptr);

  if (result != VK_SUCCESS) {
    vulkanRecordCompileFailure("vkCreateComputePipelines failed (result=%d)",
              static_cast<int>(result));
    vkDestroyPipelineLayout(device, outLayout, nullptr);
    vkDestroyDescriptorSetLayout(device, outDescLayout, nullptr);
    outLayout = VK_NULL_HANDLE;
    outDescLayout = VK_NULL_HANDLE;
    return VK_NULL_HANDLE;
  }

  return pipeline;
}

void VulkanPipelineCache::destroyCachedPipeline(CachedPipeline& cp) {
  if (device_ == VK_NULL_HANDLE) return;

  // Destroy in reverse creation order.
  if (cp.pipeline != VK_NULL_HANDLE) {
    vkDestroyPipeline(device_, cp.pipeline, nullptr);
    cp.pipeline = VK_NULL_HANDLE;
  }
  if (cp.layout != VK_NULL_HANDLE) {
    vkDestroyPipelineLayout(device_, cp.layout, nullptr);
    cp.layout = VK_NULL_HANDLE;
  }
  if (cp.descSetLayout != VK_NULL_HANDLE) {
    vkDestroyDescriptorSetLayout(device_, cp.descSetLayout, nullptr);
    cp.descSetLayout = VK_NULL_HANDLE;
  }
}

}  // namespace graph
}  // namespace sd

#endif  // SD_VULKAN_PIPELINE_CACHE_ENABLED
#endif  // HAVE_VULKAN
