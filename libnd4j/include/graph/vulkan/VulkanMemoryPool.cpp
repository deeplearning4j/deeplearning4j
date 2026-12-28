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

#include <system/common.h>

#if defined(HAVE_VULKAN) && HAVE_VULKAN

#include <graph/vulkan/VulkanMemoryPool.h>
#include <graph/vulkan/VulkanDeviceContext.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <graph/DspDiagnostics.h>
#include <helpers/logger.h>
#include <memory/DeviceFailoverPolicy.h>
#include <system/Environment.h>

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <type_traits>

#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace sd {
namespace graph {

// MemoryCounter charge of the allocation the calling thread is about to request
// from allocate(), declared by the charging caller (DataBuffer::allocateSpecial
// declares it with an extern in its own translation unit). -1: the allocation is
// never charged, so the per-device cap does not apply to it. allocate() consumes
// it on entry.
thread_local LongType tl_cappedAllocationCharge = -1;

// ── Allocation failure reporting (cudaGetLastError analog) ────────────────

namespace {

struct VulkanGraphBakedPinEntry {
  int refCount = 0;
  int deviceId = -1;
  bool freeRequested = false;
  uint64_t deferredTimeline = 0;
  uint64_t deferredGeneration = 0;
};

std::mutex g_vulkanGraphBakedPinMtx;
std::unordered_map<void*, VulkanGraphBakedPinEntry> g_vulkanGraphBakedPins;

bool isVulkanGraphBakedPinned(void* ptr) {
  if (ptr == nullptr) return false;
  std::lock_guard<std::mutex> lock(g_vulkanGraphBakedPinMtx);
  auto it = g_vulkanGraphBakedPins.find(ptr);
  return it != g_vulkanGraphBakedPins.end() && it->second.refCount > 0;
}

bool deferVulkanGraphBakedFreeIfPinned(void* ptr, uint64_t timelineValue,
                                       uint64_t generation) {
  if (ptr == nullptr) return false;
  std::lock_guard<std::mutex> lock(g_vulkanGraphBakedPinMtx);
  auto it = g_vulkanGraphBakedPins.find(ptr);
  if (it == g_vulkanGraphBakedPins.end() || it->second.refCount <= 0) {
    return false;
  }
  it->second.freeRequested = true;
  if (timelineValue != 0) {
    it->second.deferredTimeline = timelineValue;
  }
  if (generation != 0) {
    it->second.deferredGeneration = generation;
  }
  DSP_DIAG(MEMORY,
           "VULKAN_GRAPH_PIN defer-free ptr=%p dev=%d refCount=%d gen=%llu",
           ptr, it->second.deviceId, it->second.refCount,
           static_cast<unsigned long long>(it->second.deferredGeneration));
  return true;
}

void clearVulkanGraphBakedPins() {
  std::lock_guard<std::mutex> lock(g_vulkanGraphBakedPinMtx);
  g_vulkanGraphBakedPins.clear();
}

struct PreResolvedCopyRecordsState {
  uint64_t clearEpoch = 0;
  const void* ptrA = nullptr;
  VulkanAllocRecord recA{};
  VkDeviceSize offA = 0;
  const void* ptrB = nullptr;
  VulkanAllocRecord recB{};
  VkDeviceSize offB = 0;
};
std::atomic<int> g_activePreResolvedCopyScopes{0};

struct PreResolvedCopyRecordsTls {
  PreResolvedCopyRecordsState state;

  ~PreResolvedCopyRecordsTls() {
    if (state.ptrA != nullptr || state.ptrB != nullptr) {
      g_activePreResolvedCopyScopes.fetch_sub(1, std::memory_order_relaxed);
    }
  }
};

// Single TLS block for VulkanMemoryPool allocation state & pre-resolved copy
// records: collapses 5 separate __emutls_get_address lookups on Android (minSdk=28)
// into one shared TLS anchor.
struct VulkanMemoryPoolTls {
  // The charge of the allocate() call in progress on this thread, held across
  // every placement attempt of that call.
  LongType activeCappedCharge = -1;
  std::string lastAllocationError;
  // Set when the calling thread's most recent failure was heap exhaustion (the
  // only failure allocate()'s failover policy handles), cleared per attempt.
  bool lastAllocationOutOfMemory = false;
  // Set when the calling thread's last failover hit failover Step 3's host or
  // pinned-host limit. Those are hard limits (CudaMemoryPool throws there): the
  // allocation fails instead of falling through to a local attempt.
  bool failoverHardLimitExceeded = false;
  PreResolvedCopyRecordsTls preResolvedCopy;
};

thread_local VulkanMemoryPoolTls g_vulkanPoolTls;

bool isOutOfMemoryResult(VkResult result) {
  return result == VK_ERROR_OUT_OF_DEVICE_MEMORY ||
         result == VK_ERROR_OUT_OF_HOST_MEMORY;
}

const char* vkResultName(VkResult result) {
  switch (result) {
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_TOO_MANY_OBJECTS: return "VK_ERROR_TOO_MANY_OBJECTS";
    case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
    case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
    default: return "VkResult";
  }
}

uint32_t memoryTypeHeap(VkPhysicalDevice phys, uint32_t memTypeIdx) {
  if (phys == VK_NULL_HANDLE) return UINT32_MAX;
  VkPhysicalDeviceMemoryProperties props = {};
  vkGetPhysicalDeviceMemoryProperties(phys, &props);
  return memTypeIdx < props.memoryTypeCount
             ? props.memoryTypes[memTypeIdx].heapIndex
             : UINT32_MAX;
}

// "memoryType=N flags=0x.. heap=H heapSize=.. heapBudget=.. heapUsage=.."
// for the exact memory type an allocation targeted.
std::string describeMemoryType(int deviceId, VkPhysicalDevice phys,
                               uint32_t memTypeIdx) {
  VkPhysicalDeviceMemoryProperties props = {};
  if (phys != VK_NULL_HANDLE) vkGetPhysicalDeviceMemoryProperties(phys, &props);
  if (phys == VK_NULL_HANDLE || memTypeIdx >= props.memoryTypeCount) {
    return "memoryType=" + std::to_string(memTypeIdx) + " (unknown)";
  }
  const uint32_t heapIndex = props.memoryTypes[memTypeIdx].heapIndex;
  uint64_t heapSize = 0;
  uint64_t budget = 0;
  uint64_t usage = 0;
  const bool haveBudget = VulkanDeviceManager::getInstance().getHeapBudget(
      deviceId, heapIndex, heapSize, budget, usage);
  if (heapSize == 0 && heapIndex < props.memoryHeapCount) {
    heapSize = props.memoryHeaps[heapIndex].size;
  }
  char text[256];
  if (haveBudget) {
    std::snprintf(text, sizeof(text),
                  "memoryType=%u flags=0x%x heap=%u heapSize=%llu "
                  "heapBudget=%llu heapUsage=%llu",
                  memTypeIdx,
                  static_cast<unsigned>(props.memoryTypes[memTypeIdx].propertyFlags),
                  heapIndex, (unsigned long long)heapSize,
                  (unsigned long long)budget, (unsigned long long)usage);
  } else {
    std::snprintf(text, sizeof(text),
                  "memoryType=%u flags=0x%x heap=%u heapSize=%llu "
                  "heapBudget=unavailable",
                  memTypeIdx,
                  static_cast<unsigned>(props.memoryTypes[memTypeIdx].propertyFlags),
                  heapIndex, (unsigned long long)heapSize);
  }
  return std::string(text);
}

void reportAllocationFailure(const std::string& message) {
  // The latest reported failure decides whether failover applies;
  // reportOutOfMemory() re-marks heap exhaustion after this call.
  g_vulkanPoolTls.lastAllocationOutOfMemory = false;
  g_vulkanPoolTls.lastAllocationError = message;
  sd_printf("%s\n", message.c_str());
}

// Out-of-memory report for one Vulkan memory request, naming the device,
// memory type, heap and its budget, and the requested size.
void reportOutOfMemory(const char* where, int deviceId, VkPhysicalDevice phys,
                       uint32_t memTypeIdx, VkDeviceSize requestBytes,
                       const char* cause) {
  reportAllocationFailure(
      std::string("VulkanMemoryPool::") + where + ": out of memory (" + cause +
      ") device=" + std::to_string(deviceId) + " " +
      describeMemoryType(deviceId, phys, memTypeIdx) +
      " requested=" + std::to_string(static_cast<unsigned long long>(requestBytes)));
  g_vulkanPoolTls.lastAllocationOutOfMemory = true;
}

// Driver-reported availability on the heap a memory type draws from (its
// VK_EXT_memory_budget budget minus usage); the device-wide estimate when the
// driver reports no per-heap budget. A request above it is out of memory.
uint64_t heapAvailableBytes(int deviceId, VkPhysicalDevice phys, uint32_t memTypeIdx) {
  uint64_t heapSize = 0;
  uint64_t budget = 0;
  uint64_t usage = 0;
  const uint32_t heapIndex = memoryTypeHeap(phys, memTypeIdx);
  if (heapIndex != UINT32_MAX &&
      VulkanDeviceManager::getInstance().getHeapBudget(deviceId, heapIndex, heapSize,
                                                       budget, usage)) {
    return budget > usage ? budget - usage : 0u;
  }
  return VulkanDeviceManager::getInstance().getFreeMemory(deviceId);
}

// ── Virtual-address token-range arena (eliminates per-alloc mmap/munmap + TLB shootdown) ──
#if !defined(_WIN32) && defined(INTPTR_MAX) && INTPTR_MAX == INT64_MAX
constexpr VkDeviceSize kTokenArenaMaxSliceBytes = 16ULL * 1024 * 1024;
constexpr size_t kTokenArenaSlabBytes = 256ULL * 1024 * 1024;
constexpr size_t kTokenArenaAlign = 64u;

struct TokenArenaSlab {
  uintptr_t base = 0;
  size_t size = 0;
  size_t bump = 0;
  std::map<uintptr_t, size_t> freeSpans;  // start -> length (coalesced)
};

struct TokenRangeArenaState {
  std::mutex mtx;  // Leaf mutex (never calls out to any pool mutex or Vulkan API)
  std::vector<TokenArenaSlab> slabs;
};

TokenRangeArenaState& tokenRangeArena() {
  static auto* state = new TokenRangeArenaState();
  return *state;
}

void* tokenArenaAllocate(VkDeviceSize bytes) {
  if (bytes == 0) bytes = 1;
  if (bytes > kTokenArenaMaxSliceBytes) return nullptr;
  const size_t aligned =
      (static_cast<size_t>(bytes) + (kTokenArenaAlign - 1u)) & ~(kTokenArenaAlign - 1u);
  auto& arena = tokenRangeArena();
  std::lock_guard<std::mutex> lock(arena.mtx);
  for (auto it = arena.slabs.rbegin(); it != arena.slabs.rend(); ++it) {
    TokenArenaSlab& slab = *it;
    if (slab.bump + aligned <= slab.size) {
      const uintptr_t addr = slab.base + slab.bump;
      slab.bump += aligned;
      return reinterpret_cast<void*>(addr);
    }
    for (auto fit = slab.freeSpans.begin(); fit != slab.freeSpans.end(); ++fit) {
      if (fit->second >= aligned) {
        const uintptr_t addr = fit->first;
        const size_t rem = fit->second - aligned;
        slab.freeSpans.erase(fit);
        if (rem > 0) slab.freeSpans.emplace(addr + aligned, rem);
        return reinterpret_cast<void*>(addr);
      }
    }
  }
  void* mapped = mmap(nullptr, kTokenArenaSlabBytes, PROT_NONE,
                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (mapped == MAP_FAILED) return nullptr;
  TokenArenaSlab slab;
  slab.base = reinterpret_cast<uintptr_t>(mapped);
  slab.size = kTokenArenaSlabBytes;
  slab.bump = aligned;
  arena.slabs.push_back(std::move(slab));
  return mapped;
}

bool tokenArenaRelease(void* base, VkDeviceSize bytes) {
  if (base == nullptr) return false;
  if (bytes == 0) bytes = 1;
  if (bytes > kTokenArenaMaxSliceBytes) return false;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(base);
  const size_t aligned =
      (static_cast<size_t>(bytes) + (kTokenArenaAlign - 1u)) & ~(kTokenArenaAlign - 1u);
  auto& arena = tokenRangeArena();
  std::lock_guard<std::mutex> lock(arena.mtx);
  for (TokenArenaSlab& slab : arena.slabs) {
    if (addr >= slab.base && addr < slab.base + slab.size) {
      uintptr_t mergedStart = addr;
      size_t mergedLen = aligned;
      auto next = slab.freeSpans.lower_bound(addr);
      if (next != slab.freeSpans.end() && mergedStart + mergedLen == next->first) {
        mergedLen += next->second;
        next = slab.freeSpans.erase(next);
      }
      if (next != slab.freeSpans.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second == mergedStart) {
          mergedStart = prev->first;
          mergedLen += prev->second;
          slab.freeSpans.erase(prev);
        }
      }
      if (mergedStart + mergedLen == slab.base + slab.bump) {
        slab.bump = mergedStart - slab.base;
      } else {
        slab.freeSpans.emplace(mergedStart, mergedLen);
      }
      return true;
    }
  }
  return false;
}

void tokenArenaTrimEmptySlabs() {
  auto& arena = tokenRangeArena();
  std::lock_guard<std::mutex> lock(arena.mtx);
  for (auto it = arena.slabs.begin(); it != arena.slabs.end();) {
    if (it->bump == 0 && it->freeSpans.empty()) {
      munmap(reinterpret_cast<void*>(it->base), it->size);
      it = arena.slabs.erase(it);
    } else {
      ++it;
    }
  }
}
#endif

// ── Per-device size-bucketed VkBuffer + bound-span recycle cache ──────────────
// Eliminates per-alloc vkCreateBuffer + vkGetBufferMemoryRequirements +
// vkBindBufferMemory + vkDestroyBuffer across dynamic-T inference tensors and
// per-op SHAPE_TABLE staged buffers. Strictly guarded by VulkanMemoryPool::devicesMtx_.
constexpr VkDeviceSize kMaxRecycledBufferBytes = 4ULL * 1024 * 1024;
constexpr size_t kMaxRecycledPerBucket = 16u;
constexpr size_t kMaxRecycledCountPerDevice = 256u;
constexpr uint64_t kMaxRecycledTotalBytesPerDevice = 64ULL * 1024 * 1024;

VkDeviceSize recycleBucketSize(VkDeviceSize paddedSize) {
  if (paddedSize <= 256u) return 256u;
  if (paddedSize > kMaxRecycledBufferBytes) return 0u;
  uint64_t v = static_cast<uint64_t>(paddedSize - 1u);
  unsigned msb = 0;
  while (v >>= 1u) ++msb;
  const uint64_t step = msb >= 10u ? (1ULL << (msb - 2u)) : 256ULL;
  const uint64_t rounded = ((static_cast<uint64_t>(paddedSize) + step - 1u) / step) * step;
  return rounded <= kMaxRecycledBufferBytes ? static_cast<VkDeviceSize>(rounded) : 0u;
}

struct RecycledVkBufferEntry {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDevice logicalDevice = VK_NULL_HANDLE;
  int deviceId = -1;
  uint32_t memTypeIdx = 0;
  VkMemoryPropertyFlags memoryPropertyFlags = 0;
  VkBufferUsageFlags bufferUsage = 0;
  VkMemoryAllocateFlags allocationFlags = 0;
  bool hostVisible = false;
  bool uma = false;
  void* blockKey = nullptr;
  VkDeviceSize offsetInBlock = 0;
  VkDeviceSize reservedSize = 0;
  VkDeviceSize createdBufferSize = 0;
};

struct DeviceRecycledBufferCache {
  std::unordered_map<VkDeviceSize, std::vector<RecycledVkBufferEntry>> buckets;
  size_t totalCount = 0;
  uint64_t totalReservedBytes = 0;
};

struct GlobalRecycledBufferCache {
  std::unordered_map<int, DeviceRecycledBufferCache> byDevice;
  std::unordered_map<VkBuffer, VkDeviceSize> createdSizeByBuffer;
  std::unordered_map<VkBuffer, bool> umaByBuffer;
};

GlobalRecycledBufferCache& recycledBufferCache() {
  static auto* cache = new GlobalRecycledBufferCache();
  return *cache;
}

template <typename ReclaimFn>
size_t drainRecycledBuffersForDeviceLocked(int deviceId, const uint32_t* filterMemTypeIdx,
                                           ReclaimFn&& reclaimBlock) {
  auto& global = recycledBufferCache();
  auto devIt = global.byDevice.find(deviceId);
  if (devIt == global.byDevice.end()) return 0;
  DeviceRecycledBufferCache& devCache = devIt->second;
  size_t drained = 0;
  for (auto bit = devCache.buckets.begin(); bit != devCache.buckets.end();) {
    auto& vec = bit->second;
    for (auto eit = vec.begin(); eit != vec.end();) {
      if (filterMemTypeIdx != nullptr && eit->memTypeIdx != *filterMemTypeIdx) {
        ++eit;
        continue;
      }
      if (eit->buffer != VK_NULL_HANDLE && eit->logicalDevice != VK_NULL_HANDLE) {
        global.createdSizeByBuffer.erase(eit->buffer);
        global.umaByBuffer.erase(eit->buffer);
        vkDestroyBuffer(eit->logicalDevice, eit->buffer, nullptr);
      }
      if (eit->blockKey != nullptr) {
        reclaimBlock(eit->blockKey, eit->offsetInBlock, eit->reservedSize);
      }
      if (devCache.totalCount > 0) --devCache.totalCount;
      devCache.totalReservedBytes = devCache.totalReservedBytes >= eit->reservedSize
                                        ? devCache.totalReservedBytes - eit->reservedSize
                                        : 0u;
      ++drained;
      eit = vec.erase(eit);
    }
    if (vec.empty()) {
      bit = devCache.buckets.erase(bit);
    } else {
      ++bit;
    }
  }
  if (devCache.buckets.empty()) {
    global.byDevice.erase(devIt);
  }
  return drained;
}

template <typename ReclaimFn>
void drainAllRecycledBuffersLocked(ReclaimFn&& reclaimBlock) {
  auto& global = recycledBufferCache();
  std::vector<int> devIds;
  devIds.reserve(global.byDevice.size());
  for (const auto& kv : global.byDevice) devIds.push_back(kv.first);
  for (int devId : devIds) {
    drainRecycledBuffersForDeviceLocked(devId, nullptr, reclaimBlock);
  }
  global.createdSizeByBuffer.clear();
  global.umaByBuffer.clear();
}

}  // namespace

std::string VulkanMemoryPool::lastAllocationError() {
  return g_vulkanPoolTls.lastAllocationError;
}

// ── Singleton ──────────────────────────────────────────────────────────────

VulkanMemoryPool& VulkanMemoryPool::getInstance() {
  static VulkanMemoryPool instance;
  return instance;
}

// ── Token-range reservation (Option A) ──────────────────────────────────────
//
// Address-space-only reservation: no physical/commit memory is ever backed by
// these pages, and nothing on the host ever reads or writes through them —
// they exist only so a unique, OS-guaranteed-non-colliding pointer range is
// available to resolve interior (view) pointers via rangeIndex_. Deliberately
// not reusing helpers/mman.h's mmap/munmap shim: that shim's PROT_NONE
// handling is for CreateFileMapping-backed file mappings and is not proven
// correct for an anonymous reservation-only mapping.

void* VulkanMemoryPool::reserveTokenRange(VkDeviceSize bytes) {
  if (bytes == 0) bytes = 1;
#if defined(_WIN32)
  void* base = VirtualAlloc(nullptr, static_cast<SIZE_T>(bytes), MEM_RESERVE,
                            PAGE_NOACCESS);
  return base;
#else
#if defined(INTPTR_MAX) && INTPTR_MAX == INT64_MAX
  if (void* arenaPtr = tokenArenaAllocate(bytes)) return arenaPtr;
#endif
  void* base = mmap(nullptr, static_cast<size_t>(bytes), PROT_NONE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (base == MAP_FAILED) return nullptr;
  return base;
#endif
}

void VulkanMemoryPool::releaseTokenRange(void* base, VkDeviceSize bytes) {
  if (base == nullptr) return;
#if defined(_WIN32)
  (void)bytes;
  VirtualFree(base, 0, MEM_RELEASE);
#else
  if (bytes == 0) bytes = 1;
#if defined(INTPTR_MAX) && INTPTR_MAX == INT64_MAX
  if (tokenArenaRelease(base, bytes)) return;
#endif
  munmap(base, static_cast<size_t>(bytes));
#endif
}

VulkanMemoryPool::VulkanMemoryPool(VkDeviceSize blockSize,
                                   VkDeviceSize dedicatedThreshold)
    : blockSize_(blockSize), dedicatedThreshold_(dedicatedThreshold) {
  // Failover limits come from the same Environment settings CudaMemoryPool
  // reads (SD_CUDA_PINNED_HOST_LIMIT in MB, SD_CUDA_SOFT_LIMIT_PERCENT).
  const int64_t pinnedLimitMB = sd::Environment::getInstance().cudaPinnedHostLimit();
  pinnedHostBytesLimit_.store(
      pinnedLimitMB > 0 ? static_cast<uint64_t>(pinnedLimitMB) * 1024ULL * 1024ULL : 0u,
      std::memory_order_relaxed);
  const int softLimit = sd::Environment::getInstance().cudaSoftLimitPercent();
  if (softLimit > 0 && softLimit <= 100) {
    softLimitPercent_.store(softLimit, std::memory_order_relaxed);
  }
}

namespace {
std::atomic<size_t> g_nonHostMappedAllocCount{0};

static_assert(std::is_trivially_copyable<VulkanAllocRecord>::value,
              "VulkanAllocRecord must remain trivially copyable for seqlock resolve cache");
constexpr size_t kResolveCacheSets = 2048;
constexpr size_t kResolveCacheWays = 2;
constexpr size_t kAllocRecordWords =
    (sizeof(VulkanAllocRecord) + sizeof(uint64_t) - 1) / sizeof(uint64_t);

struct alignas(64) ResolveCacheSlot {
  std::atomic<uint64_t> seq{0};
  std::atomic<const VulkanMemoryPool*> pool{nullptr};
  std::atomic<const void*> ptr{nullptr};
  std::atomic<uint64_t> epoch{0};
  std::atomic<int> deviceId{-1};
  std::atomic<uint64_t> words[kAllocRecordWords];
};

struct ResolveCacheSet {
  ResolveCacheSlot ways[kResolveCacheWays];
  uint8_t nextVictim = 0;  // mutated only under registryMtx_
};

std::atomic<uint64_t> g_resolveCacheEpoch{1};
ResolveCacheSet g_resolveCache[kResolveCacheSets];

inline size_t resolveCacheSetIndex(const void* ptr) {
  uint64_t x = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
  x ^= (x >> 16);
  x *= 0x9e3779b97f4a7c15ULL;
  x ^= (x >> 32);
  return static_cast<size_t>(x) & (kResolveCacheSets - 1);
}

inline void resolveCachePublishLocked(const VulkanMemoryPool* pool, const void* ptr,
                                      const VulkanAllocRecord& rec) {
  if (ptr == nullptr) return;
  const uint64_t curEpoch = g_resolveCacheEpoch.load(std::memory_order_relaxed);
  auto& set = g_resolveCache[resolveCacheSetIndex(ptr)];
  size_t way = kResolveCacheWays;
  for (size_t i = 0; i < kResolveCacheWays; ++i) {
    if (set.ways[i].ptr.load(std::memory_order_relaxed) == ptr &&
        set.ways[i].pool.load(std::memory_order_relaxed) == pool) {
      way = i;
      break;
    }
  }
  if (way == kResolveCacheWays) {
    for (size_t i = 0; i < kResolveCacheWays; ++i) {
      if (set.ways[i].ptr.load(std::memory_order_relaxed) == nullptr ||
          set.ways[i].epoch.load(std::memory_order_relaxed) != curEpoch) {
        way = i;
        break;
      }
    }
  }
  if (way == kResolveCacheWays) {
    way = static_cast<size_t>(set.nextVictim & 1u);
    set.nextVictim ^= 1u;
  }
  auto& slot = set.ways[way];
  const uint64_t s = slot.seq.load(std::memory_order_relaxed);
  slot.seq.store(s + 1ULL, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_release);
  slot.pool.store(pool, std::memory_order_relaxed);
  slot.ptr.store(ptr, std::memory_order_relaxed);
  slot.epoch.store(curEpoch, std::memory_order_relaxed);
  slot.deviceId.store(rec.deviceId, std::memory_order_relaxed);
  uint64_t buf[kAllocRecordWords]{};
  std::memcpy(buf, &rec, sizeof(VulkanAllocRecord));
  for (size_t w = 0; w < kAllocRecordWords; ++w) {
    slot.words[w].store(buf[w], std::memory_order_relaxed);
  }
  slot.seq.store(s + 2ULL, std::memory_order_release);
}

inline void resolveCacheInvalidateSlotLocked(const void* ptr) {
  if (ptr == nullptr) return;
  auto& set = g_resolveCache[resolveCacheSetIndex(ptr)];
  for (size_t i = 0; i < kResolveCacheWays; ++i) {
    auto& slot = set.ways[i];
    if (slot.ptr.load(std::memory_order_relaxed) != ptr) continue;
    const uint64_t s = slot.seq.load(std::memory_order_relaxed);
    slot.seq.store(s + 1ULL, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    slot.ptr.store(nullptr, std::memory_order_relaxed);
    slot.pool.store(nullptr, std::memory_order_relaxed);
    slot.deviceId.store(-1, std::memory_order_relaxed);
    slot.seq.store(s + 2ULL, std::memory_order_release);
  }
}

inline void registryInsertLocked(const VulkanMemoryPool* pool,
                                 std::unordered_map<void*, VulkanAllocRecord>& registry,
                                 std::map<uintptr_t, VkDeviceSize>& rangeIndex,
                                 void* ptr, const VulkanAllocRecord& rec) {
  auto [it, inserted] = registry.emplace(ptr, rec);
  if (!inserted) {
    const bool oldNonHost = (it->second.mappedPtr == nullptr);
    const bool newNonHost = (rec.mappedPtr == nullptr);
    it->second = rec;
    if (oldNonHost != newNonHost) {
      if (newNonHost) g_nonHostMappedAllocCount.fetch_add(1, std::memory_order_release);
      else g_nonHostMappedAllocCount.fetch_sub(1, std::memory_order_release);
    }
  } else if (rec.mappedPtr == nullptr) {
    g_nonHostMappedAllocCount.fetch_add(1, std::memory_order_release);
  }
  rangeIndex[reinterpret_cast<uintptr_t>(ptr)] = rec.logicalSize;
  resolveCachePublishLocked(pool, ptr, rec);
}

inline void registryEraseLocked(std::unordered_map<void*, VulkanAllocRecord>& registry,
                                std::map<uintptr_t, VkDeviceSize>& rangeIndex,
                                std::unordered_map<void*, VulkanAllocRecord>::iterator it) {
  resolveCacheInvalidateSlotLocked(it->first);
  if (it->second.mappedPtr == nullptr) {
    g_nonHostMappedAllocCount.fetch_sub(1, std::memory_order_release);
  }
  rangeIndex.erase(reinterpret_cast<uintptr_t>(it->first));
  registry.erase(it);
}

}  // namespace

void vulkanSaveAndSetPreResolvedCopyRecords(
    void* savedOut, uint64_t clearEpoch,
    const void* ptrA, const VulkanAllocRecord* recA, VkDeviceSize offA,
    const void* ptrB, const VulkanAllocRecord* recB, VkDeviceSize offB) {
  auto& cur = g_vulkanPoolTls.preResolvedCopy.state;
  const bool wasActive = (cur.ptrA != nullptr || cur.ptrB != nullptr);
  if (savedOut != nullptr) {
    *static_cast<PreResolvedCopyRecordsState*>(savedOut) = cur;
  }
  cur.clearEpoch = clearEpoch;
  cur.ptrA = (recA != nullptr) ? ptrA : nullptr;
  if (recA != nullptr) {
    cur.recA = *recA;
    cur.offA = offA;
  }
  cur.ptrB = (recB != nullptr) ? ptrB : nullptr;
  if (recB != nullptr) {
    cur.recB = *recB;
    cur.offB = offB;
  }
  const bool nowActive = (cur.ptrA != nullptr || cur.ptrB != nullptr);
  if (!wasActive && nowActive) {
    g_activePreResolvedCopyScopes.fetch_add(1, std::memory_order_relaxed);
  } else if (wasActive && !nowActive) {
    g_activePreResolvedCopyScopes.fetch_sub(1, std::memory_order_relaxed);
  }
}

void vulkanRestorePreResolvedCopyRecords(const void* savedIn) {
  auto& cur = g_vulkanPoolTls.preResolvedCopy.state;
  const bool wasActive = (cur.ptrA != nullptr || cur.ptrB != nullptr);
  if (savedIn != nullptr) {
    cur = *static_cast<const PreResolvedCopyRecordsState*>(savedIn);
  } else {
    cur.ptrA = nullptr;
    cur.ptrB = nullptr;
  }
  const bool nowActive = (cur.ptrA != nullptr || cur.ptrB != nullptr);
  if (!wasActive && nowActive) {
    g_activePreResolvedCopyScopes.fetch_add(1, std::memory_order_relaxed);
  } else if (wasActive && !nowActive) {
    g_activePreResolvedCopyScopes.fetch_sub(1, std::memory_order_relaxed);
  }
}

void vulkanPushPreResolvedCopyRecords(
    uint64_t clearEpoch,
    const void* ptrA, const VulkanAllocRecord* recA, VkDeviceSize offA,
    const void* ptrB, const VulkanAllocRecord* recB, VkDeviceSize offB) {
  vulkanSaveAndSetPreResolvedCopyRecords(nullptr, clearEpoch, ptrA, recA, offA, ptrB, recB, offB);
}

void vulkanClearPreResolvedCopyRecords() {
  if (g_activePreResolvedCopyScopes.load(std::memory_order_relaxed) == 0) return;
  auto& cur = g_vulkanPoolTls.preResolvedCopy.state;
  const bool wasActive = (cur.ptrA != nullptr || cur.ptrB != nullptr);
  cur.ptrA = nullptr;
  cur.ptrB = nullptr;
  if (wasActive) {
    g_activePreResolvedCopyScopes.fetch_sub(1, std::memory_order_relaxed);
  }
}

bool vulkanTryLookupPreResolvedCopyRecord(const VulkanMemoryPool& pool, const void* ptr,
                                          VulkanAllocRecord& outRec, VkDeviceSize& outOff) {
  if (ptr == nullptr || g_activePreResolvedCopyScopes.load(std::memory_order_relaxed) == 0) {
    return false;
  }
  const auto& cur = g_vulkanPoolTls.preResolvedCopy.state;
  if (cur.ptrA == nullptr && cur.ptrB == nullptr) return false;
  if (cur.clearEpoch != pool.registryClearEpoch()) return false;
  if (cur.ptrA == ptr) {
    outRec = cur.recA;
    outOff = cur.offA;
    return true;
  }
  if (cur.ptrB == ptr) {
    outRec = cur.recB;
    outOff = cur.offB;
    return true;
  }
  return false;
}

VulkanMemoryPool::~VulkanMemoryPool() { shutdown(); }

void VulkanMemoryPool::shutdown() {
  std::call_once(shutdownFlag_, [this]() {
    // Reclaim both retired and still-live records before freeing their backing
    // blocks. This runs from the backend lifecycle while the Vulkan loader and
    // ICD are still live; the destructor later becomes an idempotent no-op.
    std::vector<void*> livePointers;
    std::vector<int> deviceIds;
    {
      std::lock_guard<std::mutex> registryLock(registryMtx_);
      // Quarantined placements (allocation identity invariant 1) are
      // pool-owned: reclaim them with everything else.
      for (const auto& entry : quarantine_) {
        registryInsertLocked(this, registry_, rangeIndex_, entry.first, entry.second);
      }
      quarantine_.clear();
      releasedQuarantine_.clear();  // already back in registry_
      livePointers.reserve(registry_.size());
      for (const auto& entry : registry_) {
        livePointers.push_back(entry.first);
        if (entry.second.deviceId >= 0 &&
            std::find(deviceIds.begin(), deviceIds.end(),
                      entry.second.deviceId) == deviceIds.end()) {
          deviceIds.push_back(entry.second.deviceId);
        }
      }
    }
    for (int deviceId : deviceIds) {
      auto* context = VulkanDeviceContext::getContext(deviceId);
      if (context != nullptr) {
        VkResult waitResult = context->waitComputeIdle();
        if (waitResult != VK_SUCCESS) {
          sd_printf("VulkanMemoryPool::shutdown: compute-queue wait failed "
                    "device=%d res=%d\n",
                    deviceId, static_cast<int>(waitResult));
          if (waitResult == VK_ERROR_DEVICE_LOST) context->markLost();
        }
      }
    }

    std::lock_guard<std::mutex> devicesLock(devicesMtx_);
    clearVulkanGraphBakedPins();
    drainAllRecycledBuffersLocked([](void* blockKey, VkDeviceSize off, VkDeviceSize sz) {
      static_cast<Block*>(blockKey)->reclaim(off, sz);
    });
    for (void* ptr : livePointers) {
      doReclaim(ptr, false);
    }
    drainAllRecycledBuffersLocked([](void* blockKey, VkDeviceSize off, VkDeviceSize sz) {
      static_cast<Block*>(blockKey)->reclaim(off, sz);
    });
    // Every PINNED_HOST failover record was reclaimed above (CudaMemoryPool
    // teardown zeroes its pinned count the same way).
    pinnedHostBytesUsed_.store(0, std::memory_order_relaxed);

    for (auto& statePtr : deviceStates_) {
      if (!statePtr) continue;
      auto& state = *statePtr;
      std::lock_guard<std::mutex> stateLock(state.mtx);
      state.retireList.clear();

      for (auto& poolEntry : state.pools) {
        for (auto& block : poolEntry.second.blocks) {
          if (!block) continue;
          if (block->mappedBase != nullptr &&
              block->memory != VK_NULL_HANDLE) {
            vkUnmapMemory(block->logicalDevice, block->memory);
            block->mappedBase = nullptr;
          }
          if (block->memory != VK_NULL_HANDLE) {
            vkFreeMemory(block->logicalDevice, block->memory, nullptr);
            block->memory = VK_NULL_HANDLE;
          }
        }
      }
      state.pools.clear();
      state.dedicatedMemMap.clear();
    }
    deviceStates_.clear();

    // Allocations invalidated by an earlier suspendRelease() whose owners never
    // released them: drop their address reservations with the pool.
    std::lock_guard<std::mutex> registryLock(registryMtx_);
    std::vector<void*> tombstoned;
    tombstoned.reserve(tombstones_.size());
    for (const auto& entry : tombstones_) tombstoned.push_back(entry.first);
    for (void* ptr : tombstoned) releaseInvalidatedLocked(ptr);
#if !defined(_WIN32) && defined(INTPTR_MAX) && INTPTR_MAX == INT64_MAX
    tokenArenaTrimEmptySlabs();
#endif
  });
}

// ── Backend suspension (vulkanSuspend) ─────────────────────────────────────

uintptr_t VulkanMemoryPool::reserveExactRange(const void* base, VkDeviceSize bytes,
                                              VkDeviceSize& reservedBytes) {
  reservedBytes = 0;
  if (base == nullptr || bytes == 0) return 0;
  const uintptr_t address = reinterpret_cast<uintptr_t>(base);
#if defined(_WIN32)
  SYSTEM_INFO info;
  GetSystemInfo(&info);
  const uintptr_t granularity =
      info.dwAllocationGranularity != 0 ? info.dwAllocationGranularity : 65536u;
  const uintptr_t page = info.dwPageSize != 0 ? info.dwPageSize : 4096u;
  const uintptr_t start = address & ~(granularity - 1);
  const uintptr_t end = (address + static_cast<uintptr_t>(bytes) + page - 1) & ~(page - 1);
  void* reserved = VirtualAlloc(reinterpret_cast<void*>(start), static_cast<SIZE_T>(end - start),
                                MEM_RESERVE, PAGE_NOACCESS);
  if (reserved != reinterpret_cast<void*>(start)) {
    if (reserved != nullptr) VirtualFree(reserved, 0, MEM_RELEASE);
    return 0;
  }
#else
  const long pageSizeValue = sysconf(_SC_PAGESIZE);
  const uintptr_t page = pageSizeValue > 0 ? static_cast<uintptr_t>(pageSizeValue) : 4096u;
  const uintptr_t start = address & ~(page - 1);
  const uintptr_t end = (address + static_cast<uintptr_t>(bytes) + page - 1) & ~(page - 1);
  int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE;
#if defined(MAP_FIXED_NOREPLACE)
  // Never MAP_FIXED: that would silently replace a mapping someone else owns.
  flags |= MAP_FIXED_NOREPLACE;
#endif
  void* reserved = mmap(reinterpret_cast<void*>(start), static_cast<size_t>(end - start),
                        PROT_NONE, flags, -1, 0);
  if (reserved == MAP_FAILED) return 0;
  if (reserved != reinterpret_cast<void*>(start)) {
    // A kernel without MAP_FIXED_NOREPLACE treats the address as a hint.
    munmap(reserved, static_cast<size_t>(end - start));
    return 0;
  }
#endif
  reservedBytes = static_cast<VkDeviceSize>(end - start);
  return start;
}

void VulkanMemoryPool::releaseExactRange(uintptr_t key, VkDeviceSize reservedBytes) {
  if (key == 0) return;
#if defined(_WIN32)
  (void)reservedBytes;
  VirtualFree(reinterpret_cast<void*>(key), 0, MEM_RELEASE);
#else
  munmap(reinterpret_cast<void*>(key), static_cast<size_t>(reservedBytes));
#endif
}

uint64_t VulkanMemoryPool::suspendRelease() {
  std::lock_guard<std::mutex> devicesLock(devicesMtx_);
  clearVulkanGraphBakedPins();

  // 1. Frees already ordered by their owners: the caller drained every queue,
  //    so every retire-list stamp has passed.
  for (auto& statePtr : deviceStates_) {
    if (!statePtr) continue;
    std::deque<DeviceState::RetireEntry> retired;
    {
      std::lock_guard<std::mutex> stateLock(statePtr->mtx);
      retired.swap(statePtr->retireList);
    }
    for (const auto& entry : retired) doReclaim(entry.ptr, true, entry.generation);
  }
  // Quarantined placements already cleared for reclaim: nobody owns them.
  reclaimReleasedQuarantineLocked();
  // Drain recycled VkBuffers before destroying live allocations and backing blocks.
  drainAllRecycledBuffersLocked([](void* blockKey, VkDeviceSize off, VkDeviceSize sz) {
    static_cast<Block*>(blockKey)->reclaim(off, sz);
  });

  // 2. Everything still registered is owned by a cache that frees it later:
  //    invalidate it (see the header) and release its Vulkan objects.
  //    Quarantined placements (allocation identity invariant 1) were never
  //    handed out, so they are released without a tombstone.
  std::vector<std::pair<void*, VulkanAllocRecord>> live;
  size_t ownedCount = 0;
  {
    std::lock_guard<std::mutex> registryLock(registryMtx_);
    live.assign(registry_.begin(), registry_.end());
    ownedCount = live.size();
    live.insert(live.end(), quarantine_.begin(), quarantine_.end());
    registry_.clear();
    rangeIndex_.clear();
    g_resolveCacheEpoch.fetch_add(1, std::memory_order_acq_rel);
    g_nonHostMappedAllocCount.store(0, std::memory_order_release);
    quarantine_.clear();
    registryClearEpoch_.fetch_add(1, std::memory_order_release);
  }

  struct PendingHostRange {
    const void* base = nullptr;
    VkDeviceSize bytes = 0;
    std::vector<void*> pointers;
  };
  std::unordered_map<void*, PendingHostRange> blockRanges;  // keyed by Block*
  std::vector<PendingHostRange> dedicatedRanges;
  std::vector<std::pair<void*, Tombstone>> invalidated;
  invalidated.reserve(ownedCount);

  for (size_t index = 0; index < live.size(); ++index) {
    auto& entry = live[index];
    void* ptr = entry.first;
    const VulkanAllocRecord& rec = entry.second;
    if (rec.buffer != VK_NULL_HANDLE && rec.logicalDevice != VK_NULL_HANDLE) {
      vkDestroyBuffer(rec.logicalDevice, rec.buffer, nullptr);
    }
    // A span recycled in queue order was untracked when it was recycled.
    if (rec.failoverPlacement == VulkanFailoverPlacement::NONE && !rec.spanRecycled) {
      VulkanDeviceManager::getInstance().untrackAllocation(
          rec.deviceId, static_cast<size_t>(rec.reservedSize));
    }
    DeviceState* state = nullptr;
    if (rec.deviceId >= 0 && static_cast<size_t>(rec.deviceId) < deviceStates_.size()) {
      state = deviceStates_[static_cast<size_t>(rec.deviceId)].get();
    }
    if (rec.dedicated && state != nullptr) {
      auto memIt = state->dedicatedMemMap.find(ptr);
      if (memIt != state->dedicatedMemMap.end()) {
        if (rec.logicalDevice != VK_NULL_HANDLE && memIt->second != VK_NULL_HANDLE) {
          if (rec.hostVisible) vkUnmapMemory(rec.logicalDevice, memIt->second);
          vkFreeMemory(rec.logicalDevice, memIt->second, nullptr);
        }
        state->dedicatedMemMap.erase(memIt);
      }
    }

    if (index >= ownedCount) {
      // Quarantined: no owner holds this pointer, so no tombstone. Its block
      // memory goes back to the driver in step 3 with every other block.
      if (!rec.hostVisible) releaseTokenRange(ptr, rec.logicalSize);
      continue;
    }

    Tombstone tombstone;
    tombstone.deviceId = rec.deviceId;
    tombstone.logicalSize = rec.logicalSize;
    tombstone.tokenRange = !rec.hostVisible;  // the token reservation is kept
    tombstone.generation = rec.generation;
    invalidated.emplace_back(ptr, tombstone);

    if (rec.hostVisible) {
      if (rec.dedicated) {
        PendingHostRange range;
        range.base = ptr;
        range.bytes = rec.reservedSize > rec.logicalSize ? rec.reservedSize : rec.logicalSize;
        range.pointers.push_back(ptr);
        dedicatedRanges.push_back(std::move(range));
      } else if (rec.blockKey != nullptr) {
        auto* block = static_cast<Block*>(rec.blockKey);
        auto& range = blockRanges[rec.blockKey];
        range.base = block->mappedBase;
        range.bytes = block->blockSize;
        range.pointers.push_back(ptr);
      }
    }
  }

  // 3. Return every block to the driver and reset the per-device accounting.
  for (auto& statePtr : deviceStates_) {
    if (!statePtr) continue;
    auto& state = *statePtr;
    std::lock_guard<std::mutex> stateLock(state.mtx);
    for (auto& poolEntry : state.pools) {
      for (auto& block : poolEntry.second.blocks) {
        if (!block) continue;
        if (block->mappedBase != nullptr && block->memory != VK_NULL_HANDLE) {
          vkUnmapMemory(block->logicalDevice, block->memory);
          block->mappedBase = nullptr;
        }
        if (block->memory != VK_NULL_HANDLE) {
          vkFreeMemory(block->logicalDevice, block->memory, nullptr);
          block->memory = VK_NULL_HANDLE;
        }
      }
    }
    state.pools.clear();
    state.dedicatedMemMap.clear();
    state.blockIds.clear();
    state.retireList.clear();
    state.trackedBytes.store(0, std::memory_order_relaxed);
    state.reservedBytes.store(0, std::memory_order_relaxed);
  }
  pinnedHostBytesUsed_.store(0, std::memory_order_relaxed);

  // 4. Keep the invalidated addresses from being handed out again.
  std::unordered_map<void*, uintptr_t> hostKeys;
  std::unordered_map<uintptr_t, HostRangeReservation> newReservations;
  auto reserveRange = [&](const PendingHostRange& range) {
    if (range.base == nullptr || range.pointers.empty()) return;
    VkDeviceSize reservedBytes = 0;
    const uintptr_t key = reserveExactRange(range.base, range.bytes, reservedBytes);
    if (key == 0) {
      sd_printf("VulkanMemoryPool::suspendRelease: could not re-reserve the unmapped UMA "
                "range %p (+%llu bytes) of %zu invalidated allocation(s); their owners "
                "must re-create them before use (ConstantHelper does)\n",
                range.base, static_cast<unsigned long long>(range.bytes),
                range.pointers.size());
      return;
    }
    newReservations[key] = HostRangeReservation{reservedBytes, range.pointers.size()};
    for (void* ptr : range.pointers) hostKeys[ptr] = key;
  };
  for (const auto& entry : blockRanges) reserveRange(entry.second);
  for (const auto& range : dedicatedRanges) reserveRange(range);

  {
    std::lock_guard<std::mutex> registryLock(registryMtx_);
    for (auto& entry : newReservations) hostRangeReservations_[entry.first] = entry.second;
    for (auto& entry : invalidated) {
      auto keyIt = hostKeys.find(entry.first);
      if (keyIt != hostKeys.end()) entry.second.hostRangeKey = keyIt->second;
      // Never an earlier tombstone at this address: invariant 1 kept every
      // allocation that was live here off every outstanding tombstone.
      tombstones_[entry.first] = entry.second;
      tombstoneRanges_[reinterpret_cast<uintptr_t>(entry.first)] =
          entry.second.logicalSize == 0 ? 1 : entry.second.logicalSize;
    }
    hasTombstones_.store(!tombstones_.empty(), std::memory_order_release);
  }

  DSP_DIAG(MEMORY, "VulkanMemoryPool::suspendRelease: invalidated=%zu umaRanges=%zu",
           invalidated.size(), newReservations.size());
  return static_cast<uint64_t>(invalidated.size());
}

bool VulkanMemoryPool::releaseInvalidatedLocked(void* ptr) {
  if (ptr == nullptr) return false;
  auto it = tombstones_.find(ptr);
  if (it == tombstones_.end()) return false;
  const Tombstone tombstone = it->second;
  tombstones_.erase(it);
  const uintptr_t releasedBase = reinterpret_cast<uintptr_t>(ptr);
  VkDeviceSize releasedSpan = 1;
  auto spanIt = tombstoneRanges_.find(releasedBase);
  if (spanIt != tombstoneRanges_.end()) {
    releasedSpan = spanIt->second;
    tombstoneRanges_.erase(spanIt);
  }
  hasTombstones_.store(!tombstones_.empty(), std::memory_order_release);
  if (tombstone.tokenRange) releaseTokenRange(ptr, tombstone.logicalSize);
  if (tombstone.hostRangeKey != 0) {
    auto rangeIt = hostRangeReservations_.find(tombstone.hostRangeKey);
    if (rangeIt != hostRangeReservations_.end() && --rangeIt->second.refs == 0) {
      releaseExactRange(rangeIt->first, rangeIt->second.bytes);
      hostRangeReservations_.erase(rangeIt);
    }
  }

  // Invariant 1: a quarantined placement becomes reclaimable once no
  // tombstone overlaps it any more. It goes back into the registry (so
  // doReclaim() can release it) and onto releasedQuarantine_; the caller's
  // reclaimReleasedQuarantineLocked() frees it once registryMtx_ is dropped.
  for (auto quarantined = quarantine_.begin(); quarantined != quarantine_.end();) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(quarantined->first);
    const VkDeviceSize span =
        quarantined->second.logicalSize == 0 ? 1 : quarantined->second.logicalSize;
    const bool overlappedReleased =
        base < releasedBase + static_cast<uintptr_t>(releasedSpan) &&
        releasedBase < base + static_cast<uintptr_t>(span);
    if (overlappedReleased && !overlapsTombstoneLocked(base, span)) {
      registryInsertLocked(this, registry_, rangeIndex_, quarantined->first, quarantined->second);
      releasedQuarantine_.push_back(quarantined->first);
      quarantined = quarantine_.erase(quarantined);
    } else {
      ++quarantined;
    }
  }
  return true;
}

bool VulkanMemoryPool::releaseInvalidated(void* ptr) {
  {
    std::lock_guard<std::mutex> registryLock(registryMtx_);
    if (!releaseInvalidatedLocked(ptr)) return false;
  }
  std::lock_guard<std::mutex> devicesLock(devicesMtx_);
  reclaimReleasedQuarantineLocked();
  return true;
}

int VulkanMemoryPool::releaseInvalidatedIfGenerationLocked(void* ptr, uint64_t generation) {
  auto it = tombstones_.find(ptr);
  if (it == tombstones_.end()) return 0;
  if (generation != 0 && it->second.generation != generation) {
    staleGenerationFrees_.fetch_add(1, std::memory_order_relaxed);
    return -1;
  }
  releaseInvalidatedLocked(ptr);
  return 1;
}

bool VulkanMemoryPool::overlapsTombstoneLocked(uintptr_t base, VkDeviceSize bytes) const {
  if (tombstoneRanges_.empty()) return false;
  const uintptr_t end = base + static_cast<uintptr_t>(bytes == 0 ? 1 : bytes);
  // Tombstones are pairwise disjoint (see tombstoneRanges_), so the one with
  // the greatest base below `end` is the only candidate: every earlier one
  // ends at or before that candidate's base.
  auto it = tombstoneRanges_.lower_bound(end);
  if (it == tombstoneRanges_.begin()) return false;
  --it;
  return it->first + static_cast<uintptr_t>(it->second) > base;
}

bool VulkanMemoryPool::quarantineIfOverlapsTombstone(void* ptr) {
  if (ptr == nullptr || !hasTombstones_.load(std::memory_order_acquire)) return false;
  std::lock_guard<std::mutex> registryLock(registryMtx_);
  auto it = registry_.find(ptr);
  if (it == registry_.end()) return false;
  const uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
  if (!overlapsTombstoneLocked(base, it->second.logicalSize)) return false;
  const uint64_t quarantinedGen = it->second.generation;
  quarantine_[ptr] = it->second;
  registryEraseLocked(registry_, rangeIndex_, it);
  generationBandEpochs_[generationBand(quarantinedGen)].fetch_add(1, std::memory_order_release);
  tombstoneCollisions_.fetch_add(1, std::memory_order_relaxed);
  DSP_DIAG(MEMORY,
           "VulkanMemoryPool: placement %p overlaps an allocation invalidated by "
           "vulkanSuspend; quarantined until its owner releases it (quarantined=%zu)",
           ptr, quarantine_.size());
  return true;
}

void VulkanMemoryPool::reclaimReleasedQuarantineLocked() {
  std::vector<void*> released;
  {
    std::lock_guard<std::mutex> registryLock(registryMtx_);
    released.swap(releasedQuarantine_);
  }
  // Never returned to a caller and never bound to GPU work: nothing to wait for.
  for (void* ptr : released) doReclaim(ptr);
}

uint64_t VulkanMemoryPool::quarantinedAllocationCount() const {
  std::lock_guard<std::mutex> registryLock(registryMtx_);
  return static_cast<uint64_t>(quarantine_.size() + releasedQuarantine_.size());
}

uint64_t VulkanMemoryPool::allocationGeneration(const void* ptr) const {
  if (ptr == nullptr) return 0;
  void* key = const_cast<void*>(ptr);
  std::lock_guard<std::mutex> registryLock(registryMtx_);
  auto live = registry_.find(key);
  if (live != registry_.end()) return live->second.generation;
  auto invalidated = tombstones_.find(key);
  if (invalidated != tombstones_.end()) return invalidated->second.generation;
  return 0;
}

bool VulkanMemoryPool::consumeStaleOrInvalidated(void* ptr, uint64_t generation) {
  if (ptr == nullptr) return true;
  if (generation == 0) return releaseInvalidated(ptr);
  {
    std::lock_guard<std::mutex> registryLock(registryMtx_);
    const int tombstone = releaseInvalidatedIfGenerationLocked(ptr, generation);
    if (tombstone < 0) return true;  // another identity's tombstone: stale, counted
    if (tombstone == 0) {
      auto live = registry_.find(ptr);
      if (live != registry_.end() && live->second.generation == generation) {
        return false;  // the live allocation of this identity: caller frees it
      }
      // Already freed, or the address now belongs to a later allocation.
      staleGenerationFrees_.fetch_add(1, std::memory_order_relaxed);
      return true;
    }
  }
  std::lock_guard<std::mutex> devicesLock(devicesMtx_);
  reclaimReleasedQuarantineLocked();
  return true;
}

bool VulkanMemoryPool::isInvalidatedAllocation(const void* ptr) const {
  if (ptr == nullptr) return false;
  std::lock_guard<std::mutex> registryLock(registryMtx_);
  return tombstones_.find(const_cast<void*>(ptr)) != tombstones_.end();
}

uint64_t VulkanMemoryPool::invalidatedAllocationCount() const {
  std::lock_guard<std::mutex> registryLock(registryMtx_);
  return static_cast<uint64_t>(tombstones_.size());
}

uint64_t VulkanMemoryPool::liveAllocationCount() const {
  std::lock_guard<std::mutex> registryLock(registryMtx_);
  return static_cast<uint64_t>(registry_.size());
}

// ── Block::tryAllocate ─────────────────────────────────────────────────────

VkDeviceSize VulkanMemoryPool::Block::tryAllocate(VkDeviceSize size, VkDeviceSize align) {
  if (align == 0) align = 1;
  for (size_t i = 0; i < freeList.size(); ++i) {
    FreeSpan& span = freeList[i];
    // Align up without assuming the caller supplied a power of two.
    VkDeviceSize remainder = span.offset % align;
    VkDeviceSize padding = remainder == 0 ? 0 : align - remainder;
    if (padding > span.size || size > span.size - padding) continue;
    VkDeviceSize aligned = span.offset + padding;

    VkDeviceSize remaining = span.size - padding - size;
    // If there's a non-trivial padding prefix, keep it as a free span.
    if (padding > 0) {
      FreeSpan prefix{span.offset, padding};
      freeList.erase(freeList.begin() + static_cast<ptrdiff_t>(i));
      // Re-insert prefix and suffix.
      auto ins = std::lower_bound(freeList.begin(), freeList.end(), prefix,
                                  [](const FreeSpan& a, const FreeSpan& b){
                                    return a.offset < b.offset;
                                  });
      ins = freeList.insert(ins, prefix);
      if (remaining > 0) {
        FreeSpan suffix{aligned + size, remaining};
        ins = std::lower_bound(freeList.begin(), freeList.end(), suffix,
                               [](const FreeSpan& a, const FreeSpan& b){
                                 return a.offset < b.offset;
                               });
        freeList.insert(ins, suffix);
      }
    } else {
      // No padding — resize or remove the span.
      if (remaining > 0) {
        span.offset = aligned + size;
        span.size   = remaining;
      } else {
        freeList.erase(freeList.begin() + static_cast<ptrdiff_t>(i));
      }
    }
    ++activeAllocs;
    return aligned;
  }
  return std::numeric_limits<VkDeviceSize>::max();  // no fit
}

// ── Block::reclaim ─────────────────────────────────────────────────────────

void VulkanMemoryPool::Block::reclaim(VkDeviceSize offset, VkDeviceSize size) {
  if (activeAllocs > 0) --activeAllocs;
  returnSpan(offset, size);
}

void VulkanMemoryPool::Block::returnSpan(VkDeviceSize offset, VkDeviceSize size) {
  FreeSpan span{offset, size};
  auto it = std::lower_bound(freeList.begin(), freeList.end(), span,
                             [](const FreeSpan& a, const FreeSpan& b){
                               return a.offset < b.offset;
                             });
  it = freeList.insert(it, span);

  // Merge with next span.
  auto next = std::next(it);
  if (next != freeList.end() && it->offset + it->size == next->offset) {
    it->size += next->size;
    freeList.erase(next);
  }
  // Merge with previous span.
  if (it != freeList.begin()) {
    auto prev = std::prev(it);
    if (prev->offset + prev->size == it->offset) {
      prev->size += it->size;
      freeList.erase(it);
    }
  }
}

// ── Static helpers ─────────────────────────────────────────────────────────

namespace {

struct CachedPhysicalDeviceMemProps {
  std::mutex mtx;
  std::unordered_map<VkPhysicalDevice, VkPhysicalDeviceMemoryProperties> memProps;
  std::unordered_map<VkPhysicalDevice, VkDeviceSize> minStorageAlign;
};

CachedPhysicalDeviceMemProps& cachedPhysProps() {
  static auto* state = new CachedPhysicalDeviceMemProps();
  return *state;
}

const VkPhysicalDeviceMemoryProperties& getCachedPhysicalDeviceMemoryProperties(VkPhysicalDevice physDev) {
  auto& cache = cachedPhysProps();
  std::lock_guard<std::mutex> lock(cache.mtx);
  auto it = cache.memProps.find(physDev);
  if (it != cache.memProps.end()) return it->second;
  VkPhysicalDeviceMemoryProperties props = {};
  vkGetPhysicalDeviceMemoryProperties(physDev, &props);
  return cache.memProps.emplace(physDev, props).first->second;
}

VkDeviceSize getCachedMinStorageBufferOffsetAlignment(VkPhysicalDevice physDev) {
  auto& cache = cachedPhysProps();
  std::lock_guard<std::mutex> lock(cache.mtx);
  auto it = cache.minStorageAlign.find(physDev);
  if (it != cache.minStorageAlign.end()) return it->second;
  VkPhysicalDeviceProperties props = {};
  vkGetPhysicalDeviceProperties(physDev, &props);
  VkDeviceSize align = props.limits.minStorageBufferOffsetAlignment;
  if (align == 0) align = 1;
  cache.minStorageAlign.emplace(physDev, align);
  return align;
}

}  // namespace

uint32_t VulkanMemoryPool::findMemoryType(VkPhysicalDevice physDev,
                                          uint32_t typeFilter,
                                          VkMemoryPropertyFlags required,
                                          VkMemoryPropertyFlags preferred) {
  const VkPhysicalDeviceMemoryProperties memProps = getCachedPhysicalDeviceMemoryProperties(physDev);

  uint32_t bestIdx = UINT32_MAX;
  // First pass: prefer compatible types that also satisfy `preferred`.
  for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
    if ((typeFilter & (1u << i)) == 0) continue;
    VkMemoryPropertyFlags flags = memProps.memoryTypes[i].propertyFlags;
    if ((flags & required) == required) {
      if (preferred == 0 || (flags & preferred) == preferred) {
        bestIdx = i;
        break;
      }
      if (bestIdx == UINT32_MAX) bestIdx = i;
    }
  }
  return bestIdx;
}

uint32_t VulkanMemoryPool::findDeviceMemoryType(VkPhysicalDevice physDev,
                                                uint32_t typeFilter,
                                                bool uma) {
  if (uma) {
    // UMA: device memory is the host's memory; the host-visible coherent
    // device-local type is the device's own memory and is mapped directly.
    return findMemoryType(
        physDev, typeFilter, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  }

  // Discrete: the cudaMalloc analog is the device's main VRAM heap. A
  // HOST_VISIBLE|DEVICE_LOCAL type is the PCIe BAR window, a separate small
  // heap without Resizable BAR, so the largest device-local heap wins, and
  // within it a type the host cannot map is preferred.
  const VkPhysicalDeviceMemoryProperties memProps = getCachedPhysicalDeviceMemoryProperties(physDev);
  uint32_t bestIdx = UINT32_MAX;
  VkDeviceSize bestHeapSize = 0;
  bool bestHostVisible = false;
  for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
    if ((typeFilter & (1u << i)) == 0) continue;
    const VkMemoryPropertyFlags flags = memProps.memoryTypes[i].propertyFlags;
    if ((flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0) continue;
    const VkDeviceSize heapSize =
        memProps.memoryHeaps[memProps.memoryTypes[i].heapIndex].size;
    const bool hostVisible = (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
    const bool better =
        bestIdx == UINT32_MAX || heapSize > bestHeapSize ||
        (heapSize == bestHeapSize && bestHostVisible && !hostVisible);
    if (better) {
      bestIdx = i;
      bestHeapSize = heapSize;
      bestHostVisible = hostVisible;
    }
  }
  return bestIdx;
}

// Transfer commands and sub-word storage emulation both operate on whole
// 32-bit words, so every pool VkBuffer spans its logical size rounded up.
static VkDeviceSize storageWordPaddedSize(VkDeviceSize logicalSize) {
  if (logicalSize > std::numeric_limits<VkDeviceSize>::max() - 3u) return 0;
  return (logicalSize + 3u) & ~VkDeviceSize(3u);
}

static VkDeviceSize checkedBufferExtent(VulkanDeviceContext* context, VkDeviceSize logicalSize) {
  const VkDeviceSize extent = storageWordPaddedSize(logicalSize);
  if (extent == 0 || (context->caps().maxBufferSize != 0 && extent > context->caps().maxBufferSize)) {
    reportAllocationFailure("VulkanMemoryPool: buffer extent cannot be represented on device=" +
        std::to_string(context->deviceId()) + " requested=" + std::to_string(logicalSize) +
        " maxBufferSize=" + std::to_string(context->caps().maxBufferSize));
    return 0;
  }
  return extent;
}

VkDeviceSize VulkanMemoryPool::defaultAlignment(VkPhysicalDevice physDev) {
  // Buffer binding additionally enforces VkMemoryRequirements::alignment.
  // bufferImageGranularity applies to mixed image/buffer aliasing; this pool
  // contains buffers only and must not impose that unrelated spacing.
  return getCachedMinStorageBufferOffsetAlignment(physDev);
}

void VulkanMemoryPool::diagPlacement(int deviceId, VkDeviceSize bytes,
                                     const char* memoryType,
                                     uint32_t memTypeIdx, uint32_t heapIndex) {
  DSP_DIAG(MEMORY,
    "VulkanMemoryPool: alloc device=%d bytes=%llu memoryType=%s typeIndex=%u heap=%u",
    deviceId, (unsigned long long)bytes, memoryType, memTypeIdx, heapIndex);
}

// ── DeviceState access ─────────────────────────────────────────────────────
// NOTE: caller must hold devicesMtx before calling this.

VulkanMemoryPool::DeviceState* VulkanMemoryPool::ensureDeviceState(int deviceId) {
  if (deviceId < 0) return nullptr;
  size_t idx = static_cast<size_t>(deviceId);
  if (idx >= deviceStates_.size()) deviceStates_.resize(idx + 1);
  if (!deviceStates_[idx]) deviceStates_[idx] = std::make_unique<DeviceState>();
  return deviceStates_[idx].get();
}

// ── makeBlock ──────────────────────────────────────────────────────────────

std::unique_ptr<VulkanMemoryPool::Block> VulkanMemoryPool::makeBlock(
    int deviceId, VkDevice logDev, VkPhysicalDevice phys,
    uint32_t memTypeIdx, VkDeviceSize blockSize, bool& outOfMemory)
{
  outOfMemory = false;
  // Driver-reported memory availability is a hard constraint. It is checked
  // on the heap this memory type draws from; the device-wide sum is used
  // only when the driver reports no per-heap budget.
  const uint64_t freeVk = heapAvailableBytes(deviceId, phys, memTypeIdx);
  if (freeVk < static_cast<uint64_t>(blockSize)) {
    outOfMemory = true;
    reportOutOfMemory("makeBlock", deviceId, phys, memTypeIdx, blockSize,
                      "heap budget below block size");
    return nullptr;
  }

  auto* context = VulkanDeviceContext::getContext(deviceId);
  const bool externalShareable =
      context != nullptr && context->hasExternalDeviceSharing() &&
      !context->caps().externalMemoryDedicatedOnly;

  VkExportMemoryAllocateInfo exportInfo = {};
  exportInfo.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
  exportInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

  VkMemoryAllocateInfo allocInfo = {};
  allocInfo.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  allocInfo.pNext           = externalShareable ? &exportInfo : nullptr;
  allocInfo.allocationSize  = blockSize;
  allocInfo.memoryTypeIndex = memTypeIdx;
  VkMemoryAllocateFlagsInfo addressFlags{};
  addressFlags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
  addressFlags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  if (context != nullptr && context->caps().bufferDeviceAddress) {
    addressFlags.pNext = allocInfo.pNext;
    allocInfo.pNext = &addressFlags;
  }

  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkResult res = vkAllocateMemory(logDev, &allocInfo, nullptr, &mem);
  if (res != VK_SUCCESS) {
    if (isOutOfMemoryResult(res)) {
      outOfMemory = true;
      reportOutOfMemory("makeBlock", deviceId, phys, memTypeIdx, blockSize,
                        vkResultName(res));
    } else {
      reportAllocationFailure(
          std::string("VulkanMemoryPool::makeBlock: vkAllocateMemory failed (") +
          vkResultName(res) + " " + std::to_string(static_cast<int>(res)) +
          ") device=" + std::to_string(deviceId) + " " +
          describeMemoryType(deviceId, phys, memTypeIdx) + " requested=" +
          std::to_string(static_cast<unsigned long long>(blockSize)));
    }
    return nullptr;
  }

  // Blocks are mapped only on UMA devices. A discrete GPU's host-visible
  // device-local type is the PCIe BAR window; its blocks stay unmapped and
  // every host transfer is staged.
  VkPhysicalDeviceMemoryProperties memProps;
  vkGetPhysicalDeviceMemoryProperties(phys, &memProps);
  const bool hostVisible =
      context != nullptr && context->caps().uma &&
      (memProps.memoryTypes[memTypeIdx].propertyFlags &
       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;

  auto blk = std::make_unique<Block>();
  blk->logicalDevice = logDev;
  blk->memory        = mem;
  blk->blockSize     = blockSize;
  blk->memTypeIdx    = memTypeIdx;
  blk->deviceId      = deviceId;
  blk->hostVisible   = hostVisible;
  blk->externalShareable = externalShareable;
  blk->activeAllocs  = 0;
  blk->freeList.push_back({0, blockSize});

  if (hostVisible) {
    void* mapped = nullptr;
    res = vkMapMemory(logDev, mem, 0, VK_WHOLE_SIZE, 0, &mapped);
    if (res != VK_SUCCESS) {
      reportAllocationFailure(
          std::string("VulkanMemoryPool::makeBlock: vkMapMemory failed (") +
          vkResultName(res) + ") device=" + std::to_string(deviceId) + " " +
          describeMemoryType(deviceId, phys, memTypeIdx));
      vkFreeMemory(logDev, mem, nullptr);
      return nullptr;
    }
    blk->mappedBase = mapped;
  }

  sd_printf("VulkanMemoryPool::makeBlock: new block device=%d memType=%u size=%lluMB host=%s\n",
            deviceId, memTypeIdx, (unsigned long long)(blockSize >> 20),
            hostVisible ? "yes" : "no");
  // The memory type's property flags (VkMemoryPropertyFlagBits: DEVICE_LOCAL 0x1, HOST_VISIBLE 0x2, HOST_COHERENT 0x4,
  // HOST_CACHED 0x8) and whether the block was created exportable decide how the device's compute and copy engines and
  // the host see this memory; VulkanExecutionStream::createStaging logs the same for its staging memory.
  DSP_DIAG(MEMORY,
           "VulkanMemoryPool: block device=%d memType=%u propertyFlags=0x%x exportable=%d",
           deviceId, memTypeIdx,
           static_cast<unsigned>(memProps.memoryTypes[memTypeIdx].propertyFlags),
           externalShareable ? 1 : 0);
  return blk;
}

// ── findOrCreateBlock ──────────────────────────────────────────────────────

std::pair<VulkanMemoryPool::Block*, VkDeviceSize>
VulkanMemoryPool::findOrCreateBlock(DeviceState& state, int deviceId,
                                    uint32_t memTypeIdx,
                                    VkDeviceSize size, VkDeviceSize alignment)
{
  // state.mtx must be held by the caller.
  MemTypePool& mtp = state.pools[memTypeIdx];

  // Try existing blocks first (LRU: scan from the end — most recently used).
  for (auto it = mtp.blocks.rbegin(); it != mtp.blocks.rend(); ++it) {
    Block* blk = it->get();
    if (!blk || blk->memTypeIdx != memTypeIdx) continue;
    VkDeviceSize off = blk->tryAllocate(size, alignment);
    if (off != std::numeric_limits<VkDeviceSize>::max())
      return {blk, off};
  }

  // Reclaim cached VkBuffers on this device/memory-type before allocating a new
  // VkDeviceMemory block so the recycle cache never inflates peak VRAM footprint.
  if (drainRecycledBuffersForDeviceLocked(
          deviceId, &memTypeIdx,
          [](void* blockKey, VkDeviceSize off, VkDeviceSize sz) {
            static_cast<Block*>(blockKey)->reclaim(off, sz);
          }) > 0) {
    for (auto it = mtp.blocks.rbegin(); it != mtp.blocks.rend(); ++it) {
      Block* blk = it->get();
      if (!blk || blk->memTypeIdx != memTypeIdx) continue;
      VkDeviceSize off = blk->tryAllocate(size, alignment);
      if (off != std::numeric_limits<VkDeviceSize>::max())
        return {blk, off};
    }
  }

  // No existing block fits — create a new one.
  auto* context = VulkanDeviceContext::getContext(deviceId);
  VkDevice logDev = context != nullptr ? context->device() : VK_NULL_HANDLE;
  VkPhysicalDevice phys = context != nullptr ? context->physicalDevice() : VK_NULL_HANDLE;

  if (logDev == VK_NULL_HANDLE || phys == VK_NULL_HANDLE) {
    reportAllocationFailure(
        "VulkanMemoryPool::findOrCreateBlock: no Vulkan context for id=" +
        std::to_string(deviceId));
    return {nullptr, 0};
  }

  // Grow the block if necessary to fit oversized-but-under-threshold allocs.
  VkDeviceSize newBlockSize = blockSize_;
  if (size > newBlockSize) newBlockSize = size + alignment;

  // The configured device budget (Environment::maxDeviceMemory) is applied by
  // allocate() before this local attempt, on used bytes, as CudaMemoryPool
  // applies it; block reservation itself is bounded only by the heap.
  bool outOfMemory = false;
  auto newBlk = makeBlock(deviceId, logDev, phys, memTypeIdx, newBlockSize,
                          outOfMemory);
  // Heap exhausted: give the driver back this device's unused cached blocks
  // and retry once (CudaMemoryPool trimPool-and-retry). A second failure is a
  // genuine out-of-memory, already reported by makeBlock.
  if (!newBlk && outOfMemory && releaseUnusedBlocksLocked(state) > 0) {
    newBlk = makeBlock(deviceId, logDev, phys, memTypeIdx, newBlockSize,
                       outOfMemory);
  }
  if (!newBlk) return {nullptr, 0};

  Block* rawBlk = newBlk.get();
  VkDeviceSize off = rawBlk->tryAllocate(size, alignment);
  mtp.blocks.push_back(std::move(newBlk));
  state.reservedBytes.fetch_add(
      static_cast<uint64_t>(newBlockSize), std::memory_order_relaxed);

  if (off == std::numeric_limits<VkDeviceSize>::max()) {
    // Should not happen with a fresh block sized >= size + alignment.
    reportAllocationFailure(
        "VulkanMemoryPool::findOrCreateBlock: fresh block tryAllocate failed device=" +
        std::to_string(deviceId) + " size=" +
        std::to_string(static_cast<unsigned long long>(size)));
    return {nullptr, 0};
  }
  return {rawBlk, off};
}

// ── allocateDedicated ──────────────────────────────────────────────────────

void* VulkanMemoryPool::allocateDedicated(
    int deviceId, VkDevice logDev, VkBuffer buffer, uint32_t memTypeIdx,
    VkMemoryPropertyFlags memoryPropertyFlags, VkDeviceSize logicalSize,
    VkDeviceSize reservedSize, bool hostVisible, bool externalShareable,
    bool hostAllocation, VulkanFailoverPlacement failoverPlacement) {
  const bool failover = failoverPlacement != VulkanFailoverPlacement::NONE;
  {
    std::lock_guard<std::mutex> dlk(devicesMtx_);
    if (ensureDeviceState(deviceId) == nullptr) return nullptr;
  }

  VkMemoryDedicatedAllocateInfo dedicatedInfo = {};
  dedicatedInfo.sType =
      VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
  dedicatedInfo.buffer = buffer;

  VkExportMemoryAllocateInfo exportInfo = {};
  exportInfo.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
  exportInfo.pNext = &dedicatedInfo;
  exportInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

  VkMemoryAllocateInfo allocInfo = {};
  allocInfo.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  allocInfo.pNext = externalShareable
                        ? static_cast<const void*>(&exportInfo)
                        : static_cast<const void*>(&dedicatedInfo);
  allocInfo.allocationSize  = reservedSize;
  allocInfo.memoryTypeIndex = memTypeIdx;

  auto* allocContext = VulkanDeviceContext::getContext(deviceId);
  VkMemoryAllocateFlagsInfo addressFlags{};
  addressFlags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
  addressFlags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  if (allocContext != nullptr && allocContext->caps().bufferDeviceAddress) {
    addressFlags.pNext = allocInfo.pNext;
    allocInfo.pNext = &addressFlags;
  }
  const VkPhysicalDevice allocPhys =
      allocContext != nullptr ? allocContext->physicalDevice() : VK_NULL_HANDLE;
  // Driver-reported heap availability is a hard constraint, as in makeBlock:
  // a request above it is out of memory without asking the driver, which may
  // otherwise overcommit host-backed heaps. Staging (hostAllocation) buffers
  // keep the driver's own verdict.
  auto heapCanServe = [&]() {
    return hostAllocation || allocPhys == VK_NULL_HANDLE ||
           heapAvailableBytes(deviceId, allocPhys, memTypeIdx) >=
               static_cast<uint64_t>(reservedSize);
  };
  VkDeviceMemory mem = VK_NULL_HANDLE;
  bool heapRejected = !heapCanServe();
  VkResult res = heapRejected ? VK_ERROR_OUT_OF_DEVICE_MEMORY
                              : vkAllocateMemory(logDev, &allocInfo, nullptr, &mem);
  // Heap exhausted: release this device's unused cached blocks and retry
  // once, as CudaMemoryPool trims its pool before reporting OOM (failover
  // Step 1). No pool lock is held here; trim() takes its own. A failover
  // host allocation skips it: device blocks do not free host memory.
  if (!failover && isOutOfMemoryResult(res) && trim(deviceId) > 0) {
    heapRejected = !heapCanServe();
    res = heapRejected ? VK_ERROR_OUT_OF_DEVICE_MEMORY
                       : vkAllocateMemory(logDev, &allocInfo, nullptr, &mem);
  }
  if (res != VK_SUCCESS) {
    const VkPhysicalDevice phys = allocPhys;
    if (isOutOfMemoryResult(res)) {
      reportOutOfMemory("allocateDedicated", deviceId, phys, memTypeIdx,
                        reservedSize,
                        heapRejected ? "heap budget below request" : vkResultName(res));
    } else {
      reportAllocationFailure(
          std::string("VulkanMemoryPool::allocateDedicated: vkAllocateMemory failed (") +
          vkResultName(res) + " " + std::to_string(static_cast<int>(res)) +
          ") device=" + std::to_string(deviceId) + " " +
          describeMemoryType(deviceId, phys, memTypeIdx) + " requested=" +
          std::to_string(static_cast<unsigned long long>(reservedSize)));
    }
    return nullptr;
  }

  void* mapped = nullptr;
  if (hostVisible) {
    res = vkMapMemory(logDev, mem, 0, VK_WHOLE_SIZE, 0, &mapped);
    if (res != VK_SUCCESS || mapped == nullptr) {
      reportAllocationFailure(
          std::string("VulkanMemoryPool::allocateDedicated: vkMapMemory failed device=") +
          std::to_string(deviceId) + " res=" + vkResultName(res));
      vkFreeMemory(logDev, mem, nullptr);
      return nullptr;
    }
  }

  res = vkBindBufferMemory(logDev, buffer, mem, 0);
  if (res != VK_SUCCESS) {
    reportAllocationFailure(
        std::string("VulkanMemoryPool::allocateDedicated: vkBindBufferMemory failed device=") +
        std::to_string(deviceId) + " res=" + vkResultName(res));
    if (mapped != nullptr) vkUnmapMemory(logDev, mem);
    vkFreeMemory(logDev, mem, nullptr);
    return nullptr;
  }

  void* retPtr = mapped;
  if (!hostVisible) {
    // DEVICE_LOCAL only: reserve a unique token RANGE sized to logicalSize
    // (never dereferenced) instead of a single sentinel byte, so an interior
    // pointer anywhere inside [retPtr, retPtr + logicalSize) can later be
    // resolved back to this allocation via rangeIndex_.
    retPtr = reserveTokenRange(logicalSize);
    if (retPtr == nullptr) {
      reportAllocationFailure(
          "VulkanMemoryPool::allocateDedicated: token range reservation failed device=" +
          std::to_string(deviceId) + " bytes=" +
          std::to_string(static_cast<unsigned long long>(logicalSize)));
      vkFreeMemory(logDev, mem, nullptr);
      return nullptr;
    }
  }

  {
    std::lock_guard<std::mutex> dlk(devicesMtx_);
    auto* statePtr = ensureDeviceState(deviceId);
    std::lock_guard<std::mutex> slk(statePtr->mtx);
    statePtr->dedicatedMemMap[retPtr] = mem;
    // Failover host memory is not this device's memory: it is never charged
    // to the device's tracked/reserved bytes (CUDA keeps pinned/managed
    // fallback out of its pool stats the same way).
    if (!failover) {
      statePtr->trackedBytes.fetch_add(
          static_cast<uint64_t>(reservedSize), std::memory_order_relaxed);
      statePtr->reservedBytes.fetch_add(
          static_cast<uint64_t>(reservedSize), std::memory_order_relaxed);
    }
    statePtr->totalAcquired.fetch_add(1, std::memory_order_relaxed);
  }

  VulkanAllocRecord rec;
  rec.deviceId      = deviceId;
  rec.memTypeIdx    = memTypeIdx;
  rec.memoryPropertyFlags = memoryPropertyFlags;
  rec.dedicated     = true;
  rec.hostVisible   = hostVisible;
  rec.mappedPtr     = mapped;
  rec.blockKey      = nullptr;
  rec.offsetInBlock = 0;
  rec.buffer        = buffer;
  rec.bufferUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  if (allocContext != nullptr && allocContext->caps().bufferDeviceAddress) {
    rec.bufferUsage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    rec.allocationFlags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  }
  rec.logicalDevice = logDev;
  rec.logicalSize   = logicalSize;
  rec.bufferSize    = storageWordPaddedSize(logicalSize);
  rec.reservedSize  = reservedSize;
  rec.backingMemory = mem;
  rec.backingSize = reservedSize;
  rec.externalShareable = externalShareable;
  rec.hostAllocation = hostAllocation;
  rec.failoverPlacement = failoverPlacement;
  rec.generation = nextGeneration_.fetch_add(1, std::memory_order_relaxed);

  {
    std::lock_guard<std::mutex> rlk(registryMtx_);
    // allocate()/allocateHostVisible() quarantine this placement if it
    // overlaps a tombstone (allocation identity invariant 1).
    registryInsertLocked(this, registry_, rangeIndex_, retPtr, rec);
  }

  if (!failover) {
    VulkanDeviceManager::getInstance().trackAllocation(
        deviceId, static_cast<size_t>(reservedSize));
  }
  return retPtr;
}

// ── allocate (main entry point) ────────────────────────────────────────────
//
// CudaMemoryPool::allocate's shape: optional proactive soft-limit route, the
// per-process device budget route, the local attempt on the device's own
// memory (with Step 1 trim-and-retry in place), then allocateFailover() when
// that attempt ran out of memory.

template <typename Place>
void* VulkanMemoryPool::placeAvoidingTombstones(Place&& place, int deviceId,
                                                VkDeviceSize bytes,
                                                const char* entryPoint) {
  // Allocation identity invariant 1 (see the header): a placement that
  // overlaps a tombstone is quarantined and the request placed again. Each
  // quarantined placement keeps its range allocated, so every retry lands
  // elsewhere; the bound only stops a heap whose every reachable range
  // overlaps tombstones their owners never release.
  constexpr int kMaxPlacements = 1024;
  for (int attempt = 0; attempt < kMaxPlacements; ++attempt) {
    void* ptr = place();
    if (ptr == nullptr || !quarantineIfOverlapsTombstone(ptr)) return ptr;
  }
  g_vulkanPoolTls.lastAllocationError =
      std::string(entryPoint) + ": TOMBSTONE_COLLISION device=" + std::to_string(deviceId) +
      " requested=" + std::to_string(static_cast<unsigned long long>(bytes)) + ": " +
      std::to_string(kMaxPlacements) +
      " consecutive placements overlapped allocations invalidated by vulkanSuspend whose "
      "owners have not released them (" + std::to_string(invalidatedAllocationCount()) +
      " outstanding); release them (free/releaseInvalidated) before allocating";
  g_vulkanPoolTls.lastAllocationOutOfMemory = false;
  return nullptr;
}

void* VulkanMemoryPool::allocate(int deviceId, VkDeviceSize bytes, VkDeviceSize alignment) {
  // Consume the caller's declared charge so no nested allocation inherits it, and
  // hold it for every placement attempt of this call.
  struct ActiveChargeScope {
    LongType saved;
    explicit ActiveChargeScope(LongType charge) : saved(g_vulkanPoolTls.activeCappedCharge) {
      g_vulkanPoolTls.activeCappedCharge = charge;
    }
    ~ActiveChargeScope() { g_vulkanPoolTls.activeCappedCharge = saved; }
  } activeChargeScope(tl_cappedAllocationCharge);
  tl_cappedAllocationCharge = -1;
  return placeAvoidingTombstones(
      [&]() { return allocatePlacement(deviceId, bytes, alignment); }, deviceId, bytes,
      "VulkanMemoryPool::allocate");
}

void* VulkanMemoryPool::allocateHostVisible(int deviceId, VkDeviceSize bytes) {
  return placeAvoidingTombstones(
      [&]() { return allocateHostVisiblePlacement(deviceId, bytes); }, deviceId, bytes,
      "VulkanMemoryPool::allocateHostVisible");
}

void* VulkanMemoryPool::allocatePlacement(int deviceId, VkDeviceSize bytes,
                                          VkDeviceSize alignment) {
  g_vulkanPoolTls.lastAllocationError.clear();
  g_vulkanPoolTls.lastAllocationOutOfMemory = false;
  const VkDeviceSize requestBytes = bytes == 0 ? 1 : bytes;
  // What a proactive route (soft limit, budget) recorded when its failover
  // found no placement; the local attempt's outcome is reported after it.
  std::string routedReport;
  auto appendRouted = [&routedReport](const std::string& text) {
    if (text.empty()) return;
    if (!routedReport.empty()) routedReport += "; ";
    routedReport += text;
  };

  // ─── Proactive soft-limit check ─────────────────────────────────────────
  // When enabled and the device's main heap is at/above the threshold, route
  // to the failover policy BEFORE the local attempt, skipping the same-device
  // retry (its success would keep filling the pressured device). If failover
  // finds no placement, fall through to the local attempt.
  const int softLimit = softLimitPercent_.load(std::memory_order_relaxed);
  if (softLimit > 0 && VulkanDeviceManager::getInstance().deviceCount() > 1) {
    uint64_t freeBytes = 0;
    uint64_t totalBytes = 0;
    if (mainDeviceHeapMemory(deviceId, freeBytes, totalBytes) && totalBytes > 0) {
      const double usagePercent =
          100.0 * (1.0 - static_cast<double>(freeBytes) / static_cast<double>(totalBytes));
      if (usagePercent >= static_cast<double>(softLimit)) {
        if (sd::Environment::getInstance().isVerbose()) {
          sd_printf("VulkanMemoryPool::allocate: Proactive failover — device %d at %.1f%% usage "
                    "(soft limit %d%%), routing %llu bytes through the failover policy\n",
                    deviceId, usagePercent, softLimit, (unsigned long long)bytes);
        }
        char trigger[192];
        std::snprintf(trigger, sizeof(trigger),
                      "VulkanMemoryPool::allocate: SOFT_LIMIT_REACHED device=%d "
                      "usage=%.1f%% softLimit=%d%% requested=%llu",
                      deviceId, usagePercent, softLimit, (unsigned long long)requestBytes);
        g_vulkanPoolTls.lastAllocationError = trigger;
        void* routed = allocateFailover(deviceId, bytes, alignment,
                                        /*skipSameDeviceRetry=*/true,
                                        /*allowHostFallback=*/false);
        if (routed != nullptr || g_vulkanPoolTls.failoverHardLimitExceeded) return routed;
        appendRouted(g_vulkanPoolTls.lastAllocationError);
        if (sd::Environment::getInstance().isVerbose()) {
          sd_printf("VulkanMemoryPool::allocate: Proactive failover found no alternative, "
                    "attempting local allocation on device %d\n", deviceId);
        }
      }
    }
  }

  // ─── Per-device cap (MemoryCounter device limit) ────────────────────────
  // Checked BEFORE the soft per-process budget (matching CudaMemoryPool): the
  // configured per-device cap is a hard cap against the bytes the caller will
  // charge to MemoryCounter. A request that would push this device's charged
  // buffers past it goes through the failover policy (other devices, then host
  // memory); when nothing can take it the request fails as out of memory instead
  // of falling through to local device memory.
  const LongType cappedCharge = g_vulkanPoolTls.activeCappedCharge;
  if (cappedCharge > 0 &&
      !sd::memory::MemoryCounter::getInstance().validateDevice(deviceId, cappedCharge)) {
    auto& counter = sd::memory::MemoryCounter::getInstance();
    const long long capBytes = static_cast<long long>(counter.deviceLimit(deviceId));
    const long long chargedBytes = static_cast<long long>(counter.allocatedDevice(deviceId));
    DSP_DIAG(MEMORY, "DEVICE_CAP_EXCEEDED: dev=%d charged=%lld + charge=%lld > cap=%lld — failover",
             deviceId, chargedBytes, static_cast<long long>(cappedCharge), capBytes);
    g_vulkanPoolTls.lastAllocationError =
        "VulkanMemoryPool::allocate: DEVICE_CAP_EXCEEDED device=" + std::to_string(deviceId) +
        " charged=" + std::to_string(chargedBytes) + " requested=" +
        std::to_string(static_cast<long long>(cappedCharge)) + " cap=" +
        std::to_string(capBytes);
    void* routed = allocateFailover(deviceId, bytes, alignment,
                                    /*skipSameDeviceRetry=*/true);
    if (routed == nullptr) {
      if (!routedReport.empty()) g_vulkanPoolTls.lastAllocationError = routedReport + "; " + g_vulkanPoolTls.lastAllocationError;
      g_vulkanPoolTls.lastAllocationOutOfMemory = true;
    }
    return routed;
  }

  // ─── Per-process device budget (Environment::maxDeviceMemory) ───────────
  // CudaMemoryPool's contract: when a bound is set (>0) and serving the
  // request locally would push this device's pool-used bytes past it, route
  // to the failover policy (skipping the same-device retry) instead of growing
  // device usage. Pool-used is this process's own accounting, so co-tenants
  // on the device do not distort it. If failover finds no placement the
  // request falls through to a local attempt rather than hard-failing; the
  // only hard limits are failover Step 3's host and pinned-host limits.
  const int64_t deviceBudget = sd::Environment::getInstance().maxDeviceMemory();
  if (deviceBudget > 0) {
    uint64_t poolUsed = 0;
    uint64_t poolReserved = 0;
    getMemoryPoolStats(deviceId, poolUsed, poolReserved);
    if (poolUsed + static_cast<uint64_t>(requestBytes) >
        static_cast<uint64_t>(deviceBudget)) {
      DSP_DIAG(MEMORY,
               "DEVICE_BUDGET_EXCEEDED: dev=%d poolUsed=%llu + req=%llu > budget=%lld — failover to host/peer",
               deviceId, (unsigned long long)poolUsed, (unsigned long long)requestBytes,
               (long long)deviceBudget);
      g_vulkanPoolTls.lastAllocationError =
          "VulkanMemoryPool::allocate: DEVICE_BUDGET_EXCEEDED device=" +
          std::to_string(deviceId) + " poolUsed=" +
          std::to_string(static_cast<unsigned long long>(poolUsed)) + " requested=" +
          std::to_string(static_cast<unsigned long long>(requestBytes)) + " budget=" +
          std::to_string(static_cast<long long>(deviceBudget));
      void* routed = allocateFailover(deviceId, bytes, alignment,
                                      /*skipSameDeviceRetry=*/true);
      // Step 3's host/pinned limits are hard (CUDA throws): no local attempt.
      if (routed != nullptr || g_vulkanPoolTls.failoverHardLimitExceeded) return routed;
      appendRouted(g_vulkanPoolTls.lastAllocationError);
      DSP_DIAG(MEMORY, "DEVICE_BUDGET_EXCEEDED: failover found no home — attempting local (device %d)",
               deviceId);
    }
  }

  bool outOfMemory = false;
  void* ptr = allocateOnDevice(deviceId, bytes, alignment, outOfMemory);
  if (ptr != nullptr) {
    // A proactive route that found no placement ends on the device's own
    // memory: report that placement after the route's findings.
    if (!routedReport.empty()) {
      g_vulkanPoolTls.lastAllocationError =
          routedReport + "; VulkanMemoryPool::allocate: CHOSEN kind=device-local requestedDevice=" +
          std::to_string(deviceId) + " actualDeviceId=" + std::to_string(deviceId) +
          " bytes=" + std::to_string(static_cast<unsigned long long>(requestBytes));
    }
    return ptr;
  }
  if (!routedReport.empty()) {
    g_vulkanPoolTls.lastAllocationError = routedReport + "; " + g_vulkanPoolTls.lastAllocationError;
  }
  if (!outOfMemory) return nullptr;
  // The device's own memory is exhausted even after Step 1's trim-and-retry.
  return allocateFailover(deviceId, bytes, alignment,
                          /*skipSameDeviceRetry=*/false);
}

void* VulkanMemoryPool::allocateOnDevice(int deviceId, VkDeviceSize bytes,
                                         VkDeviceSize alignment,
                                         bool& outOfMemory) {
  // Every return reports whether the failure was heap exhaustion.
  struct OutOfMemoryResult {
    bool& out;
    ~OutOfMemoryResult() { out = g_vulkanPoolTls.lastAllocationOutOfMemory; }
  } outOfMemoryResult{outOfMemory};
  g_vulkanPoolTls.lastAllocationError.clear();
  g_vulkanPoolTls.lastAllocationOutOfMemory = false;
  VulkanDeviceManager& mgr = VulkanDeviceManager::getInstance();
  if (!mgr.initialize()) {
    reportAllocationFailure(
        "VulkanMemoryPool::allocate: VulkanDeviceManager initialization failed");
    return nullptr;
  }

  if (deviceId < 0 || deviceId >= mgr.deviceCount()) {
    reportAllocationFailure("VulkanMemoryPool::allocate: invalid deviceId=" +
                            std::to_string(deviceId));
    return nullptr;
  }

  auto* context = VulkanDeviceContext::getContext(deviceId);
  VkPhysicalDevice phys = context != nullptr ? context->physicalDevice() : VK_NULL_HANDLE;
  VkDevice logDev = context != nullptr ? context->device() : VK_NULL_HANDLE;
  if (phys == VK_NULL_HANDLE || logDev == VK_NULL_HANDLE) {
    reportAllocationFailure(
        "VulkanMemoryPool::allocate: no Vulkan context for deviceId=" +
        std::to_string(deviceId));
    return nullptr;
  }

  const VkDeviceSize logicalSize = bytes == 0 ? 1 : bytes;
  // Transfer commands operate on four-byte units. The public logical size remains
  // exact; padding is private to the VkBuffer and is never exposed as array data.
  const VkDeviceSize bufferSize = checkedBufferExtent(context, logicalSize);
  if (bufferSize == 0) return nullptr;

  const VkBufferUsageFlags expectedUsage =
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
      VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
      VK_BUFFER_USAGE_TRANSFER_DST_BIT |
      (context->caps().bufferDeviceAddress ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u);
  const VkMemoryAllocateFlags expectedAllocFlags =
      context->caps().bufferDeviceAddress ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT : 0u;
  const bool uma = context->caps().uma;
  const VkDeviceSize candidateBucketSize =
      (!context->hasExternalDeviceSharing() && bufferSize <= kMaxRecycledBufferBytes)
          ? recycleBucketSize(bufferSize)
          : 0u;
  const bool useRecycleBucket =
      candidateBucketSize > 0u &&
      candidateBucketSize < dedicatedThreshold_ &&
      checkedBufferExtent(context, candidateBucketSize) == candidateBucketSize;

  // Fast path: pop a recycled (VkBuffer, Block*, offset) from the matching size
  // bucket, avoiding vkCreateBuffer + vkGetBufferMemoryRequirements +
  // findOrCreateBlock + vkBindBufferMemory.
  if (useRecycleBucket) {
    std::lock_guard<std::mutex> dlk(devicesMtx_);
    auto* statePtr = ensureDeviceState(deviceId);
    if (statePtr != nullptr) {
      DeviceState& state = *statePtr;
      auto& global = recycledBufferCache();
      auto devIt = global.byDevice.find(deviceId);
      if (devIt != global.byDevice.end()) {
        DeviceRecycledBufferCache& devCache = devIt->second;
        auto bIt = devCache.buckets.find(candidateBucketSize);
        if (bIt != devCache.buckets.end() && !bIt->second.empty()) {
          auto& vec = bIt->second;
          for (size_t idx = vec.size(); idx-- > 0;) {
            const RecycledVkBufferEntry& cand = vec[idx];
            if (cand.logicalDevice != logDev ||
                cand.bufferUsage != expectedUsage ||
                cand.allocationFlags != expectedAllocFlags ||
                cand.uma != uma ||
                cand.createdBufferSize < bufferSize ||
                cand.blockKey == nullptr ||
                (alignment != 0 && (cand.offsetInBlock % alignment) != 0)) {
              continue;
            }
            Block* blk = static_cast<Block*>(cand.blockKey);
            if (cand.hostVisible && blk->mappedBase == nullptr) continue;

            void* ptr = nullptr;
            if (cand.hostVisible) {
              ptr = static_cast<uint8_t*>(blk->mappedBase) + cand.offsetInBlock;
            } else {
              ptr = reserveTokenRange(logicalSize);
              if (ptr == nullptr) break;
            }

            RecycledVkBufferEntry entry = cand;
            vec.erase(vec.begin() + static_cast<ptrdiff_t>(idx));
            if (vec.empty()) devCache.buckets.erase(bIt);
            if (devCache.totalCount > 0) --devCache.totalCount;
            devCache.totalReservedBytes = devCache.totalReservedBytes >= entry.reservedSize
                                              ? devCache.totalReservedBytes - entry.reservedSize
                                              : 0u;
            if (devCache.buckets.empty()) global.byDevice.erase(devIt);

            VulkanAllocRecord record;
            record.deviceId = deviceId;
            record.memTypeIdx = entry.memTypeIdx;
            record.memoryPropertyFlags = entry.memoryPropertyFlags;
            record.dedicated = false;
            record.hostVisible = entry.hostVisible;
            record.mappedPtr = entry.hostVisible ? ptr : nullptr;
            record.blockKey = entry.blockKey;
            record.offsetInBlock = entry.offsetInBlock;
            record.buffer = entry.buffer;
            record.bufferUsage = entry.bufferUsage;
            record.allocationFlags = entry.allocationFlags;
            record.logicalDevice = logDev;
            record.logicalSize = logicalSize;
            record.bufferSize = storageWordPaddedSize(logicalSize);
            record.reservedSize = entry.reservedSize;
            record.backingMemory = blk->memory;
            record.backingSize = blk->blockSize;
            record.externalShareable = blk->externalShareable;
            record.generation = nextGeneration_.fetch_add(1, std::memory_order_relaxed);

            {
              std::lock_guard<std::mutex> rlk(registryMtx_);
              registryInsertLocked(this, registry_, rangeIndex_, ptr, record);
            }

            state.trackedBytes.fetch_add(
                static_cast<uint64_t>(entry.reservedSize), std::memory_order_relaxed);
            state.totalAcquired.fetch_add(1, std::memory_order_relaxed);
            state.totalReused.fetch_add(1, std::memory_order_relaxed);
            mgr.trackAllocation(deviceId, static_cast<size_t>(entry.reservedSize));
            return ptr;
          }
        }
      }
    }
  }

  VkExternalMemoryBufferCreateInfo externalBufferInfo = {};
  externalBufferInfo.sType =
      VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
  externalBufferInfo.handleTypes =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

  VkBufferCreateInfo bufferInfo = {};
  bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.pNext = context->hasExternalDeviceSharing()
                         ? &externalBufferInfo
                         : nullptr;
  bufferInfo.size = useRecycleBucket ? candidateBucketSize : bufferSize;
  bufferInfo.usage = expectedUsage;
  bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  VkBuffer buffer = VK_NULL_HANDLE;
  VkResult result = vkCreateBuffer(logDev, &bufferInfo, nullptr, &buffer);
  if (result != VK_SUCCESS) {
    // An out-of-memory result here is the same heap exhaustion the failover
    // policy handles for vkAllocateMemory (e.g. a request no heap can hold).
    const bool bufferOutOfMemory = isOutOfMemoryResult(result);
    reportAllocationFailure(
        std::string("VulkanMemoryPool::allocate: vkCreateBuffer failed") +
        (bufferOutOfMemory ? " (out of memory)" : "") + " device=" +
        std::to_string(deviceId) + " bytes=" +
        std::to_string(static_cast<unsigned long long>(logicalSize)) + " res=" +
        vkResultName(result));
    g_vulkanPoolTls.lastAllocationOutOfMemory = bufferOutOfMemory;
    return nullptr;
  }

  VkMemoryRequirements requirements = {};
  vkGetBufferMemoryRequirements(logDev, buffer, &requirements);
  if (requirements.size == 0 || requirements.memoryTypeBits == 0) {
    reportAllocationFailure(
        "VulkanMemoryPool::allocate: invalid buffer memory requirements device=" +
        std::to_string(deviceId));
    vkDestroyBuffer(logDev, buffer, nullptr);
    return nullptr;
  }

  if (alignment == 0) alignment = defaultAlignment(phys);
  alignment = std::max(alignment, requirements.alignment);
  if (alignment == 0) alignment = 1;
  const VkDeviceSize reservedSize = requirements.size;

  const bool isDedicated =
      reservedSize >= dedicatedThreshold_ ||
      (context->hasExternalDeviceSharing() &&
       context->caps().externalMemoryDedicatedOnly);

  const VkPhysicalDeviceMemoryProperties memoryProperties =
      getCachedPhysicalDeviceMemoryProperties(phys);

  // Placement is chosen from this device's own memory model (caps().uma):
  // UMA maps its host-visible device-local memory; a discrete GPU gets plain
  // VRAM from its main heap (cudaMalloc) and is never host-mapped, so every
  // host transfer goes through the stream's staging buffers.
  const VkMemoryPropertyFlags hostPreference =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  const uint32_t memTypeIdx =
      findDeviceMemoryType(phys, requirements.memoryTypeBits, uma);
  if (memTypeIdx == UINT32_MAX) {
    reportAllocationFailure(
        "VulkanMemoryPool::allocate: no compatible DEVICE_LOCAL memory type device=" +
        std::to_string(deviceId) + " memoryTypeBits=" +
        std::to_string(requirements.memoryTypeBits));
    vkDestroyBuffer(logDev, buffer, nullptr);
    return nullptr;
  }

  const VkMemoryPropertyFlags selectedFlags =
      memoryProperties.memoryTypes[memTypeIdx].propertyFlags;
  const uint32_t heapIndex = memoryProperties.memoryTypes[memTypeIdx].heapIndex;
  const bool hostVisible =
      uma && (selectedFlags & hostPreference) == hostPreference;
  const char* memoryTypeName =
      hostVisible ? "DEVICE_LOCAL|HOST_VISIBLE|COHERENT" : "DEVICE_LOCAL";

  if (isDedicated) {
    void* ptr = allocateDedicated(
        deviceId, logDev, buffer, memTypeIdx, selectedFlags, logicalSize,
        reservedSize, hostVisible, context->hasExternalDeviceSharing(), false);
    if (ptr == nullptr) {
      vkDestroyBuffer(logDev, buffer, nullptr);
      return nullptr;
    }
    diagPlacement(deviceId, logicalSize, memoryTypeName, memTypeIdx, heapIndex);
    return ptr;
  }

  std::lock_guard<std::mutex> dlk(devicesMtx_);
  auto* statePtr = ensureDeviceState(deviceId);
  if (statePtr == nullptr) {
    vkDestroyBuffer(logDev, buffer, nullptr);
    return nullptr;
  }
  DeviceState& state = *statePtr;
  std::lock_guard<std::mutex> slk(state.mtx);

  auto [block, offset] = findOrCreateBlock(
      state, deviceId, memTypeIdx, reservedSize, alignment);
  if (block == nullptr) {
    // findOrCreateBlock/makeBlock recorded the specific cause (out of memory
    // with heap figures, or Vulkan error).
    if (g_vulkanPoolTls.lastAllocationError.empty()) {
      reportAllocationFailure(
          "VulkanMemoryPool::allocate: DEVICE_LOCAL block allocation failed device=" +
          std::to_string(deviceId) + " " +
          describeMemoryType(deviceId, phys, memTypeIdx) + " requested=" +
          std::to_string(static_cast<unsigned long long>(reservedSize)));
    }
    vkDestroyBuffer(logDev, buffer, nullptr);
    return nullptr;
  }

  result = vkBindBufferMemory(logDev, buffer, block->memory, offset);
  if (result != VK_SUCCESS) {
    reportAllocationFailure(
        "VulkanMemoryPool::allocate: vkBindBufferMemory failed device=" +
        std::to_string(deviceId) + " offset=" +
        std::to_string(static_cast<unsigned long long>(offset)) + " res=" +
        vkResultName(result));
    block->reclaim(offset, reservedSize);
    vkDestroyBuffer(logDev, buffer, nullptr);
    return nullptr;
  }

  void* blockKey = static_cast<void*>(block);
  const bool reusedExistingBlock =
      state.blockIds.find(blockKey) != state.blockIds.end();
  if (!reusedExistingBlock) {
    state.blockIds[blockKey] = state.nextBlockId++;
  }

  void* ptr = nullptr;
  if (hostVisible && block->mappedBase != nullptr) {
    ptr = static_cast<uint8_t*>(block->mappedBase) + offset;
  } else {
    // DEVICE_LOCAL only: reserve a unique token RANGE sized to logicalSize
    // (never dereferenced) so an interior pointer within it can be resolved
    // back to this suballocation via rangeIndex_.
    ptr = reserveTokenRange(logicalSize);
    if (ptr == nullptr) {
      reportAllocationFailure(
          "VulkanMemoryPool::allocate: token range reservation failed device=" +
          std::to_string(deviceId) + " bytes=" +
          std::to_string(static_cast<unsigned long long>(logicalSize)));
      block->reclaim(offset, reservedSize);
      vkDestroyBuffer(logDev, buffer, nullptr);
      return nullptr;
    }
  }

  VulkanAllocRecord record;
  record.deviceId = deviceId;
  record.memTypeIdx = memTypeIdx;
  record.memoryPropertyFlags = selectedFlags;
  record.dedicated = false;
  record.hostVisible = hostVisible;
  record.mappedPtr = hostVisible ? ptr : nullptr;
  record.blockKey = blockKey;
  record.offsetInBlock = offset;
  record.buffer = buffer;
  record.bufferUsage = bufferInfo.usage;
  record.allocationFlags = context->caps().bufferDeviceAddress ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT : 0;
  record.logicalDevice = logDev;
  record.logicalSize = logicalSize;
  record.bufferSize = storageWordPaddedSize(logicalSize);
  record.reservedSize = reservedSize;
  record.backingMemory = block->memory;
  record.backingSize = block->blockSize;
  record.externalShareable = block->externalShareable;
  record.generation = nextGeneration_.fetch_add(1, std::memory_order_relaxed);

  if (useRecycleBucket && !block->externalShareable) {
    auto& global = recycledBufferCache();
    global.createdSizeByBuffer[buffer] = candidateBucketSize;
    global.umaByBuffer[buffer] = uma;
  }

  {
    std::lock_guard<std::mutex> rlk(registryMtx_);
    // See allocateDedicated(): invariant 1 is enforced by the public entries.
    registryInsertLocked(this, registry_, rangeIndex_, ptr, record);
  }

  state.trackedBytes.fetch_add(
      static_cast<uint64_t>(reservedSize), std::memory_order_relaxed);
  state.totalAcquired.fetch_add(1, std::memory_order_relaxed);
  if (reusedExistingBlock) {
    state.totalReused.fetch_add(1, std::memory_order_relaxed);
  }
  mgr.trackAllocation(deviceId, static_cast<size_t>(reservedSize));

  diagPlacement(deviceId, logicalSize, memoryTypeName, memTypeIdx, heapIndex);
  return ptr;
}

void* VulkanMemoryPool::allocateHostVisiblePlacement(int deviceId, VkDeviceSize bytes) {
  g_vulkanPoolTls.lastAllocationError.clear();
  VulkanDeviceManager& manager = VulkanDeviceManager::getInstance();
  if (!manager.initialize() || deviceId < 0 ||
      deviceId >= manager.deviceCount() || bytes == 0) {
    return nullptr;
  }

  auto* context = VulkanDeviceContext::getContext(deviceId);
  const VkPhysicalDevice physicalDevice =
      context != nullptr ? context->physicalDevice() : VK_NULL_HANDLE;
  const VkDevice logicalDevice =
      context != nullptr ? context->device() : VK_NULL_HANDLE;
  if (physicalDevice == VK_NULL_HANDLE || logicalDevice == VK_NULL_HANDLE) {
    return nullptr;
  }

  VkBufferCreateInfo bufferInfo = {};
  bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  // Padded to four bytes as allocate() pads: a storage descriptor of a byte-typed array spans whole 32-bit words
  // (VulkanSegmentRecorder), which must lie inside the VkBuffer. The logical size stays exact. checkedBufferExtent
  // performs the same word-padding as the unchecked (bytes + 3) expression, plus the device maxBufferSize guard
  // and allocation-failure reporting that every other call site in this file already relies on.
  bufferInfo.size = checkedBufferExtent(context, bytes);
  if (bufferInfo.size == 0) return nullptr;
  bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  if (context->caps().bufferDeviceAddress) bufferInfo.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  VkBuffer buffer = VK_NULL_HANDLE;
  VkResult result =
      vkCreateBuffer(logicalDevice, &bufferInfo, nullptr, &buffer);
  if (result != VK_SUCCESS) {
    reportAllocationFailure(
        "VulkanMemoryPool::allocateHostVisible: vkCreateBuffer failed device=" +
        std::to_string(deviceId) + " bytes=" +
        std::to_string(static_cast<unsigned long long>(bytes)) + " res=" +
        vkResultName(result));
    return nullptr;
  }

  VkMemoryRequirements requirements = {};
  vkGetBufferMemoryRequirements(logicalDevice, buffer, &requirements);
  const VkMemoryPropertyFlags required =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  const uint32_t memoryType = findMemoryType(
      physicalDevice, requirements.memoryTypeBits, required,
      VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
  if (memoryType == UINT32_MAX) {
    reportAllocationFailure(
        "VulkanMemoryPool::allocateHostVisible: no HOST_VISIBLE|HOST_COHERENT "
        "memory type for device=" +
        std::to_string(deviceId));
    vkDestroyBuffer(logicalDevice, buffer, nullptr);
    return nullptr;
  }

  VkPhysicalDeviceMemoryProperties properties = {};
  vkGetPhysicalDeviceMemoryProperties(physicalDevice, &properties);
  const VkMemoryPropertyFlags selectedFlags =
      properties.memoryTypes[memoryType].propertyFlags;
  void* ptr = allocateDedicated(
      deviceId, logicalDevice, buffer, memoryType, selectedFlags, bytes,
      requirements.size, true, false, true);
  if (ptr == nullptr) {
    vkDestroyBuffer(logicalDevice, buffer, nullptr);
    return nullptr;
  }

  diagPlacement(deviceId, bytes, "HOST_VISIBLE|HOST_COHERENT", memoryType,
                properties.memoryTypes[memoryType].heapIndex);
  return ptr;
}

// ── Out-of-memory failover (CudaMemoryPool::allocateFailover port) ─────────
//
// The device-selection policy — reason naming, candidate admission (10%
// margin + failover floor), exclusions, ordering, the memory-pressure event
// and the host-memory limit check, plus their diagnostics — is the shared
// backend-neutral memory/DeviceFailoverPolicy.h that CudaMemoryPool uses.
// Only the probes and allocation primitives below are Vulkan-specific.

uint32_t VulkanMemoryPool::findHostResidentMemoryType(VkPhysicalDevice physDev,
                                                      uint32_t typeFilter) {
  VkPhysicalDeviceMemoryProperties memProps = {};
  vkGetPhysicalDeviceMemoryProperties(physDev, &memProps);
  const VkMemoryPropertyFlags required =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  uint32_t fallback = UINT32_MAX;
  for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
    if ((typeFilter & (1u << i)) == 0) continue;
    const VkMemoryPropertyFlags flags = memProps.memoryTypes[i].propertyFlags;
    if ((flags & required) != required) continue;
    // A host-visible DEVICE_LOCAL type is the device's own memory (the BAR
    // window on a discrete GPU, the only heap on UMA): not a host fallback.
    if ((flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) continue;
    if ((flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0) return i;
    if (fallback == UINT32_MAX) fallback = i;
  }
  return fallback;
}

bool VulkanMemoryPool::mainDeviceHeapMemory(int deviceId, uint64_t& freeBytes,
                                            uint64_t& totalBytes) const {
  freeBytes = 0;
  totalBytes = 0;
  VulkanDeviceManager& mgr = VulkanDeviceManager::getInstance();
  if (!mgr.initialize() || deviceId < 0 || deviceId >= mgr.deviceCount()) {
    return false;
  }
  auto* context = VulkanDeviceContext::getContext(deviceId);
  const VkPhysicalDevice phys =
      context != nullptr ? context->physicalDevice() : VK_NULL_HANDLE;
  if (phys == VK_NULL_HANDLE) return false;
  const uint32_t memTypeIdx =
      findDeviceMemoryType(phys, ~0u, context->caps().uma);
  const uint32_t heapIndex = memoryTypeHeap(phys, memTypeIdx);
  if (memTypeIdx == UINT32_MAX || heapIndex == UINT32_MAX) return false;

  VkPhysicalDeviceMemoryProperties props = {};
  vkGetPhysicalDeviceMemoryProperties(phys, &props);
  uint64_t heapSize = 0;
  uint64_t budget = 0;
  uint64_t usage = 0;
  if (mgr.getHeapBudget(deviceId, heapIndex, heapSize, budget, usage)) {
    freeBytes = budget > usage ? budget - usage : 0u;
  } else {
    freeBytes = mgr.getFreeMemory(deviceId);
  }
  totalBytes = heapSize != 0 ? heapSize
                             : static_cast<uint64_t>(props.memoryHeaps[heapIndex].size);
  return true;
}

void* VulkanMemoryPool::allocateHostResident(int deviceId, VkDeviceSize bytes,
                                             VulkanFailoverPlacement placement) {
  auto* context = VulkanDeviceContext::getContext(deviceId);
  const VkPhysicalDevice phys =
      context != nullptr ? context->physicalDevice() : VK_NULL_HANDLE;
  const VkDevice logDev = context != nullptr ? context->device() : VK_NULL_HANDLE;
  if (phys == VK_NULL_HANDLE || logDev == VK_NULL_HANDLE) {
    reportAllocationFailure(
        "VulkanMemoryPool::allocateHostResident: no Vulkan context for deviceId=" +
        std::to_string(deviceId));
    return nullptr;
  }

  const VkDeviceSize logicalSize = bytes == 0 ? 1 : bytes;
  // Host fallback memory is never exported, so the buffer carries no
  // external-memory info (which could also exclude host memory types).
  VkBufferCreateInfo bufferInfo = {};
  bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.size = checkedBufferExtent(context, logicalSize);
  if (bufferInfo.size == 0) return nullptr;
  bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  if (context->caps().bufferDeviceAddress) bufferInfo.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  VkBuffer buffer = VK_NULL_HANDLE;
  VkResult result = vkCreateBuffer(logDev, &bufferInfo, nullptr, &buffer);
  if (result != VK_SUCCESS) {
    reportAllocationFailure(
        "VulkanMemoryPool::allocateHostResident: vkCreateBuffer failed device=" +
        std::to_string(deviceId) + " bytes=" +
        std::to_string(static_cast<unsigned long long>(logicalSize)) + " res=" +
        vkResultName(result));
    return nullptr;
  }

  VkMemoryRequirements requirements = {};
  vkGetBufferMemoryRequirements(logDev, buffer, &requirements);
  const uint32_t memTypeIdx =
      findHostResidentMemoryType(phys, requirements.memoryTypeBits);
  if (memTypeIdx == UINT32_MAX) {
    // UMA devices (all memory device-local) have no separate host tier: their
    // device memory already is host memory.
    reportAllocationFailure(
        "VulkanMemoryPool::allocateHostResident: no host-resident "
        "(HOST_VISIBLE|HOST_COHERENT, not DEVICE_LOCAL) memory type device=" +
        std::to_string(deviceId) + " memoryTypeBits=" +
        std::to_string(requirements.memoryTypeBits));
    vkDestroyBuffer(logDev, buffer, nullptr);
    return nullptr;
  }

  VkPhysicalDeviceMemoryProperties props = {};
  vkGetPhysicalDeviceMemoryProperties(phys, &props);
  const VkMemoryPropertyFlags selectedFlags =
      props.memoryTypes[memTypeIdx].propertyFlags;
  // Mapped like a UMA allocation and owned by deviceId (hostAllocation=false):
  // consumers bind, copy and fill it as deviceId's memory.
  void* ptr = allocateDedicated(deviceId, logDev, buffer, memTypeIdx,
                                selectedFlags, logicalSize, requirements.size,
                                /*hostVisible=*/true,
                                /*externalShareable=*/false,
                                /*hostAllocation=*/false, placement);
  if (ptr == nullptr) {
    vkDestroyBuffer(logDev, buffer, nullptr);
    return nullptr;
  }
  diagPlacement(deviceId, logicalSize,
                placement == VulkanFailoverPlacement::PINNED_HOST
                    ? "FAILOVER_PINNED_HOST|HOST_VISIBLE|HOST_COHERENT"
                    : "FAILOVER_HOST_RESIDENT|HOST_VISIBLE|HOST_COHERENT",
                memTypeIdx, props.memoryTypes[memTypeIdx].heapIndex);
  return ptr;
}

void* VulkanMemoryPool::allocateFailover(int deviceId, VkDeviceSize bytes,
                                         VkDeviceSize alignment,
                                         bool skipSameDeviceRetry,
                                         bool allowHostFallback) {
  // A host-resident dedicated allocation starts at offset 0 of its own
  // memory object, which satisfies every buffer alignment.
  (void)alignment;
  static const char* const kWho = "VulkanMemoryPool::allocateFailover";
  const VkDeviceSize logicalSize = bytes == 0 ? 1 : bytes;
  const size_t size = static_cast<size_t>(logicalSize);
  const char* failoverReason = sd::memory::failoverReasonName(skipSameDeviceRetry);
  // The device-memory failure that triggered failover (empty on the
  // proactive soft-limit route).
  const std::string primaryFailure = g_vulkanPoolTls.lastAllocationError;
  std::vector<std::string> notes;
  auto composeError = [&](const std::string& outcome) {
    std::string text = primaryFailure;
    for (const auto& note : notes) {
      if (!text.empty()) text += "; ";
      text += note;
    }
    if (!text.empty()) text += "; ";
    return text + outcome;
  };
  auto fail = [&](const std::string& outcome) -> void* {
    g_vulkanPoolTls.lastAllocationError = composeError(outcome);
    g_vulkanPoolTls.lastAllocationOutOfMemory = true;
    sd_debug("%s: %s\n", kWho, g_vulkanPoolTls.lastAllocationError.c_str());
    return nullptr;
  };

  g_vulkanPoolTls.failoverHardLimitExceeded = false;
  sd::memory::logFailoverBegin(kWho, failoverReason, deviceId, size,
                               skipSameDeviceRetry, nullptr);

  VulkanDeviceManager& mgr = VulkanDeviceManager::getInstance();
  if (!mgr.initialize() || deviceId < 0 || deviceId >= mgr.deviceCount()) {
    return fail(std::string(kWho) + ": invalid deviceId=" + std::to_string(deviceId));
  }

  uint64_t currentFreeMem = 0;
  uint64_t currentTotalMem = 0;
  mainDeviceHeapMemory(deviceId, currentFreeMem, currentTotalMem);
  if (DSP_DIAG_ENABLED(MEMORY)) {
    uint64_t poolUsed = 0;
    uint64_t poolReserved = 0;
    getMemoryPoolStats(deviceId, poolUsed, poolReserved);
    const size_t mcHost =
        sd::memory::MemoryCounter::getInstance().allocatedGroup(sd::memory::MemoryType::HOST);
    sd_printf("%s: MEMORY DIAGNOSTIC on device %d:\n"
              "  main heap: free=%llu MB, total=%llu MB\n"
              "  Pool: used=%llu MB, reserved=%llu MB\n"
              "  MemoryCounter: hostGroup=%zu MB\n"
              "  Pinned host fallback: %llu MB\n"
              "  Requested: %zu bytes (%.2f MB)\n",
              kWho, deviceId,
              (unsigned long long)(currentFreeMem >> 20),
              (unsigned long long)(currentTotalMem >> 20),
              (unsigned long long)(poolUsed >> 20),
              (unsigned long long)(poolReserved >> 20), mcHost / (1024 * 1024),
              (unsigned long long)(pinnedHostBytesUsed_.load() >> 20), size,
              size / (1024.0 * 1024.0));
  }

  // Step 1: trim this device's pool and retry on the SAME device. The local
  // attempt (allocateOnDevice) already did exactly that before failing:
  // findOrCreateBlock releases this device's unused cached blocks and retries
  // makeBlock, allocateDedicated trim()s and retries vkAllocateMemory.
  // Skipped on the proactive soft-limit route (skipSameDeviceRetry), which
  // reaches here before any local attempt.
  if (!skipSameDeviceRetry) {
    DSP_DIAG(MEMORY,
             "ALLOCATE_FAILOVER_STEP1: device=%d same-device trim-and-retry exhausted by the local attempt",
             deviceId);
  }

  // Step 2: every OTHER device with room. Non-peer devices are never blocked.
  // Vulkan has no peer binding: a buffer on another device cannot be bound by
  // this device's pipelines (cross-device reads are transfer copies, ADR-0111),
  // so every candidate is non-peer and — like CUDA's non-peer branch, whose
  // managed allocation is host-resident for the requesting device — the
  // allocation becomes host memory mapped for THIS device.
  const int deviceCount = mgr.deviceCount();
  std::vector<sd::memory::FailoverCandidate> candidates =
      sd::memory::collectFailoverCandidates(
          deviceCount, deviceCount, deviceId, size,
          [this](int d) { return isDeviceExcludedFromFailover(d); },
          [this, size](int d, size_t& freeMem, size_t& totalMem, bool& isPeer) {
            isPeer = false;
            // Honor a configured per-device MemoryCounter cap on failover candidates
            // (matching CudaMemoryPool). Uncapped devices (deviceLimit(d) == 0) pass.
            const LongType charge = g_vulkanPoolTls.activeCappedCharge > 0 ? g_vulkanPoolTls.activeCappedCharge
                                                               : static_cast<LongType>(size);
            auto& counter = sd::memory::MemoryCounter::getInstance();
            if (counter.deviceLimit(d) > 0 && !counter.validateDevice(d, charge)) {
              sd::memory::logFailoverCandidateSkip(d, "device-cap");
              return false;
            }
            // Trim before measuring: cached unused blocks count as used.
            trim(d);
            uint64_t freeBytes = 0;
            uint64_t totalBytes = 0;
            if (!mainDeviceHeapMemory(d, freeBytes, totalBytes)) {
              sd::memory::logFailoverCandidateSkip(d, "heap-query-failed");
              return false;
            }
            freeMem = static_cast<size_t>(freeBytes);
            totalMem = static_cast<size_t>(totalBytes);
            return true;
          });
  sd::memory::sortFailoverCandidates(candidates);
  sd::memory::logFailoverCandidates(kWho, failoverReason, deviceId, deviceCount,
                                    candidates, size, "non-peer/host-resident");

  // MEMORY PRESSURE EVENT: record it and let the callback veto failover.
  const sd::memory::MemoryPressureEvent event = sd::memory::makeMemoryPressureEvent(
      deviceId, size, static_cast<size_t>(currentFreeMem), candidates);
  {
    std::lock_guard<std::mutex> lock(pressureEventMutex_);
    lastPressureEvent_ = event;
    memoryPressureDetected_.store(true);
  }
  {
    std::lock_guard<std::mutex> lock(callbackMutex_);
    if (memoryPressureCallback_ && !memoryPressureCallback_(event)) {
      return fail(std::string(kWho) +
                  ": memory-pressure callback rejected failover on device " +
                  std::to_string(deviceId));
    }
  }

  for (const auto& candidate : candidates) {
    sd_debug("%s: Trying device %d (%s, free: %zu MB) for %zu bytes\n", kWho,
             candidate.id, "non-peer/host-resident", candidate.freeMem / (1024 * 1024), size);
    void* ptr = allocateHostResident(deviceId, logicalSize,
                                     VulkanFailoverPlacement::HOST_RESIDENT);
    if (ptr != nullptr) {
      sd::memory::logFailoverChosenHostResident(kWho, failoverReason, "host-resident",
                                                deviceId, candidate.id, deviceId, size,
                                                candidate.freeMem);
      g_vulkanPoolTls.lastAllocationError = composeError(
          std::string(kWho) + ": CHOSEN kind=host-resident requestedDevice=" +
          std::to_string(deviceId) + " candidateDevice=" + std::to_string(candidate.id) +
          " actualDeviceId=" + std::to_string(deviceId) + " bytes=" + std::to_string(size));
      return ptr;
    }
    DSP_DIAG(MEMORY,
             "ALLOCATE_FAILOVER_CANDIDATE_FAILED: device=%d kind=host-resident message=%s bytes=%zu",
             candidate.id, g_vulkanPoolTls.lastAllocationError.c_str(), size);
    notes.push_back("host-resident (candidate device " + std::to_string(candidate.id) +
                    ") failed: " + g_vulkanPoolTls.lastAllocationError);
    // Every non-peer candidate yields the same placement (host memory for this
    // device), so the remaining candidates would fail identically.
    break;
  }

  // Step 3: last-resort host memory for the requesting device, admitted
  // against MemoryCounter's HOST group and the pinned-host limit.
  if (!allowHostFallback) {
    notes.push_back("host-fallback skipped (peer-only proactive routing)");
    return fail(std::string(kWho) + ": proactive soft-limit failover found no alternative device for " +
                std::to_string(size) + " bytes on device " + std::to_string(deviceId));
  }
  if (mgr.isUnifiedMemoryDevice(deviceId)) {
    // On an APU / unified-memory GPU (AMD Strix Halo, Apple Silicon, Intel iGPU,
    // mobile SoCs, UMA), host and device share one physical RAM pool. Failing over
    // from DEVICE_LOCAL to a separate host-visible tier cannot relieve physical RAM
    // pressure and only burns the pinned-host failover cap.
    DSP_DIAG(MEMORY,
             "ALLOCATE_FAILOVER_SKIP_HOST_APU: reason=%s currentDevice=%d requestedBytes=%zu",
             failoverReason, deviceId, size);
    notes.push_back("VulkanMemoryPool::allocateHostResident: no host-resident failover on unified-memory/APU device " +
                    std::to_string(deviceId));
    return fail(std::string(kWho) + ": all allocation attempts failed for " +
                std::to_string(size) + " bytes on device " + std::to_string(deviceId));
  }

  const uint64_t limit = pinnedHostBytesLimit_.load();
  const uint64_t currentUsage = pinnedHostBytesUsed_.load();
  size_t hostGroupUsed = 0;
  const sd::memory::HostFallbackVerdict verdict = sd::memory::checkHostFallbackLimits(
      kWho, deviceId, size, static_cast<size_t>(currentUsage),
      static_cast<size_t>(limit), &hostGroupUsed);
  if (verdict != sd::memory::HostFallbackVerdict::ALLOWED) {
    g_vulkanPoolTls.failoverHardLimitExceeded = true;
  }
  if (verdict == sd::memory::HostFallbackVerdict::HOST_LIMIT_EXCEEDED) {
    return fail(std::string(kWho) +
                ": all devices exhausted and total host memory (primary buffers + pinned "
                "fallback) would exceed the host memory limit. Set SD_MAX_PRIMARY_BYTES to "
                "increase the host limit.");
  }
  if (verdict == sd::memory::HostFallbackVerdict::PINNED_LIMIT_EXCEEDED) {
    return fail(std::string(kWho) +
                ": all devices exhausted and the pinned host memory limit is exceeded. Set "
                "SD_CUDA_PINNED_HOST_LIMIT (in MB) to increase the limit.");
  }

  // Charge before allocating so a concurrent free can never under-count.
  pinnedHostBytesUsed_.fetch_add(static_cast<uint64_t>(logicalSize));
  void* ptr = allocateHostResident(deviceId, logicalSize,
                                   VulkanFailoverPlacement::PINNED_HOST);
  if (ptr != nullptr) {
    sd::memory::logFailoverChosenPinnedHost(kWho, failoverReason, deviceId, size,
                                            static_cast<size_t>(pinnedHostBytesUsed_.load()),
                                            hostGroupUsed);
    g_vulkanPoolTls.lastAllocationError = composeError(
        std::string(kWho) + ": CHOSEN kind=pinned-host requestedDevice=" +
        std::to_string(deviceId) + " actualDeviceId=" + std::to_string(deviceId) +
        " bytes=" + std::to_string(size) + " pinnedUsed=" +
        std::to_string(static_cast<unsigned long long>(pinnedHostBytesUsed_.load() >> 20)) +
        " MB");
    return ptr;
  }
  pinnedHostBytesUsed_.fetch_sub(static_cast<uint64_t>(logicalSize));
  notes.push_back("pinned-host failed: " + g_vulkanPoolTls.lastAllocationError);

  DSP_DIAG(MEMORY,
           "ALLOCATE_FAILOVER_FAILED: reason=%s currentDevice=%d requestedBytes=%zu message=%s",
           failoverReason, deviceId, size, g_vulkanPoolTls.lastAllocationError.c_str());
  return fail(std::string(kWho) + ": all allocation attempts failed for " +
              std::to_string(size) + " bytes on device " + std::to_string(deviceId));
}

bool VulkanMemoryPool::isPinnedHostAllocation(void* ptr) const {
  std::lock_guard<std::mutex> rlk(registryMtx_);
  VulkanAllocRecord record;
  VkDeviceSize byteOffset = 0;
  return resolveRecordLocked(ptr, record, byteOffset) &&
         record.failoverPlacement == VulkanFailoverPlacement::PINNED_HOST;
}

void VulkanMemoryPool::setSoftLimitPercent(int percent) {
  if (percent < 0) percent = 0;
  if (percent > 100) percent = 100;
  softLimitPercent_.store(percent, std::memory_order_relaxed);
  if (sd::Environment::getInstance().isVerbose()) {
    sd_printf("VulkanMemoryPool: Soft limit set to %d%% (0=disabled)\n", percent);
  }
}

void VulkanMemoryPool::addExcludedFailoverDevice(int deviceId) {
  excludedFailoverDevices_.add(deviceId);
  sd_debug("VulkanMemoryPool: Device %d added to failover exclusion list\n", deviceId);
}

void VulkanMemoryPool::removeExcludedFailoverDevice(int deviceId) {
  excludedFailoverDevices_.remove(deviceId);
  sd_debug("VulkanMemoryPool: Device %d removed from failover exclusion list\n", deviceId);
}

void VulkanMemoryPool::clearExcludedFailoverDevices() {
  excludedFailoverDevices_.clear();
  sd_debug("VulkanMemoryPool: Failover exclusion list cleared\n", "");
}

bool VulkanMemoryPool::isDeviceExcludedFromFailover(int deviceId) const {
  return excludedFailoverDevices_.contains(deviceId);
}

void VulkanMemoryPool::setMemoryPressureCallback(
    sd::memory::MemoryPressureCallback callback) {
  std::lock_guard<std::mutex> lock(callbackMutex_);
  memoryPressureCallback_ = std::move(callback);
}

sd::memory::MemoryPressureEvent VulkanMemoryPool::getLastMemoryPressureEvent() const {
  std::lock_guard<std::mutex> lock(pressureEventMutex_);
  return lastPressureEvent_;
}

extern bool vulkanEagerHasOpenBatchOnThisThread();
extern void vulkanEagerFlushCurrentThreadBatches();
extern void vulkanEagerFlushBatchesReferencing(void* ptr);

// ── free ──────────────────────────────────────────────────────────────────

bool VulkanMemoryPool::free(void* ptr, uint64_t timelineValue) {
  if (!ptr) return true;
  vulkanEagerFlushBatchesReferencing(ptr);

  VulkanAllocRecord rec;
  bool found = false;
  bool consumedTombstone = false;
  {
    std::lock_guard<std::mutex> rlk(registryMtx_);
    // An allocation invalidated by suspendRelease(): its Vulkan objects are
    // already gone, only the address reservation is left to drop.
    consumedTombstone = releaseInvalidatedLocked(ptr);
    auto it = consumedTombstone ? registry_.end() : registry_.find(ptr);
    if (consumedTombstone) {
      // Reclaimed below, once registryMtx_ is released.
    } else if (it == registry_.end()) {
      // Unlike CUDA, where the driver itself rejects freeing a non-base
      // device pointer with cudaErrorInvalidValue, Vulkan has no hardware
      // equivalent: reject loudly here instead of silently doing nothing.
      VulkanAllocRecord interiorRecord;
      VkDeviceSize interiorOffset = 0;
      if (resolveRecordLocked(ptr, interiorRecord, interiorOffset) &&
          interiorOffset != 0) {
        const void* base =
            static_cast<const uint8_t*>(ptr) - interiorOffset;
        sd_printf(
            "ERROR: VulkanMemoryPool::free: refusing to free interior "
            "pointer %p (base=%p offset=%llu); free the allocation's base "
            "pointer returned by allocate()/allocateHostVisible() instead\n",
            ptr, base, (unsigned long long)interiorOffset);
      }
      return false;
    } else {
      rec   = it->second;
      found = true;
    }
  }
  if (consumedTombstone) {
    std::lock_guard<std::mutex> dlk(devicesMtx_);
    reclaimReleasedQuarantineLocked();
    return true;
  }
  if (!found) return false;

  if (deferVulkanGraphBakedFreeIfPinned(ptr, timelineValue, rec.generation)) {
    return true;
  }

  // No caller-supplied epoch: retire against actual queue completion, like
  // cudaFreeAsync. A host-signalled bookkeeping epoch is not proof that a
  // shader has stopped using this allocation.
  if (timelineValue == 0) {
    auto* stream = VulkanExecutionStream::currentOrDefault(rec.deviceId);
    return stream != nullptr && stream->retireAllocation(ptr, rec.generation);
  }

  // Enqueue on the device's retire list.
  std::lock_guard<std::mutex> dlk(devicesMtx_);
  auto* statePtr = ensureDeviceState(rec.deviceId);
  if (!statePtr) {
    // Shouldn't happen — free allocation without a state?  Reclaim immediately.
    doReclaim(ptr, true, rec.generation);
    return true;
  }
  {
    std::lock_guard<std::mutex> slk(statePtr->mtx);
    // The entry carries the identity being freed: the deferred reclaim acts
    // on exactly this allocation (allocation identity invariant 2).
    statePtr->retireList.push_back({ptr, timelineValue, rec.generation});
  }
  return true;
}

// ── sweep ──────────────────────────────────────────────────────────────────

void VulkanMemoryPool::sweep(int deviceId, uint64_t completedTimeline) {
  std::lock_guard<std::mutex> dlk(devicesMtx_);
  if (deviceId < 0 || static_cast<size_t>(deviceId) >= deviceStates_.size()) return;
  auto* statePtr = deviceStates_[static_cast<size_t>(deviceId)].get();
  if (!statePtr) return;

  std::lock_guard<std::mutex> slk(statePtr->mtx);
  auto& rl = statePtr->retireList;
  while (!rl.empty() && rl.front().timelineStamp <= completedTimeline) {
    const DeviceState::RetireEntry entry = rl.front();
    rl.pop_front();
    doReclaim(entry.ptr, true, entry.generation);
  }
}

// ── freeImmediate ──────────────────────────────────────────────────────────

void VulkanMemoryPool::freeImmediate(void* ptr) {
  if (!ptr) return;
  vulkanEagerFlushBatchesReferencing(ptr);
  if (deferVulkanGraphBakedFreeIfPinned(ptr, 0, 0)) return;
  // Hold devicesMtx_ for the duration: doReclaim() requires it,
  // and retire-list removal also needs it.
  std::lock_guard<std::mutex> dlk(devicesMtx_);
  doReclaim(ptr);
  // Also remove from any retire list (if queued before this immediate free).
  for (auto& statePtr : deviceStates_) {
    if (!statePtr) continue;
    std::lock_guard<std::mutex> slk(statePtr->mtx);
    auto& rl = statePtr->retireList;
    rl.erase(std::remove_if(rl.begin(), rl.end(),
                            [ptr](const DeviceState::RetireEntry& e){ return e.ptr == ptr; }),
             rl.end());
  }
}

bool VulkanMemoryPool::freeImmediateIfGeneration(void* ptr, uint64_t generation) {
  if (ptr == nullptr) return false;
  if (generation == 0) {
    freeImmediate(ptr);
    return true;
  }
  if (deferVulkanGraphBakedFreeIfPinned(ptr, 0, generation)) return true;
  std::lock_guard<std::mutex> dlk(devicesMtx_);
  if (!doReclaim(ptr, true, generation)) return false;
  // Drop a retire entry queued for this same identity, never another one's.
  for (auto& statePtr : deviceStates_) {
    if (!statePtr) continue;
    std::lock_guard<std::mutex> slk(statePtr->mtx);
    auto& rl = statePtr->retireList;
    rl.erase(std::remove_if(rl.begin(), rl.end(),
                            [ptr, generation](const DeviceState::RetireEntry& e) {
                              return e.ptr == ptr && e.generation == generation;
                            }),
             rl.end());
  }
  return true;
}

bool VulkanMemoryPool::recycleSpanInQueueOrder(void* ptr, uint64_t generation) {
  if (ptr == nullptr || generation == 0) return false;
  if (isVulkanGraphBakedPinned(ptr)) return false;
  // Same lock order as doReclaim(): devicesMtx_ serializes block free lists
  // (allocation holds it too), registryMtx_ the record.
  std::lock_guard<std::mutex> dlk(devicesMtx_);
  VulkanAllocRecord rec;
  Block* block = nullptr;
  {
    std::lock_guard<std::mutex> rlk(registryMtx_);
    auto it = registry_.find(ptr);
    if (it == registry_.end()) return false;
    VulkanAllocRecord& live = it->second;
    block = static_cast<Block*>(live.blockKey);
    // Only memory every access of which is queue-ordered: a device-local
    // suballocation the host never maps and no other device/API imports.
    if (live.generation != generation || live.spanRecycled || live.dedicated || block == nullptr ||
        live.hostVisible || live.hostAllocation || live.externalShareable ||
        live.failoverPlacement != VulkanFailoverPlacement::NONE || block->hostVisible ||
        block->externalShareable) {
      return false;
    }
    live.spanRecycled = true;
    rec = live;
  }
  // The span goes back now; the record keeps its block pin (activeAllocs) so
  // the block's memory outlives the VkBuffer pending command buffers bind.
  block->returnSpan(rec.offsetInBlock, rec.reservedSize);
  VulkanDeviceManager::getInstance().untrackAllocation(rec.deviceId, static_cast<size_t>(rec.reservedSize));
  if (rec.deviceId >= 0 && static_cast<size_t>(rec.deviceId) < deviceStates_.size() &&
      deviceStates_[static_cast<size_t>(rec.deviceId)]) {
    std::atomic<uint64_t>& tracked = deviceStates_[static_cast<size_t>(rec.deviceId)]->trackedBytes;
    const uint64_t bytes = static_cast<uint64_t>(rec.reservedSize);
    uint64_t current = tracked.load(std::memory_order_relaxed);
    uint64_t desired;
    do {
      desired = current >= bytes ? current - bytes : 0u;
    } while (!tracked.compare_exchange_weak(current, desired, std::memory_order_relaxed, std::memory_order_relaxed));
  }
  queueOrderedSpanReuses_.fetch_add(1, std::memory_order_relaxed);
  DSP_DIAG(MEMORY, "vulkan_pool QUEUE_ORDERED_SPAN_REUSE device=%d ptr=%p bytes=%llu generation=%llu", rec.deviceId,
           ptr, static_cast<unsigned long long>(rec.reservedSize), static_cast<unsigned long long>(generation));
  return true;
}

bool VulkanMemoryPool::freeSynchronized(void* ptr) {
  if (ptr == nullptr) return true;
  if (releaseInvalidated(ptr)) return true;

  VulkanAllocRecord record;
  if (!queryRecord(ptr, record)) return false;
  if (!VulkanExecutionStream::synchronizeDevice(record.deviceId)) return false;

  freeImmediate(ptr);
  return true;
}

// ── doReclaim (internal) ───────────────────────────────────────────────────
//
// NOTE on locking: doReclaim() must NOT acquire devicesMtx_.
// Callers from sweep() and the destructor already hold devicesMtx_.
// Callers from freeImmediate() must acquire it before calling.
// Block suallocation reclaim uses state.mtx (already held by sweep callers)
// or acquired here for freeImmediate.
// The dedicated memory map access needs devicesMtx_ to be held by the caller.
//
// Bottom line: the caller must hold devicesMtx_ before calling doReclaim().
// freeImmediate() acquires devicesMtx_ for this purpose.

bool VulkanMemoryPool::doReclaim(void* ptr, bool updateManagerAccounting,
                                 uint64_t expectedGeneration) {
  // devicesMtx_ must be held by caller.

  VulkanAllocRecord rec;
  bool consumedTombstone = false;
  {
    std::lock_guard<std::mutex> rlk(registryMtx_);
    if (expectedGeneration != 0) {
      // Allocation identity invariant 2: act on exactly this identity.
      const int tombstone = releaseInvalidatedIfGenerationLocked(ptr, expectedGeneration);
      if (tombstone < 0) return false;  // another identity's tombstone (counted)
      consumedTombstone = tombstone > 0;
      if (!consumedTombstone) {
        auto live = registry_.find(ptr);
        if (live == registry_.end() || live->second.generation != expectedGeneration) {
          // Already released, or the address belongs to a later allocation.
          staleGenerationFrees_.fetch_add(1, std::memory_order_relaxed);
          return false;
        }
      }
    } else {
      consumedTombstone = releaseInvalidatedLocked(ptr);  // see free()
    }
  }
  if (consumedTombstone) {
    // A consumed tombstone may have cleared quarantined placements.
    reclaimReleasedQuarantineLocked();
    return true;
  }
  {
    std::lock_guard<std::mutex> rlk(registryMtx_);
    auto it = registry_.find(ptr);
    if (it != registry_.end() && expectedGeneration != 0 &&
        it->second.generation != expectedGeneration) {
      staleGenerationFrees_.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    if (it == registry_.end()) {
      // Same loud-rejection contract as free(): doReclaim() is also reached
      // directly from freeImmediate(), bypassing free()'s own check.
      VulkanAllocRecord interiorRecord;
      VkDeviceSize interiorOffset = 0;
      if (resolveRecordLocked(ptr, interiorRecord, interiorOffset) &&
          interiorOffset != 0) {
        const void* base =
            static_cast<const uint8_t*>(ptr) - interiorOffset;
        sd_printf(
            "ERROR: VulkanMemoryPool::doReclaim: refusing to free interior "
            "pointer %p (base=%p offset=%llu); free the allocation's base "
            "pointer returned by allocate()/allocateHostVisible() instead\n",
            ptr, base, (unsigned long long)interiorOffset);
      }
      return false;
    }
    rec = it->second;
    registryEraseLocked(registry_, rangeIndex_, it);
    generationBandEpochs_[generationBand(rec.generation)].fetch_add(1, std::memory_order_release);
  }

  // Attempt to recycle eligible suballocated VkBuffer + bound block span before
  // destroying it (eliminates vkDestroyBuffer/vkCreateBuffer/vkBindBufferMemory
  // churn on dynamic-T inference tensors and per-op SHAPE_TABLE buffers).
  bool recycledVkBuffer = false;
  if (rec.buffer != VK_NULL_HANDLE && rec.logicalDevice != VK_NULL_HANDLE) {
    auto& global = recycledBufferCache();
    auto sizeIt = global.createdSizeByBuffer.find(rec.buffer);
    if (updateManagerAccounting && sizeIt != global.createdSizeByBuffer.end() &&
        !rec.dedicated && !rec.externalShareable && !rec.hostAllocation &&
        rec.failoverPlacement == VulkanFailoverPlacement::NONE && !rec.spanRecycled &&
        rec.blockKey != nullptr && rec.deviceId >= 0 &&
        static_cast<size_t>(rec.deviceId) < deviceStates_.size() &&
        deviceStates_[static_cast<size_t>(rec.deviceId)] != nullptr &&
        sizeIt->second <= kMaxRecycledBufferBytes) {
      DeviceRecycledBufferCache& devCache = global.byDevice[rec.deviceId];
      auto& vec = devCache.buckets[sizeIt->second];
      if (vec.size() < kMaxRecycledPerBucket &&
          devCache.totalCount < kMaxRecycledCountPerDevice &&
          devCache.totalReservedBytes + rec.reservedSize <= kMaxRecycledTotalBytesPerDevice) {
        RecycledVkBufferEntry entry;
        entry.buffer = rec.buffer;
        entry.logicalDevice = rec.logicalDevice;
        entry.deviceId = rec.deviceId;
        entry.memTypeIdx = rec.memTypeIdx;
        entry.memoryPropertyFlags = rec.memoryPropertyFlags;
        entry.bufferUsage = rec.bufferUsage;
        entry.allocationFlags = rec.allocationFlags;
        entry.hostVisible = rec.hostVisible;
        auto umaIt = global.umaByBuffer.find(rec.buffer);
        entry.uma = umaIt != global.umaByBuffer.end() ? umaIt->second : false;
        entry.blockKey = rec.blockKey;
        entry.offsetInBlock = rec.offsetInBlock;
        entry.reservedSize = rec.reservedSize;
        entry.createdBufferSize = sizeIt->second;
        vec.push_back(entry);
        ++devCache.totalCount;
        devCache.totalReservedBytes += rec.reservedSize;
        recycledVkBuffer = true;
      }
    }
    if (!recycledVkBuffer) {
      if (sizeIt != global.createdSizeByBuffer.end()) global.createdSizeByBuffer.erase(sizeIt);
      global.umaByBuffer.erase(rec.buffer);
      vkDestroyBuffer(rec.logicalDevice, rec.buffer, nullptr);
    }
  }

  // Failover host allocations were never charged to the device (see
  // allocateDedicated); PINNED_HOST releases its pinned-host bytes instead
  // (CudaMemoryPool::freePinnedHost's pinnedHostBytesUsed_ decrement).
  const bool failoverAllocation =
      rec.failoverPlacement != VulkanFailoverPlacement::NONE;
  if (rec.failoverPlacement == VulkanFailoverPlacement::PINNED_HOST) {
    const uint64_t bytes = static_cast<uint64_t>(rec.logicalSize);
    uint64_t current = pinnedHostBytesUsed_.load(std::memory_order_relaxed);
    uint64_t desired;
    do {
      desired = current >= bytes ? current - bytes : 0u;
    } while (!pinnedHostBytesUsed_.compare_exchange_weak(
        current, desired, std::memory_order_relaxed, std::memory_order_relaxed));
  }

  // A span recycled in queue order already returned its bytes to the manager
  // and device accounting (recycleSpanInQueueOrder).
  if (updateManagerAccounting && !failoverAllocation && !rec.spanRecycled) {
    VulkanDeviceManager::getInstance().untrackAllocation(
        rec.deviceId, static_cast<size_t>(rec.reservedSize));
  }

  DeviceState* owningState = nullptr;
  if (rec.deviceId >= 0 &&
      static_cast<size_t>(rec.deviceId) < deviceStates_.size()) {
    owningState = deviceStates_[static_cast<size_t>(rec.deviceId)].get();
  }
  auto subtractAtomic = [](std::atomic<uint64_t>& counter, uint64_t bytes) {
    uint64_t current = counter.load(std::memory_order_relaxed);
    uint64_t desired;
    do {
      desired = current >= bytes ? current - bytes : 0u;
    } while (!counter.compare_exchange_weak(
        current, desired, std::memory_order_relaxed, std::memory_order_relaxed));
  };
  if (owningState != nullptr && !failoverAllocation && !rec.spanRecycled) {
    subtractAtomic(owningState->trackedBytes,
                   static_cast<uint64_t>(rec.reservedSize));
    if (rec.dedicated) {
      subtractAtomic(owningState->reservedBytes,
                     static_cast<uint64_t>(rec.reservedSize));
    }
  }

  if (rec.dedicated) {
    // Recover the VkDeviceMemory from the per-device dedicated map.
    // (devicesMtx_ is held by caller — DeviceState can be accessed directly.)
    VkDeviceMemory dedMem = VK_NULL_HANDLE;
    if (rec.deviceId >= 0 && static_cast<size_t>(rec.deviceId) < deviceStates_.size()
        && deviceStates_[static_cast<size_t>(rec.deviceId)]) {
      // state.mtx is NOT held here; we only access dedicatedMemMap which is
      // protected by devicesMtx_ (the caller's lock).
      auto& dedMap = deviceStates_[static_cast<size_t>(rec.deviceId)]->dedicatedMemMap;
      auto it2 = dedMap.find(ptr);
      if (it2 != dedMap.end()) {
        dedMem = it2->second;
        dedMap.erase(it2);
      }
    }
    if (dedMem != VK_NULL_HANDLE && rec.logicalDevice != VK_NULL_HANDLE) {
      if (rec.hostVisible) vkUnmapMemory(rec.logicalDevice, dedMem);
      vkFreeMemory(rec.logicalDevice, dedMem, nullptr);
    }
    // Release the token range if device-local.
    if (!rec.hostVisible) {
      releaseTokenRange(ptr, rec.logicalSize);
    }
    return true;
  }

  // Suballocated: return span to the block.
  // The Block lives inside a DeviceState which is accessed under devicesMtx_
  // (held by caller).  The state.mtx is NOT needed here because the block
  // pointer is stable and devicesMtx_ provides the serialization.
  // A span recycled in queue order is already back on the free list (and may
  // belong to a later allocation): only this record's block pin remains.
  Block* blk = static_cast<Block*>(rec.blockKey);
  if (blk && !recycledVkBuffer) {
    if (rec.spanRecycled) {
      if (blk->activeAllocs > 0) --blk->activeAllocs;
    } else {
      blk->reclaim(rec.offsetInBlock, rec.reservedSize);
    }
  }

  // Release the token range for device-local suballocations.
  if (!rec.hostVisible) {
    releaseTokenRange(ptr, rec.logicalSize);
  }
  return true;
}

// ── resolveRecord / queryRecord ────────────────────────────────────────────

bool VulkanMemoryPool::resolveRecordLocked(const void* ptr, VulkanAllocRecord& record,
                                           VkDeviceSize& byteOffset) const {
  if (ptr == nullptr) return false;
  // O(1) exact base-pointer fast path: 99.9% of pool lookups (replay bindings,
  // staging/enqueueCopy transfers, queryRecord) pass the allocation base token.
  // Skip the O(log N) std::map red-black tree walk when the hash table hits.
  auto exactIt = registry_.find(const_cast<void*>(ptr));
  if (exactIt != registry_.end()) {
    record = exactIt->second;
    byteOffset = 0;
    return true;
  }
  const auto target = reinterpret_cast<uintptr_t>(ptr);
  // Same std::map + upper_bound() + decrement + bounds-check pattern
  // CudaMemoryPool uses to resolve an interior device pointer to its owning
  // allocation; here it closes the gap Vulkan's opaque tokens otherwise leave
  // open for view/interior pointers.
  auto it = rangeIndex_.upper_bound(target);
  if (it == rangeIndex_.begin()) return false;
  --it;
  const uintptr_t base = it->first;
  const VkDeviceSize size = it->second;
  const uintptr_t offset = target - base;
  if (offset >= size) return false;  // past the end of this allocation
  auto recIt = registry_.find(reinterpret_cast<void*>(base));
  if (recIt == registry_.end()) return false;
  record = recIt->second;
  byteOffset = static_cast<VkDeviceSize>(offset);
  return true;
}

bool VulkanMemoryPool::resolveRecord(void* ptr, VulkanAllocRecord& record,
                                     VkDeviceSize& byteOffset) const {
  if (ptr != nullptr) {
    const uint64_t curEpoch = g_resolveCacheEpoch.load(std::memory_order_relaxed);
    const auto& set = g_resolveCache[resolveCacheSetIndex(ptr)];
    for (size_t way = 0; way < kResolveCacheWays; ++way) {
      const auto& slot = set.ways[way];
      const uint64_t s1 = slot.seq.load(std::memory_order_acquire);
      if ((s1 & 1ULL) == 0ULL && s1 != 0ULL &&
          slot.ptr.load(std::memory_order_relaxed) == ptr &&
          slot.pool.load(std::memory_order_relaxed) == this &&
          slot.epoch.load(std::memory_order_relaxed) == curEpoch) {
        uint64_t buf[kAllocRecordWords];
        for (size_t w = 0; w < kAllocRecordWords; ++w) {
          buf[w] = slot.words[w].load(std::memory_order_relaxed);
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (slot.seq.load(std::memory_order_relaxed) == s1 &&
            g_resolveCacheEpoch.load(std::memory_order_relaxed) == curEpoch) {
          std::memcpy(&record, buf, sizeof(VulkanAllocRecord));
          byteOffset = 0;
          return true;
        }
        break;
      }
    }
  }
  std::lock_guard<std::mutex> rlk(registryMtx_);
  const bool found = resolveRecordLocked(ptr, record, byteOffset);
  if (found && byteOffset == 0 && ptr != nullptr) {
    resolveCachePublishLocked(this, ptr, record);
  }
  return found;
}

bool VulkanMemoryPool::queryRecord(void* ptr, VulkanAllocRecord& record) const {
  VkDeviceSize byteOffset = 0;
  return resolveRecord(ptr, record, byteOffset);
}

bool VulkanMemoryPool::isHostAddressable(const void* ptr) const {
  if (g_nonHostMappedAllocCount.load(std::memory_order_acquire) == 0) return true;
  std::lock_guard<std::mutex> rlk(registryMtx_);
  VulkanAllocRecord record;
  VkDeviceSize byteOffset = 0;
  // Memory the pool does not know is assumed host-addressable (unchanged
  // existing semantic); a resolved allocation is addressable only if it has
  // a host mapping, regardless of whether ptr is its base or an interior
  // pointer into it.
  if (!resolveRecordLocked(ptr, record, byteOffset)) return true;
  return record.mappedPtr != nullptr;
}

// ── checked synchronous transfers ─────────────────────────────────────────

bool VulkanMemoryPool::createStagingBuffer(int deviceId, VkDeviceSize bytes,
                                           VkBufferUsageFlags usage,
                                           StagingBuffer& staging) {
  if (bytes == 0) return false;

  auto* context = VulkanDeviceContext::getContext(deviceId);
  if (context == nullptr || context->device() == VK_NULL_HANDLE ||
      context->physicalDevice() == VK_NULL_HANDLE) {
    sd_printf("VulkanMemoryPool::createStagingBuffer: no context for device=%d\n",
              deviceId);
    return false;
  }

  staging.device = context->device();

  VkBufferCreateInfo bufferInfo = {};
  bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.size = bytes;
  bufferInfo.usage = usage;
  bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  VkResult result =
      vkCreateBuffer(staging.device, &bufferInfo, nullptr, &staging.buffer);
  if (result != VK_SUCCESS) {
    sd_printf("VulkanMemoryPool::createStagingBuffer: vkCreateBuffer failed "
              "device=%d res=%d\n", deviceId, static_cast<int>(result));
    destroyStagingBuffer(staging);
    return false;
  }

  VkMemoryRequirements requirements = {};
  vkGetBufferMemoryRequirements(staging.device, staging.buffer, &requirements);
  uint32_t memoryType = findMemoryType(
      context->physicalDevice(), requirements.memoryTypeBits,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  if (memoryType == UINT32_MAX) {
    sd_printf("VulkanMemoryPool::createStagingBuffer: no compatible "
              "HOST_VISIBLE|COHERENT memory type device=%d\n", deviceId);
    destroyStagingBuffer(staging);
    return false;
  }

  VkMemoryAllocateInfo allocationInfo = {};
  allocationInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  allocationInfo.allocationSize = requirements.size;
  allocationInfo.memoryTypeIndex = memoryType;
  result =
      vkAllocateMemory(staging.device, &allocationInfo, nullptr, &staging.memory);
  if (result != VK_SUCCESS) {
    sd_printf("VulkanMemoryPool::createStagingBuffer: vkAllocateMemory failed "
              "device=%d res=%d\n", deviceId, static_cast<int>(result));
    destroyStagingBuffer(staging);
    return false;
  }

  result = vkBindBufferMemory(staging.device, staging.buffer, staging.memory, 0);
  if (result != VK_SUCCESS) {
    sd_printf("VulkanMemoryPool::createStagingBuffer: vkBindBufferMemory failed "
              "device=%d res=%d\n", deviceId, static_cast<int>(result));
    destroyStagingBuffer(staging);
    return false;
  }

  result = vkMapMemory(staging.device, staging.memory, 0, bytes, 0,
                       &staging.mapped);
  if (result != VK_SUCCESS || staging.mapped == nullptr) {
    sd_printf("VulkanMemoryPool::createStagingBuffer: vkMapMemory failed "
              "device=%d res=%d\n", deviceId, static_cast<int>(result));
    destroyStagingBuffer(staging);
    return false;
  }

  return true;
}

void VulkanMemoryPool::destroyStagingBuffer(StagingBuffer& staging) {
  if (staging.device != VK_NULL_HANDLE && staging.mapped != nullptr &&
      staging.memory != VK_NULL_HANDLE) {
    vkUnmapMemory(staging.device, staging.memory);
  }
  staging.mapped = nullptr;

  if (staging.device != VK_NULL_HANDLE &&
      staging.buffer != VK_NULL_HANDLE) {
    vkDestroyBuffer(staging.device, staging.buffer, nullptr);
  }
  staging.buffer = VK_NULL_HANDLE;

  if (staging.device != VK_NULL_HANDLE &&
      staging.memory != VK_NULL_HANDLE) {
    vkFreeMemory(staging.device, staging.memory, nullptr);
  }
  staging.memory = VK_NULL_HANDLE;
  staging.device = VK_NULL_HANDLE;
}

bool VulkanMemoryPool::waitForDevice(int deviceId) {
  auto* context = VulkanDeviceContext::getContext(deviceId);
  if (context == nullptr || context->device() == VK_NULL_HANDLE) {
    sd_printf("VulkanMemoryPool::waitForDevice: no context for device=%d\n",
              deviceId);
    return false;
  }

  VkResult result = context->waitComputeIdle();
  if (result != VK_SUCCESS) {
    sd_printf("VulkanMemoryPool::waitForDevice: compute-queue wait failed "
              "device=%d res=%d\n", deviceId, static_cast<int>(result));
    if (result == VK_ERROR_DEVICE_LOST) context->markLost();
    return false;
  }
  return true;
}

bool VulkanMemoryPool::submitCopy(int deviceId, VkBuffer src, VkBuffer dst,
                                  VkDeviceSize bytes) {
  if (src == VK_NULL_HANDLE || dst == VK_NULL_HANDLE || bytes == 0) return false;
  if (!waitForDevice(deviceId)) return false;

  auto* context = VulkanDeviceContext::getContext(deviceId);
  VkDevice device = context != nullptr ? context->device() : VK_NULL_HANDLE;
  VkCommandPool commandPool =
      context != nullptr ? context->getThreadCommandPool() : VK_NULL_HANDLE;
  if (device == VK_NULL_HANDLE || commandPool == VK_NULL_HANDLE) {
    sd_printf("VulkanMemoryPool::submitCopy: Vulkan objects unavailable "
              "device=%d\n", deviceId);
    return false;
  }

  VkCommandBufferAllocateInfo allocationInfo = {};
  allocationInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  allocationInfo.commandPool = commandPool;
  allocationInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  allocationInfo.commandBufferCount = 1;

  VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
  VkResult result =
      vkAllocateCommandBuffers(device, &allocationInfo, &commandBuffer);
  if (result != VK_SUCCESS) {
    sd_printf("VulkanMemoryPool::submitCopy: vkAllocateCommandBuffers failed "
              "device=%d res=%d\n", deviceId, static_cast<int>(result));
    return false;
  }

  VkCommandBufferBeginInfo beginInfo = {};
  beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  result = vkBeginCommandBuffer(commandBuffer, &beginInfo);
  if (result == VK_SUCCESS) {
    VkBufferCopy region = {};
    region.size = bytes;
    vkCmdCopyBuffer(commandBuffer, src, dst, 1, &region);
    result = vkEndCommandBuffer(commandBuffer);
  }

  if (result == VK_SUCCESS) {
    VkSubmitInfo submitInfo = {};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &commandBuffer;

    result = context->submitCompute(1, &submitInfo, VK_NULL_HANDLE);
    if (result == VK_SUCCESS) result = context->waitComputeIdle();
  }

  vkFreeCommandBuffers(device, commandPool, 1, &commandBuffer);
  if (result != VK_SUCCESS) {
    sd_printf("VulkanMemoryPool::submitCopy: command submission failed "
              "device=%d res=%d\n", deviceId, static_cast<int>(result));
    if (result == VK_ERROR_DEVICE_LOST && context != nullptr) context->markLost();
    return false;
  }
  return true;
}

bool VulkanMemoryPool::submitFill(int deviceId, VkBuffer dst,
                                  VkDeviceSize bytes, uint32_t pattern) {
  if (dst == VK_NULL_HANDLE || bytes == 0 || (bytes & 3u) != 0) return false;
  if (!waitForDevice(deviceId)) return false;

  auto* context = VulkanDeviceContext::getContext(deviceId);
  VkDevice device = context != nullptr ? context->device() : VK_NULL_HANDLE;
  VkCommandPool commandPool =
      context != nullptr ? context->getThreadCommandPool() : VK_NULL_HANDLE;
  if (device == VK_NULL_HANDLE || commandPool == VK_NULL_HANDLE) {
    sd_printf("VulkanMemoryPool::submitFill: Vulkan objects unavailable "
              "device=%d\n", deviceId);
    return false;
  }

  VkCommandBufferAllocateInfo allocationInfo = {};
  allocationInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  allocationInfo.commandPool = commandPool;
  allocationInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  allocationInfo.commandBufferCount = 1;

  VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
  VkResult result =
      vkAllocateCommandBuffers(device, &allocationInfo, &commandBuffer);
  if (result != VK_SUCCESS) {
    sd_printf("VulkanMemoryPool::submitFill: vkAllocateCommandBuffers failed "
              "device=%d res=%d\n", deviceId, static_cast<int>(result));
    return false;
  }

  VkCommandBufferBeginInfo beginInfo = {};
  beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  result = vkBeginCommandBuffer(commandBuffer, &beginInfo);
  if (result == VK_SUCCESS) {
    vkCmdFillBuffer(commandBuffer, dst, 0, bytes, pattern);
    result = vkEndCommandBuffer(commandBuffer);
  }

  if (result == VK_SUCCESS) {
    VkSubmitInfo submitInfo = {};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &commandBuffer;

    result = context->submitCompute(1, &submitInfo, VK_NULL_HANDLE);
    if (result == VK_SUCCESS) result = context->waitComputeIdle();
  }

  vkFreeCommandBuffers(device, commandPool, 1, &commandBuffer);
  if (result != VK_SUCCESS) {
    sd_printf("VulkanMemoryPool::submitFill: command submission failed "
              "device=%d res=%d\n", deviceId, static_cast<int>(result));
    if (result == VK_ERROR_DEVICE_LOST && context != nullptr) context->markLost();
    return false;
  }
  return true;
}

bool VulkanMemoryPool::copyHostToDeviceAsync(
    void* dstDevice, const void* srcHost, VkDeviceSize bytes,
    VulkanExecutionStream* stream, VkDeviceSize dstOffset,
    VkDeviceSize srcOffset) {
  if (bytes == 0) return true;
  if (dstDevice == nullptr || srcHost == nullptr || stream == nullptr) return false;
  VulkanAllocRecord record;
  VkDeviceSize dstInterior = 0;
  // dstDevice may itself be an interior pointer; bound-check dstOffset against
  // the space remaining after dstDevice's own offset into its allocation, and
  // let enqueueCopy fold both offsets into the actual VkBufferCopy region.
  const bool resolved =
      vulkanTryLookupPreResolvedCopyRecord(*this, dstDevice, record, dstInterior) ||
      resolveRecord(dstDevice, record, dstInterior);
  if (!resolved ||
      dstOffset > record.logicalSize - dstInterior ||
      bytes > (record.logicalSize - dstInterior) - dstOffset ||
      stream->deviceId() != record.deviceId) {
    return false;
  }
  PreResolvedCopyRecordsState saved{};
  vulkanSaveAndSetPreResolvedCopyRecords(&saved, registryClearEpoch(),
                                         dstDevice, &record, dstInterior,
                                         nullptr, nullptr, 0);
  struct RestoreGuard {
    const PreResolvedCopyRecordsState& s;
    ~RestoreGuard() { vulkanRestorePreResolvedCopyRecords(&s); }
  } restoreGuard{saved};
  return stream->enqueueCopy(dstDevice, srcHost, bytes, 1, dstOffset, srcOffset);
}

bool VulkanMemoryPool::copyDeviceToHostAsync(
    void* dstHost, void* srcDevice, VkDeviceSize bytes,
    VulkanExecutionStream* stream, VkDeviceSize dstOffset,
    VkDeviceSize srcOffset) {
  if (bytes == 0) return true;
  if (dstHost == nullptr || srcDevice == nullptr || stream == nullptr) return false;
  VulkanAllocRecord record;
  VkDeviceSize srcInterior = 0;
  const bool resolved =
      vulkanTryLookupPreResolvedCopyRecord(*this, srcDevice, record, srcInterior) ||
      resolveRecord(srcDevice, record, srcInterior);
  if (!resolved ||
      srcOffset > record.logicalSize - srcInterior ||
      bytes > (record.logicalSize - srcInterior) - srcOffset ||
      stream->deviceId() != record.deviceId) {
    return false;
  }
  PreResolvedCopyRecordsState saved{};
  vulkanSaveAndSetPreResolvedCopyRecords(&saved, registryClearEpoch(),
                                         srcDevice, &record, srcInterior,
                                         nullptr, nullptr, 0);
  struct RestoreGuard {
    const PreResolvedCopyRecordsState& s;
    ~RestoreGuard() { vulkanRestorePreResolvedCopyRecords(&s); }
  } restoreGuard{saved};
  return stream->enqueueCopy(dstHost, srcDevice, bytes, 2, dstOffset, srcOffset);
}

bool VulkanMemoryPool::copyDeviceToDeviceAsync(
    void* dstDevice, void* srcDevice, VkDeviceSize bytes,
    VulkanExecutionStream* stream, VkDeviceSize dstOffset,
    VkDeviceSize srcOffset) {
  if (bytes == 0) return true;
  if (dstDevice == nullptr || srcDevice == nullptr || stream == nullptr) return false;

  VulkanAllocRecord dstRecord;
  VulkanAllocRecord srcRecord;
  VkDeviceSize dstInterior = 0;
  VkDeviceSize srcInterior = 0;
  bool dstOk = vulkanTryLookupPreResolvedCopyRecord(*this, dstDevice, dstRecord, dstInterior) ||
               resolveRecord(dstDevice, dstRecord, dstInterior);
  bool srcOk = dstOk &&
               (vulkanTryLookupPreResolvedCopyRecord(*this, srcDevice, srcRecord, srcInterior) ||
                resolveRecord(srcDevice, srcRecord, srcInterior));
  if (!dstOk || !srcOk ||
      dstOffset > dstRecord.logicalSize - dstInterior ||
      bytes > (dstRecord.logicalSize - dstInterior) - dstOffset ||
      srcOffset > srcRecord.logicalSize - srcInterior ||
      bytes > (srcRecord.logicalSize - srcInterior) - srcOffset ||
      stream->deviceId() != dstRecord.deviceId) {
    return false;
  }

  // A source this device cannot read directly (another physical device, or
  // memory not exported for opaque-FD import) is staged through host memory.
  if (srcRecord.deviceId != dstRecord.deviceId &&
      !VulkanExecutionStream::canReadDirectly(srcRecord, dstRecord.deviceId)) {
    return copyDeviceToDeviceThroughHost(dstDevice, srcDevice, bytes, stream,
                                         dstOffset, srcOffset);
  }

  PreResolvedCopyRecordsState saved{};
  vulkanSaveAndSetPreResolvedCopyRecords(&saved, registryClearEpoch(),
                                         dstDevice, &dstRecord, dstInterior,
                                         srcDevice, &srcRecord, srcInterior);
  struct RestoreGuard {
    const PreResolvedCopyRecordsState& s;
    ~RestoreGuard() { vulkanRestorePreResolvedCopyRecords(&s); }
  } restoreGuard{saved};

  // Detect "same underlying allocation" by VkBuffer identity rather than raw
  // pointer equality: dstDevice/srcDevice may be an interior pointer into the
  // same allocation as the other side without being bit-identical pointers.
  if (dstRecord.buffer == srcRecord.buffer) {
    const VkDeviceSize effectiveDstOffset = dstInterior + dstOffset;
    const VkDeviceSize effectiveSrcOffset = srcInterior + srcOffset;
    if (effectiveDstOffset == effectiveSrcOffset) return true;
    const bool overlaps =
        effectiveDstOffset < effectiveSrcOffset
            ? bytes > effectiveSrcOffset - effectiveDstOffset
            : bytes > effectiveDstOffset - effectiveSrcOffset;
    if (overlaps) {
      // vkCmdCopyBuffer forbids overlapping regions, so the range goes through
      // a temporary allocation. Both copies run in order on the stream's queue,
      // and the temporary is released once the queue has passed them.
      void* temporary = allocate(dstRecord.deviceId, bytes);
      if (temporary == nullptr) return false;
      const bool copied =
          stream->enqueueCopy(temporary, srcDevice, bytes, 3, 0, srcOffset) &&
          stream->enqueueCopy(dstDevice, temporary, bytes, 3, dstOffset, 0);
      const bool retired = stream->retireAllocation(temporary);
      return copied && retired;
    }
  }

  return stream->enqueueCopy(
      dstDevice, srcDevice, bytes, 3, dstOffset, srcOffset);
}

bool VulkanMemoryPool::copyDeviceToDeviceThroughHost(
    void* dstDevice, void* srcDevice, VkDeviceSize bytes,
    VulkanExecutionStream* stream, VkDeviceSize dstOffset,
    VkDeviceSize srcOffset) {
  if (bytes == 0) return true;
  if (dstDevice == nullptr || srcDevice == nullptr || stream == nullptr) return false;

  VulkanAllocRecord dstRecord;
  VulkanAllocRecord srcRecord;
  VkDeviceSize dstInterior = 0;
  VkDeviceSize srcInterior = 0;
  if (!resolveRecord(dstDevice, dstRecord, dstInterior) ||
      !resolveRecord(srcDevice, srcRecord, srcInterior) ||
      dstOffset > dstRecord.logicalSize - dstInterior ||
      bytes > (dstRecord.logicalSize - dstInterior) - dstOffset ||
      srcOffset > srcRecord.logicalSize - srcInterior ||
      bytes > (srcRecord.logicalSize - srcInterior) - srcOffset ||
      stream->deviceId() != dstRecord.deviceId ||
      srcRecord.deviceId == dstRecord.deviceId) {
    return false;
  }
  return stream->enqueueCopyThroughHost(dstDevice, srcDevice, bytes, dstOffset, srcOffset);
}

bool VulkanMemoryPool::fillAsync(void* dstDevice, int value,
                                 VkDeviceSize bytes,
                                 VulkanExecutionStream* stream) {
  if (bytes == 0) return true;
  VulkanAllocRecord record;
  VkDeviceSize dstInterior = 0;
  // enqueueFill() resolves dstDevice itself and folds dstInterior into the
  // actual fill offset; this bound check only needs to account for the space
  // remaining after dstDevice's own offset into its allocation.
  return dstDevice != nullptr && stream != nullptr &&
         resolveRecord(dstDevice, record, dstInterior) &&
         bytes <= record.logicalSize - dstInterior &&
         stream->deviceId() == record.deviceId &&
         stream->enqueueFill(dstDevice, value, bytes);
}

bool VulkanMemoryPool::copyHostToDevice(void* dstDevice, const void* srcHost,
                                        VkDeviceSize bytes) {
  if (bytes == 0) return true;
  VulkanAllocRecord record;
  if (!queryRecord(dstDevice, record)) return false;
  auto* stream = VulkanExecutionStream::defaultCopy(record.deviceId);
  constexpr VkDeviceSize kMaxSyncChunkBytes = 16ull << 20;
  if (bytes <= kMaxSyncChunkBytes) {
    // Uploads snapshot the host data at enqueue. Device consumers follow the
    // canonical queue and transfer barriers; host completion is not needed.
    return copyHostToDeviceAsync(dstDevice, srcHost, bytes, stream);
  }
  for (VkDeviceSize done = 0; done < bytes;) {
    const VkDeviceSize chunk = std::min(bytes - done, kMaxSyncChunkBytes);
    if (!copyHostToDeviceAsync(dstDevice, srcHost, chunk, stream, done, done)) {
      return false;
    }
    done += chunk;
    if (done < bytes && !stream->synchronize()) {
      return false;
    }
  }
  return true;
}

bool VulkanMemoryPool::copyDeviceToHost(void* dstHost, void* srcDevice,
                                        VkDeviceSize bytes) {
  if (bytes == 0) return true;
  if (dstHost == nullptr || srcDevice == nullptr) return false;
  VulkanAllocRecord record;
  VkDeviceSize srcInterior = 0;
  if (!resolveRecord(srcDevice, record, srcInterior)) return false;
  if (srcInterior > record.logicalSize || bytes > record.logicalSize - srcInterior) return false;
  // UMA direct-read fast path: on unified-memory GPUs (Android Mali/Adreno) whose
  // DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT allocation is persistently mapped, flushing
  // pending device work and waiting for queue completion guarantees host visibility
  // (Vulkan §7.1/§7.4) so we read directly without allocating a staging VkBuffer,
  // recording a vkCmdCopyBuffer command buffer, or issuing an extra transfer barrier.
  auto* ctx = VulkanDeviceContext::existingContext(record.deviceId);
  if (ctx != nullptr && ctx->caps().uma && record.hostVisible && record.mappedPtr != nullptr &&
      (record.memoryPropertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0 &&
      isHostAddressable(dstHost)) {
    if (ctx->waitComputeIdle() != VK_SUCCESS) return false;
    std::memcpy(dstHost, static_cast<const uint8_t*>(record.mappedPtr) + srcInterior,
                static_cast<size_t>(bytes));
    return true;
  }
  auto* stream = VulkanExecutionStream::defaultCopy(record.deviceId);
  constexpr VkDeviceSize kMaxSyncChunkBytes = 16ull << 20;
  if (bytes <= kMaxSyncChunkBytes) {
    return copyDeviceToHostAsync(dstHost, srcDevice, bytes, stream) &&
           stream->synchronize();
  }
  // Stream large synchronous downloads in bounded 16 MB chunks so a single
  // syncToHost() reuses one pooled staging buffer instead of holding a full-
  // tensor host-visible staging copy simultaneously alongside the host buffer.
  for (VkDeviceSize done = 0; done < bytes;) {
    const VkDeviceSize chunk = std::min(bytes - done, kMaxSyncChunkBytes);
    if (!copyDeviceToHostAsync(dstHost, srcDevice, chunk, stream, done, done) ||
        !stream->synchronize()) {
      return false;
    }
    done += chunk;
  }
  return true;
}

bool VulkanMemoryPool::copyDeviceToDevice(void* dstDevice, void* srcDevice,
                                          VkDeviceSize bytes) {
  if (bytes == 0 || dstDevice == srcDevice) return true;
  VulkanAllocRecord dstRecord;
  if (!queryRecord(dstDevice, dstRecord)) return false;
  auto* stream = VulkanExecutionStream::defaultCopy(dstRecord.deviceId);
  return copyDeviceToDeviceAsync(dstDevice, srcDevice, bytes, stream);
}

bool VulkanMemoryPool::fill(void* dstDevice, int value, VkDeviceSize bytes) {
  if (bytes == 0) return true;
  VulkanAllocRecord record;
  if (!queryRecord(dstDevice, record)) return false;
  auto* stream = VulkanExecutionStream::defaultCopy(record.deviceId);
  return fillAsync(dstDevice, value, bytes, stream);
}

bool VulkanMemoryPool::getMemoryPoolStats(
    int deviceId, uint64_t& usedBytes, uint64_t& reservedBytes) const {
  usedBytes = 0;
  reservedBytes = 0;
  std::lock_guard<std::mutex> deviceGuard(devicesMtx_);
  if (deviceId < 0 || static_cast<size_t>(deviceId) >= deviceStates_.size() ||
      !deviceStates_[static_cast<size_t>(deviceId)]) {
    return false;
  }
  const DeviceState& state = *deviceStates_[static_cast<size_t>(deviceId)];
  usedBytes = state.trackedBytes.load(std::memory_order_relaxed);
  reservedBytes = state.reservedBytes.load(std::memory_order_relaxed);
  return true;
}

bool VulkanMemoryPool::getReusablePoolStats(
    int deviceId, uint64_t& reusableBytes, uint64_t& reusableSpanCount) const {
  reusableBytes = 0;
  reusableSpanCount = 0;
  std::lock_guard<std::mutex> deviceGuard(devicesMtx_);
  if (deviceId < 0 || static_cast<size_t>(deviceId) >= deviceStates_.size() ||
      !deviceStates_[static_cast<size_t>(deviceId)]) {
    return false;
  }

  const DeviceState& state = *deviceStates_[static_cast<size_t>(deviceId)];
  std::lock_guard<std::mutex> stateGuard(state.mtx);
  for (const auto& poolEntry : state.pools) {
    for (const auto& blockEntry : poolEntry.second.blocks) {
      if (!blockEntry) continue;
      reusableSpanCount += static_cast<uint64_t>(blockEntry->freeList.size());
      for (const auto& span : blockEntry->freeList) {
        reusableBytes += static_cast<uint64_t>(span.size);
      }
    }
  }
  return true;
}

bool VulkanMemoryPool::getLifetimeAllocationStats(
    int deviceId, uint64_t& totalAcquired, uint64_t& totalReused) const {
  totalAcquired = 0;
  totalReused = 0;
  std::lock_guard<std::mutex> deviceGuard(devicesMtx_);
  if (deviceId < 0 || static_cast<size_t>(deviceId) >= deviceStates_.size() ||
      !deviceStates_[static_cast<size_t>(deviceId)]) {
    return false;
  }

  const DeviceState& state = *deviceStates_[static_cast<size_t>(deviceId)];
  totalAcquired = state.totalAcquired.load(std::memory_order_relaxed);
  totalReused = state.totalReused.load(std::memory_order_relaxed);
  return true;
}

uint64_t VulkanMemoryPool::trim(int deviceId, uint64_t minimumBytesToKeep) {
  std::lock_guard<std::mutex> deviceGuard(devicesMtx_);
  if (deviceId < 0 || static_cast<size_t>(deviceId) >= deviceStates_.size() ||
      !deviceStates_[static_cast<size_t>(deviceId)]) {
    return 0;
  }

  DeviceState& state = *deviceStates_[static_cast<size_t>(deviceId)];
  std::lock_guard<std::mutex> stateGuard(state.mtx);
  return releaseUnusedBlocksLocked(state, minimumBytesToKeep);
}

uint64_t VulkanMemoryPool::releaseUnusedBlocksLocked(DeviceState& state,
                                                     uint64_t minimumBytesToKeep) {
  // Caller holds devicesMtx_ and state.mtx. Drain any cached recycled VkBuffers
  // on this device first so their blocks' activeAllocs drop to 0 and can be
  // returned to the driver on trim() or OOM retry.
  for (size_t d = 0; d < deviceStates_.size(); ++d) {
    if (deviceStates_[d].get() == &state) {
      drainRecycledBuffersForDeviceLocked(
          static_cast<int>(d), nullptr,
          [](void* blockKey, VkDeviceSize off, VkDeviceSize sz) {
            static_cast<Block*>(blockKey)->reclaim(off, sz);
          });
      break;
    }
  }
  uint64_t released = 0;
  for (auto& poolEntry : state.pools) {
    auto& blocks = poolEntry.second.blocks;
    for (auto it = blocks.begin(); it != blocks.end();) {
      Block* block = it->get();
      const uint64_t reserved =
          state.reservedBytes.load(std::memory_order_relaxed);
      if (block == nullptr || block->activeAllocs != 0 ||
          reserved <= minimumBytesToKeep) {
        ++it;
        continue;
      }
      if (block->mappedBase != nullptr) {
        vkUnmapMemory(block->logicalDevice, block->memory);
        block->mappedBase = nullptr;
      }
      if (block->memory != VK_NULL_HANDLE) {
        vkFreeMemory(block->logicalDevice, block->memory, nullptr);
      }
      const uint64_t blockBytes = static_cast<uint64_t>(block->blockSize);
      released += blockBytes;
      const uint64_t nextReserved =
          reserved >= blockBytes ? reserved - blockBytes : 0u;
      state.reservedBytes.store(nextReserved, std::memory_order_relaxed);
      state.blockIds.erase(static_cast<void*>(block));
      it = blocks.erase(it);
    }
  }
  return released;
}

// ── getFreeMemory ──────────────────────────────────────────────────────────

uint64_t VulkanMemoryPool::getFreeMemory(int deviceId) const {
  return VulkanDeviceManager::getInstance().getFreeMemory(deviceId);
}

// ── getDeviceId ────────────────────────────────────────────────────────────

int VulkanMemoryPool::getDeviceId(void* ptr) const {
  if (ptr != nullptr) {
    const uint64_t curEpoch = g_resolveCacheEpoch.load(std::memory_order_relaxed);
    const auto& set = g_resolveCache[resolveCacheSetIndex(ptr)];
    for (size_t way = 0; way < kResolveCacheWays; ++way) {
      const auto& slot = set.ways[way];
      const uint64_t s1 = slot.seq.load(std::memory_order_acquire);
      if ((s1 & 1ULL) == 0ULL && s1 != 0ULL &&
          slot.ptr.load(std::memory_order_relaxed) == ptr &&
          slot.pool.load(std::memory_order_relaxed) == this &&
          slot.epoch.load(std::memory_order_relaxed) == curEpoch) {
        const int dev = slot.deviceId.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (slot.seq.load(std::memory_order_relaxed) == s1 &&
            g_resolveCacheEpoch.load(std::memory_order_relaxed) == curEpoch) {
          return dev;
        }
        break;
      }
    }
  }
  VulkanAllocRecord record;
  VkDeviceSize byteOffset = 0;
  if (!resolveRecord(ptr, record, byteOffset)) return -1;
  return record.deviceId;
}

int VulkanMemoryPool::getAllocationMemoryPropertyFlags(void* ptr,
                                                       int deviceId) const {
  VulkanAllocRecord record;
  VkDeviceSize byteOffset = 0;
  if (!resolveRecord(ptr, record, byteOffset) || record.deviceId != deviceId) {
    return -1;
  }
  return static_cast<int>(record.memoryPropertyFlags);
}

int VulkanMemoryPool::getAllocationFailoverPlacement(void* ptr, int deviceId) const {
  VulkanAllocRecord record;
  VkDeviceSize byteOffset = 0;
  if (!resolveRecord(ptr, record, byteOffset) || record.deviceId != deviceId) {
    return -1;
  }
  return static_cast<int>(record.failoverPlacement);
}

// ── getBuffer ─────────────────────────────────────────────────────────────

VkBuffer VulkanMemoryPool::getBuffer(void* ptr) const {
  VulkanAllocRecord record;
  VkDeviceSize byteOffset = 0;
  if (!resolveRecord(ptr, record, byteOffset)) return VK_NULL_HANDLE;
  return record.buffer;
}

// ── getBlockId (Gap M1) ───────────────────────────────────────────────────

int VulkanMemoryPool::getBlockId(void* ptr) const {
  // Look up the allocation record.
  VulkanAllocRecord rec;
  {
    std::lock_guard<std::mutex> rlk(registryMtx_);
    auto it = registry_.find(ptr);
    if (it == registry_.end()) return -1;
    rec = it->second;
  }
  // Dedicated allocations have no block.
  if (rec.dedicated || rec.blockKey == nullptr) return -1;

  // Look up the block id in the per-device state.
  std::lock_guard<std::mutex> dlk(devicesMtx_);
  if (rec.deviceId < 0 || static_cast<size_t>(rec.deviceId) >= deviceStates_.size()
      || !deviceStates_[static_cast<size_t>(rec.deviceId)]) {
    return -1;
  }
  const DeviceState& state = *deviceStates_[static_cast<size_t>(rec.deviceId)];
  auto it = state.blockIds.find(rec.blockKey);
  if (it == state.blockIds.end()) return -1;
  return it->second;
}

// ── getRetireListPendingCount (Gap M4) ────────────────────────────────────

int VulkanMemoryPool::getRetireListPendingCount(int deviceId) const {
  if (deviceId < 0) return 0;
  std::lock_guard<std::mutex> dlk(devicesMtx_);
  if (static_cast<size_t>(deviceId) >= deviceStates_.size()
      || !deviceStates_[static_cast<size_t>(deviceId)]) {
    return 0;
  }
  const DeviceState& state = *deviceStates_[static_cast<size_t>(deviceId)];
  std::lock_guard<std::mutex> slk(state.mtx);
  return static_cast<int>(state.retireList.size());
}

void vulkanPinGraphBakedAddress(void* ptr, int deviceId) {
  if (ptr == nullptr) return;
  void* key = ptr;
  VulkanAllocRecord rec;
  VkDeviceSize byteOffset = 0;
  if (VulkanMemoryPool::getInstance().resolveRecord(ptr, rec, byteOffset) &&
      byteOffset != 0) {
    key = static_cast<uint8_t*>(ptr) - byteOffset;
  }
  std::lock_guard<std::mutex> lock(g_vulkanGraphBakedPinMtx);
  auto& entry = g_vulkanGraphBakedPins[key];
  entry.refCount++;
  entry.deviceId = deviceId;
  DSP_DIAG(MEMORY, "VULKAN_GRAPH_PIN pin ptr=%p key=%p dev=%d refCount=%d",
           ptr, key, deviceId, entry.refCount);
}

void vulkanUnpinGraphBakedAddress(void* ptr) {
  if (ptr == nullptr) return;
  void* resolvedKey = ptr;
  VulkanAllocRecord rec;
  VkDeviceSize byteOffset = 0;
  if (VulkanMemoryPool::getInstance().resolveRecord(ptr, rec, byteOffset) &&
      byteOffset != 0) {
    resolvedKey = static_cast<uint8_t*>(ptr) - byteOffset;
  }
  void* key = ptr;
  bool shouldFree = false;
  uint64_t deferredTimeline = 0;
  uint64_t deferredGeneration = 0;
  int deviceId = -1;
  int remainingRefCount = -1;
  {
    std::lock_guard<std::mutex> lock(g_vulkanGraphBakedPinMtx);
    auto it = g_vulkanGraphBakedPins.find(key);
    if (it == g_vulkanGraphBakedPins.end() && resolvedKey != key) {
      key = resolvedKey;
      it = g_vulkanGraphBakedPins.find(key);
    }
    if (it == g_vulkanGraphBakedPins.end()) {
      return;
    }
    deviceId = it->second.deviceId;
    remainingRefCount = it->second.refCount - 1;
    if (remainingRefCount <= 0) {
      shouldFree = it->second.freeRequested;
      deferredTimeline = it->second.deferredTimeline;
      deferredGeneration = it->second.deferredGeneration;
      g_vulkanGraphBakedPins.erase(it);
    } else {
      it->second.refCount = remainingRefCount;
    }
  }
  DSP_DIAG(MEMORY,
           "VULKAN_GRAPH_PIN unpin ptr=%p key=%p dev=%d remainingRefCount=%d release=%d",
           ptr, key, deviceId, remainingRefCount, shouldFree ? 1 : 0);
  if (shouldFree) {
    auto& pool = VulkanMemoryPool::getInstance();
    // Stream-ordered retirement (zero host waits); fall back to immediate
    // reclaim only if no stream is available (e.g., late teardown).
    if (!pool.free(key, deferredTimeline)) {
      if (deferredGeneration != 0) {
        pool.freeImmediateIfGeneration(key, deferredGeneration);
      } else {
        pool.freeImmediate(key);
      }
    }
  }
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_VULKAN
