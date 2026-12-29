/* ******************************************************************************
 *
 * Copyright (c) 2024-2026 Contributors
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

#include <graph/NativePlanCache.h>
#include <graph/CaptureSightingPolicy.h>
#include <graph/DspBufferPool.h>
#include <graph/DspDiagnostics.h>
#include <helpers/logger.h>
#include <helpers/shape.h>
#include <memory/MemoryUtils.h>
#include <system/Environment.h>

#include <graph/DspDeviceDispatch.h>

#include <limits>
#if defined(__GLIBC__) && defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN)
#include <malloc.h>
#endif

namespace sd {
namespace graph {

// Defined in NativeDynamicShapePlan.cpp: marks this thread's plan teardowns as those
// of a collected graph, whose arrays other deallocator threads are freeing.
SD_LIB_EXPORT void setPlanTeardownForCollectedOwner(bool collected);

// Defined in NativeDynamicShapePlan_slotexec.cpp: cross-plan pure-constant snapshot store.
void registerPlanPureConstantKey(const NativeDynamicShapePlan* plan, const void* cacheOwner,
                                 uint64_t planContentHash, uint64_t outputSetHash);
void evictPureConstantSnapshotsForCache(const void* cacheOwner);

#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN)
void clearCpuPlanExecutionReusePool();
#endif

namespace {
size_t estimatePlanStructuralBytes(const NativeDynamicShapePlan* plan) {
  if (plan == nullptr) return 0;
  const size_t slotsBytes =
      static_cast<size_t>(std::max(0, plan->getNumSlots())) * (sizeof(NativeSlot) + 512ULL);
  const size_t segsBytes = plan->getSegments().size() * sizeof(GraphSegment);
  return slotsBytes + segsBytes;
}

size_t parseEnvCacheBytesOnce() {
  static size_t envBytes = []() -> size_t {
    const char* raw = std::getenv("ND4J_SAMEDIFF_MAX_CACHE_BYTES");
    if (raw == nullptr || raw[0] == '\0') return 0;
    char* end = nullptr;
    unsigned long long v = std::strtoull(raw, &end, 10);
    if (end == raw || v == 0) return 0;
    if (end != nullptr && (*end == 'm' || *end == 'M')) {
      v *= 1024ULL * 1024ULL;
    } else if (end != nullptr && (*end == 'g' || *end == 'G')) {
      v *= 1024ULL * 1024ULL * 1024ULL;
    } else if (end != nullptr && (*end == 'k' || *end == 'K')) {
      v *= 1024ULL;
    }
    return static_cast<size_t>(v);
  }();
  return envBytes;
}

void judgePlanCaptureChurn(const NativePlanCache::Key& key, const NativeDynamicShapePlan* plan,
                           bool unbind) {
  if (plan == nullptr) return;
  const uint64_t famKey = CaptureSightingPolicy::familyKey(key.outputSetHash, key.graphExecutionMode);
  bool hadCapture = false;
  uint64_t maxReplays = 0u;
  for (const auto& seg : plan->getSegments()) {
    if (seg.exec.replayHandle != nullptr && seg.exec.replayHandle->isReady()) {
      hadCapture = true;
      const auto stats = seg.exec.replayHandle->getStatistics();
      if (stats.replayCount > 0 && static_cast<uint64_t>(stats.replayCount) > maxReplays) {
        maxReplays = static_cast<uint64_t>(stats.replayCount);
      }
    }
  }
  auto& policy = CaptureSightingPolicy::instance();
  const uint8_t prevNeed = policy.needForFamily(famKey);
  const uint8_t newNeed = policy.judgeEviction(famKey, maxReplays, hadCapture);
  if (newNeed != prevNeed) {
    DSP_DIAG(EXECUTE, "CAPTURE_SIGHTING_JUDGE outputSetHash=%llu mode=%d replays=%llu need=%u->%u",
             (unsigned long long)key.outputSetHash, key.graphExecutionMode,
             (unsigned long long)maxReplays, (unsigned)prevNeed, (unsigned)newNeed);
  }
  if (unbind) {
    policy.unbindPlanFamily(plan);
  }
}
}  // namespace

// ---------------------------------------------------------------------------
// Static members
// ---------------------------------------------------------------------------

std::atomic<bool> NativePlanCache::shutdownInProgress_{false};
std::mutex NativePlanCache::shutdownMutex_;
std::atomic<size_t> NativePlanCache::globalMaxCacheBytes_{0};

void NativePlanCache::setShutdownInProgress(bool inProgress) {
  std::lock_guard<std::mutex> lock(shutdownMutex_);
  shutdownInProgress_.store(inProgress, std::memory_order_release);
}

bool NativePlanCache::isShutdownInProgress() {
  return shutdownInProgress_.load(std::memory_order_acquire);
}

void NativePlanCache::setGlobalMaxCacheBytes(size_t maxBytes) {
  globalMaxCacheBytes_.store(maxBytes, std::memory_order_release);
}

size_t NativePlanCache::globalMaxCacheBytes() {
  size_t configured = globalMaxCacheBytes_.load(std::memory_order_acquire);
  if (configured > 0) return configured;
  return parseEnvCacheBytesOnce();
}

static void logPlanCacheMemoryState(
    const char* event, const NativePlanCache::Key* key,
    NativeDynamicShapePlan* plan, size_t entries, size_t pinned) {
  if (!DSP_DIAG_ENABLED(MEMORY)) return;

  auto& dsp = sd::Environment::getInstance().dsp();
  const size_t totalBytes = dspGetDeviceTotalMemory();
  DSP_DIAG(
      MEMORY,
      "PLAN_CACHE_STATE event=%s entries=%zu pinned=%zu maxPlans=%d "
      "budgetFraction=%.4f gpuTotal=%zuMB plan=%p "
      "thread=0x%llx "
      "shapeHash=0x%llx contentHash=0x%llx",
      event, entries, pinned,
      dspHasDeviceMemory() ? dsp.planCacheMaxPlans() : dsp.planCacheMaxPlansCpu(),
      dsp.planCacheBudgetFraction(),
      totalBytes / (1024 * 1024),
      (void*)plan,
      key != nullptr ? (unsigned long long)key->threadId : 0ULL,
      key != nullptr ? (unsigned long long)key->phShapeContentHash : 0ULL,
      key != nullptr ? (unsigned long long)key->planContentHash : 0ULL);
}

// ---------------------------------------------------------------------------
// hashShapeInfoContents — content-based hash of placeholder shape-info buffers
// ---------------------------------------------------------------------------

uint64_t NativePlanCache::hashShapeInfoContents(sd::LongType** ptrs, sd::LongType count) {
  // FNV-1a 64-bit over the raw LongType words of each shape-info buffer.
  // Each buffer is rank*2+4 LongType elements (rank, dims, strides, extras).
  // The legacy element-wise-stride word (second to last) is skipped: an op's
  // output and a fresh array with the same layout differ only there, and must
  // share a plan (the Java executor's shape hash skips it too).
  uint64_t h = 14695981039346656037ULL;
  for (sd::LongType i = 0; i < count; i++) {
    const sd::LongType* si = ptrs[i];
    if (si == nullptr) {
      // Mix a sentinel for null pointers.
      h ^= 0xDEAD;
      h *= 1099511628211ULL;
      continue;
    }
    sd::LongType rank = shape::rank(si);
    sd::LongType len = shape::shapeInfoLength(rank);
    for (sd::LongType j = 0; j < len; j++) {
      if (j == len - 2) continue;
      h ^= static_cast<uint64_t>(si[j]);
      h *= 1099511628211ULL;
    }
  }
  return h;
}

// ---------------------------------------------------------------------------
// Construction / destruction
// ---------------------------------------------------------------------------

NativePlanCache::NativePlanCache() = default;

NativePlanCache::~NativePlanCache() {
  clear();
}

// ---------------------------------------------------------------------------
// size
// ---------------------------------------------------------------------------

size_t NativePlanCache::size() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return lru_.size();
}

// ---------------------------------------------------------------------------
// clear
// ---------------------------------------------------------------------------

void NativePlanCache::clear() {
  // Serialize shutdown transitions with CUDA teardown. During JVM shutdown,
  // skip all CUDA teardown — the OS reclaims the remaining memory on exit.
  std::lock_guard<std::mutex> shutdownLock(shutdownMutex_);
  if (isShutdownInProgress()) return;

  // Collect only unleased plans. A live executor may still hold a raw plan
  // handle, so clear must not delete a leased entry; it remains in the cache
  // until the final borrower releases it.
  std::vector<NativeDynamicShapePlan*> toDelete;
  size_t leasedRemaining = 0;
  size_t entriesRemaining = 0;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = lru_.begin(); it != lru_.end();) {
      NativeDynamicShapePlan* plan = it->second;
      if (pinCounts_.count(plan) != 0) {
        ++it;
        continue;
      }
      toDelete.push_back(plan);
      map_.erase(it->first);
      it = lru_.erase(it);
    }
    leasedRemaining = pinCounts_.size();
    entriesRemaining = lru_.size();
    clearPending_ = leasedRemaining != 0;
  }

  DSP_DIAG(MEMORY, "PLAN_CACHE_CLEAR: deleting=%zu leasedRemaining=%zu entriesRemaining=%zu",
           toDelete.size(), leasedRemaining, entriesRemaining);

  // Drop cache-owned pure-constant snapshots before tearing down plans so their
  // buffers reclaim immediately once the last borrowing plan is destroyed.
  evictPureConstantSnapshotsForCache(this);

  // Teardown is deliberately two-phase. Cached shape plans can share the same
  // external weight DataBuffers and each frozen plan pins those device pointers.
  // If plans are deleted one at a time, the first destructor still sees the
  // remaining plans' pins, while the final destructor drops the last pins only
  // after its platform migration opportunity has already passed. Persistent
  // weights then remain allocated from the async pool and fragment every later
  // generation by one model-sized allocation set.
  //
  // Release every plan first so the final release observes no other frozen
  // owners and can migrate the shared persistent weights out of the trim-managed
  // pool. Only after all release paths have run is it safe to destroy the plans.
  for (auto* plan : toDelete) {
    if (plan != nullptr) {
      DSP_DIAG(MEMORY, "PLAN_CACHE_CLEAR: releaseGpuIntermediates plan=%p", (void*)plan);
      plan->releaseGpuIntermediates();
    }
  }
  DSP_DIAG(MEMORY, "PLAN_CACHE_CLEAR: releaseGpuIntermediates done for %zu plans",
           toDelete.size());
  for (auto* plan : toDelete) {
    // Double-destruction guard: skip plans whose destructor already ran.
    if (plan != nullptr && !plan->isDestructed()) {
      DSP_DIAG(MEMORY, "PLAN_CACHE_CLEAR: delete plan=%p", (void*)plan);
      delete plan;
      DSP_DIAG(MEMORY, "PLAN_CACHE_CLEAR: delete done plan=%p", (void*)plan);
    } else if (plan != nullptr) {
      DSP_DIAG(MEMORY, "PLAN_CACHE_CLEAR: SKIPPED already-destructed plan=%p", (void*)plan);
    }
  }
  DSP_DIAG(MEMORY, "PLAN_CACHE_CLEAR: done plans=%zu", toDelete.size());
}

// ---------------------------------------------------------------------------
// releaseOrphanedLeasesAndClear
// ---------------------------------------------------------------------------

size_t NativePlanCache::releaseOrphanedLeasesAndClear() {
  // During JVM shutdown clear() skips CUDA teardown; keep the leases too so the
  // cache stays internally consistent for the (skipped) destruction.
  if (isShutdownInProgress()) return 0;

  size_t droppedLeases = 0;
  size_t leasedPlans = 0;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    leasedPlans = pinCounts_.size();
    for (const auto& entry : pinCounts_) droppedLeases += entry.second;
    pinCounts_.clear();
    clearPending_ = false;
  }

  DSP_DIAG(MEMORY, "PLAN_CACHE_ORPHAN_RELEASE: cache=%p leasedPlans=%zu droppedLeases=%zu",
           (void*)this, leasedPlans, droppedLeases);

  // The owning graph was collected: its arrays may be concurrently freed by other
  // deallocator threads, so the migration path below (NativeDynamicShapePlan's
  // protectedWeightBuffers_ teardown) must skip every buffer that is not
  // pin-proven instead of dereferencing a possibly-freed one.
  struct CollectedOwnerTeardown {
    CollectedOwnerTeardown() { setPlanTeardownForCollectedOwner(true); }
    ~CollectedOwnerTeardown() { setPlanTeardownForCollectedOwner(false); }
  } collectedOwnerTeardown;

  // Same release-all-then-delete teardown as an explicit SameDiff.close().
  clear();
  return droppedLeases;
}

// ---------------------------------------------------------------------------
// getOrInsert
// ---------------------------------------------------------------------------

NativeDynamicShapePlan* NativePlanCache::getOrInsert(
    const Key& key,
    const std::function<NativeDynamicShapePlan*()>& factory,
    bool acquireLease) {

  std::lock_guard<std::mutex> shutdownLock(shutdownMutex_);
  if (isShutdownInProgress()) return nullptr;

  NativeDynamicShapePlan* result = nullptr;
  std::vector<NativeDynamicShapePlan*> victims;

  {
    std::lock_guard<std::mutex> lock(mutex_);

    // Cache hit: splice to front (MRU), optionally acquire a borrower lease,
    // and return. Same-borrower redispatch passes acquireLease=false.
    auto it = map_.find(key);
    if (it != map_.end()) {
      lru_.splice(lru_.begin(), lru_, it->second);
      NativeDynamicShapePlan* plan = it->second->second;
      // Acquire a lease when explicitly requested, or when the hit plan currently
      // has zero active leases (e.g. a DispatchEpoch or thread rotation returning to
      // a previously unpinned cached plan with acquireLease=false).
      if (acquireLease || pinCounts_.find(plan) == pinCounts_.end()) ++pinCounts_[plan];
      // Reactivate passivated plans — execute path re-warms automatically.
      if (plan->isPassivated()) {
        plan->reactivate();
        DSP_DIAG(EXECUTE, "PLAN_CACHE HIT (reactivated) thread=0x%llx plan=%p shapeHash=0x%llx",
                 (unsigned long long)key.threadId, (void*)plan,
                 (unsigned long long)key.phShapeContentHash);
      } else {
        DSP_DIAG(EXECUTE, "PLAN_CACHE HIT thread=0x%llx plan=%p shapeHash=0x%llx",
                 (unsigned long long)key.threadId, (void*)plan,
                 (unsigned long long)key.phShapeContentHash);
      }
      logPlanCacheMemoryState("HIT_PINNED", &key, plan, lru_.size(), pinCounts_.size());
      result = plan;
    } else {
      // Cache miss: build a new plan for this thread.
      // Check if another thread already has a plan with the same structure
      // (same outputs + shapes + mode, different threadId).  Log lineage
      // so operators can trace which thread's plan was the "donor" structure.
      NativeDynamicShapePlan* donorPlan = nullptr;
      for (auto& entry : lru_) {
        const Key& existing = entry.first;
        if (existing.outputSetHash == key.outputSetHash
            && existing.phShapeContentHash == key.phShapeContentHash
            && existing.phCount == key.phCount
            && existing.graphExecutionMode == key.graphExecutionMode
            && existing.threadId != key.threadId) {
          donorPlan = entry.second;
          break;
        }
      }

      NativeDynamicShapePlan* plan = factory();
      if (!plan) {
        return nullptr;
      }
      registerPlanPureConstantKey(plan, this, key.planContentHash, key.outputSetHash);

      if (donorPlan != nullptr) {
        DSP_DIAG(EXECUTE, "PLAN_CACHE THREAD_DUP thread=0x%llx newPlan=%p donorPlan=%p "
                 "structure re-deserialized, exec state fresh",
                 (unsigned long long)key.threadId, (void*)plan, (void*)donorPlan);
      } else {
        DSP_DIAG(EXECUTE, "PLAN_CACHE NEW_PLAN thread=0x%llx plan=%p shapeHash=0x%llx "
                 "(first plan for this structure)",
                 (unsigned long long)key.threadId, (void*)plan,
                 (unsigned long long)key.phShapeContentHash);
      }

      // Insert at MRU (front) and acquire the initial borrower lease. A
      // cache miss always belongs to the caller even when acquireLease=false.
      lru_.emplace_front(key, plan);
      map_[key] = lru_.begin();
      pinCounts_[plan] = 1;
      CaptureSightingPolicy::instance().bindPlanFamily(
          plan, CaptureSightingPolicy::familyKey(key.outputSetHash, key.graphExecutionMode));
      logPlanCacheMemoryState(
          "INSERT_BEFORE_BUDGET", &key, plan, lru_.size(), pinCounts_.size());

      // Enforce count and memory budgets (skips pinned plans).
      // Victims are returned, NOT deleted under the lock.
      victims = evictIfOverBudgetLocked();
      logPlanCacheMemoryState(
          "INSERT_AFTER_BUDGET", &key, plan, lru_.size(), pinCounts_.size());

      result = plan;
    }
  }  // mutex_ released here

  // Release and delete evicted plans OUTSIDE the mutex. GPU teardown makes
  // CUDA API calls and may migrate the final frozen owner of a shared weight
  // buffer, so it must not run under the cache lock. Release all victims before
  // deleting any of them for the same last-owner ordering used by clear().
  for (auto* victim : victims) {
    if (victim != nullptr) {
      victim->releaseGpuIntermediates();
    }
  }
  for (auto* victim : victims) {
    delete victim;
  }
#if defined(__GLIBC__) && defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN)
  if (!victims.empty()) {
    malloc_trim(0);
  }
#endif

  return result;
}

// ---------------------------------------------------------------------------
// retainPlan
// ---------------------------------------------------------------------------

bool NativePlanCache::retainPlan(NativeDynamicShapePlan* plan) {
  if (!plan) return false;

  // Preserve the shutdown -> cache lock order used by getOrInsert and clear.
  std::lock_guard<std::mutex> shutdownLock(shutdownMutex_);
  if (isShutdownInProgress()) return false;
  std::lock_guard<std::mutex> lock(mutex_);
  if (clearPending_) return false;

  // Never inspect the supplied plan: it may already have been evicted.
  // Membership and lease acquisition are atomic with respect to eviction.
  for (const auto& entry : lru_) {
    if (entry.second != plan) continue;
    auto it = pinCounts_.find(plan);
    if (it != pinCounts_.end()) {
      if (it->second == (std::numeric_limits<size_t>::max)()) return false;
      ++it->second;
    } else {
      pinCounts_.emplace(plan, 1);
    }
    return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// unpinPlan
// ---------------------------------------------------------------------------

void NativePlanCache::unpinPlan(NativeDynamicShapePlan* plan) {
  if (!plan) return;

  // During shutdown, skip entirely — no eviction, no CUDA teardown.
  if (isShutdownInProgress()) return;

  // IMPORTANT: unpinPlan does NOT trigger memory-budget eviction.
  // Running evictIfOverBudgetLocked() here caused a passivation death loop:
  //   1. Plan executes, gets unpinned
  //   2. Budget check sees plan's memory > 25% of freeMem → passivates it
  //   3. passivate() destroys ALL CUDA graphs and resets lifecycle to SLOT_BY_SLOT
  //   4. reactivate() only clears a flag — restores nothing
  //   5. Plan must re-warm (4+ executions to reach REPLAYING)
  //   6. Gets passivated again before reaching REPLAYING → never stabilizes
  // Memory-budget eviction only fires on getOrInsert() when new plans enter.
  bool clearAfterRelease = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = pinCounts_.find(plan);
    if (it == pinCounts_.end()) {
      logPlanCacheMemoryState("UNPIN_NOT_PINNED", nullptr, plan,
                              lru_.size(), pinCounts_.size());
      return;
    }
    if (it->second > 1) {
      --it->second;
      logPlanCacheMemoryState("UNPIN_LEASE_RELEASED", nullptr, plan,
                              lru_.size(), pinCounts_.size());
    } else {
      pinCounts_.erase(it);
      clearAfterRelease = clearPending_;
      logPlanCacheMemoryState("UNPIN", nullptr, plan,
                              lru_.size(), pinCounts_.size());
    }
  }

  // A prior clear intentionally retained leased entries. Once this release
  // reaches zero, rerun the safe clear path so the entry cannot be reused.
  if (clearAfterRelease) clear();
}

// ---------------------------------------------------------------------------
// pinnedCount
// ---------------------------------------------------------------------------

size_t NativePlanCache::pinnedCount() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return pinCounts_.size();
}

size_t NativePlanCache::estimatedTotalOwnedBytes() const {
  std::lock_guard<std::mutex> lock(mutex_);
  size_t total = 0;
  for (const auto& entry : lru_) {
    NativeDynamicShapePlan* plan = entry.second;
    if (plan == nullptr) continue;
    size_t owned = (pinCounts_.count(plan) != 0)
        ? plan->ownedBytesSnapshot()
        : plan->estimatedOwnedBytes();
    total += owned + estimatePlanStructuralBytes(plan);
  }
  return total;
}

size_t NativePlanCache::trimUnpinned(size_t targetMaxBytes) {
  if (isShutdownInProgress()) return 0;

  std::vector<NativeDynamicShapePlan*> victims;
  size_t reclaimedBytes = 0;
  bool cacheBecameEmpty = false;

  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (lru_.empty()) {
      if (targetMaxBytes == 0) {
        DspBufferPool::forCurrentDevice().trim(0);
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN)
        clearCpuPlanExecutionReusePool();
#endif
        cacheBecameEmpty = true;
      }
    } else {
      auto computeTotalBytesLocked = [&]() -> size_t {
        size_t total = 0;
        for (const auto& entry : lru_) {
          NativeDynamicShapePlan* plan = entry.second;
          if (plan == nullptr) continue;
          size_t owned = (pinCounts_.count(plan) != 0)
              ? plan->ownedBytesSnapshot()
              : plan->estimatedOwnedBytes();
          total += owned + estimatePlanStructuralBytes(plan);
        }
        return total;
      };

      size_t totalBytes = computeTotalBytesLocked();
      if (targetMaxBytes > 0 && totalBytes <= targetMaxBytes) {
        return 0;
      }

      // Pass 1: incrementally passivate LRU unpinned active plans until
      // totalBytes <= targetMaxBytes (targetMaxBytes == 0 passivates all unpinned).
      for (auto it = std::prev(lru_.end()); ; ) {
        if (targetMaxBytes > 0 && totalBytes <= targetMaxBytes) break;
        NativeDynamicShapePlan* plan = it->second;
        if (plan != nullptr && pinCounts_.count(plan) == 0 && !plan->isPassivated()) {
          size_t freed = plan->passivate();
          reclaimedBytes += freed;
          totalBytes = (totalBytes > freed) ? (totalBytes - freed) : 0;
        }
        if (it == lru_.begin()) break;
        --it;
      }

      // Pass 2: evict LRU unpinned plans until total bytes <= targetMaxBytes
      // (targetMaxBytes == 0 evicts every unpinned plan).
      if (targetMaxBytes == 0 || totalBytes > targetMaxBytes) {
        totalBytes = computeTotalBytesLocked();
      }
      while (!lru_.empty() && (targetMaxBytes == 0 || totalBytes > targetMaxBytes)) {
        auto victim = lru_.end();
        for (auto it = std::prev(lru_.end()); ; ) {
          if (pinCounts_.count(it->second) == 0) {
            victim = it;
            break;
          }
          if (it == lru_.begin()) break;
          --it;
        }
        if (victim == lru_.end()) break;

        NativeDynamicShapePlan* plan = victim->second;
        size_t victimCost = (plan != nullptr)
            ? (plan->estimatedOwnedBytes() + estimatePlanStructuralBytes(plan))
            : 0;
        reclaimedBytes += victimCost;
        totalBytes = (totalBytes > victimCost) ? (totalBytes - victimCost) : 0;
        judgePlanCaptureChurn(victim->first, plan, true);
        map_.erase(victim->first);
        lru_.erase(victim);
        victims.push_back(plan);
      }

      if (targetMaxBytes == 0) {
        reclaimedBytes += DspBufferPool::forCurrentDevice().trim(0);
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN)
        clearCpuPlanExecutionReusePool();
#endif
        cacheBecameEmpty = lru_.empty();
      } else if (totalBytes > targetMaxBytes) {
        reclaimedBytes += DspBufferPool::forCurrentDevice().trim(totalBytes - targetMaxBytes);
      }
    }
  }

  for (NativeDynamicShapePlan* victim : victims) {
    if (victim != nullptr) {
      victim->releaseGpuIntermediates();
      delete victim;
    }
  }
  if (cacheBecameEmpty) {
    evictPureConstantSnapshotsForCache(this);
  }
#if defined(__GLIBC__) && defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN)
  if (reclaimedBytes > 0 || !victims.empty() || cacheBecameEmpty) {
    malloc_trim(0);
  }
#endif
  return reclaimedBytes;
}

// ---------------------------------------------------------------------------
// evictIfOverBudgetLocked  (must be called with mutex_ held)
// ---------------------------------------------------------------------------

std::vector<NativeDynamicShapePlan*> NativePlanCache::evictIfOverBudgetLocked() {
  std::vector<NativeDynamicShapePlan*> victims;

  // During shutdown, skip eviction entirely.
  if (isShutdownInProgress()) {
    return victims;
  }

  auto& dsp = sd::Environment::getInstance().dsp();

  // Device-resident plans share the accelerator cache budget independent of vendor.
  const int maxPlans = dspHasDeviceMemory() ? dsp.planCacheMaxPlans() : dsp.planCacheMaxPlansCpu();
  const float fraction = dsp.planCacheBudgetFraction();
  const size_t pinnedPlanEstimate = dspHasDeviceMemory()
      ? kBytesPerPlanEstimate +
            static_cast<size_t>(std::max(0, dsp.captureWorkspaceMb())) *
                1024ULL * 1024ULL +
            static_cast<size_t>(std::max(
                0, sd::Environment::getInstance().dspCublasWorkspaceMb())) *
                1024ULL * 1024ULL
      : kBytesPerPlanEstimate;
  logPlanCacheMemoryState(
      "BUDGET_CHECK", nullptr, nullptr, lru_.size(), pinCounts_.size());

  // Helper lambda: find oldest unpinned, non-passivated plan (LRU end toward MRU front)
  auto findPassivationCandidate = [&]() -> LruList::iterator {
    for (auto it = std::prev(lru_.end()); ; ) {
      if (pinCounts_.count(it->second) == 0 && !it->second->isPassivated()) {
        return it;
      }
      if (it == lru_.begin()) break;
      --it;
    }
    return lru_.end();
  };

  // Helper lambda: find oldest unpinned plan (for full eviction, includes passivated)
  auto findEvictionCandidate = [&]() -> LruList::iterator {
    for (auto it = std::prev(lru_.end()); ; ) {
      if (pinCounts_.count(it->second) == 0) {
        return it;
      }
      if (it == lru_.begin()) break;
      --it;
    }
    return lru_.end();
  };

  // Helper: compute total cache footprint (only non-passivated plans count)
  auto computeCacheBytes = [&]() -> size_t {
    size_t total = 0;
    for (auto& entry : lru_) {
      if (entry.second->isPassivated()) continue;  // holds zero GPU memory
      // Pinned plans are charged by their REAL retained bytes, not a flat
      // estimate. The r30 evidence: one pinned 5120-token plan physically held
      // ~15.7GB while the budget check booked it at ~320MB, so the 25% budget
      // never triggered and concurrent-plan co-residency starved every later
      // admission — undercounting by 50x is not acceptable for the budget.
      // A pinned plan may be executing on another thread, which mutates the
      // containers estimatedOwnedBytes() walks (undefined behaviour, not just a
      // stale value), so it is charged the footprint that thread last
      // published. An unpinned plan is not executing and is measured directly.
      if (pinCounts_.count(entry.second) != 0) {
        size_t pinnedBytes = entry.second->ownedBytesSnapshot();
        total += pinnedBytes > 0 ? pinnedBytes : pinnedPlanEstimate;
        continue;
      }
      size_t planBytes = entry.second->estimatedOwnedBytes();
      total += (planBytes > 0) ? planBytes : kBytesPerPlanEstimate;
    }
    return total;
  };

  // Helper: query device memory for budget computation.
  // GPU: uses total device memory (not free — using free memory is self-defeating
  // because the plan's own allocations reduce freeMem, shrinking the budget).
  // CPU: uses free system RAM (self-defeating loop doesn't apply — CPU plans
  // don't hold GPU-like exclusive memory and free RAM is usually abundant).
  auto queryDeviceMemForBudget = []() -> size_t {
    // GPU: use total device memory (not free — self-defeating).
    // CPU: use free system RAM.
    size_t gpuMem = dspGetDeviceTotalMemory();
    return (gpuMem > 0) ? gpuMem : sd::memory::MemoryUtils::getSystemFreeMemoryBytes();
  };

  // ═══════════════════════════════════════════════════════════════════════
  // Round 1: Hard count cap — full eviction for plans over max count
  // ═══════════════════════════════════════════════════════════════════════
  while (static_cast<int>(lru_.size()) > maxPlans) {
    auto victim = findEvictionCandidate();
    if (victim == lru_.end()) {
      DSP_DIAG(MEMORY,
               "PLAN_CACHE_BUDGET_BLOCKED reason=count_cap_all_pinned entries=%zu "
               "pinned=%zu maxPlans=%d",
               lru_.size(), pinCounts_.size(), maxPlans);
      break;
    }
    DSP_DIAG(MEMORY, "PLAN_CACHE evict LRU (count cap %d): outputSetHash=%llu phCount=%lld contentHash=0x%016llx",
             maxPlans,
             (unsigned long long)victim->first.outputSetHash,
             (long long)victim->first.phCount,
             (unsigned long long)victim->first.phShapeContentHash);
    NativeDynamicShapePlan* plan = victim->second;
    judgePlanCaptureChurn(victim->first, plan, true);
    map_.erase(victim->first);
    lru_.erase(victim);
    victims.push_back(plan);
  }

  // ═══════════════════════════════════════════════════════════════════════
  // Memory-based eviction (rounds 2-4) — only when budget fraction or explicit cap is set
  // ═══════════════════════════════════════════════════════════════════════
  const size_t explicitMaxBytes = globalMaxCacheBytes();
  if ((fraction > 0.0f || explicitMaxBytes > 0) && !lru_.empty()) {
    size_t totalDeviceMem = queryDeviceMemForBudget();
    size_t budgetBytes = 0;
    if (explicitMaxBytes > 0) {
      budgetBytes = explicitMaxBytes;
    } else if (totalDeviceMem > 0 && fraction > 0.0f) {
      budgetBytes = static_cast<size_t>(fraction * static_cast<float>(totalDeviceMem));
      // On host-only CPU backends, raw getSystemFreeMemoryBytes() ignores
      // JavaCPP maxPhysicalBytes and can report tens of gigabytes on desktop
      // hosts or >1.5 GB on an 8 GB edge board. Cap the auto CPU cache budget
      // at 512 MiB unless overridden via -Dnd4j.samediff.maxCacheBytes /
      // ND4J_SAMEDIFF_MAX_CACHE_BYTES.
      constexpr size_t kDefaultCpuAutoMaxBudgetBytes = 512ULL * 1024ULL * 1024ULL;
      if (!dspHasDeviceMemory() && budgetBytes > kDefaultCpuAutoMaxBudgetBytes) {
        budgetBytes = kDefaultCpuAutoMaxBudgetBytes;
      }
    }
    if (budgetBytes > 0) {
      auto computeTotalCacheBytes = [&]() -> size_t {
        size_t total = 0;
        for (const auto& entry : lru_) {
          NativeDynamicShapePlan* plan = entry.second;
          if (plan == nullptr) continue;
          const size_t structural = estimatePlanStructuralBytes(plan);
          if (pinCounts_.count(plan) != 0) {
            size_t pinnedBytes = plan->ownedBytesSnapshot();
            total += (pinnedBytes > 0 ? pinnedBytes : pinnedPlanEstimate) + structural;
            continue;
          }
          size_t planBytes = plan->estimatedOwnedBytes();
          if (plan->isPassivated()) {
            total += planBytes + structural;
          } else {
            total += ((planBytes > 0) ? planBytes : kBytesPerPlanEstimate) + structural;
          }
        }
        return total;
      };

      size_t totalCacheBytes = computeCacheBytes();

      // ─────────────────────────────────────────────────────────────────
      // Round 2: Passivation — release GPU/CPU intermediates, plan stays in cache
      // ─────────────────────────────────────────────────────────────────
      while (totalCacheBytes > budgetBytes) {
        auto candidate = findPassivationCandidate();
        if (candidate == lru_.end()) {
          DSP_DIAG(MEMORY,
                   "PLAN_CACHE_BUDGET_BLOCKED reason=memory_all_pinned_or_passivated "
                   "entries=%zu pinned=%zu cache=%zuMB budget=%zuMB",
                   lru_.size(), pinCounts_.size(),
                   totalCacheBytes / (1024 * 1024),
                   budgetBytes / (1024 * 1024));
          break;
        }

        NativeDynamicShapePlan* plan = candidate->second;
        size_t planBytes = plan->estimatedOwnedBytes();
        size_t planCost = (planBytes > 0) ? planBytes : kBytesPerPlanEstimate;

        DSP_DIAG(MEMORY, "PLAN_CACHE passivate LRU (memory budget %.1f%% of %zuMB total, "
                 "cache=%zuMB, budget=%zuMB): plan=%p planBytes=%zuMB",
                 fraction * 100.0f,
                 totalDeviceMem / (1024 * 1024),
                 totalCacheBytes / (1024 * 1024),
                 budgetBytes / (1024 * 1024),
                 (void*)plan,
                 planCost / (1024 * 1024));
        judgePlanCaptureChurn(candidate->first, plan, false);
        plan->passivate();
        totalCacheBytes = (totalCacheBytes > planCost) ? (totalCacheBytes - planCost) : 0;
      }

      // ─────────────────────────────────────────────────────────────────
      // Round 3: Pool trim — free pooled buffers from DspBufferPool (and CPU reuse pool)
      // ─────────────────────────────────────────────────────────────────
      size_t totalWithStructural = computeTotalCacheBytes();
      if (totalCacheBytes > budgetBytes || totalWithStructural > budgetBytes) {
        size_t overshoot = (totalWithStructural > budgetBytes) ? (totalWithStructural - budgetBytes) : 0;
        auto& pool = DspBufferPool::forCurrentDevice();
        size_t poolFreed = pool.trim(overshoot);
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN)
        clearCpuPlanExecutionReusePool();
#endif
        DSP_DIAG(MEMORY, "PLAN_CACHE pool trim: freed %zuMB from buffer pool (target=%zuMB)",
                 poolFreed / (1024 * 1024), overshoot / (1024 * 1024));
        totalCacheBytes = computeTotalCacheBytes();
      } else {
        totalCacheBytes = totalWithStructural;
      }

      // ─────────────────────────────────────────────────────────────────
      // Round 4: Full eviction — delete LRU plans entirely (including passivated
      // plans whose structural metadata + compiled artifacts exceed the budget)
      // ─────────────────────────────────────────────────────────────────
      while (totalCacheBytes > budgetBytes && !lru_.empty()) {
        auto victim = findEvictionCandidate();
        if (victim == lru_.end()) {
          DSP_DIAG(MEMORY,
                   "PLAN_CACHE_BUDGET_BLOCKED reason=eviction_all_pinned "
                   "entries=%zu pinned=%zu cache=%zuMB budget=%zuMB",
                   lru_.size(), pinCounts_.size(),
                   totalCacheBytes / (1024 * 1024),
                   budgetBytes / (1024 * 1024));
          break;
        }

        size_t victimBytes = victim->second->estimatedOwnedBytes() + estimatePlanStructuralBytes(victim->second);
        size_t victimCost = (victimBytes > 0) ? victimBytes : kBytesPerPlanEstimate;

        DSP_DIAG(MEMORY, "PLAN_CACHE evict LRU (memory budget %.1f%% of %zuMB total, cache=%zuMB, budget=%zuMB): "
                 "outputSetHash=%llu phCount=%lld contentHash=0x%016llx planBytes=%zuMB",
                 fraction * 100.0f,
                 totalDeviceMem / (1024 * 1024),
                 totalCacheBytes / (1024 * 1024),
                 budgetBytes / (1024 * 1024),
                 (unsigned long long)victim->first.outputSetHash,
                 (long long)victim->first.phCount,
                 (unsigned long long)victim->first.phShapeContentHash,
                 victimCost / (1024 * 1024));
        totalCacheBytes = (totalCacheBytes > victimCost) ? (totalCacheBytes - victimCost) : 0;
        NativeDynamicShapePlan* plan = victim->second;
        judgePlanCaptureChurn(victim->first, plan, true);
        map_.erase(victim->first);
        lru_.erase(victim);
        victims.push_back(plan);
      }
    }
  }

  return victims;
}

}  // namespace graph
}  // namespace sd
