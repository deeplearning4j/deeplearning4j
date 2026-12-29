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

#ifndef LIBND4J_NATIVE_PLAN_CACHE_H
#define LIBND4J_NATIVE_PLAN_CACHE_H

#include <system/common.h>
#include <graph/NativeDynamicShapePlan.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sd {
namespace graph {

/**
 * LRU cache keyed by (outputSetHash, content-hash of ALL external input shape-info buffers).
 * The key hashes the actual shape-info CONTENTS (rank, dims, strides, dtype) rather
 * than pointer addresses, so arrays with the same shape but different allocations
 * produce the same key. All externals (placeholders, variables, constants) are included
 * so that any shape change (KV cache growth, mask resize) dispatches to a different plan.
 *
 * Budget policy (both enforced on every insert):
 *   1. Hard cap:    lru_.size() > DspConfig::planCacheMaxPlans()  → evict LRU until satisfied.
 *   2. Memory soft: estimated cache footprint > planCacheBudgetFraction * totalDeviceMem
 *      → passivate/evict LRU plans until under budget. NativeDynamicShapePlan reports
 *      owned arrays, compiled artifacts, and replay/capture/cuBLAS workspaces; the flat
 *      kBytesPerPlanEstimate is used only while a plan reports no retained bytes.
 *
 * Ownership: the cache owns every NativeDynamicShapePlan* it stores and deletes them on
 * eviction or destruction.
 *
 * Thread-safety: all public methods are guarded by an internal mutex.
 */
class SD_LIB_EXPORT NativePlanCache {
 public:
  // -------------------------------------------------------------------------
  // Key type — content-based (not pointer-based)
  // -------------------------------------------------------------------------
  struct Key {
    uint64_t outputSetHash;
    // Content hash of ALL external input shape-info buffers (placeholders + variables).
    // Built by hashShapeInfoContents() from the actual rank/dims/strides/dtype data.
    // Any external shape change (KV cache growth, mask resize) produces a different key.
    uint64_t phShapeContentHash;
    // Number of external inputs (for equality disambiguation).
    sd::LongType phCount;
    // GraphExecutionMode — each mode gets its own plan (one flow, no reclassification).
    int graphExecutionMode;
    // Thread isolation: each thread gets its own plan instance so that mutable
    // execution state (outputSlots_, staging buffers, segment lifecycle) is never
    // shared across concurrent sd.output() calls.  The plan structure (slots,
    // segment definitions) is re-deserialized from the cached bytes — this is
    // cheap (~µs) and avoids adding synchronization to the hot execution path.
    uint64_t threadId = 0;
    // FNV-1a over the FULL serialized plan bytes — exact structural identity.
    // Without it, two DIFFERENT graphs that happen to share the same sorted
    // output-name set, placeholder shape contents, count, mode, and thread
    // collide and serve each other's plans (observed cross-test: a 3-external
    // 'b'-input plan served to longViewChain → "missing external input 'b'").
    // Hashed once per dispatchNativePlan call (plan acquire / shape change),
    // never on the per-exec hot path.
    uint64_t planContentHash = 0;
    // ADR-0168 DispatchEpoch fingerprint (sd::config::DispatchEpoch::
    // fingerprint(): FNV-1a of the current VALUES of the routing policy, the
    // numerics permissions, the helper configuration and the Triton compile
    // scope) at plan-acquire time. The serialized plan bytes above encode
    // only the SameDiff graph, never those inputs -- two configurations can
    // serialize identically and still need DIFFERENT compiled segments
    // (buildSegments()'s routingPolicyBoundary, per-slot candidate filter,
    // numerics-gated mapping resolution). Without this field a change made
    // after a plan was first compiled would silently keep serving the stale
    // cached plan instead of recompiling under the new value. It replaces the
    // ADR-0167 routingPolicyGeneration, which covered only the routing policy.
    uint64_t dispatchFingerprint = 0;

    bool operator==(const Key& o) const {
      return outputSetHash == o.outputSetHash
          && phShapeContentHash == o.phShapeContentHash
          && phCount == o.phCount
          && graphExecutionMode == o.graphExecutionMode
          && threadId == o.threadId
          && planContentHash == o.planContentHash
          && dispatchFingerprint == o.dispatchFingerprint;
    }
  };

  struct KeyHasher {
    size_t operator()(const Key& k) const noexcept {
      size_t h = std::hash<uint64_t>{}(k.outputSetHash);
      h ^= std::hash<uint64_t>{}(k.phShapeContentHash) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      h ^= std::hash<sd::LongType>{}(k.phCount) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      h ^= std::hash<int>{}(k.graphExecutionMode) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      h ^= std::hash<uint64_t>{}(k.threadId) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      h ^= std::hash<uint64_t>{}(k.planContentHash) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      h ^= std::hash<uint64_t>{}(k.dispatchFingerprint) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      return h;
    }
  };

  /**
   * Hash the contents of an array of shape-info pointers. Reads the actual
   * rank/dims/strides/dtype from each buffer to produce a stable content hash
   * that is independent of pointer addresses.
   */
  static uint64_t hashShapeInfoContents(sd::LongType** ptrs, sd::LongType count);

  // -------------------------------------------------------------------------
  // Shutdown guard
  // -------------------------------------------------------------------------

  /**
   * Mark the plan cache subsystem as shutting down.  When set, unpinPlan()
   * and evictIfOverBudgetLocked() skip plan deletion entirely — the OS
   * reclaims all memory on process exit.  This prevents SIGSEGV from CUDA
   * API calls (cudaStreamDestroy, cudaFree, cudaGraphExecDestroy) racing
   * with JVM shutdown tearing down the CUDA context.
   *
   * Called from the JVM shutdown hook via setPlanCacheShutdownInProgress().
   */
  static void setShutdownInProgress(bool inProgress);
  static bool isShutdownInProgress();

  /**
   * Process-wide soft/hard byte budget for NativePlanCache instances (0 = auto).
   * Configurable from Java via -Dnd4j.samediff.maxCacheBytes or ND4J_SAMEDIFF_MAX_CACHE_BYTES.
   * When non-zero, overrides the raw fraction * systemFreeMemory heuristic so CPU
   * runs under bounded maxPhysicalBytes never accumulate unbounded plans.
   */
  static void setGlobalMaxCacheBytes(size_t maxBytes);
  static size_t globalMaxCacheBytes();

  // -------------------------------------------------------------------------
  // Construction / destruction
  // -------------------------------------------------------------------------
  NativePlanCache();
  ~NativePlanCache();

  // Non-copyable, non-movable: owns raw pointers and carries a mutex.
  NativePlanCache(const NativePlanCache&) = delete;
  NativePlanCache& operator=(const NativePlanCache&) = delete;
  NativePlanCache(NativePlanCache&&) = delete;
  NativePlanCache& operator=(NativePlanCache&&) = delete;

  // -------------------------------------------------------------------------
  // Public API
  // -------------------------------------------------------------------------

  /**
   * Lookup `key`.  If found, promote to MRU position and return the stored plan.
   * If not found, call `factory()` to create a new plan, insert it at MRU, run
   * budget enforcement (evictIfOverBudgetLocked), then return the new plan.
   *
   * A cache miss acquires the initial borrower lease. A cache hit acquires an
   * additional lease only when acquireLease is true. Each lease protects the
   * plan from eviction until one matching unpinPlan() call releases it.
   *
   * Returns the plan pointer (owned by the cache).  Returns nullptr only if
   * `factory()` itself returns nullptr.
   *
   * @param acquireLease true to acquire an additional borrower lease on a
   *        cache hit; cache misses always acquire the initial lease.
   */
  NativeDynamicShapePlan* getOrInsert(
      const Key& key,
      const std::function<NativeDynamicShapePlan*()>& factory,
      bool acquireLease = true);

  /**
   * Acquire one independent eviction-protection lease for a resident plan.
   * Validates membership by pointer equality under the cache mutex without
   * dereferencing plan. Rejects null/nonmembers, shutdown, clear-pending caches,
   * and lease-count overflow. Does not dispatch, reactivate, reorder the LRU,
   * or modify any plan resources (including passivated plans).
   * Each successful retain requires one matching unpinPlan(). The cache must
   * remain alive throughout the lease; this does not protect executor-owned
   * resources from retirement or synchronize plan execution.
   */
  bool retainPlan(NativeDynamicShapePlan* plan);

  /**
   * Unpin a plan that was previously returned by getOrInsert() or retained.
   * Once unpinned, the plan becomes eligible for LRU eviction.
   * Safe to call with nullptr or a plan not in the cache (no-op). One call
   * releases one borrower lease; the plan becomes evictable only at zero.
   */
  void unpinPlan(NativeDynamicShapePlan* plan);

  /**
   * Remove and delete every plan no borrower leases. Leased plans stay until their last
   * lease is released, which then deletes them; meanwhile no new lease is granted.
   */
  void clear();

  /**
   * Owner-gone teardown. The Java SameDiff that owns this cache is unreachable,
   * so every borrower (session executors, parked plans, execution bindings) is
   * unreachable with it and can never use or unpin its raw plan handles again.
   * Drops every remaining lease, then runs clear() so each plan is released and
   * deleted through the normal releaseGpuIntermediates() + destructor path
   * (graphs, owned arrays, capture arenas, cuBLAS workspaces).
   *
   * During clear(), marks this thread's plan teardowns as belonging to a
   * collected owner (setPlanTeardownForCollectedOwner): the collected graph's
   * arrays may be concurrently freed by other deallocator threads, so the
   * migration path skips every buffer that is not pin-proven instead of
   * dereferencing a possibly-freed one.
   *
   * Never call this while a live executor may still hold a lease: that is what
   * clear() and unpinPlan() are for.
   *
   * @return number of leases that were dropped
   */
  size_t releaseOrphanedLeasesAndClear();

  /** Current number of cached entries. */
  size_t size() const;

  /** Current number of pinned (eviction-protected) plans. */
  size_t pinnedCount() const;

  /**
   * Passivate unpinned plans, trim pooled buffers, and evict LRU unpinned plans
   * until estimated total owned bytes <= targetMaxBytes (0 evicts all unpinned plans).
   * Deletes evicted plans outside the cache mutex. Returns estimated bytes reclaimed.
   */
  size_t trimUnpinned(size_t targetMaxBytes);

  /**
   * Total estimated native bytes currently held by plans in this cache
   * (including owned arrays, compiled artifacts, workspaces, and structural metadata).
   */
  size_t estimatedTotalOwnedBytes() const;

 private:
  // LRU list: front = most-recently-used, back = least-recently-used.
  using Entry    = std::pair<Key, NativeDynamicShapePlan*>;
  using LruList  = std::list<Entry>;
  using ListIter = LruList::iterator;

  mutable std::mutex mutex_;
  LruList lru_;
  std::unordered_map<Key, ListIter, KeyHasher> map_;

  // Borrower lease counts per cached plan. Eviction skips every plan with a
  // non-zero count; one unpin releases exactly one borrower lease.
  std::unordered_map<NativeDynamicShapePlan*, size_t> pinCounts_;
  bool clearPending_ = false;

  // Process-global shutdown flag. Set from the JVM shutdown hook. The mutex
  // serializes the flag transition with cache teardown so shutdown cannot begin
  // between the safety check and CUDA resource destruction.
  static std::atomic<bool> shutdownInProgress_;
  static std::mutex shutdownMutex_;
  static std::atomic<size_t> globalMaxCacheBytes_;

  /**
   * Collect LRU entries that exceed the hard-count cap and memory-fraction
   * soft cap.  Skips pinned plans.  Returns victims WITHOUT deleting them;
   * callers must delete outside the mutex to avoid running CUDA teardown
   * (platformFreePlanResources) under the cache lock.
   *
   * Must be called with mutex_ already held.
   */
  std::vector<NativeDynamicShapePlan*> evictIfOverBudgetLocked();

  // Fallback per-plan estimate used before a new/cold plan has allocated retained
  // arrays, compiled artifacts, or replay workspaces.
  static constexpr size_t kBytesPerPlanEstimate = 64ULL * 1024 * 1024;  // 64 MiB
};

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_NATIVE_PLAN_CACHE_H
