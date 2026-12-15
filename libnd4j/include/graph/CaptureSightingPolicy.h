/* ******************************************************************************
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

#ifndef LIBND4J_CAPTURE_SIGHTING_POLICY_H
#define LIBND4J_CAPTURE_SIGHTING_POLICY_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace sd {
namespace graph {

/**
 * Adaptive capture sighting-threshold policy (churn protection).
 *
 * Models the step-graph sighting/backoff policy:
 *  - Each plan family `(outputSetHash, graphExecutionMode)` starts with
 *    `need = kLeastNeed` (1), so steady/non-churning workloads capture on their
 *    very first capture-eligible execution with zero extra latency.
 *  - When a plan with captured graphs is evicted or passivated after fewer than
 *    `kLowReplayCutoff` (2) replays, `judgeEviction()` bumps that family's
 *    `need` by +1 (up to `kMostNeed = 8`). Transient/one-off shapes then run
 *    plain until a shape has been seen `need` times, avoiding capture thrashing.
 *  - When a plan achieves `>= kHealthyReplayCutoff` (8) replays (on eviction or
 *    reported live), `need` steps back down by -1 toward `kLeastNeed`.
 */
class CaptureSightingPolicy {
 public:
  static constexpr uint8_t  kLeastNeed           = 1u;
  static constexpr uint8_t  kMostNeed            = 8u;
  static constexpr uint64_t kLowReplayCutoff     = 2u;
  static constexpr uint64_t kHealthyReplayCutoff = 8u;
  static constexpr size_t   kSeenRingSize        = 256u;
  static constexpr size_t   kMaxFamilies         = 256u;

  struct FamilyStats {
    uint8_t  need          = kLeastNeed;
    uint64_t evictions     = 0u;
    uint64_t lowReplayHits = 0u;
    uint64_t healthyHits   = 0u;
    uint64_t deferredCount = 0u;
    uint64_t admittedCount = 0u;
  };

  static CaptureSightingPolicy& instance() {
    static CaptureSightingPolicy policy;
    return policy;
  }

  static uint64_t familyKey(uint64_t outputSetHash, int graphExecutionMode) noexcept {
    uint64_t h = outputSetHash ^ 0x9e3779b97f4a7c15ULL;
    h ^= static_cast<uint64_t>(graphExecutionMode) * 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
  }

  uint8_t needForFamily(uint64_t famKey) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = families_.find(famKey);
    return (it != families_.end()) ? it->second.need : kLeastNeed;
  }

  void bindPlanFamily(const void* plan, uint64_t famKey) {
    if (plan == nullptr) return;
    std::lock_guard<std::mutex> lock(mutex_);
    planToFamily_[plan] = famKey;
  }

  void unbindPlanFamily(const void* plan) {
    if (plan == nullptr) return;
    std::lock_guard<std::mutex> lock(mutex_);
    planToFamily_.erase(plan);
  }

  uint64_t familyKeyForPlan(const void* plan, uint64_t fallbackKey = 0u) const {
    if (plan == nullptr) return fallbackKey;
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = planToFamily_.find(plan);
    return (it != planToFamily_.end()) ? it->second : fallbackKey;
  }

  /**
   * Returns true if `(famKey, shapeKey)` has reached its family's capture
   * sighting threshold and should proceed with graph capture. When returning
   * true after counting sightings, forgets the sighting slot so future
   * re-captures start clean.
   */
  bool admitCapture(uint64_t famKey, uint64_t shapeKey) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = families_.find(famKey);
    const uint8_t need = (it != families_.end()) ? it->second.need : kLeastNeed;
    if (need <= 1u) {
      if (it != families_.end()) ++it->second.admittedCount;
      return true;
    }

    const uint64_t combined = famKey ^ (shapeKey * 0x9e3779b97f4a7c15ULL);
    for (auto& slot : seen_) {
      if (slot.active && slot.key == combined) {
        if (slot.count < 255u) ++slot.count;
        if (slot.count >= need) {
          slot = SeenSlot{};
          ++it->second.admittedCount;
          return true;
        }
        ++it->second.deferredCount;
        return false;
      }
    }

    seen_[seenCursor_] = SeenSlot{combined, 1u, true};
    seenCursor_ = (seenCursor_ + 1u) % kSeenRingSize;
    ++it->second.deferredCount;
    return false;
  }

  /**
   * Called when a cached plan carrying at least one captured graph leaves the
   * cache (eviction or passivation). Adjusts `need` based on whether the
   * capture paid off in replays. Returns the updated `need`.
   */
  uint8_t judgeEviction(uint64_t famKey, uint64_t replaysSinceCapture, bool hadCapture) {
    if (!hadCapture) return needForFamily(famKey);
    std::lock_guard<std::mutex> lock(mutex_);
    FamilyStats& st = getOrCreateFamilyLocked(famKey);
    ++st.evictions;
    if (replaysSinceCapture < kLowReplayCutoff) {
      ++st.lowReplayHits;
      if (st.need < kMostNeed) ++st.need;
    } else if (replaysSinceCapture >= kHealthyReplayCutoff) {
      ++st.healthyHits;
      if (st.need > kLeastNeed) --st.need;
    }
    return st.need;
  }

  /**
   * Called when an active plan reaches healthy replay volume so backed-off
   * families can recover without waiting for an eviction.
   */
  uint8_t recordHealthyReplays(uint64_t famKey, uint64_t replaysSinceCapture) {
    if (replaysSinceCapture < kHealthyReplayCutoff) return needForFamily(famKey);
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = families_.find(famKey);
    if (it == families_.end()) return kLeastNeed;
    ++it->second.healthyHits;
    if (it->second.need > kLeastNeed) --it->second.need;
    return it->second.need;
  }

  FamilyStats statsForFamily(uint64_t famKey) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = families_.find(famKey);
    return (it != families_.end()) ? it->second : FamilyStats{};
  }

  void reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    families_.clear();
    planToFamily_.clear();
    seen_.fill(SeenSlot{});
    seenCursor_ = 0u;
  }

 private:
  struct SeenSlot {
    uint64_t key    = 0u;
    uint8_t  count  = 0u;
    bool     active = false;
  };

  FamilyStats& getOrCreateFamilyLocked(uint64_t famKey) {
    auto it = families_.find(famKey);
    if (it != families_.end()) return it->second;
    if (families_.size() >= kMaxFamilies) {
      // Bound metadata footprint cleanly.
      families_.erase(families_.begin());
    }
    return families_[famKey];
  }

  mutable std::mutex mutex_;
  std::unordered_map<uint64_t, FamilyStats> families_;
  std::unordered_map<const void*, uint64_t> planToFamily_;
  std::array<SeenSlot, kSeenRingSize> seen_{};
  size_t seenCursor_ = 0u;
};

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_CAPTURE_SIGHTING_POLICY_H
