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

#ifndef LIBND4J_VULKAN_HAZARD_TRACKER_H
#define LIBND4J_VULKAN_HAZARD_TRACKER_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sd {
namespace graph {

/**
 * Byte-range RAW / WAR / WAW hazard tracker for Vulkan compute command buffer
 * recording.
 *
 * Tracks half-open byte intervals [start, end) per buffer handle that earlier
 * dispatches in the current command buffer have read or written since the last
 * ordering barrier. Two dispatches touching disjoint slices of the same
 * VkBuffer (e.g., views into a colored or suballocated buffer) run concurrently
 * without a barrier; overlapping intervals emit:
 *   - RAW / WAW -> full compute write->read|write memory barrier (clears both
 *                  read and write sets, because all earlier compute writes are
 *                  made available and visible at once).
 *   - WAR only  -> execution-only barrier (clears read set; earlier writes stay
 *                  tracked because no cache flush/invalidate occurred).
 *
 * Bounded capacity prevents quadratic scans on very large segments: once either
 * list hits its cap, `full_` flips true and the next dispatch conservatively
 * emits a full memory barrier and resets the tracker.
 */
class VulkanHazardTracker {
 public:
  struct Range {
    uint64_t buffer = 0;
    uint64_t start  = 0;
    uint64_t end    = 0;

    bool overlaps(const Range& other) const noexcept {
      return buffer != 0 && buffer == other.buffer &&
             start < other.end && other.start < end;
    }
  };

  enum class BarrierKind : uint8_t {
    NONE       = 0,  // No conflict: dispatch may overlap earlier dispatches.
    EXECUTION  = 1,  // WAR only: execution dependency suffices (no cache op).
    MEMORY     = 2   // RAW / WAW / capacity overflow: full compute memory barrier.
  };

  static constexpr size_t kMaxWritten = 256;
  static constexpr size_t kMaxRead    = 1024;

  void clear() noexcept {
    written_.clear();
    read_.clear();
    full_ = false;
  }

  bool empty() const noexcept {
    return written_.empty() && read_.empty() && !full_;
  }

  /**
   * Determine what barrier a dispatch reading `reads` and writing `writes`
   * requires against dispatches recorded since the last barrier, then update
   * the tracked sets to include this dispatch.
   */
  BarrierKind checkAndRecord(const std::vector<Range>& reads,
                             const std::vector<Range>& writes) {
    BarrierKind barrier = classify(reads, writes);

    if (barrier == BarrierKind::MEMORY) {
      clear();
      ++memoryBarriers_;
    } else if (barrier == BarrierKind::EXECUTION) {
      read_.clear();
      ++executionBarriers_;
    } else {
      ++elidedBarriers_;
    }

    appendRanges(reads, writes);
    return barrier;
  }

  /** Pure query without mutating tracked state. */
  BarrierKind classify(const std::vector<Range>& reads,
                       const std::vector<Range>& writes) const noexcept {
    if (full_) return BarrierKind::MEMORY;

    for (const Range& r : reads) {
      if (hits(written_, r)) return BarrierKind::MEMORY;
    }
    bool war = false;
    for (const Range& w : writes) {
      if (hits(written_, w)) return BarrierKind::MEMORY;
      if (!war && hits(read_, w)) war = true;
    }
    return war ? BarrierKind::EXECUTION : BarrierKind::NONE;
  }

  uint64_t memoryBarriers() const noexcept { return memoryBarriers_; }
  uint64_t executionBarriers() const noexcept { return executionBarriers_; }
  uint64_t elidedBarriers() const noexcept { return elidedBarriers_; }
  bool isFull() const noexcept { return full_; }

 private:
  static bool hits(const std::vector<Range>& tracked, const Range& r) noexcept {
    if (r.buffer == 0 || r.start >= r.end) return false;
    for (const Range& t : tracked) {
      if (t.overlaps(r)) return true;
    }
    return false;
  }

  void appendRanges(const std::vector<Range>& reads,
                    const std::vector<Range>& writes) {
    size_t validReads = 0;
    for (const Range& r : reads) {
      if (r.buffer != 0 && r.start < r.end) ++validReads;
    }
    size_t validWrites = 0;
    for (const Range& w : writes) {
      if (w.buffer != 0 && w.start < w.end) ++validWrites;
    }

    if (read_.size() + validReads > kMaxRead ||
        written_.size() + validWrites > kMaxWritten) {
      full_ = true;
      return;
    }
    for (const Range& r : reads) {
      if (r.buffer != 0 && r.start < r.end) read_.push_back(r);
    }
    for (const Range& w : writes) {
      if (w.buffer != 0 && w.start < w.end) written_.push_back(w);
    }
  }

  std::vector<Range> written_;
  std::vector<Range> read_;
  bool full_ = false;
  uint64_t memoryBarriers_ = 0;
  uint64_t executionBarriers_ = 0;
  uint64_t elidedBarriers_ = 0;
};

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_VULKAN_HAZARD_TRACKER_H
