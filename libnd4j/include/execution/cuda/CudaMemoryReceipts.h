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

#ifndef LIBND4J_CUDA_MEMORY_RECEIPTS_H
#define LIBND4J_CUDA_MEMORY_RECEIPTS_H

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#ifdef SD_CUDA
#include <cuda_runtime.h>
#endif

namespace sd {
namespace cuda {

/**
 * Per-process CUDA logical buffer usage & structured phase-interval receipts.
 *
 * Tracks live device and pinned-host buffer bytes along with interval high-water
 * marks (`devicePeakBytes`, `hostPeakBytes`). `takeUsage(true)` atomically
 * returns the completed interval snapshot and resets both peaks to current live
 * bytes under the same mutex with zero CUDA API calls and zero device sync.
 */
class CudaMemoryReceipts {
 public:
  enum class Phase : uint8_t {
    LOAD_BEGIN = 0,
    LOAD_END = 1,
    CLEANUP_BEGIN = 2,
    CLEANUP_END = 3,
    RESET = 4
  };

  struct UsageSnapshot {
    uint64_t deviceLiveBytes = 0u;
    uint64_t devicePeakBytes = 0u;
    uint64_t hostLiveBytes = 0u;
    uint64_t hostPeakBytes = 0u;
    uint64_t quarantinedHostBytes = 0u;
    uint64_t quarantinedHostCount = 0u;
  };

  static CudaMemoryReceipts& instance() {
    static CudaMemoryReceipts receipts;
    return receipts;
  }

  static bool receiptsEnvEnabled() {
    const char* env = std::getenv("ND4J_CUDA_MEMORY_RECEIPTS");
    return env != nullptr && (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0);
  }

  static const char* phaseName(Phase p) noexcept {
    switch (p) {
      case Phase::LOAD_BEGIN:    return "load_begin";
      case Phase::LOAD_END:      return "load_end";
      case Phase::CLEANUP_BEGIN: return "cleanup_begin";
      case Phase::CLEANUP_END:   return "cleanup_end";
      case Phase::RESET:         return "reset";
      default:                   return "unknown";
    }
  }

  void recordDeviceAlloc(uint64_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    deviceLiveBytes_ += bytes;
    if (deviceLiveBytes_ > devicePeakBytes_) devicePeakBytes_ = deviceLiveBytes_;
  }

  void recordDeviceFree(uint64_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    deviceLiveBytes_ = (bytes <= deviceLiveBytes_) ? (deviceLiveBytes_ - bytes) : 0u;
  }

  void recordHostAlloc(uint64_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    hostLiveBytes_ += bytes;
    if (hostLiveBytes_ > hostPeakBytes_) hostPeakBytes_ = hostLiveBytes_;
  }

  void recordHostFree(uint64_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    hostLiveBytes_ = (bytes <= hostLiveBytes_) ? (hostLiveBytes_ - bytes) : 0u;
  }

  void setQuarantineStats(uint64_t bytes, uint64_t count) {
    std::lock_guard<std::mutex> lock(mutex_);
    quarantinedHostBytes_ = bytes;
    quarantinedHostCount_ = count;
  }

  /**
   * Atomically snapshot live and peak counters; if `resetPeak` is true, resets
   * both interval peaks to their current live counts under the same lock while
   * returning the completed interval's peak in the returned snapshot.
   */
  UsageSnapshot takeUsage(bool resetPeak) {
    std::lock_guard<std::mutex> lock(mutex_);
    UsageSnapshot snap{
        deviceLiveBytes_,
        devicePeakBytes_,
        hostLiveBytes_,
        hostPeakBytes_,
        quarantinedHostBytes_,
        quarantinedHostCount_};
    if (resetPeak) {
      devicePeakBytes_ = deviceLiveBytes_;
      hostPeakBytes_ = hostLiveBytes_;
    }
    return snap;
  }

  std::string formatReceiptJson(int rank, Phase phase, bool resetPeak, const UsageSnapshot& snap) const {
    const auto nowNs = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now().time_since_epoch())
                           .count();
    std::ostringstream os;
    os << "{\"tag\":\"DSP_MEMORY_RECEIPT\""
       << ",\"rank\":" << rank
       << ",\"phase\":\"" << phaseName(phase) << "\""
       << ",\"reset\":" << (resetPeak ? "true" : "false")
       << ",\"monotonic_ns\":" << nowNs
       << ",\"device_live_bytes\":" << snap.deviceLiveBytes
       << ",\"device_peak_bytes\":" << snap.devicePeakBytes
       << ",\"host_live_bytes\":" << snap.hostLiveBytes
       << ",\"host_peak_bytes\":" << snap.hostPeakBytes
       << ",\"quarantined_host_bytes\":" << snap.quarantinedHostBytes
       << ",\"quarantined_host_count\":" << snap.quarantinedHostCount
       << "}";
    return os.str();
  }

  void resetForTest() {
    std::lock_guard<std::mutex> lock(mutex_);
    deviceLiveBytes_ = 0u;
    devicePeakBytes_ = 0u;
    hostLiveBytes_ = 0u;
    hostPeakBytes_ = 0u;
    quarantinedHostBytes_ = 0u;
    quarantinedHostCount_ = 0u;
  }

 private:
  mutable std::mutex mutex_;
  uint64_t deviceLiveBytes_ = 0u;
  uint64_t devicePeakBytes_ = 0u;
  uint64_t hostLiveBytes_ = 0u;
  uint64_t hostPeakBytes_ = 0u;
  uint64_t quarantinedHostBytes_ = 0u;
  uint64_t quarantinedHostCount_ = 0u;
};

/**
 * Process-wide bounded custody & quarantine for async/pinned H2D copy sources.
 *
 * Enforces a hard ceiling (1 GiB / 4096 owners). If completion verification of
 * a pinned host buffer fails (e.g. a stream/event wait returns an error), the
 * buffer is moved to quarantine instead of calling cudaFreeHost while a GPU
 * operation may still read it. Quarantine entries are only released once a
 * subsequent wait on their stream/context succeeds.
 */
class CudaCopySourceCustody {
 public:
  static constexpr uint64_t kMaxCustodyBytes = 1024ULL * 1024ULL * 1024ULL;  // 1 GiB
  static constexpr size_t   kMaxCustodyOwners = 4096u;

  struct QuarantinedEntry {
    void*    ptr    = nullptr;
    uint64_t bytes  = 0u;
    void*    stream = nullptr;
    std::function<void(void*)> releaser;
  };

  static CudaCopySourceCustody& instance() {
    static CudaCopySourceCustody custody;
    return custody;
  }

  /**
   * Quarantine a pinned host source whose completion could not be proven.
   * Returns false (fail-closed, never evicting an existing quarantined source)
   * if process-wide custody limits would be exceeded.
   */
  bool quarantinePinned(void* ptr, uint64_t bytes, void* stream,
                        std::function<void(void*)> releaser) {
    if (ptr == nullptr) return true;
    std::lock_guard<std::mutex> lock(mutex_);
    if (quarantined_.size() >= kMaxCustodyOwners ||
        totalBytes_ + bytes > kMaxCustodyBytes) {
      return false;
    }
    quarantined_.push_back(QuarantinedEntry{ptr, bytes, stream, std::move(releaser)});
    totalBytes_ += bytes;
    CudaMemoryReceipts::instance().setQuarantineStats(totalBytes_, quarantined_.size());
    return true;
  }

  /**
   * Reap quarantined entries associated with `stream` (or all entries when
   * `stream == nullptr`) after the caller has proven stream/context completion.
   */
  size_t reapAfterProvenWait(void* stream) {
    std::vector<QuarantinedEntry> toRelease;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto it = quarantined_.begin();
      while (it != quarantined_.end()) {
        if (stream == nullptr || it->stream == stream) {
          totalBytes_ = (it->bytes <= totalBytes_) ? (totalBytes_ - it->bytes) : 0u;
          toRelease.push_back(std::move(*it));
          it = quarantined_.erase(it);
        } else {
          ++it;
        }
      }
      CudaMemoryReceipts::instance().setQuarantineStats(totalBytes_, quarantined_.size());
    }
    for (auto& entry : toRelease) {
      if (entry.releaser && entry.ptr != nullptr) {
        entry.releaser(entry.ptr);
      }
    }
    return toRelease.size();
  }

  uint64_t quarantinedBytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return totalBytes_;
  }

  size_t quarantinedCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return quarantined_.size();
  }

 private:
  mutable std::mutex mutex_;
  std::vector<QuarantinedEntry> quarantined_;
  uint64_t totalBytes_ = 0u;
};

}  // namespace cuda
}  // namespace sd

#endif  // LIBND4J_CUDA_MEMORY_RECEIPTS_H
