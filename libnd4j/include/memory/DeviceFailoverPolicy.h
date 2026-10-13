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
// Backend-neutral device-memory failover policy.
//
// One out-of-memory policy for every device backend's memory pool (CUDA's
// CudaMemoryPool::allocateFailover is the reference; the Vulkan pool reuses the
// same policy). A backend supplies only its device probes and its allocation
// primitives; this header owns:
//   - the failover reason naming and BEGIN diagnostics,
//   - candidate admission (10% margin + per-device failover floor),
//   - candidate collection over every other device (never the requesting
//     device, never an excluded device, never device-0 special-cased, non-peer
//     devices NOT blocked) and ordering (peers first, then most free memory),
//   - the memory-pressure event handed to the registered callback,
//   - the host-memory fallback limit check (MemoryCounter HOST group plus the
//     host-fallback byte limit) and its messages,
//   - the CHOSEN diagnostics for each fallback placement.
// Every diagnostic takes the calling pool's prefix, so the emitted text is the
// same as when this logic lived inline in CudaMemoryPool.cu.
//
// Header-only on purpose: memory/impl/*.cpp is globbed per backend and a new
// translation unit would need a CMake reconfigure of every build dir.
//

#ifndef LIBND4J_DEVICE_FAILOVER_POLICY_H
#define LIBND4J_DEVICE_FAILOVER_POLICY_H

#include <memory/DeviceFailoverTypes.h>
#include <memory/MemoryCounter.h>
#include <memory/MemoryType.h>
#include <graph/DspDiagnostics.h>
#include <helpers/logger.h>
#include <system/Environment.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace sd {
namespace memory {

// Reason attached to every failover diagnostic. skipSameDeviceRetry=true is the
// proactive (soft-limit / budget) route; false is a failed primary allocation.
inline const char* failoverReasonName(bool skipSameDeviceRetry) {
  return skipSameDeviceRetry ? "proactive-or-budget" : "primary-allocation-failed";
}

inline bool failoverVerboseLogging() {
  return DSP_DIAG_ENABLED(MEMORY) || sd::Environment::getInstance().isVerbose();
}

inline void logFailoverBegin(const char* who, const char* failoverReason, int currentDeviceId,
                             size_t size, bool skipSameDeviceRetry, const void* consumerStream) {
  DSP_DIAG(MEMORY,
           "ALLOCATE_FAILOVER_BEGIN: reason=%s currentDevice=%d requestedBytes=%zu skipSameDeviceRetry=%d consumerStream=%p",
           failoverReason, currentDeviceId, size, (int)skipSameDeviceRetry, consumerStream);
  if (failoverVerboseLogging()) {
    sd_printf("%s: BEGIN reason=%s currentDevice=%d requested=%zu bytes "
              "skipSameDeviceRetry=%d consumerStream=%p\n",
              who, failoverReason, currentDeviceId, size, (int)skipSameDeviceRetry, consumerStream);
  } else {
    sd_debug("%s: %s on device %d for %zu bytes\n", who,
             skipSameDeviceRetry ? "Proactive soft-limit failover" : "Primary allocation failed",
             currentDeviceId, size);
  }
}

inline void logFailoverCandidateSkip(int deviceId, const char* reason) {
  DSP_DIAG(MEMORY, "ALLOCATE_FAILOVER_CANDIDATE_SKIP: device=%d reason=%s", deviceId, reason);
}

// Free memory a device must keep after a failover allocation lands on it: the
// larger of 5% of the device or kFailoverFloorMinBytes. A failover allocation
// must never strand the target device (CUDA leaves ~600-800MB unreserveable per
// device for library workspaces, module loads and driver scratch; draining past
// that produced 'cuBLAS handle creation failed [3]' cascades, fpna capture
// 2026-09-22, dev1 driven to 10MB free).
inline size_t failoverFloorBytes(size_t totalMem) {
  size_t floorBytes = totalMem / 20;  // 5% of the device
  if (floorBytes < kFailoverFloorMinBytes) floorBytes = kFailoverFloorMinBytes;
  return floorBytes;
}

// Admit device d as a failover candidate when it has the request plus a 10%
// margin free AND keeps its failover floor afterwards. Emits the skip
// diagnostic otherwise. Returns true when admitted.
inline bool admitFailoverCandidate(std::vector<FailoverCandidate>& candidates, int d, size_t freeMem,
                                   size_t totalMem, size_t size, bool isPeer) {
  if (freeMem > size * 1.1) {  // 10% margin
    const size_t floorBytes = failoverFloorBytes(totalMem);
    if (freeMem - size >= floorBytes) {
      candidates.push_back({d, freeMem, isPeer});
      return true;
    }
    DSP_DIAG(MEMORY,
             "ALLOCATE_FAILOVER_CANDIDATE_SKIP: device=%d reason=failover-floor freeMB=%zu totalMB=%zu requestedBytes=%zu floorMB=%zu peer=%d",
             d, freeMem / (1024*1024), totalMem / (1024*1024), size, floorBytes / (1024*1024), (int)isPeer);
    return false;
  }
  DSP_DIAG(MEMORY,
           "ALLOCATE_FAILOVER_CANDIDATE_SKIP: device=%d reason=insufficient-free freeMB=%zu totalMB=%zu requestedBytes=%zu peer=%d",
           d, freeMem / (1024*1024), totalMem / (1024*1024), size, (int)isPeer);
  return false;
}

// Collect every OTHER device that can take `size` bytes. Non-peer devices are
// never blocked: the backend decides how a non-peer candidate is used.
//   isExcluded(d) -> bool                     : failover exclusion list
//   probe(d, freeMem&, totalMem&, isPeer&)    : backend probe (may trim d's
//       pool first); returns false when the device cannot be queried (the
//       probe emits its own backend-specific skip diagnostic).
template <typename IsExcludedFn, typename ProbeFn>
inline std::vector<FailoverCandidate> collectFailoverCandidates(int deviceCount, int maxDevices,
                                                                int currentDeviceId, size_t size,
                                                                IsExcludedFn&& isExcluded, ProbeFn&& probe) {
  std::vector<FailoverCandidate> candidates;
  for (int d = 0; d < deviceCount && d < maxDevices; d++) {
    if (d == currentDeviceId) {
      logFailoverCandidateSkip(d, "current-device");
      continue;
    }
    if (isExcluded(d)) {
      logFailoverCandidateSkip(d, "excluded");
      continue;
    }
    size_t freeMem = 0, totalMem = 0;
    bool isPeer = false;
    if (!probe(d, freeMem, totalMem, isPeer)) continue;
    admitFailoverCandidate(candidates, d, freeMem, totalMem, size, isPeer);
  }
  return candidates;
}

// Peer devices first (direct access), then by free memory descending.
inline void sortFailoverCandidates(std::vector<FailoverCandidate>& candidates) {
  std::sort(candidates.begin(), candidates.end(), [](const FailoverCandidate& a, const FailoverCandidate& b) {
    if (a.isPeer != b.isPeer) return a.isPeer > b.isPeer;  // peers first
    return a.freeMem > b.freeMem;
  });
}

// nonPeerLabel names how the backend uses a non-peer candidate
// (CUDA: "non-peer/managed").
inline void logFailoverCandidates(const char* who, const char* failoverReason, int currentDeviceId,
                                  int deviceCount, const std::vector<FailoverCandidate>& candidates,
                                  size_t size, const char* nonPeerLabel) {
  DSP_DIAG(MEMORY,
           "ALLOCATE_FAILOVER_CANDIDATES: reason=%s currentDevice=%d deviceCount=%d candidateCount=%zu requestedBytes=%zu",
           failoverReason, currentDeviceId, deviceCount, candidates.size(), size);
  if (failoverVerboseLogging()) {
    sd_printf("%s: candidates reason=%s currentDevice=%d "
              "deviceCount=%d candidateCount=%zu requested=%zu bytes\n",
              who, failoverReason, currentDeviceId, deviceCount, candidates.size(), size);
  }
  for (size_t rank = 0; rank < candidates.size(); rank++) {
    const auto& c = candidates[rank];
    DSP_DIAG(MEMORY,
             "ALLOCATE_FAILOVER_CANDIDATE: rank=%zu device=%d peer=%d freeMB=%zu requestedBytes=%zu",
             rank, c.id, (int)c.isPeer, c.freeMem / (1024*1024), size);
    if (failoverVerboseLogging()) {
      sd_printf("%s: candidate rank=%zu device=%d %s free=%zu MB requested=%zu bytes\n",
                who, rank, c.id, c.isPeer ? "peer" : nonPeerLabel, c.freeMem / (1024*1024), size);
    }
  }
}

inline MemoryPressureEvent makeMemoryPressureEvent(int currentDeviceId, size_t size, size_t currentFreeMem,
                                                   const std::vector<FailoverCandidate>& candidates) {
  MemoryPressureEvent event;
  event.requestedDeviceId = currentDeviceId;
  event.requestedSize = size;
  event.availableMemory = currentFreeMem;
  event.alternativeDeviceId = candidates.empty() ? -1 : candidates[0].id;
  event.isPeerAccessible = !candidates.empty() && candidates[0].isPeer;
  event.recommendedAction = candidates.empty() ?
    MemoryPressureEvent::Action::USE_PINNED_HOST :
    MemoryPressureEvent::Action::FAILOVER;
  return event;
}

// CHOSEN: the allocation landed on another (peer) device.
inline void logFailoverChosenPeerDevice(const char* who, const char* failoverReason, int currentDeviceId,
                                        int actualDeviceId, size_t size, size_t freeBefore) {
  DSP_DIAG(MEMORY,
           "ALLOCATE_FAILOVER_CHOSEN: reason=%s kind=peer-device requestedDevice=%d actualDevice=%d bytes=%zu freeBeforeMB=%zu",
           failoverReason, currentDeviceId, actualDeviceId, size, freeBefore / (1024*1024));
  if (failoverVerboseLogging()) {
    sd_printf("%s: CHOSEN kind=peer-device requestedDevice=%d actualDeviceId=%d "
              "bytes=%zu freeBefore=%zu MB\n",
              who, currentDeviceId, actualDeviceId, size, freeBefore / (1024*1024));
  }
}

// CHOSEN: a non-peer candidate had room, so the allocation is host-resident
// memory mapped for the REQUESTING device (the only residency both devices can
// stably use without peer access). kind names the backend mechanism.
inline void logFailoverChosenHostResident(const char* who, const char* failoverReason, const char* kind,
                                          int currentDeviceId, int candidateDeviceId, int actualDeviceId,
                                          size_t size, size_t freeBefore) {
  DSP_DIAG(MEMORY,
           "ALLOCATE_FAILOVER_CHOSEN: reason=%s kind=%s requestedDevice=%d candidateDevice=%d actualDevice=%d bytes=%zu freeBeforeMB=%zu",
           failoverReason, kind, currentDeviceId, candidateDeviceId, actualDeviceId, size, freeBefore / (1024*1024));
  if (failoverVerboseLogging()) {
    sd_printf("%s: CHOSEN kind=%s requestedDevice=%d "
              "candidateDevice=%d actualDeviceId=%d bytes=%zu freeBefore=%zu MB\n",
              who, kind, currentDeviceId, candidateDeviceId, actualDeviceId, size, freeBefore / (1024*1024));
  }
}

enum class HostFallbackVerdict {
  ALLOWED,
  HOST_LIMIT_EXCEEDED,    // MemoryCounter HOST group + host fallback + request > host limit
  PINNED_LIMIT_EXCEEDED   // host fallback bytes + request > pinned/host-fallback limit
};

// Last-resort host fallback admission. Host fallback memory is ADDITIONAL host
// consumption on top of the primary buffers MemoryCounter's HOST group tracks;
// JavaCPP's maxPhysicalBytes caps total physical memory, so both limits are
// checked. Prints the limit message; the caller raises its backend's error.
// hostGroupUsedOut receives the HOST group usage for the CHOSEN diagnostics.
inline HostFallbackVerdict checkHostFallbackLimits(const char* who, int currentDeviceId, size_t size,
                                                   size_t currentUsage, size_t limit,
                                                   size_t* hostGroupUsedOut) {
  const size_t hostGroupUsed = MemoryCounter::getInstance().allocatedGroup(MemoryType::HOST);
  const int64_t hostGroupLimit = MemoryCounter::getInstance().groupLimit(MemoryType::HOST);
  const size_t totalHostUsage = hostGroupUsed + currentUsage + size;
  if (hostGroupUsedOut) *hostGroupUsedOut = hostGroupUsed;

  if (hostGroupLimit > 0 && totalHostUsage > static_cast<size_t>(hostGroupLimit)) {
    sd_printf("%s: HOST memory limit would be exceeded: "
              "primary=%zu MB + pinned=%zu MB + new=%zu MB = %zu MB > limit=%lld MB\n",
              who, hostGroupUsed / (1024*1024), currentUsage / (1024*1024), size / (1024*1024),
              totalHostUsage / (1024*1024), hostGroupLimit / (1024LL*1024LL));
    return HostFallbackVerdict::HOST_LIMIT_EXCEEDED;
  }

  if (limit > 0 && (currentUsage + size) > limit) {
    sd_printf("%s: Pinned host memory limit exceeded (%zu + %zu > %zu bytes, limit=%.1f GB). "
              "Increase via SD_CUDA_PINNED_HOST_LIMIT env var (in MB) or Environment::setCudaPinnedHostLimit().\n",
              who, currentUsage, size, limit, limit / (1024.0 * 1024.0 * 1024.0));
    return HostFallbackVerdict::PINNED_LIMIT_EXCEEDED;
  }

  sd_printf("%s: WARNING - All GPUs exhausted, falling back to pinned host memory "
            "for %zu bytes on device %d (pinned used: %zu MB, host primary: %zu MB, total host: %zu MB)\n",
            who, size, currentDeviceId, currentUsage / (1024*1024), hostGroupUsed / (1024*1024),
            (currentUsage + hostGroupUsed) / (1024*1024));
  return HostFallbackVerdict::ALLOWED;
}

// CHOSEN: last-resort host memory for the requesting device.
inline void logFailoverChosenPinnedHost(const char* who, const char* failoverReason, int currentDeviceId,
                                        size_t size, size_t pinnedUsed, size_t hostGroupUsed) {
  DSP_DIAG(MEMORY,
           "ALLOCATE_FAILOVER_CHOSEN: reason=%s kind=pinned-host requestedDevice=%d actualDevice=%d bytes=%zu pinnedUsedMB=%zu hostGroupMB=%zu",
           failoverReason, currentDeviceId, currentDeviceId, size,
           pinnedUsed / (1024*1024), hostGroupUsed / (1024*1024));
  if (failoverVerboseLogging()) {
    sd_printf("%s: CHOSEN kind=pinned-host requestedDevice=%d actualDeviceId=%d "
              "bytes=%zu pinnedUsed=%zu MB hostGroup=%zu MB\n",
              who, currentDeviceId, currentDeviceId, size,
              pinnedUsed / (1024*1024), hostGroupUsed / (1024*1024));
  }
}

}  // namespace memory
}  // namespace sd

#endif  // LIBND4J_DEVICE_FAILOVER_POLICY_H
