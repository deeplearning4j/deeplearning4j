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

#ifndef LIBND4J_GRAPH_RANDOM_GENERATOR_DEVICE_STATE_H
#define LIBND4J_GRAPH_RANDOM_GENERATOR_DEVICE_STATE_H

#include <graph/RandomGenerator.h>
#include <system/common.h>

#include <cstdint>

namespace sd {
namespace graph {

// ── Device-resident RandomGenerator state (CUDA graph capture) ──────────────
//
// A RandomGenerator is a 16-byte (root, node) host struct. Random kernels read it
// through a device pointer and the launcher advances it with rewindH(length) after
// the launch. For a CUDA graph that advance must happen INSIDE the graph, or every
// replay re-reads one state and reproduces the capture-time samples.
//
// A generator may own persistent 16-byte device copies, at most one per device (the
// Philox seed/offset-under-capture pattern):
//   * random kernels read a copy in place (eager launches and captured graphs alike);
//   * the advance is a 1-thread kernel that applies the same rewindH() the host
//     applies eagerly, so each replay advances the copy by exactly the eager amount
//     (same counter semantics as the CPU and Vulkan backends);
//   * the newest value lives either on the host or in one copy ("ahead" of the host).
//     A copy that lags it is refreshed on the device before its next use: an ordered
//     1-thread write of the host value, or a device-to-device copy from the copy that
//     is ahead (another device included). Neither waits on the host;
//   * host writes (setSeed/setStates/reseed) make the host value the newest;
//   * host reads that need the node state (relative draws, nodeState) pull the newest
//     copy back on demand: the only host wait, counted by randomStateHostSyncCount().
//     The root state never advances (rewindH moves the node state only), so the host
//     root is always current and root reads/reseeds never wait.
// Every device use of a copy (eager kernels, refreshes, graph launches) records the
// copy's use event; the next use on any stream waits on the events of all copies of
// that generator, so the generator's draws stay totally ordered across streams and
// devices exactly as eager execution orders them, without host waits.
// Eager execution stays bit-identical: while no copy is ahead the host copy is
// advanced in lockstep with the device copy, and generators without a device copy keep
// the transient per-launch upload they always had.
//
// Copies are created outside capture (randomStatePrepareOnDevice at plan bind, or the
// first eager use on a device): a capture never allocates. Each copy is reference
// counted by the open captures and the graph execs that baked its address; a destroyed
// generator's referenced copies are kept (orphaned) and freed, in stream order after
// their last use, once the last graph exec that baked them is destroyed.
//
// `cudaStream` arguments are cudaStream_t values passed as void*.
#if defined(SD_CUDA)

// Host-side write through an API (setStates/setSeed/next draws): the host value is
// the newest; copies take it before their next device use or graph launch.
SD_LIB_EXPORT void randomStateHostWritten(RandomGenerator* host);
// Host-side read of the node state: refresh the host value from the copy that is ahead
// (one stream wait). No-op (no wait) when the host is current or inside a capture.
SD_LIB_EXPORT void randomStateSyncToHost(RandomGenerator* host);
// The host generator is being destroyed. Copies a live graph references are kept
// (orphaned) because the graph still reads them; the rest are freed.
SD_LIB_EXPORT void randomStateRelease(RandomGenerator* host);
// Create the device copy of `host` on the current device / on `deviceId` outside any
// capture, so a later capture never allocates. Idempotent.
SD_LIB_EXPORT void randomStatePrepare(RandomGenerator* host);
SD_LIB_EXPORT void randomStatePrepareOnDevice(RandomGenerator* host, int deviceId);
// dst takes src's newest value (both states). When src's newest value is in a device
// copy it is copied device-to-device into dst's copy on that device (created if needed;
// call outside capture), so no host wait happens; otherwise a host copy. Used by plans
// to move the framework generator's stream into and out of their own generator.
SD_LIB_EXPORT void randomStateAssign(RandomGenerator* dst, RandomGenerator* src);
// Number of device->host read-backs (host waits) the registry has issued, process wide.
SD_LIB_EXPORT uint64_t randomStateHostSyncCount();

// Graph hooks (CudaGraphHandle, LaunchContext, CudaGraphScheduler). Captures are tracked
// per capture (origin stream, capture id, owning thread) in a locked registry, so a
// capture can be ended or aborted from any thread. Copies a capture recorded are
// referenced by the graph key passed to randomStateCaptureEnd (nullptr = the capture
// produced no graph); launches of that key refresh lagging copies first.
SD_LIB_EXPORT void randomStateCaptureBegin(void* cudaStream);
SD_LIB_EXPORT void randomStateCaptureEnd(void* cudaStream, const void* graphKey);
SD_LIB_EXPORT void randomStateCaptureAbort(void* cudaStream);
// The graph exec(s) behind graphKey were destroyed: release their references.
SD_LIB_EXPORT void randomStateForgetGraph(const void* graphKey);
SD_LIB_EXPORT void randomStateMoveGraph(const void* fromKey, const void* toKey);
// toKey (e.g. an exec instantiated from the graph fromKey) bakes the same copies.
SD_LIB_EXPORT void randomStateAliasGraph(const void* fromKey, const void* toKey);
// Called right before / right after cudaGraphLaunch of `graphKey` on `cudaStream`.
SD_LIB_EXPORT void randomStateFlushForLaunch(const void* graphKey, void* cudaStream);
SD_LIB_EXPORT void randomStateLaunched(const void* graphKey, void* cudaStream);

// Launcher API (CUDA translation units).
struct RandomStateLease {
  RandomGenerator* device = nullptr;  // state pointer the random kernel reads
  int deviceId = 0;
  bool scratch = false;               // transient per-launch copy (the generator has no device copy)
  bool capturing = false;             // the launch stream is being captured
};
// Eager: the current device's copy, refreshed in place on `cudaStream` (no host wait).
// Under capture: the copy prepared on this device (throws when none exists: a capture
// never allocates) inside a capture begun through the graph hooks above.
SD_LIB_EXPORT RandomStateLease randomStateAcquire(RandomGenerator* host, void* cudaStream);
// Advance by `steps`, `repeats` times (rewindH is not additive), after the kernels that
// read lease.device were launched on `cudaStream`. Releases a scratch lease.
SD_LIB_EXPORT void randomStateAdvance(RandomGenerator* host, const RandomStateLease& lease, void* cudaStream,
                                      uint64_t steps, uint64_t repeats = 1);

#else

inline void randomStateHostWritten(RandomGenerator*) {}
inline void randomStateSyncToHost(RandomGenerator*) {}
inline void randomStateRelease(RandomGenerator*) {}
inline void randomStatePrepare(RandomGenerator*) {}
inline void randomStatePrepareOnDevice(RandomGenerator*, int) {}
inline void randomStateAssign(RandomGenerator* dst, RandomGenerator* src) {
  if (dst != nullptr && src != nullptr && dst != src) *dst = *src;
}
inline uint64_t randomStateHostSyncCount() { return 0; }

#endif

// Snapshot of a generator's newest (root, node) value for diagnostics that must not
// advance or diverge the live stream: on CUDA it brings the host value current first
// (one wait, diagnostics only), elsewhere it is a plain copy.
inline RandomGenerator randomStateSnapshot(RandomGenerator* host) {
  randomStateSyncToHost(host);
  return *host;
}

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GRAPH_RANDOM_GENERATOR_DEVICE_STATE_H
