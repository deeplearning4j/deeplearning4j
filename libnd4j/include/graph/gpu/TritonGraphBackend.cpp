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
// TritonGraphBackend core: singleton, configuration, availability, fusibility.
//
// Method implementations are split across focused compilation units:
//   TritonGraphBackend_cache.cpp   — disk cache (read/write PTX + metadata)
//   TritonGraphBackend_compile.cpp — segment compilation (splitting, parallel work-stealing)
//   TritonGraphBackend_kernel.cpp  — single kernel launch + arg table + replay
//   TritonGraphBackend_execute.cpp — segment execution (sub-kernel loop, gaps, diagnostics)
//   TritonGraphBackend_binary.cpp  — GPU binary compilation (IR → PTX → module)
//
// Shared internal helpers live in TritonGraphBackend_internal.h.
//

#include <config.h>

#if HAVE_TRITON

#include <graph/gpu/TritonGraphBackend.h>
#include <graph/gpu/TritonCudaDriverDispatch.h>
#include <graph/gpu/TritonSegmentPlanner.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspHashUtils.h>
#include <graph/GraphBackendCommon.h>
#include <graph/kernelspec/DeviceClassFacts.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/dispatch/LaneSegmentAdmission.h>
#include <graph/dispatch/SegmentEmissionIdentity.h>
#include <helpers/logger.h>
#include <system/Environment.h>

#ifdef SD_CUDA
#include <cuda_runtime.h>
#endif
#if defined(SD_LEVEL_ZERO) && defined(HAVE_LEVELZERO)
#include <graph/levelzero/TritonLevelZeroDevice.h>
#endif

#include <cstring>
#include <atomic>
#include <mutex>
#include <string>
#include <unordered_set>

namespace sd {
namespace graph {

namespace {

// The profile of CUDA-runtime device `ordinal` as Triton targets it: the
// target Triton compiles for (TritonTargetDispatch), the device's own SM
// version, its opt-in shared memory per block, its warp size and block limit,
// and the operand types tt.dot reaches the device's matrix unit with. A
// device whose properties cannot be queried yields a non-empty *reason and a
// default-constructed profile the caller must not register: the central
// registry then holds no profile for this ordinal and admission declines
// every slot on it with "no DeviceProfile registered for triton device N" --
// the same honest answer JitGraphBackendCommon.cu's jitDeviceProfile gives
// the NVRTC/PTX lanes for a failed cudaGetDeviceProperties. A profile that
// describes an unqueried device (a fabricated sm_0, its default capability
// set) is exactly the second description of one physical device this file's
// shared sm derivation (applyCudaSmCapabilities) exists to prevent.
kernelspec::DeviceProfile tritonDeviceProfile(int ordinal, std::string* reason) {
  kernelspec::DeviceProfile profile;
  profile.engine = kernelspec::kEngineTriton;
  profile.ordinal = ordinal;
  char name[256] = {0};
  int smMajor = 0;
  int smMinor = 0;
  const int queryStatus = tritonGetDeviceProperties(ordinal, name, static_cast<int>(sizeof(name)), &smMajor, &smMinor);
  if (queryStatus != 0) {
    if (reason != nullptr)
      *reason = "tritonGetDeviceProperties(" + std::to_string(ordinal) + ") failed: " +
                tritonCudaRtErrorString(queryStatus);
    return kernelspec::DeviceProfile{};
  }
  profile.acceleratorName = name;
#ifdef SD_CUDA
  int value = 0;
  if (tritonCudaDeviceGetAttribute(&value, cudaDevAttrMaxSharedMemoryPerBlockOptin, ordinal) == 0 && value > 0)
    profile.sharedMemoryBytes = value;
  else if (tritonCudaDeviceGetAttribute(&value, cudaDevAttrMaxSharedMemoryPerBlock, ordinal) == 0 && value > 0)
    profile.sharedMemoryBytes = value;
  if (tritonCudaDeviceGetAttribute(&value, cudaDevAttrMaxThreadsPerBlock, ordinal) == 0 && value > 0)
    profile.maxWorkgroupSize = value;
  if (tritonCudaDeviceGetAttribute(&value, cudaDevAttrWarpSize, ordinal) == 0 && value > 0)
    profile.subgroupSize = value;
  // 32-bit registers available to one block (DeviceProfile::registerFileBytes).
  if (tritonCudaDeviceGetAttribute(&value, cudaDevAttrMaxRegistersPerBlock, ordinal) == 0 && value > 0)
    profile.registerFileBytes = static_cast<LongType>(value) * 4;
#endif
  // Triton's own compile-time register-tensor-width ceiling for ONE scan
  // tile (ScanContract.h's scanTileWidthExceedsTritonLimit); a Triton
  // compiler constant, not a per-sm hardware fact, so it applies to every
  // Triton target below, not just NVIDIA. It is owned HERE, in the Triton
  // lane's profile builder -- the only place the Triton compiler's own
  // limits may be stated -- never as a kernelspec-wide constant.
  profile.maxScanTileWidth = 1 << 16;
  // TritonSegmentPlanner's shared range-chaining sweep reads this instead of
  // a hardcoded MAX_COMPILABLE_OPS inside the planner itself; the constant
  // stays declared once on TritonGraphBackend (see its own doc comment) and
  // flows through the device profile like every other Triton compiler limit.
  profile.maxFusedOps = TritonGraphBackend::MAX_COMPILABLE_OPS;
  switch (TritonTargetDispatch::detectTarget()) {
    case TritonGpuTarget::NVIDIA: {
      // The ONE sm -> capability derivation shared with the NVRTC/PTX lane
      // (JitGraphBackendCommon.cu's jitDeviceProfile); see DeviceProfile.h.
      kernelspec::applyCudaSmCapabilities(smMajor, smMinor, profile);
      // Triton's integer dot is tl.dot over int8 (IMMA, sm_80+), not __dp4a.
      profile.int8Dot = kernelspec::tritonCudaInt8Dot(smMajor, smMinor);
      break;
    }
    case TritonGpuTarget::AMD: {
      // The ONE gfx-architecture fact definition the canonical hip: samples share (DeviceClassFacts.h): wave size,
      // shared memory, matrix units, bf16/fp8, and the hardware atomics LLVM AMDGPU selects for the architecture.
      kernelspec::applyTritonAmdDeviceFacts(profile, TritonTargetDispatch::getTargetArch());
      break;
    }
    case TritonGpuTarget::INTEL: {
      // Every fact is measured through the Level Zero chip's device runtime (ADR-0193 section 4), never read off
      // the device's name. A build without that runtime (ZLUDA on an Intel GPU) has no measured source, so the
      // device registers no profile and stays unadmitted, as a failed property query does.
#if defined(SD_LEVEL_ZERO) && defined(HAVE_LEVELZERO)
      const std::string unmeasured = applyTritonLevelZeroDeviceFacts(ordinal, &profile);
      if (!unmeasured.empty()) {
        if (reason != nullptr) *reason = "levelzero device " + std::to_string(ordinal) + ": " + unmeasured;
        return kernelspec::DeviceProfile{};
      }
#else
      if (reason != nullptr)
        *reason = "device " + std::to_string(ordinal) +
                  ": Intel devices are measured through the Level Zero chip's device runtime (SD_LEVEL_ZERO); "
                  "this build has none";
      return kernelspec::DeviceProfile{};
#endif
      break;
    }
    default:
      profile.deviceId = "triton:unknown";
      break;
  }
  return profile;
}

// One profile per enumerated device, registered once when Triton first
// reports its target ready (TritonGraphBackend::isAvailable). A device whose
// own properties cannot be queried registers none and stays unadmitted, like
// the NVRTC/PTX lanes' failed cudaGetDeviceProperties (tritonDeviceProfile).
//
// Registered under a lock held across the registration; `registered` is set only after every device registered, so a
// registration that throws (registerDeviceProfile refusing a device-profile override that cannot hold on a device)
// throws again on the next call, from isAvailable as from the constructor, and registers once the override changes. A
// device registered before the throw is registered again in place (one profile per engine and ordinal).
// std::call_once's retry after a throw is not relied on (libstdc++ PR 66146). The fast path is one acquire load.
void registerTritonDeviceProfiles() {
  static std::atomic<bool> registered{false};
  if (registered.load(std::memory_order_acquire)) return;
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  if (registered.load(std::memory_order_relaxed)) return;
  const int count = tritonGetDeviceCount();
  for (int ordinal = 0; ordinal < count; ++ordinal) {
    std::string reason;
    kernelspec::DeviceProfile profile = tritonDeviceProfile(ordinal, &reason);
    if (!reason.empty()) {
      DSP_DIAG(BACKEND, "TritonGraphBackend: device %d has no profile: %s", ordinal, reason.c_str());
      continue;
    }
    kernelspec::registerDeviceProfile(kernelspec::kEngineTriton, profile);
  }
  registered.store(true, std::memory_order_release);
}

}  // namespace

// ─── Static member initialization ───────────────────────────────────────────

int TritonGraphBackend::maxParallelCompilations_ = DEFAULT_MAX_PARALLEL_COMPILATIONS;
std::mutex TritonGraphBackend::configMtx_;
thread_local TritonGraphBackend::OrderedRangeExecutor TritonGraphBackend::orderedRangeExecutor_ = nullptr;

// ─── Parallel compilation configuration ─────────────────────────────────────

int TritonGraphBackend::getMaxParallelCompilations() {
  std::lock_guard<std::mutex> lock(configMtx_);

  int configuredThreads = sd::Environment::getInstance().tritonBuildThreads();
  if (configuredThreads > 0 && configuredThreads <= 16) {
    maxParallelCompilations_ = configuredThreads;
  } else {
    maxParallelCompilations_ = DEFAULT_MAX_PARALLEL_COMPILATIONS;
  }

  static int lastReported = -1;
  if (lastReported != maxParallelCompilations_) {
    DSP_DIAG(COMPILE, "TritonGraphBackend: Using %d parallel compilation threads (Environment)",
             maxParallelCompilations_);
    lastReported = maxParallelCompilations_;
  }

  return maxParallelCompilations_;
}

void TritonGraphBackend::setMaxParallelCompilations(int maxThreads) {
  std::lock_guard<std::mutex> lock(configMtx_);
  if (maxThreads > 0 && maxThreads <= 16) {
    maxParallelCompilations_ = maxThreads;
    DSP_DIAG(COMPILE, "TritonGraphBackend: Set max parallel compilations to %d", maxThreads);
  } else {
    DSP_DIAG(COMPILE, "TritonGraphBackend: Invalid maxThreads=%d (must be 1-16), keeping %d",
             maxThreads, maxParallelCompilations_);
  }
}

// ─── Singleton ──────────────────────────────────────────────────────────────

TritonGraphBackend& TritonGraphBackend::getInstance() {
  // Published only after the constructor returns: a constructor that throws leaves it null and the next call
  // constructs again (std::call_once's retry after a throw is not relied on, libstdc++ PR 66146). The fast path is one
  // acquire load; the lock is held across the construction.
  static std::atomic<TritonGraphBackend*> instance{nullptr};
  TritonGraphBackend* current = instance.load(std::memory_order_acquire);
  if (current != nullptr) return *current;
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  current = instance.load(std::memory_order_relaxed);
  if (current == nullptr) {
    current = new TritonGraphBackend();
    instance.store(current, std::memory_order_release);
  }
  return *current;
}

void TritonGraphBackend::setOrderedRangeExecutor(OrderedRangeExecutor executor) {
  orderedRangeExecutor_ = std::move(executor);
}

void TritonGraphBackend::clearOrderedRangeExecutor() {
  orderedRangeExecutor_ = nullptr;
}

// Triton's target readiness is established here, at backend init: a ready
// target registers one DeviceProfile per enumerated device; a Triton that is
// not available registers none, so the central admission declines every slot
// with "no DeviceProfile registered for triton device N".
TritonGraphBackend::TritonGraphBackend() {
  if (TritonTargetDispatch::isReady()) registerTritonDeviceProfiles();
}

TritonGraphBackend::~TritonGraphBackend() {
  invalidateCache();
}

// ─── Availability ───────────────────────────────────────────────────────────

bool TritonGraphBackend::isAvailable() const {
  if (!TritonTargetDispatch::isReady()) return false;
  // A target whose first probe (the constructor's) was not ready registers
  // its device profiles here, on the first ready report. Without this a
  // retried, now-healthy target is available but admits no slot.
  registerTritonDeviceProfiles();
  return true;
}

bool TritonGraphBackend::isResolvable(
    const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_TRITON ||
         request.executionMode == GraphExecutionMode::GEM_AUTO;
}

int TritonGraphBackend::resolutionPriority(
    const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_TRITON ? 1000 : 700;
}

GraphBackendPlanningPolicy TritonGraphBackend::planningPolicy(
    const GraphBackendRequest& request) const {
  auto policy = GraphBackend::planningPolicy(request);
  policy.requiresPlatformReplayHandle = true;
  policy.artifactKind = GraphBackendArtifactKind::PLATFORM_REPLAY_REQUIRED;
  // No capability partitioning. Central admission answers per slot, and
  // compileSegment already partitions at those slots INSIDE one segment:
  // planCompileSegment chains admitted slots into compiled ranges and runs
  // every declined slot natively between them as an ordered range, captured
  // with the rest of the segment (the composite schedule in
  // NativeDynamicShapePlan_gpubackend.cu). The segment-level admission below
  // (segmentRejection) admits such a mixed range, so the whole capturable
  // chain stays one segment with compiled islands. Partitioning at the plan
  // level instead cut a segment before every slot the lane declines or cannot
  // chain (every matmul and norm of a decoder: 696 segments for SmolDocling's
  // 813 ops, which freeze-merge then refuses to rejoin), and in a
  // compile-required mode (unadmittedSlotsLeaveCapture) took each declined
  // slot out of capture, so the in-place-KV attention never replayed.
  policy.separateMatrixMultiplySegments =
      Environment::getInstance().dspMatmulSegmentation();
  // ADR-0144: Triton can admit a range carrying a data-dependent output
  // extent (a dispatch whose compaction contract publishes its true count,
  // kernelspec::compactionTotalScratch) and report the real post-execution
  // shape back through the DynamicOutputResizer passed into the 9-arg
  // executeSegment() overload. This never relaxes NativeSlot::isCapturable()/
  // platformShouldUseGraph(): such a range stays permanently excluded from
  // real CUDA-graph capture/replay and only ever executes through the
  // compiled-but-not-replayed GRAPH_BACKEND lane (executeSegmentWithGraphBackend),
  // the same lane OpenVINO already uses on CPU.
  policy.supportsDataDependentExtents = true;
  // planCompileSegment cuts every candidate range at a rangeStorageHazard on
  // the live slot storage and runs each declined slot as its own ordered range.
  policy.partitionsRangesByLiveStorage = true;
  return policy;
}

GraphBackendExecutionPolicy TritonGraphBackend::executionPolicy(
    const GraphBackendRequest& request) const {
  (void)request;
  auto& environment = Environment::getInstance();
  GraphBackendExecutionPolicy policy;
  policy.bypassCompiledExecution = environment.tritonSkipKernels();
  policy.allowPlatformGraphReplay = environment.tritonGraphCapture();
  policy.verifyCompiledExecution = environment.tritonVerifyKernels();
  return policy;
}

// ─── KernelSpec lowering lane ───────────────────────────────────────────────
//
// Triton admits and emits only through the central dispatcher
// (kernelspec/RowDispatch.h). GraphBackend's canResolveSlot / slotRejection
// defaults reach kernelLaneSlotRejection for kEngineTriton (segment admission,
// below, is built from those per-slot answers), which runs admitDispatch on the
// tables TritonKernelExprLane.cpp
// registered (tritonKernelLane) against the registered profile of the slot's
// device (GraphBackend::slotDeviceProfile's default). This file owns only the
// device facts those tables are checked against: the profiles the
// constructor registers once Triton's target is ready.

const char* TritonGraphBackend::kernelLaneEngine() const { return kernelspec::kEngineTriton; }

const kernelspec::DeviceProfile* resolveBuildSegmentsDeviceProfile(const NativeSlot* slots, const char* engine,
                                                                   int slotDeviceId, std::string& errorOut,
                                                                   const std::string** profileKeyOut);
bool lookupBuildSegmentsRawBufferCopy(const NativeSlot* slots, const char* engine,
                                      const kernelspec::DeviceProfile& device, const GraphBackendRequest& request,
                                      int slotIndex, bool& isRawOut);

bool TritonGraphBackend::isRawBufferCopySlot(const GraphBackendRequest& request, NativeSlot* slots,
                                             int slotIndex) const {
#ifdef SD_CUDA
  if (slots == nullptr || slotIndex < 0) return false;
  const char* engine = kernelLaneEngine();
  std::string resolveErr;
  const kernelspec::DeviceProfile* cachedDevice =
      (request.totalSlots <= 0 || slotIndex < request.totalSlots)
          ? resolveBuildSegmentsDeviceProfile(slots, engine, slots[slotIndex].targetDeviceId, resolveErr, nullptr)
          : nullptr;
  kernelspec::DeviceProfile localDevice;
  const kernelspec::DeviceProfile* devicePtr = cachedDevice;
  if (devicePtr == nullptr) {
    if (!resolveErr.empty()) return false;
    if (!slotDeviceProfile(request, slots, slotIndex, localDevice).empty()) return false;
    devicePtr = &localDevice;
  }
  bool cachedRaw = false;
  if (lookupBuildSegmentsRawBufferCopy(slots, engine, *devicePtr, request, slotIndex, cachedRaw)) {
    return cachedRaw;
  }
  const kernelspec::RowDispatch dispatch = dispatchLaneSlot(
      *devicePtr, request, slots, slotIndex, request.totalSlots,
      const_cast<NDArray**>(request.liveOutputSlots), request.numLiveOutputSlots);
  return dispatch.hasProgram() && dispatch.kind == kernelspec::RowProgramKind::LAYOUT &&
         dispatch.layout.storageAction == kernelspec::LayoutStorageAction::BUFFER_BYTES;
#else
  (void)request;
  (void)slots;
  (void)slotIndex;
  return false;
#endif
}

bool TritonGraphBackend::canResolveSlot(const GraphBackendRequest& request, NativeSlot* slots, int slotIndex) {
  return slotRejection(request, slots, slotIndex).empty();
}

std::string TritonGraphBackend::slotRejection(const GraphBackendRequest& request, NativeSlot* slots, int slotIndex) {
  std::string rejection = laneSlotRejection(request, slots, slotIndex);
  if (!rejection.empty() && isRawBufferCopySlot(request, slots, slotIndex)) return "";
  return rejection;
}

// ─── Segment admission ──────────────────────────────────────────────────────
//
// See the header: the shared Triton mixed-segment answer
// (TritonSegmentPlanner.h's tritonMixedSegmentRejection, also used by
// TritonCpuGraphBackend).

std::string TritonGraphBackend::segmentRejection(const GraphBackendRequest& request, NativeSlot* slots,
                                                 int start, int end) {
  std::string rejection = tritonMixedSegmentRejection(*this, request, slots, start, end);
  if (!rejection.empty() && start == end && isRawBufferCopySlot(request, slots, start)) return "";
  return rejection;
}

bool TritonGraphBackend::canResolveSegment(const GraphBackendRequest& request, NativeSlot* slots,
                                           int start, int end) {
  return segmentRejection(request, slots, start, end).empty();
}

bool TritonGraphBackend::canFuseSegment(NativeSlot* slots, int start, int end) {
  // Request-free (legacy) admission: an execution-mode-free request whose
  // consumers past the range are unknown, as GraphBackend's default builds it.
  GraphBackendRequest request{};
  return segmentRejection(request, slots, start, end).empty();
}

// ─── Segment emission identity ──────────────────────────────────────────────
//
// What the emitted kernel bakes, keyed beside the plan shape key in the same
// SegmentCacheKey: every member's argument values and every member operand's
// dtype, extents and strides, segment-internal intermediates included
// (kernelspec/SegmentEmissionIdentity.h, the one definition Triton GPU, Triton
// CPU and Hexagon share). Without the internal operands, a FLOAT32 and an INT8
// K/V intermediate of one range (the INT8-V2 KV-cache path) computed one key
// and the second compile reused the FLOAT32 kernel, reading INT8 bytes as
// float. Lookup sites that cannot compute the identity (e.g.
// copyConsolidatedArgTableToDevice, which lacks outputSlots) pass 0 and miss,
// which is benign (they return early without error).

/*static*/
size_t TritonGraphBackend::computeSegInternalDtypeHash(NativeSlot* slots,
                                                        int startSlot, int endSlot,
                                                        NDArray** externalInputs,
                                                        int numExternalInputs,
                                                        NDArray** outputSlots,
                                                        int totalOutputSlots) {
  return ::sd::graph::computeSegInternalDtypeHash(slots, startSlot, endSlot, externalInputs, numExternalInputs,
                                                   outputSlots, totalOutputSlots);
}

void TritonGraphBackend::clearFailedSegmentCache() {
  std::lock_guard<std::mutex> lock(cacheMtx_);
  if (!failedCache_.empty()) {
    DSP_DIAG(COMPILE, "TritonGraphBackend::clearFailedSegmentCache: clearing %d failed entries",
              static_cast<int>(failedCache_.size()));
    failedCache_.clear();
  }
}

// ─── Per-device Triton module memory tracking ───────────────────────────────

void TritonGraphBackend::recordModuleAlloc(int deviceId, size_t bytes) {
  if (deviceId >= 0 && deviceId < kMaxTritonDevices)
    tritonDeviceMemory_[deviceId].fetch_add(bytes, std::memory_order_relaxed);
}

void TritonGraphBackend::recordModuleFree(int deviceId, size_t bytes) {
  if (deviceId >= 0 && deviceId < kMaxTritonDevices)
    tritonDeviceMemory_[deviceId].fetch_sub(bytes, std::memory_order_relaxed);
}

size_t TritonGraphBackend::getTritonModuleMemory(int deviceId) const {
  if (deviceId >= 0 && deviceId < kMaxTritonDevices)
    return tritonDeviceMemory_[deviceId].load(std::memory_order_relaxed);
  return 0;
}

size_t TritonGraphBackend::getTotalTritonModuleMemory() const {
  size_t total = 0;
  for (int i = 0; i < kMaxTritonDevices; i++)
    total += tritonDeviceMemory_[i].load(std::memory_order_relaxed);
  return total;
}

// ─── Compilation audit ──────────────────────────────────────────────────────

std::vector<CompilationAuditEntry> TritonGraphBackend::getLastCompilationAudit() const {
  return lastCompilationAudit_;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
