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


#include <graph/gpu/PtxGraphBackend.h>
#include <execution/LaunchContext.h>
#include <graph/DspDiagnostics.h>
#include <graph/gpu/GpuKernelLauncher.h>
#include <graph/gpu/JitArtifactDiskCache.h>
#include <graph/gpu/PtxKernelExprLane.h>
#include <graph/dispatch/ArtifactCacheWitness.h>
#include <graph/dispatch/DynamicOutputExtents.h>
#include <graph/kernelspec/RowDispatch.h>
#include <helpers/DebugHelper.h>
#include <system/common.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <exception>
#include <atomic>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace sd {
namespace graph {

// The PTX lane's tables, registered once with the one lane registry
// (RowDispatch.h section 6). Admission and coverage answer from them.
static const bool kPtxLaneTablesRegistered =
    kernelspec::registerLaneTables(kernelspec::kEnginePtx, &ptx_lane::ptxKernelLane);

// ---- Singleton ----

PtxGraphBackend& PtxGraphBackend::getInstance() {
  // Published only after the constructor returns: a constructor that throws (jitRegisterDeviceProfiles reaching a
  // registerDeviceProfile rejection) leaves it null and the next call constructs again. std::call_once's retry after a
  // throw is not relied on (libstdc++ PR 66146). The fast path is one acquire load; the lock is held across the
  // construction.
  static std::atomic<PtxGraphBackend*> instance{nullptr};
  PtxGraphBackend* current = instance.load(std::memory_order_acquire);
  if (current != nullptr) return *current;
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  current = instance.load(std::memory_order_relaxed);
  if (current == nullptr) {
    current = new PtxGraphBackend();
    instance.store(current, std::memory_order_release);
  }
  return *current;
}

// The lane's device enumeration: one registered DeviceProfile per CUDA
// ordinal, which the central admission reads per slot.targetDeviceId.
PtxGraphBackend::PtxGraphBackend() {
  jitRegisterDeviceProfiles(kernelspec::kEnginePtx);
}

PtxGraphBackend::~PtxGraphBackend() {
  invalidateCache();
}

// ---- Lane identity ----

const char* PtxGraphBackend::kernelLaneEngine() const {
  return kPtxLaneTablesRegistered ? kernelspec::kEnginePtx : nullptr;
}

// ---- Availability ----

// The driver JIT-compiles PTX on every CUDA device, so the lane is usable on
// the current device exactly when that device's enumerated DeviceProfile is
// registered (the profile admission and the cache key read).
bool PtxGraphBackend::isAvailable() const {
  int device = -1;
  cudaError_t ptxAvailDeviceErr = cudaGetDevice(&device);
  if (ptxAvailDeviceErr != cudaSuccess) {
    // Resolution precedes capture (same contract as NvrtcGraphBackend::isAvailable);
    // record rather than throw so a defensive capture-time call is never aborted.
    DebugHelper::clearExpectedCudaErrorNoexcept(ptxAvailDeviceErr,
        "PtxGraphBackend.cu: isAvailable cudaGetDevice failed");
    DSP_DIAG(BACKEND, "PtxGraphBackend: unavailable: no current CUDA device");
    return false;
  }
  static std::atomic<uint64_t> s_availableDeviceMask{0};
  if (device >= 0 && device < 64 &&
      (s_availableDeviceMask.load(std::memory_order_acquire) & (1ULL << device)) != 0) {
    return true;
  }
  jitRegisterDeviceProfiles(kernelspec::kEnginePtx);
  kernelspec::DeviceProfile profile;
  const std::string reason = kernelspec::findDeviceProfile(kernelspec::kEnginePtx, device, profile);
  if (!reason.empty()) {
    DSP_DIAG(BACKEND, "PtxGraphBackend: device %d unavailable: %s", device, reason.c_str());
    return false;
  }
  if (device >= 0 && device < 64) {
    s_availableDeviceMask.fetch_or(1ULL << device, std::memory_order_release);
  }
  return true;
}

bool PtxGraphBackend::isResolvable(
    const GraphBackendRequest& request) const {
  // The lane's artifact is generated PTX JIT-compiled by the driver; it has no
  // shipped-artifact tier, so a bundle-only request (no run-time code
  // generation) is never this backend's.
  if (!request.runtimeCompilationAllowed) return false;
  return request.executionMode == GraphExecutionMode::GEM_PTX_JIT ||
         request.executionMode == GraphExecutionMode::GEM_AUTO;
}

int PtxGraphBackend::resolutionPriority(
    const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_PTX_JIT ? 1000 : 500;
}

// ---- Compilation ----

// A direct compile outside plan lowering (KernelPrimitiveLaneProbe) holds no plan
// request: the one built here carries the slot table alone, so a keyed external
// operand is described from the live arrays that caller holds host-current. Plan
// lowering (GraphBackendResolver::lowerSegment) calls the request overload.
bool PtxGraphBackend::compileSegment(GraphSegment& seg, NativeSlot* slots, NDArray** externalInputs,
                                     int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                                     LongType shapeKey, int totalSlots, int* requestedOutputSlotIndices,
                                     int numRequestedOutputs) {
  GraphBackendRequest request{};
  request.totalSlots = totalSlots;
  request.requestedOutputSlotIndices = requestedOutputSlotIndices;
  request.numRequestedOutputs = numRequestedOutputs;
  return compileSegment(request, seg, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                        shapeKey, totalSlots, requestedOutputSlotIndices, numRequestedOutputs);
}

// The central dispatcher decides what every slot runs (jitDispatchSegment ->
// dispatchLaneSlot: the description central admission read from the same
// request) and drives the templates through the lane
// (kernelspec::emitDispatch for one slot, emitDispatchRange for a chained
// range); this function only loads the PTX module the lane emitted, which the
// driver JIT-compiles to SASS for the device. Admission (the GraphBackend
// defaults over the registered tables) ran before the segment reached here,
// so a dispatch the lane cannot emit is an error, never a decline.
bool PtxGraphBackend::compileSegment(const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
                                     NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                                     int totalOutputSlots, LongType shapeKey, int totalSlots,
                                     int* requestedOutputSlotIndices, int numRequestedOutputs) {
  {
    std::lock_guard<std::mutex> auditLock(jitCompilationAuditMutex());
    lastCompilationAudit_.clear();
    seg.compilationAudit.clear();
  }
  const int start = seg.def.startSlot;
  const int end = seg.def.endSlot;

  auto failCompilation = [&](const std::string& reason) -> bool {
    std::lock_guard<std::mutex> auditLock(jitCompilationAuditMutex());
    lastCompilationAudit_.clear();
    for (int si = start; slots != nullptr && si >= 0 && si <= end && si < totalSlots; ++si) {
      CompilationAuditEntry entry;
      entry.slotIndex = si;
      entry.opName = slots[si].ident.opName;
      entry.wasCompiled = false;
      entry.isNativeHandled = false;
      entry.reason = reason;
      lastCompilationAudit_.push_back(std::move(entry));
    }
    seg.compilationAudit = lastCompilationAudit_;
    DSP_DIAG(COMPILE, "PtxGraphBackend: admitted segment [%d-%d] failed: %s", start, end, reason.c_str());
    throw std::runtime_error("PtxGraphBackend: " + reason);
  };
  if (slots == nullptr || start < 0 || end < start) return failCompilation("segment has no slot range");

  // ── Device. On async precompile threads the CUDA runtime may not have been
  // initialized at all: cudaSetDevice ensures the primary context exists
  // before any driver API call (cuModuleLoadDataEx).
  const int compileDevice = jitSlotDevice(slots, start);
  if (compileDevice < 0) return failCompilation("no CUDA device for segment");
  const cudaError_t deviceStatus = cudaSetDevice(compileDevice);
  if (deviceStatus != cudaSuccess) {
    // Compile-time only (may run on an async precompile thread per the comment above);
    // never reached during an active capture.
    DebugHelper::clearExpectedCudaError(deviceStatus,
        "PtxGraphBackend.cu: compileSegment cudaSetDevice failed");
    return failCompilation(std::string("cudaSetDevice failed: ") + cudaGetErrorString(deviceStatus));
  }
  // The registered profile admission ran against (one source of truth for
  // the cache key's profileKey).
  kernelspec::DeviceProfile device;
  std::string reason = kernelspec::findDeviceProfile(kernelspec::kEnginePtx, compileDevice, device);
  if (!reason.empty()) return failCompilation(reason);

  // ── Dispatch: every member's program, and the outputs the range publishes.
  std::vector<kernelspec::RowDispatch> members;
  std::vector<LongType> published;
  reason = jitDispatchSegment(device, request, slots, start, end, totalSlots, externalInputs, numExternalInputs,
                              outputSlots, totalOutputSlots, requestedOutputSlotIndices, numRequestedOutputs, members,
                              published);
  if (!reason.empty()) return failCompilation(reason);

  JitSegmentCacheKey key{start, end, shapeKey};
  key.deviceProfileKey = device.profileKey();
  const LongType bindingFingerprint = jitSegmentBindingFingerprint(slots, start, end, externalInputs, numExternalInputs,
                                                                  outputSlots, totalOutputSlots, totalSlots,
                                                                  key.deviceProfileKey, &members);
  key.deviceId = compileDevice;
  key.segmentInstance = &seg;
  // ADR-0194 phase-4 witness (ArtifactCacheWitness.h, ptx): the lookup below, and any JIT disk store lookup later in
  // this compile, are this segment program's.
  kernelspec::ArtifactLookupScope witnessScope(start, end, &members);
  const auto witnessLookup = [&](bool hit, const char* missReason) {
    if (kernelspec::artifactCacheWitnessEnabled())
      kernelspec::witnessJitSegmentLookup(kernelspec::kEnginePtx, shapeKey, key.deviceProfileKey, key.deviceId,
                                          key.segmentInstance, bindingFingerprint, totalSlots,
                                          kernelspec::artifactLookupProgram(start, end, &members), hit, missReason);
  };

  {
    std::lock_guard<std::mutex> lock(cacheMtx_);
    auto it = cache_.find(key);
    // ADR-0194 R4: the live fingerprint under the cached module's own record; every() is the
    // value above, so the common path recomputes nothing.
    if (it != cache_.end() && it->second.totalSlots == totalSlots &&
        it->second.bindingFingerprint ==
            (it->second.baked.everyExtent
                 ? bindingFingerprint
                 : jitSegmentBindingFingerprint(slots, start, end, externalInputs, numExternalInputs, outputSlots,
                                                totalOutputSlots, totalSlots, key.deviceProfileKey, &members,
                                                &it->second))) {
      witnessLookup(true, nullptr);
      gpuArtifactCacheReused(it->second.evidence);
      std::lock_guard<std::mutex> auditLock(jitCompilationAuditMutex());
      lastCompilationAudit_ = it->second.audit;
      seg.compilationAudit = lastCompilationAudit_;
      for (size_t m = 0; m < members.size(); ++m)
        if (members[m].row != nullptr)
          DSP_DIAG(COMPILE, "PtxKernelExprLane: %s is generated from KernelSpec %s (cached)",
                   slots[start + static_cast<int>(m)].ident.opName.c_str(), members[m].row->name.c_str());
      return true;
    }
    witnessLookup(false, it == cache_.end()
                             ? nullptr
                             : (it->second.bindingFingerprint != bindingFingerprint ? "binding_fingerprint"
                                                                                    : "total_slots"));
  }

  // ── Emission, driven by the dispatcher through the lane. The module
  // declares the device's own target and the PTX ISA that target needs.
  ptx_lane::PtxKernelModule module;
  module.smVersion = jitSmVersion(compileDevice);
  if (module.smVersion == 0)
    return failCompilation("compute capability query failed for device " + std::to_string(compileDevice));
  module.isa = jitPtxIsaForSm(module.smVersion);
  std::string ptxSrc;
  try {
    ptx_lane::PtxSimtLane lane;
    lane.simtInner().module = &module;
    if (members.size() == 1)
      kernelspec::emitDispatch(lane, ptx_lane::ptxKernelLane(), members[0]);
    else
      kernelspec::emitDispatchRange(lane, ptx_lane::ptxKernelLane(), members, published);
  } catch (const std::exception& e) {
    return failCompilation(std::string("emission of the admitted dispatch failed: ") + e.what());
  }
  if (module.open) return failCompilation("emission left a stage kernel open");
  if (!module.openLoops.empty()) return failCompilation("emission left a stage loop open");
  if (module.kernels.empty()) return failCompilation("emission produced no stage kernel");
  // The declared stage count jitStageLaunchList holds the loaded module to (one kernel per stage, whatever a stage
  // loop's trips); a planner refusal fails here, before the compile.
  size_t plannedStages = 0;
  {
    const std::string planned = ptx_lane::PtxSimtLane::plannedStageCount(ptx_lane::ptxKernelLane(), members, published,
                                                                         plannedStages);
    if (!planned.empty()) return failCompilation("the stage plan: " + planned);
  }
  // The device-resolved lane bound (StageLaunchSchedule.h), the same check the
  // NVRTC lane's compile path runs: every lanes > 0 stage must fold its row
  // over at most this device's own maxWorkgroupSize cooperating lanes. The
  // PTX text is device-blind at emission, so the bound can only be enforced
  // here, against the profile the module is compiled and cached for
  // (key.deviceProfileKey below); jitExecuteSegment's block = stage.lanes
  // launch can then never submit a block the device rejects.
  for (const ptx_lane::PtxStageKernel& kernel : module.kernels) {
    const std::string lanesReason = kernelspec::stageLanesExceedDeviceLimit(kernel.stage.lanes, device);
    if (!lanesReason.empty()) return failCompilation(lanesReason);
  }
  try {
    // Splices every libm wrapper a statement called (PtxLibmModule), which
    // throws when the wrapper cannot be produced for this target.
    ptxSrc = ptx_lane::ptxModuleSource(module);
  } catch (const std::exception& e) {
    return failCompilation(std::string("assembling the PTX module failed: ") + e.what());
  }

  JitCompiledKernel compiled;
  compiled.totalSlots = totalSlots;
  compiled.bindingFingerprint = bindingFingerprint;
  reason = jitBindModuleArguments(compiled, module.inputs, module.outputs, module.scratch, module.runtimeStateSources);
  if (!reason.empty()) return failCompilation(reason);
  // ADR-0194 R4: the stored fingerprint is the one under this module's own record (compiled.baked,
  // rows in argMap order); under every() it is the value computed before emission, unchanged.
  if (!compiled.baked.everyExtent)
    compiled.bindingFingerprint = jitSegmentBindingFingerprint(slots, start, end, externalInputs, numExternalInputs,
                                                               outputSlots, totalOutputSlots, totalSlots,
                                                               key.deviceProfileKey, &members, &compiled);
  // ADR-0144/G1: record this dispatch's compaction-total scratch (if any),
  // for PtxCompactionCountReader's post-launch readback.
  jitRecordCompactionTotalScratch(compiled, members, module.scratch);
  for (int si = start; si <= end; ++si) {
    CompilationAuditEntry entry;
    entry.slotIndex = si;
    entry.opName = slots[si].ident.opName;
    entry.wasCompiled = true;
    compiled.audit.push_back(entry);
  }
  DSP_DIAG(JIT, "PtxGraphBackend: segment [%d-%d] (%d slots) generated %zu bytes of PTX %s for sm_%d in %zu stage kernels",
           start, end, end - start + 1, ptxSrc.size(), module.isa.c_str(), module.smVersion, module.kernels.size());
  jitDiagModuleText("PtxGraphBackend", start, end, ptxSrc);

  // The generated PTX is this lane's own output, so a load failure is a lane
  // defect; its audit entry carries the driver's reason.
  struct ModuleCleanup {
    JitCompiledKernel& kernel;
    bool published = false;
    ~ModuleCleanup() { if (!published) jitReleaseCompiledKernel(kernel); }
  } moduleCleanup{compiled};
  reason = jitBindRuntimeState(compiled, members, start, compileDevice, &module.dispatchKernel);
  if (!reason.empty()) return failCompilation(reason);

  // Content-addressed CUBIN caching (in-memory across repeated layers + persistent
  // JitArtifactDiskCache across processes): compiling PTX -> CUBIN once via the CUDA
  // driver linker eliminates 24-36 repeated ptxas JIT compiles on every cold model load.
  JitArtifactRequest artifactRequest;
  artifactRequest.engine = "ptx";
  artifactRequest.compilerVersion = "cuda-driver-" + std::to_string(GpuKernelLauncher::cudaDriverVersion());
  artifactRequest.targetArch = "sm_" + std::to_string(module.smVersion);
  artifactRequest.options = {module.isa};
  artifactRequest.source = &ptxSrc;
  const std::string cubinKey = JitArtifactDiskCache::identity(artifactRequest);

  std::vector<char> cubin;
  bool cubinFromCache = false;
  {
    std::lock_guard<std::mutex> cubinLock(cubinCacheMtx_);
    auto it = cubinCache_.find(cubinKey);
    if (it != cubinCache_.end() && !it->second.empty()) {
      cubin = it->second;
      cubinFromCache = true;
    }
  }
  if (cubinFromCache) {
    kernelspec::witnessContentAddressedLookup(kernelspec::kEnginePtx, true, kernelspec::ArtifactCacheTier::MEMORY,
                                              cubinKey);
  } else if (JitArtifactDiskCache::load(artifactRequest, cubin) && !cubin.empty()) {
    cubinFromCache = true;
    std::lock_guard<std::mutex> cubinLock(cubinCacheMtx_);
    cubinCache_[cubinKey] = cubin;
  }

  auto compileAndStoreCubin = [&](std::string& linkFailure) -> bool {
    cubin.clear();
    if (!GpuKernelLauncher::compilePtxToCubin(ptxSrc.c_str(), ptxSrc.size(), cubin, &linkFailure) || cubin.empty()) {
      return false;
    }
    JitArtifactDiskCache::store(artifactRequest, cubin);
    std::lock_guard<std::mutex> cubinLock(cubinCacheMtx_);
    cubinCache_[cubinKey] = cubin;
    return true;
  };

  std::string linkFailure;
  if (!cubinFromCache) {
    compileAndStoreCubin(linkFailure);
  }

  std::string loadFailure;
  if (!cubin.empty()) {
    compiled.gpuModule = GpuKernelLauncher::loadPtxModule(cubin.data(), cubin.size(), &loadFailure);
    if (!compiled.gpuModule && cubinFromCache) {
      DSP_DIAG(COMPILE,
               "PtxGraphBackend: driver rejected cached %s CUBIN for [%d-%d] (%s); evicting and recompiling",
               artifactRequest.targetArch.c_str(), start, end, loadFailure.c_str());
      {
        std::lock_guard<std::mutex> cubinLock(cubinCacheMtx_);
        cubinCache_.erase(cubinKey);
      }
      JitArtifactDiskCache::evict(artifactRequest);
      linkFailure.clear();
      if (compileAndStoreCubin(linkFailure)) {
        loadFailure.clear();
        compiled.gpuModule = GpuKernelLauncher::loadPtxModule(cubin.data(), cubin.size(), &loadFailure);
      }
    }
  }
  if (!compiled.gpuModule) {
    // Seamless fallback (e.g. ZLUDA or driver without cuLink support): load PTX text directly.
    loadFailure.clear();
    compiled.gpuModule = GpuKernelLauncher::loadPtxModule(ptxSrc.c_str(), ptxSrc.size(), &loadFailure);
  }
  if (!compiled.gpuModule) return failCompilation("PTX module load failed: " + loadFailure);

  std::vector<JitStageKernel> stageKernels;
  for (const ptx_lane::PtxStageKernel& kernel : module.kernels) {
    JitStageKernel stage;
    stage.function = GpuKernelLauncher::getKernelFunc(compiled.gpuModule, kernel.entry.c_str());
    if (stage.function == nullptr)
      return failCompilation("stage kernel " + kernel.entry + " not found in the loaded PTX module");
    stage.entry = kernel.entry;
    stage.stage = kernel.stage;
    stageKernels.push_back(std::move(stage));
  }
  // Each stage kernel once in the module; a stage loop's kernels once per round in the launch list.
  reason = jitStageLaunchList(stageKernels, module.loops, plannedStages, compiled.stages);
  if (!reason.empty()) return failCompilation("stage launch list: " + reason);

  // Stream-local scratch is prepared by the execution/capture lifecycle,
  // which knows the actual private plan stream (the compiler does not).

  {
    std::lock_guard<std::mutex> auditLock(jitCompilationAuditMutex());
    lastCompilationAudit_ = compiled.audit;
    seg.compilationAudit = lastCompilationAudit_;
  }

  jitPublishCompiledKernel(key, cache_, cacheMtx_, compiled, kernelspec::kEnginePtx, members);
  moduleCleanup.published = true;
  seg.def.shapeKeyState.markCompiled(shapeKey);

  DSP_DIAG(JIT, "PtxGraphBackend: loaded segment [%d-%d] (%zu bytes PTX, shape key %lld)", start, end,
           ptxSrc.size(), static_cast<long long>(shapeKey));
  return true;
}

// ---- Execution (delegates to shared logic) ----

Status PtxGraphBackend::executeSegment(GraphSegment& seg, NativeSlot* slots,
                                        NDArray** externalInputs, int numExternalInputs,
                                        NDArray** outputSlots, int totalOutputSlots,
                                        void* stream) {
  const auto key = jitExecutionCacheKey(kernelspec::kEnginePtx, seg);
  return jitExecuteSegment(key, cache_, cacheMtx_, "PtxGraphBackend", slots, externalInputs, numExternalInputs,
                           outputSlots, totalOutputSlots, stream);
}

namespace {
// G1 / ADR-0144: PTX's DynamicExtentCountReader, same shared readback as
// NvrtcCompactionCountReader (jitLookupCompactionTotalScratch/
// jitReadBackCompactionCount) -- ADR-0144 extends Triton's scoped
// cudaEventSynchronize exception to this lane too.
class PtxCompactionCountReader : public kernelspec::DynamicExtentCountReader {
 public:
  PtxCompactionCountReader(const JitSegmentCacheKey& key, JitKernelCache& cache, std::mutex& cacheMtx)
      : key_(key), cache_(cache), cacheMtx_(cacheMtx) {}

  bool readBackCount(int slotIndex, const kernelspec::CoordinateCompactionContract& /*contract*/, void* stream,
                     LongType& outCount, std::string& reason) override {
    void* scratchDevice = nullptr;
    size_t scratchBytes = 0;
    size_t byteOffset = 0;
    if (!jitLookupCompactionTotalScratch(key_, cache_, cacheMtx_, stream, slotIndex, scratchDevice, scratchBytes,
                                         byteOffset, reason)) {
      return false;
    }
    if (byteOffset + sizeof(LongType) > scratchBytes) {
      reason = "recorded count offset exceeds the cached generic-scratch buffer for slot " +
               std::to_string(slotIndex);
      return false;
    }
    return jitReadBackCompactionCount(reinterpret_cast<const uint8_t*>(scratchDevice) + byteOffset, stream, outCount,
                                      reason);
  }

 private:
  JitSegmentCacheKey key_;
  JitKernelCache& cache_;
  std::mutex& cacheMtx_;
};
}  // namespace

// G1: DynamicOutputResizer-carrying overload, mirroring TritonGraphBackend's
// proven grow/launch/shrink structure and NvrtcGraphBackend's identical
// retarget of it. The DebugHelper::streamIsBeingCaptured() check is kept, matching
// Triton/NVRTC's posture: central admission already keeps every
// hasDynamicOutputSize() range off capture candidacy, so reaching here during
// capture would be a dispatch bug.
Status PtxGraphBackend::executeSegment(
    const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
    int totalOutputSlots, void* stream, DynamicOutputResizer* dynamicOutputResizer) {
  (void)request;
  if (!seg.def.rangeHasDataDependentExtent) {
    return executeSegment(seg, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots, stream);
  }

  void* actualStream = (stream != nullptr) ? *static_cast<void**>(stream) : nullptr;
  auto* errorRef = LaunchContext::defaultContext()->errorReference();
  auto fail = [&](const std::string& reason) {
    std::string message = reason + " [PTX data-dependent-extent segment " +
                          std::to_string(seg.def.startSlot) + "-" + std::to_string(seg.def.endSlot) +
                          ", G1, status=KERNEL_FAILURE (50)]";
    errorRef->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
    errorRef->setErrorMessage(message);
    DSP_DIAG_SEG(EXECUTE, seg.def.startSlot, "%s", message.c_str());
    return Status::KERNEL_FAILURE;
  };

  cudaStream_t ddStream = reinterpret_cast<cudaStream_t>(actualStream);
  if (DebugHelper::streamIsBeingCaptured(&ddStream)) {
    return fail("data-dependent-extent segment reached during CUDA graph capture");
  }
  if (dynamicOutputResizer == nullptr) {
    return fail("rangeHasDataDependentExtent segment admitted with no DynamicOutputResizer");
  }
  int ordinal = 0;
  if (cudaGetDevice(&ordinal) != cudaSuccess) {
    return fail("the executing device is unknown");
  }

  std::string growFailReason;
  if (kernelspec::growDataDependentOutputs(kernelspec::kEnginePtx, ordinal, slots, seg.def.startSlot,
                                           seg.def.endSlot, externalInputs, numExternalInputs, outputSlots,
                                           totalOutputSlots, dynamicOutputResizer, growFailReason) != Status::OK) {
    return fail(growFailReason);
  }

  Status launchStatus = executeSegment(seg, slots, externalInputs, numExternalInputs, outputSlots,
                                       totalOutputSlots, stream);
  if (launchStatus != Status::OK) return launchStatus;

  const auto key = jitExecutionCacheKey(kernelspec::kEnginePtx, seg);
  PtxCompactionCountReader countReader(key, cache_, cacheMtx_);
  std::string shrinkFailReason;
  if (kernelspec::shrinkDataDependentOutputs(kernelspec::kEnginePtx, ordinal, slots, seg.def.startSlot,
                                             seg.def.endSlot, externalInputs, numExternalInputs, outputSlots,
                                             totalOutputSlots, dynamicOutputResizer, countReader, actualStream,
                                             /*provenNonCaptured=*/true, shrinkFailReason) != Status::OK) {
    return fail(shrinkFailReason);
  }
  return Status::OK;
}

void PtxGraphBackend::prepareSegmentForCapture(GraphSegment& seg, void* stream) {
  jitPrepareSegmentForCapture(jitExecutionCacheKey(kernelspec::kEnginePtx, seg), cache_, cacheMtx_, stream);
}

Status PtxGraphBackend::refreshSegmentRuntimeValues(GraphSegment& seg, NativeSlot* slots, void* stream) {
  return jitRefreshSegmentRuntimeValues(jitExecutionCacheKey(kernelspec::kEnginePtx, seg), cache_, cacheMtx_, slots, stream);
}
void PtxGraphBackend::recordSegmentReplay(GraphSegment& seg, void* stream) {
  jitRecordSegmentReplay(jitExecutionCacheKey(kernelspec::kEnginePtx, seg), cache_, cacheMtx_, stream);
}

// ---- Cache invalidation (delegates to shared logic) ----

void PtxGraphBackend::invalidateCache() {
  jitInvalidateCache(cache_, cacheMtx_, lastCompilationAudit_);
  std::lock_guard<std::mutex> cubinLock(cubinCacheMtx_);
  cubinCache_.clear();
}

void PtxGraphBackend::invalidateCacheForSegments(
    const std::vector<const GraphSegment*>& segmentInstances) {
  for (const auto* seg : segmentInstances) jitInvalidateCacheForSegment(cache_, cacheMtx_, seg);
}

// ---- Audit ----

std::vector<CompilationAuditEntry> PtxGraphBackend::getLastCompilationAudit() const {
  std::lock_guard<std::mutex> auditLock(jitCompilationAuditMutex());
  return lastCompilationAudit_;
}


}  // namespace graph
}  // namespace sd
