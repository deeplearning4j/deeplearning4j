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


#include <graph/gpu/NvrtcGraphBackend.h>
#include <execution/LaunchContext.h>
#include <graph/DspDiagnostics.h>
#include <graph/gpu/GpuKernelLauncher.h>
#include <graph/gpu/JitArtifactDiskCache.h>
#include <graph/gpu/NvrtcKernelExprLane.h>
#include <graph/dispatch/ArtifactCacheWitness.h>
#include <graph/dispatch/DynamicOutputExtents.h>
#include <graph/kernelspec/RowDispatch.h>
#include <helpers/DebugHelper.h>
#include <system/common.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>

#include <exception>
#include <atomic>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {
namespace graph {

// The NVRTC lane's tables, registered once with the one lane registry
// (RowDispatch.h section 6). Admission and coverage answer from them.
static const bool kNvrtcLaneTablesRegistered =
    kernelspec::registerLaneTables(kernelspec::kEngineNvrtc, &nvrtc_lane::nvrtcKernelLane);

// ---- Singleton ----

NvrtcGraphBackend& NvrtcGraphBackend::getInstance() {
  // Published only after the constructor returns: a constructor that throws (jitRegisterDeviceProfiles reaching a
  // registerDeviceProfile rejection) leaves it null and the next call constructs again. std::call_once's retry after a
  // throw is not relied on (libstdc++ PR 66146). The fast path is one acquire load; the lock is held across the
  // construction.
  static std::atomic<NvrtcGraphBackend*> instance{nullptr};
  NvrtcGraphBackend* current = instance.load(std::memory_order_acquire);
  if (current != nullptr) return *current;
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  current = instance.load(std::memory_order_relaxed);
  if (current == nullptr) {
    current = new NvrtcGraphBackend();
    instance.store(current, std::memory_order_release);
  }
  return *current;
}

// The lane's device enumeration: one registered DeviceProfile per CUDA
// ordinal, which the central admission reads per slot.targetDeviceId.
NvrtcGraphBackend::NvrtcGraphBackend() {
  jitRegisterDeviceProfiles(kernelspec::kEngineNvrtc);
}

NvrtcGraphBackend::~NvrtcGraphBackend() {
  invalidateCache();
}

// ---- Lane identity ----

const char* NvrtcGraphBackend::kernelLaneEngine() const {
  return kNvrtcLaneTablesRegistered ? kernelspec::kEngineNvrtc : nullptr;
}

// ---- Availability ----

// NVRTC is linked into every CUDA build, so its presence proves nothing about
// this lane. The lane works only when the driver loads the CUBIN compileSegment
// emits (a PTX-translating driver such as ZLUDA does not load SASS). Probe once
// per device with the production compile options: compile, load, and resolve a
// trivial kernel. No launch and no synchronization; the probe module is never
// unloaded (cuModuleUnload synchronizes) and is released with the context. A
// usable device must have its enumerated DeviceProfile registered.
bool NvrtcGraphBackend::isAvailable() const {
  static std::mutex probeMtx;
  static std::unordered_map<int, bool> probedDevices;
  static std::atomic<uint64_t> s_availableDeviceMask{0};

  int device = -1;
  cudaError_t isAvailDeviceErr = cudaGetDevice(&device);
  if (isAvailDeviceErr != cudaSuccess) {
    // isAvailable() can be probed before the streamIsBeingCaptured guard below runs;
    // record rather than throw so a capture-time resolution attempt is never aborted.
    DebugHelper::clearExpectedCudaErrorNoexcept(isAvailDeviceErr,
        "NvrtcGraphBackend.cu: isAvailable cudaGetDevice failed");
    DSP_DIAG(BACKEND, "NvrtcGraphBackend: unavailable: no current CUDA device");
    return false;
  }

  if (device >= 0 && device < 64 &&
      (s_availableDeviceMask.load(std::memory_order_acquire) & (1ULL << device)) != 0) {
    return true;
  }

  std::lock_guard<std::mutex> lock(probeMtx);
  auto it = probedDevices.find(device);
  if (it != probedDevices.end()) return it->second;

  // Module loading is not legal inside a capture region. Resolution precedes
  // capture, so an unprobed device here is reported unavailable without
  // recording a verdict; the next resolution outside capture probes it.
  cudaStream_t captureCandidate = DebugHelper::currentCaptureStream();
  if (captureCandidate != nullptr && DebugHelper::streamIsBeingCaptured(&captureCandidate)) {
    DSP_DIAG(BACKEND, "NvrtcGraphBackend: device %d not probed: resolution inside graph capture",
             device);
    return false;
  }

  std::string reason;
  auto probe = [&]() -> bool {
    // Binds the primary context on threads that have not entered the runtime.
    cudaError_t probeSetDeviceErr = cudaSetDevice(device);
    if (probeSetDeviceErr != cudaSuccess) {
      // Reached only after the streamIsBeingCaptured guard above returned false: never
      // reached during an active capture.
      DebugHelper::clearExpectedCudaError(probeSetDeviceErr,
          "NvrtcGraphBackend.cu: isAvailable probe cudaSetDevice failed");
      reason = "cudaSetDevice failed";
      return false;
    }
    const std::string computeArch = getComputeArch();
    if (computeArch.empty()) {
      reason = "compute capability query failed";
      return false;
    }
    static const char* kProbeSource =
        "extern \"C\" __global__ void nvrtc_probe(float* p) { p[0] = 0.0f; }\n";
    nvrtcProgram prog;
    nvrtcResult res = nvrtcCreateProgram(&prog, kProbeSource, "nvrtc_probe.cu", 0, nullptr, nullptr);
    if (res != NVRTC_SUCCESS) {
      reason = std::string("nvrtcCreateProgram: ") + nvrtcGetErrorString(res);
      return false;
    }
    const std::string arch = "--gpu-architecture=" + computeArch;
    std::vector<const char*> opts = {arch.c_str()};
    jitAppendIeeeCompileOptions(opts);
    res = nvrtcCompileProgram(prog, static_cast<int>(opts.size()), opts.data());
    size_t cubinSize = 0;
    if (res == NVRTC_SUCCESS) res = nvrtcGetCUBINSize(prog, &cubinSize);
    std::vector<char> cubin;
    if (res == NVRTC_SUCCESS && cubinSize > 0) {
      cubin.resize(cubinSize);
      res = nvrtcGetCUBIN(prog, cubin.data());
    }
    nvrtcDestroyProgram(&prog);
    if (res != NVRTC_SUCCESS) {
      reason = "compile for " + computeArch + ": " + nvrtcGetErrorString(res);
      return false;
    }
    if (cubin.empty()) {
      reason = "NVRTC produced no CUBIN for " + computeArch;
      return false;
    }
    std::string loadFailure;
    void* module = GpuKernelLauncher::loadPtxModule(cubin.data(), cubin.size(), &loadFailure);
    if (module == nullptr) {
      reason = "the driver rejected the " + computeArch + " CUBIN: " + loadFailure;
      return false;
    }
    if (GpuKernelLauncher::getKernelFunc(module, "nvrtc_probe") == nullptr) {
      reason = "probe kernel not resolvable in the loaded " + computeArch + " module";
      return false;
    }
    jitRegisterDeviceProfiles(kernelspec::kEngineNvrtc);
    kernelspec::DeviceProfile profile;
    reason = kernelspec::findDeviceProfile(kernelspec::kEngineNvrtc, device, profile);
    return reason.empty();
  };

  const bool usable = probe();
  // A failed property query, compiler allocation or module load is not a
  // permanent device capability verdict. Retry at the next resolution;
  // only a successful production-artifact probe is cached.
  if (usable) {
    probedDevices[device] = true;
    if (device >= 0 && device < 64) {
      s_availableDeviceMask.fetch_or(1ULL << device, std::memory_order_release);
    }
  }
  if (usable) {
    DSP_DIAG(BACKEND, "NvrtcGraphBackend: device %d available", device);
  } else {
    DSP_DIAG(BACKEND, "NvrtcGraphBackend: device %d unavailable: %s", device, reason.c_str());
  }
  return usable;
}

bool NvrtcGraphBackend::isResolvable(
    const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_NVRTC_JIT ||
         request.executionMode == GraphExecutionMode::GEM_AUTO;
}

int NvrtcGraphBackend::resolutionPriority(
    const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_NVRTC_JIT ? 1000 : 600;
}

// ---- Compute arch ----

// Empty when the current device's compute capability cannot be queried.
// Forwards to the shared jitGetComputeArch (JitGraphBackendCommon.h) so
// PtxLibmModule's separately-compiled libm wrapper module targets the exact
// same arch string this lane does.
std::string NvrtcGraphBackend::getComputeArch() {
  return jitGetComputeArch();
}

// ---- Compilation ----

// A direct compile outside plan lowering (KernelPrimitiveLaneProbe) holds no plan
// request: the one built here carries the slot table alone, so a keyed external
// operand is described from the live arrays that caller holds host-current. Plan
// lowering (GraphBackendResolver::lowerSegment) calls the request overload.
bool NvrtcGraphBackend::compileSegment(GraphSegment& seg, NativeSlot* slots, NDArray** externalInputs,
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
// range); this function only compiles and loads the CUDA C module the lane
// emitted. Admission (the GraphBackend defaults over the registered tables)
// ran before the segment reached here, so a dispatch the lane cannot emit is
// an error, never a decline.
bool NvrtcGraphBackend::compileSegment(const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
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
    DSP_DIAG(COMPILE, "NvrtcGraphBackend: admitted segment [%d-%d] failed: %s", start, end, reason.c_str());
    throw std::runtime_error("NvrtcGraphBackend: " + reason);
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
        "NvrtcGraphBackend.cu: compileSegment cudaSetDevice failed");
    return failCompilation(std::string("cudaSetDevice failed: ") + cudaGetErrorString(deviceStatus));
  }
  // The registered profile admission ran against (one source of truth for
  // the cache key's profileKey).
  kernelspec::DeviceProfile device;
  std::string reason = kernelspec::findDeviceProfile(kernelspec::kEngineNvrtc, compileDevice, device);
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
  // ADR-0194 phase-4 witness (ArtifactCacheWitness.h, nvrtc): the lookup below, and the JIT disk store's later in this
  // compile, are this segment program's.
  kernelspec::ArtifactLookupScope witnessScope(start, end, &members);
  const auto witnessLookup = [&](bool hit, const char* missReason) {
    if (kernelspec::artifactCacheWitnessEnabled())
      kernelspec::witnessJitSegmentLookup(kernelspec::kEngineNvrtc, shapeKey, key.deviceProfileKey, key.deviceId,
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
          DSP_DIAG(COMPILE, "NvrtcKernelExprLane: %s is generated from KernelSpec %s (cached)",
                   slots[start + static_cast<int>(m)].ident.opName.c_str(), members[m].row->name.c_str());
      return true;
    }
    witnessLookup(false, it == cache_.end()
                             ? nullptr
                             : (it->second.bindingFingerprint != bindingFingerprint ? "binding_fingerprint"
                                                                                    : "total_slots"));
  }

  // ── Emission, driven by the dispatcher through the lane.
  nvrtc_lane::NvrtcKernelModule module;
  try {
    nvrtc_lane::NvrtcSimtLane lane;
    lane.simtInner().module = &module;
    if (members.size() == 1)
      kernelspec::emitDispatch(lane, nvrtc_lane::nvrtcKernelLane(), members[0]);
    else
      kernelspec::emitDispatchRange(lane, nvrtc_lane::nvrtcKernelLane(), members, published);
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
    const std::string planned = nvrtc_lane::NvrtcSimtLane::plannedStageCount(nvrtc_lane::nvrtcKernelLane(), members,
                                                                             published, plannedStages);
    if (!planned.empty()) return failCompilation("the stage plan: " + planned);
  }
  // The device-resolved lane bound (StageLaunchSchedule.h): every lanes > 0
  // stage must fold its row over at most this device's own maxWorkgroupSize
  // cooperating lanes. Module-text admission (NvrtcKernelExprLane.h's
  // beginKernel) could only check the engine-wide JIT_MAX_STAGE_LANES -- the
  // emitted text is device-blind -- so this is the one check that makes the
  // bound the device's own, and jitExecuteSegment's block = stage.lanes
  // launch can never submit a block the device rejects.
  for (const nvrtc_lane::NvrtcStageKernel& kernel : module.kernels) {
    const std::string lanesReason = kernelspec::stageLanesExceedDeviceLimit(kernel.stage.lanes, device);
    if (!lanesReason.empty()) return failCompilation(lanesReason);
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
  // for NvrtcCompactionCountReader's post-launch readback.
  jitRecordCompactionTotalScratch(compiled, members, module.scratch);
  for (int si = start; si <= end; ++si) {
    CompilationAuditEntry entry;
    entry.slotIndex = si;
    entry.opName = slots[si].ident.opName;
    entry.wasCompiled = true;
    compiled.audit.push_back(entry);
  }

  const std::string cudaSrc = nvrtc_lane::nvrtcModuleSource(module);
  // A permanent structural size probe (not a cap): a let-binding regression
  // would blow the generated source up again, so its size stays visible.
  DSP_DIAG(JIT, "NvrtcGraphBackend: segment [%d-%d] (%d slots) generated %zu bytes of CUDA C in %zu stage kernels",
           start, end, end - start + 1, cudaSrc.size(), module.kernels.size());
  jitDiagModuleText("NvrtcGraphBackend", start, end, cudaSrc);

  const std::string computeArch = getComputeArch();
  if (computeArch.empty())
    return failCompilation("compute capability query failed for device " + std::to_string(compileDevice));

  // IEEE division/sqrt and denormals pinned explicitly; never fast-math.
  const std::string arch = "--gpu-architecture=" + computeArch;
  std::vector<const char*> opts = {arch.c_str()};
  jitAppendIeeeCompileOptions(opts);

  // ADR-0175: the CUBIN of an identical earlier compile (same NVRTC, options and
  // generated source, compared byte for byte) is reused from the DSP persistent
  // cache instead of recompiling it in every process.
  int nvrtcMajor = 0, nvrtcMinor = 0;
  nvrtcVersion(&nvrtcMajor, &nvrtcMinor);
  JitArtifactRequest artifactRequest;
  artifactRequest.engine = "nvrtc";
  artifactRequest.compilerVersion = "nvrtc-" + std::to_string(nvrtcMajor) + "." + std::to_string(nvrtcMinor);
  artifactRequest.targetArch = computeArch;
  for (const char* option : opts) artifactRequest.options.emplace_back(option);
  artifactRequest.source = &cudaSrc;
  std::vector<char> cubin;
  // A real NVRTC compile into `cubin`, published to the artifact cache. Returns
  // the failure message, empty on success.
  auto compileCubin = [&]() -> std::string {
    cubin.clear();
    // Bundle-only (GraphCompilationPolicy): the CUBIN must come from the
    // artifact cache; generating one at run time is forbidden.
    if (!request.runtimeCompilationAllowed)
      return "runtime compilation is forbidden (bundle-only policy) and no cached " + computeArch +
             " CUBIN matches this segment";
    nvrtcProgram prog = nullptr;
    struct ProgramCleanup {
      nvrtcProgram& program;
      ~ProgramCleanup() { if (program != nullptr) nvrtcDestroyProgram(&program); }
    } programCleanup{prog};
    nvrtcResult nvRes = nvrtcCreateProgram(&prog, cudaSrc.c_str(), "nvrtc_module.cu", 0, nullptr, nullptr);
    if (nvRes != NVRTC_SUCCESS)
      return std::string("nvrtcCreateProgram failed: ") + nvrtcGetErrorString(nvRes);

    nvRes = nvrtcCompileProgram(prog, static_cast<int>(opts.size()), opts.data());
    if (nvRes != NVRTC_SUCCESS) {
      size_t logSize = 0;
      std::string compilerLog;
      if (nvrtcGetProgramLogSize(prog, &logSize) == NVRTC_SUCCESS && logSize > 1) {
        compilerLog.resize(logSize, '\0');
        if (nvrtcGetProgramLog(prog, &compilerLog[0]) == NVRTC_SUCCESS) {
          if (!compilerLog.empty() && compilerLog.back() == '\0') compilerLog.pop_back();
        } else {
          compilerLog = "NVRTC compiler log retrieval failed";
        }
        DSP_DIAG(COMPILE, "NvrtcGraphBackend: compilation failed for segment [%d-%d]:\n%s", start, end,
                 compilerLog.c_str());
      }
      return std::string("NVRTC compilation for ") + computeArch + " failed: " + nvrtcGetErrorString(nvRes) +
             (compilerLog.empty() ? "" : "\n" + compilerLog);
    }

    // The lane's artifact is the sm_XX CUBIN (no driver PTX JIT, so no PTX
    // version mismatch). A missing CUBIN is a failed compile, not a PTX retry.
    size_t cubinSize = 0;
    nvRes = nvrtcGetCUBINSize(prog, &cubinSize);
    if (nvRes == NVRTC_SUCCESS && cubinSize > 0) {
      cubin.resize(cubinSize);
      nvRes = nvrtcGetCUBIN(prog, cubin.data());
    }
    nvrtcDestroyProgram(&prog);
    prog = nullptr;
    if (nvRes != NVRTC_SUCCESS) return std::string("CUBIN retrieval failed: ") + nvrtcGetErrorString(nvRes);
    if (cubin.empty()) return "NVRTC produced no CUBIN for " + computeArch;
    JitArtifactDiskCache::store(artifactRequest, cubin);
    return std::string();
  };
  const bool cubinFromCache = JitArtifactDiskCache::load(artifactRequest, cubin);
  if (!cubinFromCache) {
    const std::string compileFailure = compileCubin();
    if (!compileFailure.empty()) return failCompilation(compileFailure);
  }

  struct ModuleCleanup {
    JitCompiledKernel& kernel;
    bool published = false;
    ~ModuleCleanup() { if (!published) jitReleaseCompiledKernel(kernel); }
  } moduleCleanup{compiled};
  reason = jitBindRuntimeState(compiled, members, start, compileDevice, &module.dispatchKernel);
  if (!reason.empty()) return failCompilation(reason);
  std::string loadFailure;
  compiled.gpuModule = GpuKernelLauncher::loadPtxModule(cubin.data(), cubin.size(), &loadFailure);
  if (!compiled.gpuModule && cubinFromCache) {
    // The entry passed the identity and digest checks, yet this driver cannot
    // load it: evict it so no later process is served it, and recompile once.
    DSP_DIAG(COMPILE, "NvrtcGraphBackend: driver rejected the cached %s CUBIN for [%d-%d] (%s); evicting and "
             "recompiling", computeArch.c_str(), start, end, loadFailure.c_str());
    JitArtifactDiskCache::evict(artifactRequest);
    const std::string compileFailure = compileCubin();
    if (!compileFailure.empty()) return failCompilation(compileFailure);
    loadFailure.clear();
    compiled.gpuModule = GpuKernelLauncher::loadPtxModule(cubin.data(), cubin.size(), &loadFailure);
  }
  if (!compiled.gpuModule) return failCompilation("the driver rejected the " + computeArch + " CUBIN: " + loadFailure);

  std::vector<JitStageKernel> stageKernels;
  for (const nvrtc_lane::NvrtcStageKernel& kernel : module.kernels) {
    JitStageKernel stage;
    stage.function = GpuKernelLauncher::getKernelFunc(compiled.gpuModule, kernel.entry.c_str());
    if (stage.function == nullptr)
      return failCompilation("stage kernel " + kernel.entry + " not found in the loaded CUBIN module");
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

  jitPublishCompiledKernel(key, cache_, cacheMtx_, compiled, kernelspec::kEngineNvrtc, members);
  moduleCleanup.published = true;
  seg.def.shapeKeyState.markCompiled(shapeKey);

  DSP_DIAG(JIT, "NvrtcGraphBackend: compiled segment [%d-%d] (shape key %lld)", start, end,
           static_cast<long long>(shapeKey));
  return true;
}

// ---- Execution (delegates to shared logic) ----

Status NvrtcGraphBackend::executeSegment(GraphSegment& seg, NativeSlot* slots,
                                          NDArray** externalInputs, int numExternalInputs,
                                          NDArray** outputSlots, int totalOutputSlots,
                                          void* stream) {
  const auto key = jitExecutionCacheKey(kernelspec::kEngineNvrtc, seg);
  return jitExecuteSegment(key, cache_, cacheMtx_, "NvrtcGraphBackend", slots, externalInputs, numExternalInputs,
                           outputSlots, totalOutputSlots, stream);
}

namespace {
// G1 / ADR-0144: NVRTC's DynamicExtentCountReader (kernelspec::
// DynamicOutputExtents.h). ADR-0144 extends Triton's scoped
// cudaEventSynchronize exception to NVRTC (and PTX, Vulkan): this
// reader performs the identical one-blocking-wait readback
// (jitReadBackCompactionCount, shared with PTX) against the scratch element
// jitLookupCompactionTotalScratch locates for this lane's own compiled-kernel
// cache -- never a second recipe. shrinkDataDependentOutputs()'s caller
// (executeSegment below) has already proven this call cannot be reached from
// inside a CUDA graph capture/replay region before constructing this reader.
class NvrtcCompactionCountReader : public kernelspec::DynamicExtentCountReader {
 public:
  NvrtcCompactionCountReader(const JitSegmentCacheKey& key, JitKernelCache& cache, std::mutex& cacheMtx)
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

// G1: DynamicOutputResizer-carrying overload. Mirrors TritonGraphBackend's
// proven grow/launch/shrink structure (TritonGraphBackend_execute.cu)
// exactly, built on the same lane-neutral kernelspec::
// growDataDependentOutputs/shrinkDataDependentOutputs this backend shares
// with Triton, PTX, Vulkan and OpenVINO. The DebugHelper::streamIsBeingCaptured()
// check below matches Triton's own posture: central admission
// (RowDispatchTemplates.h's admitDispatch, gated on this lane's
// LaneTableTraits::dataDependentExtents, JitSimtLane.h) already keeps every
// rangeHasDataDependentExtent segment off this backend's own capture-eligible
// ranges (NativeSlot::isCapturable() excludes hasDynamicOutputSize() slots
// from capture candidacy in the first place), so reaching here during
// capture would be a dispatch bug, not a recoverable condition.
Status NvrtcGraphBackend::executeSegment(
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
    std::string message = reason + " [NVRTC data-dependent-extent segment " +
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
  if (kernelspec::growDataDependentOutputs(kernelspec::kEngineNvrtc, ordinal, slots, seg.def.startSlot,
                                           seg.def.endSlot, externalInputs, numExternalInputs, outputSlots,
                                           totalOutputSlots, dynamicOutputResizer, growFailReason) != Status::OK) {
    return fail(growFailReason);
  }

  Status launchStatus = executeSegment(seg, slots, externalInputs, numExternalInputs, outputSlots,
                                       totalOutputSlots, stream);
  if (launchStatus != Status::OK) return launchStatus;

  const auto key = jitExecutionCacheKey(kernelspec::kEngineNvrtc, seg);
  NvrtcCompactionCountReader countReader(key, cache_, cacheMtx_);
  std::string shrinkFailReason;
  if (kernelspec::shrinkDataDependentOutputs(kernelspec::kEngineNvrtc, ordinal, slots, seg.def.startSlot,
                                             seg.def.endSlot, externalInputs, numExternalInputs, outputSlots,
                                             totalOutputSlots, dynamicOutputResizer, countReader, actualStream,
                                             /*provenNonCaptured=*/true, shrinkFailReason) != Status::OK) {
    return fail(shrinkFailReason);
  }
  return Status::OK;
}

void NvrtcGraphBackend::prepareSegmentForCapture(GraphSegment& seg, void* stream) {
  jitPrepareSegmentForCapture(jitExecutionCacheKey(kernelspec::kEngineNvrtc, seg), cache_, cacheMtx_, stream);
}

Status NvrtcGraphBackend::refreshSegmentRuntimeValues(GraphSegment& seg, NativeSlot* slots, void* stream) {
  return jitRefreshSegmentRuntimeValues(jitExecutionCacheKey(kernelspec::kEngineNvrtc, seg), cache_, cacheMtx_, slots, stream);
}
void NvrtcGraphBackend::recordSegmentReplay(GraphSegment& seg, void* stream) {
  jitRecordSegmentReplay(jitExecutionCacheKey(kernelspec::kEngineNvrtc, seg), cache_, cacheMtx_, stream);
}

// ---- Cache invalidation (delegates to shared logic) ----

void NvrtcGraphBackend::invalidateCache() {
  jitInvalidateCache(cache_, cacheMtx_, lastCompilationAudit_);
}

void NvrtcGraphBackend::invalidateCacheForSegments(
    const std::vector<const GraphSegment*>& segmentInstances) {
  for (const auto* seg : segmentInstances) jitInvalidateCacheForSegment(cache_, cacheMtx_, seg);
}

// ---- Audit ----

std::vector<CompilationAuditEntry> NvrtcGraphBackend::getLastCompilationAudit() const {
  std::lock_guard<std::mutex> auditLock(jitCompilationAuditMutex());
  return lastCompilationAudit_;
}


}  // namespace graph
}  // namespace sd
