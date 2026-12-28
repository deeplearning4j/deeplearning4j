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
// TritonGraphBackend::compileSegment: the segment's slots, each dispatched
// once by the central dispatcher (kernelspec::dispatchSlot), grouped into
// ranges the dispatcher chains (kernelspec::planDispatchRange, admitted on
// Triton's registered lane tables by tritonRangeRejection), emitted stage by
// stage (emitTritonStages) and compiled to GPU binaries. A slot the lane
// cannot translate runs natively between the compiled ranges. Nothing here
// reads an op's row, category or name to choose a path.
//

#include <config.h>

#if HAVE_TRITON

#include <array/DataTypeUtils.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/DspDiagnostics.h>
#include <graph/ModeContract.h>
#include <helpers/DebugHelper.h>
#include <graph/gpu/TritonGraphBackend.h>
#include <graph/gpu/TritonGraphBackend_internal.h>
#include <graph/gpu/TritonKernelExprLane.h>
#include <graph/gpu/TritonSegmentPlanner.h>
#include <graph/kernelspec/CompactionTemplates.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/ProgramIdioms.h>
#include <graph/dispatch/ArtifactCacheWitness.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <helpers/logger.h>
#include <memory/MemoryReport.h>
#include <memory/MemoryUtils.h>
#include <ops/declarable/DeclarableOp.h>
#include <system/Environment.h>
#if defined(SD_LEVEL_ZERO) && defined(HAVE_LEVELZERO)
#include <graph/gpu/TritonCudaDriverDispatch.h>
#endif

#if !defined(SD_CUDA) && !(defined(SD_LEVEL_ZERO) && defined(HAVE_LEVELZERO))
#error "TritonGraphBackend_compile.cu is built only by the CUDA and Level Zero chips (MainBuildFlow.cmake)"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#endif
#if defined(__linux__)
#include <malloc.h>
#endif

// Stack size for Triton compile worker threads (64 MB).
// MLIR's CoalescePass uses recursive getBackwardSliceImpl/getForwardSliceImpl
// that recurse to the full depth of the SSA def-use chain. For large fused
// ranges this can exceed 1000 recursive frames, each consuming several KB of
// stack. The default std::thread stack (8 MB on Linux) is insufficient.
static constexpr size_t TRITON_COMPILE_WORKER_STACK_SIZE = 64 * 1024 * 1024;

namespace sd {
namespace graph {

using namespace triton_internal;

namespace {

// Runs `worker` on up to `count` threads with TRITON_COMPILE_WORKER_STACK_SIZE
// stacks and joins them. Workers drain a shared queue, so a thread the OS
// refuses only lowers parallelism. Returns how many threads ran.
int runOnCompileStacks(int count, const std::function<void()>& worker) {
  struct WorkerArgument {
    const std::function<void()>* body;
  };
  WorkerArgument argument{&worker};
#ifdef _WIN32
  std::vector<HANDLE> handles;
  for (int i = 0; i < count; ++i) {
    HANDLE handle = CreateThread(
        nullptr, TRITON_COMPILE_WORKER_STACK_SIZE,
        [](LPVOID raw) -> DWORD {
          (*static_cast<WorkerArgument*>(raw)->body)();
          return 0;
        },
        &argument, STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
    if (handle == nullptr) {
      DSP_DIAG(COMPILE, "TritonGraphBackend: CreateThread failed for compile worker %d (err=%lu)", i,
               GetLastError());
      continue;
    }
    handles.push_back(handle);
  }
  for (HANDLE handle : handles) {
    WaitForSingleObject(handle, INFINITE);
    CloseHandle(handle);
  }
  return static_cast<int>(handles.size());
#else
  pthread_attr_t attributes;
  pthread_attr_init(&attributes);
  pthread_attr_setstacksize(&attributes, TRITON_COMPILE_WORKER_STACK_SIZE);
  std::vector<pthread_t> threads;
  for (int i = 0; i < count; ++i) {
    pthread_t thread;
    const int rc = pthread_create(
        &thread, &attributes,
        [](void* raw) -> void* {
          (*static_cast<WorkerArgument*>(raw)->body)();
          return nullptr;
        },
        &argument);
    if (rc != 0) {
      DSP_DIAG(COMPILE, "TritonGraphBackend: pthread_create failed for compile worker %d (rc=%d)", i, rc);
      continue;
    }
    threads.push_back(thread);
  }
  pthread_attr_destroy(&attributes);
  for (pthread_t thread : threads) pthread_join(thread, nullptr);
  return static_cast<int>(threads.size());
#endif
}

// rangeVisibleOutputs, rangeStorageHazard and the per-slot dispatch/
// admission + range-chaining loops below used to be defined here, one copy
// each, with a second, near-duplicate copy in TritonCpuGraphBackend.cpp.
// They are now TritonSegmentPlanner.h's shared dispatchAndAdmitSlots/
// planCompileSegment -- see that header for the single rule each one now
// follows (in particular rangeVisibleOutputs' "produced but never consumed
// inside" terminal-value rule and the always-on storage-hazard check).

// The triton-cuda/hip/level-zero implementation of TritonSegmentPlanner.h's
// primitive seam: resolves/binds the CUDA device this segment compiles
// against from the segment's own targetDeviceId (unchanged from this file's
// previous inline device-resolution block), reads an array's storage
// through its device pointer, and resolves a dispatch's RUNTIME_STATE
// binding at admission time through the existing GPU-only device-lease
// infrastructure (GpuRuntimeStateBinding.h), storing the resolved binding
// into this segment compile's own `randomBindings` table for Step 4 below
// to read back by slot.
#if defined(SD_CUDA)
class GpuTritonPlanningTarget : public TritonPlanningTarget {
 public:
  GpuTritonPlanningTarget(int segStartSlot, int segEndSlot, std::vector<GpuRuntimeStateBinding>& randomBindings)
      : segStartSlot_(segStartSlot), segEndSlot_(segEndSlot), randomBindings_(randomBindings) {}

  std::string resolveCompileDevice(int requestedDeviceId, int& resolvedDeviceId) override {
    int activeDevice = -1;
    cudaError_t activeDeviceErr = cudaGetDevice(&activeDevice);
    if (activeDeviceErr != cudaSuccess) {
      DSP_DIAG(BACKEND, "TritonGraphBackend::compileSegment: cudaGetDevice failed for segment [%d-%d]: %s",
               segStartSlot_, segEndSlot_, cudaGetErrorString(activeDeviceErr));
      // compileSegment is compile-time only (may run on a std::async precompilation
      // thread); never reached while a graph capture is in flight.
      DebugHelper::clearExpectedCudaError(activeDeviceErr,
          "TritonGraphBackend_compile.cu: compileSegment cudaGetDevice failed");
      return std::string("cudaGetDevice failed: ") + cudaGetErrorString(activeDeviceErr);
    }

    int compileDevice = activeDevice;
    if (requestedDeviceId >= 0) {
      int deviceCount = 0;
      cudaError_t countErr = cudaGetDeviceCount(&deviceCount);
      if (countErr != cudaSuccess || deviceCount <= 0) {
        DSP_DIAG(BACKEND, "TritonGraphBackend::compileSegment: failed to query CUDA device count "
                 "for segment [%d-%d] targetDeviceId=%d: %s",
                 segStartSlot_, segEndSlot_, requestedDeviceId, cudaGetErrorString(countErr));
        DebugHelper::clearExpectedCudaError(countErr,
            "TritonGraphBackend_compile.cu: compileSegment cudaGetDeviceCount failed");
        return std::string("cudaGetDeviceCount failed or returned no devices: ") + cudaGetErrorString(countErr);
      }
      if (requestedDeviceId >= deviceCount) {
        DSP_DIAG(BACKEND, "TritonGraphBackend::compileSegment: invalid targetDeviceId=%d for segment [%d-%d] "
                 "(deviceCount=%d)",
                 requestedDeviceId, segStartSlot_, segEndSlot_, deviceCount);
        return "target device " + std::to_string(requestedDeviceId) + " is outside CUDA device count " +
               std::to_string(deviceCount);
      }
      compileDevice = requestedDeviceId;
    }

    // Always call cudaSetDevice -- not just when compileDevice != activeDevice.
    // On std::async precompilation threads the CUDA primary context may not be
    // initialized at all (cudaGetDevice returns 0 by default, but no context is
    // bound). Without an explicit cudaSetDevice, subsequent driver API calls
    // (cuModuleLoadDataEx, cuFuncSetAttribute) operate on an uninitialized or
    // wrong context, causing misaligned-address and kernel-launch failures.
    cudaError_t setDeviceErr = cudaSetDevice(compileDevice);
    if (setDeviceErr != cudaSuccess) {
      DSP_DIAG(BACKEND, "TritonGraphBackend::compileSegment: failed to set CUDA device %d for segment [%d-%d]: %s",
               compileDevice, segStartSlot_, segEndSlot_, cudaGetErrorString(setDeviceErr));
      DebugHelper::clearExpectedCudaError(setDeviceErr,
          "TritonGraphBackend_compile.cu: compileSegment cudaSetDevice failed");
      return std::string("cudaSetDevice failed: ") + cudaGetErrorString(setDeviceErr);
    }

    resolvedDeviceId = compileDevice;
    return "";
  }

  void* storagePointer(DataBuffer* buffer) const override {
    return buffer != nullptr ? buffer->special() : nullptr;
  }

  std::string admitRuntimeState(const kernelspec::RowDispatch& dispatch, int slotIndex) override {
    return gpuResolveRuntimeStateBinding(dispatch, randomBindings_[static_cast<size_t>(slotIndex - segStartSlot_)]);
  }

 private:
  int segStartSlot_;
  int segEndSlot_;
  std::vector<GpuRuntimeStateBinding>& randomBindings_;
};
#else
// The Level Zero implementation of the same seam (ADR-0193 section 4). A Level
// Zero device is addressed by ordinal through the chip's one runtime
// (LevelZeroDeviceRuntime); nothing is bound per thread, so resolving the
// ordinal is the whole device step. The launcher mirrors each array's host
// buffer into one device copy (LevelZeroBufferMirrors: one host range, one
// device range), so storage is compared through the host buffer. A
// dispatch's RUNTIME_STATE binding is resolved from the central fields alone
// (kernelspec::randomBindingWords); the launcher stages its words on the host
// once per execution (kernelspec::RuntimeStateStaging), so there is no device
// lease to prepare.
class GpuTritonPlanningTarget : public TritonPlanningTarget {
 public:
  GpuTritonPlanningTarget(int segStartSlot, int segEndSlot, std::vector<GpuRuntimeStateBinding>& randomBindings)
      : segStartSlot_(segStartSlot), segEndSlot_(segEndSlot), randomBindings_(randomBindings) {}

  std::string resolveCompileDevice(int requestedDeviceId, int& resolvedDeviceId) override {
    const int deviceCount = tritonGetDeviceCount();
    if (deviceCount <= 0) return "the Level Zero driver lists no GPU";
    const int device = requestedDeviceId >= 0 ? requestedDeviceId : tritonGetCurrentDevice();
    if (device < 0 || device >= deviceCount) {
      DSP_DIAG(BACKEND, "TritonGraphBackend::compileSegment: device %d (requested %d) for segment [%d-%d] is "
               "outside the Level Zero device count %d",
               device, requestedDeviceId, segStartSlot_, segEndSlot_, deviceCount);
      return "target device " + std::to_string(device) + " is outside Level Zero device count " +
             std::to_string(deviceCount);
    }
    resolvedDeviceId = device;
    return "";
  }

  void* storagePointer(DataBuffer* buffer) const override {
    return buffer != nullptr ? buffer->primary() : nullptr;
  }

  std::string admitRuntimeState(const kernelspec::RowDispatch& dispatch, int slotIndex) override {
    GpuRuntimeStateBinding& out = randomBindings_[static_cast<size_t>(slotIndex - segStartSlot_)];
    out = GpuRuntimeStateBinding();
    const kernelspec::RandomBindingWords words = kernelspec::randomBindingWords(dispatch);
    if (!words.ok()) return words.reason;
    bool generator = false;
    for (size_t index = 0; index < dispatch.runtimeState.size(); ++index) {
      if (kernelspec::runtimeStateContent(dispatch, index) != kernelspec::RuntimeStateContent::GENERATOR) continue;
      if (generator) return "one dispatch declares multiple generator operands";
      if (dispatch.runtimeState[index].strides != std::vector<LongType>{1})
        return "the runtime state operand is not the central dense UINT32[4] generator";
      generator = true;
    }
    out.descriptor = dispatch;
    out.source = words.source;
    out.advanceSteps = words.advanceSteps;
    return "";
  }

 private:
  int segStartSlot_;
  int segEndSlot_;
  std::vector<GpuRuntimeStateBinding>& randomBindings_;
};
#endif

}  // namespace

bool TritonGraphBackend::compileSegmentRanges(const GraphBackendRequest& request, GraphSegment& seg,
                                              NativeSlot* slots,
                                              NDArray** externalInputs, int numExternalInputs,
                                              NDArray** outputSlots, int totalOutputSlots,
                                              LongType shapeKey,
                                              int totalSlots,
                                              int* requestedOutputSlotIndices,
                                              int numRequestedOutputs) {
  // One compile range: consecutive admitted slots the dispatcher chains (or
  // a single admitted slot), and what compiling it produced.
  struct CompileRange {
    int first = 0;
    int last = 0;
    std::vector<kernelspec::RowDispatch> members;
    std::vector<int> memberSlots;
    std::vector<LongType> visibleOutputs;
    std::vector<CompiledKernel> kernels;
    std::vector<kernelspec::KernelScratch> scratch;
    // TritonStagedDispatch::launchOrder: each an index into `kernels` (one per stage), a stage loop's range
    // repeated in place.
    std::vector<size_t> launchOrder;
    kernelspec::DispatchKernel rangeKernel;
    bool hasCustomStage = false;
    TritonIRModule customStage;
    std::string failure;
  };

  // Every decline replaces the previous audit. Never let another segment's
  // audit explain this one.
  auto failSegment = [&](const std::string& reason, bool admitted = false) -> bool {
    lastCompilationAudit_.clear();
    for (int s = seg.def.startSlot; s <= seg.def.endSlot; ++s) {
      CompilationAuditEntry entry;
      entry.slotIndex = s;
      entry.opName = slots[s].ident.opName;
      entry.wasCompiled = false;
      entry.isNativeHandled = false;
      entry.reason = reason;
      lastCompilationAudit_.push_back(std::move(entry));
    }
    seg.compilationAudit = lastCompilationAudit_;
    DSP_DIAG(COMPILE, "TritonGraphBackend: segment [%d-%d] failed: %s",
             seg.def.startSlot, seg.def.endSlot, reason.c_str());
    DSP_DIAG(FALLBACK, "TritonGraphBackend: segment [%d-%d]: %s%s",
             seg.def.startSlot, seg.def.endSlot, reason.c_str(),
             admitted ? "; admitted build failed; native substitution is forbidden (ADR-0141)" : "");
    if (admitted) THROW_EXCEPTION(reason.c_str());
    return false;
  };

  // Compile-time contract: outputSlots entries are either dereferenceable or
  // null. Requested-output slots can hold uninitialized placeholder NDArrays
  // (poison shape descriptors) before their producer runs; every reader below
  // treats a null entry as unknown, so present placeholders as null here.
  std::vector<NDArray*> sanitizedOutputSlots;
  if (outputSlots != nullptr && totalOutputSlots > 0) {
    sanitizedOutputSlots.assign(outputSlots, outputSlots + totalOutputSlots);
    int placeholderCount = 0;
    for (auto& entry : sanitizedOutputSlots) {
      if (entry != nullptr && !entry->hasValidShapeInfo()) {
        entry = nullptr;
        placeholderCount++;
      }
    }
    if (placeholderCount > 0) {
      DSP_DIAG(COMPILE, "TritonGraphBackend::compileSegment: seg[%d-%d] nulled %d uninitialized "
               "output-slot placeholder(s); cached slot metadata will be used",
               seg.def.startSlot, seg.def.endSlot, placeholderCount);
    }
    outputSlots = sanitizedOutputSlots.data();
  }

  // Step 1 below needs `randomBindings` sized and in scope before the
  // target primitive that fills it (admitRuntimeState) can run; this is the
  // same table the device-resolution primitive and Step 4's finalize pass
  // share through `target`.
  const int segmentOpsForTarget = seg.def.endSlot - seg.def.startSlot + 1;
  std::vector<GpuRuntimeStateBinding> randomBindings(static_cast<size_t>(segmentOpsForTarget));
  GpuTritonPlanningTarget target(seg.def.startSlot, seg.def.endSlot, randomBindings);

  // Resolves the compile-device ordinal from the segment's own slot the
  // same way for every Triton target (TritonSegmentPlanner.h); the CUDA
  // primitive below binds it (cudaSetDevice) exactly as this block always
  // has.
  int compileDevice = -1;
  {
    const std::string deviceFailure = resolveSegmentCompileDevice(slots, seg.def.startSlot, target, compileDevice);
    if (!deviceFailure.empty()) return failSegment(deviceFailure);
  }

  auto& cacheEnv = Environment::getInstance();
  bool cacheGraphCapture = cacheEnv.tritonGraphCapture();
  // Include a hash of segment-internal output dtypes so that FLOAT32 and INT8
  // kernels for the same shapes produce distinct cache entries.
  // computeSegmentShapeKey() only hashes dtype for cross-segment inputs; this
  // covers the segment-owned intermediates (e.g. dequantised INT8 K/V arrays).
  size_t cacheDtypeHash = computeSegInternalDtypeHash(slots, seg.def.startSlot, seg.def.endSlot,
                                                       externalInputs, numExternalInputs,
                                                       outputSlots, totalOutputSlots);
  SegmentCacheKey key(seg.def.startSlot, seg.def.endSlot, shapeKey, compileDevice, cacheGraphCapture, &seg,
                      cacheDtypeHash);
  // ADR-0194 phase-4 witness (ArtifactCacheWitness.h, triton): the memory lookup below. A hit is served before the
  // segment is dispatched (its program is not known here); a miss is witnessed once dispatch admission names the
  // program, or with an unknown program on a failure before it.
  const auto witnessMemoryLookup = [&](bool hit, const kernelspec::ArtifactLookupProgram& program,
                                       const char* missReason) {
    kernelspec::witnessTritonSegmentLookup(shapeKey, compileDevice, cacheGraphCapture, &seg, cacheDtypeHash,
                                           key.dispatchFingerprint, program, hit, missReason);
  };
  const kernelspec::ArtifactLookupProgram unknownProgram =
      kernelspec::artifactLookupProgram(seg.def.startSlot, seg.def.endSlot, nullptr);

  {
    std::lock_guard<std::mutex> lock(cacheMtx_);
    auto it = cache_.find(key);
    if (it != cache_.end()) {
      // Already compiled for this shape
      witnessMemoryLookup(true, unknownProgram, nullptr);
#if defined(SD_CUDA)
      gpuArtifactCacheReused(it->second.evidence);
#endif
      lastCompilationAudit_ = it->second.audit;
      seg.compilationAudit = lastCompilationAudit_;
      totalCacheHits_++;
      // Modules are still resident on cache hit -- check the warn threshold
      // here too so the diagnostic fires even when no fresh module load
      // happened during this compileSegment call.
      auto& residencyKnobs = sd::Environment::getInstance().triton();
      if (residencyKnobs.moduleResidencyWarnBytes() > 0) {
        residencyWarn_.check("TritonGraphBackend", compileDevice,
                             static_cast<int64_t>(getResidentModuleBytes(compileDevice)),
                             residencyKnobs.moduleResidencyBudgetBytes(),
                             kTritonResidencyRemedy);
      }
      return true;
    }
    if (failedCache_.find(key) != failedCache_.end()) {
      witnessMemoryLookup(false, unknownProgram, "previously_failed");
      DSP_DIAG(COMPILE, "TritonGraphBackend::compileSegment: skipping previously failed segment [%d-%d] "
               "(shapeKey=%lld, deviceId=%d)",
               seg.def.startSlot, seg.def.endSlot, shapeKey, compileDevice);
      return failSegment("previous compilation produced no sub-kernels or native ranges", true);
    }
  }

  // The device the dispatcher admits against: the profile the constructor
  // registered for the compile device.
  kernelspec::DeviceProfile device;
  const std::string profileRejection = kernelspec::findDeviceProfile(kernelspec::kEngineTriton, compileDevice, device);
  if (!profileRejection.empty()) {
    witnessMemoryLookup(false, unknownProgram, nullptr);
    return failSegment(profileRejection);
  }

  // A loop body compiled after its loop exited reads a dead Switch output;
  // dsp::compileViewOutputSlots substitutes the array that output forwards.
  // Dispatch, the storage check and emission read this view, never write it.
  std::vector<NDArray*> compileView = dsp::compileViewOutputSlots(
      slots, totalSlots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
  NDArray** compileSlots = compileView.empty() ? outputSlots : compileView.data();

  // -- Step 1: one central dispatch and one admission per slot (shared with
  // the host-CPU Triton backend; TritonSegmentPlanner.h). An admitted slot
  // whose runtime state has no binding fails closed (ADR-0141): it is never
  // bound by guess and never moved to native. --
  const int first = seg.def.startSlot;
  bool admittedFailure = false;
  TritonDispatchAdmission admission;
  {
    const std::string dispatchFailure =
        dispatchAndAdmitSlots(device, request, slots, seg.def.startSlot, seg.def.endSlot, totalSlots, compileSlots,
                              totalOutputSlots, externalInputs, numExternalInputs, target, admittedFailure, admission);
    if (!dispatchFailure.empty()) {
      witnessMemoryLookup(false, unknownProgram, nullptr);
      return failSegment(dispatchFailure, admittedFailure);
    }
  }
  // The memory lookup above missed: its program is the admitted slots'. The disk, override, bundle and shared-module
  // lookups this compile makes below are that program's too.
  const kernelspec::ArtifactLookupScope witnessScope(
      kernelspec::artifactCacheWitnessEnabled()
          ? kernelspec::admittedArtifactLookupProgram(seg.def.startSlot, seg.def.endSlot, admission.dispatches,
                                                      admission.rejections)
          : kernelspec::ArtifactLookupProgram());
  witnessMemoryLookup(false, kernelspec::currentArtifactLookupProgram(), nullptr);

#ifdef SD_CUDA
  if (seg.def.startSlot == seg.def.endSlot && admission.dispatches.size() == 1 &&
      admission.dispatches[0].hasProgram() &&
      admission.dispatches[0].kind == kernelspec::RowProgramKind::LAYOUT &&
      admission.dispatches[0].layout.storageAction == kernelspec::LayoutStorageAction::BUFFER_BYTES) {
    CompiledSegment rawSeg;
    rawSeg.rawBufferCopy = true;
    rawSeg.rawBufferReinterpret =
        admission.dispatches[0].row != nullptr && admission.dispatches[0].row->layoutReinterpret;
    rawSeg.segInternalDtypeHash = cacheDtypeHash;
    CompilationAuditEntry auditEntry;
    auditEntry.slotIndex = seg.def.startSlot;
    auditEntry.opName = slots[seg.def.startSlot].ident.opName;
    auditEntry.wasCompiled = true;
    auditEntry.isNativeHandled = false;
    rawSeg.audit.push_back(auditEntry);
    {
      std::lock_guard<std::mutex> lock(cacheMtx_);
      failedCache_.erase(key);
      cache_[key] = std::move(rawSeg);
      gpuArtifactCompiled(cache_[key].evidence, kernelspec::kEngineTriton, admission.dispatches);
      noteBindingsChanged();
      dtypeIndex_[DtypeIndexKey{seg.def.startSlot, seg.def.endSlot, shapeKey, compileDevice, &seg}] = cacheDtypeHash;
    }
    lastCompilationAudit_ = {auditEntry};
    seg.compilationAudit = lastCompilationAudit_;
    return true;
  }
#endif

  // -- Step 2: ranges. Consecutive admitted slots extend a range while the
  // dispatcher chains them, Triton translates every member, their storage
  // is independent and (with fusion scoring on) the merge scores at least
  // tritonFusionMinScore. Rejected slots run natively between ranges. The
  // chaining sweep itself (shared with the host-CPU Triton backend) is
  // TritonSegmentPlanner.h's planCompileSegment. --
  auto& env = Environment::getInstance();
  const int envOpsCap = std::max(0, env.tritonMaxSubsegmentOps());
  // Huge modules (>512 ops) cause LLVM register pressure explosions (441K
  // virtual regs for 3840 ops) leading to SIGABRT; device.maxFusedOps (set
  // to MAX_COMPILABLE_OPS by this Triton target's profile builder,
  // TritonGraphBackend.cpp) bounds a range unless ND4J_TRITON_MAX_SUBSEGMENT_OPS
  // sets another cap.
  const int maxOpsCap = envOpsCap > 0 ? envOpsCap : device.maxFusedOps;
  const bool fusionEnabled = env.tritonSectionFusion();
  const bool fusionScoring = env.tritonFusionScoring();
  const double fusionMinScore = env.tritonFusionMinScore();

  TritonRangeChainLimits limits;
  limits.maxOpsCap = maxOpsCap;
  limits.fusionEnabled = fusionEnabled;
  limits.fusionScoring = fusionScoring;
  limits.fusionMinScore = fusionMinScore;

  CompiledSegment compiledSeg;
  std::vector<CompileRange> ranges;
  std::vector<CompilationAuditEntry> nativeAudit;
  std::vector<TritonPlannedStep> steps =
      planCompileSegment(slots, seg.def.startSlot, seg.def.endSlot, totalSlots, requestedOutputSlotIndices,
                        numRequestedOutputs, externalInputs, numExternalInputs, compileSlots, totalOutputSlots,
                        admission, limits, target);

#if defined(SD_CUDA)
  // CUDA-only cross-VIEW_TICK direct-PTX super-kernel fusion pass:
  // Collapses Hyper-Connections / FP32-accum patterns that RowDispatchRange cannot
  // chain solely because zero-copy VIEW_TICK reshapes or shape-metadata slots sit
  // between them (or because NORM + MAP/CAST has no cross-range staged producer):
  //   A) [cast(BF16/FP16->FP32)] + rms_norm + [mul(scale)] + [reshape + cast(FP32->BF16/FP16)]
  //   B) sigmoid(gate) + [reshape] + mul(x, gate) + reduce_mean(axis) + [cast]
  //   C) cast(res) + [reshape] + cast(blk) + [sigmoid(inj)*s + reshape] + [mul +] add + [reshape] + cast(out)
  // Every absorbed intermediate/view is verified against whole-graph use counts so
  // nothing escaping [spanFirst..spanLast] is ever dropped, and input/output buffers
  // are verified alias-free.
  std::vector<size_t> fusedStepNext(steps.size(), 0);
  std::vector<CompileRange> fusedStepRange(steps.size());
  std::vector<uint8_t> stepConsumedByFusion(steps.size(), 0);
  if (fusionEnabled && !seg.def.allFrozenConstants && totalSlots > 0 && totalOutputSlots > 0 &&
      compileSlots != nullptr && requestedOutputSlotIndices != nullptr && numRequestedOutputs > 0 &&
      !env.tritonKernelOverride() && steps.size() >= 2) {
    std::vector<uint8_t> isReqOut(static_cast<size_t>(totalOutputSlots), 0);
    for (int ri = 0; ri < numRequestedOutputs; ++ri) {
      const int oi = requestedOutputSlotIndices[ri];
      if (oi >= 0 && oi < totalOutputSlots) isReqOut[static_cast<size_t>(oi)] = 1;
    }
    std::vector<int> outProducer(static_cast<size_t>(totalOutputSlots), -1);
    std::vector<int> outMinUse(static_cast<size_t>(totalOutputSlots), totalSlots);
    std::vector<int> outMaxUse(static_cast<size_t>(totalOutputSlots), -1);
    std::vector<int> outUseCount(static_cast<size_t>(totalOutputSlots), 0);
    for (int s = 0; s < totalSlots; ++s) {
      const NativeSlot& sl = slots[s];
      if (sl.wiring.outputSlotIndices != nullptr) {
        for (int o = 0; o < sl.wiring.numOutputs; ++o) {
          const int oi = sl.wiring.outputSlotIndices[o];
          if (oi >= 0 && oi < totalOutputSlots) outProducer[static_cast<size_t>(oi)] = s;
        }
      }
      if (sl.wiring.inputSourceIndices != nullptr) {
        for (int ii = 0; ii < sl.wiring.numInputs; ++ii) {
          const int src = sl.wiring.inputSourceIndices[ii];
          if (src >= 0 && src < totalOutputSlots) {
            auto idx = static_cast<size_t>(src);
            if (s < outMinUse[idx]) outMinUse[idx] = s;
            if (s > outMaxUse[idx]) outMaxUse[idx] = s;
            outUseCount[idx]++;
          }
        }
      }
    }

    auto allConsumersInSpan = [&](int outSlot, int spanFirst, int spanLast) -> bool {
      if (outSlot < 0 || outSlot >= totalOutputSlots) return false;
      const auto idx = static_cast<size_t>(outSlot);
      if (isReqOut[idx]) return false;
      if (outUseCount[idx] == 0) return true;
      return outMinUse[idx] >= spanFirst && outMaxUse[idx] <= spanLast;
    };

    auto isProducerBeforeSpan = [&](int id, int spanFirst) -> bool {
      if (id < 0) return true;  // external input / weight
      if (id >= totalOutputSlots) return false;
      const int prod = outProducer[static_cast<size_t>(id)];
      return prod < spanFirst;
    };

    auto isContigCOperand = [](const kernelspec::SlotOperand& op) -> bool {
      if (op.liveType != DataType::UNKNOWN || op.shape.empty() || op.shape.size() != op.strides.size()) return false;
      LongType expected = 1;
      for (int d = static_cast<int>(op.shape.size()) - 1; d >= 0; --d) {
        const LongType dim = op.shape[static_cast<size_t>(d)];
        if (dim < 1) return false;
        if (dim > 1 && op.strides[static_cast<size_t>(d)] != expected) return false;
        expected *= dim;
      }
      return true;
    };

    auto shapeProduct = [](const std::vector<LongType>& sh) -> int64_t {
      if (sh.empty()) return -1;
      int64_t p = 1;
      for (LongType d : sh) {
        if (d < 1) return -1;
        p *= static_cast<int64_t>(d);
      }
      return p;
    };

    auto makeArgFromOperand = [&](const kernelspec::SlotOperand& op, bool isOut, TritonKernelArg& dst) -> bool {
      if (!isContigCOperand(op) || op.id == kernelspec::SlotOperand::kUnwiredOperand) return false;
      dst = TritonKernelArg{};
      dst.kind = TritonKernelArg::Kind::TENSOR;
      dst.slotIndex = static_cast<int>(op.id);
      dst.isOutput = isOut;
      dst.dtype = op.type;
      dst.liveType = DataType::UNKNOWN;
      dst.shapeKnown = true;
      dst.shape = op.shape;
      dst.strides = op.strides;
      dst.requiredAlignment = 1;
      return true;
    };

    auto isArrContigC = [](const NDArray* arr) -> bool {
      if (arr == nullptr || !arr->hasValidShapeInfo() || arr->rankOf() < 1) return false;
      const int r = arr->rankOf();
      const LongType* sh = arr->shapeOf();
      const LongType* st = arr->stridesOf();
      LongType expected = 1;
      for (int d = r - 1; d >= 0; --d) {
        if (sh[d] < 1) return false;
        if (sh[d] > 1 && st[d] != expected) return false;
        expected *= sh[d];
      }
      return true;
    };

    auto makeArgFromId = [&](int id, bool isOut, TritonKernelArg& dst) -> bool {
      NDArray* arr = planSourceArray(id, externalInputs, numExternalInputs, compileSlots, totalOutputSlots);
      if (!isArrContigC(arr)) {
        return false;
      }
      dst = TritonKernelArg{};
      dst.kind = TritonKernelArg::Kind::TENSOR;
      dst.slotIndex = id;
      dst.isOutput = isOut;
      dst.dtype = arr->dataType();
      dst.liveType = DataType::UNKNOWN;
      dst.shapeKnown = true;
      const int rank = arr->rankOf();
      dst.shape.resize(static_cast<size_t>(rank));
      for (int d = 0; d < rank; ++d) {
        dst.shape[static_cast<size_t>(d)] = arr->sizeAt(d);
      }
      dst.strides.resize(dst.shape.size(), 1);
      LongType stride = 1;
      for (int d = static_cast<int>(dst.shape.size()) - 1; d >= 0; --d) {
        dst.strides[static_cast<size_t>(d)] = stride;
        stride *= dst.shape[static_cast<size_t>(d)];
      }
      dst.requiredAlignment = 1;
      return true;
    };

    auto isPureContigViewSlot = [&](int slotIdx, int& inSrcOut, int& outSlotOut) -> bool {
      const NativeSlot& s = slots[slotIdx];
      if (s.flags.inPlaceFused || s.flags.isDynamicShape || s.hasDynamicOutputSize() ||
          s.requiresLiveHostExecution() || s.hasOpTrait(sd::ops::OP_TRAIT_SLICE) ||
          s.hasOpTrait(sd::ops::OP_TRAIT_BACKWARD) ||
          s.wiring.numOutputs != 1 || s.wiring.numInputs < 1 ||
          s.wiring.outputSlotIndices == nullptr || s.wiring.inputSourceIndices == nullptr) {
        return false;
      }
      const bool isIdentityAlias = !s.hasValueDependentShape() && s.isIdentityOp();
      if (!isIdentityAlias) {
        if (!s.slotPhase.isViewProducer || !s.aliasesInput() || !s.shapeCacheValid() ||
            s.shapeCache.cachedOutputShapes.empty() || s.shapeCache.cachedOutputShapes[0] == nullptr) {
          return false;
        }
        auto* opDesc = s.ident.op != nullptr ? s.ident.op->getOpDescriptor() : nullptr;
        if (opDesc != nullptr && opDesc->getViewOffsetFn() != nullptr) return false;
      }
      const int outIdx = s.wiring.outputSlotIndices[0];
      const int inSrc = s.wiring.inputSourceIndices[0];
      if (outIdx < 0 || outIdx >= totalOutputSlots) return false;
      NDArray* outArr = compileSlots[outIdx];
      NDArray* inArr = planSourceArray(inSrc, externalInputs, numExternalInputs, compileSlots, totalOutputSlots);
      if (outArr == nullptr || inArr == nullptr ||
          outArr->dataBuffer() == nullptr || inArr->dataBuffer() == nullptr ||
          outArr->dataBuffer() != inArr->dataBuffer() ||
          outArr->offset() != inArr->offset() ||
          outArr->dataType() != inArr->dataType() ||
          outArr->lengthOf() != inArr->lengthOf() ||
          !isArrContigC(outArr) || !isArrContigC(inArr)) {
        return false;
      }
      inSrcOut = inSrc;
      outSlotOut = outIdx;
      return true;
    };

    auto isFrozenSlotValidHere = [&](int slotIdx) -> bool {
      const NativeSlot& sl = slots[slotIdx];
      if (!sl.frozenConstantSlot() || sl.hasDynamicOutputSize()) return false;
      if (sl.deadFrozenIntermediate) return true;
      for (int o = 0; o < sl.wiring.numOutputs; ++o) {
        const int si = sl.wiring.outputSlotIndices[o];
        if (si < 0 || si >= totalOutputSlots || compileSlots[si] == nullptr) return false;
        NDArray* arr = compileSlots[si];
        DataBuffer* db = arr->dataBuffer();
        if (db == nullptr || db->isClosed()) return false;
        if (!arr->isEmpty() && (db->special() == nullptr || !db->isSpecialActual())) return false;
      }
      return true;
    };

    auto isElidableMetaSlot = [&](int slotIdx) -> bool {
      const NativeSlot& s = slots[slotIdx];
      if (s.flags.inPlaceFused || s.flags.priorOutputInputs > 0 || s.runtimeRandomGenerator != nullptr ||
          s.wiring.numOutputs <= 0 || s.wiring.outputSlotIndices == nullptr) {
        return false;
      }
      const std::string& op = s.ident.opName;
      if (op == "shape_of" || op == "size_at" || op == "rank" || op == "stack") return true;
      if (op == "concat") {
        for (int o = 0; o < s.wiring.numOutputs; ++o) {
          const int oi = s.wiring.outputSlotIndices[o];
          if (oi < 0 || oi >= totalOutputSlots || compileSlots[oi] == nullptr) return false;
          const DataType dt = compileSlots[oi]->dataType();
          if ((dt != DataType::INT32 && dt != DataType::INT64) || compileSlots[oi]->lengthOf() > 16) return false;
        }
        return true;
      }
      return false;
    };

    auto isTentativelyPassiveStep = [&](size_t stepIdx, std::unordered_map<int, int>& viewAliases) -> bool {
      const TritonPlannedStep& st = steps[stepIdx];
      for (int s = st.first; s <= st.last; ++s) {
        int inSrc = 0, outSlot = 0;
        if (isPureContigViewSlot(s, inSrc, outSlot)) {
          viewAliases[outSlot] = inSrc;
          continue;
        }
        if (isFrozenSlotValidHere(s)) continue;
        if (isElidableMetaSlot(s)) continue;
        return false;
      }
      return true;
    };

    auto resolveAlias = [](int id, const std::unordered_map<int, int>& viewAliases) -> int {
      int cur = id;
      for (int hops = 0; hops < 8; ++hops) {
        auto it = viewAliases.find(cur);
        if (it == viewAliases.end()) break;
        cur = it->second;
      }
      return cur;
    };

    auto verifyPassiveStepsInSpan = [&](const std::vector<size_t>& passiveSteps, int spanFirst, int spanLast) -> bool {
      for (size_t pi : passiveSteps) {
        const TritonPlannedStep& st = steps[pi];
        for (int s = st.first; s <= st.last; ++s) {
          int inSrc = 0, outSlot = 0;
          if (isPureContigViewSlot(s, inSrc, outSlot)) {
            if (!allConsumersInSpan(outSlot, spanFirst, spanLast)) return false;
            continue;
          }
          if (isFrozenSlotValidHere(s)) continue;
          if (isElidableMetaSlot(s)) {
            const NativeSlot& sl = slots[s];
            for (int o = 0; o < sl.wiring.numOutputs; ++o) {
              if (!allConsumersInSpan(sl.wiring.outputSlotIndices[o], spanFirst, spanLast)) return false;
            }
            continue;
          }
          return false;
        }
      }
      return true;
    };

    auto noBufferAliasHazard = [&](const std::vector<TritonKernelArg>& args) -> bool {
      for (const auto& a : args) {
        if (!a.isTensor() || a.isOutput) continue;
        NDArray* inArr = planSourceArray(a.slotIndex, externalInputs, numExternalInputs, compileSlots, totalOutputSlots);
        if (inArr == nullptr || inArr->dataBuffer() == nullptr) return false;
        for (const auto& b : args) {
          if (!b.isTensor() || !b.isOutput) continue;
          NDArray* outArr = planSourceArray(b.slotIndex, externalInputs, numExternalInputs, compileSlots, totalOutputSlots);
          if (outArr == nullptr || outArr->dataBuffer() == nullptr) return false;
          if (inArr->dataBuffer() == outArr->dataBuffer()) return false;
        }
      }
      return true;
    };

    auto isSingleCast = [&](size_t idx, DataType& inDt, DataType& outDt, int& inId, int& outId,
                            kernelspec::SlotOperand& inOpOut, kernelspec::SlotOperand& outOpOut) -> bool {
      if (idx >= steps.size() || steps[idx].native || steps[idx].range.members.size() != 1) return false;
      const kernelspec::RowDispatch& d = steps[idx].range.members[0];
      if (d.kind != kernelspec::RowProgramKind::CAST || d.slot.opName != "cast" ||
          d.layout.storageAction != kernelspec::LayoutStorageAction::LOGICAL ||
          d.castPairs.size() != 1 || d.castPairs[0].source != 0 || !d.runtimeState.empty() ||
          d.slot.inputs.size() != 1 || d.slot.outputs.size() != 1) {
        return false;
      }
      if (!isContigCOperand(d.slot.inputs[0]) || !isContigCOperand(d.slot.outputs[0])) return false;
      inDt = d.slot.inputs[0].type;
      outDt = d.slot.outputs[0].type;
      inId = static_cast<int>(d.slot.inputs[0].id);
      outId = static_cast<int>(d.slot.outputs[0].id);
      inOpOut = d.slot.inputs[0];
      outOpOut = d.slot.outputs[0];
      return true;
    };

    auto isSingleRmsNorm = [&](size_t idx) -> bool {
      if (idx >= steps.size() || steps[idx].native || steps[idx].range.members.size() != 1) return false;
      const kernelspec::RowDispatch& d = steps[idx].range.members[0];
      if (!d.hasProgram() || d.kind != kernelspec::RowProgramKind::NORM || !d.runtimeState.empty() ||
          d.row == nullptr || d.row->normExpansion != kernelspec::NormExpansion::RMS_NORM) {
        return false;
      }
      const kernelspec::NormContract& c = d.norm;
      if (!c.supported() || c.accumulatorType != DataType::FLOAT32 || c.convertsOperand() ||
          !c.paramOutSlots.empty() || !c.outputShape.empty() || c.inputShape.empty() ||
          c.scalars.empty() || c.params.size() > 1) {
        return false;
      }
      const int rank = static_cast<int>(c.inputShape.size());
      if (c.axes.size() != 1 || c.axes[0] != rank - 1 || c.count < 1 || c.count > 8192) return false;
      return kernelspec::reduceBlockDefect(d.row->reduceBlock).empty();
    };

    auto advancePassive = [&](size_t cur, size_t maxSkips, std::vector<size_t>& passiveList,
                              std::unordered_map<int, int>& viewAliases) -> size_t {
      size_t p = cur;
      size_t skipped = 0;
      while (p < steps.size() && skipped < maxSkips) {
        std::unordered_map<int, int> tmpAliases = viewAliases;
        if (!isTentativelyPassiveStep(p, tmpAliases)) break;
        viewAliases = std::move(tmpAliases);
        passiveList.push_back(p);
        ++p;
        ++skipped;
      }
      return p;
    };

    int fusedCountA = 0, fusedCountB = 0, fusedCountC = 0, fusedCountD = 0;
    for (size_t i = 0; i < steps.size(); ) {
      if (steps[i].native) { ++i; continue; }

      // ── Pattern A: [cast(BF16/FP16->FP32)] + rms_norm + [mul(scale)] + [reshape + cast(FP32->BF16/FP16)] ──
      {
        std::unordered_map<int, int> aliases;
        std::vector<size_t> passive;
        std::vector<size_t> computeSteps;
        std::vector<int> internalDead;
        size_t cur = i;
        bool hasLeadCast = false;
        int leadCastOutId = -1;
        TritonKernelArg xArg{};
        DataType cInDt = DataType::UNKNOWN, cOutDt = DataType::UNKNOWN;
        int cInId = -1, cOutId = -1;
        kernelspec::SlotOperand cInOp{}, cOutOp{};
        if (isSingleCast(cur, cInDt, cOutDt, cInId, cOutId, cInOp, cOutOp) &&
            (cInDt == DataType::BFLOAT16 || cInDt == DataType::HALF) && cOutDt == DataType::FLOAT32 &&
            makeArgFromOperand(cInOp, false, xArg)) {
          hasLeadCast = true;
          leadCastOutId = cOutId;
          computeSteps.push_back(cur);
          cur = advancePassive(cur + 1, 8, passive, aliases);
        }
        if (isSingleRmsNorm(cur)) {
          const kernelspec::RowDispatch& rmsD = steps[cur].range.members[0];
          const kernelspec::NormContract& c = rmsD.norm;
          const int xIn = kernelspec::dispatchInputOf(rmsD, c.dataSrc);
          const int outOut = kernelspec::dispatchOutputOf(rmsD, c.outSlot);
          bool rmsOk = (xIn >= 0 && outOut >= 0);
          kernelspec::SlotOperand rmsXOp{}, rmsOutOp{};
          if (rmsOk) {
            rmsXOp = rmsD.slot.inputs[static_cast<size_t>(xIn)];
            rmsOutOp = rmsD.slot.outputs[static_cast<size_t>(outOut)];
            rmsOk = isContigCOperand(rmsXOp) && isContigCOperand(rmsOutOp) && rmsOutOp.type == DataType::FLOAT32;
          }
          if (rmsOk && hasLeadCast) {
            const int resolved = resolveAlias(static_cast<int>(rmsXOp.id), aliases);
            if (resolved != leadCastOutId || shapeProduct(rmsXOp.shape) != shapeProduct(cInOp.shape)) {
              rmsOk = false;
            } else {
              internalDead.push_back(leadCastOutId);
            }
          } else if (rmsOk && !hasLeadCast) {
            rmsOk = makeArgFromOperand(rmsXOp, false, xArg);
          }

          bool hasGamma = false;
          TritonKernelArg gammaArg{};
          if (rmsOk && c.params.size() == 1) {
            const int gIn = kernelspec::dispatchInputOf(rmsD, c.params[0].src);
            if (gIn < 0) {
              rmsOk = false;
            } else {
              const auto& gOp = rmsD.slot.inputs[static_cast<size_t>(gIn)];
              if (gOp.strides.size() != 1 || gOp.strides[0] != 1 || !makeArgFromOperand(gOp, false, gammaArg)) {
                rmsOk = false;
              } else {
                hasGamma = true;
              }
            }
          }

          if (rmsOk) {
            const int64_t cols = static_cast<int64_t>(c.count);
            const int64_t totalE = shapeProduct(rmsOutOp.shape);
            const int64_t rows = (cols > 0 && totalE > 0 && (totalE % cols) == 0) ? (totalE / cols) : -1;
            const kernelspec::ReduceBlock rb = kernelspec::resolveReduceBlock(rmsD.row->reduceBlock, cols);
            int blockThreads = rb.threads;
            if (cols <= 32) blockThreads = 32;
            else if (cols <= 64 && rb.threads >= 64) blockThreads = 64;
            else if (cols <= 128 && rb.threads >= 128) blockThreads = 128;

            if (rows >= 1 && rb.group == 32 && rb.blocks == 1 && blockThreads >= 32 && blockThreads <= 256 &&
                (blockThreads & (blockThreads - 1)) == 0) {
              computeSteps.push_back(cur);
              size_t lastComputeIdx = cur;
              int curFp32OutId = static_cast<int>(rmsOutOp.id);
              kernelspec::SlotOperand curFp32OutOp = rmsOutOp;

              // Optional mul(normed, wScale)
              std::vector<size_t> passiveAfterRms = passive;
              std::unordered_map<int, int> aliasesAfterRms = aliases;
              size_t pMul = advancePassive(cur + 1, 8, passiveAfterRms, aliasesAfterRms);
              bool hasScale = false;
              TritonKernelArg scaleArg{};
              int64_t scaleRows = 1;
              if (pMul < steps.size() && !steps[pMul].native && steps[pMul].range.members.size() == 1) {
                const kernelspec::RowDispatch& mulD = steps[pMul].range.members[0];
                if (mulD.kind == kernelspec::RowProgramKind::MAP && mulD.slot.opName == "multiply" &&
                    mulD.runtimeState.empty() && mulD.slot.inputs.size() == 2 && mulD.slot.outputs.size() == 1 &&
                    mulD.compute == DataType::FLOAT32 && isContigCOperand(mulD.slot.outputs[0]) &&
                    mulD.slot.outputs[0].type == DataType::FLOAT32 &&
                    shapeProduct(mulD.slot.outputs[0].shape) == totalE) {
                  const int in0 = resolveAlias(static_cast<int>(mulD.slot.inputs[0].id), aliasesAfterRms);
                  const int in1 = resolveAlias(static_cast<int>(mulD.slot.inputs[1].id), aliasesAfterRms);
                  int scOpIdx = -1;
                  if (in0 == curFp32OutId && in1 != curFp32OutId) scOpIdx = 1;
                  else if (in1 == curFp32OutId && in0 != curFp32OutId) scOpIdx = 0;
                  if (scOpIdx >= 0) {
                    const auto& scOp = mulD.slot.inputs[static_cast<size_t>(scOpIdx)];
                    const int64_t scElems = shapeProduct(scOp.shape);
                    if (isContigCOperand(scOp) && scElems >= cols && (scElems % cols) == 0) {
                      const int64_t candScaleRows = scElems / cols;
                      // Verify scale broadcasts cleanly across leading dims: last dim == cols,
                      // and outer dims equal [1, ..., 1, candScaleRows] with rows % candScaleRows == 0.
                      bool bcastOk = (scOp.shape.back() == cols) && (rows % candScaleRows == 0);
                      if (bcastOk && scOp.shape.size() == rmsOutOp.shape.size()) {
                        int64_t trail = 1;
                        bool sawOne = false;
                        for (int d = static_cast<int>(scOp.shape.size()) - 2; d >= 0; --d) {
                          const int64_t sdDim = scOp.shape[static_cast<size_t>(d)];
                          const int64_t outDim = rmsOutOp.shape[static_cast<size_t>(d)];
                          if (!sawOne && sdDim == outDim) {
                            trail *= sdDim;
                          } else if (sdDim == 1) {
                            sawOne = true;
                          } else {
                            bcastOk = false;
                            break;
                          }
                        }
                        if (trail != candScaleRows) bcastOk = false;
                      } else if (scOp.shape.size() != 1 && scOp.shape.size() != 2) {
                        bcastOk = false;
                      }
                      const int scResolvedId = resolveAlias(static_cast<int>(scOp.id), aliasesAfterRms);
                      if (bcastOk && makeArgFromId(scResolvedId, false, scaleArg)) {
                        hasScale = true;
                        scaleRows = candScaleRows;
                        internalDead.push_back(curFp32OutId);
                        curFp32OutId = static_cast<int>(mulD.slot.outputs[0].id);
                        curFp32OutOp = mulD.slot.outputs[0];
                        passive = std::move(passiveAfterRms);
                        aliases = std::move(aliasesAfterRms);
                        computeSteps.push_back(pMul);
                        lastComputeIdx = pMul;
                      }
                    }
                  }
                }
              }

              // Optional trailing [reshape +] cast(FP32 -> BF16/FP16)
              std::vector<size_t> passiveAfterMul = passive;
              std::unordered_map<int, int> aliasesAfterMul = aliases;
              size_t pCast = advancePassive(lastComputeIdx + 1, 12, passiveAfterMul, aliasesAfterMul);
              bool hasTrailCast = false;
              TritonKernelArg castOutArg{};
              DataType tcInDt = DataType::UNKNOWN, tcOutDt = DataType::UNKNOWN;
              int tcInId = -1, tcOutId = -1;
              kernelspec::SlotOperand tcInOp{}, tcOutOp{};
              if (isSingleCast(pCast, tcInDt, tcOutDt, tcInId, tcOutId, tcInOp, tcOutOp) &&
                  tcInDt == DataType::FLOAT32 && (tcOutDt == DataType::BFLOAT16 || tcOutDt == DataType::HALF) &&
                  shapeProduct(tcOutOp.shape) == totalE &&
                  resolveAlias(tcInId, aliasesAfterMul) == curFp32OutId &&
                  makeArgFromOperand(tcOutOp, true, castOutArg)) {
                hasTrailCast = true;
                passive = std::move(passiveAfterMul);
                aliases = std::move(aliasesAfterMul);
                computeSteps.push_back(pCast);
                lastComputeIdx = pCast;
              }

              if (computeSteps.size() >= 2) {
                const int spanFirst = steps[i].first;
                const int spanLast = steps[lastComputeIdx].last;
                bool spanOk = verifyPassiveStepsInSpan(passive, spanFirst, spanLast);
                for (int deadId : internalDead) {
                  if (!allConsumersInSpan(deadId, spanFirst, spanLast)) { spanOk = false; break; }
                }
                if (spanOk) {
                  if (!isProducerBeforeSpan(xArg.slotIndex, spanFirst)) spanOk = false;
                  if (hasGamma && !isProducerBeforeSpan(gammaArg.slotIndex, spanFirst)) spanOk = false;
                  if (hasScale && !isProducerBeforeSpan(scaleArg.slotIndex, spanFirst)) spanOk = false;
                }
                TritonKernelArg fp32OutArg{};
                const bool needFp32Out = !hasTrailCast || !allConsumersInSpan(curFp32OutId, spanFirst, spanLast);
                if (spanOk && needFp32Out && !makeArgFromOperand(curFp32OutOp, true, fp32OutArg)) {
                  spanOk = false;
                }
                if (spanOk) {
                  CudaGroupedRmsNormFusedSpec spec{};
                  spec.xArg = xArg;
                  spec.hasGamma = hasGamma;
                  spec.gammaArg = gammaArg;
                  spec.hasScale = hasScale;
                  spec.scaleArg = scaleArg;
                  spec.scaleRows = scaleRows;
                  spec.writeFp32Out = needFp32Out;
                  spec.fp32OutArg = fp32OutArg;
                  spec.writeCastOut = hasTrailCast;
                  spec.castOutArg = castOutArg;
                  spec.rows = rows;
                  spec.cols = cols;
                  spec.blockThreads = blockThreads;
                  spec.epsilon = static_cast<float>(c.scalars[0]);
                  TritonIRModule mod{};
                  if (emitCudaGroupedRmsNormFusedPtx(spec, "dsp", mod) && noBufferAliasHazard(mod.args)) {
                    CompileRange cr;
                    cr.first = spanFirst;
                    cr.last = spanLast;
                    for (size_t ci : computeSteps) {
                      for (const auto& m : steps[ci].range.members) cr.members.push_back(m);
                      for (int ms : steps[ci].range.memberSlots) cr.memberSlots.push_back(ms);
                    }
                    cr.hasCustomStage = true;
                    cr.customStage = std::move(mod);
                    fusedStepNext[i] = lastComputeIdx + 1;
                    fusedStepRange[i] = std::move(cr);
                    for (size_t k = i; k <= lastComputeIdx; ++k) stepConsumedByFusion[k] = 1;
                    fusedCountA++;
                    i = lastComputeIdx + 1;
                    continue;
                  }
                }
              }
            }
          }
        }
      }

      // ── Pattern B: sigmoid(gate) + [reshape] + mul(x, gate) + reduce_mean(axis) + [cast] ──
      if (steps[i].range.members.size() == 1 &&
          steps[i].range.members[0].kind == kernelspec::RowProgramKind::MAP &&
          steps[i].range.members[0].slot.opName == "sigmoid" &&
          steps[i].range.members[0].runtimeState.empty() &&
          steps[i].range.members[0].slot.inputs.size() == 1 &&
          steps[i].range.members[0].slot.outputs.size() == 1 &&
          steps[i].range.members[0].compute == DataType::FLOAT32) {
        const auto& sigInOp = steps[i].range.members[0].slot.inputs[0];
        const auto& sigOutOp = steps[i].range.members[0].slot.outputs[0];
        const int64_t totalE = shapeProduct(sigOutOp.shape);
        TritonKernelArg gateArg{};
        if (totalE > 0 && isContigCOperand(sigInOp) && isContigCOperand(sigOutOp) &&
            makeArgFromOperand(sigInOp, false, gateArg)) {
          std::unordered_map<int, int> aliases;
          std::vector<size_t> passive;
          size_t pMul = advancePassive(i + 1, 12, passive, aliases);
          if (pMul < steps.size() && !steps[pMul].native && steps[pMul].range.members.size() == 1 &&
              steps[pMul].range.members[0].kind == kernelspec::RowProgramKind::MAP &&
              steps[pMul].range.members[0].slot.opName == "multiply" &&
              steps[pMul].range.members[0].runtimeState.empty() &&
              steps[pMul].range.members[0].slot.inputs.size() == 2 &&
              steps[pMul].range.members[0].slot.outputs.size() == 1 &&
              steps[pMul].range.members[0].compute == DataType::FLOAT32) {
            const auto& mulD = steps[pMul].range.members[0];
            const int in0 = resolveAlias(static_cast<int>(mulD.slot.inputs[0].id), aliases);
            const int in1 = resolveAlias(static_cast<int>(mulD.slot.inputs[1].id), aliases);
            const int sigOutId = static_cast<int>(sigOutOp.id);
            int xOpIdx = -1;
            if (in0 == sigOutId && in1 != sigOutId) xOpIdx = 1;
            else if (in1 == sigOutId && in0 != sigOutId) xOpIdx = 0;
            TritonKernelArg xArg{};
            if (xOpIdx >= 0 && isContigCOperand(mulD.slot.outputs[0]) &&
                shapeProduct(mulD.slot.outputs[0].shape) == totalE &&
                shapeProduct(mulD.slot.inputs[static_cast<size_t>(xOpIdx)].shape) == totalE &&
                makeArgFromId(resolveAlias(static_cast<int>(mulD.slot.inputs[static_cast<size_t>(xOpIdx)].id), aliases),
                              false, xArg)) {
              const int mulOutId = static_cast<int>(mulD.slot.outputs[0].id);
              size_t pRed = advancePassive(pMul + 1, 8, passive, aliases);
              if (pRed < steps.size() && !steps[pRed].native &&
                  (steps[pRed].range.members.size() == 1 || steps[pRed].range.members.size() == 2) &&
                  steps[pRed].range.members[0].kind == kernelspec::RowProgramKind::REDUCE &&
                  kernelspec::reduceIsMean(steps[pRed].range.members[0]) &&
                  steps[pRed].range.members[0].reduce.supported() &&
                  steps[pRed].range.members[0].reduce.dataSrcs.size() == 1 &&
                  steps[pRed].range.members[0].runtimeState.empty()) {
                const auto& redD = steps[pRed].range.members[0];
                const int redDataIn = kernelspec::dispatchInputOf(redD, redD.reduce.dataSrcs[0]);
                const int redOutOut = kernelspec::dispatchOutputOf(redD, redD.reduce.outSlot);
                bool redOk = (redDataIn >= 0 && redOutOut >= 0 && redD.reduce.axes.size() == 1 &&
                              redD.reduce.accumulatorType == DataType::FLOAT32 &&
                              !redD.reduce.inputShapes.empty() && redD.reduce.inputShapes[0].size() >= 2);
                const std::vector<LongType> emptyShape;
                const std::vector<LongType>& redInShape =
                    redOk ? redD.reduce.inputShapes[0] : emptyShape;
                int redAxis = redOk ? redD.reduce.axes[0] : -1;
                if (redOk && redAxis < 0) redAxis += static_cast<int>(redInShape.size());
                if (redOk && (redAxis < 0 || redAxis >= static_cast<int>(redInShape.size()))) redOk = false;
                if (redOk) {
                  const auto& redInOp = redD.slot.inputs[static_cast<size_t>(redDataIn)];
                  if (!isContigCOperand(redInOp) || resolveAlias(static_cast<int>(redInOp.id), aliases) != mulOutId ||
                      shapeProduct(redInOp.shape) != totalE) {
                    redOk = false;
                  }
                }
                if (redOk) {
                  int64_t outerN = 1, innerStride = 1;
                  const int64_t redCols = static_cast<int64_t>(redInShape[static_cast<size_t>(redAxis)]);
                  for (int d = 0; d < redAxis; ++d) outerN *= static_cast<int64_t>(redInShape[static_cast<size_t>(d)]);
                  for (size_t d = static_cast<size_t>(redAxis) + 1; d < redInShape.size(); ++d) {
                    innerStride *= static_cast<int64_t>(redInShape[d]);
                  }
                  size_t lastComputeIdx = pRed;
                  std::vector<size_t> computeSteps = {i, pMul, pRed};
                  std::vector<int> internalDead = {sigOutId, mulOutId};
                  TritonKernelArg outArg{};
                  bool outOk = false;
                  if (steps[pRed].range.members.size() == 2) {
                    const auto& ep = steps[pRed].range.members[1];
                    if (ep.kind == kernelspec::RowProgramKind::CAST && ep.slot.opName == "cast" &&
                        ep.slot.inputs.size() == 1 && ep.slot.outputs.size() == 1 &&
                        ep.slot.inputs[0].id == redD.slot.outputs[static_cast<size_t>(redOutOut)].id &&
                        makeArgFromOperand(ep.slot.outputs[0], true, outArg)) {
                      internalDead.push_back(static_cast<int>(redD.slot.outputs[static_cast<size_t>(redOutOut)].id));
                      outOk = true;
                    }
                  } else {
                    const auto& redOutOp = redD.slot.outputs[static_cast<size_t>(redOutOut)];
                    // Check for separate trailing cast step
                    std::vector<size_t> passive2 = passive;
                    std::unordered_map<int, int> aliases2 = aliases;
                    size_t pCast = advancePassive(pRed + 1, 8, passive2, aliases2);
                    DataType tcInDt = DataType::UNKNOWN, tcOutDt = DataType::UNKNOWN;
                    int tcInId = -1, tcOutId = -1;
                    kernelspec::SlotOperand tcInOp{}, tcOutOp{};
                    if (isSingleCast(pCast, tcInDt, tcOutDt, tcInId, tcOutId, tcInOp, tcOutOp) &&
                        resolveAlias(tcInId, aliases2) == static_cast<int>(redOutOp.id) &&
                        makeArgFromOperand(tcOutOp, true, outArg)) {
                      internalDead.push_back(static_cast<int>(redOutOp.id));
                      passive = std::move(passive2);
                      aliases = std::move(aliases2);
                      computeSteps.push_back(pCast);
                      lastComputeIdx = pCast;
                      outOk = true;
                    } else if (makeArgFromOperand(redOutOp, true, outArg)) {
                      outOk = true;
                    }
                  }
                  if (outOk && redCols >= 2 && redCols <= 32) {
                    const int spanFirst = steps[i].first;
                    const int spanLast = steps[lastComputeIdx].last;
                    bool spanOk = verifyPassiveStepsInSpan(passive, spanFirst, spanLast) &&
                                  isProducerBeforeSpan(xArg.slotIndex, spanFirst) &&
                                  isProducerBeforeSpan(gateArg.slotIndex, spanFirst);
                    for (int deadId : internalDead) {
                      if (!allConsumersInSpan(deadId, spanFirst, spanLast)) { spanOk = false; break; }
                    }
                    if (!spanOk) {
                      DSP_DIAG(FUSION, "hcMixMean miss [%d-%d]: spanOk=0 passive=%zu xProdOk=%d gProdOk=%d",
                               spanFirst, spanLast, passive.size(),
                               isProducerBeforeSpan(xArg.slotIndex, spanFirst) ? 1 : 0,
                               isProducerBeforeSpan(gateArg.slotIndex, spanFirst) ? 1 : 0);
                    }
                    if (spanOk) {
                      CudaHcMixReduceMeanSpec spec{};
                      spec.xArg = xArg;
                      spec.gateArg = gateArg;
                      spec.outArg = outArg;
                      spec.outerN = outerN;
                      spec.redCols = redCols;
                      spec.innerStride = innerStride;
                      TritonIRModule mod{};
                      if (emitCudaHcMixReduceMeanPtx(spec, "dsp", mod) && noBufferAliasHazard(mod.args)) {
                        CompileRange cr;
                        cr.first = spanFirst;
                        cr.last = spanLast;
                        for (size_t ci : computeSteps) {
                          for (const auto& m : steps[ci].range.members) cr.members.push_back(m);
                          for (int ms : steps[ci].range.memberSlots) cr.memberSlots.push_back(ms);
                        }
                        cr.hasCustomStage = true;
                        cr.customStage = std::move(mod);
                        fusedStepNext[i] = lastComputeIdx + 1;
                        fusedStepRange[i] = std::move(cr);
                        for (size_t k = i; k <= lastComputeIdx; ++k) stepConsumedByFusion[k] = 1;
                        fusedCountB++;
                        i = lastComputeIdx + 1;
                        continue;
                      }
                    }
                  }
                }
              }
            }
          } else if (pMul < steps.size()) {
            DSP_DIAG(FUSION, "hcMixMean miss at slot %d: next step [%d-%d] native=%d op=%s",
                     steps[i].first, steps[pMul].first, steps[pMul].last,
                     steps[pMul].native ? 1 : 0, slots[steps[pMul].first].ident.opName.c_str());
          }
        }
      }

      // ── Pattern C: cast(res4d) + [reshape] + cast(blk4d) + [sigmoid(inj)*s + reshape] + [mul +] add + [reshape] + cast(out) ──
      {
        DataType rInDt = DataType::UNKNOWN, rOutDt = DataType::UNKNOWN;
        int rInId = -1, rOutId = -1;
        kernelspec::SlotOperand rInOp{}, rOutOp{};
        if (isSingleCast(i, rInDt, rOutDt, rInId, rOutId, rInOp, rOutOp) &&
            rOutDt == DataType::FLOAT32 && rOutOp.shape.size() == 4) {
          const int64_t outerN = static_cast<int64_t>(rOutOp.shape[0]) * static_cast<int64_t>(rOutOp.shape[1]);
          const int64_t hc = static_cast<int64_t>(rOutOp.shape[2]);
          const int64_t innerD = static_cast<int64_t>(rOutOp.shape[3]);
          TritonKernelArg resArg{};
          if (outerN >= 1 && hc >= 1 && innerD >= 1 && makeArgFromOperand(rInOp, false, resArg)) {
            std::unordered_map<int, int> aliases;
            std::vector<size_t> passive;
            std::vector<size_t> computeSteps = {i};
            std::vector<int> internalDead = {rOutId};
            size_t pBlk = advancePassive(i + 1, 12, passive, aliases);
            DataType bInDt = DataType::UNKNOWN, bOutDt = DataType::UNKNOWN;
            int bInId = -1, bOutId = -1;
            kernelspec::SlotOperand bInOp{}, bOutOp{};
            TritonKernelArg blkArg{};
            if (isSingleCast(pBlk, bInDt, bOutDt, bInId, bOutId, bInOp, bOutOp) &&
                bOutDt == DataType::FLOAT32 && bOutOp.shape.size() == 4 &&
                static_cast<int64_t>(bOutOp.shape[0]) * static_cast<int64_t>(bOutOp.shape[1]) == outerN &&
                bOutOp.shape[2] == 1 && bOutOp.shape[3] == innerD &&
                makeArgFromId(resolveAlias(bInId, aliases), false, blkArg)) {
              computeSteps.push_back(pBlk);
              internalDead.push_back(bOutId);

              // Optional inject gate: [sigmoid, mul_scalar] (1 chained step or 2 single steps)
              size_t cur = advancePassive(pBlk + 1, 12, passive, aliases);
              bool hasInject = false;
              int injOutId = -1;
              float injScale = 1.0f;
              TritonKernelArg injArg{};

              auto extractMulScalar = [&](const kernelspec::RowDispatch& md, int expectedInId,
                                          float& scaleOut, int& outIdOut) -> bool {
                if (md.kind != kernelspec::RowProgramKind::MAP || md.compute != DataType::FLOAT32 ||
                    !md.runtimeState.empty() || md.slot.outputs.size() != 1 ||
                    !isContigCOperand(md.slot.outputs[0])) {
                  return false;
                }
                const std::string& nm = md.slot.opName;
                if ((nm == "multiply_scalar" || nm == "mul_scalar") &&
                    md.slot.inputs.size() >= 1 && md.map.inputs.size() == 2 &&
                    resolveAlias(static_cast<int>(md.slot.inputs[0].id), aliases) == expectedInId &&
                    md.map.inputs[1].bound && md.map.inputs[1].boundWord < 0) {
                  scaleOut = static_cast<float>(md.map.inputs[1].constant);
                  outIdOut = static_cast<int>(md.slot.outputs[0].id);
                  return true;
                }
                return false;
              };

              if (cur < steps.size() && !steps[cur].native) {
                const auto& m0 = steps[cur].range.members;
                if (m0.size() == 2 &&
                    m0[0].kind == kernelspec::RowProgramKind::MAP && m0[0].slot.opName == "sigmoid" &&
                    m0[0].compute == DataType::FLOAT32 && m0[0].runtimeState.empty() &&
                    m0[0].slot.inputs.size() == 1 && m0[0].slot.outputs.size() == 1 &&
                    shapeProduct(m0[0].slot.inputs[0].shape) == outerN * hc) {
                  const int sigOutId = static_cast<int>(m0[0].slot.outputs[0].id);
                  float sc = 1.0f;
                  int wId = -1;
                  if (extractMulScalar(m0[1], sigOutId, sc, wId) &&
                      makeArgFromId(resolveAlias(static_cast<int>(m0[0].slot.inputs[0].id), aliases), false, injArg)) {
                    hasInject = true;
                    injScale = sc;
                    injOutId = wId;
                    internalDead.push_back(sigOutId);
                    internalDead.push_back(wId);
                    computeSteps.push_back(cur);
                    cur = advancePassive(cur + 1, 12, passive, aliases);
                  }
                } else if (m0.size() == 1 &&
                           m0[0].kind == kernelspec::RowProgramKind::MAP && m0[0].slot.opName == "sigmoid" &&
                           m0[0].compute == DataType::FLOAT32 && m0[0].runtimeState.empty() &&
                           m0[0].slot.inputs.size() == 1 && m0[0].slot.outputs.size() == 1 &&
                           shapeProduct(m0[0].slot.inputs[0].shape) == outerN * hc) {
                  const int sigOutId = static_cast<int>(m0[0].slot.outputs[0].id);
                  std::vector<size_t> pTmp = passive;
                  std::unordered_map<int, int> aTmp = aliases;
                  size_t pMs = advancePassive(cur + 1, 4, pTmp, aTmp);
                  float sc = 1.0f;
                  int wId = -1;
                  if (pMs < steps.size() && !steps[pMs].native && steps[pMs].range.members.size() == 1 &&
                      extractMulScalar(steps[pMs].range.members[0], sigOutId, sc, wId) &&
                      makeArgFromId(resolveAlias(static_cast<int>(m0[0].slot.inputs[0].id), aliases), false, injArg)) {
                    hasInject = true;
                    injScale = sc;
                    injOutId = wId;
                    passive = std::move(pTmp);
                    aliases = std::move(aTmp);
                    internalDead.push_back(sigOutId);
                    internalDead.push_back(wId);
                    computeSteps.push_back(cur);
                    computeSteps.push_back(pMs);
                    cur = advancePassive(pMs + 1, 12, passive, aliases);
                  }
                }
              }

              // Combine: if hasInject -> [mul(blk, w), add(res, delta)] (1 or 2 steps); else add(res, blk)
              bool combineOk = false;
              int combOutId = -1;
              if (cur < steps.size() && !steps[cur].native) {
                const auto& mc = steps[cur].range.members;
                auto checkMul = [&](const kernelspec::RowDispatch& md, int& deltaOutId) -> bool {
                  if (md.kind != kernelspec::RowProgramKind::MAP || md.slot.opName != "multiply" ||
                      md.compute != DataType::FLOAT32 || !md.runtimeState.empty() ||
                      md.slot.inputs.size() != 2 || md.slot.outputs.size() != 1 ||
                      shapeProduct(md.slot.outputs[0].shape) != outerN * hc * innerD) {
                    return false;
                  }
                  const int a = resolveAlias(static_cast<int>(md.slot.inputs[0].id), aliases);
                  const int b = resolveAlias(static_cast<int>(md.slot.inputs[1].id), aliases);
                  if ((a == bOutId && b == injOutId) || (b == bOutId && a == injOutId)) {
                    deltaOutId = static_cast<int>(md.slot.outputs[0].id);
                    return true;
                  }
                  return false;
                };
                auto checkAdd = [&](const kernelspec::RowDispatch& ad, int expectedOtherId, int& addOutId) -> bool {
                  if (ad.kind != kernelspec::RowProgramKind::MAP || ad.slot.opName != "add" ||
                      ad.compute != DataType::FLOAT32 || !ad.runtimeState.empty() ||
                      ad.slot.inputs.size() != 2 || ad.slot.outputs.size() != 1 ||
                      !isContigCOperand(ad.slot.outputs[0]) ||
                      shapeProduct(ad.slot.outputs[0].shape) != outerN * hc * innerD) {
                    return false;
                  }
                  const int a = resolveAlias(static_cast<int>(ad.slot.inputs[0].id), aliases);
                  const int b = resolveAlias(static_cast<int>(ad.slot.inputs[1].id), aliases);
                  if ((a == rOutId && b == expectedOtherId) || (b == rOutId && a == expectedOtherId)) {
                    addOutId = static_cast<int>(ad.slot.outputs[0].id);
                    return true;
                  }
                  return false;
                };
                if (hasInject) {
                  int deltaId = -1;
                  if (mc.size() == 2 && checkMul(mc[0], deltaId) && checkAdd(mc[1], deltaId, combOutId)) {
                    internalDead.push_back(deltaId);
                    internalDead.push_back(combOutId);
                    computeSteps.push_back(cur);
                    cur = advancePassive(cur + 1, 12, passive, aliases);
                    combineOk = true;
                  } else if (mc.size() == 1 && checkMul(mc[0], deltaId)) {
                    std::vector<size_t> pTmp = passive;
                    std::unordered_map<int, int> aTmp = aliases;
                    size_t pAdd = advancePassive(cur + 1, 4, pTmp, aTmp);
                    if (pAdd < steps.size() && !steps[pAdd].native && steps[pAdd].range.members.size() == 1 &&
                        checkAdd(steps[pAdd].range.members[0], deltaId, combOutId)) {
                      passive = std::move(pTmp);
                      aliases = std::move(aTmp);
                      internalDead.push_back(deltaId);
                      internalDead.push_back(combOutId);
                      computeSteps.push_back(cur);
                      computeSteps.push_back(pAdd);
                      cur = advancePassive(pAdd + 1, 12, passive, aliases);
                      combineOk = true;
                    }
                  }
                } else {
                  if (mc.size() == 1 && checkAdd(mc[0], bOutId, combOutId)) {
                    internalDead.push_back(combOutId);
                    computeSteps.push_back(cur);
                    cur = advancePassive(cur + 1, 12, passive, aliases);
                    combineOk = true;
                  }
                }
              }

              // Trailing cast(combinedFlat FP32 -> out BF16/HALF)
              DataType oInDt = DataType::UNKNOWN, oOutDt = DataType::UNKNOWN;
              int oInId = -1, oOutId = -1;
              kernelspec::SlotOperand oInOp{}, oOutOp{};
              TritonKernelArg outArg{};
              if (combineOk && isSingleCast(cur, oInDt, oOutDt, oInId, oOutId, oInOp, oOutOp) &&
                  oInDt == DataType::FLOAT32 && (oOutDt == DataType::BFLOAT16 || oOutDt == DataType::HALF) &&
                  shapeProduct(oOutOp.shape) == outerN * hc * innerD &&
                  resolveAlias(oInId, aliases) == combOutId &&
                  makeArgFromOperand(oOutOp, true, outArg)) {
                computeSteps.push_back(cur);
                const size_t lastComputeIdx = cur;
                const int spanFirst = steps[i].first;
                const int spanLast = steps[lastComputeIdx].last;
                bool spanOk = verifyPassiveStepsInSpan(passive, spanFirst, spanLast) &&
                              isProducerBeforeSpan(resArg.slotIndex, spanFirst) &&
                              isProducerBeforeSpan(blkArg.slotIndex, spanFirst) &&
                              (!hasInject || isProducerBeforeSpan(injArg.slotIndex, spanFirst));
                for (int deadId : internalDead) {
                  if (!allConsumersInSpan(deadId, spanFirst, spanLast)) { spanOk = false; break; }
                }
                if (spanOk) {
                  CudaHcCombineSpec spec{};
                  spec.resArg = resArg;
                  spec.blkArg = blkArg;
                  spec.hasInject = hasInject;
                  spec.injArg = injArg;
                  spec.injScale = injScale;
                  spec.outArg = outArg;
                  spec.outerN = outerN;
                  spec.hc = hc;
                  spec.innerD = innerD;
                  TritonIRModule mod{};
                  if (emitCudaHcCombinePtx(spec, "dsp", mod) && noBufferAliasHazard(mod.args)) {
                    CompileRange cr;
                    cr.first = spanFirst;
                    cr.last = spanLast;
                    for (size_t ci : computeSteps) {
                      for (const auto& m : steps[ci].range.members) cr.members.push_back(m);
                      for (int ms : steps[ci].range.memberSlots) cr.memberSlots.push_back(ms);
                    }
                    cr.hasCustomStage = true;
                    cr.customStage = std::move(mod);
                    fusedStepNext[i] = lastComputeIdx + 1;
                    fusedStepRange[i] = std::move(cr);
                    for (size_t k = i; k <= lastComputeIdx; ++k) stepConsumedByFusion[k] = 1;
                    fusedCountC++;
                    i = lastComputeIdx + 1;
                    continue;
                  }
                }
              }
            }
          }
        }
      }

      // ── Pattern C2 (FP32 / no-lead-cast): [sigmoid(inj), mul_scalar] + [reshape] + [mul(blk, w), add(res, delta)] [+ cast] ──
      if (!steps[i].native &&
          (steps[i].range.members.size() == 2 || steps[i].range.members.size() == 1) &&
          steps[i].range.members[0].kind == kernelspec::RowProgramKind::MAP &&
          steps[i].range.members[0].slot.opName == "sigmoid" &&
          steps[i].range.members[0].compute == DataType::FLOAT32 &&
          steps[i].range.members[0].runtimeState.empty() &&
          steps[i].range.members[0].slot.inputs.size() == 1 &&
          steps[i].range.members[0].slot.outputs.size() == 1) {
        std::unordered_map<int, int> aliases;
        std::vector<size_t> passive;
        std::vector<size_t> computeSteps;
        std::vector<int> internalDead;
        const auto& sigD = steps[i].range.members[0];
        const int sigOutId = static_cast<int>(sigD.slot.outputs[0].id);
        TritonKernelArg injArg{};
        float injScale = 1.0f;
        int wId = -1;
        size_t cur = i;
        bool injOk = makeArgFromOperand(sigD.slot.inputs[0], false, injArg);
        auto matchMulSc = [&](const kernelspec::RowDispatch& md) -> bool {
          if (md.kind != kernelspec::RowProgramKind::MAP || md.compute != DataType::FLOAT32 ||
              !md.runtimeState.empty() || md.slot.outputs.size() != 1 ||
              !isContigCOperand(md.slot.outputs[0])) {
            return false;
          }
          const std::string& nm = md.slot.opName;
          if ((nm == "multiply_scalar" || nm == "mul_scalar") &&
              md.slot.inputs.size() >= 1 && md.map.inputs.size() == 2 &&
              resolveAlias(static_cast<int>(md.slot.inputs[0].id), aliases) == sigOutId &&
              md.map.inputs[1].bound && md.map.inputs[1].boundWord < 0) {
            injScale = static_cast<float>(md.map.inputs[1].constant);
            wId = static_cast<int>(md.slot.outputs[0].id);
            return true;
          }
          return false;
        };
        if (injOk) {
          if (steps[i].range.members.size() == 2 && matchMulSc(steps[i].range.members[1])) {
            internalDead.push_back(sigOutId);
            internalDead.push_back(wId);
            computeSteps.push_back(i);
            cur = advancePassive(i + 1, 12, passive, aliases);
          } else if (steps[i].range.members.size() == 1) {
            size_t pMs = advancePassive(i + 1, 4, passive, aliases);
            if (pMs < steps.size() && !steps[pMs].native && steps[pMs].range.members.size() == 1 &&
                matchMulSc(steps[pMs].range.members[0])) {
              internalDead.push_back(sigOutId);
              internalDead.push_back(wId);
              computeSteps.push_back(i);
              computeSteps.push_back(pMs);
              cur = advancePassive(pMs + 1, 12, passive, aliases);
            } else {
              injOk = false;
            }
          } else {
            injOk = false;
          }
        }
        if (injOk && cur < steps.size() && !steps[cur].native) {
          const auto& mc = steps[cur].range.members;
          const kernelspec::RowDispatch* mulPtr = nullptr;
          const kernelspec::RowDispatch* addPtr = nullptr;
          size_t lastCombIdx = cur;
          if (mc.size() == 2 && mc[0].kind == kernelspec::RowProgramKind::MAP && mc[0].slot.opName == "multiply" &&
              mc[1].kind == kernelspec::RowProgramKind::MAP && mc[1].slot.opName == "add") {
            mulPtr = &mc[0];
            addPtr = &mc[1];
            computeSteps.push_back(cur);
          } else if (mc.size() == 1 && mc[0].kind == kernelspec::RowProgramKind::MAP &&
                     mc[0].slot.opName == "multiply") {
            size_t pAdd = advancePassive(cur + 1, 4, passive, aliases);
            if (pAdd < steps.size() && !steps[pAdd].native && steps[pAdd].range.members.size() == 1 &&
                steps[pAdd].range.members[0].kind == kernelspec::RowProgramKind::MAP &&
                steps[pAdd].range.members[0].slot.opName == "add") {
              mulPtr = &mc[0];
              addPtr = &steps[pAdd].range.members[0];
              computeSteps.push_back(cur);
              computeSteps.push_back(pAdd);
              lastCombIdx = pAdd;
            }
          }
          if (mulPtr != nullptr && addPtr != nullptr &&
              mulPtr->compute == DataType::FLOAT32 && addPtr->compute == DataType::FLOAT32 &&
              mulPtr->runtimeState.empty() && addPtr->runtimeState.empty() &&
              mulPtr->slot.inputs.size() == 2 && mulPtr->slot.outputs.size() == 1 &&
              addPtr->slot.inputs.size() == 2 && addPtr->slot.outputs.size() == 1 &&
              isContigCOperand(addPtr->slot.outputs[0]) && addPtr->slot.outputs[0].shape.size() == 4) {
            const auto& outSh = addPtr->slot.outputs[0].shape;
            const int64_t outerN = static_cast<int64_t>(outSh[0]) * static_cast<int64_t>(outSh[1]);
            const int64_t hc = static_cast<int64_t>(outSh[2]);
            const int64_t innerD = static_cast<int64_t>(outSh[3]);
            const int ma = resolveAlias(static_cast<int>(mulPtr->slot.inputs[0].id), aliases);
            const int mb = resolveAlias(static_cast<int>(mulPtr->slot.inputs[1].id), aliases);
            int blkOpIdx = (ma == wId && mb != wId) ? 1 : ((mb == wId && ma != wId) ? 0 : -1);
            const int deltaId = static_cast<int>(mulPtr->slot.outputs[0].id);
            const int aa = resolveAlias(static_cast<int>(addPtr->slot.inputs[0].id), aliases);
            const int ab = resolveAlias(static_cast<int>(addPtr->slot.inputs[1].id), aliases);
            int resOpIdx = (aa == deltaId && ab != deltaId) ? 1 : ((ab == deltaId && aa != deltaId) ? 0 : -1);
            if (blkOpIdx >= 0 && resOpIdx >= 0 && shapeProduct(sigD.slot.inputs[0].shape) == outerN * hc) {
              const auto& blkOp = mulPtr->slot.inputs[static_cast<size_t>(blkOpIdx)];
              const auto& resOp = addPtr->slot.inputs[static_cast<size_t>(resOpIdx)];
              TritonKernelArg blkArg{}, resArg{}, outArg{};
              if (blkOp.shape.size() == 4 &&
                  static_cast<int64_t>(blkOp.shape[0]) * static_cast<int64_t>(blkOp.shape[1]) == outerN &&
                  blkOp.shape[2] == 1 && blkOp.shape[3] == innerD &&
                  resOp.shape == outSh &&
                  makeArgFromId(resolveAlias(static_cast<int>(blkOp.id), aliases), false, blkArg) &&
                  makeArgFromId(resolveAlias(static_cast<int>(resOp.id), aliases), false, resArg)) {
                internalDead.push_back(deltaId);
                size_t lastComputeIdx = lastCombIdx;
                const int combOutId = static_cast<int>(addPtr->slot.outputs[0].id);
                std::vector<size_t> pTmp = passive;
                std::unordered_map<int, int> aTmp = aliases;
                size_t pCast = advancePassive(lastCombIdx + 1, 12, pTmp, aTmp);
                DataType oInDt = DataType::UNKNOWN, oOutDt = DataType::UNKNOWN;
                int oInId = -1, oOutId = -1;
                kernelspec::SlotOperand oInOp{}, oOutOp{};
                bool outOk = false;
                if (isSingleCast(pCast, oInDt, oOutDt, oInId, oOutId, oInOp, oOutOp) &&
                    oInDt == DataType::FLOAT32 && (oOutDt == DataType::BFLOAT16 || oOutDt == DataType::HALF) &&
                    shapeProduct(oOutOp.shape) == outerN * hc * innerD &&
                    resolveAlias(oInId, aTmp) == combOutId &&
                    makeArgFromOperand(oOutOp, true, outArg)) {
                  internalDead.push_back(combOutId);
                  passive = std::move(pTmp);
                  aliases = std::move(aTmp);
                  computeSteps.push_back(pCast);
                  lastComputeIdx = pCast;
                  outOk = true;
                } else if (makeArgFromOperand(addPtr->slot.outputs[0], true, outArg)) {
                  outOk = true;
                }
                if (outOk) {
                  const int spanFirst = steps[i].first;
                  const int spanLast = steps[lastComputeIdx].last;
                  bool spanOk = verifyPassiveStepsInSpan(passive, spanFirst, spanLast) &&
                                isProducerBeforeSpan(resArg.slotIndex, spanFirst) &&
                                isProducerBeforeSpan(blkArg.slotIndex, spanFirst) &&
                                isProducerBeforeSpan(injArg.slotIndex, spanFirst);
                  for (int deadId : internalDead) {
                    if (!allConsumersInSpan(deadId, spanFirst, spanLast)) { spanOk = false; break; }
                  }
                  if (spanOk) {
                    CudaHcCombineSpec spec{};
                    spec.resArg = resArg;
                    spec.blkArg = blkArg;
                    spec.hasInject = true;
                    spec.injArg = injArg;
                    spec.injScale = injScale;
                    spec.outArg = outArg;
                    spec.outerN = outerN;
                    spec.hc = hc;
                    spec.innerD = innerD;
                    TritonIRModule mod{};
                    if (emitCudaHcCombinePtx(spec, "dsp", mod) && noBufferAliasHazard(mod.args)) {
                      CompileRange cr;
                      cr.first = spanFirst;
                      cr.last = spanLast;
                      for (size_t ci : computeSteps) {
                        for (const auto& m : steps[ci].range.members) cr.members.push_back(m);
                        for (int ms : steps[ci].range.memberSlots) cr.memberSlots.push_back(ms);
                      }
                      cr.hasCustomStage = true;
                      cr.customStage = std::move(mod);
                      fusedStepNext[i] = lastComputeIdx + 1;
                      fusedStepRange[i] = std::move(cr);
                      for (size_t k = i; k <= lastComputeIdx; ++k) stepConsumedByFusion[k] = 1;
                      fusedCountC++;
                      i = lastComputeIdx + 1;
                      continue;
                    }
                  }
                }
              }
            }
          }
        }
      }

      // ── Pattern C3 (pre-computed w4d): [cast(blk4d)] + [mul(blk4d, w4d), add(res4d, delta)] + [reshape + cast(out)] ──
      // Handles SameDiff schedules where sigmoid(inject)*2 (and optionally cast(res4d))
      // were topologically hoisted ahead of the attention/MoE block.
      {
        std::unordered_map<int, int> aliases;
        std::vector<size_t> passive;
        std::vector<size_t> computeSteps;
        std::vector<int> internalDead;
        size_t cur = i;
        bool hasBlkCast = false;
        int blkCastOutId = -1;
        TritonKernelArg blkCastInArg{};
        {
          DataType bInDt = DataType::UNKNOWN, bOutDt = DataType::UNKNOWN;
          int bInId = -1, bOutId = -1;
          kernelspec::SlotOperand bInOp{}, bOutOp{};
          if (isSingleCast(cur, bInDt, bOutDt, bInId, bOutId, bInOp, bOutOp) &&
              (bInDt == DataType::BFLOAT16 || bInDt == DataType::HALF) && bOutDt == DataType::FLOAT32 &&
              bOutOp.shape.size() == 4 && bOutOp.shape[2] == 1 &&
              makeArgFromOperand(bInOp, false, blkCastInArg)) {
            hasBlkCast = true;
            blkCastOutId = bOutId;
            internalDead.push_back(bOutId);
            computeSteps.push_back(cur);
            cur = advancePassive(cur + 1, 12, passive, aliases);
          }
        }
        if (cur < steps.size() && !steps[cur].native) {
          const auto& mc = steps[cur].range.members;
          const kernelspec::RowDispatch* mulPtr = nullptr;
          const kernelspec::RowDispatch* addPtr = nullptr;
          size_t lastCombIdx = cur;
          if (mc.size() == 2 && mc[0].kind == kernelspec::RowProgramKind::MAP && mc[0].slot.opName == "multiply" &&
              mc[1].kind == kernelspec::RowProgramKind::MAP && mc[1].slot.opName == "add") {
            mulPtr = &mc[0];
            addPtr = &mc[1];
            computeSteps.push_back(cur);
          } else if (mc.size() == 1 && mc[0].kind == kernelspec::RowProgramKind::MAP &&
                     mc[0].slot.opName == "multiply") {
            std::vector<size_t> pTmp = passive;
            std::unordered_map<int, int> aTmp = aliases;
            size_t pAdd = advancePassive(cur + 1, 4, pTmp, aTmp);
            if (pAdd < steps.size() && !steps[pAdd].native && steps[pAdd].range.members.size() == 1 &&
                steps[pAdd].range.members[0].kind == kernelspec::RowProgramKind::MAP &&
                steps[pAdd].range.members[0].slot.opName == "add") {
              passive = std::move(pTmp);
              aliases = std::move(aTmp);
              mulPtr = &mc[0];
              addPtr = &steps[pAdd].range.members[0];
              computeSteps.push_back(cur);
              computeSteps.push_back(pAdd);
              lastCombIdx = pAdd;
            }
          }
          if (mulPtr != nullptr && addPtr != nullptr &&
              mulPtr->compute == DataType::FLOAT32 && addPtr->compute == DataType::FLOAT32 &&
              mulPtr->runtimeState.empty() && addPtr->runtimeState.empty() &&
              mulPtr->slot.inputs.size() == 2 && mulPtr->slot.outputs.size() == 1 &&
              addPtr->slot.inputs.size() == 2 && addPtr->slot.outputs.size() == 1 &&
              isContigCOperand(addPtr->slot.outputs[0]) && addPtr->slot.outputs[0].shape.size() == 4) {
            const auto& outSh = addPtr->slot.outputs[0].shape;
            const int64_t outerN = static_cast<int64_t>(outSh[0]) * static_cast<int64_t>(outSh[1]);
            const int64_t hc = static_cast<int64_t>(outSh[2]);
            const int64_t innerD = static_cast<int64_t>(outSh[3]);
            const auto& m0 = mulPtr->slot.inputs[0];
            const auto& m1 = mulPtr->slot.inputs[1];
            auto isBlkShape = [&](const kernelspec::SlotOperand& op) {
              return op.shape.size() == 4 &&
                     static_cast<int64_t>(op.shape[0]) * static_cast<int64_t>(op.shape[1]) == outerN &&
                     op.shape[2] == 1 && op.shape[3] == innerD;
            };
            auto isW4dShape = [&](const kernelspec::SlotOperand& op) {
              return op.shape.size() == 4 &&
                     static_cast<int64_t>(op.shape[0]) * static_cast<int64_t>(op.shape[1]) == outerN &&
                     op.shape[2] == hc && op.shape[3] == 1;
            };
            int blkIdx = -1, wIdx = -1;
            if (isBlkShape(m0) && isW4dShape(m1)) { blkIdx = 0; wIdx = 1; }
            else if (isBlkShape(m1) && isW4dShape(m0)) { blkIdx = 1; wIdx = 0; }
            const int deltaId = static_cast<int>(mulPtr->slot.outputs[0].id);
            const int aa = resolveAlias(static_cast<int>(addPtr->slot.inputs[0].id), aliases);
            const int ab = resolveAlias(static_cast<int>(addPtr->slot.inputs[1].id), aliases);
            int resIdx = (aa == deltaId && ab != deltaId) ? 1 : ((ab == deltaId && aa != deltaId) ? 0 : -1);
            if (blkIdx >= 0 && wIdx >= 0 && resIdx >= 0 && hc >= 2 && innerD >= 2) {
              const auto& blkOp = mulPtr->slot.inputs[static_cast<size_t>(blkIdx)];
              const auto& wOp = mulPtr->slot.inputs[static_cast<size_t>(wIdx)];
              const auto& resOp = addPtr->slot.inputs[static_cast<size_t>(resIdx)];
              bool blkMatched = !hasBlkCast || (resolveAlias(static_cast<int>(blkOp.id), aliases) == blkCastOutId);
              TritonKernelArg blkArg{}, wArg{}, resArg{}, outArg{};
              if (blkMatched && resOp.shape == outSh &&
                  (hasBlkCast ? (blkArg = blkCastInArg, true)
                              : makeArgFromId(resolveAlias(static_cast<int>(blkOp.id), aliases), false, blkArg)) &&
                  makeArgFromId(resolveAlias(static_cast<int>(wOp.id), aliases), false, wArg) &&
                  makeArgFromId(resolveAlias(static_cast<int>(resOp.id), aliases), false, resArg)) {
                internalDead.push_back(deltaId);
                const int combOutId = static_cast<int>(addPtr->slot.outputs[0].id);
                size_t lastComputeIdx = lastCombIdx;
                bool hasTrailCast = false;
                std::vector<size_t> pTmp = passive;
                std::unordered_map<int, int> aTmp = aliases;
                size_t pCast = advancePassive(lastCombIdx + 1, 12, pTmp, aTmp);
                DataType oInDt = DataType::UNKNOWN, oOutDt = DataType::UNKNOWN;
                int oInId = -1, oOutId = -1;
                kernelspec::SlotOperand oInOp{}, oOutOp{};
                if (isSingleCast(pCast, oInDt, oOutDt, oInId, oOutId, oInOp, oOutOp) &&
                    oInDt == DataType::FLOAT32 && (oOutDt == DataType::BFLOAT16 || oOutDt == DataType::HALF) &&
                    shapeProduct(oOutOp.shape) == outerN * hc * innerD &&
                    resolveAlias(oInId, aTmp) == combOutId &&
                    makeArgFromOperand(oOutOp, true, outArg)) {
                  internalDead.push_back(combOutId);
                  passive = std::move(pTmp);
                  aliases = std::move(aTmp);
                  computeSteps.push_back(pCast);
                  lastComputeIdx = pCast;
                  hasTrailCast = true;
                }
                if ((hasBlkCast || hasTrailCast) &&
                    (hasTrailCast || makeArgFromOperand(addPtr->slot.outputs[0], true, outArg))) {
                  const int spanFirst = steps[i].first;
                  const int spanLast = steps[lastComputeIdx].last;
                  bool spanOk = verifyPassiveStepsInSpan(passive, spanFirst, spanLast) &&
                                isProducerBeforeSpan(resArg.slotIndex, spanFirst) &&
                                isProducerBeforeSpan(blkArg.slotIndex, spanFirst) &&
                                isProducerBeforeSpan(wArg.slotIndex, spanFirst);
                  for (int deadId : internalDead) {
                    if (!allConsumersInSpan(deadId, spanFirst, spanLast)) { spanOk = false; break; }
                  }
                  if (spanOk) {
                    CudaHcCombineSpec spec{};
                    spec.resArg = resArg;
                    spec.blkArg = blkArg;
                    spec.hasInject = true;
                    spec.injectPreScaled = true;
                    spec.injArg = wArg;
                    spec.injScale = 1.0f;
                    spec.outArg = outArg;
                    spec.outerN = outerN;
                    spec.hc = hc;
                    spec.innerD = innerD;
                    TritonIRModule mod{};
                    if (emitCudaHcCombinePtx(spec, "dsp", mod) && noBufferAliasHazard(mod.args)) {
                      CompileRange cr;
                      cr.first = spanFirst;
                      cr.last = spanLast;
                      for (size_t ci : computeSteps) {
                        for (const auto& m : steps[ci].range.members) cr.members.push_back(m);
                        for (int ms : steps[ci].range.memberSlots) cr.memberSlots.push_back(ms);
                      }
                      cr.hasCustomStage = true;
                      cr.customStage = std::move(mod);
                      fusedStepNext[i] = lastComputeIdx + 1;
                      fusedStepRange[i] = std::move(cr);
                      for (size_t k = i; k <= lastComputeIdx; ++k) stepConsumedByFusion[k] = 1;
                      fusedCountC++;
                      i = lastComputeIdx + 1;
                      continue;
                    }
                  }
                }
              }
            }
          }
        }
      }

      // ── Pattern D (Round 160): QSA compressed-key block pooling + RMSNorm, optionally fused with
      //    preceding raw key-cache update:
      //      D0: gather(kRaw, clampedRel, axis=1) + [cast] + [reshape(isNew)] + Where(isNew, gathered, cacheIn)
      //          + concat(fullKRaw, zerosTail, axis=1) + slice([0,0,0], [B, nBlocks*C, D])
      //          + [reshape] + [cast(->FP32)] + reduce_mean(axis=2) + [reshape] + rms_norm(gamma)
      //      D2: concat(fullKRaw, zerosTail, axis=1) + slice([0,0,0], [B, nBlocks*C, D])
      //          + [reshape] + [cast(->FP32)] + reduce_mean(axis=2) + [reshape] + rms_norm(gamma)
      {
        auto matchQsaPoolRmsNormTail =
            [&](size_t pCatStart, int expectedFullKId, const kernelspec::SlotOperand& expectedFullKOp,
                bool hasCacheUpdate, const TritonKernelArg& cacheInArg, const TritonKernelArg& kRawArg,
                const TritonKernelArg& relIdxArg, const TritonKernelArg& isNewArg,
                const TritonKernelArg& cacheOutArg, int64_t sq,
                std::vector<size_t> passive, std::unordered_map<int, int> aliases,
                std::vector<size_t> computeSteps, std::vector<int> internalDead,
                size_t& outLastComputeIdx, CompileRange& outCr) -> bool {
          if (pCatStart >= steps.size() || steps[pCatStart].native || steps[pCatStart].range.members.size() != 1) {
            return false;
          }
          const kernelspec::RowDispatch& catD = steps[pCatStart].range.members[0];
          if (catD.slot.opName != "concat" || !catD.runtimeState.empty() || catD.slot.outputs.size() != 1) {
            return false;
          }
          const bool axisInLast = (!catD.slot.bArgs.empty() && catD.slot.bArgs[0]);
          const size_t numCatIn = axisInLast ? (catD.slot.inputs.size() > 0 ? catD.slot.inputs.size() - 1 : 0)
                                             : catD.slot.inputs.size();
          if (numCatIn != 2) return false;
          if (!isContigCOperand(catD.slot.inputs[0]) || !isContigCOperand(catD.slot.outputs[0])) return false;
          const auto& in0Op = catD.slot.inputs[0];
          const auto& in1Op = catD.slot.inputs[1];
          const auto& catOutOp = catD.slot.outputs[0];
          if (in0Op.shape.size() != 3 || in1Op.shape.size() != 3 || catOutOp.shape.size() != 3) return false;
          LongType catAxis = 0;
          if (axisInLast) {
            const int axId = static_cast<int>(catD.slot.inputs[numCatIn].id);
            NDArray* axArr = planSourceArray(axId, externalInputs, numExternalInputs, compileSlots, totalOutputSlots);
            if (axArr == nullptr || axArr->lengthOf() != 1) return false;
            if (!axArr->isActualOnHostSide()) axArr->syncToHost();
            catAxis = axArr->e<LongType>(0);
          } else {
            if (catD.slot.iArgs.empty()) return false;
            catAxis = catD.slot.iArgs[0];
          }
          if (catAxis < 0) catAxis += 3;
          if (catAxis != 1) return false;

          const int catIn0Id = resolveAlias(static_cast<int>(in0Op.id), aliases);
          if (hasCacheUpdate) {
            if (catIn0Id != expectedFullKId) return false;
          } else {
            if (in0Op.type != DataType::BFLOAT16 && in0Op.type != DataType::HALF && in0Op.type != DataType::FLOAT32) {
              return false;
            }
          }
          const int64_t batch = static_cast<int64_t>(in0Op.shape[0]);
          const int64_t kvLen = static_cast<int64_t>(in0Op.shape[1]);
          const int64_t cols = static_cast<int64_t>(in0Op.shape[2]);
          const int64_t padC = static_cast<int64_t>(in1Op.shape[1]);
          if (batch < 1 || kvLen < 1 || cols < 1 || cols > 512 || padC < 1) return false;
          if (static_cast<int64_t>(in1Op.shape[0]) != batch || static_cast<int64_t>(in1Op.shape[2]) != cols) {
            return false;
          }
          if (static_cast<int64_t>(catOutOp.shape[1]) != kvLen + padC) return false;

          const int catOutId = static_cast<int>(catOutOp.id);
          computeSteps.push_back(pCatStart);
          internalDead.push_back(catOutId);

          // Step 2: slice(kPaddedFull, begin=[0,0,0], size=[B, paddedLen, D])
          size_t pSlice = advancePassive(pCatStart + 1, 12, passive, aliases);
          if (pSlice >= steps.size() || steps[pSlice].native || steps[pSlice].range.members.size() != 1) return false;
          const kernelspec::RowDispatch& slD = steps[pSlice].range.members[0];
          if (slD.slot.opName != "slice" || !slD.runtimeState.empty() || slD.slot.inputs.empty() ||
              slD.slot.outputs.size() != 1) {
            return false;
          }
          if (resolveAlias(static_cast<int>(slD.slot.inputs[0].id), aliases) != catOutId) return false;
          if (!isContigCOperand(slD.slot.outputs[0]) || slD.slot.outputs[0].shape.size() != 3) return false;
          const auto& slOutOp = slD.slot.outputs[0];
          const int64_t paddedLen = static_cast<int64_t>(slOutOp.shape[1]);
          if (static_cast<int64_t>(slOutOp.shape[0]) != batch || static_cast<int64_t>(slOutOp.shape[2]) != cols ||
              paddedLen < kvLen || paddedLen > kvLen + padC) {
            return false;
          }
          // Verify slice begin == [0, 0, 0] from constant input[1] or iArgs
          bool beginIsZero = false;
          if (slD.slot.inputs.size() >= 3) {
            const int bId = resolveAlias(static_cast<int>(slD.slot.inputs[1].id), aliases);
            const bool bConst =
                (bId < 0) ||
                (bId < totalOutputSlots && outProducer[static_cast<size_t>(bId)] >= 0 &&
                 slots[outProducer[static_cast<size_t>(bId)]].frozenConstantSlot());
            if (bConst) {
              NDArray* bArr = planSourceArray(bId, externalInputs, numExternalInputs, compileSlots, totalOutputSlots);
              if (bArr != nullptr && bArr->lengthOf() == 3) {
                if (!bArr->isActualOnHostSide()) bArr->syncToHost();
                beginIsZero = (bArr->e<LongType>(0) == 0 && bArr->e<LongType>(1) == 0 && bArr->e<LongType>(2) == 0);
              }
            }
          } else if (slD.slot.iArgs.size() >= 6) {
            beginIsZero = (slD.slot.iArgs[0] == 0 && slD.slot.iArgs[1] == 0 && slD.slot.iArgs[2] == 0);
          }
          if (!beginIsZero) return false;

          // If paddedLen > kvLen, verify zerosTail is mathematically all-zeros (fill 0.0 or frozen zeros)
          if (paddedLen > kvLen) {
            const int zId = resolveAlias(static_cast<int>(in1Op.id), aliases);
            bool tailIsZero = false;
            if (zId >= 0 && zId < totalOutputSlots && outProducer[static_cast<size_t>(zId)] >= 0) {
              const NativeSlot& zProd = slots[outProducer[static_cast<size_t>(zId)]];
              if (zProd.ident.opName == "fill") {
                if (zProd.args.numTArgs > 0 && zProd.args.tArgs != nullptr && zProd.args.tArgs[0] == 0.0) {
                  tailIsZero = true;
                } else if (zProd.wiring.numInputs >= 2 && zProd.wiring.inputSourceIndices != nullptr) {
                  const int valId = zProd.wiring.inputSourceIndices[1];
                  const bool valConst =
                      (valId < 0) ||
                      (valId < totalOutputSlots && outProducer[static_cast<size_t>(valId)] >= 0 &&
                       slots[outProducer[static_cast<size_t>(valId)]].frozenConstantSlot());
                  if (valConst) {
                    NDArray* vArr =
                        planSourceArray(valId, externalInputs, numExternalInputs, compileSlots, totalOutputSlots);
                    if (vArr != nullptr && vArr->lengthOf() == 1) {
                      if (!vArr->isActualOnHostSide()) vArr->syncToHost();
                      tailIsZero = (vArr->e<double>(0) == 0.0);
                    }
                  }
                }
              }
            }
            if (!tailIsZero) return false;
          }

          const int slOutId = static_cast<int>(slOutOp.id);
          computeSteps.push_back(pSlice);
          internalDead.push_back(slOutId);

          // Step 3: optional [reshape] + [cast(BF16/FP16->FP32)]
          size_t pAfterSlice = advancePassive(pSlice + 1, 12, passive, aliases);
          int meanInExpectedId = slOutId;
          {
            DataType cInDt = DataType::UNKNOWN, cOutDt = DataType::UNKNOWN;
            int cInId = -1, cOutId = -1;
            kernelspec::SlotOperand cInOp{}, cOutOp{};
            if (isSingleCast(pAfterSlice, cInDt, cOutDt, cInId, cOutId, cInOp, cOutOp) &&
                cOutDt == DataType::FLOAT32 &&
                resolveAlias(cInId, aliases) == slOutId &&
                shapeProduct(cOutOp.shape) == batch * paddedLen * cols) {
              computeSteps.push_back(pAfterSlice);
              internalDead.push_back(cOutId);
              meanInExpectedId = cOutId;
              pAfterSlice = advancePassive(pAfterSlice + 1, 12, passive, aliases);
            }
          }

          // Step 4: reduce_mean(axis=2, keepDims=false) on [B, nBlocks, C, D] -> [B, nBlocks, D] FP32
          size_t pMean = pAfterSlice;
          if (pMean >= steps.size() || steps[pMean].native || steps[pMean].range.members.size() != 1) return false;
          const kernelspec::RowDispatch& meanD = steps[pMean].range.members[0];
          if (!meanD.hasProgram() || meanD.kind != kernelspec::RowProgramKind::REDUCE ||
              !meanD.runtimeState.empty() || meanD.row == nullptr ||
              !kernelspec::reduceIsMean(meanD) || meanD.slot.inputs.size() != 1 ||
              meanD.slot.outputs.size() != 1) {
            return false;
          }
          const kernelspec::ReduceContract& rc = meanD.reduce;
          if (rc.axes.size() != 1 || rc.axes[0] != 2 || rc.keepDims ||
              rc.inputShapes.empty() || rc.inputShapes[0].size() != 4) {
            return false;
          }
          if (!isContigCOperand(meanD.slot.inputs[0]) || !isContigCOperand(meanD.slot.outputs[0])) return false;
          if (resolveAlias(static_cast<int>(meanD.slot.inputs[0].id), aliases) != meanInExpectedId) return false;
          if (meanD.slot.outputs[0].type != DataType::FLOAT32) return false;
          const auto& mInSh = rc.inputShapes[0];
          const int64_t nBlocks = static_cast<int64_t>(mInSh[1]);
          const int64_t compressRatio = static_cast<int64_t>(mInSh[2]);
          if (static_cast<int64_t>(mInSh[0]) != batch || static_cast<int64_t>(mInSh[3]) != cols ||
              nBlocks < 1 || compressRatio < 1 || compressRatio > 16 || nBlocks * compressRatio != paddedLen) {
            return false;
          }
          const int meanOutId = static_cast<int>(meanD.slot.outputs[0].id);
          computeSteps.push_back(pMean);
          internalDead.push_back(meanOutId);

          // Step 5: optional [reshape([B, nBlocks, 1, D])] + rms_norm(gamma)
          size_t pRms = advancePassive(pMean + 1, 12, passive, aliases);
          if (!isSingleRmsNorm(pRms)) return false;
          const kernelspec::RowDispatch& rmsD = steps[pRms].range.members[0];
          const kernelspec::NormContract& nc = rmsD.norm;
          if (rmsD.slot.inputs.empty() || rmsD.slot.outputs.size() != 1) return false;
          if (!isContigCOperand(rmsD.slot.inputs[0]) || !isContigCOperand(rmsD.slot.outputs[0])) return false;
          if (resolveAlias(static_cast<int>(rmsD.slot.inputs[0].id), aliases) != meanOutId) return false;
          if (static_cast<int64_t>(nc.count) != cols ||
              shapeProduct(rmsD.slot.outputs[0].shape) != batch * nBlocks * cols) {
            return false;
          }
          bool hasGamma = false;
          TritonKernelArg gammaArg{};
          if (nc.params.size() == 1) {
            const int gSlot = kernelspec::dispatchInputOf(rmsD, nc.params[0].src);
            if (gSlot < 0 || static_cast<size_t>(gSlot) >= rmsD.slot.inputs.size()) return false;
            const auto& gOp = rmsD.slot.inputs[static_cast<size_t>(gSlot)];
            if (shapeProduct(gOp.shape) != cols || !makeArgFromOperand(gOp, false, gammaArg)) return false;
            hasGamma = true;
          }
          TritonKernelArg outArg{};
          if (!makeArgFromOperand(rmsD.slot.outputs[0], true, outArg)) return false;
          TritonKernelArg effCacheInArg = cacheInArg;
          if (!hasCacheUpdate) {
            if (!makeArgFromId(catIn0Id, false, effCacheInArg)) return false;
          }

          computeSteps.push_back(pRms);
          const int spanFirst = steps[i].first;
          const int spanLast = steps[pRms].last;
          if (!verifyPassiveStepsInSpan(passive, spanFirst, spanLast)) return false;
          for (int deadId : internalDead) {
            if (!allConsumersInSpan(deadId, spanFirst, spanLast)) return false;
          }
          if (!isProducerBeforeSpan(effCacheInArg.slotIndex, spanFirst)) return false;
          if (hasGamma && !isProducerBeforeSpan(gammaArg.slotIndex, spanFirst)) return false;
          if (hasCacheUpdate) {
            if (!isProducerBeforeSpan(kRawArg.slotIndex, spanFirst) ||
                !isProducerBeforeSpan(relIdxArg.slotIndex, spanFirst) ||
                !isProducerBeforeSpan(isNewArg.slotIndex, spanFirst)) {
              return false;
            }
          }

          CudaQsaPoolRmsNormSpec spec{};
          spec.hasCacheUpdate = hasCacheUpdate;
          spec.cacheInArg = effCacheInArg;
          spec.kRawArg = kRawArg;
          spec.relIdxArg = relIdxArg;
          spec.isNewArg = isNewArg;
          spec.cacheOutArg = cacheOutArg;
          spec.hasGamma = hasGamma;
          spec.gammaArg = gammaArg;
          spec.outArg = outArg;
          spec.batch = batch;
          spec.kvLen = kvLen;
          spec.sq = sq;
          spec.nBlocks = nBlocks;
          spec.compressRatio = compressRatio;
          spec.cols = cols;
          spec.epsilon = static_cast<float>(nc.scalars[0]);
          TritonIRModule mod{};
          if (!emitCudaQsaPoolRmsNormPtx(spec, "dsp", mod) || !noBufferAliasHazard(mod.args)) return false;

          outCr = CompileRange{};
          outCr.first = spanFirst;
          outCr.last = spanLast;
          for (size_t ci : computeSteps) {
            for (const auto& m : steps[ci].range.members) outCr.members.push_back(m);
            for (int ms : steps[ci].range.memberSlots) outCr.memberSlots.push_back(ms);
          }
          outCr.hasCustomStage = true;
          outCr.customStage = std::move(mod);
          outLastComputeIdx = pRms;
          return true;
        };

        bool matchedD = false;
        // Pattern D0: starts at gather(kRaw, clampedRel, axis=1) + [cast] + Where + concat + slice + mean + rms_norm
        if (steps[i].range.members.size() == 1 && steps[i].range.members[0].slot.opName == "gather" &&
            steps[i].range.members[0].runtimeState.empty()) {
          const kernelspec::RowDispatch& gD = steps[i].range.members[0];
          if (gD.slot.inputs.size() == 2 && gD.slot.outputs.size() == 1 &&
              isContigCOperand(gD.slot.inputs[0]) && isContigCOperand(gD.slot.inputs[1]) &&
              isContigCOperand(gD.slot.outputs[0]) && gD.slot.inputs[0].shape.size() == 3 &&
              gD.slot.inputs[1].shape.size() == 1) {
            LongType gAxis = gD.slot.iArgs.empty() ? 0 : gD.slot.iArgs[0];
            if (gAxis < 0) gAxis += 3;
            TritonKernelArg kRawArg{}, relIdxArg{};
            if (gAxis == 1 &&
                makeArgFromOperand(gD.slot.inputs[0], false, kRawArg) &&
                makeArgFromOperand(gD.slot.inputs[1], false, relIdxArg)) {
              const int64_t sq = static_cast<int64_t>(gD.slot.inputs[0].shape[1]);
              const int64_t gKvLen = static_cast<int64_t>(gD.slot.inputs[1].shape[0]);
              std::unordered_map<int, int> aliases;
              std::vector<size_t> passive;
              std::vector<size_t> computeSteps{i};
              std::vector<int> internalDead{static_cast<int>(gD.slot.outputs[0].id)};
              int curGathId = static_cast<int>(gD.slot.outputs[0].id);

              size_t pAfterG = advancePassive(i + 1, 12, passive, aliases);
              {
                DataType cInDt = DataType::UNKNOWN, cOutDt = DataType::UNKNOWN;
                int cInId = -1, cOutId = -1;
                kernelspec::SlotOperand cInOp{}, cOutOp{};
                if (isSingleCast(pAfterG, cInDt, cOutDt, cInId, cOutId, cInOp, cOutOp) &&
                    resolveAlias(cInId, aliases) == curGathId) {
                  computeSteps.push_back(pAfterG);
                  internalDead.push_back(cOutId);
                  curGathId = cOutId;
                  pAfterG = advancePassive(pAfterG + 1, 12, passive, aliases);
                }
              }

              // Next compute step: Where(isNew, gatheredNew, cacheIn)
              if (pAfterG < steps.size() && !steps[pAfterG].native && steps[pAfterG].range.members.size() == 1 &&
                  steps[pAfterG].range.members[0].slot.opName == "Where" &&
                  steps[pAfterG].range.members[0].runtimeState.empty()) {
                const kernelspec::RowDispatch& wD = steps[pAfterG].range.members[0];
                if (wD.slot.inputs.size() == 3 && wD.slot.outputs.size() == 1 &&
                    isContigCOperand(wD.slot.inputs[0]) && isContigCOperand(wD.slot.inputs[1]) &&
                    isContigCOperand(wD.slot.inputs[2]) && isContigCOperand(wD.slot.outputs[0]) &&
                    wD.slot.inputs[0].type == DataType::BOOL &&
                    shapeProduct(wD.slot.inputs[0].shape) == gKvLen &&
                    wD.slot.inputs[2].shape == wD.slot.outputs[0].shape &&
                    wD.slot.inputs[2].shape.size() == 3 &&
                    static_cast<int64_t>(wD.slot.inputs[2].shape[1]) == gKvLen &&
                    resolveAlias(static_cast<int>(wD.slot.inputs[1].id), aliases) == curGathId) {
                  // Verify condition broadcasts strictly along dim 1 ([1, kvLen, 1] or [kvLen, 1] or [kvLen])
                  const auto& condSh = wD.slot.inputs[0].shape;
                  const bool condBroadcastOk =
                      (condSh.size() == 3 && condSh[0] == 1 && static_cast<int64_t>(condSh[1]) == gKvLen &&
                       condSh[2] == 1);
                  const int isNewResolvedId = resolveAlias(static_cast<int>(wD.slot.inputs[0].id), aliases);
                  const int cacheInResolvedId = resolveAlias(static_cast<int>(wD.slot.inputs[2].id), aliases);
                  TritonKernelArg isNewArg{}, cacheInArg{}, cacheOutArg{};
                  if (condBroadcastOk &&
                      makeArgFromId(isNewResolvedId, false, isNewArg) &&
                      makeArgFromId(cacheInResolvedId, false, cacheInArg) &&
                      makeArgFromOperand(wD.slot.outputs[0], true, cacheOutArg)) {
                    computeSteps.push_back(pAfterG);
                    const int fullKId = static_cast<int>(wD.slot.outputs[0].id);
                    size_t pCat = advancePassive(pAfterG + 1, 12, passive, aliases);
                    size_t lastComputeIdx = pAfterG;
                    CompileRange cr;
                    if (matchQsaPoolRmsNormTail(pCat, fullKId, wD.slot.outputs[0], true,
                                                cacheInArg, kRawArg, relIdxArg, isNewArg, cacheOutArg, sq,
                                                passive, aliases, computeSteps, internalDead,
                                                lastComputeIdx, cr)) {
                      fusedStepNext[i] = lastComputeIdx + 1;
                      fusedStepRange[i] = std::move(cr);
                      for (size_t k = i; k <= lastComputeIdx; ++k) stepConsumedByFusion[k] = 1;
                      fusedCountD++;
                      i = lastComputeIdx + 1;
                      matchedD = true;
                    }
                  }
                }
              }
            }
          }
        }
        if (matchedD) continue;

        // Pattern D2: standalone concat + slice + [reshape] + [cast] + reduce_mean + [reshape] + rms_norm
        if (steps[i].range.members.size() == 1 && steps[i].range.members[0].slot.opName == "concat" &&
            steps[i].range.members[0].runtimeState.empty()) {
          TritonKernelArg dummyArg{};
          kernelspec::SlotOperand dummyOp{};
          std::vector<size_t> passive;
          std::unordered_map<int, int> aliases;
          std::vector<size_t> computeSteps;
          std::vector<int> internalDead;
          size_t lastComputeIdx = i;
          CompileRange cr;
          if (matchQsaPoolRmsNormTail(i, -1, dummyOp, false,
                                      dummyArg, dummyArg, dummyArg, dummyArg, dummyArg, 0,
                                      passive, aliases, computeSteps, internalDead,
                                      lastComputeIdx, cr)) {
            fusedStepNext[i] = lastComputeIdx + 1;
            fusedStepRange[i] = std::move(cr);
            for (size_t k = i; k <= lastComputeIdx; ++k) stepConsumedByFusion[k] = 1;
            fusedCountD++;
            i = lastComputeIdx + 1;
            continue;
          }
        }
      }

      ++i;
    }
    if (fusedCountA + fusedCountB + fusedCountC + fusedCountD > 0) {
      DSP_DIAG(FUSION,
               "TritonGraphBackend: seg[%d-%d] CUDA cross-VIEW_TICK PTX fusion matched "
               "groupedRmsNorm=%d hcMixMean=%d hcCombine=%d qsaPoolRmsNorm=%d",
               seg.def.startSlot, seg.def.endSlot, fusedCountA, fusedCountB, fusedCountC, fusedCountD);
    }
  }
#endif

  for (size_t si = 0; si < steps.size(); ++si) {
#if defined(SD_CUDA)
    if (si < stepConsumedByFusion.size() && stepConsumedByFusion[si]) {
      if (fusedStepNext[si] > si) {
        ranges.push_back(std::move(fusedStepRange[si]));
      }
      continue;
    }
#endif
    TritonPlannedStep& step = steps[si];
    if (step.native) {
      compiledSeg.orderedRanges.push_back(SlotRange{step.first, step.last});
      nativeAudit.insert(nativeAudit.end(), step.nativeAudit.begin(), step.nativeAudit.end());
      DSP_DIAG(COMPILE, "TritonGraphBackend: slots [%d-%d] run natively", step.first, step.last);
      continue;
    }
    CompileRange range;
    range.first = step.range.first;
    range.last = step.range.last;
    range.members = std::move(step.range.members);
    range.memberSlots = std::move(step.range.memberSlots);
    range.visibleOutputs = std::move(step.range.visibleOutputs);
    ranges.push_back(std::move(range));
  }

  if (ranges.empty()) {
    DSP_DIAG(COMPILE, "TritonGraphBackend: no Triton ranges in segment [%d-%d]; every slot runs natively",
             seg.def.startSlot, seg.def.endSlot);
    compiledSeg.audit = nativeAudit;
    lastCompilationAudit_ = compiledSeg.audit;
    seg.compilationAudit = lastCompilationAudit_;
    compiledSeg.segInternalDtypeHash = cacheDtypeHash;
    {
      std::lock_guard<std::mutex> lock(cacheMtx_);
      bool reusedExistingEntry = false;
      for (auto it = cache_.begin(); it != cache_.end(); ++it) {
        if (it->first.segmentInstance != &seg ||
            it->first.shapeKey != seg.def.shapeKeyState.compiledShapeKey) continue;
        if (it->first.deviceId == key.deviceId &&
            it->first.segInternalDtypeHash == key.segInternalDtypeHash) {
          DSP_DIAG(COMPILE,
                   "SINGLE_RESOLUTION: reusing existing native-only cache entry for segment instance %p "
                   "shapeKey=%lld seg[%d-%d] (env fields differed but instance identity wins)",
                   (const void*)&seg, (long long)seg.def.shapeKeyState.compiledShapeKey,
                   seg.def.startSlot, seg.def.endSlot);
          lastCompilationAudit_ = it->second.audit;
          seg.compilationAudit = lastCompilationAudit_;
          totalCacheHits_++;
          reusedExistingEntry = true;
          break;
        }
      }
      if (!reusedExistingEntry) {
        failedCache_.erase(key);
        cache_[key] = std::move(compiledSeg);
        noteBindingsChanged();
        // Populate secondary dtype index so lookup sites without outputSlots can
        // find the right dtype hash for this live segment instance.
        dtypeIndex_[DtypeIndexKey{seg.def.startSlot, seg.def.endSlot, shapeKey,
                                  compileDevice, &seg}] = cacheDtypeHash;
      }
    }
    return true;
  }

  // -- Step 3: emit and compile every range on the compile workers. An
  // admitted range must build (ADR-0141): a failure is thrown, never
  // replaced with native execution. --
  // Deduplicate structurally identical ranges within this segment (e.g. 60 repeated
  // transformer layers -> ~23 unique ranges instead of 463) BEFORE calling emitTritonStages
  // + compileToGpuBinary, eliminating 95% of redundant MLIRContext/PTX emission and SHA-256
  // hashing while sharing the exact same SharedModulePtr and remapping tensor slot IDs.
  const bool allowRangeDedup =
      !kernelspec::artifactCacheWitnessEnabled() &&
      env.tritonDumpDir().empty() &&
      !env.tritonDumpSections() &&
      !env.tritonKernelDump() &&
      !env.tritonKernelOverride() &&
      !env.tritonAlwaysCompile() &&
      request.compilationPolicy().artifactOutputDirectory.empty() &&
      ranges.size() > 1;

  std::vector<size_t> compileIndices;
  compileIndices.reserve(ranges.size());
  std::vector<int> rangeRep(ranges.size(), -1);
  std::vector<std::vector<LongType>> rangeAlphaToId(ranges.size());
  if (allowRangeDedup) {
    std::unordered_map<std::string, size_t> structuralRangeMap;
    structuralRangeMap.reserve(64);
    std::string rangeKey;
    rangeKey.reserve(1024);

    auto buildRangeKey = [&](const CompileRange& range, std::string& keyOut,
                             std::vector<LongType>& alphaToIdOut) -> bool {
      if (range.hasCustomStage || range.members.empty()) return false;
      keyOut.clear();
      alphaToIdOut.clear();
      auto appendBytes = [&](const void* ptr, size_t n) {
        keyOut.append(static_cast<const char*>(ptr), n);
      };
      auto appendPod = [&](const auto& v) { appendBytes(&v, sizeof(v)); };
      auto appendDouble = [&](double v) {
        uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        appendPod(bits);
      };
      auto appendStr = [&](const std::string& str) {
        const size_t n = str.size();
        appendPod(n);
        if (n > 0) keyOut.append(str.data(), n);
      };
      auto internId = [&](LongType id) -> int {
        if (id == kernelspec::SlotOperand::kUnwiredOperand) return -1;
        for (size_t i = 0; i < alphaToIdOut.size(); ++i) {
          if (alphaToIdOut[i] == id) return static_cast<int>(i);
        }
        if (alphaToIdOut.size() >= 64) return -1;
        alphaToIdOut.push_back(id);
        return static_cast<int>(alphaToIdOut.size() - 1);
      };
      auto appendOperand = [&](const kernelspec::SlotOperand& op) -> bool {
        const int cid = internId(op.id);
        if (cid < 0) return false;
        appendPod(cid);
        const uint8_t isExt = op.id < 0 ? 1u : 0u;
        appendPod(isExt);
        appendPod(op.role);
        appendPod(op.inputRole);
        appendPod(op.type);
        appendPod(op.liveType);
        appendPod(op.offset);
        appendPod(op.order);
        appendPod(op.quantFormat);
        appendPod(op.flaggedEmpty);
        const size_t nShape = op.shape.size();
        appendPod(nShape);
        if (nShape > 0) appendBytes(op.shape.data(), nShape * sizeof(LongType));
        const size_t nStrides = op.strides.size();
        appendPod(nStrides);
        if (nStrides > 0) appendBytes(op.strides.data(), nStrides * sizeof(LongType));
        appendPod(op.valuesKnown);
        appendPod(op.valuesKeyed);
        appendPod(op.valuesPending);
        const size_t nVals = op.values.size();
        appendPod(nVals);
        for (double v : op.values) appendDouble(v);
        appendPod(op.keyedRangeKnown);
        if (op.keyedRangeKnown) {
          appendDouble(op.keyedMin);
          appendDouble(op.keyedMax);
        }
        return true;
      };

      const size_t nMembers = range.members.size();
      appendPod(nMembers);
      for (const kernelspec::RowDispatch& m : range.members) {
        if (!m.hasProgram() || m.row == nullptr || !m.runtimeState.empty() ||
            m.compaction.kind != kernelspec::KernelSpec::CompactionKind::NONE) {
          return false;
        }
        const kernelspec::SlotDescriptor& sl = m.slot;
        if (sl.opName == "fused_elementwise_chain" || !sl.rejection.empty() ||
            sl.fusedChain.isFusedChainHead || sl.fusedChain.fusedChainLength != 0 ||
            (sl.flags.ltEpilogueMember == 0 &&
             (sl.flags.ltEpilogueBiasSourceIdx >= 0 || sl.flags.ltEpilogueResidualSourceIdx >= 0))) {
          return false;
        }
        appendPod(m.row);
        appendPod(m.kind);
        appendPod(m.randomDrawCount);
        appendPod(sl.opHash);
        appendPod(sl.legacyFamily);
        appendPod(sl.legacyOpNum);
        appendPod(sl.resolvedRow);
        appendPod(sl.opTraits);
        appendStr(sl.opName);
        appendPod(sl.flags.isCustomOp);
        appendPod(sl.flags.inPlaceFused);
        appendPod(sl.flags.inPlaceFusedInputIdx);
        appendPod(sl.flags.ltEpilogueType);
        appendPod(sl.flags.ltEpilogueMember);
        appendPod(sl.flags.priorOutputInputs);
        appendPod(sl.flags.structuralIArgCount);
        const size_t nOpt = sl.optionalOutputs.size();
        appendPod(nOpt);
        if (nOpt > 0) appendBytes(sl.optionalOutputs.data(), nOpt);
        const size_t nSame = sl.sameInputViews.size();
        appendPod(nSame);
        for (const auto& p : sl.sameInputViews) {
          appendPod(p.first);
          appendPod(p.second);
        }
        const size_t nI = sl.iArgs.size();
        appendPod(nI);
        if (nI > 0) appendBytes(sl.iArgs.data(), nI * sizeof(LongType));
        const size_t nT = sl.tArgs.size();
        appendPod(nT);
        for (double tv : sl.tArgs) appendDouble(tv);
        const size_t nB = sl.bArgs.size();
        appendPod(nB);
        if (nB > 0) appendBytes(sl.bArgs.data(), nB);
        const size_t nD = sl.dArgs.size();
        appendPod(nD);
        if (nD > 0) appendBytes(sl.dArgs.data(), nD * sizeof(DataType));
        const size_t nS = sl.sArgs.size();
        appendPod(nS);
        for (const std::string& sv : sl.sArgs) appendStr(sv);
        const size_t nIn = sl.inputs.size();
        appendPod(nIn);
        for (const kernelspec::SlotOperand& inOp : sl.inputs) {
          if (!appendOperand(inOp)) return false;
        }
        const size_t nOut = sl.outputs.size();
        appendPod(nOut);
        for (const kernelspec::SlotOperand& outOp : sl.outputs) {
          if (!appendOperand(outOp)) return false;
        }
      }
      const size_t nVis = range.visibleOutputs.size();
      appendPod(nVis);
      for (LongType vid : range.visibleOutputs) {
        const int cid = internId(vid);
        if (cid < 0) return false;
        appendPod(cid);
      }
      return true;
    };

    for (size_t r = 0; r < ranges.size(); ++r) {
      if (buildRangeKey(ranges[r], rangeKey, rangeAlphaToId[r])) {
        auto it = structuralRangeMap.find(rangeKey);
        if (it != structuralRangeMap.end()) {
          rangeRep[r] = static_cast<int>(it->second);
          continue;
        }
        structuralRangeMap.emplace(rangeKey, r);
      }
      compileIndices.push_back(r);
    }
  } else {
    for (size_t r = 0; r < ranges.size(); ++r) compileIndices.push_back(r);
  }

  const int maxParallelCompiles = std::max(1, getMaxParallelCompilations());
  DSP_DIAG(COMPILE, "TritonGraphBackend: compiling %d unique range(s) (%d total) for [%d-%d] (opsCap=%d(env=%d), "
           "fusion=%d, scoring=%d, compileThreads=%d, device=%d)",
           static_cast<int>(compileIndices.size()), static_cast<int>(ranges.size()), seg.def.startSlot,
           seg.def.endSlot, maxOpsCap, envOpsCap, fusionEnabled ? 1 : 0, fusionScoring ? 1 : 0,
           maxParallelCompiles, compileDevice);

#if defined(__linux__)
  // host-heap-attrib: snapshot in-use heap before the compile workers run so the
  // existing post-batch MEMORY event below can report this batch's own before/after
  // delta, not just its after-the-fact absolute reading.
  const bool memDiagEnabledForBatch = DSP_DIAG_ENABLED(MEMORY);
  const size_t uordblksBeforeCompileBatch =
      memDiagEnabledForBatch ? static_cast<size_t>(mallinfo2().uordblks) : 0;
#endif

  auto compileOneRange = [&](CompileRange& range) {
    const auto rangeStart = std::chrono::steady_clock::now();
    try {
      if (range.hasCustomStage) {
        range.launchOrder = {0};
        CompiledKernel compiled = compileToGpuBinary(range.customStage, slots, range.first, range.last,
                                                     request.compilationPolicy());
        if (!compiled.module) {
          range.failure = compiled.failureReason.empty()
                              ? std::string("compileToGpuBinary returned no module without a reason")
                              : compiled.failureReason;
        } else {
          compiled.startSlot_ = range.first;
          compiled.endSlot_ = range.last;
          range.kernels.push_back(std::move(compiled));
        }
        const auto elapsedMs = static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                                          std::chrono::steady_clock::now() - rangeStart)
                                                          .count());
        DSP_DIAG(COMPILE, "TritonGraphBackend: custom fused range [%d-%d] (%d member(s)) %s in %lld ms%s%s",
                 range.first, range.last, static_cast<int>(range.members.size()),
                 range.failure.empty() ? "compiled" : "FAILED", elapsedMs,
                 range.failure.empty() ? "" : ": ", range.failure.c_str());
        return;
      }
      TritonStagedDispatch staged;
      // Slot-independent prefix: every stage owns its own MLIR module and CUmodule keyed by
      // content hash (`cacheHash` in sharedModules_ and KernelArtifactStore). Baking plan-local
      // slot indices (`dsp_<first>_<last>`) into the MLIR symbol name defeated both in-process
      // shared-module reuse across repeated transformer layers and cross-plan disk cache hits
      // whenever slot numbers shifted.
      static const std::string kStagePrefix = "dsp";
      range.failure = emitTritonStages(range.members, range.memberSlots, range.visibleOutputs, kStagePrefix, staged);
      if (range.failure.empty() && staged.stages.empty())
        range.failure = "central emission returned no stage kernels";
      if (range.failure.empty()) {
        range.scratch = staged.scratch;
        range.launchOrder = staged.launchOrder;
        range.rangeKernel = staged.rangeKernel;
        for (size_t s = 0; s < staged.stages.size(); ++s) {
          if (!range.failure.empty()) {
            releaseTritonIRModule(staged.stages[s]);
            continue;
          }
          CompiledKernel compiled = compileToGpuBinary(staged.stages[s], slots, range.first, range.last,
                                                       request.compilationPolicy());
          if (!compiled.module) {
            range.failure = compiled.failureReason.empty()
                                ? std::string("compileToGpuBinary returned no module without a reason")
                                : compiled.failureReason;
            continue;
          }
          compiled.startSlot_ = range.first;
          compiled.endSlot_ = range.last;
          range.kernels.push_back(std::move(compiled));
        }
      } else {
        for (auto& stage : staged.stages) releaseTritonIRModule(stage);
      }
    } catch (const std::exception& error) {
      range.failure = std::string("Triton stage build threw: ") + error.what();
    }
    const auto elapsedMs = static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                                      std::chrono::steady_clock::now() - rangeStart)
                                                      .count());
    DSP_DIAG(COMPILE, "TritonGraphBackend: range [%d-%d] (%d member(s)) %s in %lld ms%s%s",
             range.first, range.last, static_cast<int>(range.members.size()),
             range.failure.empty() ? "compiled" : "FAILED", elapsedMs,
             range.failure.empty() ? "" : ": ", range.failure.c_str());
  };

  std::atomic<size_t> nextRange{0};
  auto compileRanges = [&]() {
#if defined(SD_CUDA)
    if (compileDevice >= 0) {
      cudaError_t setDeviceErr = cudaSetDevice(compileDevice);
      if (setDeviceErr != cudaSuccess) {
        // This parallel compile lambda marks its remaining ranges failed and returns
        // instead of throwing (cooperative error accumulation); record rather than throw.
        DebugHelper::clearExpectedCudaErrorNoexcept(setDeviceErr,
            "TritonGraphBackend_compile.cu: compileRanges worker cudaSetDevice failed");
        const std::string failure = std::string("compile worker cudaSetDevice failed: ") +
                                    cudaGetErrorString(setDeviceErr);
        for (size_t idx = nextRange.fetch_add(1); idx < compileIndices.size(); idx = nextRange.fetch_add(1))
          ranges[compileIndices[idx]].failure = failure;
        return;
      }
    }
#endif
    // Level Zero binds nothing per thread: a module is created in the ordinal's
    // context explicitly (TritonTargetDispatch::loadModule(binary, ordinal)).
    for (size_t idx = nextRange.fetch_add(1); idx < compileIndices.size(); idx = nextRange.fetch_add(1)) {
      compileOneRange(ranges[compileIndices[idx]]);
    }
  };
  const int workers = std::min(maxParallelCompiles, static_cast<int>(compileIndices.size()));
  if (runOnCompileStacks(workers, compileRanges) == 0)
    return failSegment("no Triton compile worker thread could be started", true);

  // Clone compiled outputs for deduplicated ranges, remapping tensor operand IDs
  // from representative alpha IDs to each duplicate range's actual slot/ext IDs.
  std::vector<size_t> fallbackIndices;
  for (size_t r = 0; r < ranges.size(); ++r) {
    if (rangeRep[r] < 0) continue;
    const size_t repIdx = static_cast<size_t>(rangeRep[r]);
    const CompileRange& rep = ranges[repIdx];
    CompileRange& dst = ranges[r];
    if (!rep.failure.empty()) {
      dst.failure = rep.failure;
      continue;
    }
    const auto& repAlpha = rangeAlphaToId[repIdx];
    const auto& dstAlpha = rangeAlphaToId[r];
    bool cloneOk = (repAlpha.size() == dstAlpha.size()) && !rep.kernels.empty();
    auto remapId = [&](LongType repId, LongType& outId) -> bool {
      for (size_t i = 0; i < repAlpha.size(); ++i) {
        if (repAlpha[i] == repId) {
          outId = dstAlpha[i];
          return true;
        }
      }
      return false;
    };
    if (cloneOk) {
      for (const CompiledKernel& rk : rep.kernels) {
        if (!rk.module || !rk.module->shareable || !rk.runtime.empty() || !rk.rangeShapeTable.members.empty()) {
          cloneOk = false;
          break;
        }
      }
    }
    if (cloneOk) {
      kernelspec::DispatchKernel remappedKernel = rep.rangeKernel;
      for (kernelspec::SlotOperand& op : remappedKernel.inputs) {
        LongType mapped = 0;
        if (!remapId(op.id, mapped)) { cloneOk = false; break; }
        op.id = mapped;
      }
      if (cloneOk) {
        for (kernelspec::SlotOperand& op : remappedKernel.outputs) {
          LongType mapped = 0;
          if (!remapId(op.id, mapped)) { cloneOk = false; break; }
          op.id = mapped;
        }
      }
      std::vector<CompiledKernel> clonedKernels;
      if (cloneOk) {
        clonedKernels.reserve(rep.kernels.size());
        for (const CompiledKernel& rk : rep.kernels) {
          CompiledKernel ck = rk;
          ck.startSlot_ = dst.first;
          ck.endSlot_ = dst.last;
          for (TritonKernelArg& arg : ck.argSlotMapping) {
            if (arg.kind == TritonKernelArg::Kind::TENSOR) {
              LongType mapped = 0;
              if (!remapId(static_cast<LongType>(arg.slotIndex), mapped)) {
                cloneOk = false;
                break;
              }
              arg.slotIndex = static_cast<int>(mapped);
            } else if (arg.kind == TritonKernelArg::Kind::RUNTIME_STATE) {
              cloneOk = false;
              break;
            }
          }
          if (!cloneOk) break;
          clonedKernels.push_back(std::move(ck));
        }
      }
      if (cloneOk) {
        dst.scratch = rep.scratch;
        dst.launchOrder = rep.launchOrder;
        dst.rangeKernel = std::move(remappedKernel);
        dst.kernels = std::move(clonedKernels);
        for (size_t k = 0; k < dst.kernels.size(); ++k) {
          env.triton().recordModuleSharedHit();
        }
        continue;
      }
    }
    // Conservative fallback: schedule on the dedicated compile stack if any invariant didn't match.
    fallbackIndices.push_back(r);
  }
  if (!fallbackIndices.empty()) {
    std::atomic<size_t> nextFallback{0};
    auto compileFallbacks = [&]() {
#if defined(SD_CUDA)
      if (compileDevice >= 0) {
        cudaError_t setDeviceErr = cudaSetDevice(compileDevice);
        if (setDeviceErr != cudaSuccess) {
          DebugHelper::clearExpectedCudaErrorNoexcept(setDeviceErr,
              "TritonGraphBackend_compile.cu: compileFallbacks worker cudaSetDevice failed");
          const std::string failure = std::string("compile worker cudaSetDevice failed: ") +
                                      cudaGetErrorString(setDeviceErr);
          for (size_t idx = nextFallback.fetch_add(1); idx < fallbackIndices.size();
               idx = nextFallback.fetch_add(1))
            ranges[fallbackIndices[idx]].failure = failure;
          return;
        }
      }
#endif
      for (size_t idx = nextFallback.fetch_add(1); idx < fallbackIndices.size();
           idx = nextFallback.fetch_add(1)) {
        compileOneRange(ranges[fallbackIndices[idx]]);
      }
    };
    const int fbWorkers = std::min(maxParallelCompiles, static_cast<int>(fallbackIndices.size()));
    if (runOnCompileStacks(fbWorkers, compileFallbacks) == 0)
      return failSegment("no Triton compile worker thread could be started for dedup fallback", true);
  }

#if defined(__linux__)
  // Every compile worker above has exited (runOnCompileStacks joins before
  // returning), each having run the LLVM/MLIR/NVRTC/ptxas pipeline on its own
  // glibc arena. Measured (dsp-host-rss-leak / triton-compile-leak rounds):
  // mallinfo2().uordblks (in-use heap) rises monotonically batch over batch
  // while fordblks (free-but-retained arena) stays flat and malloc_trim(0)
  // changes nothing byte-for-byte before vs. after -- so this is not
  // free-listed arena memory a trim could reclaim; it is real in-use growth,
  // and the previous malloc_trim(0) call here was a measured no-op kept for
  // a theory (arena retention) that this data refutes. Removed.
  //
  // This sample is the discriminator the owning object search needs: it
  // reports this process's own compile-batch state (uordblks/rss) alongside
  // the live size of every Triton-owned cache that could retain a compiled
  // segment past its batch (cache_, dtypeIndex_, failedCache_ under
  // cacheMtx_; sharedModules_[compileDevice] resident entries/bytes under
  // loadedKernelsMtx_, via the existing thread-safe getResidentModuleBytes
  // accessor). None of these Triton-side tables is the unbounded grower --
  // see the root-cause writeup in this round's report -- but a coordinator
  // run with this event at full level attributes exactly how much of each
  // batch's growth is (not) resident here. Sampled only when the MEMORY
  // diagnostics category is enabled, via the same DspDiagnostics ring every
  // other MEMORY event in this file already uses, so there is no cost when
  // diagnostics are off.
  static std::atomic<uint64_t> tritonCompileHeapBatchCounter{0};
  // host-heap-attrib: cumulative, process-lifetime sum of this phase's own
  // (after - before) delta across every compile batch, so one run reports not
  // just a single batch's absolute reading but whether this phase's own
  // allocations are ever net-returned across many batches.
  static std::atomic<int64_t> tritonCompileHeapCumulativeDelta{0};
  if (memDiagEnabledForBatch) {
    const uint64_t batchIndex = tritonCompileHeapBatchCounter.fetch_add(1, std::memory_order_relaxed);
    const struct mallinfo2 mi = mallinfo2();
    sd::memory::MemoryReport rssReport;
    sd::memory::MemoryUtils::retrieveMemoryStatistics(rssReport);
    size_t cacheEntries = 0, dtypeIndexEntries = 0, failedCacheEntries = 0;
    {
      std::lock_guard<std::mutex> lock(cacheMtx_);
      cacheEntries = cache_.size();
      dtypeIndexEntries = dtypeIndex_.size();
      failedCacheEntries = failedCache_.size();
    }
    const size_t residentModuleBytes = (compileDevice >= 0 && compileDevice < kMaxTritonDevices)
        ? getResidentModuleBytes(compileDevice) : 0;
    const int64_t batchDelta = static_cast<int64_t>(static_cast<size_t>(mi.uordblks)) -
                                static_cast<int64_t>(uordblksBeforeCompileBatch);
    const int64_t cumulativeDelta =
        tritonCompileHeapCumulativeDelta.fetch_add(batchDelta, std::memory_order_relaxed) + batchDelta;
    DSP_DIAG(MEMORY,
             "TritonGraphBackend: compile-batch heap batch=%llu phase=compile "
             "uordblksBefore=%zu uordblks=%zu delta=%lld cumulative=%lld fordblks=%zu "
             "arena=%zu hblkhd=%zu rss=%lld cacheEntries=%zu dtypeIndexEntries=%zu "
             "failedCacheEntries=%zu residentModuleBytes[dev=%d]=%zu",
             static_cast<unsigned long long>(batchIndex), uordblksBeforeCompileBatch,
             static_cast<size_t>(mi.uordblks), static_cast<long long>(batchDelta),
             static_cast<long long>(cumulativeDelta),
             static_cast<size_t>(mi.fordblks),
             static_cast<size_t>(mi.arena), static_cast<size_t>(mi.hblkhd),
             static_cast<long long>(rssReport.getRSS()), cacheEntries, dtypeIndexEntries,
             failedCacheEntries, compileDevice, residentModuleBytes);
  }
#endif

  std::string failureDetail;
  for (const CompileRange& range : ranges) {
    if (range.failure.empty()) continue;
    if (!failureDetail.empty()) failureDetail += "; ";
    failureDetail += "range [" + std::to_string(range.first) + "-" + std::to_string(range.last) +
                     "] admitted by the central dispatcher failed to build: " + range.failure;
  }
  if (!failureDetail.empty()) {
    for (CompileRange& range : ranges)
      for (CompiledKernel& kernel : range.kernels) kernel.module.reset();
    evictAllDevicesIfOverBudget();
    return failSegment(failureDetail, true);
  }

  // -- Step 4: assemble in plan order. Each range's stages keep launch
  // order; its scratch joins the segment's, so a SCRATCH argument's index is
  // offset by the scratch the earlier ranges contributed. The stage binding
  // a dispatch's runtime state last advances that generator. --
  for (CompileRange& range : ranges) {
    const int scratchBase = static_cast<int>(compiledSeg.stageScratch.size());
    for (const kernelspec::KernelScratch& scratch : range.scratch) {
      CompiledSegment::StageScratch entry;
      entry.elements = scratch.elements;
      entry.type = scratch.type;
      compiledSeg.stageScratch.push_back(entry);
    }
    // The range members each stage reads runtime state of, and each member's
    // last state-reading stage (the one that advances its generator).
    std::vector<std::vector<int>> stageStateMembers(range.kernels.size());
    std::vector<bool> stageHasRangeTable(range.kernels.size(), false);
    std::vector<int> lastStateStageOf(range.members.size(), -1);
    for (size_t k = 0; k < range.kernels.size(); ++k) {
      bool hasRangeTable = false;
      const std::string stateFailure =
          rebaseScratchAndBindRuntimeState(range.members, scratchBase, range.scratch.size(),
                                           range.kernels[k].argSlotMapping, stageStateMembers[k],
                                           &range.rangeKernel, &hasRangeTable);
      if (!stateFailure.empty()) return failSegment(stateFailure, true);
      stageHasRangeTable[k] = hasRangeTable;
      for (int member : stageStateMembers[k]) lastStateStageOf[static_cast<size_t>(member)] = static_cast<int>(k);
    }
    // ADR-0144: the stage scratch element a compaction dispatch publishes its
    // true count in (kernelspec::compactionTotalScratch), for the
    // data-dependent-extent readback.
    int compactionTotal = -1;
    size_t compactionTotalByteOffset = 0;
    if (range.members.size() == 1 &&
        range.members.front().compaction.kind != kernelspec::KernelSpec::CompactionKind::NONE) {
      const kernelspec::CompactionTotalScratch total =
          kernelspec::compactionTotalScratch(range.members.front().compaction);
      if (total.valid && total.buffer >= 0 && total.buffer < static_cast<int>(range.scratch.size())) {
        compactionTotal = scratchBase + total.buffer;
        compactionTotalByteOffset = static_cast<size_t>(total.element) *
                                    DataTypeUtils::sizeOfElement(range.scratch[static_cast<size_t>(total.buffer)].type);
      }
    }
    for (size_t k = 0; k < range.kernels.size(); ++k) {
      CompiledKernel& kernel = range.kernels[k];
      kernel.compactionTotalScratch = compactionTotal;
      kernel.compactionTotalByteOffset = compactionTotalByteOffset;
      kernel.runtime.clear();
      for (int member : stageStateMembers[k]) {
        CompiledKernel::RuntimeMember bound;
        bound.slot = range.memberSlots.at(static_cast<size_t>(member));
        if (bound.slot < first || static_cast<size_t>(bound.slot - first) >= randomBindings.size())
          return failSegment("range member slot " + std::to_string(bound.slot) + " has no runtime state binding", true);
        bound.binding = randomBindings[static_cast<size_t>(bound.slot - first)];
        if (static_cast<int>(k) != lastStateStageOf[static_cast<size_t>(member)]) bound.binding.advanceSteps = 0;
        kernel.runtime.push_back(bound);
      }
      kernel.rangeShapeTable = GpuRangeShapeTableBinding{};
      if (stageHasRangeTable[k]) {
        kernel.rangeShapeTable.members = range.members;
        kernel.rangeShapeTable.kernel = range.rangeKernel;
        kernel.rangeShapeTable.memberSlots = range.memberSlots;
      }
    }
    // The launch list: every stage kernel in launchOrder (kernelspec::stageLaunchOrder). A stage a loop
    // repeats appears once per round, each entry sharing the stage's one driver module and holding its own
    // argument tables, so every round's launch binds the same buffers and a capture records each round.
    if (range.launchOrder.empty() && !range.kernels.empty())
      return failSegment("range [" + std::to_string(range.first) + "-" + std::to_string(range.last) +
                             "] carries no stage launch order",
                         true);
    for (size_t k : range.launchOrder) {
      if (k >= range.kernels.size())
        return failSegment("range [" + std::to_string(range.first) + "-" + std::to_string(range.last) +
                               "] launch order names stage " + std::to_string(k) + " of " +
                               std::to_string(range.kernels.size()),
                           true);
      compiledSeg.subKernels.push_back(range.kernels[k]);
    }
    for (int s = range.first; s <= range.last; ++s) {
      CompilationAuditEntry entry;
      entry.slotIndex = s;
      entry.opName = slots[s].ident.opName;
      entry.wasCompiled = true;
      entry.reason = slots[s].frozenConstantSlot() ? "frozen constant bound as a compiled kernel input"
                                                   : "range [" + std::to_string(range.first) + "-" +
                                                         std::to_string(range.last) + "]";
      compiledSeg.audit.push_back(std::move(entry));
    }
  }
  compiledSeg.audit.insert(compiledSeg.audit.end(), nativeAudit.begin(), nativeAudit.end());
  std::sort(compiledSeg.audit.begin(), compiledSeg.audit.end(),
            [](const CompilationAuditEntry& a, const CompilationAuditEntry& b) { return a.slotIndex < b.slotIndex; });

  // Identify pure shape-metadata slots inside this segment whose outputs are
  // never consumed by any requested output, external compute op, or view op
  // with a ViewOffsetFn (e.g. shape_of/size_at/gather/stack feeding only
  // input[1+] of sealed zero-dispatch reshape view aliases, even across
  // segment boundaries). During CUDA graph capture, these slots are skipped so
  // zero dead kernel nodes are baked.
  {
    const int segStart = seg.def.startSlot;
    const int segEnd = seg.def.endSlot;
    if (!seg.def.allFrozenConstants && segEnd >= segStart && totalOutputSlots > 0 && totalSlots > 0 &&
        requestedOutputSlotIndices != nullptr && numRequestedOutputs > 0 &&
        compiledSeg.audit.size() == static_cast<size_t>(segEnd - segStart + 1)) {
      auto isZeroDispatchInput0OnlyAlias = [&](const NativeSlot& s) -> bool {
        if (s.flags.inPlaceFused) return false;
        const bool resolvedIdentityAlias =
            !s.hasValueDependentShape() && s.isIdentityOp() && !s.hasOpTrait(sd::ops::OP_TRAIT_BACKWARD);
        if (resolvedIdentityAlias) return true;
        if (!s.slotPhase.isViewProducer || !s.shapeCacheValid() || s.shapeCache.cachedOutputShapes.empty() ||
            s.shapeCache.cachedOutputShapes[0] == nullptr) {
          return false;
        }
        auto* opDesc = s.ident.op != nullptr ? s.ident.op->getOpDescriptor() : nullptr;
        if (opDesc != nullptr && opDesc->getViewOffsetFn() != nullptr) return false;
        if (!s.hasValueDependentShape()) return true;
        // Sealed value-dependent view (e.g. reshape(x, stack_of_dims)): matches
        // NativeDynamicShapePlan's valueDepGapSlotFastEligible tick-only contract.
        // During CUDA graph capture, a fixed-extent same-buffer view alias executes
        // as VIEW_TICK (zero kernels, never reads input[1+]). Slices and dynamic/live-host
        // ops are strictly excluded so runtime control tensors remain live.
        if (s.flags.isDynamicShape || s.hasDynamicOutputSize() || s.requiresLiveHostExecution() ||
            s.hasOpTrait(sd::ops::OP_TRAIT_SLICE) || !s.aliasesInput() ||
            s.wiring.numOutputs != 1 || s.wiring.numInputs < 1 ||
            s.wiring.outputSlotIndices == nullptr || s.wiring.inputSourceIndices == nullptr) {
          return false;
        }
        const int outIdx = s.wiring.outputSlotIndices[0];
        const int inSrc = s.wiring.inputSourceIndices[0];
        NDArray* outArr = (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots != nullptr)
                              ? outputSlots[outIdx]
                              : nullptr;
        NDArray* inArr = planSourceArray(inSrc, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
        return outArr != nullptr && inArr != nullptr &&
               outArr->dataBuffer() != nullptr && inArr->dataBuffer() != nullptr &&
               outArr->dataBuffer() == inArr->dataBuffer();
      };
      auto isElidableShapeMetadataOp = [&](const NativeSlot& s) -> bool {
        if (s.flags.inPlaceFused || s.flags.priorOutputInputs > 0 || s.runtimeRandomGenerator != nullptr ||
            s.wiring.numOutputs <= 0 || s.wiring.outputSlotIndices == nullptr) {
          return false;
        }
        const std::string& op = s.ident.opName;
        if (op == "shape_of" || op == "size_at" || op == "rank" || op == "stack" || op == "concat") {
          return true;
        }
        const bool isGather = (op == "gather");
        const bool isSmallIntShapeMath =
            (op == "cast" || op == "add" || op == "subtract" || op == "multiply" ||
             op == "floordiv" || op == "realdiv" || op == "mod" ||
             op == "add_scalar" || op == "subtract_scalar" || op == "multiply_scalar" ||
             op == "floordiv_scalar" || op == "expand_dims" || op == "squeeze" || op == "reshape");
        if (isGather || isSmallIntShapeMath) {
          for (int o = 0; o < s.wiring.numOutputs; ++o) {
            const int outIdx = s.wiring.outputSlotIndices[o];
            DataType dt = DataType::UNKNOWN;
            LongType elemLen = -1;
            if (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots != nullptr && outputSlots[outIdx] != nullptr) {
              dt = outputSlots[outIdx]->dataType();
              elemLen = outputSlots[outIdx]->lengthOf();
            } else if (s.shapeCacheValid() && o < static_cast<int>(s.shapeCache.cachedOutputShapes.size()) &&
                       s.shapeCache.cachedOutputShapes[static_cast<size_t>(o)] != nullptr) {
              const LongType* cachedShape = s.shapeCache.cachedOutputShapes[static_cast<size_t>(o)];
              dt = ArrayOptions::dataType(cachedShape);
              elemLen = shape::length(cachedShape);
            }
            if (dt != DataType::INT32 && dt != DataType::INT64) return false;
            if (isSmallIntShapeMath && (elemLen < 0 || elemLen > 16)) return false;
          }
          return true;
        }
        return false;
      };
      std::vector<uint8_t> outputLive(static_cast<size_t>(totalOutputSlots), 0);
      for (int ri = 0; ri < numRequestedOutputs; ++ri) {
        const int outIdx = requestedOutputSlotIndices[ri];
        if (outIdx >= 0 && outIdx < totalOutputSlots) outputLive[static_cast<size_t>(outIdx)] = 1;
      }
      // Whole-graph backward liveness across all slots (including cross-segment
      // shape_of/size_at -> stack -> reshape chains): non-elidable compute ops
      // mark all inputs live; zero-dispatch input0-only aliases mark only
      // input[0] live when their output is live; elidable shape-metadata ops
      // propagate liveness to their inputs only when an output is live.
      for (int pass = 0; pass < 4; ++pass) {
        bool changed = false;
        for (int slotIndex = totalSlots - 1; slotIndex >= 0; --slotIndex) {
          const NativeSlot& s = slots[slotIndex];
          if (isZeroDispatchInput0OnlyAlias(s)) {
            bool anyOutLive = false;
            if (s.wiring.outputSlotIndices != nullptr) {
              for (int o = 0; o < s.wiring.numOutputs; ++o) {
                const int outIdx = s.wiring.outputSlotIndices[o];
                if (outIdx >= 0 && outIdx < totalOutputSlots && outputLive[static_cast<size_t>(outIdx)]) {
                  anyOutLive = true;
                  break;
                }
              }
            }
            if (anyOutLive && s.wiring.numInputs > 0 && s.wiring.inputSourceIndices != nullptr) {
              const int dataSrc = s.wiring.inputSourceIndices[0];
              if (dataSrc >= 0 && dataSrc < totalOutputSlots && !outputLive[static_cast<size_t>(dataSrc)]) {
                outputLive[static_cast<size_t>(dataSrc)] = 1;
                changed = true;
              }
            }
            continue;
          }
          if (s.frozenConstantSlot()) {
            continue;
          }
          if (isElidableShapeMetadataOp(s)) {
            bool anyOutLive = false;
            for (int o = 0; o < s.wiring.numOutputs; ++o) {
              const int outIdx = s.wiring.outputSlotIndices[o];
              if (outIdx < 0 || outIdx >= totalOutputSlots || outputLive[static_cast<size_t>(outIdx)]) {
                anyOutLive = true;
                break;
              }
            }
            if (!anyOutLive) {
              continue;
            }
          }
          if (s.wiring.inputSourceIndices != nullptr) {
            for (int ii = 0; ii < s.wiring.numInputs; ++ii) {
              const int src = s.wiring.inputSourceIndices[ii];
              if (src >= 0 && src < totalOutputSlots && !outputLive[static_cast<size_t>(src)]) {
                outputLive[static_cast<size_t>(src)] = 1;
                changed = true;
              }
            }
          }
        }
        if (!changed) break;
      }
      std::vector<uint8_t> deadMetadataSlot(static_cast<size_t>(segEnd - segStart + 1), 0);
      for (int slotIndex = segStart; slotIndex <= segEnd; ++slotIndex) {
        const NativeSlot& s = slots[slotIndex];
        if (!isElidableShapeMetadataOp(s)) continue;
        bool anyOutLive = false;
        for (int o = 0; o < s.wiring.numOutputs; ++o) {
          const int outIdx = s.wiring.outputSlotIndices[o];
          if (outIdx < 0 || outIdx >= totalOutputSlots || outputLive[static_cast<size_t>(outIdx)]) {
            anyOutLive = true;
            break;
          }
        }
        if (!anyOutLive) {
          deadMetadataSlot[static_cast<size_t>(slotIndex - segStart)] = 1;
        }
      }
      int elidedSubKernels = 0;
      int elidedFrozenSubKernels = 0;
      for (const auto& sk : compiledSeg.subKernels) {
        if (sk.useDynamicGrid || sk.compactionTotalScratch >= 0 || !sk.runtime.empty() ||
            sk.startSlot_ < segStart || sk.endSlot_ > segEnd || sk.startSlot_ > sk.endSlot_) {
          continue;
        }
        bool allDead = true;
        bool allFrozenValid = true;
        for (int s = sk.startSlot_; s <= sk.endSlot_; ++s) {
          if (!deadMetadataSlot[static_cast<size_t>(s - segStart)]) {
            allDead = false;
          }
          const NativeSlot& sl = slots[s];
          if (!sl.frozenConstantSlot() || sl.hasDynamicOutputSize()) {
            allFrozenValid = false;
          } else if (!sl.deadFrozenIntermediate) {
            for (int o = 0; o < sl.wiring.numOutputs; ++o) {
              const int si = sl.wiring.outputSlotIndices[o];
              if (si < 0 || si >= totalOutputSlots || outputSlots == nullptr || outputSlots[si] == nullptr) {
                allFrozenValid = false;
                break;
              }
              NDArray* outArr = outputSlots[si];
              DataBuffer* db = outArr->dataBuffer();
              if (db == nullptr || db->isClosed() ||
                  (!outArr->isEmpty() && (db->special() == nullptr || !db->isSpecialActual()))) {
                allFrozenValid = false;
                break;
              }
            }
          }
        }
        if (allDead) {
          for (int s = sk.startSlot_; s <= sk.endSlot_; ++s) {
            compiledSeg.audit[static_cast<size_t>(s - segStart)].reason =
                "capture-elided dead shape-metadata slot";
          }
          elidedSubKernels++;
        } else if (allFrozenValid) {
          for (int s = sk.startSlot_; s <= sk.endSlot_; ++s) {
            compiledSeg.audit[static_cast<size_t>(s - segStart)].reason =
                "capture-elided frozen constant slot";
          }
          elidedFrozenSubKernels++;
        }
      }
      if (elidedSubKernels > 0 || elidedFrozenSubKernels > 0) {
        DSP_DIAG(COMPILE,
                 "TritonGraphBackend: segment [%d-%d] marked %d dead-metadata + %d frozen-constant sub-kernel(s) (of %zu) as capture-elided",
                 segStart, segEnd, elidedSubKernels, elidedFrozenSubKernels, compiledSeg.subKernels.size());
      }
    }
  }

  DSP_DIAG(COMPILE, "TritonGraphBackend: segment [%d-%d] produced %d stage kernel(s), %d scratch buffer(s) "
           "and %d native ordered range(s)",
           seg.def.startSlot, seg.def.endSlot, static_cast<int>(compiledSeg.subKernels.size()),
           static_cast<int>(compiledSeg.stageScratch.size()), static_cast<int>(compiledSeg.orderedRanges.size()));

  // -- Step 5: launch workspace, allocated outside runtime execution and
  // capture so the first captured execution allocates nothing. --
#if defined(SD_CUDA)
  if (getDummyDevicePtrForDevice(compileDevice, false) == nullptr) {
    DSP_DIAG(MEMORY, "TritonGraphBackend: failed pre-allocating dummy arg buffer on device %d for segment [%d-%d]",
             compileDevice, seg.def.startSlot, seg.def.endSlot);
  }

  cudaStream_t preallocStream = nullptr;
  bool ownPreallocStream = false;
  // Release unused reserved pool memory first so stream creation can succeed.
  memory::CudaMemoryPool::getInstance().trimPool(compileDevice);
  DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
      "TritonGraphBackend_compile.cu: compileSegment post-trimPool hygiene clear");
  auto streamErr = cudaStreamCreateWithFlags(&preallocStream, cudaStreamNonBlocking);
  if (streamErr != cudaSuccess) {
    // Stream creation needs a small device allocation for control structures,
    // which can fail when the pool reserved nearly all device memory; the
    // workspace is then allocated on the default stream.
    DSP_DIAG(COMPILE, "TritonGraphBackend: pre-allocation stream creation failed for segment [%d-%d]: %s; "
             "using the default stream",
             seg.def.startSlot, seg.def.endSlot, cudaGetErrorString(streamErr));
    DebugHelper::clearExpectedCudaError(streamErr,
        "TritonGraphBackend_compile.cu: compileSegment pre-allocation stream creation failed");
    preallocStream = 0;
  } else {
    ownPreallocStream = true;
  }

  const bool useConsolidatedArgTable = Environment::getInstance().tritonConsolidatedArgTable();

  auto releaseBuffer = [&](void*& pointer, size_t& bytes, int& deviceId, const char* what, int a, int b) {
    if (pointer == nullptr) return;
    auto freeErr = freeDeviceBufferAsync(pointer, preallocStream);
    if (freeErr != cudaSuccess) {
      DSP_DIAG(MEMORY, "TritonGraphBackend: failed freeing pre-allocated %s for [%d-%d]: %s", what, a, b,
               cudaGetErrorString(freeErr));
      DebugHelper::clearExpectedCudaError(freeErr,
          "TritonGraphBackend_compile.cu: compileSegment releaseBuffer freeDeviceBufferAsync failed");
    } else {
      recordModuleFree(deviceId >= 0 ? deviceId : compileDevice, bytes);
    }
    pointer = nullptr;
    bytes = 0;
    deviceId = -1;
  };

  auto cleanupCompiledWorkspace = [&]() {
    auto& memPool = sd::memory::CudaMemoryPool::getInstance();
    if (compiledSeg.consolidatedArgTableDevice != nullptr) {
      const int allocationDevice = compiledSeg.consolidatedArgTableDeviceId >= 0
                                       ? compiledSeg.consolidatedArgTableDeviceId
                                       : compileDevice;
      memPool.free(compiledSeg.consolidatedArgTableDevice, allocationDevice, preallocStream);
      recordModuleFree(allocationDevice, compiledSeg.consolidatedArgTableBytes);
      compiledSeg.consolidatedArgTableDevice = nullptr;
      compiledSeg.consolidatedArgTableBytes = 0;
      compiledSeg.consolidatedArgTableDeviceId = -1;
      compiledSeg.useConsolidatedArgTable = false;
    }
    if (compiledSeg.consolidatedArgTableHostPinned != nullptr) {
      if (!compiledSeg.consolidatedArgTableCaptureOwned) {
        memPool.freePinnedHost(compiledSeg.consolidatedArgTableHostPinned);
      }
      compiledSeg.consolidatedArgTableHostPinned = nullptr;
      compiledSeg.consolidatedArgTableCaptureOwned = false;
    }
    for (auto& scratch : compiledSeg.stageScratch) {
      releaseBuffer(scratch.device, scratch.bytes, scratch.deviceId, "stage scratch", seg.def.startSlot,
                    seg.def.endSlot);
    }
    for (auto& k : compiledSeg.subKernels) {
      if (!useConsolidatedArgTable) {
        releaseBuffer(k.cachedArgTableDevice, k.cachedArgTableBytes, k.cachedArgTableDeviceId, "arg table",
                      k.startSlot_, k.endSlot_);
      }
      releaseBuffer(k.cachedGlobalScratchDevice, k.cachedGlobalScratchBytes, k.cachedGlobalScratchDeviceId,
                    "global scratch", k.startSlot_, k.endSlot_);
      // Per-kernel pinned host tables are independent pool allocations only
      // without consolidation (otherwise interior views of the consolidated
      // buffer released above). Nothing was captured yet, so none is
      // capture-owned unless marked.
      if (!useConsolidatedArgTable && k.cachedArgTableHostPinned != nullptr && !k.cachedArgTableCaptureOwned) {
        memPool.freePinnedHost(k.cachedArgTableHostPinned);
      }
      k.cachedArgTableHostPinned = nullptr;
      k.cachedArgTableHostPinnedBytes = 0;
      k.cachedArgTableCaptureOwned = false;
      k.cachedArgTableDevice = nullptr;
      k.cachedArgTableBytes = 0;
      k.cachedArgTableDeviceId = -1;
      for (auto& member : k.runtime) gpuReleaseRuntimeStateBinding(member.binding, k.gpuModule());
      gpuReleaseRangeShapeTable(k.rangeShapeTable, k.gpuModule());
      // Drop the segment reference; the shared module stays with the LRU.
      k.module.reset();
    }
    if (ownPreallocStream && preallocStream != nullptr) {
      cudaStreamDestroy(preallocStream);
    }
    preallocStream = nullptr;
  };

  auto allocateWorkspace = [&](void*& pointer, size_t bytes, size_t& recordedBytes, int& deviceId,
                               const char* what, int a, int b) -> bool {
    auto allocErr = allocateDeviceBufferAsync(&pointer, bytes, preallocStream);
    if (allocErr != cudaSuccess) {
      DSP_DIAG(MEMORY, "TritonGraphBackend: failed pre-allocating %s (%zu bytes) for [%d-%d]: %s", what, bytes,
               a, b, cudaGetErrorString(allocErr));
      DebugHelper::clearExpectedCudaError(allocErr,
          "TritonGraphBackend_compile.cu: compileSegment allocateWorkspace allocateDeviceBufferAsync failed");
      pointer = nullptr;
      cleanupCompiledWorkspace();
      failSegment(std::string(what) + " allocation failed: " + cudaGetErrorString(allocErr), true);
      return false;
    }
    recordedBytes = bytes;
    deviceId = compileDevice;
    recordModuleAlloc(compileDevice, bytes);
    return true;
  };

  // The stages' exchange scratch: one buffer per KernelScratch, reused by
  // every execution and replay of this entry.
  for (auto& scratch : compiledSeg.stageScratch) {
    const size_t elementBytes = scratch.type == DataType::UNKNOWN ? 0 : DataTypeUtils::sizeOfElement(scratch.type);
    if (scratch.elements < 0 || elementBytes == 0 ||
        static_cast<uint64_t>(std::max<LongType>(scratch.elements, 1)) >
            std::numeric_limits<size_t>::max() / elementBytes) {
      cleanupCompiledWorkspace();
      return failSegment("central stage scratch has an invalid or overflowing byte extent", true);
    }
    const size_t bytes = std::max<size_t>(
        static_cast<size_t>(std::max<LongType>(scratch.elements, 1)) * elementBytes, sizeof(int64_t));
    if (!allocateWorkspace(scratch.device, bytes, scratch.bytes, scratch.deviceId, "stage scratch",
                           seg.def.startSlot, seg.def.endSlot))
      return false;
  }

  for (auto& kernel : compiledSeg.subKernels) {
    for (auto& member : kernel.runtime) {
      const std::string runtimePrepared = gpuPrepareRuntimeStateBinding(member.binding, compileDevice);
      DSP_DIAG(COMPILE, "GPU_RUNTIME_ARTIFACT: engine=triton module=%p scalarOwner=%p segment=%p slot=%d",
               kernel.gpuModule(), static_cast<void*>(member.binding.values), static_cast<void*>(&seg), member.slot);
      if (!runtimePrepared.empty()) {
        cleanupCompiledWorkspace();
        return failSegment("runtime state preallocation failed: " + runtimePrepared, true);
      }
    }
    if (!kernel.rangeShapeTable.members.empty()) {
      const auto membersCopy = kernel.rangeShapeTable.members;
      const auto kernelCopy = kernel.rangeShapeTable.kernel;
      const auto slotsCopy = kernel.rangeShapeTable.memberSlots;
      const std::string tablePrepared =
          gpuPrepareRangeShapeTable(kernel.rangeShapeTable, membersCopy, kernelCopy, slotsCopy, compileDevice);
      if (!tablePrepared.empty()) {
        cleanupCompiledWorkspace();
        return failSegment("range SHAPE_TABLE preallocation failed: " + tablePrepared, true);
      }
    }
    if (kernel.useIndirectArgs && !useConsolidatedArgTable) {
      size_t tableBytes = kernel.argSlotMapping.size() * sizeof(int64_t);
      if (tableBytes == 0) tableBytes = sizeof(int64_t);
      if (!allocateWorkspace(kernel.cachedArgTableDevice, tableBytes, kernel.cachedArgTableBytes,
                             kernel.cachedArgTableDeviceId, "indirect argument table", kernel.startSlot_,
                             kernel.endSlot_))
        return false;
      // The pinned host table is pre-allocated alongside the device one:
      // cudaMallocHost poisons a capturing stream, so it may never happen
      // during capture.
      kernel.cachedArgTableHostPinned =
          static_cast<char*>(sd::memory::CudaMemoryPool::getInstance().allocatePinnedHost(tableBytes));
      if (kernel.cachedArgTableHostPinned == nullptr) {
        DSP_DIAG(MEMORY, "TritonGraphBackend: failed pre-allocating pinned arg table host (%zu bytes) for "
                 "sub-kernel [%d-%d]",
                 tableBytes, kernel.startSlot_, kernel.endSlot_);
        cleanupCompiledWorkspace();
        return failSegment("pinned host argument table allocation failed (bytes=" + std::to_string(tableBytes) +
                               ")",
                           true);
      }
      kernel.cachedArgTableHostPinnedBytes = tableBytes;
    }

    // Triton 3.6 global scratch (per-program scratch memory). Raw
    // cudaMallocAsync/cudaFreeAsync during capture creates MemAlloc/MemFree
    // graph nodes whose addresses go stale on replay.
    if (kernel.globalScratchBytes > 0) {
      const unsigned int numPrograms = std::max(1u, kernel.gridX) * std::max(1u, kernel.gridY) *
                                       std::max(1u, kernel.gridZ);
      const size_t totalScratchBytes = static_cast<size_t>(kernel.globalScratchBytes) * numPrograms;
      if (!allocateWorkspace(kernel.cachedGlobalScratchDevice, totalScratchBytes, kernel.cachedGlobalScratchBytes,
                             kernel.cachedGlobalScratchDeviceId, "global scratch", kernel.startSlot_,
                             kernel.endSlot_))
        return false;
    }
  }

  // Consolidated arg table: one buffer for all indirect-args sub-kernels.
  // Each kernel gets an offset into it, replacing N individual H2D copies
  // with one copy during graph capture (N fewer graph nodes).
  if (useConsolidatedArgTable) {
    size_t totalArgTableBytes = 0;
    compiledSeg.consolidatedArgTableOffsets.resize(compiledSeg.subKernels.size(), 0);
    for (size_t ki = 0; ki < compiledSeg.subKernels.size(); ki++) {
      auto& kernel = compiledSeg.subKernels[ki];
      if (!kernel.useIndirectArgs) continue;
      // Align each sub-kernel's offset to 256 bytes for GPU cache line efficiency.
      const size_t align = 256;
      totalArgTableBytes = (totalArgTableBytes + align - 1) & ~(align - 1);
      compiledSeg.consolidatedArgTableOffsets[ki] = totalArgTableBytes;
      size_t kernelTableBytes = kernel.argSlotMapping.size() * sizeof(int64_t);
      if (kernelTableBytes == 0) kernelTableBytes = sizeof(int64_t);
      totalArgTableBytes += kernelTableBytes;
    }

    if (totalArgTableBytes > 0) {
      auto& memPool = sd::memory::CudaMemoryPool::getInstance();
      int allocationDevice = compileDevice;
      compiledSeg.consolidatedArgTableDevice =
          memPool.allocate(totalArgTableBytes, compileDevice, preallocStream, &allocationDevice);
      if (compiledSeg.consolidatedArgTableDevice == nullptr) {
        DSP_DIAG(MEMORY, "TritonGraphBackend: failed allocating consolidated arg table (%zu bytes) via CUDA memory pool",
                 totalArgTableBytes);
        cleanupCompiledWorkspace();
        return failSegment("consolidated device argument table allocation failed (bytes=" +
                               std::to_string(totalArgTableBytes) + ")",
                           true);
      }
      compiledSeg.consolidatedArgTableBytes = totalArgTableBytes;
      compiledSeg.consolidatedArgTableDeviceId = allocationDevice;
      recordModuleAlloc(allocationDevice, totalArgTableBytes);
      compiledSeg.consolidatedArgTableHostPinned = static_cast<char*>(memPool.allocatePinnedHost(totalArgTableBytes));
      if (compiledSeg.consolidatedArgTableHostPinned == nullptr) {
        DSP_DIAG(MEMORY, "TritonGraphBackend: failed allocating consolidated pinned arg table (%zu bytes) via pool",
                 totalArgTableBytes);
        // allocatePinnedHost returns a pointer, not a cudaError_t, so there is no specific
        // expected error to cite; drain whatever is pending (kind-c) before the fail-closed
        // return below, which is the real handling for this failure.
        DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
            "TritonGraphBackend_compile.cu: compileSegment consolidated pinned host arg table allocation failed");
        cleanupCompiledWorkspace();
        return failSegment("consolidated pinned host argument table allocation failed (bytes=" +
                               std::to_string(totalArgTableBytes) + ")",
                           true);
      }
      compiledSeg.useConsolidatedArgTable = true;

      // Point each sub-kernel's device and pinned host tables at its offset.
      for (size_t ki = 0; ki < compiledSeg.subKernels.size(); ki++) {
        auto& kernel = compiledSeg.subKernels[ki];
        if (!kernel.useIndirectArgs) continue;
        const size_t offset = compiledSeg.consolidatedArgTableOffsets[ki];
        size_t kernelTableBytes = kernel.argSlotMapping.size() * sizeof(int64_t);
        if (kernelTableBytes == 0) kernelTableBytes = sizeof(int64_t);
        kernel.cachedArgTableDevice = static_cast<char*>(compiledSeg.consolidatedArgTableDevice) + offset;
        kernel.cachedArgTableDeviceId = compileDevice;
        kernel.cachedArgTableBytes = kernelTableBytes;
        kernel.cachedArgTableHostPinned = static_cast<char*>(compiledSeg.consolidatedArgTableHostPinned) + offset;
        kernel.cachedArgTableHostPinnedBytes = kernelTableBytes;
      }

      DSP_DIAG(COMPILE, "TritonGraphBackend: consolidated arg table %zu bytes for %d sub-kernels in [%d-%d]",
               totalArgTableBytes, static_cast<int>(compiledSeg.subKernels.size()),
               seg.def.startSlot, seg.def.endSlot);
    }
  }

  // Dirty tracking: classify each sub-kernel's args as static vs dynamic.
  // Must pass slots[] so the classification uses wiring.outputSlotIndices
  // (global output slot indices) rather than the op-slot range -- these
  // numbering spaces diverge in multi-output/wide ops.
  if (Environment::getInstance().tritonArgDirtyTracking()) {
    compiledSeg.classifyDirtyTracking(slots, seg.def.startSlot, seg.def.endSlot);
    DSP_DIAG(COMPILE, "TritonGraphBackend: dirty tracking: %d/%d sub-kernels have static-only args (skip refresh)",
             compiledSeg.countStaticSubKernels(), static_cast<int>(compiledSeg.subKernels.size()));
  }

  cudaEvent_t preallocReadyEvent = nullptr;
  auto preallocEventCreateErr = cudaEventCreateWithFlags(&preallocReadyEvent, cudaEventDisableTiming);
  if (preallocEventCreateErr != cudaSuccess) {
    DSP_DIAG(COMPILE, "TritonGraphBackend: pre-allocation ready event create failed for segment [%d-%d]: %s",
             seg.def.startSlot, seg.def.endSlot, cudaGetErrorString(preallocEventCreateErr));
    DebugHelper::clearExpectedCudaError(preallocEventCreateErr,
        "TritonGraphBackend_compile.cu: compileSegment pre-allocation ready event create failed");
    cleanupCompiledWorkspace();
    return failSegment(std::string("preallocation readiness event creation failed: ") +
                           cudaGetErrorString(preallocEventCreateErr),
                       true);
  }
  auto preallocEventRecordErr = cudaEventRecord(preallocReadyEvent, preallocStream);
  if (preallocEventRecordErr != cudaSuccess) {
    DSP_DIAG(COMPILE, "TritonGraphBackend: pre-allocation ready event record failed for segment [%d-%d]: %s",
             seg.def.startSlot, seg.def.endSlot, cudaGetErrorString(preallocEventRecordErr));
    DebugHelper::clearExpectedCudaError(preallocEventRecordErr,
        "TritonGraphBackend_compile.cu: compileSegment pre-allocation ready event record failed");
    cudaEventDestroy(preallocReadyEvent);
    cleanupCompiledWorkspace();
    return failSegment(std::string("preallocation readiness event recording failed: ") +
                           cudaGetErrorString(preallocEventRecordErr),
                       true);
  }
  compiledSeg.preallocReadyEvent = preallocReadyEvent;
  if (ownPreallocStream && preallocStream != nullptr) {
    auto preallocDestroyErr = cudaStreamDestroy(preallocStream);
    if (preallocDestroyErr != cudaSuccess) {
      DSP_DIAG(COMPILE, "TritonGraphBackend: failed destroying pre-allocation stream for segment [%d-%d]: %s",
               seg.def.startSlot, seg.def.endSlot, cudaGetErrorString(preallocDestroyErr));
      DebugHelper::clearExpectedCudaError(preallocDestroyErr,
          "TritonGraphBackend_compile.cu: compileSegment pre-allocation stream destruction failed");
      cudaEventDestroy(preallocReadyEvent);
      compiledSeg.preallocReadyEvent = nullptr;
      cleanupCompiledWorkspace();
      return failSegment(std::string("preallocation stream destruction failed: ") +
                             cudaGetErrorString(preallocDestroyErr),
                         true);
    }
  }
#else
  // Level Zero: the same workspace in the chip's one context (ADR-0193
  // section 4). Each execution runs to completion before executeSegment
  // returns, so nothing here is ordered against a stream.
  {
    const std::string workspaceFailure = allocateLevelZeroWorkspace(compiledSeg, compileDevice);
    if (!workspaceFailure.empty()) {
      releaseLevelZeroWorkspace(compiledSeg);
      for (auto& kernel : compiledSeg.subKernels) kernel.module.reset();
      return failSegment(workspaceFailure, true);
    }
  }
#endif

  lastCompilationAudit_ = compiledSeg.audit;
  seg.compilationAudit = lastCompilationAudit_;
  const int compiledKernelCount = static_cast<int>(compiledSeg.subKernels.size());

  // Store dtype hash in the segment so lookup sites without outputSlots can
  // reconstruct the exact SegmentCacheKey via CompiledSegment::segInternalDtypeHash.
  compiledSeg.segInternalDtypeHash = cacheDtypeHash;

  bool reusedExistingEntry = false;
  {
    std::lock_guard<std::mutex> lock(cacheMtx_);
    // SINGLE-RESOLUTION INVARIANT (fail-closed): the cache key includes
    // env-derived field graphCapture, which can change mid-process
    // (e.g. BenchmarkConfigApplier). If it flips
    // after an earlier compile of the SAME segment instance + shapeKey, this
    // insert would create a SECOND entry; later lookups constructing a
    // different key combination would resolve an ORPHAN entry whose arg
    // tables are not the tables the captured graph reads. An existing entry
    // for the same instance+shapeKey is authoritative -- reuse it instead.
    for (auto it = cache_.begin(); it != cache_.end(); ++it) {
      if (it->first.segmentInstance != &seg ||
          it->first.shapeKey != seg.def.shapeKeyState.compiledShapeKey) continue;
      if (it->first.deviceId == key.deviceId &&
          it->first.segInternalDtypeHash == key.segInternalDtypeHash) {
        DSP_DIAG(COMPILE,
                 "SINGLE_RESOLUTION: reusing existing cache entry for segment instance %p "
                 "shapeKey=%lld seg[%d-%d] (env fields differed but instance identity wins)",
                 (const void*)&seg, (long long)seg.def.shapeKeyState.compiledShapeKey,
                 seg.def.startSlot, seg.def.endSlot);
        lastCompilationAudit_ = it->second.audit;
        seg.compilationAudit = lastCompilationAudit_;
        totalCacheHits_++;
#if defined(SD_CUDA)
        gpuArtifactCacheReused(it->second.evidence);
#endif
        reusedExistingEntry = true;
        break;
      }
      // Same instance+shapeKey but different device or dtype: distinct kernel,
      // keep both (they are genuinely different compilations).
    }
    if (!reusedExistingEntry) {
      failedCache_.erase(key);
      cache_[key] = std::move(compiledSeg);
#if defined(SD_CUDA)
      std::vector<kernelspec::RowDispatch> emitted;
      for (const auto& range : ranges)
        emitted.insert(emitted.end(), range.members.begin(), range.members.end());
      gpuArtifactCompiled(cache_[key].evidence, kernelspec::kEngineTriton, emitted);
#endif
      // Bump the alias-preflight binding generation only when this insert
      // actually changes the cache's authoritative state.
      noteBindingsChanged();
      // Populate secondary dtype index so lookup sites without outputSlots can
      // find the right dtype hash for this live segment instance.
      dtypeIndex_[DtypeIndexKey{seg.def.startSlot, seg.def.endSlot, shapeKey,
                                compileDevice, &seg}] = cacheDtypeHash;
      // Each sub-kernel's module was already registered with the residency
      // cache (acquireSharedModule / installSharedModule) when it was loaded.
    }
  }

  if (reusedExistingEntry) {
#if defined(SD_CUDA)
    // Drop the duplicate compile without leaking it: its modules were loaded
    // and counted but never registered with the residency LRU, and its
    // workspace was allocated. The owned pre-allocation stream was destroyed
    // above, so the frees are ordered after its recorded work on the default
    // stream (no host wait).
    if (ownPreallocStream) {
      preallocStream = nullptr;
      ownPreallocStream = false;
    }
    if (compiledSeg.preallocReadyEvent != nullptr) {
      auto readyEvent = reinterpret_cast<cudaEvent_t>(compiledSeg.preallocReadyEvent);
      auto waitErr = cudaStreamWaitEvent(preallocStream, readyEvent, 0);
      cudaEventDestroy(readyEvent);
      compiledSeg.preallocReadyEvent = nullptr;
      if (waitErr != cudaSuccess) {
        DebugHelper::clearExpectedCudaError(waitErr,
            "TritonGraphBackend_compile.cu: compileSegment dropped-duplicate-compile free ordering wait failed");
        THROW_EXCEPTION((std::string("TritonGraphBackend: ordering the dropped duplicate compile's frees after "
                                     "its pre-allocation failed for segment [") +
                         std::to_string(seg.def.startSlot) + "-" + std::to_string(seg.def.endSlot) +
                         "]: " + cudaGetErrorString(waitErr))
                            .c_str());
      }
    }
    cleanupCompiledWorkspace();
#else
    // Drop the duplicate compile without leaking it: its workspace was
    // allocated and its modules were loaded but never registered.
    releaseLevelZeroWorkspace(compiledSeg);
    for (auto& kernel : compiledSeg.subKernels) kernel.module.reset();
#endif
    return true;
  }

  seg.def.shapeKeyState.markCompiled(shapeKey);
  DSP_DIAG(COMPILE, "TritonGraphBackend: compiled segment [%d-%d] (%d sub-kernels, shape key %lld, deviceId=%d, "
           "dtypeHash=0x%llx, dispatchFp=0x%llx, graphCapture=%d)",
           seg.def.startSlot, seg.def.endSlot, compiledKernelCount, shapeKey, compileDevice,
           (unsigned long long)cacheDtypeHash, (unsigned long long)key.dispatchFingerprint,
           cacheGraphCapture ? 1 : 0);
  return true;
}

bool TritonGraphBackend::compileSegment(const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
                                        NDArray** externalInputs, int numExternalInputs,
                                        NDArray** outputSlots, int totalOutputSlots,
                                        LongType shapeKey, int totalSlots,
                                        int* requestedOutputSlotIndices, int numRequestedOutputs) {
  return compileSegmentRanges(request, seg, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                              shapeKey, totalSlots, requestedOutputSlotIndices, numRequestedOutputs);
}

// No plan request (a direct compile outside plan lowering, e.g. KernelPrimitiveLaneProbe): the
// same compile on a request that carries the slot table alone, so a keyed external operand is
// described from the live arrays that caller holds host-current.
bool TritonGraphBackend::compileSegment(GraphSegment& seg, NativeSlot* slots,
                                        NDArray** externalInputs, int numExternalInputs,
                                        NDArray** outputSlots, int totalOutputSlots,
                                        LongType shapeKey,
                                        int totalSlots,
                                        int* requestedOutputSlotIndices,
                                        int numRequestedOutputs) {
  GraphBackendRequest request{};
  request.totalSlots = totalSlots;
  request.requestedOutputSlotIndices = requestedOutputSlotIndices;
  request.numRequestedOutputs = numRequestedOutputs;
  return compileSegmentRanges(request, seg, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                              shapeKey, totalSlots, requestedOutputSlotIndices, numRequestedOutputs);
}

}  // namespace graph
}  // namespace sd

#endif // HAVE_TRITON
