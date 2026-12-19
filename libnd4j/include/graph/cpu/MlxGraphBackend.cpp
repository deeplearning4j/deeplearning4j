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

#include <config.h>

#if HAVE_MLX

#include <graph/cpu/MlxGraphBackend.h>
#include <graph/cpu/MlxKernelExprLane.h>
#include <graph/cpu/MlxKernelRegion.h>
#include <graph/cpu/MlxNumerics.h>
#include <array/ArrayOptions.h>
#include <array/DataTypeUtils.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/GraphBackendCostModel.h>
#include <graph/RandomGeneratorDeviceState.h>
#include <graph/kernelspec/AttentionContract.h>
#include <graph/kernelspec/DeviceClassFacts.h>
#include <graph/kernelspec/IndexMovement.h>
#include <graph/dispatch/ArtifactCacheWitness.h>
#include <graph/dispatch/IndexReadSlot.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/EmissionEvidence.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/VendorDeviceApis.h>
#include <graph/kernelspec/WrittenInputPublishOrder.h>
#include <ops/declarable/DeclarableOp.h>
#include <execution/LaunchContext.h>
#include <helpers/logger.h>
#include <system/Environment.h>
#include <system/common.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <mutex>
#include <optional>

// MLX C++ API
#include <mlx/mlx.h>

namespace mx = mlx::core;

namespace sd {
namespace graph {

// This lane runs on three actual backends, never literally "Metal" on
// Linux: Apple keeps mx::Device::gpu (Metal); a Linux SD_CUDA build picks up
// MLX's CUDA backend (mx::Device::gpu, a different implementation of the
// same enumerator); a Linux CPU-chip build uses mx::Device::cpu (MLX's
// no_gpu backend). Diagnostics and self-test messages must say which one is
// actually active instead of hardcoding "Metal" (SD_CUDA is defined for
// every TU in the CUDA artifact by cmake/CudaConfiguration.cmake:1475's
// add_compile_definitions(SD_CUDA=true); of graph/cpu/*.cpp only the Mlx*.cpp
// sources are in that artifact, and only when HAVE_MLX -- MainBuildFlow.cmake's
// CUDA_FOREIGN_BACKEND_SOURCES drops the rest).
static const char* mlxBackendLabel() {
  if (mlxregion::processDeviceIsHost()) return "CPU";
#if defined(__APPLE__)
  return "Metal";
#else
  return "CUDA";
#endif
}

namespace {

// Central admission reads these actual enumerated SDK device profiles.
// The selected CPU/no_gpu, CUDA or Metal backend kind is not interchangeable;
// ordinal placement is carried explicitly through graph construction.
kernelspec::DeviceProfile buildMlxDeviceProfile(const mx::Device& device) {
  kernelspec::DeviceProfile profile;
  profile.engine = kernelspec::kEngineMlx;
  profile.ordinal = device.index;
  profile.deviceId = std::string("mlx:") + (device.type == mx::Device::cpu ? "CPU" : mlxBackendLabel()) +
                     ":" + std::to_string(device.index);
  // The device's capability facts are its backend kind's
  // (kernelspec::applyMlxDeviceFacts, DeviceClassFacts.h), the function the
  // canonical MLX samples apply too: every MLX backend holds int8 / uint8
  // arrays and the lane emits no packed int8 dot; Metal has no f64 and flushes
  // subnormals; MLX's CUDA backend runs on the same device CUDA itself does.
#if defined(__APPLE__)
  const kernelspec::MlxBackendKind acceleratorKind = kernelspec::MlxBackendKind::METAL;
  const char* acceleratorName = "Apple Silicon (Metal)";
#else
  const kernelspec::MlxBackendKind acceleratorKind = kernelspec::MlxBackendKind::CUDA;
  const char* acceleratorName = "MLX (CUDA backend)";
#endif
  const bool cpuBackend = device.type == mx::Device::cpu;
  kernelspec::applyMlxDeviceFacts(profile, cpuBackend ? kernelspec::MlxBackendKind::CPU : acceleratorKind);
  profile.acceleratorName = cpuBackend ? "MLX (CPU backend)" : acceleratorName;
  // "mlx.core" names this process's own linked MLX C++ API (mlx/ops.h), the
  // same library every other primitive in this file calls directly -- never
  // a probed SDK revision the way OpenVINO's opset is (openVinoAvailableApis).
  // Revision 1 identifies mx::sort/mx::argsort/mx::take_along_axis/mx::flip's
  // current signatures (Track B, ORDER/1 TRANSLATE route, mlxOrderApiMappings
  // below); bump it only alongside a real signature/behavior change. The list
  // is the one SDK-free source the canonical MLX sample reads too
  // (mlxDeviceApis, VendorDeviceApis.h).
  profile.apis = kernelspec::mlxDeviceApis();
  return profile;
}

const bool kMlxDeviceProfileRegistered = [] {
  bool registered = false;
  try {
    const auto type = mlxregion::processDeviceIsHost() ? mx::Device::cpu : mx::Device::gpu;
    const int count = mx::device_count(type);
    for (int ordinal = 0; ordinal < count; ++ordinal) {
      const mx::Device device(type, ordinal);
      if (mx::is_available(device))
        registered |= kernelspec::registerDeviceProfile(kernelspec::kEngineMlx, buildMlxDeviceProfile(device));
    }
  } catch (const std::exception& e) {
    DSP_DIAG(BACKEND, "MLX device enumeration failed: %s", e.what());
  }
  return registered;
}();

}  // namespace

// mx::default_device() is a process-global, non-thread-local mutable
// singleton that starts at GPU ordinal 0 whenever a GPU backend is compiled
// in (mlx/device.cpp:11-14: `Device{gpu::is_available() ? Device::gpu :
// Device::cpu}`, index defaulting to 0 per mlx/device.h:23) -- it is never
// updated to track which device libnd4j's LaunchContext actually bound for
// the current array. Calling mx::set_default_device() from here would also
// race across threads driving different devices, since it mutates that same
// global. mx::default_stream(Device), by contrast, is thread-local-safe
// (mlx/stream.cpp:16-25,106-109) and is resolved fresh for this call instead.
//
// This is where a slot's stream, and with it the slot's device class, is decided: the class is
// mlxregion::processDeviceIsHost(), the one device authority the lane's tables (MlxKernelExprLane.cpp) are built from
// too. The lane reads MLX's default device nowhere else: the ordinal mlxStreamForCurrentDevice starts from is
// mlxregion::processDeviceOrdinal(), the ordinal of the device whose class that is. The profile the slot is admitted
// against is built from the stream chosen here (mlxEmissionCandidatesForPlacement:
// buildMlxDeviceProfile(primaryStream.device)), so a slot's profile class, its stream's class and the class its tables
// were built for are one fact. emitMlxKernelExprSlot rejects a slot whose profile and stream disagree rather than
// emit it.
static void configureAppleUnifiedMlxCacheOnce() {
#if defined(__APPLE__)
  static std::once_flag once;
  std::call_once(once, []() {
    if (!mx::metal::is_available()) return;
    // MLX defaults its Metal buffer cache limit to 1.5x recommendedMaxWorkingSetSize.
    // On Apple Silicon unified memory (APU), ND4J host weight buffers and MLX Metal
    // scratch share one physical RAM pool; leaving MLX's cache unbounded lets freed
    // Metal buffers hoard tens of GB and starve host/JVM allocations.
    size_t targetBytes = 0;
    const char* envMb = std::getenv("SD_MLX_CACHE_LIMIT_MB");
    if (envMb != nullptr && envMb[0] != '\0') {
      char* end = nullptr;
      const long long mb = std::strtoll(envMb, &end, 10);
      if (end != envMb && mb >= 0) {
        targetBytes = static_cast<size_t>(mb) * 1024ULL * 1024ULL;
      }
    }
    const size_t memLimit = mx::get_memory_limit();
    if (envMb == nullptr || envMb[0] == '\0') {
      constexpr size_t kMaxDefaultCacheBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
      const size_t quarterLimit = memLimit / 4;
      targetBytes = quarterLimit > 0 ? std::min(quarterLimit, kMaxDefaultCacheBytes) : kMaxDefaultCacheBytes;
    }
    const size_t prevCacheLimit = mx::set_cache_limit(targetBytes);
    DSP_DIAG(MEMORY,
             "MLX_APPLE_APU_CACHE_LIMIT: unified=1 limitMB=%zu prevLimitMB=%zu memLimitMB=%zu",
             targetBytes / (1024 * 1024), prevCacheLimit / (1024 * 1024), memLimit / (1024 * 1024));
  });
#endif
}

static mx::Stream mlxStreamForDevice(int ordinal) {
  configureAppleUnifiedMlxCacheOnce();
  // Read the SDK's selected backend kind; never mutate its global defaults.
  // no_gpu CPU, Linux CUDA and Apple Metal are separate actual devices.
  const mx::Device device(mlxregion::processDeviceIsHost() ? mx::Device::cpu : mx::Device::gpu, ordinal);
#if defined(SD_CUDA)
  if (device.type != mx::Device::gpu)
    THROW_EXCEPTION("MLX CUDA artifact requires an enabled MLX GPU device, not CPU offload");
#endif
  if (ordinal < 0 || ordinal >= mx::device_count(device.type) || !mx::is_available(device))
    THROW_EXCEPTION("MLX requested device is unavailable");
  // MLX reads MLX_ENABLE_TF32 once, at its first float32 GEMM, and defaults it ON. Every stream an MLX graph is
  // evaluated on is decided here, so the numerics are applied before any evaluation can read them (MlxNumerics.cpp).
  const mx::Stream stream = mx::default_stream(device);
  mlxnumerics::ensureConfigured(stream);
  return stream;
}

// The MLX device one slot placement emits a segment's ops on: the device the
// plan placed it on (Metal, MLX's CUDA backend, or an MLX "no_gpu" CPU build),
// resolved through the registered device profiles exactly as central admission
// resolves it (findDeviceProfile: an auto-placed slot, targetDeviceId -1, is
// the current device, never ordinal -1). A segment is never moved to another
// device because of a type this one lacks: a device with no f64 (Metal) has
// DOUBLE legalized by this engine's lowering (TypeLegalization::
// FP64_SOFT_EXACT, ADR-0184, MlxKernelExprLane.cpp) -- computed exactly from
// integer operations on its binary64 bit pattern, viewed as and from float64 at
// the region boundary -- so the segment is admitted, built and run on this one
// device.
struct MlxEmissionCandidates {
  mx::Stream primaryStream;
  kernelspec::DeviceProfile primaryDevice;

  explicit MlxEmissionCandidates(mx::Stream primary) : primaryStream(primary) {}
};

static MlxEmissionCandidates mlxEmissionCandidatesForPlacement(int targetDeviceId) {
  kernelspec::DeviceProfile placementProfile;
  const std::string why = kernelspec::findDeviceProfile(kernelspec::kEngineMlx, targetDeviceId, placementProfile);
  if (!why.empty()) THROW_EXCEPTION(("MLX slot placement has no device: " + why).c_str());
  MlxEmissionCandidates candidates(mlxStreamForDevice(placementProfile.ordinal));
  candidates.primaryDevice = buildMlxDeviceProfile(candidates.primaryStream.device);
  return candidates;
}

static mx::Stream mlxStreamForCurrentDevice() {
  int ordinal = mlxregion::processDeviceOrdinal();
#if defined(SD_CUDA) && !defined(__APPLE__)
  if (auto* ctx = sd::LaunchContext::defaultContext()) ordinal = ctx->getDeviceID();
#endif
  return mlxStreamForDevice(ordinal);
}

MlxGraphBackend::MlxGraphBackend() = default;
MlxGraphBackend::~MlxGraphBackend() = default;

MlxGraphBackend& MlxGraphBackend::getInstance() {
  static MlxGraphBackend* instance = nullptr;
  static std::once_flag initFlag;
  std::call_once(initFlag, []() {
    instance = new MlxGraphBackend();
  });
  return *instance;
}

bool MlxGraphBackend::isAvailable() const {
  // Resolution may race across plan-compilation threads. Do not publish the
  // checked flag before the availability verdict itself has been computed.
  static std::mutex availabilityMutex;
  std::lock_guard<std::mutex> lock(availabilityMutex);
  if (availabilityChecked_) return available_;
  availabilityChecked_ = true;

  try {
    mx::Stream stream = mlxStreamForCurrentDevice();

    // Trivial MLX op + eval to verify the real backend (Metal/CUDA/CPU)
    // actually computes, bound to libnd4j's current device on CUDA builds.
    auto a = mx::array({1.0f, 2.0f, 3.0f});
    auto b = mx::array({4.0f, 5.0f, 6.0f});
    auto c = mx::add(a, b, stream);
    mx::eval(c);

    // Verify result
    auto* data = c.data<float>();
    if (data[0] != 5.0f || data[1] != 7.0f || data[2] != 9.0f) {
      DSP_DIAG(BACKEND, "MlxGraphBackend: %s compute verification failed", mlxBackendLabel());
      available_ = false;
      return false;
    }

    DSP_DIAG(BACKEND, "MlxGraphBackend: %s compute verified OK", mlxBackendLabel());
    available_ = true;
  } catch (const mlxnumerics::NumericsError&) {
    // A numerics violation is a process configuration error the caller has to see, not an unavailable device.
    availabilityChecked_ = false;
    throw;
  } catch (...) {
    safeSetErrorContext(1, "MlxGraphBackend: backend availability verification failed");
    DSP_DIAG(BACKEND, "MlxGraphBackend: %s not available (exception during verification)",
             mlxBackendLabel());
    available_ = false;
  }

  return available_;
}

bool MlxGraphBackend::isResolvable(
    const GraphBackendRequest& request) const {
  if (!request.runtimeCompilationAllowed) return false;
  // GEM_METAL is the explicit "Apple GPU" pin: MLX is the only KernelSpec
  // lane that actually produces Metal programs (kEngineMlx), so it resolves
  // GEM_METAL exactly like GEM_MLX (ModeContract.h case 12). There is no
  // separate ICB-replay producer to route it to (see ADR-0141's
  // lane-retirement entry and ADR-0139 §8/§12 Open Question 2).
  return request.executionMode == GraphExecutionMode::GEM_MLX ||
         request.executionMode == GraphExecutionMode::GEM_METAL ||
         request.executionMode == GraphExecutionMode::GEM_AUTO ||
         request.executionMode == GraphExecutionMode::GEM_PORTABLE_REPLAY;
}

int MlxGraphBackend::resolutionPriority(
    const GraphBackendRequest& request) const {
  if (request.executionMode == GraphExecutionMode::GEM_MLX ||
      request.executionMode == GraphExecutionMode::GEM_METAL)
    return 1000;
  // GEM_AUTO / GEM_PORTABLE_REPLAY chip-affinity default (triageInc20.md
  // "2(b)", ADR-0142 stage 2a). MLX is a first-class graph backend engineered
  // for Apple Silicon's unified memory + Metal; keep its historical
  // top-of-AUTO-stack affinity there, still below the explicit GEM_MLX pin
  // above. On every other host (x86 AVX2/AVX-512/AMX, non-Apple ARM
  // NEON/SVE) the compiled-in MLX CPU wrapper is a portable language binding
  // over borrowed CPU math libraries, not a chip-native implementation, so it
  // must not outrank the chip-native CPU backends (OpenVINO 600, oneDNN 500,
  // ACL 400, CPU-MLIR 100) merely because it happened to link. Keep it below
  // CPU-MLIR's AUTO floor so it only wins a segment when every ISA-aware CPU
  // backend honestly declines that segment.
  return GraphBackendCostModel::hostIsAppleSiliconChip() ? 700 : 50;
}

GraphBackendPlanningPolicy MlxGraphBackend::planningPolicy(
    const GraphBackendRequest& request) const {
  auto policy = GraphBackend::planningPolicy(request);
  policy.artifactKind = GraphBackendArtifactKind::DIRECT_COMPILED;
  // compileSegment lowers the admitted range as one dispatch range
  // (planDispatchRange) and fails the segment on a decline, like
  // MlirCpuGraphBackend / NvrtcGraphBackend / PtxGraphBackend: partition under
  // explicit MLX/Metal pins and on Apple Silicon where MLX leads AUTO/PORTABLE_REPLAY
  // (priority 700). On non-Apple x86/ARM hosts MLX is a priority-50 last-resort
  // fallback below OpenVINO (600), Triton CPU (550), and OneDNN Graph (500), so
  // under AUTO/PORTABLE_REPLAY it matches OpenVinoGraphBackend and OneDnnGraphBackend
  // instead of forcing capability-partitioning across every AUTO plan.
  policy.requiresCapabilityPartitioning =
      request.executionMode == GraphExecutionMode::GEM_MLX ||
      request.executionMode == GraphExecutionMode::GEM_METAL ||
      GraphBackendCostModel::hostIsAppleSiliconChip();
  return policy;
}

// Segment/slot admission is no longer this backend's own: kernelLaneEngine()
// names mlx's registered KernelLane tables, so GraphBackend.h's defaults for
// canFuseSegment / canResolveSegment / segmentRejection / slotRejection
// answer centrally (laneSegmentRejection / laneSlotRejection,
// kernelspec/impl/RowDispatch.h) from this engine's device profile
// (buildMlxDeviceProfile above, registered under kEngineMlx) and
// dispatchSlot's own per-row admission -- never this file's own per-category
// reimplementation. Every one of them answers from the slot's registered
// device profile as it is (GraphBackend::slotDeviceProfile's default): the
// device's hardware facts are stated truthfully, and what it lacks (Metal's
// f64) is legalized by this engine's lowering, never promised by a profile
// override or routed to another device.
const char* MlxGraphBackend::kernelLaneEngine() const { return kernelspec::kEngineMlx; }

bool MlxGraphBackend::compileSegment(GraphSegment& seg, NativeSlot* slots,
                                      NDArray** externalInputs, int numExternalInputs,
                                      NDArray** outputSlots, int totalOutputSlots,
                                      LongType shapeKey,
                                      int totalSlots,
                                      int* requestedOutputSlotIndices,
                                      int numRequestedOutputs) {
  int startSlot = seg.def.startSlot;
  int endSlot = seg.def.endSlot;

  if (seg.compiledGraphBackendArtifactOwner == this &&
      seg.compiledGraphBackendArtifactShapeKey == shapeKey &&
      seg.compiledGraphBackendArtifact) {
    auto existing = std::static_pointer_cast<CompiledSegment>(seg.compiledGraphBackendArtifact);
    std::lock_guard<std::mutex> executionLock(*existing->executionMtx);
    if (existing->valid) {
      lastCompilationAudit_.set(existing->compilationAudit);
      kernelspec::witnessUnmeasurableSegmentLookup(kernelspec::kEngineMlx, &seg, startSlot, endSlot, shapeKey, true);
      if (!existing->cacheEvidencePublished) {
        existing->cacheEvidencePublished = true;
        for (const auto& dispatch : existing->dispatches)
          kernelspec::recordCentralLaneEvidence(kernelspec::kEngineMlx, dispatch,
                                                kernelspec::CentralLaneEvidenceStage::CACHE_REUSED,
                                                existing->artifactIdentity);
      }
      return true;
    }
  }

  // ADR-0194 phase-4 witness (ArtifactCacheWitness.h, mlx): the segment's own artifact missed.
  kernelspec::witnessUnmeasurableSegmentLookup(kernelspec::kEngineMlx, &seg, startSlot, endSlot, shapeKey, false);

  // Once placement has admitted this segment, failure is an error, never a
  // request to try another lane/native. Retain the concrete reason in BOTH
  // audit surfaces so a failed build cannot expose a previous segment's audit.
  auto fail = [&](const std::string& reason) -> bool {
    std::vector<CompilationAuditEntry> audit;
    for (int si = startSlot; si <= endSlot; ++si) {
      CompilationAuditEntry entry;
      entry.slotIndex = si;
      entry.opName = slots[si].ident.opName;
      entry.reason = reason;
      audit.push_back(entry);
    }
    seg.compilationAudit = audit;
    lastCompilationAudit_.set(std::move(audit));
    const std::string message = "MLX segment [" + std::to_string(startSlot) + "-" +
                                std::to_string(endSlot) + "] concrete lowering failed: " + reason;
    THROW_EXCEPTION(message.c_str());
    return false;
  };

  // One explicit MLX stream is used for admission, graph construction and
  // every primitive; no process-global default-device mutation is involved.
  MlxEmissionCandidates candidates = mlxEmissionCandidatesForPlacement(slots[startSlot].targetDeviceId);

  // Analyzes and trial-builds the segment on one (stream, device) candidate;
  // empty return means `outGraph` is the valid trial graph, non-empty is why
  // this candidate declined. MLX infers result dtypes and shapes lazily, so
  // this verifies every admitted emitter and output contract without
  // evaluating tensor math.
  auto tryCandidate = [&](const mx::Stream& candidateStream, const kernelspec::DeviceProfile& candidateDevice,
                          MlxIRBuilder::MlxGraph& outGraph,
                          std::vector<kernelspec::RowDispatch>& outDispatches) -> std::string {
    auto analysis = MlxIRBuilder::analyzeSegment(slots, startSlot, endSlot, totalSlots,
                                                  externalInputs, numExternalInputs,
                                                  outputSlots, totalOutputSlots, candidateStream, candidateDevice);
    if (!analysis.canCompile) return analysis.failureReason;
    try {
      outDispatches.clear();
      outGraph = irBuilder_.buildGraph(slots, startSlot, endSlot, totalSlots,
                                       externalInputs, numExternalInputs,
                                       outputSlots, totalOutputSlots, candidateStream, candidateDevice,
                                       nullptr, &outDispatches);
    } catch (const std::exception& e) {
      return e.what();
    }
    if (!outGraph.valid) return "the graph builder returned no valid graph";
    return "";
  };

  const mx::Stream mlxStream = candidates.primaryStream;
  const kernelspec::DeviceProfile device = candidates.primaryDevice;
  MlxIRBuilder::MlxGraph trialGraph;
  std::vector<kernelspec::RowDispatch> trialDispatches;
  const std::string failure = tryCandidate(mlxStream, device, trialGraph, trialDispatches);
  if (!failure.empty()) return fail(failure);

  for (int si = startSlot; si <= endSlot; si++) {
    for (int o = 0; o < slots[si].wiring.numOutputs; o++) {
      const int outIdx = slots[si].wiring.outputSlotIndices[o];
      NDArray* output = (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots) ? outputSlots[outIdx] : nullptr;
      // An output the plan elided (ADR-0141) is its payload-less placeholder and has no MLX result by design
      // (MlxIRBuilder never publishes it); every other output must have one.
      if (slots[si].wiring.optionalOutputMask != nullptr && slots[si].wiring.optionalOutputMask[o] != 0 &&
          output != nullptr && output->isEmpty() && trialGraph.outputArrays.find(outIdx) == trialGraph.outputArrays.end())
        continue;
      auto it = trialGraph.outputArrays.find(outIdx);
      if (it == trialGraph.outputArrays.end()) {
        return fail("slot " + std::to_string(si) + " (op '" + slots[si].ident.opName + "') output " +
                    std::to_string(outIdx) + " has no MLX result");
      }
      std::string reason;
      if (!MlxIRBuilder::matchesOutputContract(it->second, output, &reason)) {
        return fail("slot " + std::to_string(si) + " (op '" + slots[si].ident.opName + "') output " +
                    std::to_string(outIdx) + ": " + reason);
      }
    }
  }

  auto compiled = std::make_shared<CompiledSegment>();
  compiled->shapeKey = shapeKey;
  compiled->valid = true;
  compiled->totalSlots = totalSlots;
  compiled->deviceId = device.deviceId;
  compiled->retainedInputs.immutableSources = MlxIRBuilder::immutableExternalSources(slots, startSlot, endSlot);
  // The validated trial graph is this artifact's program: its generated slots are the members its evidence names.
  compiled->dispatches = std::move(trialDispatches);
  // Process-unique by its counter (MlirCpuGraphBackend's "mlir-cpu-jit:N"); no extent-shaped value names it.
  static std::atomic<uint64_t> nextArtifact{1};
  compiled->artifactIdentity = std::string("mlx/") + device.deviceId + "/" + std::to_string(startSlot) + "-" +
                               std::to_string(endSlot) + "/" + std::to_string(nextArtifact.fetch_add(1));

  // Reconstruct arg ordering via shared buildArgMappings() (GraphBackendCommon.h)
  compiled->argMappings = buildArgMappings(
      slots, startSlot, endSlot,
      externalInputs, numExternalInputs,
      outputSlots, totalOutputSlots, totalSlots,
      MlxIRBuilder::computeExternallyVisibleOutputs);

  // Every slot passed admission and the trial build, so the whole segment is compiled.
  for (int i = startSlot; i <= endSlot; i++) {
    CompilationAuditEntry entry;
    entry.slotIndex = i;
    entry.opName = slots[i].ident.opName;
    const auto supplied = trialGraph.suppliedSlots.find(i);
    if (supplied != trialGraph.suppliedSlots.end()) {
      entry.isNativeHandled = true;
      entry.reason = "native slot region inside the MLX island (SUPPLY): " + supplied->second;
    } else {
      entry.wasCompiled = true;
    }
    compiled->compilationAudit.push_back(entry);
  }

  lastCompilationAudit_.set(compiled->compilationAudit);

  DSP_DIAG(COMPILE, "MlxGraphBackend: compiled segment [%d-%d] with %d buffer args (%d ops fused)",
            startSlot, endSlot, static_cast<int>(compiled->argMappings.size()),
            endSlot - startSlot + 1);

  compiledArtifacts_.publish(compiled);
  seg.compilationAudit = compiled->compilationAudit;
  seg.setCompiledGraphBackendArtifact(this, shapeKey, compiled);
  seg.def.shapeKeyState.markCompiled(shapeKey);
  for (const auto& dispatch : compiled->dispatches)
    kernelspec::recordCentralLaneEvidence(kernelspec::kEngineMlx, dispatch, kernelspec::CentralLaneEvidenceStage::COMPILED,
                                          compiled->artifactIdentity);
  return true;
}

Status MlxGraphBackend::executeSegment(GraphSegment& seg, NativeSlot* slots,
                                        NDArray** externalInputs, int numExternalInputs,
                                        NDArray** outputSlots, int totalOutputSlots,
                                        void* stream) {
  int startSlot = seg.def.startSlot;
  int endSlot = seg.def.endSlot;

  if (seg.compiledGraphBackendArtifactOwner != this || !seg.compiledGraphBackendArtifact) {
    DSP_DIAG(EXECUTE, "MlxGraphBackend::executeSegment [%d-%d]: no owned compiled artifact",
             startSlot, endSlot);
    return Status::BAD_GRAPH;
  }
  auto compiled = std::static_pointer_cast<CompiledSegment>(seg.compiledGraphBackendArtifact);
  std::lock_guard<std::mutex> executionLock(*compiled->executionMtx);
  if (!compiled->valid ||
      compiled->shapeKey != seg.def.shapeKeyState.compiledShapeKey ||
      seg.compiledGraphBackendArtifactShapeKey != compiled->shapeKey) {
    DSP_DIAG(EXECUTE, "MlxGraphBackend::executeSegment [%d-%d]: stale compiled artifact",
             startSlot, endSlot);
    return Status::BAD_GRAPH;
  }

  auto fail = [&](const std::string& reason, Status status = Status::KERNEL_FAILURE) {
    const std::string message =
        reason + " [MLX segment " + std::to_string(startSlot) + "-" +
        std::to_string(endSlot) + ", status=" + statusName(status) + " (" +
        std::to_string(static_cast<int>(status)) + ")]";
    safeSetErrorContext(static_cast<int>(status), message.c_str());
    return status;
  };

  // ADR-0145 host-staged index/bound checks (gather/scatter checkIndices
  // whose index is EXTERNAL_INPUT/FROZEN_CONSTANT; DEVICE_PRODUCED declined
  // at admission) run once, centrally, for every backend on every call
  // (checkExternalInputRuntimeGuardsForReplay,
  // NativeDynamicShapePlan_segments.cpp, ahead of every GRAPH_BACKEND
  // executeSegment on both first run and replay -- MLX has no
  // capture/replay lane that could skip that point). No per-backend copy
  // here.

  DSP_DIAG(EXECUTE, "MlxGraphBackend::executeSegment [%d-%d]: executing MLX graph", startSlot, endSlot);

  // Build from the current inputs: an MLX array copies its source buffer when
  // constructed, so a graph built at compile time would replay compile-time data.
  // Inputs are snapshotted before any output is written, so in-place outputs
  // cannot feed back into later results. A plan constant's snapshot is the
  // exception: it cannot change, so the artifact keeps it (retainedInputs)
  // and this execution reuses it instead of copying the weight again.
  try {
    MlxEmissionCandidates candidates = mlxEmissionCandidatesForPlacement(slots[startSlot].targetDeviceId);
    const mx::Stream mlxStream = candidates.primaryStream;
    const kernelspec::DeviceProfile device = candidates.primaryDevice;
    if (device.deviceId != compiled->deviceId) return fail("MLX compiled artifact belongs to another device");
    auto graph = irBuilder_.buildGraph(slots, startSlot, endSlot, compiled->totalSlots,
                                       externalInputs, numExternalInputs,
                                       outputSlots, totalOutputSlots, mlxStream, device,
                                       &compiled->retainedInputs);
    if (!graph.valid) return fail("MLX graph rebuild from the current inputs failed");

    // Every result lands in its caller array in the lane's one landing order (kernelspec::wholeSpacePublishOrder,
    // ADR-0141): by the program position of the slot that last wrote it (kernelspec::rangeLastWriters, the one
    // written-input contract), so on every buffer two results share -- a view slot's output (its source's own buffer)
    // and a later slot's in-place write of that source, or a written input and its slot's own output on it -- the
    // later writer lands later, as sequential execution leaves the buffer. Within one slot the lane's registered
    // LaneTableTraits::writtenInputsBeforeOutputs lands the inputs it wrote in place (MlxGraph::writtenInputs,
    // kernelspec::LaneInputWrite; each whole tensor in the input's own array, the write native performs on that
    // buffer) before its outputs, so gated_delta_rule's stateOut on its own stateIn lands last. Every destination is
    // resolved before the first lands, so a missing one lands nothing.
    std::vector<int> publishedOutputs;
    for (int s = startSlot; s <= endSlot; ++s) {
      for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
        const int outIdx = slots[s].wiring.outputSlotIndices[o];
        if (graph.outputArrays.find(outIdx) == graph.outputArrays.end()) continue;
        if (outIdx < 0 || outIdx >= totalOutputSlots || !outputSlots || !outputSlots[outIdx]) {
          return fail("framework output slot " + std::to_string(outIdx) + " is absent");
        }
        publishedOutputs.push_back(outIdx);
      }
    }
    if (publishedOutputs.size() != graph.outputArrays.size())
      return fail("MLX graph produced an output no range slot owns");
    std::vector<int> writtenSources;
    writtenSources.reserve(graph.writtenInputs.size());
    for (const auto& written : graph.writtenInputs) writtenSources.push_back(written.first);
    std::sort(writtenSources.begin(), writtenSources.end());
    std::vector<NDArray*> writtenTargets;
    writtenTargets.reserve(writtenSources.size());
    for (const int source : writtenSources) {
      const int index = source < 0 ? -(source + 1) : source;
      NDArray** surface = source < 0 ? externalInputs : outputSlots;
      const int extent = source < 0 ? numExternalInputs : totalOutputSlots;
      if (index < 0 || index >= extent || !surface || !surface[index]) {
        return fail("written input source " + std::to_string(source) + " is absent");
      }
      writtenTargets.push_back(surface[index]);
    }
    const std::unordered_map<int, int> writers = kernelspec::rangeLastWriters(
        slots, startSlot, endSlot, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
    std::vector<int> outputWriters;
    outputWriters.reserve(publishedOutputs.size());
    for (const int outIdx : publishedOutputs) outputWriters.push_back(kernelspec::lastWriterOf(writers, outIdx, "output"));
    std::vector<int> writtenWriters;
    writtenWriters.reserve(writtenSources.size());
    for (const int source : writtenSources)
      writtenWriters.push_back(kernelspec::lastWriterOf(writers, source, "written input"));
    for (const kernelspec::PublishedResult& result :
         kernelspec::wholeSpacePublishOrder(kernelspec::kEngineMlx, outputWriters, writtenWriters)) {
      if (result.kind == kernelspec::PublishedResultKind::OUTPUT) {
        const int outIdx = publishedOutputs[result.ordinal];
        MlxIRBuilder::mlxArrayToNDArray(graph.outputArrays.at(outIdx), outputSlots[outIdx], mlxStream);
      } else {
        MlxIRBuilder::mlxArrayToNDArray(graph.writtenInputs.at(writtenSources[result.ordinal]),
                                        writtenTargets[result.ordinal], mlxStream);
      }
    }
    // Every draw has run (copyback evaluated the graph): publish each staged
    // generator to its live plan generator through the shared
    // kernelspec::RuntimeStateStaging::commit() (RuntimeStateStaging.h), the
    // same commit-after-success policy the other lowering lanes use. A
    // failed execution leaves the live generators untouched.
    graph.staging.commit();
  } catch (const std::exception& e) {
    DSP_DIAG(EXECUTE, "MlxGraphBackend: execution failed for segment [%d-%d]: %s",
              startSlot, endSlot, e.what());
    return fail(std::string("MLX graph build/evaluation/copyback threw: ") + e.what());
  }

  // The whole segment evaluated and copied back: the first success is EXECUTED, a later run of the same artifact is
  // CACHE_REUSED (MlirCpuGraphBackend's rule), each published once.
  if (!compiled->executionEvidencePublished) {
    compiled->executionEvidencePublished = true;
    for (const auto& dispatch : compiled->dispatches)
      kernelspec::recordCentralLaneEvidence(kernelspec::kEngineMlx, dispatch,
                                            kernelspec::CentralLaneEvidenceStage::EXECUTED, compiled->artifactIdentity);
  } else if (!compiled->cacheEvidencePublished) {
    compiled->cacheEvidencePublished = true;
    for (const auto& dispatch : compiled->dispatches)
      kernelspec::recordCentralLaneEvidence(kernelspec::kEngineMlx, dispatch,
                                            kernelspec::CentralLaneEvidenceStage::CACHE_REUSED,
                                            compiled->artifactIdentity);
  }
  return Status::OK;
}

void MlxGraphBackend::invalidateCache() { compiledArtifacts_.invalidateAll(); }

std::vector<CompilationAuditEntry> MlxGraphBackend::getLastCompilationAudit() const {
  return lastCompilationAudit_.get();
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLX
