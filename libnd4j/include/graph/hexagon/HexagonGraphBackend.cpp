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

#ifdef HAVE_HEXAGON_MLIR

#include <graph/hexagon/HexagonGraphBackend.h>
#include <graph/hexagon/HexagonIRBuilder.h>
#include <graph/hexagon/HexagonReplayHandle.h>
#include <graph/hexagon/HexagonRuntimeManager.h>
#include <graph/FusedKernelAbi.h>
#include <graph/GraphAnalysisUtils.h>
#include <graph/GraphReplayHandle.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/dispatch/ArtifactCacheWitness.h>
#include <graph/dispatch/ArtifactIdentitySlot.h>
#include <graph/dispatch/RuntimeStateStaging.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/dispatch/LaneSegmentAdmission.h>
#include <graph/kernelspec/EmissionEvidence.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/dispatch/SegmentEmissionIdentity.h>
#include <graph/cpu/CpuKernelExprMetadata.h>
#include <graph/hexagon/HexagonLaneTables.h>
#include <array/DataTypeUtils.h>
#include <system/common.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <atomic>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace sd {
namespace graph {
namespace {

std::string artifactPathForSegment(const std::string& artifactDirectory,
                                   int startSlot, int endSlot,
                                   LongType shapeKey) {
  std::ostringstream name;
  if (!artifactDirectory.empty()) {
    name << artifactDirectory;
    const char last = artifactDirectory.back();
    if (last != '/' && last != '\\') name << '/';
  }
  name << "hexagon_" << startSlot << '_' << endSlot << '_' << kernelspec::shapeKeyHex(shapeKey) << ".bin";
  return name.str();
}

bool readBinaryArtifact(const std::string& path, std::vector<uint8_t>* bytes) {
  if (bytes == nullptr || path.empty()) return false;
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input.is_open()) return false;
  const std::streamoff size = input.tellg();
  if (size <= 0) return false;
  input.seekg(0, std::ios::beg);
  bytes->resize(static_cast<size_t>(size));
  input.read(reinterpret_cast<char*>(bytes->data()), size);
  return input.gcount() == size;
}

// The kernel's typed RUNTIME_STATE inputs: every member's operands, member then operand order.
size_t runtimeInputCount(const std::vector<kernelspec::RowDispatch>& members) {
  size_t count = 0;
  for (const kernelspec::RowDispatch& member : members) count += member.runtimeState.size();
  return count;
}

// One execution's RUNTIME_STATE inputs, staged through the shared kernelspec::RuntimeStateStaging policy
// (RuntimeStateStaging.h) from each member slot's LIVE IArgs and generator, in the module's runtime-input
// order -- the staging MlirCpuGraphBackend::executeSegment performs for the same CpuIRBuilder module ABI.
// commit() publishes the staged generator copies only after the execution succeeded; a failed execution
// discards them with this object and leaves every live generator untouched.
struct HexagonRuntimeInputs {
  kernelspec::RuntimeStateStaging staging;
  std::vector<std::vector<uint8_t>> bytes;
  std::vector<NDArray*> arrays;
  HexagonRuntimeInputs() = default;
  HexagonRuntimeInputs(const HexagonRuntimeInputs&) = delete;
  HexagonRuntimeInputs& operator=(const HexagonRuntimeInputs&) = delete;
  ~HexagonRuntimeInputs() {
    for (NDArray* array : arrays) delete array;
  }

  std::string stage(const std::vector<kernelspec::RowDispatch>& members, int startSlot, NativeSlot* slots) {
    if (members.empty()) return "";
    if (slots == nullptr) return "the kernel reads RUNTIME_STATE operands and the execution supplies no slots";
    bytes.reserve(runtimeInputCount(members));
    arrays.reserve(runtimeInputCount(members));
    for (size_t m = 0; m < members.size(); ++m) {
      const kernelspec::RowDispatch& member = members[m];
      if (member.runtimeState.empty()) continue;
      const int slotIndex = startSlot + static_cast<int>(m);
      const NativeSlot& slot = slots[slotIndex];
      if (kernelspec::runtimeStateMemberNeedsGenerator(member) && slot.runtimeRandomGenerator == nullptr)
        return "slot " + std::to_string(slotIndex) + ": central GENERATOR input has no live plan generator";
      std::vector<std::vector<uint8_t>> operandBytes =
          staging.bind(member, slot.runtimeRandomGenerator, slot.args.runtimeIArgs(), slot.args.runtimeTArgs());
      for (size_t state = 0; state < member.runtimeState.size(); ++state) {
        const kernelspec::SlotOperand& operand = member.runtimeState[state];
        const size_t expected =
            static_cast<size_t>(operand.elements()) * static_cast<size_t>(DataTypeUtils::sizeOfElement(operand.type));
        if (operandBytes.at(state).size() != expected)
          return "slot " + std::to_string(slotIndex) + ": runtime-state operand " + std::to_string(state) +
                 " holds " + std::to_string(operandBytes[state].size()) + " bytes; its typed input takes " +
                 std::to_string(expected);
        bytes.push_back(std::move(operandBytes[state]));
        std::vector<LongType> shape = operand.shape;
        arrays.push_back(new NDArray(bytes.back().data(), 'c', shape, operand.type));
      }
    }
    return "";
  }
};

// What the one Hexagon NPU this backend runs on measurably provides: HexagonRuntimeManager device
// 0, the only device ensureNpuContext initializes. Empty when `profile` is set; otherwise why the
// device cannot be described.
std::string measureHexagonDevice(void* npuContext, kernelspec::DeviceProfile* profile) {
  auto& runtime = HexagonRuntimeManager::getInstance();
  HexagonRuntimeManager::DspArchitecture dsp;
  const std::string unknown = runtime.queryDspArchitecture(&dsp);
  if (!unknown.empty()) return unknown;
  const std::string arch = "v" + std::to_string(dsp.archVersion);

  // Every arch-conditional capability (fp16, bf16, fp8) derives from
  // kernelspec::hexagonArchCapability(dsp.archVersion) -- the ONE arch -> fact table in
  // kernelspec/impl/DeviceProfile.cpp -- rather than keeping a local copy of the version
  // thresholds. A null lookup means this architecture is outside the canonical set: the device
  // stays undescribed (no synthesis) rather than guessing capabilities for it.
  const kernelspec::HexagonArchCapability* capability = kernelspec::hexagonArchCapability(dsp.archVersion);
  if (capability == nullptr) {
    const int nearest = kernelspec::nearestCanonicalHexagonArch(dsp.archVersion);
    std::string message = "hexagon:" + arch + " has no canonical capability entry in "
        "kernelspec::hexagonArchCapability";
    if (nearest > 0) message += " (nearest canonical arch below it: v" + std::to_string(nearest) + ")";
    return message;
  }

  kernelspec::DeviceProfile device;
  device.engine = kernelspec::kEngineHexagon;
  device.ordinal = 0;
  device.deviceId = "hexagon:" + arch;
  device.acceleratorName =
      "Qualcomm Hexagon " + arch + " compute DSP (HVX" + std::string(dsp.hmx ? " + HMX)" : ")");
  // fp16: IEEE half HVX arithmetic from V68 (V6_vadd_hf_hf, V6_vmpy_hf_hf) -- read from the entry,
  // not a local ">= 68" threshold.
  device.fp16 = capability->fp16;
  // bf16: HVX bfloat16 arithmetic from V73 (V6_vadd_sf_bf, V6_vmpy_sf_bf, V6_vcvt_bf_sf) -- same
  // bf16Of() the entry's canonicalProfiles() export uses.
  device.bf16 = capability->bf16Of(dsp.archVersion);
  // fp8: HVX fp8 arithmetic and conversion from V79 (V6_vadd_hf_f8, V6_vmpy_hf_f8, V6_vcvt_f8_hf) --
  // same fp8Of() the entry's canonicalProfiles() export uses, not a local ">= 79" literal.
  device.fp8 = capability->fp8Of(dsp.archVersion);
  // fp64 / int64 / int8 / storage16 / atomics hold for every architecture
  // kHexagonArchCapabilities lists (only the arch-conditional members above vary), exactly as
  // canonicalProfiles() sets them for the matching "hexagon:v<arch>" export profile:
  //   fp64: scalar double add / subtract from V66 (F2_dfadd, F2_dfsub) and the double multiply
  //         partial products from V67 (F2_dfmpyfix, F2_dfmpyll / lh / hh); HVX has no f64 lane.
  //   int64: scalar 64-bit register-pair arithmetic from V5 (A2_addp, M2_dpmpyss_s0).
  //   int8 / storage16: HVX byte and halfword lanes from V60 (V6_vmpybus, V6_vaddh).
  //   atomics: locked load / store on 32- and 64-bit words (L2_loadw_locked / S2_storew_locked,
  //            L4_loadd_locked / S4_stored_locked).
  device.fp64 = true;
  device.int64 = true;
  device.int8 = true;
  device.storage16 = true;
  // HVX byte lanes load / store 8-bit (V6_vmpybus operands). The lane emits no
  // packed byte dot (V6_vrmpybus) today, so none is claimed.
  device.storage8 = true;
  device.int8Dot = false;
  // No HVX intrinsic is a cross-thread collective: there is no subgroup.
  device.subgroups = false;
  device.atomics = true;
  device.atomicTypes = {DataType::INT32, DataType::UINT32, DataType::INT64, DataType::UINT64};
  // HMX operand types are not in any public Qualcomm intrinsic table available to this build, so
  // the profile claims no matrix unit (dsp.hmx only names the accelerator).
  // One fused kernel's working set lives in TCM: the runtime's TCM capacity, or TCM_CAPACITY
  // when the runtime reports none (0). A stage's scratch is the module's own memref storage, not
  // a separate local memory, so sharedMemoryBytes stays 0 (not applicable).
  const size_t tcm = runtime.getTcmCapacity(npuContext);
  device.fusedWorkingSetBytes = static_cast<LongType>(tcm > 0 ? tcm : HexagonGraphBackend::TCM_CAPACITY);
  *profile = device;
  return "";
}

// Empty iff the measured device provides everything `canonical` claims; otherwise the first claim
// it does not meet, with both values. The capability/matrix-unit/atomics/working-set comparison
// itself is DeviceProfile::unmetClaim (kernelspec/DeviceProfile.h) -- moved there so Level Zero's
// own canonical-vs-measured check can share it instead of a second hand-written copy. Hexagon
// additionally requires every canonical profile to declare a bound (TCM is never unbounded on this
// device), which is stricter than unmetClaim's generic "0 means unbounded, skip the check" rule, so
// that one Hexagon-specific invariant stays local here rather than narrowing the shared method for
// every lane.
std::string unmetCanonicalClaim(const kernelspec::DeviceProfile& canonical,
                                const kernelspec::DeviceProfile& measured) {
  if (canonical.fusedWorkingSetBytes <= 0)
    return "the profile names no fused working-set bound; Hexagon TCM is bounded";
  return canonical.unmetClaim(measured);
}

// The profile this lane admits with: the export profile of the device's architecture
// (kernelspec::artifactExportProfiles' entry whose deviceId is "hexagon:v<arch>"), the same profile
// a host export admits with, so the device's artifact identities equal the export's by
// construction. The measured device must meet every claim of that profile. Empty when `profile`
// is set (ordinal 0); otherwise why the device has no profile.
std::string hexagonDeviceProfile(void* npuContext, kernelspec::DeviceProfile* profile) {
  kernelspec::DeviceProfile measured;
  const std::string unmeasured = measureHexagonDevice(npuContext, &measured);
  if (!unmeasured.empty()) return unmeasured;
  for (const kernelspec::DeviceProfile& exported : kernelspec::artifactExportProfiles(kernelspec::kEngineHexagon)) {
    if (exported.deviceId != measured.deviceId) continue;
    const std::string unmet = unmetCanonicalClaim(exported, measured);
    if (!unmet.empty()) return measured.deviceId + " does not meet its canonical profile: " + unmet;
    *profile = exported;
    return "";
  }
  return "no canonical " + std::string(kernelspec::kEngineHexagon) + " profile is defined for " + measured.deviceId +
         "; artifacts and admission are defined only for canonical profiles";
}

// The lane's artifact ABI (kernelspec/ArtifactIdentity.h): `<artifact>.meta` must record these
// values with the rest of the admitted range's identity. The exporter (HexagonAot.java,
// tools/mobile/hexagon-aot.py) writes the same values. v3: the identity records the members'
// loweringContract; a v2 record (no lowering contract) is never imported.
constexpr const char* kHexagonAotCacheAbi = "sdx-hexagon-aot-v3";
constexpr const char* kHexagonAotAdapterAbi = "2";

}  // namespace

// ── Singleton ────────────────────────────────────────────────────────────────

// Construction is device enumeration: the lane's tables, then device 0's context and profile.
HexagonGraphBackend::HexagonGraphBackend() {
  const std::string tables = ensureHexagonLaneTables();
  if (!tables.empty()) {
    DSP_DIAG(BACKEND, "HexagonGraphBackend: %s; the %s lane admits nothing", tables.c_str(),
             kernelspec::kEngineHexagon);
  }
  ensureNpuContext();
}

HexagonGraphBackend::~HexagonGraphBackend() {
  invalidateCache();

  // Release NPU context
  if (npuContext_ != nullptr) {
    HexagonRuntimeManager::getInstance().releaseDevice(npuContext_);
    npuContext_ = nullptr;
  }
}

HexagonGraphBackend& HexagonGraphBackend::getInstance() {
  // Published only after the constructor returns: a constructor that throws (ensureNpuContext reaching a
  // registerDeviceProfile rejection) leaves it null and the next call constructs again. std::call_once's retry after a
  // throw is not relied on (libstdc++ PR 66146). The fast path is one acquire load; the lock is held across the
  // construction.
  static std::atomic<HexagonGraphBackend*> instance{nullptr};
  HexagonGraphBackend* current = instance.load(std::memory_order_acquire);
  if (current != nullptr) return *current;
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  current = instance.load(std::memory_order_relaxed);
  if (current == nullptr) {
    current = new HexagonGraphBackend();
    instance.store(current, std::memory_order_release);
  }
  return *current;
}

// ── NPU Context ─────────────────────────────────────────────────────────────

bool HexagonGraphBackend::ensureNpuContext() {
  if (npuContext_ != nullptr) return true;

  auto& runtime = HexagonRuntimeManager::getInstance();
  if (!runtime.isAvailable()) return false;

  void* context = runtime.initDevice(0);
  if (context == nullptr) {
    DSP_DIAG(BACKEND, "HexagonGraphBackend: failed to initialize NPU device 0");
    return false;
  }

  kernelspec::DeviceProfile profile;
  const std::string undescribed = hexagonDeviceProfile(context, &profile);
  if (!undescribed.empty()) {
    DSP_DIAG(BACKEND, "HexagonGraphBackend: NPU device 0 has no device profile (%s); released",
             undescribed.c_str());
    runtime.releaseDevice(context);
    return false;
  }
  try {
    kernelspec::registerDeviceProfile(kernelspec::kEngineHexagon, profile);
  } catch (...) {
    // A device-profile override that cannot hold on the NPU: the context is released before the rejection leaves, so
    // the next attempt (a later construction or availability check) initializes the device again without leaking one.
    runtime.releaseDevice(context);
    throw;
  }
  npuContext_ = context;

  DSP_DIAG(BACKEND, "HexagonGraphBackend: NPU context initialized: %p, profile %s (%lld B TCM)",
           npuContext_, profile.deviceId.c_str(), static_cast<long long>(profile.fusedWorkingSetBytes));
  return true;
}

// ── Availability ─────────────────────────────────────────────────────────────

bool HexagonGraphBackend::isAvailable() const {
  auto& runtime = HexagonRuntimeManager::getInstance();
  return runtime.isAvailable() && runtime.getDeviceCount() > 0;
}

bool HexagonGraphBackend::isResolvable(
    const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_HEXAGON ||
         request.executionMode == GraphExecutionMode::GEM_AUTO;
}

int HexagonGraphBackend::resolutionPriority(
    const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_HEXAGON ? 1000 : 300;
}

// ── Lane ─────────────────────────────────────────────────────────────────────

// The GraphBackend defaults answer slot and segment admission from the tables registered under
// this engine (ensureHexagonLaneTables) on the profile of the slot's device (ensureNpuContext).
const char* HexagonGraphBackend::kernelLaneEngine() const { return kernelspec::kEngineHexagon; }

GraphBackendPlanningPolicy HexagonGraphBackend::planningPolicy(
    const GraphBackendRequest& request) const {
  auto policy = GraphBackend::planningPolicy(request);
  // compileSegment produces the segment's executable as a ready
  // HexagonReplayHandle on seg.exec.replayHandle (the TpuGraphBackend
  // artifact contract); the plan seals the segment on it and executeSegment
  // routes steady state through playback.
  policy.artifactKind = GraphBackendArtifactKind::BACKEND_REPLAY_HANDLE;
  // The recording bakes the admitted range's layouts and storage relations
  // (FusedKernelBinding), so a shape-keyed capture is only valid for the
  // shape key it was recorded under; the live binding check runs before
  // every replay.
  policy.requiresShapePrePass = true;
  policy.requiresSuccessfulShapePrePass = true;
  // The kernel comes from the hexagon-mlir runtime (or a vendor AOT import);
  // an explicit GEM_HEXAGON request owns complete lowering, like GEM_TPU.
  policy.requiresCompleteLowering =
      request.executionMode == GraphExecutionMode::GEM_HEXAGON;
  // compileSegment records the admitted range as one planDispatchRange kernel
  // and fails the segment on a decline, so the plan must split at every
  // boundary the lane's own range admission rejects (as for CPU-MLIR / NVRTC /
  // PTX).
  policy.requiresCapabilityPartitioning = true;
  return policy;
}

// ── Compilation ─────────────────────────────────────────────────────────────

bool HexagonGraphBackend::compileSegment(GraphSegment& seg, NativeSlot* slots,
                                          NDArray** externalInputs,
                                          int numExternalInputs,
                                          NDArray** outputSlots,
                                          int totalOutputSlots,
                                          LongType shapeKey,
                                          int totalSlots,
                                          int* requestedOutputSlotIndices,
                                          int numRequestedOutputs) {
  return compileSegment(
      GraphBackendRequest{GraphExecutionMode::GEM_AUTO}, seg, slots,
      externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
      shapeKey, totalSlots, requestedOutputSlotIndices, numRequestedOutputs);
}

bool HexagonGraphBackend::compileSegment(
    const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
    int totalOutputSlots, LongType shapeKey, int totalSlots,
    int* requestedOutputSlotIndices, int numRequestedOutputs) {
  const int start = seg.def.startSlot;
  const int end = seg.def.endSlot;
  std::lock_guard<std::mutex> lock(cacheMtx_);
  lastCompilationAudit_.clear();
  if (slots == nullptr || start < 0 || end < start || (totalSlots > 0 && totalSlots <= end)) return false;
  const int readableTotal = totalSlots > 0 ? totalSlots : request.totalSlots > 0 ? request.totalSlots : end + 1;
  const int* requested = requestedOutputSlotIndices != nullptr
      ? requestedOutputSlotIndices : request.requestedOutputSlotIndices;
  const int requestedCount = requestedOutputSlotIndices != nullptr
      ? numRequestedOutputs : request.numRequestedOutputs;

  // The central range admission: the same call, with the same arguments, the planner's
  // canResolveSegment made when it formed this segment, so compiling and admitting are one
  // decision. An imported artifact passes it too: importing is never an admission bypass.
  if (!ensureNpuContext()) return false;
  const LaneSegmentAdmission admission = laneSegmentAdmission(*this, request, slots, start, end, request.totalSlots);
  if (!admission.admitted()) {
    DSP_DIAG(COMPILE, "HexagonGraphBackend::compileSegment: [%d, %d] admission: %s",
             start, end, admission.rejection.c_str());
    return false;
  }
  // The admitted range's device profile: the module is built for it and an artifact's identity
  // names it.
  const kernelspec::DeviceProfile& device = admission.device;
  // What the module bakes beyond the shape key: every member's arguments and
  // operand layouts, segment-internal intermediates included -- the one
  // definition the Triton lanes key on too (kernelspec/SegmentEmissionIdentity.h).
  const size_t segDtypeHash = static_cast<size_t>(kernelspec::segmentEmissionIdentity(
      slots, start, end, externalInputs, numExternalInputs, outputSlots, totalOutputSlots));
  SegmentCacheKey key(start, end, shapeKey, segDtypeHash, request.runtimeCompilationAllowed,
                      request.runtimeArtifactDirectory);

  // The kernel's arguments and the binding it bakes (graph/FusedKernelAbi.h): the module ABI
  // boundary the exporter and this binding share.
  const auto visible = cpuKernelExternallyVisibleOutputs(slots, start, end, readableTotal,
      externalInputs, numExternalInputs, outputSlots, totalOutputSlots, requested, requestedCount);
  std::vector<ArgMapping> argMappings = buildArgMappings(
      slots, start, end, externalInputs, numExternalInputs, outputSlots,
      totalOutputSlots, readableTotal,
      [&visible](NativeSlot*, int, int, int, NDArray**, int, NDArray**, int) { return visible; });
  FusedKernelBinding binding;
  std::string reason;
  if (!captureFusedKernelBinding(argMappings, externalInputs, numExternalInputs,
                                 outputSlots, totalOutputSlots, &binding, &reason)) {
    DSP_DIAG(COMPILE, "HexagonGraphBackend::compileSegment: [%d, %d] %s",
             start, end, reason.c_str());
    return false;
  }
  // The runtime/export ABI is identical: every buffer the admitted range program addresses must
  // be one of the kernel's mapped arguments.
  const kernelspec::DispatchRangePlan rangePlan = kernelspec::planDispatchRange(admission.members, admission.published);
  if (!rangePlan.ok()) {
    DSP_DIAG(COMPILE, "HexagonGraphBackend::compileSegment: [%d, %d] range plan: %s",
             start, end, rangePlan.rejection.c_str());
    return false;
  }
  // The module runs every member's loads and stores as one program over the host memrefs the
  // fused-kernel ABI binds; the binding's aliasing record is only an artifact key, so the central
  // check refuses a range whose stored output shares storage with another output or with an
  // argument the program still reads (the check Triton, Vulkan and CPU-MLIR apply).
  const std::string hazard = rangeStorageHazard(rangePlan, externalInputs, numExternalInputs, outputSlots,
                                                totalOutputSlots, hostStorageOrigin(), &admission.members);
  if (!hazard.empty()) {
    DSP_DIAG(COMPILE, "HexagonGraphBackend::compileSegment: [%d, %d] storage hazard: %s",
             start, end, hazard.c_str());
    return false;
  }
  for (const auto* operands : {&rangePlan.kernel.inputs, &rangePlan.kernel.outputs}) {
    for (const auto& operand : *operands) {
      // A RUNTIME_STATE operand is one of the module's typed runtime inputs (staged every execution,
      // HexagonRuntimeInputs), never a mapped plan array.
      if (operand.role == kernelspec::OperandRole::RUNTIME_STATE) continue;
      const bool mapped = std::any_of(argMappings.begin(), argMappings.end(), [&](const ArgMapping& mapping) {
        return static_cast<LongType>(mapping.sourceIndex) == operand.id;
      });
      if (!mapped) {
        DSP_DIAG(COMPILE, "HexagonGraphBackend::compileSegment: [%d, %d] operand %lld of the admitted "
                 "range is not a mapped kernel argument", start, end, static_cast<long long>(operand.id));
        return false;
      }
    }
  }

  // Check positive cache: the kernel compiled for this binding
  auto found = cache_.find(key);
  if (found != cache_.end()) {
    for (const CompiledKernel& variant : found->second) {
      if (variant.kernelHandle != nullptr &&
          sameFusedKernelArguments(variant.argMappings, argMappings) &&
          sameFusedKernelBinding(variant.binding, binding)) {
        if (kernelspec::artifactCacheWitnessEnabled())
          kernelspec::witnessHexagonSegmentLookup(shapeKey, segDtypeHash, key.dispatchFingerprint,
                                                  request.runtimeCompilationAllowed, request.runtimeArtifactDirectory,
                                                  argMappings, binding,
                                                  kernelspec::artifactLookupProgram(start, end, &admission.members),
                                                  true, nullptr);
        lastCompilationAudit_ = variant.audit;
        // A cache-hit reuse re-attaches the capture window to THIS segment:
        // the ready recording serves whichever segment compiled the same
        // central range program for this shape key.
        std::string captureReason;
        if (!captureSegmentReplay(request, seg, variant, shapeKey, &captureReason)) {
          DSP_DIAG(COMPILE, "HexagonGraphBackend::compileSegment: [%d, %d] %s",
                   start, end, captureReason.c_str());
          return false;
        }
        return true;
      }
    }
  }
  // ADR-0194 phase-4 witness (ArtifactCacheWitness.h, hexagon): no entry for the key, or none binds these arguments.
  if (kernelspec::artifactCacheWitnessEnabled())
    kernelspec::witnessHexagonSegmentLookup(shapeKey, segDtypeHash, key.dispatchFingerprint,
                                            request.runtimeCompilationAllowed, request.runtimeArtifactDirectory,
                                            argMappings, binding,
                                            kernelspec::artifactLookupProgram(start, end, &admission.members), false,
                                            found != cache_.end() ? "no_variant_for_binding" : nullptr);

  auto failCompile = [&](const std::string& why, bool deterministic = false) {
    DSP_DIAG(COMPILE, "HexagonGraphBackend::compileSegment: [%d, %d] %s",
             start, end, why.c_str());
    if (deterministic) failedCache_[key].push_back(FailedKernel{argMappings, binding, why});
    return false;
  };

  auto& runtime = HexagonRuntimeManager::getInstance();
  void* kernelHandle = nullptr;
  bool loadedFromAot = false;
  // ADR-0194 R4 (ruling 0156b929 (B)): what an imported AOT kernel bakes, from its identity
  // record's kBakedExtentsRecordField (absent: every()). The kernel's binding checks project
  // through it.
  BakedExtentDeclaration aotBaked;

  // Production/mobile sessions import deterministic vendor AOT kernels before
  // considering runtime compilation. The artifact name is part of the public
  // SDX bundle contract and includes segment range plus the canonical shape key.
  // The artifact is the module for the binding it was exported with, so a cache
  // domain imports it once; another live binding needs its own compiled module.
  //
  // A present artifact is imported only when its identity record names exactly the range this
  // device just admitted: same profile key, [start, end], member rows and shape key. Any
  // difference, an unreadable artifact, or a load failure fails closed with both sides in the
  // reason; a present artifact never falls through to compiling something else.
  const bool domainHasKernel = found != cache_.end() && !found->second.empty();
  const std::string artifactPath = artifactPathForSegment(
      request.runtimeArtifactDirectory, start, end, shapeKey);
  const bool artifactPresent = !domainHasKernel && !request.runtimeArtifactDirectory.empty() &&
      std::ifstream(artifactPath, std::ios::binary).is_open();
  if (artifactPresent) {
    std::vector<uint8_t> aotKernel;
    if (!readBinaryArtifact(artifactPath, &aotKernel))
      return failCompile("AOT artifact " + artifactPath + " is present but unreadable or empty");
    kernelspec::ArtifactRecord admitted;
    kernelspec::ArtifactRecord recorded;
    std::string identityFailure = kernelspec::admittedArtifactIdentity(
        {kHexagonAotCacheAbi, kHexagonAotAdapterAbi}, admission, start, end, shapeKey, &admitted);
    if (identityFailure.empty())
      identityFailure = kernelspec::readArtifactRecord(kernelspec::artifactRecordPath(artifactPath), &recorded);
    if (identityFailure.empty())
      identityFailure = kernelspec::artifactIdentityMismatch(admitted, recorded, aotKernel.size());
    if (identityFailure.empty())
      identityFailure = recordedBakedExtents(recorded, argMappings.size(), &aotBaked);
    if (!identityFailure.empty())
      return failCompile("AOT artifact " + artifactPath + " is not the admitted range: " + identityFailure);
    kernelHandle = runtime.loadKernel(npuContext_, aotKernel.data(), aotKernel.size());
    if (kernelHandle == nullptr)
      return failCompile("AOT artifact " + artifactPath + " matches the admitted range but the device "
                         "rejected it at load");
    loadedFromAot = true;
    DSP_DIAG(COMPILE, "HexagonGraphBackend::compileSegment: [%d, %d] loaded AOT kernel %s",
             start, end, artifactPath.c_str());
  }

  if (kernelHandle == nullptr && !request.runtimeCompilationAllowed) {
    return failCompile(domainHasKernel
        ? std::string("strict AOT: the live argument binding differs from the vendor AOT kernel's")
        : "strict AOT artifact absent: " + artifactPath);
  }

  if (kernelHandle == nullptr) {
    // Only a lowering failure is memoized, for its exact binding. Check it
    // after artifact loading: a subsequently published AOT kernel must still
    // be importable even if an earlier JIT attempt failed.
    const auto failed = failedCache_.find(key);
    if (failed != failedCache_.end()) {
      for (const FailedKernel& variant : failed->second) {
        if (sameFusedKernelArguments(variant.argMappings, argMappings) && sameFusedKernelBinding(variant.binding, binding)) {
          DSP_DIAG(COMPILE, "HexagonGraphBackend::compileSegment: [%d, %d] cached lowering failure: %s",
                   start, end, variant.reason.c_str());
          return false;
        }
      }
    }
    // Development path: the device toolchain compiles the CPU-MLIR module, built for the
    // profile of the device the segment was admitted on.
    const std::vector<uint8_t> bytecode = HexagonIRBuilder::buildModule(
        device, slots, start, end, readableTotal, externalInputs, numExternalInputs,
        outputSlots, totalOutputSlots, &reason, requested, requestedCount);
    if (bytecode.empty()) return failCompile("CPU-MLIR module unavailable: " + reason, true);
    kernelHandle = runtime.compileKernel(npuContext_, bytecode.data(), bytecode.size());
    if (kernelHandle == nullptr) return failCompile("hexagon-mlir kernel compilation failed");
  }

  // Build compilation audit: the one module covers every slot
  std::vector<CompilationAuditEntry> audit;
  for (int i = start; i <= end; i++) {
    CompilationAuditEntry entry;
    entry.slotIndex = i;
    entry.opName = slots[i].ident.opName.c_str();
    entry.wasCompiled = true;
    if (loadedFromAot) entry.reason = "covered by vendor AOT segment";
    audit.push_back(std::move(entry));
  }

  // A vendor AOT kernel bakes what its record says; a kernel compiled here records every().
  if (loadedFromAot) binding.baked = aotBaked;

  // Store in cache
  CompiledKernel compiled;
  compiled.kernelHandle = kernelHandle;
  compiled.npuContext = npuContext_;
  compiled.startSlot = start;
  compiled.endSlot = end;
  compiled.totalSlots = readableTotal;
  compiled.argMappings = std::move(argMappings);
  compiled.binding = std::move(binding);
  compiled.audit = audit;
  compiled.evidenceMembers = admission.members;
  static std::atomic<uint64_t> nextArtifact{1};
  compiled.artifactIdentity = loadedFromAot
      ? "hexagon/aot/" + artifactPath
      : "hexagon/jit/" + device.deviceId + "/" + std::to_string(start) + "-" + std::to_string(end) + "/" +
            std::to_string(nextArtifact.fetch_add(1));
  if (runtimeInputCount(admission.members) > 0) {
    if (static_cast<int>(admission.members.size()) != end - start + 1)
      return failCompile("the admitted range holds " + std::to_string(admission.members.size()) +
                         " members for " + std::to_string(end - start + 1) + " slots");
    compiled.members = admission.members;
  }
  const size_t numArgs = compiled.argMappings.size();

  // The cache entry owns the kernel handle for the recording's lifetime;
  // keep a stable pointer to it before the move.
  cache_[key].push_back(compiled);
  lastCompilationAudit_ = audit;
  const CompiledKernel& cached = cache_[key].back();

  // Open the capture window over this fresh kernel: record the central
  // range program on the segment's replay handle (BACKEND_REPLAY_HANDLE,
  // the TpuGraphBackend contract) so steady-state executes route through
  // playback. A recording failure fails the compile closed — the caller's
  // cascade then retries elsewhere rather than silently executing a kernel
  // whose replay artifact never existed.
  std::string captureReason;
  if (!captureSegmentReplay(request, seg, cached, shapeKey, &captureReason)) {
    return failCompile("replay capture failed: " + captureReason);
  }
  for (const auto& member : cached.evidenceMembers)
    kernelspec::recordCentralLaneEvidence(kernelspec::kEngineHexagon, member,
                                          kernelspec::CentralLaneEvidenceStage::COMPILED, cached.artifactIdentity);

  DSP_DIAG(COMPILE, "HexagonGraphBackend::compileSegment: [%d, %d] compiled "
           "successfully (%s, %zu buffer args), kernel=%p, replay capture ready",
           start, end, loadedFromAot ? "vendor AOT" : "CPU-MLIR module", numArgs,
           kernelHandle);
  return true;
}

// ── Capture / Replay lifecycle ──────────────────────────────────────────────

bool HexagonGraphBackend::captureSegmentReplay(const GraphBackendRequest& request,
                                               GraphSegment& seg,
                                               const CompiledKernel& compiled,
                                               LongType shapeKey,
                                               std::string* reason) {
  (void)request;
  if (reason == nullptr) return false;
  if (compiled.kernelHandle == nullptr) {
    *reason = "no compiled kernel handle to record";
    return false;
  }
  if (npuContext_ == nullptr) {
    *reason = "no NPU context for the capture device";
    return false;
  }

  auto handle = std::make_unique<HexagonReplayHandle>(0);
  if (!handle->beginCapture(nullptr)) {
    *reason = "beginCapture failed: runtime device unavailable";
    return false;
  }
  if (!handle->recordSegment(compiled.kernelHandle, compiled.npuContext,
                             compiled.argMappings, compiled.startSlot,
                             compiled.endSlot, runtimeInputCount(compiled.members))) {
    *reason = "recordSegment failed: " + handle->lastRecordFailureReason();
    return false;
  }
  if (!handle->endCapture(nullptr) || !handle->finalize()) {
    *reason = "capture finalization failed: " + handle->lastRecordFailureReason();
    return false;
  }

  seg.exec.replayHandle = std::move(handle);
  seg.exec.cachedShapeKey = shapeKey;
  captureSegment_ = &seg;
  captureShapeKey_ = shapeKey;

  DSP_DIAG(BACKEND, "HexagonGraphBackend::captureSegmentReplay: seg[%d-%d] "
           "recorded central range program (kernel=%p, shapeKey=%lld), handle ready",
           seg.def.startSlot, seg.def.endSlot, compiled.kernelHandle,
           static_cast<long long>(shapeKey));
  return true;
}

bool HexagonGraphBackend::replaySegment(GraphSegment& seg,
                                        const GraphBackendRequest& request,
                                        LongType shapeKey,
                                        NDArray** externalInputs,
                                        int numExternalInputs,
                                        NDArray** outputSlots,
                                        int totalOutputSlots,
                                        const std::vector<NDArray*>& runtimeInputs,
                                        std::string* reason) {
  if (reason == nullptr) return false;
  auto* handle = dynamic_cast<HexagonReplayHandle*>(seg.exec.replayHandle.get());
  if (handle == nullptr || !handle->isReady()) {
    *reason = "segment replay handle is absent, not ready, or owned by another backend";
    return false;
  }
  // The recording's NPU context is this backend's device 0 (the only device
  // ensureNpuContext initializes); a request naming another execution device
  // cannot be served by this recording.
  (void)request;
  if (seg.exec.cachedShapeKey != shapeKey) {
    *reason = "recording was captured for a different shape key";
    return false;
  }
  if (npuContext_ == nullptr) {
    *reason = "no NPU context for playback";
    return false;
  }

  // THIS call's live arrays: playback re-resolves every kernel argument from
  // exactly these through the shared FusedKernelAbi (the CUDA/Vulkan
  // fresh-resolution contract), so no captured pointer is ever reused.
  handle->bindReplayArrays(externalInputs, numExternalInputs, outputSlots,
                           totalOutputSlots);
  handle->bindReplayRuntimeInputs(&runtimeInputs);
  const bool replayed = handle->replay(nullptr);
  handle->bindReplayRuntimeInputs(nullptr);
  if (!replayed) {
    *reason = "HexagonReplayHandle::replay failed (state " +
              std::to_string(static_cast<int>(handle->getState())) + ")";
    if (handle->lastReplayStartedWork()) {
      // Device work already started: report the failure WITHOUT falling
      // through. Re-dispatching the same range directly would double-apply
      // the segment's in-place, scatter and RNG effects (the GraphBackend
      // contract forbids post-start failover).
      *reason = "replay_started_work: " + *reason;
      return false;
    }
    // Pre-start failure (state/shape/binding): drop an errored recording so
    // the next call re-captures against fresh state instead of replaying a
    // poisoned command list. The caller falls through to the direct dispatch
    // of the live compiled kernel, which performs this invocation's work.
    if (handle->getState() == ReplayState::ERRORED) {
      seg.exec.replayHandle.reset();
      if (captureSegment_ == &seg) captureSegment_ = nullptr;
    }
    return false;
  }
  return true;
}

// ── Execution ───────────────────────────────────────────────────────────────

Status HexagonGraphBackend::executeSegment(GraphSegment& seg, NativeSlot* slots,
                                            NDArray** externalInputs,
                                            int numExternalInputs,
                                            NDArray** outputSlots,
                                            int totalOutputSlots,
                                            void* stream) {
  return executeSegment(
      GraphBackendRequest{GraphExecutionMode::GEM_AUTO}, seg, slots,
      externalInputs, numExternalInputs, outputSlots, totalOutputSlots, stream);
}

Status HexagonGraphBackend::executeSegment(
    const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
    int totalOutputSlots, void* stream) {
  const int start = seg.def.startSlot;
  const int end = seg.def.endSlot;
  auto fail = [&](const std::string& reason) {
    const std::string message =
        reason + " [Hexagon segment " + std::to_string(start) +
        "-" + std::to_string(end) +
        ", status=KERNEL_FAILURE (50)]";
    safeSetErrorContext(static_cast<int>(Status::KERNEL_FAILURE), message.c_str());
    return Status::KERNEL_FAILURE;
  };

  // Resolve the exact kernel domain. A strict AOT context must never reuse a
  // process-wide entry created by a JIT-enabled context with the same shapes.
  // The same emission identity compileSegment keyed on (kernelspec/SegmentEmissionIdentity.h).
  const size_t segDtypeHash = static_cast<size_t>(kernelspec::segmentEmissionIdentity(
      slots, start, end, externalInputs, numExternalInputs, outputSlots, totalOutputSlots));
  SegmentCacheKey key(start, end, seg.def.shapeKeyState.compiledShapeKey, segDtypeHash,
                      request.runtimeCompilationAllowed, request.runtimeArtifactDirectory);
  std::unique_lock<std::mutex> lock(cacheMtx_);

  // The published-output boundary this call needs: the same module ABI boundary
  // compileSegment bakes into argMappings via cpuKernelExternallyVisibleOutputs
  // (graph/cpu/CpuKernelExprMetadata.h). A kernel compiled for a different boundary must never
  // be reused even when its live argument binding otherwise matches -- it may simply not have a
  // requested output mapped as a kernel argument at all.
  const int readableTotal = request.totalSlots > 0 ? request.totalSlots : end + 1;
  const std::unordered_set<int> requiredVisible = cpuKernelExternallyVisibleOutputs(
      slots, start, end, readableTotal, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
      request.requestedOutputSlotIndices, request.numRequestedOutputs);
  auto outputBoundaryOf = [](const std::vector<ArgMapping>& mappings) {
    std::unordered_set<int> ids;
    for (const ArgMapping& mapping : mappings)
      if (mapping.isOutput) ids.insert(mapping.sourceIndex);
    return ids;
  };

  // The kernel compiled for the live argument binding: each kernel bakes its
  // own. The binding holds every live input of the module's admission (layouts
  // and storage relations; the slots are the plan's), so a matching kernel was
  // admitted for exactly these arrays -- in AOT-only builds too.
  bool domainCompiled = false;
  int totalSlots = 0;
  auto liveKernel = [&]() -> CompiledKernel* {
    auto found = cache_.find(key);
    if (found == cache_.end() || found->second.empty()) return nullptr;
    domainCompiled = true;
    totalSlots = found->second.front().totalSlots;
    for (CompiledKernel& variant : found->second) {
      if (variant.kernelHandle != nullptr &&
          outputBoundaryOf(variant.argMappings) == requiredVisible &&
          fusedKernelBindingMatches(variant.argMappings, variant.binding, externalInputs,
                                    numExternalInputs, outputSlots, totalOutputSlots)) {
        return &variant;
      }
    }
    return nullptr;
  };
  CompiledKernel* compiled = liveKernel();
  if (!domainCompiled) {
    DSP_DIAG(EXECUTE, "HexagonGraphBackend::executeSegment: [%d, %d] no compiled "
             "kernel found", start, end);
    return fail("compiled Hexagon kernel/context is absent from the exact AOT/JIT cache domain");
  }

  if (compiled == nullptr) {
    if (!request.runtimeCompilationAllowed) {
      return fail("live argument binding differs from every kernel of this strict AOT domain");
    }
    // Same shapes with new strides/order or aliasing need a different module, compiled for the
    // SAME published-output boundary required above (the module builder re-checks the range
    // over these live arrays there); a matching variant is reused above.
    std::vector<int> requestedOutputs(requiredVisible.begin(), requiredVisible.end());
    lock.unlock();
    const bool compiledVariant = compileSegment(
        request, seg, slots, externalInputs, numExternalInputs, outputSlots,
        totalOutputSlots, key.shapeKey, totalSlots,
        requestedOutputs.empty() ? nullptr : requestedOutputs.data(),
        static_cast<int>(requestedOutputs.size()));
    lock.lock();
    compiled = compiledVariant ? liveKernel() : nullptr;
    if (compiled == nullptr) return fail("failed to compile the live Hexagon argument binding");
  }

  // Steady state: the segment owns a ready recording of this exact central
  // range program (BACKEND_REPLAY_HANDLE, captured by compileSegment) — route
  // playback through it with THIS call's live arrays. A recording that cannot
  // serve this call before any device work (shape drift, stale state) falls
  // through to the direct dispatch of the live compiled kernel below; it never
  // replays stale state. A failure AFTER device work started is terminal: the
  // GraphBackend contract forbids failover past partial execution.
  // THIS execution's RUNTIME_STATE inputs, from the member slots' live IArgs and generators; both the
  // replay and the direct dispatch below bind them, and only a successful execution commits them.
  HexagonRuntimeInputs runtimeInputs;
  const std::string staged = runtimeInputs.stage(compiled->members, compiled->startSlot, slots);
  if (!staged.empty()) return fail("runtime state staging failed: " + staged);
  // After a fully successful execution (replay or direct): the first is EXECUTED, a later run of the same kernel is
  // CACHE_REUSED (MlirCpuGraphBackend's rule), each published once. cacheMtx_ is held.
  const auto publishRun = [&]() {
    kernelspec::CentralLaneEvidenceStage stage;
    if (!compiled->executionEvidencePublished) {
      compiled->executionEvidencePublished = true;
      stage = kernelspec::CentralLaneEvidenceStage::EXECUTED;
    } else if (!compiled->cacheEvidencePublished) {
      compiled->cacheEvidencePublished = true;
      stage = kernelspec::CentralLaneEvidenceStage::CACHE_REUSED;
    } else {
      return;
    }
    for (const auto& member : compiled->evidenceMembers)
      kernelspec::recordCentralLaneEvidence(kernelspec::kEngineHexagon, member, stage, compiled->artifactIdentity);
  };
  {
    std::string replayReason;
    if (replaySegment(seg, request, key.shapeKey, externalInputs, numExternalInputs,
                      outputSlots, totalOutputSlots, runtimeInputs.arrays, &replayReason)) {
      runtimeInputs.staging.commit();
      publishRun();
      DSP_DIAG(EXECUTE, "HexagonGraphBackend::executeSegment: [%d, %d] replayed "
               "captured central range program", start, end);
      return Status::OK;
    }
    if (replayReason.rfind("replay_started_work:", 0) == 0) {
      DSP_DIAG(EXECUTE, "HexagonGraphBackend::executeSegment: [%d, %d] replay "
               "failed after starting device work; not re-dispatching", start, end);
      return fail(replayReason);
    }
    DSP_DIAG(EXECUTE, "HexagonGraphBackend::executeSegment: [%d, %d] replay "
             "unavailable, dispatching directly: %s", start, end,
             replayReason.c_str());
  }

  // Bind the module's arguments (graph/FusedKernelAbi.h)
  std::vector<NDArray*> inputs;
  std::vector<NDArray*> outputs;
  std::string bindReason;
  if (!bindFusedKernelArguments(compiled->argMappings, externalInputs, numExternalInputs,
                                outputSlots, totalOutputSlots, &inputs, &outputs,
                                &bindReason)) {
    return fail("kernel argument binding failed: " + bindReason);
  }
  // The typed RUNTIME_STATE inputs follow the ordinary inputs (the fused ABI CpuIRBuilder packs).
  inputs.insert(inputs.end(), runtimeInputs.arrays.begin(), runtimeInputs.arrays.end());
  FusedKernelArguments arguments;
  if (!arguments.pack(inputs, outputs)) {
    return fail("kernel argument packing failed: an addressed span does not fit int64");
  }
  std::vector<void*>& kernelArgs = arguments.entries();

  auto& runtime = HexagonRuntimeManager::getInstance();

  // Dispatch to NPU
  if (!runtime.dispatchKernel(compiled->npuContext, compiled->kernelHandle,
                               kernelArgs.data(),
                               static_cast<int>(kernelArgs.size()))) {
    DSP_DIAG(EXECUTE, "HexagonGraphBackend::executeSegment: [%d, %d] dispatch failed",
             start, end);
    return fail("HexagonRuntimeManager::dispatchKernel returned false: args=" +
                std::to_string(kernelArgs.size()));
  }

  // Wait for NPU completion
  if (!runtime.waitForCompletion(compiled->npuContext)) {
    DSP_DIAG(EXECUTE, "HexagonGraphBackend::executeSegment: [%d, %d] "
             "waitForCompletion failed", seg.def.startSlot, seg.def.endSlot);
    return fail("HexagonRuntimeManager::waitForCompletion returned false");
  }
  runtimeInputs.staging.commit();
  publishRun();

  DSP_DIAG(EXECUTE, "HexagonGraphBackend::executeSegment: [%d, %d] executed "
           "successfully", seg.def.startSlot, seg.def.endSlot);
  return Status::OK;
}

// ── Cache Management ────────────────────────────────────────────────────────

void HexagonGraphBackend::invalidateCache() {
  std::lock_guard<std::mutex> lock(cacheMtx_);

  auto& runtime = HexagonRuntimeManager::getInstance();

  // Release all compiled kernels
  for (auto& pair : cache_) {
    for (CompiledKernel& variant : pair.second) {
      if (variant.kernelHandle != nullptr && variant.npuContext != nullptr) {
        runtime.releaseKernel(variant.npuContext, variant.kernelHandle);
      }
    }
  }
  cache_.clear();
  failedCache_.clear();
  lastCompilationAudit_.clear();
  // The cached kernels the recordings reference are gone; the owning
  // segments' replay handles reset with their compiled artifact.
  captureSegment_ = nullptr;
  captureShapeKey_ = 0;

  DSP_DIAG(COMPILE, "HexagonGraphBackend::invalidateCache: all caches cleared");
}

std::vector<CompilationAuditEntry> HexagonGraphBackend::getLastCompilationAudit() const {
  std::lock_guard<std::mutex> lock(cacheMtx_);
  return lastCompilationAudit_;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_HEXAGON_MLIR
