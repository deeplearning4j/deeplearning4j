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

#ifdef HAVE_LEVELZERO

#include <graph/levelzero/LevelZeroReplayHandle.h>
#include <graph/levelzero/LevelZeroLaneAdmission.h>
#include <graph/levelzero/LevelZeroOpLowerings.h>
#include <array/DataBuffer.h>
#include <array/NDArray.h>
#include <array/DataTypeUtils.h>
#include <graph/DspDiagnostics.h>
#include <graph/dispatch/ArtifactIdentitySlot.h>
#include <graph/kernelspec/StageSchedule.h>
#include <graph/kernelspec/EmissionIdentity.h>
#include <helpers/ContentDigest.h>

#include <algorithm>
#include <cinttypes>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <unordered_map>

namespace sd {
namespace graph {

// ── Helper macro for Level Zero error checking ──────────────────────────────

#define L0_CHECK(call)                                                         \
  do {                                                                         \
    ze_result_t _l0_result = (call);                                           \
    if (_l0_result != ZE_RESULT_SUCCESS) {                                     \
      DSP_DIAG(EXECUTE, "LevelZeroReplayHandle: %s failed with 0x%x at "    \
               "%s:%d", #call, static_cast<int>(_l0_result),                   \
               __FILE__, __LINE__);                                            \
      return false;                                                            \
    }                                                                          \
  } while (0)

#define L0_CHECK_VOID(call)                                                    \
  do {                                                                         \
    ze_result_t _l0_result = (call);                                           \
    if (_l0_result != ZE_RESULT_SUCCESS) {                                     \
      DSP_DIAG(EXECUTE, "LevelZeroReplayHandle: %s failed with 0x%x at "    \
               "%s:%d", #call, static_cast<int>(_l0_result),                   \
               __FILE__, __LINE__);                                            \
    }                                                                          \
  } while (0)

// ── Constructor / Destructor ────────────────────────────────────────────────

LevelZeroReplayHandle::LevelZeroReplayHandle(int deviceId)
    : state_(ReplayState::EMPTY),
      deviceId_(deviceId),
      operandMirrors_(deviceId) {
  // Device enumeration = construction (HexagonGraphBackend pattern): the lane
  // tables under engine "levelzero" must exist before any recordSlotProgram()
  // admission. Idempotent.
  ensureLevelZeroKernelLaneMetadata();
}

LevelZeroReplayHandle::~LevelZeroReplayHandle() {
  // Release workspace if still allocated (safety net for raw allocations)
  if (captureWorkspacePtr_ != nullptr && context_ != nullptr) {
    zeMemFree(context_, captureWorkspacePtr_);
    captureWorkspacePtr_ = nullptr;
    captureWorkspaceBytes_ = 0;
  }

  // Free pinned host pointers
  freeHostPointers();

  // Destroy all Level Zero handles
  cleanup();
}

// ── Device Initialization ───────────────────────────────────────────────────

bool LevelZeroReplayHandle::initDevice() {
  if (context_ != nullptr) {
    return computeQueueGroupOrdinal_ >= 0 && cmdQueue_ != nullptr &&
           eventPool_ != nullptr && completionEvent_ != nullptr;
  }

  // The device's handles from the Level Zero chip's one device runtime (ADR-0193 section 3), listed in the
  // enumeration order the lane admission registers devices under: its driver, the context every lane of the device
  // shares (borrowed), the launch ceilings every stage schedule is clamped to, and the compute queue ordinal the
  // lane admission resolves before it registers the device. Resolved before any handle-owned object is created, so
  // a device with no usable compute group leaves no partial state a later beginCapture() could mistake for init.
  const LevelZeroDeviceHandles* handles = nullptr;
  const std::string unlisted = LevelZeroDeviceRuntime::getInstance().device(deviceId_, &handles);
  if (!unlisted.empty()) {
    lastRecordFailureReason_ = unlisted;
    DSP_DIAG(EXECUTE, "LevelZeroReplayHandle: device %d: %s", deviceId_, unlisted.c_str());
    return false;
  }
  driver_ = handles->driver;
  device_ = handles->device;
  maxGroupCountX_ = handles->computeProps.maxGroupCountX > 0 ? handles->computeProps.maxGroupCountX : 1;
  maxTotalGroupSize_ = handles->computeProps.maxTotalGroupSize;
  computeQueueGroupOrdinal_ = static_cast<int32_t>(handles->computeQueueOrdinal);

#if defined(HAVE_MLIR) && HAVE_MLIR
  // The SPIR-V target this device's programs compile for, measured on device_ itself and bound here: initDevice() is
  // the only place device_ is set and the only writer of the receipt, so recordSlotProgram() never meets a handle
  // that has a device and no receipt. A failed measurement (a failed property query, a device below the lowest
  // canonical tier, a device that accepts no SPIR-V or a version this build cannot target) fails the init with its
  // named reason before any context-owned object exists, the same rule as the queue-group resolution above.
  {
    kernelspec::DeviceProfile admitted;
    kernelspec::SpirvTargetProfile targetProfile;
    const std::string unmeasured =
        LevelZeroKernelProducer::measureTargetProfile(device_, &admitted, &targetProfile);
    if (!unmeasured.empty()) {
      lastRecordFailureReason_ = "levelzero_spirv_target_profile_unmeasurable: " + unmeasured;
      DSP_DIAG(EXECUTE, "LevelZeroReplayHandle: device %d: %s", deviceId_, lastRecordFailureReason_.c_str());
      return false;
    }
    if (!setSpirvTargetProfile(admitted.deviceId, targetProfile)) return false;
  }
#endif

  // The device runtime's shared context: modules, allocations and command lists of every lane on this device live
  // in it, so a Triton module or a mirror created by another lane is usable here. Never destroyed by this handle.
  context_ = handles->context;

  // Create a compute command queue. The ordinal is discovered from this live
  // device; a fixed ordinal is not an executable-queue guarantee.
  ze_command_queue_desc_t queueDesc = {};
  queueDesc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
  queueDesc.ordinal = static_cast<uint32_t>(computeQueueGroupOrdinal_);
  queueDesc.index = 0;
  queueDesc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
  queueDesc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
  L0_CHECK(zeCommandQueueCreate(context_, device_, &queueDesc, &cmdQueue_));

  // Create event pool (1 event for completion synchronization)
  ze_event_pool_desc_t poolDesc = {};
  poolDesc.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
  poolDesc.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
  poolDesc.count = 1;
  L0_CHECK(zeEventPoolCreate(context_, &poolDesc, 1, &device_, &eventPool_));

  // Create completion event
  ze_event_desc_t eventDesc = {};
  eventDesc.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
  eventDesc.index = 0;
  eventDesc.signal = ZE_EVENT_SCOPE_FLAG_DEVICE;
  eventDesc.wait = ZE_EVENT_SCOPE_FLAG_HOST;
  L0_CHECK(zeEventCreate(eventPool_, &eventDesc, &completionEvent_));

  DSP_DIAG(EXECUTE, "LevelZeroReplayHandle: initialized device %d, context %p, "
           "queue %p", deviceId_, context_, cmdQueue_);
  return true;
}

// ── Capture Lifecycle ───────────────────────────────────────────────────────

bool LevelZeroReplayHandle::beginCapture(void* stream) {
  if (state_ != ReplayState::EMPTY && state_ != ReplayState::ERRORED) {
    DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::beginCapture: invalid state %d",
             static_cast<int>(state_));
    return false;
  }

  // Lazy initialization of device/context/queue
  if (!initDevice()) {
    state_ = ReplayState::ERRORED;
    return false;
  }

  // Destroy any previously captured command list
  if (cmdList_ != nullptr) {
    zeCommandListDestroy(cmdList_);
    cmdList_ = nullptr;
  }

  // Create a mutable command list.
  // The ze_mutable_command_list_exp_desc_t in pNext enables mutation support.
  ze_mutable_command_list_exp_desc_t mutableDesc = {};
  mutableDesc.stype = ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_LIST_EXP_DESC;
  mutableDesc.flags = 0;

  ze_command_list_desc_t cmdListDesc = {};
  cmdListDesc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
  cmdListDesc.pNext = &mutableDesc;
  cmdListDesc.commandQueueGroupOrdinal =
      static_cast<uint32_t>(computeQueueGroupOrdinal_);
  cmdListDesc.flags = 0;

  L0_CHECK(zeCommandListCreate(context_, device_, &cmdListDesc, &cmdList_));

  numCommands_ = 0;
  pendingCommands_.clear();
  committedCommandIds_.clear();
  // A fresh recording drops the previous recording's staged words and cached
  // program artifacts (the prior command list was destroyed above; replay is
  // synchronous, so no module/kernel is still referenced). programKernelCache_/
  // ownedProgramArtifacts_/programScratchCache_ are long-lived (keyed by
  // program identity, reused across recordings) and are not cleared here.
  releaseRuntimeStateStaging();
  releaseProgramOperandBindings();
  // The previous recording's operand mirrors: its command list was destroyed above and replay is synchronous, so no
  // copy is still in flight.
  operandMirrors_.clear();
  state_ = ReplayState::CAPTURING;

  DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::beginCapture: mutable command list "
           "created on device %d", deviceId_);
  return true;
}

bool LevelZeroReplayHandle::endCapture(void* /*stream*/) {
  if (state_ != ReplayState::CAPTURING) {
    DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::endCapture: not capturing (state %d)",
             static_cast<int>(state_));
    return false;
  }

  if (cmdList_ == nullptr) {
    state_ = ReplayState::ERRORED;
    return false;
  }

  // Commit the transactional pending recording into the real command list.
  if (!commitPendingCommands()) {
    // Transactional: a failed commit publishes nothing. The partially
    // appended (unsealed) list is destroyed and the handle goes ERRORED; a
    // fresh beginCapture() accepts that state and rebuilds the list. Preserve
    // the precise argument/kernel failure reason set by the commit preflight.
    pendingCommands_.clear();
    committedCommandIds_.clear();
    if (cmdList_ != nullptr) {
      zeCommandListDestroy(cmdList_);
      cmdList_ = nullptr;
    }
    state_ = ReplayState::ERRORED;
    if (lastRecordFailureReason_.empty())
      lastRecordFailureReason_ = "levelzero_commit_failed";
    return false;
  }

  // Append the completion event signal as the last command
  L0_CHECK(zeCommandListAppendSignalEvent(cmdList_, completionEvent_));

  // Close seals the command list — no more appends until mutation
  L0_CHECK(zeCommandListClose(cmdList_));

  state_ = ReplayState::CAPTURED;
  DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::endCapture: command list closed with "
           "%d commands", numCommands_);
  return true;
}

// ── Central slot-command recording ──────────────────────────────────────────

namespace {

constexpr uint64_t kFnvOffsetBasis = 1469598103934665603ULL;

void fnvMix(uint64_t& hash, uint64_t value) {
  hash ^= value;
  hash *= 1099511628211ULL;
}

void fnvMixString(uint64_t& hash, const std::string& text) {
  for (const char c : text) fnvMix(hash, static_cast<unsigned char>(c));
  fnvMix(hash, 0x100);
}

// The artifact ABI a Level Zero program identity is stated against.
const kernelspec::ArtifactAbi& levelZeroArtifactAbi() {
  static const kernelspec::ArtifactAbi abi{"levelzero-mutable-command-list/1", "levelzero-dispatch-kernel/1"};
  return abi;
}

// The kernel operands' types, extents and strides (the layouts every stage
// of the program addresses), as the shape key of the artifact identity.
LongType levelZeroOperandLayoutKey(const kernelspec::RowDispatch& dispatch) {
  uint64_t hash = kFnvOffsetBasis;
  const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(dispatch);
  for (const auto* operands : {&kernel.inputs, &kernel.outputs, &dispatch.runtimeState}) {
    fnvMix(hash, operands->size());
    for (const kernelspec::SlotOperand& operand : *operands) {
      fnvMix(hash, static_cast<uint64_t>(operand.id));
      fnvMix(hash, static_cast<uint64_t>(operand.role));
      fnvMix(hash, static_cast<uint64_t>(operand.type));
      fnvMix(hash, operand.shape.size());
      for (const LongType extent : operand.shape) fnvMix(hash, static_cast<uint64_t>(extent));
      fnvMix(hash, operand.strides.size());
      for (const LongType stride : operand.strides) fnvMix(hash, static_cast<uint64_t>(stride));
    }
  }
  fnvMixString(hash, kernel.programFingerprint);
  return static_cast<LongType>(hash);
}

// The program identity BYTES of one recorded slot (ADR-0194 section 6d, rulings 912b5dc8 / 093fef56), appended to
// `out`: every key of the admitted artifact identity (kernelspec::admittedArtifactIdentity: ABI, engine, device
// profile, slot, KernelSpec row, and the operand-layout key above as its shapeKey); the shared central compilation
// walk of the compiled descriptor (kernelspec::CompilationIdentity); the dispatch kernel's operands exactly (what the
// layout key hashes); then the program contract the stages compile from -- kind, the program's identity name
// (kernelspec::programIdentityName, never its address), compute/storage types, scalar bits -- and the stage plan
// itself. Empty `failure` on success.
void appendLevelZeroProgramIdentity(kernelspec::EmissionBytes& out, const kernelspec::SlotDescriptor& described,
                                    const kernelspec::RowDispatch& dispatch, int slotIndex,
                                    const kernelspec::KernelStages& stages, std::string& failure) {
  graph::LaneSegmentAdmission admission;
  admission.device = described.device;
  admission.members.push_back(dispatch);
  kernelspec::ArtifactRecord record;
  failure = kernelspec::admittedArtifactIdentity(levelZeroArtifactAbi(), admission, slotIndex, slotIndex,
                                                 levelZeroOperandLayoutKey(dispatch), &record);
  if (!failure.empty()) return;
  std::string programName;
  try {
    programName = kernelspec::programIdentityName(dispatch.programSpec);
  } catch (const std::exception& error) {
    failure = error.what();
    return;
  }
  out.sized("levelzero-program-identity/2");
  for (const char* key : kernelspec::kArtifactIdentityKeys) {
    out.sized(key);
    out.sized(record[key]);
  }
  kernelspec::CompilationIdentity central(slotIndex, slotIndex);
  central.add(kernelspec::compilationSlotDescriptor(dispatch));
  out.sized(central.bytes());
  const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(dispatch);
  for (const auto* operands : {&kernel.inputs, &kernel.outputs, &dispatch.runtimeState}) {
    out.value(operands->size());
    for (const kernelspec::SlotOperand& operand : *operands) {
      out.value(operand.id);
      out.value(operand.role);
      out.value(operand.type);
      out.value(operand.shape.size());
      for (const LongType extent : operand.shape) out.value(extent);
      out.value(operand.strides.size());
      for (const LongType stride : operand.strides) out.value(stride);
    }
  }
  out.sized(kernel.programFingerprint);
  out.value(dispatch.kind);
  out.sized(programName);
  out.value(dispatch.compute);
  out.value(dispatch.storage);
  out.value(dispatch.scalars.size());
  for (const double s : dispatch.scalars) out.value(s);
  out.value(stages.stages.size());
  for (const kernelspec::KernelStage& stage : stages.stages) {
    out.value(static_cast<int64_t>(stage.part));
    out.value(static_cast<int64_t>(stage.gridPass));
    out.value(static_cast<uint64_t>(stage.rows));
    out.value(static_cast<uint64_t>(stage.lanes));
    out.value(stage.scratch.size());
    for (const int at : stage.scratch) out.value(at);
  }
  out.value(stages.scratch.size());
  for (const kernelspec::KernelScratch& scratch : stages.scratch) {
    out.value(static_cast<uint64_t>(scratch.elements));
    out.value(scratch.type);
  }
  // The repeated stage ranges: the recorded command sequence
  // (recordSlotProgram's launch order) is part of the program.
  out.value(stages.loops.size());
  for (const kernelspec::KernelStageLoop& loop : stages.loops) {
    out.value(static_cast<uint64_t>(loop.first));
    out.value(static_cast<uint64_t>(loop.count));
    out.value(static_cast<uint64_t>(loop.trips));
  }
}

// Empty when `key` is free or already held by `owner` (a program identity's SHA-256 and the stage or scratch index it
// derives the key for); else the collision, by name. A 64-bit cache key derived from two identities fails the record
// closed instead of serving the other program's kernel or scratch.
std::string claimProgramKey(std::unordered_map<uint64_t, std::string>& owners, uint64_t key, const std::string& owner) {
  const auto claimed = owners.emplace(key, owner);
  if (claimed.second || claimed.first->second == owner) return std::string();
  return "levelzero_program_identity_collision: cache key " + std::to_string(static_cast<unsigned long long>(key)) +
         " is held by " + claimed.first->second + ", not by " + owner;
}

// The kernel-cache key of one stage of a program.
uint64_t stageKernelKey(uint64_t programId, int stageIndex) {
  uint64_t hash = programId;
  fnvMix(hash, static_cast<uint64_t>(static_cast<int64_t>(stageIndex)));
  return hash;
}

// The scratch-cache key of one global scratch slot of a program
// (kernelspec::KernelStages::scratch index) -- distinct from stageKernelKey
// so a program whose stage count equals its scratch count cannot collide.
uint64_t scratchCacheKey(uint64_t programId, int scratchIndex) {
  uint64_t hash = programId;
  fnvMixString(hash, "scratch");
  fnvMix(hash, static_cast<uint64_t>(static_cast<int64_t>(scratchIndex)));
  return hash;
}

#if defined(HAVE_MLIR) && HAVE_MLIR
// What recordSlotProgram() reports when no bound receipt covers its slot's device profile, and what
// spirvTargetReceiptReport() reports when its gate is closed.
const char* const kSpirvTargetReceiptUnavailable =
    "levelzero_spirv_target_profile_receipt_unavailable: no verified canonical KERNEL-flavor target profile is bound to this device";

// The compiled program's identity bytes, after the central ones: the shared SPIR-V compiler's ABI, the target profile
// and every stage's exact carrier.
void appendLevelZeroCompiledProgramIdentity(kernelspec::EmissionBytes& out,
                                            const kernelspec::SpirvTargetProfile& profile,
                                            const std::vector<std::string>& stageCarriers) {
  out.sized("levelzero-shared-spirv-compiler/1");
  out.value(static_cast<uint64_t>(profile.flavor));
  out.value(static_cast<uint64_t>(profile.version));
  out.value(static_cast<uint64_t>(profile.fp16));
  out.value(static_cast<uint64_t>(profile.fp64));
  out.value(static_cast<uint64_t>(profile.int8));
  out.value(static_cast<uint64_t>(profile.int16));
  out.value(static_cast<uint64_t>(profile.int64));
  out.value(static_cast<uint64_t>(profile.storage16));
  out.value(static_cast<uint64_t>(profile.denormPreserveMask));
  out.value(static_cast<uint64_t>(profile.signedZeroInfNanPreserveMask));
  out.value(static_cast<uint64_t>(profile.physicalStorageBufferAddresses));
  out.value(static_cast<uint64_t>(profile.use64BitKernelAddress));
  out.value(stageCarriers.size());
  for (const std::string& carrier : stageCarriers) out.sized(carrier);
}

// The cache key of a program identity: the first 64 bits of its SHA-256 (helpers/ContentDigest.h). Every key derived
// from it is claimed by the full digest (claimProgramKey).
uint64_t levelZeroProgramKey(const std::string& digest) {
  return static_cast<uint64_t>(std::strtoull(digest.substr(0, 16).c_str(), nullptr, 16));
}
#endif

}  // namespace

bool LevelZeroReplayHandle::recordSlotProgram(
    const kernelspec::SlotDescriptor& described,
    const kernelspec::RowDispatch& dispatch, int slotIndex,
    graph::RandomGenerator* randomState, NDArray** inputs, int numInputs,
    NDArray** outputs, int numOutputs,
    const int* inputSourceIndices, const int* outputSlotIndices) {
  lastRecordFailureReason_.clear();

  if (state_ != ReplayState::CAPTURING) {
    lastRecordFailureReason_ = "levelzero_not_capturing";
    DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordSlotProgram: not capturing "
             "(state %d)", static_cast<int>(state_));
    return false;
  }

  if (!described.rejection.empty()) {
    // describeSlot could not describe this slot (unrecorded operand shapes,
    // unresolvable source): the central dispatcher answers NATIVE with the
    // same reason, so nothing central is recorded for it.
    lastRecordFailureReason_ =
        "levelzero_slot_undescribed: " + described.rejection;
    DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordSlotProgram: undescribed slot "
             "(opName=%s)", described.opName.c_str());
    return false;
  }

  if (numInputs < 0 || numOutputs < 0 ||
      (numInputs > 0 && inputs == nullptr) ||
      (numOutputs > 0 && outputs == nullptr) ||
      static_cast<size_t>(numInputs) != described.inputs.size() ||
      static_cast<size_t>(numOutputs) != described.outputs.size()) {
    lastRecordFailureReason_ =
        "levelzero_live_operand_count_mismatch: collected NDArray operands do not match the SlotDescriptor";
    return false;
  }
  const uint32_t operandArgs = static_cast<uint32_t>(described.inputs.size() +
                                                     described.outputs.size() +
                                                     dispatch.runtimeState.size());
  const size_t firstCommand = pendingCommands_.size();
  uint64_t programId = 0;
  // The SHA-256 of the program's identity bytes, owner of every cache key derived from programId.
  std::string identityDigest;

  if (dispatch.hasProgram()) {
    // Kernel program: admitted ONLY through the central lane admission on the
    // slot device's engine — the same gate VulkanSegmentRecorder::recordOp
    // passes through. No backend-private op recipes here.
    const std::string engine = described.device.engine;
    const std::string admission =
        kernelspec::admitOnRegisteredLane(engine, dispatch).text();
    if (!admission.empty()) {
      lastRecordFailureReason_ =
          "levelzero_admission_rejected: " + admission;
      DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordSlotProgram: %s (opName=%s)",
               admission.c_str(), described.opName.c_str());
      return false;
    }

    // The program's stages under the lane's own registered traits -- the
    // same stage plan the lane's emitter builds the program from.
    kernelspec::RegisteredLaneTables tables;
    if (!kernelspec::findLaneTables(engine, tables)) {
      lastRecordFailureReason_ = "levelzero_lane_unregistered: engine '" + engine + "' registered no tables";
      DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordSlotProgram: %s", lastRecordFailureReason_.c_str());
      return false;
    }
    const kernelspec::KernelStages stages =
        kernelspec::dispatchStages(dispatch, tables.traits(tables.accessor));
    if (!stages.ok() || stages.stages.empty()) {
      lastRecordFailureReason_ = "levelzero_stage_plan_rejected: " +
                                 (stages.ok() ? std::string("the program has no stages") : stages.rejection);
      DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordSlotProgram: %s (opName=%s)",
               lastRecordFailureReason_.c_str(), described.opName.c_str());
      return false;
    }

    std::string identityFailure;
    kernelspec::EmissionBytes identity;
    appendLevelZeroProgramIdentity(identity, described, dispatch, slotIndex, stages, identityFailure);
    if (!identityFailure.empty()) {
      lastRecordFailureReason_ = "levelzero_program_identity: " + identityFailure;
      DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordSlotProgram: %s (opName=%s)",
               lastRecordFailureReason_.c_str(), described.opName.c_str());
      return false;
    }

#if defined(HAVE_MLIR) && HAVE_MLIR
    if (context_ == nullptr || device_ == nullptr) {
      lastRecordFailureReason_ = "levelzero_context_uninitialized";
      return false;
    }
    if (!spirvTargetReceiptCovers(described.device.deviceId)) {
      lastRecordFailureReason_ = kSpirvTargetReceiptUnavailable;
      return false;
    }
    const kernelspec::SpirvTargetProfile targetProfile = spirvTargetProfile_;

    // Build the exact ABI carrier from this invocation's live DataBuffer
    // extents. The offsets themselves remain replay data and must not enter
    // the compiled module; the stable offset-table argument does.
    std::vector<std::string> stageCarriers;
    stageCarriers.reserve(stages.stages.size());
    for (size_t stage = 0; stage < stages.stages.size(); ++stage) {
      std::string carrier;
      std::string carrierFailure;
      if (!LevelZeroKernelProducer::buildStageCarrier(
              dispatch, stage, inputs, numInputs, outputs, numOutputs,
              carrier, carrierFailure)) {
        lastRecordFailureReason_ =
            "levelzero_stage_carrier_failed: " + carrierFailure;
        return false;
      }
      stageCarriers.push_back(std::move(carrier));
    }
    appendLevelZeroCompiledProgramIdentity(identity, targetProfile, stageCarriers);
    identityDigest = sha256Hex(identity.bytes().data(), identity.bytes().size());
    programId = levelZeroProgramKey(identityDigest);
    for (size_t stage = 0; stage < stages.stages.size(); ++stage) {
      const std::string collision =
          claimProgramKey(programKeyOwners_, stageKernelKey(programId, static_cast<int>(stage)),
                          identityDigest + "|stage:" + std::to_string(stage));
      if (!collision.empty()) {
        lastRecordFailureReason_ = collision;
        DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordSlotProgram: %s (opName=%s)",
                 lastRecordFailureReason_.c_str(), described.opName.c_str());
        return false;
      }
    }

    // Reuse only a complete same-identity program. Partial entries are not
    // silently combined with newly compiled stages, since the cache key binds
    // the target profile, compiler ABI and every stage's exact carrier.
    size_t cachedStages = 0;
    for (size_t stage = 0; stage < stages.stages.size(); ++stage) {
      const auto cached = programKernelCache_.find(
          stageKernelKey(programId, static_cast<int>(stage)));
      if (cached != programKernelCache_.end() && cached->second != nullptr)
        ++cachedStages;
    }
    if (cachedStages != 0 && cachedStages != stages.stages.size()) {
      lastRecordFailureReason_ =
          "levelzero_partial_program_cache_identity: refusing mixed stage artifacts";
      return false;
    }
    if (cachedStages == 0) {
      std::vector<LevelZeroKernelArtifact*> artifacts;
      artifacts.reserve(stages.stages.size());
      for (size_t stage = 0; stage < stages.stages.size(); ++stage) {
        std::string producerFailure;
        LevelZeroKernelArtifact* artifact =
            LevelZeroKernelProducer::compileAndLoad(
                context_, device_, stageCarriers[stage], dispatch, stage,
                targetProfile, producerFailure);
        if (artifact == nullptr) {
          for (LevelZeroKernelArtifact* staged : artifacts) delete staged;
          lastRecordFailureReason_ =
              "levelzero_spirv_module_production_failed: " + producerFailure;
          return false;
        }
        artifacts.push_back(artifact);
      }
      size_t transferred = 0;
      for (; transferred < artifacts.size(); ++transferred) {
        if (!putProgramArtifact(programId, static_cast<int>(transferred),
                                artifacts[transferred])) {
          for (size_t stage = transferred; stage < artifacts.size(); ++stage)
            delete artifacts[stage];
          // Roll back earlier stage transfers. No command has been committed
          // yet, so none of these artifacts is referenced by a command list.
          for (size_t stage = 0; stage < transferred; ++stage) {
            const uint64_t key =
                stageKernelKey(programId, static_cast<int>(stage));
            auto owned = ownedProgramArtifacts_.find(key);
            if (owned != ownedProgramArtifacts_.end()) {
              delete owned->second;
              ownedProgramArtifacts_.erase(owned);
            }
            programKernelCache_.erase(key);
          }
          lastRecordFailureReason_ =
              "levelzero_owned_stage_artifact_registration_failed: " +
              lastRecordFailureReason_;
          return false;
        }
      }
    }
#else
    lastRecordFailureReason_ =
        "levelzero_spirv_compiler_unavailable: this build has no MLIR compiler";
    return false;
#endif

    // Each stage's grid is the central stage schedule (Vulkan's
    // vulkanStageSchedule contract): lanes > 0 folds each row over one group
    // of exactly `lanes`; lanes == 0 packs positions into groups of the
    // preferred size, halved to the device's group-size ceiling. gridX is
    // clamped to the device's group-count ceiling; a longer rowGroups is
    // walked by the producer's grid-stride loop.
    kernelspec::ScheduleLimits limits;
    limits.maxGroupCountX = static_cast<int64_t>(maxGroupCountX_);
    limits.maxWorkgroupSize = described.device.maxWorkgroupSize > 0
                                  ? static_cast<int64_t>(described.device.maxWorkgroupSize)
                                  : static_cast<int64_t>(maxTotalGroupSize_);
    limits.preferredWorkgroupSize = 256;
    limits.positionsPerProgram = 0;
    // One KERNEL command per kernelspec::stageLaunchOrder entry: a stage range
    // in KernelStages::loops repeats `trips` times against the same compiled
    // stage kernel and the same programScratchCache_ scratch, so round r reads
    // what round r-1 wrote. commitPendingCommands() orders every command
    // behind the previous one.
    std::vector<size_t> launchOrder;
    const std::string launchFailure = kernelspec::stageLaunchOrder(stages, launchOrder);
    if (!launchFailure.empty()) {
      lastRecordFailureReason_ = "levelzero_stage_launch_order: " + launchFailure;
      DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordSlotProgram: %s (opName=%s)",
               lastRecordFailureReason_.c_str(), described.opName.c_str());
      return false;
    }
    for (const size_t s : launchOrder) {
      const kernelspec::KernelStage& stage = stages.stages[s];
      const std::string lanesReason = kernelspec::stageLanesExceedDeviceLimit(stage.lanes, described.device);
      if (!lanesReason.empty()) {
        pendingCommands_.resize(firstCommand);
        lastRecordFailureReason_ = "levelzero_stage_lanes: " + lanesReason;
        DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordSlotProgram: %s (opName=%s)",
                 lastRecordFailureReason_.c_str(), described.opName.c_str());
        return false;
      }
      const kernelspec::StageSchedule schedule =
          kernelspec::spirvStageSchedule(stage.rows, stage.lanes, !stage.rowExtents.empty(), limits);
      PendingCommand cmd;
      cmd.kind = PendingCommand::Kind::KERNEL;
      cmd.programId = programId;
      cmd.stageIndex = static_cast<int>(s);
      cmd.groupCountX = static_cast<uint32_t>(schedule.gridX);
      cmd.groupCountY = 1;
      cmd.groupCountZ = 1;
      cmd.groupSizeX = static_cast<uint32_t>(schedule.blockSize);
      cmd.rowGroups = static_cast<uint64_t>(schedule.rowGroups);
      cmd.kernelArgs = operandArgs + static_cast<uint32_t>(stage.scratch.size()) + 1;
      cmd.numInputs = static_cast<uint32_t>(numInputs);
      cmd.numOutputs = static_cast<uint32_t>(numOutputs);
      cmd.stateCount = static_cast<uint32_t>(dispatch.runtimeState.size());
      cmd.scratchCount = static_cast<uint32_t>(stage.scratch.size());

      // This stage's own scratch: one device allocation per global scratch
      // index (programScratchCache_), shared by every stage of every
      // recording of this exact program identity that references it
      // (Vulkan scratchBindings_'s "allocated once for the program"
      // contract) -- never re-allocated for an index already cached.
      cmd.scratchPointers.reserve(stage.scratch.size());
      for (const int scratchIndex : stage.scratch) {
        if (scratchIndex < 0 || static_cast<size_t>(scratchIndex) >= stages.scratch.size()) {
          pendingCommands_.resize(firstCommand);
          lastRecordFailureReason_ = "levelzero_stage_scratch_index_out_of_range";
          DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordSlotProgram: %s (opName=%s)",
                   lastRecordFailureReason_.c_str(), described.opName.c_str());
          return false;
        }
        const uint64_t key = scratchCacheKey(programId, scratchIndex);
        const std::string collision =
            claimProgramKey(programKeyOwners_, key, identityDigest + "|scratch:" + std::to_string(scratchIndex));
        if (!collision.empty()) {
          pendingCommands_.resize(firstCommand);
          lastRecordFailureReason_ = collision;
          DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordSlotProgram: %s (opName=%s)",
                   lastRecordFailureReason_.c_str(), described.opName.c_str());
          return false;
        }
        auto cached = programScratchCache_.find(key);
        if (cached == programScratchCache_.end()) {
          const kernelspec::KernelScratch& scratch = stages.scratch[static_cast<size_t>(scratchIndex)];
          const size_t scratchBytes =
              static_cast<size_t>(scratch.elements) * DataTypeUtils::sizeOfElement(scratch.type);
          ze_device_mem_alloc_desc_t scratchDesc = {};
          scratchDesc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
          scratchDesc.ordinal = 0;
          void* scratchPtr = nullptr;
          if (context_ == nullptr || device_ == nullptr ||
              zeMemAllocDevice(context_, &scratchDesc, std::max<size_t>(scratchBytes, 1), 64, device_,
                               &scratchPtr) != ZE_RESULT_SUCCESS ||
              scratchPtr == nullptr) {
            pendingCommands_.resize(firstCommand);
            lastRecordFailureReason_ = "levelzero_scratch_device_alloc_failed";
            DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordSlotProgram: %s (opName=%s)",
                     lastRecordFailureReason_.c_str(), described.opName.c_str());
            return false;
          }
          cached = programScratchCache_.emplace(key, scratchPtr).first;
        }
        cmd.scratchPointers.push_back(cached->second);
      }
      pendingCommands_.push_back(std::move(cmd));

      // The native ze_kernel_handle_t of each stage comes from the producer
      // via putProgramKernel(); until a Level Zero runtime hosts that
      // producer the command is stored WITHOUT a kernel and endCapture()
      // fails the commit transactionally ("levelzero_no_kernel_producer").
      auto it = programKernelCache_.find(stageKernelKey(programId, static_cast<int>(s)));
      if (it == programKernelCache_.end() || it->second == nullptr) {
        DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordSlotProgram: kernel for "
                 "program %llu stage %d not yet produced (admitted on engine '%s', "
                 "awaiting putProgramKernel)",
                 static_cast<unsigned long long>(programId), static_cast<int>(s), engine.c_str());
      }
    }
  } else {
    // The row runs NATIVE on every lane (RowDispatch.h section 1) — the
    // native path is decided by the central dispatcher before any plan runs,
    // and is exactly the case the host slot executor owns. A hardware replay
    // recording cannot produce it, so fail with the dispatcher's reason.
    lastRecordFailureReason_ =
        "levelzero_native_row: " + dispatch.nativeReason;
    DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordSlotProgram: native row "
             "(opName=%s reason=%s)", described.opName.c_str(),
             dispatch.nativeReason.c_str());
    return false;
  }

  const uint32_t stageCommands = static_cast<uint32_t>(pendingCommands_.size() - firstCommand);

  // Hook #4: stage the runtime-state words this dispatch draws. The bytes
  // are the central kernelspec::runtimeStateBytes content — GENERATOR words
  // or a centrally declared scalar (STEP_SEED / GENERATED_OFFSET) —
  // materialized from the caller's live generator/IArgs at record time,
  // refreshed before every replay (refreshRuntimeStateValues), and advanced
  // only after a successful replay (markReplayOutputs). A GENERATOR operand
  // without a generator fails by name — no silent stale draws.
  const size_t bindingsBefore = runtimeStateBindings_.size();
  if (!dispatch.runtimeState.empty()) {
    // The words are copied ahead of the dispatch's first stage command and
    // bound to every one of its stage commands.
    const uint32_t commandIndex = static_cast<uint32_t>(firstCommand);
    RuntimeStateCommand command;
    command.commandIndex = commandIndex;
    command.dispatch = dispatch;
    command.slotIndex = slotIndex;
    command.liveGenerator = randomState;
    for (size_t state = 0; state < dispatch.runtimeState.size(); ++state) {
      const kernelspec::RuntimeStateContent content =
          kernelspec::runtimeStateContent(dispatch, state);
      const bool needsGenerator =
          content == kernelspec::RuntimeStateContent::GENERATOR;
      command.hasGenerator = command.hasGenerator || needsGenerator;
      if (needsGenerator && randomState == nullptr) {
        discardRuntimeStateBindingsFrom(bindingsBefore);
        pendingCommands_.resize(firstCommand);
        lastRecordFailureReason_ =
            "levelzero_generator_unbound: slot " + std::to_string(slotIndex) +
            " op '" + described.opName +
            "' declares GENERATOR runtime-state content but no "
            "RandomGenerator was passed";
        DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordSlotProgram: %s",
                 lastRecordFailureReason_.c_str());
        return false;
      }
      const std::vector<uint8_t> words = kernelspec::runtimeStateBytes(
          dispatch, state, needsGenerator ? randomState : nullptr,
          described.iArgs, described.tArgs);
      const kernelspec::SlotOperand& operand = dispatch.runtimeState[state];
      const size_t expected = static_cast<size_t>(operand.elements()) *
                              DataTypeUtils::sizeOfElement(operand.type);
      if (words.empty() || words.size() != expected) {
        discardRuntimeStateBindingsFrom(bindingsBefore);
        pendingCommands_.resize(firstCommand);
        lastRecordFailureReason_ =
            "levelzero_runtime_state_size_mismatch: operand " +
            std::to_string(state) + " holds " + std::to_string(words.size()) +
            " bytes; its shape takes " + std::to_string(expected);
        DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordSlotProgram: %s",
                 lastRecordFailureReason_.c_str());
        return false;
      }
      if (context_ == nullptr || device_ == nullptr) {
        discardRuntimeStateBindingsFrom(bindingsBefore);
        pendingCommands_.resize(firstCommand);
        lastRecordFailureReason_ = "levelzero_context_uninitialized";
        return false;
      }
      ze_device_mem_alloc_desc_t deviceDesc = {};
      deviceDesc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
      deviceDesc.ordinal = 0;
      void* deviceWords = nullptr;
      if (zeMemAllocDevice(context_, &deviceDesc, words.size(), 64, device_,
                           &deviceWords) != ZE_RESULT_SUCCESS ||
          deviceWords == nullptr) {
        discardRuntimeStateBindingsFrom(bindingsBefore);
        pendingCommands_.resize(firstCommand);
        lastRecordFailureReason_ =
            "levelzero_runtime_state_device_alloc_failed";
        DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordSlotProgram: device "
                 "word allocation failed (opName=%s)",
                 described.opName.c_str());
        return false;
      }
      ze_host_mem_alloc_desc_t hostDesc = {};
      hostDesc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
      hostDesc.flags = 0;
      void* hostWords = nullptr;
      if (zeMemAllocHost(context_, &hostDesc, words.size(), 64, &hostWords) !=
              ZE_RESULT_SUCCESS ||
          hostWords == nullptr) {
        zeMemFree(context_, deviceWords);
        discardRuntimeStateBindingsFrom(bindingsBefore);
        pendingCommands_.resize(firstCommand);
        lastRecordFailureReason_ = "levelzero_runtime_state_host_alloc_failed";
        DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordSlotProgram: host "
                 "staging allocation failed (opName=%s)",
                 described.opName.c_str());
        return false;
      }
      std::memcpy(hostWords, words.data(), words.size());
      RuntimeStateBinding binding;
      binding.commandIndex = commandIndex;
      binding.commandCount = stageCommands;
      binding.argIndex = static_cast<uint32_t>(described.inputs.size() + state);
      binding.operandOrdinal = state;
      binding.deviceWords = deviceWords;
      binding.hostStaging = hostWords;
      binding.bytes = static_cast<uint32_t>(words.size());
      runtimeStateBindings_.push_back(binding);
    }
    runtimeStateCommands_.push_back(std::move(command));
    runtimeStatePending_ = true;
  }

  ProgramOperandBinding operands;
  operands.programId = programId;
  operands.slotIndex = slotIndex;
  operands.commandIndex = static_cast<uint32_t>(firstCommand);
  operands.commandCount = stageCommands;
  operands.stateCount = static_cast<uint32_t>(dispatch.runtimeState.size());
  if (numInputs > 0) operands.inputs.assign(inputs, inputs + numInputs);
  if (numOutputs > 0) operands.outputs.assign(outputs, outputs + numOutputs);
  operands.inputDescriptors = described.inputs;
  operands.outputDescriptors = described.outputs;
  // Plan origin tags (ADR-0141-style, VulkanSegmentRecorder::recordOp's
  // slot.wiring reading): "-(source+1)" selects externalInputs[], ">=0"
  // selects internalSlotOutputs[] -- so refreshRuntimeStateValues() can
  // re-resolve each operand's LIVE array every later replay instead of
  // trusting the NDArray* retained above, which can dangle once this call
  // returns (a plan-cache checkout replayed under a different owner; a
  // view-producer output sharing a closed caller array's storage).
  operands.inputExternalIndex.assign(static_cast<size_t>(numInputs), -1);
  operands.inputInternalSlotIndex.assign(static_cast<size_t>(numInputs), -1);
  for (int i = 0; i < numInputs; ++i) {
    const int source = inputSourceIndices != nullptr ? inputSourceIndices[i] : -1;
    if (source >= 0) operands.inputInternalSlotIndex[static_cast<size_t>(i)] = source;
    else if (inputSourceIndices != nullptr) operands.inputExternalIndex[static_cast<size_t>(i)] = -(source + 1);
  }
  operands.outputInternalSlotIndex.assign(static_cast<size_t>(numOutputs), -1);
  for (int k = 0; k < numOutputs; ++k) {
    if (outputSlotIndices != nullptr) operands.outputInternalSlotIndex[static_cast<size_t>(k)] = outputSlotIndices[k];
  }
  for (NDArray* array : operands.inputs) {
    if (array == nullptr || array->dataBuffer() == nullptr ||
        array->dataBuffer()->isClosed() || array->isEmpty()) {
      pendingCommands_.resize(firstCommand);
      lastRecordFailureReason_ =
          "levelzero_input_operand_storage_unavailable: slot " +
          std::to_string(slotIndex);
      discardRuntimeStateBindingsFrom(bindingsBefore);
      return false;
    }
    // The Level Zero chip's DataBuffers are host-only: the argument is the device copy of the buffer's whole
    // base range, read by the kernels.
    const size_t inputBytes = static_cast<size_t>(array->dataBuffer()->getLenInBytes());
    void* inputCopy = nullptr;
    const std::string unmirrored = operandMirrors_.mirror(array->dataBuffer()->primary(), inputBytes,
                                                          LevelZeroBufferMirrors::Access::READ, &inputCopy);
    if (!unmirrored.empty()) {
      pendingCommands_.resize(firstCommand);
      lastRecordFailureReason_ =
          "levelzero_input_operand_mirror_failed: slot " + std::to_string(slotIndex) + ": " + unmirrored;
      discardRuntimeStateBindingsFrom(bindingsBefore);
      return false;
    }
    operands.inputAddresses.push_back(inputCopy);
    operands.inputByteLengths.push_back(inputBytes);
  }
  for (NDArray* array : operands.outputs) {
    if (array == nullptr || array->dataBuffer() == nullptr ||
        array->dataBuffer()->isClosed() || array->isEmpty()) {
      pendingCommands_.resize(firstCommand);
      lastRecordFailureReason_ =
          "levelzero_output_operand_storage_unavailable: slot " +
          std::to_string(slotIndex);
      discardRuntimeStateBindingsFrom(bindingsBefore);
      return false;
    }
    // READ_WRITE: the kernels may write only the operand's view (or scatter into it), so the copy carries the
    // buffer's current bytes in and every byte back out; bytes the kernels leave alone return unchanged.
    const size_t outputBytes = static_cast<size_t>(array->dataBuffer()->getLenInBytes());
    void* outputCopy = nullptr;
    const std::string unmirrored = operandMirrors_.mirror(array->dataBuffer()->primary(), outputBytes,
                                                          LevelZeroBufferMirrors::Access::READ_WRITE, &outputCopy);
    if (!unmirrored.empty()) {
      pendingCommands_.resize(firstCommand);
      lastRecordFailureReason_ =
          "levelzero_output_operand_mirror_failed: slot " + std::to_string(slotIndex) + ": " + unmirrored;
      discardRuntimeStateBindingsFrom(bindingsBefore);
      return false;
    }
    operands.outputAddresses.push_back(outputCopy);
    operands.outputByteLengths.push_back(outputBytes);
  }

  // Operand element-offset table (ADR-0141 "runtime operand offsets"): one
  // little-endian i64 per DispatchKernel argument above -- inputs, then
  // RUNTIME_STATE (always 0; its recorder-owned buffer is always addressed
  // from element 0), then outputs -- exactly LevelZeroKernelProducer.cpp's
  // makeStageCarrier argument order. The device copy bound above mirrors the
  // DataBuffer's own BASE range (primary(), never shifted to a view's base), so this
  // table is what actually locates each operand's current view; it is
  // staged into a recorder-owned buffer rather than baked into the compiled
  // module, so a KV-cache slice whose offset moves every decode step is
  // never a reason to recompile. Every entry is refreshed from the SAME
  // retained NDArray* ahead of every later replay (refreshRuntimeStateValues).
  if (context_ == nullptr || device_ == nullptr) {
    pendingCommands_.resize(firstCommand);
    discardRuntimeStateBindingsFrom(bindingsBefore);
    lastRecordFailureReason_ = "levelzero_context_uninitialized";
    return false;
  }
  const uint32_t offsetEntries =
      static_cast<uint32_t>(numInputs) + operands.stateCount + static_cast<uint32_t>(numOutputs);
  const size_t offsetTableBytes = static_cast<size_t>(offsetEntries) * sizeof(int64_t);
  std::vector<uint8_t> offsetHostBytes(offsetTableBytes, 0);
  {
    size_t index = 0;
    for (NDArray* array : operands.inputs) {
      const int64_t value = static_cast<int64_t>(array->offset());
      std::memcpy(offsetHostBytes.data() + index * sizeof(int64_t), &value, sizeof(int64_t));
      ++index;
    }
    index += operands.stateCount;
    for (NDArray* array : operands.outputs) {
      const int64_t value = static_cast<int64_t>(array->offset());
      std::memcpy(offsetHostBytes.data() + index * sizeof(int64_t), &value, sizeof(int64_t));
      ++index;
    }
  }
  ze_device_mem_alloc_desc_t offsetDeviceDesc = {};
  offsetDeviceDesc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  offsetDeviceDesc.ordinal = 0;
  void* offsetDeviceWords = nullptr;
  if (zeMemAllocDevice(context_, &offsetDeviceDesc, offsetTableBytes, 64, device_, &offsetDeviceWords) !=
          ZE_RESULT_SUCCESS ||
      offsetDeviceWords == nullptr) {
    pendingCommands_.resize(firstCommand);
    discardRuntimeStateBindingsFrom(bindingsBefore);
    lastRecordFailureReason_ = "levelzero_offset_table_device_alloc_failed";
    DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordSlotProgram: %s (opName=%s)",
             lastRecordFailureReason_.c_str(), described.opName.c_str());
    return false;
  }
  ze_host_mem_alloc_desc_t offsetHostDesc = {};
  offsetHostDesc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
  offsetHostDesc.flags = 0;
  void* offsetHostWords = nullptr;
  if (zeMemAllocHost(context_, &offsetHostDesc, offsetTableBytes, 64, &offsetHostWords) != ZE_RESULT_SUCCESS ||
      offsetHostWords == nullptr) {
    zeMemFree(context_, offsetDeviceWords);
    pendingCommands_.resize(firstCommand);
    discardRuntimeStateBindingsFrom(bindingsBefore);
    lastRecordFailureReason_ = "levelzero_offset_table_host_alloc_failed";
    DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordSlotProgram: %s (opName=%s)",
             lastRecordFailureReason_.c_str(), described.opName.c_str());
    return false;
  }
  std::memcpy(offsetHostWords, offsetHostBytes.data(), offsetTableBytes);
  operands.offsetTableDeviceWords = offsetDeviceWords;
  operands.offsetTableHostStaging = offsetHostWords;
  operands.offsetTableBytes = static_cast<uint32_t>(offsetTableBytes);
  // The record-time offsets above are valid for the first replay; a later
  // replay requires refreshRuntimeStateValues() to re-arm this gate, exactly
  // as runtimeStatePending_ already does for RUNTIME_STATE words.
  operandOffsetPending_ = true;
  for (size_t s = firstCommand; s < firstCommand + stageCommands; ++s)
    pendingCommands_[s].argumentsBound = true;

  programOperandBindings_.push_back(std::move(operands));
  DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordSlotProgram: staged %u KERNEL "
           "stage command(s) program=%llu (opName=%s, pending=%d)",
           stageCommands, static_cast<unsigned long long>(programId),
           described.opName.c_str(), static_cast<int>(pendingCommands_.size()));
  return true;
}

bool LevelZeroReplayHandle::recordBarrier() {
  lastRecordFailureReason_.clear();
  if (state_ != ReplayState::CAPTURING) {
    lastRecordFailureReason_ = "levelzero_not_capturing";
    DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordBarrier: not capturing");
    return false;
  }

  PendingCommand cmd;
  cmd.kind = PendingCommand::Kind::BARRIER;
  pendingCommands_.push_back(cmd);
  DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordBarrier: staged (pending=%d)",
           static_cast<int>(pendingCommands_.size()));
  return true;
}

void LevelZeroReplayHandle::putProgramKernel(uint64_t programId, int stageIndex,
                                             ze_kernel_handle_t kernel) {
  const uint64_t key = stageKernelKey(programId, stageIndex);
  if (kernel == nullptr) {
    // Unproduce: drop the binding so a later commit fails honestly instead of
    // replaying a stale kernel. Owned artifacts remain alive until cleanup,
    // after any captured command list that may reference them is destroyed.
    programKernelCache_.erase(key);
    DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::putProgramKernel: producer "
             "withdrew kernel for program %llu stage %d",
             static_cast<unsigned long long>(programId), stageIndex);
    return;
  }
  programKernelCache_[key] = kernel;
  DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::putProgramKernel: producer bound "
           "kernel %p to program %llu stage %d",
           reinterpret_cast<void*>(kernel),
           static_cast<unsigned long long>(programId), stageIndex);
}

#if defined(HAVE_MLIR) && HAVE_MLIR
bool LevelZeroReplayHandle::setSpirvTargetProfile(
    const std::string& canonicalDeviceId,
    const kernelspec::SpirvTargetProfile& profile) {
  if ((state_ != ReplayState::EMPTY && state_ != ReplayState::ERRORED) ||
      canonicalDeviceId.empty() ||
      profile.flavor != kernelspec::SpirvFlavor::KERNEL) {
    lastRecordFailureReason_ =
        "levelzero_spirv_profile_requires_canonical_device_and_kernel_flavor";
    return false;
  }
  spirvProfileDeviceId_ = canonicalDeviceId;
  spirvTargetProfile_ = profile;
  hasSpirvTargetProfile_ = true;
  return true;
}

bool LevelZeroReplayHandle::spirvTargetReceiptCovers(const std::string& canonicalDeviceId) const {
  return hasSpirvTargetProfile_ && spirvProfileDeviceId_ == canonicalDeviceId &&
         spirvTargetProfile_.flavor == kernelspec::SpirvFlavor::KERNEL;
}

std::string LevelZeroReplayHandle::spirvTargetReceiptReport(int deviceOrdinal,
                                                            const std::string& canonicalDeviceId) {
  LevelZeroReplayHandle handle(deviceOrdinal);
  const bool initialized = handle.initDevice();
  if (!handle.hasSpirvTargetProfile_) {
    const std::string why =
        handle.lastRecordFailureReason_.empty()
            ? std::string("levelzero_device_init_failed: the device, context or queue could not be created "
                          "(the EXECUTE DSP diagnostics name the call)")
            : handle.lastRecordFailureReason_;
    return "receipt=unbound receiptReason=" + why;
  }

  // The device's own statement of the SPIR-V version it accepts, read here directly rather than through the producer
  // that resolved the bound target, so the two spellings below agree only when the binding is right.
  std::string deviceSpirv = "unavailable";
  ze_device_module_properties_t moduleProps = {};
  moduleProps.stype = ZE_STRUCTURE_TYPE_DEVICE_MODULE_PROPERTIES;
  if (zeDeviceGetModuleProperties(handle.device_, &moduleProps) == ZE_RESULT_SUCCESS) {
    deviceSpirv = "v" + std::to_string(ZE_MAJOR_VERSION(moduleProps.spirvVersionSupported)) + "." +
                  std::to_string(ZE_MINOR_VERSION(moduleProps.spirvVersionSupported));
  }
  const std::string boundSpirv = mlir::spirv::stringifyVersion(handle.spirvTargetProfile_.version).str();
  const bool gateOpen = handle.spirvTargetReceiptCovers(canonicalDeviceId);

  std::string report = std::string("receipt=bound deviceInit=") + (initialized ? "ok" : "failed") +
                       " receiptDeviceId=" + handle.spirvProfileDeviceId_ + " receiptFlavor=" +
                       (handle.spirvTargetProfile_.flavor == kernelspec::SpirvFlavor::KERNEL ? "KERNEL" : "SHADER") +
                       " receiptSpirv=" + boundSpirv + " deviceSpirv=" + deviceSpirv +
                       " receiptGate=" + (gateOpen ? "open" : "closed");
  if (!gateOpen) report += std::string(" receiptReason=") + kSpirvTargetReceiptUnavailable;
  return report;
}

bool LevelZeroReplayHandle::putProgramArtifact(
    uint64_t programId, int stageIndex, LevelZeroKernelArtifact* artifact) {
  const uint64_t key = stageKernelKey(programId, stageIndex);
  if (state_ != ReplayState::CAPTURING || context_ == nullptr ||
      artifact == nullptr || artifact->kernel() == nullptr ||
      artifact->module() == nullptr) {
    lastRecordFailureReason_ = "levelzero_invalid_owned_kernel_artifact";
    return false;
  }
  if (programKernelCache_.find(key) != programKernelCache_.end() ||
      ownedProgramArtifacts_.find(key) != ownedProgramArtifacts_.end()) {
    lastRecordFailureReason_ =
        "levelzero_kernel_artifact_already_bound_for_program_stage";
    return false;
  }
  const auto owned = ownedProgramArtifacts_.emplace(key, artifact);
  if (!owned.second) {
    lastRecordFailureReason_ =
        "levelzero_kernel_artifact_already_bound_for_program_stage";
    return false;
  }
  const auto cached = programKernelCache_.emplace(key, artifact->kernel());
  if (!cached.second) {
    ownedProgramArtifacts_.erase(owned.first);
    lastRecordFailureReason_ =
        "levelzero_kernel_artifact_already_bound_for_program_stage";
    return false;
  }
  DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::putProgramArtifact: retained owned "
           "module/kernel for program %llu stage %d",
           static_cast<unsigned long long>(programId), stageIndex);
  return true;
}

LevelZeroKernelArtifact* LevelZeroReplayHandle::takeProgramArtifact(
    uint64_t programId, int stageIndex) {
  if ((state_ != ReplayState::EMPTY && state_ != ReplayState::ERRORED) ||
      cmdList_ != nullptr || cmdQueue_ != nullptr)
    return nullptr;
  const uint64_t key = stageKernelKey(programId, stageIndex);
  programKernelCache_.erase(key);
  auto it = ownedProgramArtifacts_.find(key);
  if (it == ownedProgramArtifacts_.end()) return nullptr;
  LevelZeroKernelArtifact* artifact = it->second;
  ownedProgramArtifacts_.erase(it);
  return artifact;
}
#endif

bool LevelZeroReplayHandle::recordMemcpy(void* dst, const void* src, size_t bytes) {
  lastRecordFailureReason_.clear();
  if (state_ != ReplayState::CAPTURING) {
    lastRecordFailureReason_ = "levelzero_not_capturing";
    DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordMemcpy: not capturing");
    return false;
  }

  if (dst == nullptr || src == nullptr || bytes == 0) {
    lastRecordFailureReason_ = "levelzero_memcpy_invalid_args";
    DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordMemcpy: null ptr or zero "
             "bytes (dst=%p src=%p bytes=%zu)", dst, src, bytes);
    return false;
  }

  PendingCommand cmd;
  cmd.kind = PendingCommand::Kind::MEMCPY;
  cmd.dst = dst;
  cmd.src = src;
  cmd.bytes = bytes;
  pendingCommands_.push_back(cmd);
  DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordMemcpy: staged %zu bytes "
           "(pending=%d)", bytes, static_cast<int>(pendingCommands_.size()));
  return true;
}

bool LevelZeroReplayHandle::commitPendingCommands() {
  if (pendingCommands_.empty()) {
    // An empty recording is valid (Vulkan's deliberate no-op); only the
    // completion signal is appended by the caller.
    return true;
  }

  // Every operand mirror the recorded kernels read, staging -> device, behind one barrier.
  {
    const std::string uploadFailure = operandMirrors_.appendUploads(cmdList_);
    if (!uploadFailure.empty()) {
      lastRecordFailureReason_ = "levelzero_operand_upload_failed: " + uploadFailure;
      DSP_DIAG(EXECUTE, "LevelZeroReplayHandle: %s", lastRecordFailureReason_.c_str());
      return false;
    }
  }

  for (size_t commandIndex = 0; commandIndex < pendingCommands_.size();
       ++commandIndex) {
    const PendingCommand& cmd = pendingCommands_[commandIndex];
    switch (cmd.kind) {
      case PendingCommand::Kind::BARRIER: {
        // Device-scope barrier over a zero-size range: Level Zero treats a
        // zero-length range as a full memory-ranges barrier.
        L0_CHECK(zeCommandListAppendMemoryRangesBarrier(cmdList_, 0, nullptr,
                                                        nullptr, nullptr, 0,
                                                        nullptr));
        break;
      }
      case PendingCommand::Kind::MEMCPY: {
        // cmdList_ is not in-order (beginCapture creates it with flags = 0):
        // Level Zero runs commands appended without a barrier or event
        // concurrently, so every staged command sits behind a barrier before
        // the next one may consume what it wrote (the same discipline
        // TritonGraphBackend_levelzero.cpp's window submission follows).
        L0_CHECK(zeCommandListAppendMemoryCopy(cmdList_, cmd.dst, cmd.src,
                                               cmd.bytes, nullptr, 0, nullptr));
        L0_CHECK(zeCommandListAppendBarrier(cmdList_, nullptr, 0, nullptr));
        break;
      }
      case PendingCommand::Kind::KERNEL: {
        if (!cmd.argumentsBound) {
          lastRecordFailureReason_ =
              "levelzero_kernel_argument_abi_unbound: the compiled module has no complete live tensor, runtime-state, scratch, and offset-table binding owner";
          DSP_DIAG(EXECUTE, "LevelZeroReplayHandle: refusing to launch program %llu stage %d without complete argument ownership",
                   static_cast<unsigned long long>(cmd.programId), cmd.stageIndex);
          return false;
        }
        auto it = programKernelCache_.find(stageKernelKey(cmd.programId, cmd.stageIndex));
        ze_kernel_handle_t kernel =
            (it != programKernelCache_.end()) ? it->second : nullptr;
        if (kernel == nullptr) {
          // Transactional: the program was admitted and staged by identity,
          // but no producer has put this stage's ze_kernel yet (no L0
          // runtime on this host). Publish nothing rather than replay an
          // unbound command.
          DSP_DIAG(EXECUTE, "LevelZeroReplayHandle: commit found no producer "
                   "kernel for program %llu stage %d (putProgramKernel fills "
                   "it when a Level Zero runtime exists)",
                   static_cast<unsigned long long>(cmd.programId), cmd.stageIndex);
          lastRecordFailureReason_ =
              "levelzero_no_kernel_producer: program " +
              std::to_string(static_cast<unsigned long long>(cmd.programId)) +
              " stage " + std::to_string(cmd.stageIndex) +
              " admitted on lane 'levelzero' but no ze_kernel was produced "
              "for it (LevelZeroReplayHandle::putProgramKernel)";
          return false;
        }
        // The operand binding this stage's tensor/offset-table arguments come
        // from: the ProgramOperandBinding recordSlotProgram() built for the
        // SAME call that staged this command (commandIndex falls inside its
        // [commandIndex, commandIndex+commandCount) range).
        // Non-const: commitPendingCommands() is also where each stage's
        // mutable command ID first becomes known (recordKernelLaunch()
        // below), and refreshRuntimeStateValues() needs that ID, recorded
        // here, to rebind this operand's tensor arguments on a later
        // replay (the command list is already sealed by then).
        ProgramOperandBinding* operands = nullptr;
        for (ProgramOperandBinding& candidate : programOperandBindings_) {
          if (commandIndex >= static_cast<size_t>(candidate.commandIndex) &&
              commandIndex < static_cast<size_t>(candidate.commandIndex) + candidate.commandCount) {
            operands = &candidate;
            break;
          }
        }
        if (operands == nullptr) {
          lastRecordFailureReason_ = "levelzero_kernel_operand_binding_missing: program " +
              std::to_string(static_cast<unsigned long long>(cmd.programId)) + " stage " +
              std::to_string(cmd.stageIndex);
          DSP_DIAG(EXECUTE, "LevelZeroReplayHandle: %s", lastRecordFailureReason_.c_str());
          return false;
        }
        L0_CHECK(zeKernelSetGroupSize(kernel, cmd.groupSizeX, 1, 1));
        ze_group_count_t groupCount = {};
        groupCount.groupCountX = cmd.groupCountX;
        groupCount.groupCountY = cmd.groupCountY;
        groupCount.groupCountZ = cmd.groupCountZ;
        uint64_t commandId = 0;
        // Tensor inputs/outputs: the DataBuffer base pointers
        // recordSlotProgram() captured. This bind is only a record-time
        // starting point, NOT a permanent guarantee -- unlike an internal
        // plan slot (which the DSP freeze/capture contract does pin for the
        // life of this capture), an EXTERNAL input's DataBuffer is supplied
        // fresh on every execute() call and an internal producer-slot
        // output can likewise be replaced between calls (a view-producer
        // output sharing a closed caller array's storage). Every operand
        // tagged with an origin (inputExternalIndex/inputInternalSlotIndex/
        // outputInternalSlotIndex, set just below from the slot's wiring)
        // is re-resolved against the CURRENT live array by
        // refreshRuntimeStateValues() ahead of every later replay, which
        // rebinds this exact argument index via
        // zeCommandListUpdateMutableCommandsExp when the address moved --
        // the same requirement VulkanSegmentRecorder::refreshExternalInputBindings
        // documents for Vulkan, Hexagon's HexagonReplayHandle tags for, and
        // TpuReplayHandle avoids by re-binding fresh every replay instead of
        // caching at all. Only each operand's VIEW position within a stable
        // buffer (not the buffer address itself) is carried by the
        // offset-table argument below.
        for (uint32_t i = 0; i < cmd.numInputs; ++i) {
          L0_CHECK(zeKernelSetArgumentValue(kernel, i, sizeof(void*), &operands->inputAddresses[i]));
        }
        for (uint32_t k = 0; k < cmd.numOutputs; ++k) {
          const uint32_t argIndex = cmd.numInputs + cmd.stateCount + k;
          L0_CHECK(zeKernelSetArgumentValue(kernel, argIndex, sizeof(void*), &operands->outputAddresses[k]));
        }
        // This stage's own scratch, in kernelspec::KernelStage::scratch order.
        for (size_t j = 0; j < cmd.scratchPointers.size(); ++j) {
          const uint32_t argIndex = cmd.numInputs + cmd.stateCount + cmd.numOutputs + static_cast<uint32_t>(j);
          L0_CHECK(zeKernelSetArgumentValue(kernel, argIndex, sizeof(void*), &cmd.scratchPointers[j]));
        }
        // Trailing operand element-offset table: one allocation per program,
        // copied host->device exactly once, ahead of the program's first
        // stage command (mirrors the RUNTIME_STATE copy below), then bound
        // at this stage's own trailing argument index (which varies with
        // this stage's own scratch count).
        // Copies this launch reads, appended ahead of it; a barrier separates
        // them from the launch (cmdList_ is not in-order).
        bool copiedAhead = false;
        if (commandIndex == static_cast<size_t>(operands->commandIndex)) {
          L0_CHECK(zeCommandListAppendMemoryCopy(cmdList_, operands->offsetTableDeviceWords,
                                                 operands->offsetTableHostStaging,
                                                 operands->offsetTableBytes, nullptr, 0, nullptr));
          copiedAhead = true;
        }
        {
          const uint32_t offsetArgIndex =
              cmd.numInputs + cmd.stateCount + cmd.numOutputs + cmd.scratchCount;
          L0_CHECK(zeKernelSetArgumentValue(kernel, offsetArgIndex, sizeof(void*),
                                            &operands->offsetTableDeviceWords));
        }
        // Hook #4: ordered runtime-state refresh — this replay's words are
        // copied host->device immediately ahead of the launch they feed
        // (command-list order), and the staged device buffer binds at the
        // central DispatchKernel ABI index (tensor inputs, then RUNTIME_STATE
        // operands — the order VulkanSegmentRecorder documents). Mutable
        // command lists capture kernel arguments per launch command, so each
        // drawing command carries its own words.
        // The words are copied once, ahead of the dispatch's first stage,
        // and bound to each of its stage commands.
        for (const RuntimeStateBinding& binding : runtimeStateBindings_) {
          if (binding.commandIndex != commandIndex) continue;
          L0_CHECK(zeCommandListAppendMemoryCopy(cmdList_, binding.deviceWords,
                                                 binding.hostStaging,
                                                 binding.bytes, nullptr, 0,
                                                 nullptr));
          copiedAhead = true;
        }
        for (const RuntimeStateBinding& binding : runtimeStateBindings_) {
          if (commandIndex < binding.commandIndex ||
              commandIndex >= static_cast<size_t>(binding.commandIndex) + binding.commandCount)
            continue;
          L0_CHECK(zeKernelSetArgumentValue(kernel, binding.argIndex,
                                            sizeof(void*),
                                            &binding.deviceWords));
        }
        // Same append path as direct native recording: tag the command with a
        // mutable command ID, append the launch, then keep the ID for
        // updateKernelArgs().
        if (copiedAhead) L0_CHECK(zeCommandListAppendBarrier(cmdList_, nullptr, 0, nullptr));
        if (!recordKernelLaunch(kernel, &groupCount, &commandId)) {
          return false;
        }
        committedCommandIds_.push_back(commandId);
        // Retained on the operand binding itself (stage order, parallel to
        // its [commandIndex, commandIndex+commandCount) range) so a later
        // refreshRuntimeStateValues() can rebind THIS stage's tensor
        // arguments without re-deriving which committedCommandIds_ entries
        // belong to which program/stage.
        operands->stageMutableCommandIds.push_back(commandId);
        // The next command (the next stage or round of this program, or a
        // later slot reading this one's outputs) runs only after this launch.
        L0_CHECK(zeCommandListAppendBarrier(cmdList_, nullptr, 0, nullptr));
        break;
      }
    }
  }
  // Every operand mirror the recorded kernels write, device -> staging, behind one barrier.
  const std::string downloadFailure = operandMirrors_.appendDownloads(cmdList_);
  if (!downloadFailure.empty()) {
    lastRecordFailureReason_ = "levelzero_operand_download_failed: " + downloadFailure;
    DSP_DIAG(EXECUTE, "LevelZeroReplayHandle: %s", lastRecordFailureReason_.c_str());
    return false;
  }
  return true;
}

// ── Runtime-state staging (hook #4, VulkanSegmentRecorder analog) ───────────

void LevelZeroReplayHandle::releaseRuntimeStateStaging() {
  if (context_ != nullptr) {
    for (RuntimeStateBinding& binding : runtimeStateBindings_) {
      if (binding.deviceWords != nullptr) zeMemFree(context_, binding.deviceWords);
      if (binding.hostStaging != nullptr) zeMemFree(context_, binding.hostStaging);
    }
  }
  runtimeStateBindings_.clear();
  runtimeStateCommands_.clear();
  runtimeStatePending_ = false;
  runtimeStateNeedsRecapture_ = false;
}

void LevelZeroReplayHandle::releaseProgramOperandBindings() {
  if (context_ != nullptr) {
    for (ProgramOperandBinding& operands : programOperandBindings_) {
      if (operands.offsetTableDeviceWords != nullptr) zeMemFree(context_, operands.offsetTableDeviceWords);
      if (operands.offsetTableHostStaging != nullptr) zeMemFree(context_, operands.offsetTableHostStaging);
    }
  }
  programOperandBindings_.clear();
  operandOffsetPending_ = false;
}

void LevelZeroReplayHandle::discardRuntimeStateBindingsFrom(size_t first) {
  if (context_ != nullptr) {
    for (size_t i = first; i < runtimeStateBindings_.size(); ++i) {
      if (runtimeStateBindings_[i].deviceWords != nullptr)
        zeMemFree(context_, runtimeStateBindings_[i].deviceWords);
      if (runtimeStateBindings_[i].hostStaging != nullptr)
        zeMemFree(context_, runtimeStateBindings_[i].hostStaging);
    }
  }
  runtimeStateBindings_.resize(first);
}

bool LevelZeroReplayHandle::refreshRuntimeStateValues(
    const RuntimeStateResolver& resolve,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** internalSlotOutputs, int numInternalSlotOutputs) {
  lastRecordFailureReason_.clear();
  runtimeStateNeedsRecapture_ = false;
  operandOffsetPending_ = false;

  const bool haveExternals = externalInputs != nullptr && numExternalInputs > 0;
  const bool haveInternals = internalSlotOutputs != nullptr && numInternalSlotOutputs > 0;

  // Each operand's mirror follows the operand's CURRENT host buffer (retarget): the device copy and every recorded
  // command stay, only the host side stageIn/stageOut copy moves. Untagged operands are re-checked through their
  // retained array too: a mirror written back into a buffer that was released would corrupt the heap.
  operandMirrors_.beginRetarget();
  auto retargetFailed = [&](const ProgramOperandBinding& operands, const char* role, size_t index,
                            const std::string& why) {
    runtimeStateNeedsRecapture_ = true;
    lastRecordFailureReason_ = "levelzero_operand_host_buffer_moved: program " +
                               std::to_string(static_cast<unsigned long long>(operands.programId)) + " slot " +
                               std::to_string(operands.slotIndex) + " " + role + " " + std::to_string(index) +
                               ": " + why;
    DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::refreshRuntimeStateValues: %s", lastRecordFailureReason_.c_str());
    return false;
  };

  // Operand tensor bindings + element-offset table, one pass
  // (VulkanSegmentRecorder::refreshExternalInputBindings' contract, folded
  // into the SAME per-replay pass as the offset-table refresh rather than a
  // second method/call site -- see this method's header doc). Each tagged
  // operand's inputExternalIndex/inputInternalSlotIndex/
  // outputInternalSlotIndex (set at recordSlotProgram() time) selects the
  // CURRENT live array out of externalInputs/internalSlotOutputs; an
  // untagged operand keeps the array/address recordSlotProgram() captured.
  for (ProgramOperandBinding& operands : programOperandBindings_) {
    for (size_t i = 0; i < operands.inputs.size(); ++i) {
      NDArray* current = operands.inputs[i];
      if (operands.inputExternalIndex[i] >= 0) {
        current = nullptr;
        if (haveExternals && operands.inputExternalIndex[i] < numExternalInputs)
          current = externalInputs[operands.inputExternalIndex[i]];
      } else if (operands.inputInternalSlotIndex[i] >= 0) {
        current = nullptr;
        if (haveInternals && operands.inputInternalSlotIndex[i] < numInternalSlotOutputs)
          current = internalSlotOutputs[operands.inputInternalSlotIndex[i]];
      }
      if (current == nullptr || current->dataBuffer() == nullptr ||
          current->dataBuffer()->isClosed() || current->isEmpty()) {
        runtimeStateNeedsRecapture_ = true;
        lastRecordFailureReason_ =
            "levelzero_operand_binding_refresh_failed: program " +
            std::to_string(static_cast<unsigned long long>(operands.programId)) +
            " slot " + std::to_string(operands.slotIndex) + " input " +
            std::to_string(i) + " now resolves to no live array";
        DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::refreshRuntimeStateValues: %s",
                 lastRecordFailureReason_.c_str());
        return false;
      }
      operands.inputs[i] = current;
      const std::string unbound = operandMirrors_.retarget(
          operands.inputAddresses[i], current->dataBuffer()->primary(),
          static_cast<size_t>(current->dataBuffer()->getLenInBytes()), LevelZeroBufferMirrors::Access::READ);
      if (!unbound.empty()) return retargetFailed(operands, "input", i, unbound);
    }
    for (size_t k = 0; k < operands.outputs.size(); ++k) {
      NDArray* current = operands.outputs[k];
      if (operands.outputInternalSlotIndex[k] >= 0) {
        current = nullptr;
        if (haveInternals && operands.outputInternalSlotIndex[k] < numInternalSlotOutputs)
          current = internalSlotOutputs[operands.outputInternalSlotIndex[k]];
      }
      if (current == nullptr || current->dataBuffer() == nullptr ||
          current->dataBuffer()->isClosed() || current->isEmpty()) {
        runtimeStateNeedsRecapture_ = true;
        lastRecordFailureReason_ =
            "levelzero_operand_binding_refresh_failed: program " +
            std::to_string(static_cast<unsigned long long>(operands.programId)) +
            " slot " + std::to_string(operands.slotIndex) + " output " +
            std::to_string(k) + " now resolves to no live array";
        DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::refreshRuntimeStateValues: %s",
                 lastRecordFailureReason_.c_str());
        return false;
      }
      operands.outputs[k] = current;
      const std::string unbound = operandMirrors_.retarget(
          operands.outputAddresses[k], current->dataBuffer()->primary(),
          static_cast<size_t>(current->dataBuffer()->getLenInBytes()), LevelZeroBufferMirrors::Access::READ_WRITE);
      if (!unbound.empty()) return retargetFailed(operands, "output", k, unbound);
    }

    // Element-offset table: re-read each (possibly just-refreshed) retained
    // NDArray*'s own current offset() -- never resolved through `resolve`,
    // since a view's position is a fact of the NDArray object, not a drawn
    // runtime-state value -- and copy it into the host staging
    // commitPendingCommands' device copy carries ahead of every launch.
    if (operands.offsetTableHostStaging == nullptr) continue;
    std::vector<int64_t> table(operands.offsetTableBytes / sizeof(int64_t), 0);
    size_t index = 0;
    for (NDArray* array : operands.inputs) table[index++] = static_cast<int64_t>(array->offset());
    index += operands.stateCount;
    for (NDArray* array : operands.outputs) table[index++] = static_cast<int64_t>(array->offset());
    std::memcpy(operands.offsetTableHostStaging, table.data(), table.size() * sizeof(int64_t));
  }
  {
    const std::string overlapping = operandMirrors_.endRetarget();
    if (!overlapping.empty()) {
      runtimeStateNeedsRecapture_ = true;
      lastRecordFailureReason_ = "levelzero_operand_host_buffer_moved: " + overlapping;
      DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::refreshRuntimeStateValues: %s", lastRecordFailureReason_.c_str());
      return false;
    }
  }

  operandOffsetPending_ = true;

  if (runtimeStateCommands_.empty()) return true;
  // Invalidate first: a failed partial refresh must never permit replay with
  // a mixture of this invocation's values and another owner's values
  // (Vulkan refreshRuntimeStateBindings contract).
  runtimeStatePending_ = false;
  pendingStaging_ = kernelspec::RuntimeStateStaging();
  for (RuntimeStateCommand& command : runtimeStateCommands_) {
    command.liveGenerator = nullptr;
  }

  // GENERATOR operands see an ordered copy advanced exactly as preceding
  // native consumers leave it, through the shared
  // kernelspec::RuntimeStateStaging policy (RuntimeStateStaging.h, the same
  // object Vulkan's VulkanSegmentRecorder::prepareReplayInputs uses):
  // consecutive drawing slots in one recording each draw from the state the
  // previous slot's advance left behind, without touching the live stream
  // mid-refresh. A complete refresh hands the staged copies to
  // pendingStaging_, which markReplayOutputs commits after a successful
  // replay; a failed refresh discards them.
  kernelspec::RuntimeStateStaging staging;
  std::vector<std::vector<uint8_t>> stagedBytes(runtimeStateBindings_.size());
  for (RuntimeStateCommand& command : runtimeStateCommands_) {
    RuntimeStateValues values;
    if (command.slotIndex < 0 || !resolve ||
        !resolve(command.slotIndex, command.hasGenerator, values) ||
        (command.hasGenerator && values.generator == nullptr)) {
      lastRecordFailureReason_ =
          "levelzero_runtime_state_unresolved: no live runtime-state values "
          "for recorded slot " + std::to_string(command.slotIndex);
      DSP_DIAG(EXECUTE, "LevelZeroReplayHandle: %s",
               lastRecordFailureReason_.c_str());
      return false;
    }
    const std::string drift = kernelspec::runtimeStateBindingRejection(
        command.dispatch, values.iArgs, values.tArgs);
    if (!drift.empty()) {
      lastRecordFailureReason_ = "levelzero_runtime_state_descriptor_drift: " + drift;
      // A source-class/policy change needs its own centrally canonicalized
      // artifact and descriptor ABI, never a reinterpretation of this one.
      runtimeStateNeedsRecapture_ = true;
      DSP_DIAG(EXECUTE, "LevelZeroReplayHandle: %s",
               lastRecordFailureReason_.c_str());
      return false;
    }
    if (command.hasGenerator) command.liveGenerator = values.generator;
    const auto operandBytes = staging.bind(command.dispatch, values.generator, values.iArgs, values.tArgs);
    for (const RuntimeStateBinding& binding : runtimeStateBindings_) {
      if (binding.commandIndex != command.commandIndex) continue;
      const std::vector<uint8_t>& words = operandBytes[binding.operandOrdinal];
      if (words.empty() || words.size() != binding.bytes) {
        lastRecordFailureReason_ =
            "levelzero_runtime_state_size_mismatch: operand " +
            std::to_string(binding.operandOrdinal) + " now holds " +
            std::to_string(words.size()) + " bytes; the capture staged " +
            std::to_string(binding.bytes);
        DSP_DIAG(EXECUTE, "LevelZeroReplayHandle: %s",
                 lastRecordFailureReason_.c_str());
        return false;
      }
      stagedBytes[&binding - runtimeStateBindings_.data()] = words;
    }
  }

  // Commit the refreshed words into the host staging the committed command
  // list copies before every drawing launch. The L0 context guarantees host
  // allocations are device-visible, so no additional device transfer runs
  // here.
  for (size_t b = 0; b < runtimeStateBindings_.size(); ++b) {
    const std::vector<uint8_t>& words = stagedBytes[b];
    if (words.empty() || words.size() != runtimeStateBindings_[b].bytes) {
      lastRecordFailureReason_ = "levelzero_runtime_state_refresh_incomplete";
      return false;
    }
    std::memcpy(runtimeStateBindings_[b].hostStaging, words.data(),
                words.size());
  }
  pendingStaging_ = std::move(staging);
  runtimeStatePending_ = true;
  return true;
}

void LevelZeroReplayHandle::markReplayOutputs() {
  // The operand element-offset gate always invalidates after a replay: the
  // next replay requires refreshRuntimeStateValues() to re-read each
  // operand's current offset(), exactly as runtimeStatePending_ requires a
  // fresh runtime-state refresh below.
  operandOffsetPending_ = false;
  if (!runtimeStatePending_) return;
  // Publish the generator copies refreshRuntimeStateValues staged and
  // advanced in record order, after the successful enqueue (Vulkan
  // markReplayOutputs contract).
  pendingStaging_.commit();
  pendingStaging_ = kernelspec::RuntimeStateStaging();
  for (RuntimeStateCommand& command : runtimeStateCommands_) command.liveGenerator = nullptr;
  runtimeStatePending_ = false;
}

bool LevelZeroReplayHandle::finalize() {
  if (state_ == ReplayState::READY) return true;  // Already finalized

  if (state_ != ReplayState::CAPTURED) {
    DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::finalize: not captured (state %d)",
             static_cast<int>(state_));
    return false;
  }

  // For Level Zero, zeCommandListClose() already seals the command list.
  // No additional finalization step is needed (unlike CUDA which requires
  // cudaGraphInstantiate after cudaStreamEndCapture). Just transition state.
  state_ = ReplayState::READY;

  DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::finalize: ready for replay "
           "(%d commands)", numCommands_);
  return true;
}

bool LevelZeroReplayHandle::replay(void* stream) {
  if (state_ != ReplayState::READY) {
    DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::replay: not ready (state %d)",
             static_cast<int>(state_));
    return false;
  }

  if (cmdList_ == nullptr || cmdQueue_ == nullptr || completionEvent_ == nullptr) {
    DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::replay: null handle(s)");
    state_ = ReplayState::ERRORED;
    return false;
  }

  // Fail closed on stale runtime-state staging: after each replay the
  // drawing words are invalid until refreshRuntimeStateValues() re-arms them
  // with the live generator/IArgs. Replaying them anyway would draw a stale
  // value.
  if (!runtimeStateCommands_.empty() && !runtimeStatePending_) {
    DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::replay: runtime-state staging "
             "is stale; refreshRuntimeStateValues must re-arm drawing words "
             "between replays");
    return false;
  }

  // Fail closed on stale operand element-offset staging the same way: a
  // view whose position moved since the last replay must be re-read by
  // refreshRuntimeStateValues() before this replay reuses the compiled
  // module's offset-table argument.
  if (!programOperandBindings_.empty() && !operandOffsetPending_) {
    DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::replay: operand element-offset "
             "staging is stale; refreshRuntimeStateValues must re-arm it "
             "between replays");
    return false;
  }

  // The operands' current host bytes into the USM staging the recorded uploads read.
  operandMirrors_.stageIn();

  // Reset the completion event before execution
  L0_CHECK(zeEventHostReset(completionEvent_));

  // Submit the command list to the queue
  L0_CHECK(zeCommandQueueExecuteCommandLists(cmdQueue_, 1, &cmdList_, nullptr));

  // Wait for completion on the host
  L0_CHECK(zeEventHostSynchronize(completionEvent_, UINT64_MAX));

  // What the kernels wrote (downloaded into staging by the recorded copies) back into the operands' host buffers.
  operandMirrors_.stageOut();

  replayCount_++;

  DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::replay: execution %d complete",
           replayCount_);
  return true;
}

// ── State & Statistics ──────────────────────────────────────────────────────

ReplayState LevelZeroReplayHandle::getState() const {
  return state_;
}

ReplayStatistics LevelZeroReplayHandle::getStatistics() const {
  ReplayStatistics stats;
  stats.numOperations = numCommands_;
  stats.numMemoryOps = 0;  // Not separately tracked for L0
  stats.estimatedMemory = captureWorkspaceBytes_;
  stats.captureTimeMs = 0.0;
  stats.lastReplayTimeMs = 0.0;
  stats.replayCount = replayCount_;
  return stats;
}

// ── Kernel Recording & Mutation ─────────────────────────────────────────────

bool LevelZeroReplayHandle::recordKernelLaunch(ze_kernel_handle_t kernel,
                                                const ze_group_count_t* launchArgs,
                                                uint64_t* outCommandId) {
  if (state_ != ReplayState::CAPTURING) {
    DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordKernelLaunch: not capturing");
    return false;
  }

  if (cmdList_ == nullptr || kernel == nullptr || launchArgs == nullptr || outCommandId == nullptr) {
    return false;
  }

  // Get the next mutable command ID before appending
  ze_mutable_command_id_exp_desc_t cmdIdDesc = {};
  cmdIdDesc.stype = ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_ID_EXP_DESC;
  cmdIdDesc.flags = ZE_MUTABLE_COMMAND_EXP_FLAG_KERNEL_ARGUMENTS |
                    ZE_MUTABLE_COMMAND_EXP_FLAG_GROUP_COUNT;

  L0_CHECK(zeCommandListGetNextCommandIdExp(cmdList_, &cmdIdDesc, outCommandId));

  // Append the kernel launch (no wait events, completion event is appended in endCapture)
  L0_CHECK(zeCommandListAppendLaunchKernel(cmdList_, kernel, launchArgs,
                                            nullptr, 0, nullptr));

  numCommands_++;
  DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::recordKernelLaunch: command %d, "
           "id=%" PRIu64 ", groups=[%u,%u,%u]",
           numCommands_, *outCommandId,
           launchArgs->groupCountX, launchArgs->groupCountY, launchArgs->groupCountZ);
  return true;
}

bool LevelZeroReplayHandle::updateKernelArgs(uint64_t commandId,
                                              ze_kernel_handle_t kernel,
                                              const ze_group_count_t* launchArgs) {
  if (state_ != ReplayState::READY) {
    DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::updateKernelArgs: not ready (state %d)",
             static_cast<int>(state_));
    return false;
  }

  if (cmdList_ == nullptr) {
    return false;
  }

  // Build the mutable command update descriptor
  ze_mutable_kernel_argument_exp_desc_t kernelArgDesc = {};
  kernelArgDesc.stype = ZE_STRUCTURE_TYPE_MUTABLE_KERNEL_ARGUMENT_EXP_DESC;
  kernelArgDesc.commandId = commandId;

  ze_mutable_group_count_exp_desc_t groupCountDesc = {};
  groupCountDesc.stype = ZE_STRUCTURE_TYPE_MUTABLE_GROUP_COUNT_EXP_DESC;
  groupCountDesc.commandId = commandId;
  groupCountDesc.pGroupCount = launchArgs;

  // Build the mutable command update descriptor. Per this SDK revision the
  // updates chain through pNext: every ze_mutable_*_exp_desc_t carries its
  // own commandId, and the list descriptor itself has no count field.
  ze_mutable_commands_exp_desc_t mutableCmdsDesc = {};
  mutableCmdsDesc.stype = ZE_STRUCTURE_TYPE_MUTABLE_COMMANDS_EXP_DESC;
  mutableCmdsDesc.flags = 0;

  if (kernel != nullptr) {
    // Chain: kernel argument update -> group count update (when provided).
    mutableCmdsDesc.pNext = &kernelArgDesc;
    if (launchArgs != nullptr) {
      kernelArgDesc.pNext = &groupCountDesc;
    }
  } else if (launchArgs != nullptr) {
    // Only update group count.
    mutableCmdsDesc.pNext = &groupCountDesc;
  } else {
    // Nothing to update.
    return true;
  }

  // Apply the mutations
  L0_CHECK(zeCommandListUpdateMutableCommandsExp(cmdList_, &mutableCmdsDesc));

  // Re-close the command list to seal it for the next execution
  L0_CHECK(zeCommandListClose(cmdList_));

  DSP_DIAG(EXECUTE, "LevelZeroReplayHandle::updateKernelArgs: updated command "
           "%" PRIu64, commandId);
  return true;
}

// ── Workspace Management ────────────────────────────────────────────────────

bool LevelZeroReplayHandle::allocateWorkspace(size_t bytes, int deviceId,
                                               void* registryPtr, int segIdx) {
  if (captureWorkspacePtr_ != nullptr) return true;  // Already allocated

  // Ensure device is initialized
  if (!initDevice()) return false;

  // Allocate device memory
  ze_device_mem_alloc_desc_t allocDesc = {};
  allocDesc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  allocDesc.ordinal = 0;

  void* ptr = nullptr;
  ze_result_t result = zeMemAllocDevice(context_, &allocDesc, bytes, 64, device_, &ptr);
  if (result != ZE_RESULT_SUCCESS || ptr == nullptr) {
    DSP_DIAG(MEMORY, "LevelZeroReplayHandle: workspace alloc failed (0x%x) for "
             "%zu bytes", static_cast<int>(result), bytes);
    return false;
  }

  captureWorkspacePtr_ = ptr;
  captureWorkspaceBytes_ = bytes;
  deviceAllocations_.push_back(ptr);

  DSP_DIAG(MEMORY, "LevelZeroReplayHandle: allocated %zuMB workspace on device %d",
           bytes / (1024 * 1024), deviceId);
  return true;
}

void LevelZeroReplayHandle::releaseWorkspace(void* registryPtr, int segIdx) {
  if (captureWorkspacePtr_ == nullptr) return;

  if (context_ != nullptr) {
    L0_CHECK_VOID(zeMemFree(context_, captureWorkspacePtr_));

    // Remove from device allocations tracking
    auto it = std::find(deviceAllocations_.begin(), deviceAllocations_.end(),
                        captureWorkspacePtr_);
    if (it != deviceAllocations_.end()) {
      deviceAllocations_.erase(it);
    }

    DSP_DIAG(MEMORY, "LevelZeroReplayHandle: released workspace");
  }

  captureWorkspacePtr_ = nullptr;
  captureWorkspaceBytes_ = 0;
}

void LevelZeroReplayHandle::freeHostPointers() {
  if (context_ == nullptr) {
    // Without a context we cannot free L0 host allocations.
    // Clear the tracking vectors — these are leaked if context was already
    // destroyed, but cleanup() destroys context last for this reason.
    capturedHostPtrs_.clear();
    hostAllocations_.clear();
    return;
  }

  for (auto* ptr : capturedHostPtrs_) {
    if (ptr != nullptr) {
      L0_CHECK_VOID(zeMemFree(context_, ptr));
    }
  }
  capturedHostPtrs_.clear();

  for (auto* ptr : hostAllocations_) {
    if (ptr != nullptr) {
      L0_CHECK_VOID(zeMemFree(context_, ptr));
    }
  }
  hostAllocations_.clear();
}

// ── Cleanup ─────────────────────────────────────────────────────────────────

void LevelZeroReplayHandle::cleanup() {
  // Free the runtime-state staging and operand element-offset tables while
  // the context is still alive.
  releaseRuntimeStateStaging();
  releaseProgramOperandBindings();
  operandMirrors_.clear();

  // Destroy in reverse creation order

  // Free device allocations (workspace was already handled, but safety net)
  if (context_ != nullptr) {
    for (auto* ptr : deviceAllocations_) {
      if (ptr != nullptr) {
        zeMemFree(context_, ptr);
      }
    }
    deviceAllocations_.clear();
  }

  if (completionEvent_ != nullptr) {
    zeEventDestroy(completionEvent_);
    completionEvent_ = nullptr;
  }

  if (eventPool_ != nullptr) {
    zeEventPoolDestroy(eventPool_);
    eventPool_ = nullptr;
  }

  if (cmdList_ != nullptr) {
    zeCommandListDestroy(cmdList_);
    cmdList_ = nullptr;
  }

  if (cmdQueue_ != nullptr) {
    zeCommandQueueDestroy(cmdQueue_);
    cmdQueue_ = nullptr;
  }

  // Modules and kernels outlive every command list/queue that may reference
  // them, and are released while their Level Zero context is still alive.
  programKernelCache_.clear();
#if defined(HAVE_MLIR) && HAVE_MLIR
  for (auto& entry : ownedProgramArtifacts_) delete entry.second;
  ownedProgramArtifacts_.clear();
#endif
  // Scratch workspace outlives every command list the same way: freed here,
  // not per-recording (programScratchCache_'s own doc comment).
  if (context_ != nullptr) {
    for (auto& entry : programScratchCache_) {
      if (entry.second != nullptr) zeMemFree(context_, entry.second);
    }
  }
  programScratchCache_.clear();
  programKeyOwners_.clear();

  // The context is the device runtime's, shared by every lane on the device: released here, never destroyed.
  context_ = nullptr;

  driver_ = nullptr;
  device_ = nullptr;
  computeQueueGroupOrdinal_ = -1;
  state_ = ReplayState::EMPTY;
  replayCount_ = 0;
  numCommands_ = 0;

  // Central recording state. Owned module/kernel artifacts were released
  // above; raw kernels registered through putProgramKernel remain borrowed.
  pendingCommands_.clear();
  committedCommandIds_.clear();
  lastRecordFailureReason_.clear();
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_LEVELZERO
