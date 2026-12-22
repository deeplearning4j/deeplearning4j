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

#if HAVE_ARMCOMPUTE

#include <array/DataTypeUtils.h>
#include <graph/cpu/AclGraphBackend.h>
#include <graph/cpu/AclKernelExprLane.h>
#include <system/common.h>
#include <graph/DspDiagnostics.h>
#include <graph/GraphBackendCommon.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/kernelspec/AclElements.h>
#include <graph/kernelspec/DeviceClassFacts.h>
#include <graph/kernelspec/ElidedOutputs.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/VendorDeviceApis.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <graph/kernelspec/VendorTensorLayoutSlot.h>
#include <graph/NativeRegionStaging.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/dispatch/RowDispatchSlot.h>
#include <helpers/shape.h>
#include <ops/declarable/platform/armcompute/ArmComputeVersionProvider.h>
#include <ops/declarable/platform/armcompute/armcomputeUtils.h>
#include <system/Environment.h>
#include <arm_compute/runtime/Scheduler.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
}  // namespace detail
namespace graph {

// Layout transport only: both buffers describe the same logical tensor.
// Framework buffer() is already view-offset adjusted. ACL dimensions/strides
// are reversed, and its padding/first-element offset belong to its own buffer.
// The array side's density is the central VendorTensorLayout rule (size-1
// axes carry any stride); the tensor side must be dense too for one memmove.
void copyAclTensorBytes(NDArray& array, arm_compute::Tensor& tensor, bool fromTensor) {
  if (array.lengthOf() == 0) return;
  const auto* info = tensor.info();
  const size_t width = array.sizeOfT();
  auto* arrayBase = static_cast<uint8_t*>(array.buffer());
  auto* tensorBase = tensor.buffer() + info->offset_first_element_in_bytes();
  bool tensorDense = !info->has_padding();
  size_t expectedBytes = info->element_size();
  for (size_t d = 0; tensorDense && d < info->num_dimensions(); ++d) {
    if (info->dimension(d) > 1 && info->strides_in_bytes()[d] != expectedBytes) tensorDense = false;
    expectedBytes *= info->dimension(d);
  }
  if (isDenseCOrderOperand(&array) && tensorDense) {
    if (fromTensor) std::memmove(arrayBase, tensorBase, array.lengthOf() * width);
    else std::memmove(tensorBase, arrayBase, array.lengthOf() * width);
    return;
  }
  const auto allocation = reinterpret_cast<uintptr_t>(array.dataBuffer()->primary());
  const auto vendor = reinterpret_cast<uintptr_t>(tensor.buffer());
  const bool overlaps = fromTensor && vendor >= allocation &&
      vendor - allocation < array.dataBuffer()->getLenInBytes();
  // Row-contiguous fast path: ACL padding lives between rows/slices while the
  // innermost dimension (ACL axis 0 = NDArray last axis) stays element-contiguous.
  // Copy whole rows with one memcpy instead of per-element div/mod coordinate math.
  const int rank = array.rankOf();
  if (!overlaps && rank >= 1 && isDenseCOrderOperand(&array) &&
      info->strides_in_bytes()[0] == width) {
    const LongType innerLen = array.sizeAt(rank - 1);
    const size_t rowBytes = static_cast<size_t>(innerLen) * width;
    const LongType numRows = innerLen > 0 ? (array.lengthOf() / innerLen) : 0;
    if (rank == 1) {
      if (fromTensor) std::memcpy(arrayBase, tensorBase, rowBytes);
      else std::memcpy(tensorBase, arrayBase, rowBytes);
      return;
    }
    for (LongType row = 0; row < numRows; ++row) {
      LongType rest = row;
      size_t tensorOffset = 0;
      for (int d = rank - 2; d >= 0; --d) {
        const LongType coord = rest % array.sizeAt(d);
        rest /= array.sizeAt(d);
        tensorOffset += static_cast<size_t>(coord) * info->strides_in_bytes()[rank - 1 - d];
      }
      uint8_t* arrRow = arrayBase + static_cast<size_t>(row) * rowBytes;
      uint8_t* tenRow = tensorBase + tensorOffset;
      if (fromTensor) std::memcpy(arrRow, tenRow, rowBytes);
      else std::memcpy(tenRow, arrRow, rowBytes);
    }
    return;
  }
  std::vector<uint8_t> snapshot;
  if (overlaps) snapshot.resize(static_cast<size_t>(array.lengthOf()) * width);
  for (LongType linear = 0; linear < array.lengthOf(); ++linear) {
    LongType rest = linear;
    LongType arrayOffset = 0;
    size_t tensorOffset = 0;
    for (int d = array.rankOf() - 1; d >= 0; --d) {
      const LongType coordinate = rest % array.sizeAt(d);
      rest /= array.sizeAt(d);
      arrayOffset += coordinate * array.stridesOf()[d];
      tensorOffset += static_cast<size_t>(coordinate) * info->strides_in_bytes()[array.rankOf() - 1 - d];
    }
    if (overlaps) std::memcpy(snapshot.data() + static_cast<size_t>(linear) * width, tensorBase + tensorOffset, width);
    else if (fromTensor) std::memcpy(arrayBase + arrayOffset * static_cast<LongType>(width), tensorBase + tensorOffset, width);
    else std::memcpy(tensorBase + tensorOffset, arrayBase + arrayOffset * static_cast<LongType>(width), width);
  }
  // An output view may overlap a forwarded input. Gather all source bytes
  // before scattering any destination byte; no view order can erase a source.
  if (overlaps) {
    for (LongType linear = 0; linear < array.lengthOf(); ++linear) {
      LongType rest = linear, offset = 0;
      for (int d = array.rankOf() - 1; d >= 0; --d) {
        offset += (rest % array.sizeAt(d)) * array.stridesOf()[d];
        rest /= array.sizeAt(d);
      }
      std::memcpy(arrayBase + offset * static_cast<LongType>(width),
                  snapshot.data() + static_cast<size_t>(linear) * width, width);
    }
  }
}

namespace {

// isMatmulName/isMultiplyName (plain-matmul/add/multiply/activation name
// dispatch), isPlainMatmulContract, aclActivationParams,
// StagedAclGatherFunction, and CompiledAclInt64SubtractFunction were deleted
// (ADR-0141). The ADR-0141 addendum in RowDispatch.h deleted
// their eventual replacement too: AclGraphBackend no longer runs its own
// per-op/per-category admission at all. kernelLaneEngine() (below) routes
// every slot's admission through the inherited GraphBackend::canResolveSlot,
// which asks the central dispatcher (kernelLaneSlotRejection) whether this
// lane's registered tables translate the row's program; a row that does not
// -- gather/subtract's index reads, plain matmul/mmul, a name-keyed
// add/multiply/activation table -- runs native, decided centrally, never by
// a local switch. canFuseSegment/canResolveSegment (both now inherited from
// GraphBackend, not overridden here) loop canResolveSlot over the segment via
// the same central path, and that is the only gate
// GraphBackendResolver::resolveSegment uses before calling
// compileSegment/buildFunctions (GraphBackendResolver.h's admit() lambda), so
// no segment containing a gather, subtract, plain-matmul, or table-driven
// activation slot ever reaches buildFunctions. Their hand-written
// NEGather/NEGEMM/NEArithmeticAddition/NEPixelWiseMultiplication/
// NEActivationLayer dispatch in buildFunctions, and these two classes/three
// functions that only that dispatch called, were therefore unreachable and
// have been removed rather than left as dead fallback code.

}  // namespace

// ─── Singleton ──────────────────────────────────────────────────────────────

AclGraphBackend& AclGraphBackend::getInstance() {
  static AclGraphBackend* instance = nullptr;
  static std::once_flag initFlag;
  std::call_once(initFlag, []() {
    instance = new AclGraphBackend();
  });
  return *instance;
}

AclGraphBackend::AclGraphBackend() = default;
AclGraphBackend::~AclGraphBackend() { invalidateCache(); }

void AclGraphBackend::AclFunctionGroup::recordEvidence(kernelspec::CentralLaneEvidenceStage stage) {
  const auto bit = static_cast<uint8_t>(stage);
  if ((evidenceStages & bit) != 0) return;
  if (!valid || artifactId.empty()) THROW_EXCEPTION("ACL evidence requires a published valid artifact");
  for (const auto& member : centralMembers)
    kernelspec::recordCentralLaneEvidence(kernelspec::kEngineAcl, member.dispatch, stage, artifactId);
  evidenceStages |= bit;
}

std::string AclGraphBackend::AclFunctionGroup::refreshRuntimeOperands(const CentralMember& member,
                                                                    const NativeSlot& live,
                                                                    kernelspec::RuntimeStateStaging& staging) {
  if (member.runtimeOperands.empty()) return "";
  const auto liveIArgs = live.args.runtimeIArgs();
  const auto liveTArgs = live.args.runtimeTArgs();
  const std::string binding = kernelspec::runtimeStateBindingRejection(member.dispatch, liveIArgs, liveTArgs);
  if (!binding.empty()) return binding;
  if (kernelspec::runtimeStateMemberNeedsGenerator(member.dispatch) && live.runtimeRandomGenerator == nullptr)
    return "ACL generator operand has no live plan generator";
  // Staged through the shared kernelspec::RuntimeStateStaging policy
  // (RuntimeStateStaging.h): bytes come from a per-execution staged copy of
  // the live generator, never the live generator itself, and the caller
  // commits `staging` only after every function in the segment has run.
  const auto bytesByOperand = staging.bind(member.dispatch, live.runtimeRandomGenerator, liveIArgs, liveTArgs);
  for (size_t state = 0; state < member.runtimeOperands.size(); ++state) {
    const auto& bytes = bytesByOperand[state];
    const auto& tensor = member.runtimeOperands[state];
    const auto* info = tensor->info();
    const size_t expected = static_cast<size_t>(member.dispatch.runtimeState[state].elements()) * info->element_size();
    if (bytes.size() != expected || tensor->buffer() == nullptr)
      return "ACL runtime operand bytes differ from the central descriptor";
    // Runtime-state ABI tensors are dense vectors. Honor vendor padding.
    const size_t width = info->element_size();
    for (size_t element = 0; element < bytes.size() / width; ++element)
      std::memcpy(tensor->buffer() + info->offset_first_element_in_bytes() + element * info->strides_in_bytes()[0],
                  bytes.data() + element * width, width);
  }
  return "";
}

bool AclGraphBackend::AclFunctionGroup::matchesCompilationArguments(const NativeSlot* slots) const {
  if (slots == nullptr) return false;
  for (const auto& member : centralMembers) {
    const auto& live = slots[member.slotIndex];
    const auto& args = live.args;
    const auto& frozen = member.compilationDescriptor;
    if (live.ident.opHash != frozen.opHash || live.legacy.legacyOpType != frozen.legacyFamily ||
        live.legacy.legacyOpNum != frozen.legacyOpNum || args.numIArgs < 0 ||
        (args.numIArgs != 0 && args.iArgs == nullptr)) return false;
    if (kernelspec::compilationIArgs(member.dispatch, args.runtimeIArgs()) != frozen.iArgs) return false;
    if (args.numTArgs != static_cast<int>(frozen.tArgs.size()) ||
        (args.numTArgs != 0 && (args.tArgs == nullptr ||
         std::memcmp(args.tArgs, frozen.tArgs.data(), frozen.tArgs.size() * sizeof(double)) != 0))) return false;
    if (args.numBArgs != static_cast<int>(frozen.bArgs.size()) ||
        args.numDArgs != static_cast<int>(frozen.dArgs.size()) ||
        args.numSArgs != static_cast<int>(frozen.sArgs.size())) return false;
    for (int i = 0; i < args.numBArgs; ++i)
      if (args.bArgs == nullptr || static_cast<uint8_t>(args.bArgs[i]) != frozen.bArgs[i]) return false;
    for (int i = 0; i < args.numDArgs; ++i)
      if (args.dArgs == nullptr || args.dArgs[i] != frozen.dArgs[i]) return false;
    for (int i = 0; i < args.numSArgs; ++i)
      if (args.sArgs == nullptr || args.sArgs[i] != frozen.sArgs[i]) return false;
  }
  return true;
}

// ─── Availability ───────────────────────────────────────────────────────────

bool AclGraphBackend::isAvailable() const {
  return sd::ops::platforms::armcompute::ArmComputeVersionProvider::isAvailable();
}

bool AclGraphBackend::isResolvable(
    const GraphBackendRequest& request) const {
  // ARM Compute Library (libarm_compute.so) executes AOT-precompiled NEON
  // operator functions with no runtime JIT compilation, so it stays resolvable
  // when runtimeCompilationAllowed is false (matching NnapiGraphBackend).
  return request.executionMode == GraphExecutionMode::GEM_ARM_HYBRID ||
         request.executionMode == GraphExecutionMode::GEM_AUTO ||
         request.executionMode == GraphExecutionMode::GEM_PORTABLE_REPLAY;
}

int AclGraphBackend::resolutionPriority(
    const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_ARM_HYBRID ? 900 : 400;
}

// ─── Device profile (ADR-0141 addendum, RowDispatch.h /
// DeviceProfile.h): ACL is a KernelSpec lowering lane (kernelLaneEngine()
// below), so per-slot/per-segment admission now comes entirely from the
// inherited GraphBackend defaults (canResolveSlot/slotRejection/
// canResolveSegment/canFuseSegment and the inherited, NOT overridden here,
// slotDeviceProfile), which resolve this profile via
// kernelspec::findDeviceProfile(kernelLaneEngine(), slot.targetDeviceId) and
// then read it through kernelLaneSlotRejection/kernelLaneSegmentRejection --
// never a local capability check. The profile is registered exactly once,
// eagerly, below (namespace-scope static initialization, ACL's own
// capability-enumeration point), not lazily inside an admission query: a
// profile that only materialized the first time some slot happened to query
// it would be invisible to anything that walks the device-profile registry
// before that first query ever runs.
namespace {
kernelspec::DeviceProfile buildAclDeviceProfile() {
  using sd::ops::platforms::HelperCapability;
  const auto info = sd::ops::platforms::armcompute::ArmComputeVersionProvider::getInfo();
  const auto has = [&](HelperCapability bit) { return (info.capabilities & bit) != HelperCapability::NONE; };

  kernelspec::DeviceProfile profile;
  profile.engine = kernelspec::kEngineAcl;
  // The host has exactly one ACL/NEON device; an unplaced slot
  // (targetDeviceId -1) resolves through findDeviceProfile to
  // AffinityManager::currentDeviceId(), which is 0 on this host, so this
  // profile's ordinal must be 0, not the DeviceProfile default of -1 (a
  // negative ordinal is a coverage-sample marker, and registerDeviceProfile
  // throws if asked to register one as a real device).
  profile.ordinal = 0;
  profile.deviceId = has(HelperCapability::SVE2) ? "acl:neon+sve2"
                     : has(HelperCapability::SVE) ? "acl:neon+sve"
                                                   : "acl:neon";
  profile.acceleratorName = "ARM Compute Library (NEON)";
  // The capability facts are the NEON device class's
  // (kernelspec::applyAclNeonDeviceFacts, DeviceClassFacts.h), which the
  // canonical ACL samples apply too, with the runtime's ISA probes:
  //  - primitive-specific tuple admission lives in the registered lane tables;
  //    hardware BF16 capability alone does not imply a NEActivationLayer tuple;
  //  - storageTypes is the ACL tensor storage table, aclStorageTypes()
  //    (AclElements.h: exactly what aclStorageElements() maps), less HALF
  //    on a CPU without FP16 (applyAclNeonDeviceFacts), because
  //    DeviceProfile::holdsStorage (DeviceProfile.cpp) is what the device
  //    HOLDS: it rejects any slot operand whose type is absent from a
  //    non-empty storageTypes list (operandDeviceRejection,
  //    RowDispatchStages.cpp), independently of every lane's own
  //    covers()/holdsInputs()/holdsOutputs() declaration. Which of those
  //    types a row binds is the lane's own admission (aclLaneStorageDomain,
  //    holdsInputs()/holdsOutputs() in AclKernelExprLane.cpp), never a
  //    narrowing of this list beyond that one ISA fact. HALF and BFLOAT16
  //    are storage widths, never computeTypes: nativeFloatCompute resolves
  //    either to FLOAT32 compute before any lane's bindTypes runs, the same
  //    rule AclKernelExprLane.cpp's aclLaneComputes/AclLaneMetadata.cpp's
  //    aclLaneComputesMetadata document. BFLOAT16 widens through
  //    aclCastConvert's NEDepthConvertLayer-backed BFLOAT16 -> F32 leg
  //    (AclKernelExprLane.cpp);
  //  - BOOL (held as U8), INT8 and UINT8 are one byte (aclStorageTypes /
  //    aclStorageElements), so 8-bit storage holds: deviceTypeRejection requires
  //    STORAGE8 for every 8-bit storage type, BOOL included. The lane emits no
  //    int8 dot;
  //  - the typed primitive lane has no INT64 vendor arithmetic and no FP64;
  //  - aclTensorTable()'s CONTRACT entry (AclKernelExprLane.cpp) requires
  //    DeviceCapability::MATRIX_UNIT for tokenContract's arm_compute::NEGEMM,
  //    whose one type is FLOAT32 (AclLaneMetadata.cpp's dense contraction
  //    mapping). The matrix-unit types are the operand types that CONTRACT
  //    covers: FLOAT32, and HALF and BFLOAT16 widened to it and narrowed back
  //    (a covered type outside a non-empty matrixUnitTypes makes
  //    contractExpandsFor expand the contraction instead of emitting it).
  kernelspec::applyAclNeonDeviceFacts(
      profile, kernelspec::AclNeonIsa{has(HelperCapability::FLOAT16_COMPUTE), has(HelperCapability::BFLOAT16_COMPUTE),
                                      has(HelperCapability::INT8_COMPUTE)});
  profile.apis = kernelspec::aclDeviceApis(info.runtime.majorVersion, info.runtime.minorVersion);
  return profile;
}
const bool kAclDeviceProfileRegistered =
    kernelspec::registerDeviceProfile(kernelspec::kEngineAcl, buildAclDeviceProfile());
}  // namespace

// ─── Data type mapping ──────────────────────────────────────────────────────

// ACL's one storage table (kernelspec/AclElements.h), shared with the ACL
// lane and the eager armcompute helpers. UNKNOWN when unmapped.
arm_compute::DataType AclGraphBackend::mapDataType(DataType dt) { return kernelspec::aclStorageElements()(dt); }

// ─── TensorInfo from NDArray ────────────────────────────────────────────────

arm_compute::TensorInfo AclGraphBackend::getTensorInfo(NDArray* arr, DataType storage) {
  // The one shared reversed-axis (ACL innermost-first) TensorShape builder
  // (armcomputeUtils.h's armReversedTensorShape) -- also used by this file's
  // own eager counterpart (armExprTensor, armcomputeUtils.cpp) instead of a
  // second independent copy of the same loop.
  const int rank = arr->rankOf();
  const std::vector<LongType> shapeVec(arr->shapeOf(), arr->shapeOf() + rank);
  const arm_compute::TensorShape shape = sd::ops::platforms::armReversedTensorShape(shapeVec);
  // The tensor is typed by `storage` when the caller reads the array as another
  // type of its own width (a storage view), by the array's dtype otherwise. It
  // is typed once, here: a TensorInfo is never built with the array's type and
  // then retyped, because an array dtype ACL does not map (UNKNOWN) is not a
  // valid TensorInfo even for an instant.
  const DataType typed = storage != DataType::UNKNOWN ? storage : arr->dataType();
  return arm_compute::TensorInfo(shape, 1, mapDataType(typed));
}

// ─── Segment fusibility check ───────────────────────────────────────────────

// GraphBackend's inherited admission reads the registered device and lane
// tables through RowDispatch. The ACL lane is a delegation lane: its tables are
// the vendor op list (AclLaneMetadata.h), so a primitive the vendor does not
// implement is declined at admission and the slot runs elsewhere. The lane
// supplies no native region.

// ─── Build ACL functions ────────────────────────────────────────────────────

std::shared_ptr<AclGraphBackend::AclFunctionGroup> AclGraphBackend::buildFunctions(
    NativeSlot* slots, int startSlot, int endSlot,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots, int totalSlots) {

  auto result = std::make_shared<AclFunctionGroup>();
  result->startSlot = startSlot;
  result->endSlot = endSlot;

  std::unordered_set<int> segmentOutputIndices;
  for (int slotIndex = startSlot; slotIndex <= endSlot; ++slotIndex) {
    for (int output = 0; output < slots[slotIndex].wiring.numOutputs; ++output) {
      segmentOutputIndices.insert(
          slots[slotIndex].wiring.outputSlotIndices[output]);
    }
  }

  try {
    // The ACL type a reader reads `arr` at: the kernel operand's storage type
    // (`storage`) when the array is read as another type of its own width, else
    // the array's own dtype. An equal-width bitcast operand is such a read: a
    // storage view (ADR-0141 "A storage-view operand") typed as the signed
    // integer of the array's width, whose bytes ACL reads as those bits. The
    // tensor imports the array's buffer at execution and no function converts it.
    auto armTypeOf = [&](NDArray* arr, DataType storage) {
      return mapDataType(storage != DataType::UNKNOWN ? storage : arr->dataType());
    };

    // True iff two tensors read the same bytes through the same offsets: equal
    // element width, shape, byte strides, first-element offset, padding and
    // total size. Only the data type tag may differ between a root and its alias.
    auto sameLayout = [](const arm_compute::ITensorInfo& a, const arm_compute::ITensorInfo& b) {
      if (a.element_size() != b.element_size() || a.num_dimensions() != b.num_dimensions() ||
          a.total_size() != b.total_size() ||
          a.offset_first_element_in_bytes() != b.offset_first_element_in_bytes() ||
          a.has_padding() != b.has_padding())
        return false;
      for (size_t d = 0; d < a.num_dimensions(); ++d) {
        if (a.dimension(d) != b.dimension(d) || a.strides_in_bytes()[d] != b.strides_in_bytes()[d]) return false;
      }
      return true;
    };

    // Why readAs could not build a bit-exact retype; the caller declines the
    // slot with it.
    std::string retypeReason;

    // THE one retype of this lane, applied wherever a value is looked up for a
    // reader whose type differs from the type the value is held at (ADR-0141 "A
    // storage-view operand": a plain<->view edge inside one island, e.g. a HALF
    // value read as INT16 bits by an equal-width bitcast and read back as HALF).
    // `held` is the tensor the value is already registered under (a producer's
    // output, an earlier reader's tensor, or an earlier alias).
    //  * A reader at the held type shares `held`.
    //  * A reader at another type of the same width gets an alias: a second
    //    arm_compute::Tensor whose TensorInfo differs from the value's primary
    //    tensor (its root) only in the data type tag, and which imports the
    //    root's buffer at execution (executeSegment). It is created once per
    //    (root, type) and is never a second tensor over a second buffer.
    //  * An alias is rooted at the primary, never at another alias, so a value
    //    read back at its original type finds the root itself.
    // Why this is bit-exact (the retype is never a numeric conversion): the alias
    // and the root are bound to ONE region of memory and no ACL function runs
    // between them -- there is no NECast/NEConvert, no copy, no rounding. A load
    // through the alias returns the same bytes as a load through the root,
    // reinterpreted at the same element width, for every bit pattern (NaN
    // payloads, -0.0 and denormals included). The equal element width is
    // asserted here, before the alias exists; a pair whose widths or layouts
    // differ is declined with the reason below, because ACL has no primitive that
    // reinterprets bytes at another width.
    auto readAs = [&](const std::shared_ptr<arm_compute::Tensor>& held, bool external, int index,
                      arm_compute::DataType type, int readerSlot) -> std::shared_ptr<arm_compute::Tensor> {
      const std::string value = std::string(external ? "external input " : "slot ") + std::to_string(index);
      if (held == nullptr || held->info() == nullptr || held->info()->data_type() == arm_compute::DataType::UNKNOWN) {
        retypeReason = value + " has no initialized ACL tensor to read at another type";
        return nullptr;
      }
      if (type == arm_compute::DataType::UNKNOWN) {
        retypeReason = value + " is read at a type ACL's storage table does not map";
        return nullptr;
      }
      if (held->info()->data_type() == type) return held;
      std::shared_ptr<arm_compute::Tensor> root = held;
      for (const auto& alias : result->aliases) {
        if (alias.tensor == held) {
          root = alias.root;
          break;
        }
      }
      if (root->info()->data_type() == type) return root;
      for (const auto& alias : result->aliases) {
        if (alias.root == root && alias.type == type) return alias.tensor;
      }
      // The alias's TensorInfo starts as a copy of the root's, so its shape, byte
      // strides, padding and first-element offset are the root's. It is a tensor
      // with no memory yet (it imports the root's buffer at execution), so it is
      // resizable like any un-allocated one -- a root a lane already allocated is
      // not -- and only its data type tag changes.
      arm_compute::TensorInfo info(*root->info());
      info.set_is_resizable(true);
      info.set_data_type(type);
      if (info.element_size() != root->info()->element_size()) {
        retypeReason = value + " is held at ACL type " + std::to_string(static_cast<int>(root->info()->data_type())) +
                       " (" + std::to_string(root->info()->element_size()) + " bytes per element) and read at ACL type " +
                       std::to_string(static_cast<int>(type)) + " (" + std::to_string(info.element_size()) +
                       " bytes): a bit-exact retype needs equal element widths, and ACL has no primitive that "
                       "reinterprets bytes at another width";
        return nullptr;
      }
      if (!sameLayout(info, *root->info())) {
        retypeReason = value + " cannot be read at ACL type " + std::to_string(static_cast<int>(type)) +
                       ": a tensor of that type would not share the held tensor's layout (strides, padding or "
                       "first-element offset), so the two could not read one buffer";
        return nullptr;
      }
      auto tensor = std::make_shared<arm_compute::Tensor>();
      tensor->allocator()->init(info);
      AclFunctionGroup::TypedAlias alias;
      alias.external = external;
      alias.index = index;
      alias.type = type;
      alias.firstReaderSlot = readerSlot;
      alias.root = root;
      alias.tensor = tensor;
      result->aliases.push_back(std::move(alias));
      DSP_DIAG(COMPILE, "AclGraphBackend: slot=%d reads %s at ACL type %d through a typed alias of its ACL type %d tensor",
               readerSlot, value.c_str(), static_cast<int>(type), static_cast<int>(root->info()->data_type()));
      return tensor;
    };

    // Helper to get or create an ACL Tensor for a slot, as a reader at `storage`
    // reads it. A value already held (a producer's output, or an earlier
    // reader's tensor) is shared by readers at its own type and retyped by
    // readAs for any other; nullptr (with retypeReason set) when it cannot be.
    auto getOrCreateTensor = [&](int slotIdx, NDArray* arr, DataType storage,
                                 int readerSlot) -> std::shared_ptr<arm_compute::Tensor> {
      if (slotIdx >= 0) {
        auto it = result->slotToTensor.find(slotIdx);
        if (it != result->slotToTensor.end()) {
          if (arr == nullptr) return it->second;
          return readAs(it->second, false, slotIdx, armTypeOf(arr, storage), readerSlot);
        }
      }

      auto tensor = std::make_shared<arm_compute::Tensor>();
      if (arr != nullptr) {
        tensor->allocator()->init(getTensorInfo(arr, storage));
      }

      if (slotIdx >= 0) {
        result->slotToTensor[slotIdx] = tensor;
      }
      return tensor;
    };

    auto getExternalTensor = [&](int extIdx, DataType storage, int readerSlot) -> std::shared_ptr<arm_compute::Tensor> {
      NDArray* arr = (extIdx < numExternalInputs) ? externalInputs[extIdx] : nullptr;
      auto it = result->extToTensor.find(extIdx);
      if (it != result->extToTensor.end()) {
        if (arr == nullptr) return it->second;
        return readAs(it->second, true, extIdx, armTypeOf(arr, storage), readerSlot);
      }

      auto tensor = std::make_shared<arm_compute::Tensor>();
      if (arr != nullptr) {
        tensor->allocator()->init(getTensorInfo(arr, storage));
      }
      result->extToTensor[extIdx] = tensor;
      return tensor;
    };

    int functionsBuilt = 0;
    auto recordRejection = [&](int slotIndex, const std::string& reason) {
      CompilationAuditEntry auditEntry;
      auditEntry.slotIndex = slotIndex;
      auditEntry.opName = slots[slotIndex].ident.opName;
      auditEntry.wasCompiled = false;
      auditEntry.reason = reason;
      result->compilationAudit.push_back(std::move(auditEntry));
      DSP_DIAG(COMPILE, "ACL_CONTRACT_REJECTED slot=%d op=%s: %s",
               slotIndex, slots[slotIndex].ident.opName.c_str(), reason.c_str());
    };

    for (int s = startSlot; s <= endSlot; s++) {
      NativeSlot& slot = slots[s];

      // Resolve actual arrays before creating vendor descriptors. Missing tensors
      // must not become ACL auto-initialized outputs, nor unknown dtypes F32.
      std::vector<NDArray*> inputArrays(slot.wiring.numInputs);
      for (int i = 0; i < slot.wiring.numInputs; i++) {
        int srcIdx = slot.wiring.inputSourceIndices[i];
        // planSourceArray (GraphBackendCommon.h, ADR-0159 B7): the same
        // signed-source bounds-checked resolution every backend reads
        // through now, instead of this branch's own copy of it.
        inputArrays[i] = planSourceArray(srcIdx, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
      }

      int outSlotIdx = (slot.wiring.numOutputs > 0) ? slot.wiring.outputSlotIndices[0] : -1;
      NDArray* outArr = (outSlotIdx >= 0 && outSlotIdx < totalOutputSlots)
                            ? outputSlots[outSlotIdx] : nullptr;
      // The dtype half of this check reads kernelspec::aclStorageMapped, the
      // same declared storage-representability fact aclOperandRule().storageMapped
      // exposes to the eager ACL PLATFORM_IMPL helpers (armcomputeUtils.cpp) --
      // not a local re-derivation through mapDataType(...)!=UNKNOWN. mapDataType
      // itself (AclElements.h's aclStorageElements, the vendor-enum binding
      // helper) is unchanged and still used below to build actual descriptors;
      // only the admission-time comparison moves to the one declared predicate.
      //
      // The central dispatch is resolved first (once; tryAclKernelExprLane below
      // reuses it) because it names each operand's KERNEL type. An equal-width
      // bitcast's operand is a storage view (ADR-0141 "A storage-view operand"):
      // the signed integer of the live array's width, whose bytes ACL reads as
      // those bits. Every descriptor below is therefore typed and admitted by
      // the kernel operand when it is a view bound to its array, and by the
      // array's own dtype otherwise.
      //
      // ACL's storage table (aclStorageElements) maps the 8/16/32/64-bit signed
      // and unsigned integers, F16, BF16, F32, F64 and BOOL (held as U8), so
      // aclStorageMapped(INT16) and aclStorageMapped(INT8) are TRUE and a view is
      // never declined HERE for its width: a HALF/BFLOAT16 array viewed as INT16,
      // or a BOOL array viewed as INT8, is an ordinary S16/S8 tensor over the
      // array's bytes. What admits or declines such a view is the lane's own
      // domain (aclLaneStorageDomain) and this device's storageTypes
      // (aclStorageTypes(), applied by buildAclDeviceProfile), which the central
      // admission reads before a slot reaches this function. The device's
      // storageTypes holds those integers; the lane's domain holds no 8- or 16-bit
      // integer, so only the 32-bit pair FLOAT32<->INT32 is admitted as a view. A
      // value read at two types -- a plain<->view edge inside one island -- is
      // never declined for that: it is one tensor plus a typed alias (readAs above).
      kernelspec::DeviceProfile slotDevice;
      const std::string slotProfileReason =
          kernelspec::findDeviceProfile(kernelspec::kEngineAcl, slot.targetDeviceId, slotDevice);
      kernelspec::RowDispatch slotDispatch;
      if (slotProfileReason.empty()) {
        slotDispatch = kernelspec::dispatchSlot(slotDevice, slots, s, totalSlots, outputSlots, totalOutputSlots,
                                                externalInputs, numExternalInputs);
      }
      const bool haveOperands = slotProfileReason.empty() &&
                                slotDispatch.slot.inputs.size() == static_cast<size_t>(slot.wiring.numInputs) &&
                                slotDispatch.slot.outputs.size() == static_cast<size_t>(slot.wiring.numOutputs);
      auto inputOperand = [&](int i) -> const kernelspec::SlotOperand* {
        return haveOperands ? &slotDispatch.slot.inputs[static_cast<size_t>(i)] : nullptr;
      };
      auto outputOperand = [&](int o) -> const kernelspec::SlotOperand* {
        return haveOperands && o >= 0 && static_cast<size_t>(o) < slotDispatch.slot.outputs.size()
                   ? &slotDispatch.slot.outputs[static_cast<size_t>(o)]
                   : nullptr;
      };
      // The storage dtype ACL types `arr`'s tensor with: the operand's view type
      // when it is a storage view bound to this array, else the array's own.
      auto storageTypeOf = [](const kernelspec::SlotOperand* operand, NDArray* arr) -> DataType {
        if (arr == nullptr) return DataType::UNKNOWN;
        if (operand != nullptr && operand->liveType != DataType::UNKNOWN &&
            kernelspec::operandBindsLive(*operand, arr->dataType()))
          return operand->type;
        return arr->dataType();
      };
      // The exact reason `arr` cannot be held as the ACL tensor `operand` reads it
      // as (empty when it can). Only a missing array, a rank above ACL's
      // dimension limit, or a type ACL's storage table maps to no tensor type is
      // refused here; a storage view is judged by the type it is READ at, and
      // its width is never the cause.
      auto descriptorRejection = [&](NDArray* arr, const kernelspec::SlotOperand* operand, const char* role,
                                     int position) -> std::string {
        const std::string name = std::string(role) + " " + std::to_string(position);
        if (arr == nullptr) return "missing ACL tensor descriptor: " + name + " has no array";
        if (arr->rankOf() > arm_compute::MAX_DIMS)
          return "unsupported ACL tensor descriptor: " + name + " has rank " + std::to_string(arr->rankOf()) +
                 ", above ACL's " + std::to_string(arm_compute::MAX_DIMS) + " dimensions";
        const DataType readType = storageTypeOf(operand, arr);
        if (kernelspec::aclStorageMapped(readType)) return std::string();
        if (readType != arr->dataType())
          return "unsupported ACL tensor descriptor: " + name + " is a storage view of " +
                 DataTypeUtils::asString(readType) + " over a " + DataTypeUtils::asString(arr->dataType()) +
                 " array, and ACL's storage table (aclStorageElements) maps no tensor type for " +
                 DataTypeUtils::asString(readType);
        return "unsupported ACL tensor descriptor: " + name + " has dtype " +
               DataTypeUtils::asString(arr->dataType()) +
               ", which ACL's storage table (aclStorageElements) maps to no tensor type";
      };
      std::string descriptorReason = descriptorRejection(outArr, outputOperand(0), "output", 0);
      // A multi-output row (e.g. skip_rms_norm's optional hidden pre-norm
      // residual sum) lands its further outputs in their own output slots,
      // distinct from outSlotIdx/outArr above. There is no per-category
      // contract check any more (emitAclNormalization and its siblings were
      // deleted), so each extra output's descriptor is validated here the
      // same way every input already is below -- a non-dense or otherwise
      // unrepresentable extra output must fail admission closed, not surface
      // as a bad import at execution time.
      for (int o = 1; descriptorReason.empty() && o < slot.wiring.numOutputs; ++o) {
        const int extraOutIdx = slot.wiring.outputSlotIndices[o];
        NDArray* extraOutArr =
            (extraOutIdx >= 0 && extraOutIdx < totalOutputSlots) ? outputSlots[extraOutIdx] : nullptr;
        descriptorReason = descriptorRejection(extraOutArr, outputOperand(o), "output", o);
      }
      for (int i = 0; descriptorReason.empty() && i < slot.wiring.numInputs; ++i) {
        descriptorReason = descriptorRejection(inputArrays[i], inputOperand(i), "input", i);
      }
      if (!descriptorReason.empty()) {
        recordRejection(s, descriptorReason);
        continue;
      }

      // Each input's tensor is the value's own tensor when the value is held at
      // the type this operand reads, and its typed alias otherwise (readAs): a
      // producer's HALF output read by a bitcast as INT16 bits, or that
      // bitcast's INT16-over-HALF output read back as HALF, shares one buffer.
      std::vector<std::shared_ptr<arm_compute::Tensor>> inputTensors(slot.wiring.numInputs);
      std::string inputRetypeReason;
      for (int i = 0; i < slot.wiring.numInputs; ++i) {
        int srcIdx = slot.wiring.inputSourceIndices[i];
        const DataType inputStorage = storageTypeOf(inputOperand(i), inputArrays[i]);
        inputTensors[i] = srcIdx >= 0 ? getOrCreateTensor(srcIdx, inputArrays[i], inputStorage, s)
                                     : getExternalTensor(-(srcIdx + 1), inputStorage, s);
        if (inputTensors[i] == nullptr) {
          inputRetypeReason = "input " + std::to_string(i) + ": " + retypeReason;
          break;
        }
      }
      if (!inputRetypeReason.empty()) {
        recordRejection(s, inputRetypeReason);
        continue;
      }
      if (outSlotIdx >= 0) result->producedSlots.insert(outSlotIdx);
      // A slot with further outputs (e.g. skip_rms_norm's hidden residual
      // sum) is produced by this same slot; executeSegment's output binding
      // and copy-back loops both key off producedSlots, so omitting it here
      // would silently leave that output's destination buffer unwritten.
      for (int o = 1; o < slot.wiring.numOutputs; ++o) {
        const int extraOutIdx = slot.wiring.outputSlotIndices[o];
        if (extraOutIdx >= 0) result->producedSlots.insert(extraOutIdx);
      }

      std::string rejectionReason = "unsupported op contract";

      // Device-exact vendor-primitive selection precedes the ordinary lane
      // translation, from the central KernelSpec only: a row the central
      // calibrated-contraction describer recognizes (finalized
      // sdx.nnapi.q4.calibration.v1 calibration over an immutable packed
      // GGML weight) delegates through the lane's registered
      // CALIBRATED_CONTRACT/1 NEGEMMLowpMatrixMultiplyCore mapping
      // (aclPrimitiveMappings), never through an op-name classifier -- the
      // same selection order NnapiGraphBackend.cpp's buildModel uses for its
      // own CALIBRATED_CONTRACT/1 CONV_2D binding. A labelled row whose
      // emission fails is a named decline of the whole segment: it never
      // silently lowers to the ordinary f32 NEGEMM path.
      {
        kernelspec::DeviceProfile calibratedDevice;
        const std::string profileReason =
            kernelspec::findDeviceProfile(kernelspec::kEngineAcl, slot.targetDeviceId, calibratedDevice);
        if (profileReason.empty()) {
          const auto calibratedDispatch = kernelspec::dispatchSlot(
              calibratedDevice, slots, s, totalSlots, outputSlots, totalOutputSlots, externalInputs,
              numExternalInputs);
          std::string calibratedReason = aclCalibratedAdmission(calibratedDispatch);
          if (calibratedReason.empty()) {
            // describeCalibratedContraction's own fixed roles
            // (CalibratedContractionContract::activationInput = 0,
            // packedWeightInput = 1, CalibratedContraction.h) -- never
            // sniffed from dtype, the same fixed convention
            // NnapiKernelExprLane.cpp's buildQ4KConvOperation comment
            // documents for its own activationOperand/packed weight roles.
            if (slot.wiring.numInputs != 2 || outSlotIdx < 0) {
              recordRejection(s, "calibrated contraction is missing its activation, packed-weight or output slot");
              continue;
            }
            NDArray* packedWeights = inputArrays[1];
            std::vector<AclKernelExprFunction> calibratedSink;
            AclKernelExprContext calibratedCtx;
            calibratedCtx.sink = &calibratedSink;
            NDArray* activationArr = inputArrays[0];
            const AclKernelExprValue activationValue{
                inputTensors[0], activationArr->dataType(),
                std::vector<LongType>(activationArr->shapeOf(), activationArr->shapeOf() + activationArr->rankOf())};
            std::string callReason;
            auto calibratedResult =
                aclCalibratedCall(calibratedDispatch, packedWeights, activationValue, calibratedCtx, callReason);
            if (calibratedResult == nullptr) {
              recordRejection(s, "CALIBRATED_CONTRACT/1: " + callReason);
              continue;
            }
            const size_t firstFunction = result->functions.size();
            for (auto& fn : calibratedSink) {
              AclFunctionGroup::FunctionEntry movedEntry;
              movedEntry.function = std::move(fn.function);
              movedEntry.tensors = std::move(fn.tensors);
              result->functions.push_back(std::move(movedEntry));
            }
            result->slotToTensor[outSlotIdx] = calibratedResult;
            AclFunctionGroup::CentralMember member;
            member.slotIndex = s;
            member.firstFunction = firstFunction;
            member.endFunction = result->functions.size();
            member.dispatch = calibratedDispatch;
            member.compilationDescriptor = kernelspec::compilationSlotDescriptor(calibratedDispatch);
            result->centralMembers.push_back(std::move(member));
            CompilationAuditEntry calibratedAudit;
            calibratedAudit.slotIndex = s;
            calibratedAudit.opName = slot.ident.opName;
            calibratedAudit.wasCompiled = true;
            result->compilationAudit.push_back(std::move(calibratedAudit));
            functionsBuilt++;
            DSP_DIAG(COMPILE, "AclGraphBackend: slot=%d op=%s realized via CALIBRATED_CONTRACT/1 (%zu functions)", s,
                     slot.ident.opName.c_str(), calibratedSink.size());
            continue;
          }
        }
      }

      // ADR-0141 addendum (RowDispatch.h): generates the slot from its
      // KernelSpec row through dispatchSlot/admitDispatch/emitDispatch.
      // Shared admission checks metadata, not emitted coverage. The lane
      // can emit more than one
      // arm_compute::IFunction for a single slot (one per MAP/REDUCE/NORM/
      // CONTRACT statement), so it pushes its own FunctionEntry objects and
      // audit record only after the complete output vector is validated.
      auto tryAclKernelExprLane = [&]() -> bool {
        std::string laneReason;
        std::vector<std::shared_ptr<arm_compute::Tensor>> laneResults;
        std::vector<AclKernelExprFunction> laneSink;
        AclKernelExprContext laneCtx;
        laneCtx.sink = &laneSink;
        auto ndShape = [](NDArray* a) {
          return std::vector<LongType>(a->shapeOf(), a->shapeOf() + a->rankOf());
        };
        // AclKernelExprValue/AclKernelExprOutput::type is the LIVE array's dtype.
        // emitAclKernelExprSlot checks it against the kernel operand with
        // operandBindsLive and types its arguments and results by the operand
        // (the view type for an equal-width bitcast); inputTensors[i] above was
        // typed the same way -- the value's own tensor, or its typed alias over
        // the same buffer when the value is held at another type (readAs) -- so
        // no live-vs-view conversion exists anywhere.
        auto valueOf = [&](int i) {
          return AclKernelExprValue{inputTensors[i], inputArrays[i]->dataType(), ndShape(inputArrays[i])};
        };

        std::vector<AclKernelExprValue> laneInputs(slot.wiring.numInputs);
        for (int i = 0; i < slot.wiring.numInputs; ++i) laneInputs[i] = valueOf(i);
        std::vector<AclKernelExprOutput> laneOutDescs;
        for (int o = 0; o < slot.wiring.numOutputs; ++o) {
          NDArray* output = outputSlots[slot.wiring.outputSlotIndices[o]];
          laneOutDescs.push_back({output->dataType(), ndShape(output)});
        }

        // ONE translator, no category switch (ADR-0141 addendum, RowDispatch.h):
        // emitAclKernelExprSlot consumes the centrally bound RowDispatch and
        // runs the shared lane lifecycle onto the ACL functions the vendor op
        // list names (AclLaneMetadata.h). A primitive the vendor does not
        // implement was declined at admission; this lane supplies no native
        // region, so a declined primitive neither starts execution nor turns
        // into a native supplier.
        // The profile lookup and central dispatch were resolved above, before the
        // tensors were typed from the dispatch's kernel operands: one resolution
        // serves both, so the tensors and the lane can never see two descriptions.
        laneReason = slotProfileReason;
        if (!laneReason.empty()) { rejectionReason = laneReason; return false; }
        const kernelspec::RowDispatch& dispatch = slotDispatch;
        for (const auto& state : dispatch.runtimeState) {
          const auto type = mapDataType(state.type);
          if (type == arm_compute::DataType::UNKNOWN) {
            rejectionReason = "ACL has no storage representation for a central runtime operand";
            return false;
          }
          arm_compute::TensorShape shape;
          if (state.shape.empty()) shape.set(0, 1);
          for (size_t d = 0; d < state.shape.size(); ++d) shape.set(state.shape.size() - 1 - d, state.shape[d]);
          auto tensor = std::make_shared<arm_compute::Tensor>();
          tensor->allocator()->init(arm_compute::TensorInfo(shape, 1, type));
          tensor->allocator()->allocate();
          laneCtx.runtimeOperands.push_back(std::move(tensor));
        }
        laneResults = emitAclKernelExprSlot(dispatch, laneCtx, laneInputs, laneOutDescs, laneReason);

        if (laneResults.size() != static_cast<size_t>(slot.wiring.numOutputs)) {
          if (!laneReason.empty()) rejectionReason = laneReason;
          return false;
        }

        const size_t firstFunction = result->functions.size();
        for (auto& fn : laneSink) {
          AclFunctionGroup::FunctionEntry movedEntry;
          movedEntry.function = std::move(fn.function);
          movedEntry.tensors = std::move(fn.tensors);
          result->functions.push_back(std::move(movedEntry));
        }
        // laneResults[0] is always outSlotIdx (== outputSlotIndices[0]);
        // a normalization's further outputs (multiOutputNorm above) are
        // laneResults[1..], each wired to its own declared slot the same way
        // NnapiGraphBackend's generic KernelSpec dispatch already does.
        for (int o = 0; o < slot.wiring.numOutputs; ++o) {
          // An output the plan elided (ADR-0141) is never bound, whether or not the lane produced a value for it:
          // its array is the payload-less placeholder, which bindTensor refuses, and no boundary exposes it. A
          // value the lane did produce stays an ACL-owned tensor of the function that writes it.
          if (kernelspec::slotOutputElided(dispatch.slot, static_cast<size_t>(o))) continue;
          result->slotToTensor[slot.wiring.outputSlotIndices[o]] = laneResults[static_cast<size_t>(o)];
        }

        CompilationAuditEntry laneAudit;
        laneAudit.slotIndex = s;
        laneAudit.opName = slot.ident.opName;
        laneAudit.wasCompiled = true;
        AclFunctionGroup::CentralMember member;
        member.slotIndex = s;
        member.firstFunction = firstFunction;
        member.endFunction = result->functions.size();
        member.dispatch = dispatch;
        member.compilationDescriptor = kernelspec::compilationSlotDescriptor(dispatch);
        member.runtimeOperands = std::move(laneCtx.runtimeOperands);
        result->centralMembers.push_back(std::move(member));
        result->compilationAudit.push_back(std::move(laneAudit));
        functionsBuilt++;
        DSP_DIAG(COMPILE, "AclKernelExprLane: slot=%d op=%s realized (%zu functions)", s,
                 slot.ident.opName.c_str(), laneSink.size());
        return true;
      };

      if (!tryAclKernelExprLane()) {
        recordRejection(s, rejectionReason);
      }
    }

    // A typed alias reads its root's bytes through its own TensorInfo, so the two
    // must still agree on layout now that every function has been configured:
    // ACL may extend a tensor's padding while configuring a function over it, and
    // a padding added to only one of the two would make them read different
    // offsets of one buffer. readAs verified this when it built each alias;
    // this is the same check after the last configure, and a mismatch is
    // reported against the slot that created the alias, never ignored.
    bool aliasLayoutsHold = true;
    for (const auto& alias : result->aliases) {
      if (sameLayout(*alias.tensor->info(), *alias.root->info())) continue;
      aliasLayoutsHold = false;
      recordRejection(alias.firstReaderSlot >= startSlot && alias.firstReaderSlot <= endSlot
                          ? alias.firstReaderSlot
                          : startSlot,
                      std::string(alias.external ? "external input " : "slot ") + std::to_string(alias.index) +
                          " is read at ACL type " + std::to_string(static_cast<int>(alias.type)) +
                          ", but a function configured after the typed alias was created changed the layout of "
                          "one of the two tensors (padding), so they no longer read one buffer");
    }

    // Every slot of the segment is a compiled vendor function chain: this lane is a vendor op list (ADR-0184) and
    // supplies no native region, so a slot the list does not admit is the backend's recorded rejection above,
    // never an audited "handled natively" entry of this segment.
    const int expectedFunctions = endSlot - startSlot + 1;
    const bool completeAudit =
        static_cast<int>(result->compilationAudit.size()) == expectedFunctions &&
        std::all_of(result->compilationAudit.begin(),
                    result->compilationAudit.end(),
                    [](const CompilationAuditEntry& entry) { return entry.wasCompiled; });
    result->valid = functionsBuilt == expectedFunctions && completeAudit && aliasLayoutsHold;
    if (result->valid) {
      // Precompute topology-invariant flat binding tables once so executeSegment()
      // does zero unordered_map / unordered_set allocations per token.
      std::unordered_map<arm_compute::Tensor*, size_t> tensorBindings;
      for (const auto& binding : result->slotToTensor) ++tensorBindings[binding.second.get()];
      for (const auto& binding : result->extToTensor) ++tensorBindings[binding.second.get()];
      std::unordered_set<arm_compute::Tensor*> aliasTensors;
      for (const auto& alias : result->aliases) aliasTensors.insert(alias.tensor.get());

      std::unordered_map<int, int> producedIdxBySlot;
      result->producedSlotBindings.reserve(result->producedSlots.size());
      for (int slotIdx : result->producedSlots) {
        auto tensorIt = result->slotToTensor.find(slotIdx);
        if (tensorIt == result->slotToTensor.end()) continue;
        arm_compute::Tensor* raw = tensorIt->second.get();
        const bool isAlias = aliasTensors.count(raw) != 0;
        const bool isShared = tensorBindings[raw] > 1;
        const int prodIdx = static_cast<int>(result->producedSlotBindings.size());
        producedIdxBySlot[slotIdx] = prodIdx;
        result->producedSlotBindings.push_back({slotIdx, raw, isAlias || isShared});
      }
      result->scratchProducedCopyOut.resize(result->producedSlotBindings.size(), 0);

      result->primarySlotBindings.reserve(result->slotToTensor.size());
      for (const auto& [slotIdx, tensor] : result->slotToTensor) {
        arm_compute::Tensor* raw = tensor.get();
        if (aliasTensors.count(raw) != 0) continue;
        auto prodIt = producedIdxBySlot.find(slotIdx);
        const int prodIdx = prodIt != producedIdxBySlot.end() ? prodIt->second : -1;
        if (prodIdx >= 0 && tensorBindings[raw] > 1) {
          result->deferredSharedBindings.push_back({slotIdx, raw, prodIdx});
          continue;
        }
        result->primarySlotBindings.push_back({slotIdx, raw, prodIdx});
      }
      result->extBindings.reserve(result->extToTensor.size());
      for (const auto& [extIdx, tensor] : result->extToTensor) {
        result->extBindings.push_back({extIdx, tensor.get()});
      }
      result->bindingTablesBuilt = true;

      DSP_DIAG(COMPILE, "AclGraphBackend: built %d functions for segment [%d-%d]",
                functionsBuilt, startSlot, endSlot);
    }

  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
    DSP_DIAG(COMPILE, "AclGraphBackend: build failed: %s", e.what());
  }

  return result;
}

// ─── Compile segment ────────────────────────────────────────────────────────

bool AclGraphBackend::compileSegment(
    GraphSegment& seg, NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    LongType shapeKey,
    int totalSlots,
    int* requestedOutputSlotIndices,
    int numRequestedOutputs) {

  // Serialize build/publication with global invalidation. The same lock order
  // (build lock, then registry, then group) is used by invalidateCache().
  std::lock_guard<std::mutex> buildLock(buildMtx_);

  if (seg.compiledGraphBackendArtifactOwner == this &&
      seg.compiledGraphBackendArtifactShapeKey == shapeKey &&
      seg.compiledGraphBackendArtifact) {
    auto existing = std::static_pointer_cast<AclFunctionGroup>(
        seg.compiledGraphBackendArtifact);
    std::lock_guard<std::mutex> executionLock(existing->executionMtx);
    if (existing->valid && existing->startSlot == seg.def.startSlot &&
        existing->endSlot == seg.def.endSlot && existing->matchesCompilationArguments(slots)) {
      lastCompilationAudit_.set(existing->compilationAudit);
      existing->recordEvidence(kernelspec::CentralLaneEvidenceStage::CACHE_REUSED);
      return true;
    }
  }

  // Release any stale compiled artifact for a previous shapeKey BEFORE building
  // the new ACL function group so peak RSS does not hold both sets of ACL tensors
  // and repacked weights simultaneously on memory-constrained ARM devices (e.g. Pi 4).
  if (seg.compiledGraphBackendArtifactOwner == this && seg.compiledGraphBackendArtifact) {
    seg.clearCompiledGraphBackendArtifact();
  }

  // A build that throws must not leave the previous segment's audit to be
  // reported as this one's.
  lastCompilationAudit_.clear();
  auto compiled = buildFunctions(slots, seg.def.startSlot, seg.def.endSlot,
                                 externalInputs, numExternalInputs,
                                 outputSlots, totalOutputSlots, totalSlots);
  compiled->shapeKey = shapeKey;

  // Store compilation audit for validation
  lastCompilationAudit_.set(compiled->compilationAudit);

  if (compiled->valid) {
    // Identity belongs to this retained function/tensor artifact, not a row,
    // dtype alias, address that can be recycled, or compiler admission probe.
    static std::atomic<uint64_t> nextArtifact{1};
    compiled->artifactId = "acl-function-group/" + std::to_string(nextArtifact.fetch_add(1));
    compiledArtifacts_.publish(compiled);
    seg.compilationAudit = compiled->compilationAudit;
    seg.setCompiledGraphBackendArtifact(this, shapeKey, compiled);
    compiled->recordEvidence(kernelspec::CentralLaneEvidenceStage::COMPILED);
    return true;
  }

  return false;
}

// ─── Compilation audit ──────────────────────────────────────────────────────

std::vector<CompilationAuditEntry> AclGraphBackend::getLastCompilationAudit() const {
  return lastCompilationAudit_.get();
}

// ─── Execute segment ────────────────────────────────────────────────────────

Status AclGraphBackend::executeSegment(
    GraphSegment& seg, NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    void* stream) {

  auto fail = [&](const std::string& reason) {
    const std::string message =
        reason + " [ACL segment " + std::to_string(seg.def.startSlot) + "-" +
        std::to_string(seg.def.endSlot) + ", status=KERNEL_FAILURE (50)]";
    safeSetErrorContext(static_cast<int>(Status::KERNEL_FAILURE), message.c_str());
    return Status::KERNEL_FAILURE;
  };

  if (seg.compiledGraphBackendArtifactOwner != this ||
      !seg.compiledGraphBackendArtifact) {
    return fail("ACL execution has no segment-owned compiled artifact");
  }
  auto compiled = std::static_pointer_cast<AclFunctionGroup>(
      seg.compiledGraphBackendArtifact);
  std::lock_guard<std::mutex> executionLock(compiled->executionMtx);
  // Keyed on shapeKey (plus slot range) ONLY, never on operand addresses --
  // compiled->refreshRuntimeOperands() re-binds every operand from the live
  // arrays on each execution instead of caching pointers inside
  // AclFunctionGroup. Any future cross-execution pointer/handle cache here
  // must gate on seg.exec.needsArgRefresh() (GraphSegmentExec,
  // NativeDynamicShapePlan.h ~1426-1486) rather than a new private flag.
  if (!compiled->valid || compiled->startSlot != seg.def.startSlot ||
      compiled->endSlot != seg.def.endSlot ||
      compiled->shapeKey != seg.def.shapeKeyState.compiledShapeKey) {
    return fail(
        "ACL compiled artifact is invalid or stale: artifactSlots=" +
        std::to_string(compiled->startSlot) + "-" +
        std::to_string(compiled->endSlot) + ", artifactShapeKey=" +
        std::to_string(compiled->shapeKey) + ", planShapeKey=" +
        std::to_string(seg.def.shapeKeyState.compiledShapeKey));
  }

  // ADR-0145 host-staged index/bound checks (gather/scatter checkIndices
  // whose index is EXTERNAL_INPUT/FROZEN_CONSTANT; DEVICE_PRODUCED declined
  // at admission) run once, centrally, for every backend on every call
  // (checkExternalInputRuntimeGuardsForReplay,
  // NativeDynamicShapePlan_segments.cpp, ahead of every GRAPH_BACKEND
  // executeSegment on both first run and replay -- ACL has no
  // capture/replay lane that could skip that point). No per-backend copy
  // here.

  auto bindTensor = [&compiled](NDArray* array,
                                arm_compute::Tensor* rawTensor,
                                bool producedHere, bool& staged) {
    staged = false;
    if (array == nullptr || rawTensor == nullptr || array->dataBuffer() == nullptr ||
        !array->dataBuffer()->isValid()) {
      return false;
    }
    array->syncToHost();
    // The CPU shape prepass publishes metadata-only arrays. Materialize only
    // this segment's outputs, at execution time; never invent missing inputs.
    // Keep the wrapper/DataBuffer identity so aliases and plan ownership survive.
    const bool hadPayload = array->dataBuffer()->primary() != nullptr;
    if (!hadPayload) {
      if (!producedHere) return false;
      array->dataBuffer()->allocatePrimary();
    }
    if (array->buffer() == nullptr) return false;
    if (!array->hasPaddedBuffer() && !rawTensor->info()->has_padding() &&
        kernelspec::vendorTensorLayoutOf(*array).isDenseC()) {
      const bool wasOwnedStaged = compiled->ownedStagedTensors.count(rawTensor) != 0;
      if (!wasOwnedStaged && rawTensor->allocator()->is_allocated() &&
          rawTensor->buffer() == static_cast<uint8_t*>(array->buffer())) {
        return true;
      }
      if (rawTensor->allocator()->is_allocated()) rawTensor->allocator()->free();
      compiled->ownedStagedTensors.erase(rawTensor);
      return static_cast<bool>(
          rawTensor->allocator()->import_memory(array->buffer()));
    }
    // Reuse persistent ACL-owned staging memory across executions instead of
    // freeing and reallocating padded tensors on every decode token.
    if (compiled->ownedStagedTensors.count(rawTensor) == 0 || !rawTensor->allocator()->is_allocated()) {
      if (rawTensor->allocator()->is_allocated()) rawTensor->allocator()->free();
      rawTensor->allocator()->allocate();
      compiled->ownedStagedTensors.insert(rawTensor);
    }
    // Existing payload may be an aliased input. A newly materialized output
    // has no value to stage; ACL writes it before downstream functions read it.
    if (hadPayload) {
      copyAclTensorBytes(*array, *rawTensor, false);
    }
    staged = true;
    return true;
  };

  auto& copyOutFlags = compiled->scratchProducedCopyOut;
  if (copyOutFlags.size() != compiled->producedSlotBindings.size()) {
    copyOutFlags.resize(compiled->producedSlotBindings.size(), 0);
  }
  for (size_t i = 0; i < compiled->producedSlotBindings.size(); ++i) {
    copyOutFlags[i] = compiled->producedSlotBindings[i].alwaysCopyOut ? 1 : 0;
  }

  // Import buffers from NDArrays into ACL tensors using precomputed flat tables
  // (zero per-call hash-table or vector allocations).
  for (const auto& entry : compiled->primarySlotBindings) {
    if (entry.slotIdx >= 0 && entry.slotIdx < totalOutputSlots && outputSlots[entry.slotIdx] != nullptr) {
      NDArray* arr = outputSlots[entry.slotIdx];
      bool staged = false;
      if (!bindTensor(arr, entry.tensor, entry.producedBindingIdx >= 0, staged)) {
        return fail("ACL output-slot tensor binding failed: slot=" +
                    std::to_string(entry.slotIdx));
      }
      if (staged && entry.producedBindingIdx >= 0) {
        copyOutFlags[static_cast<size_t>(entry.producedBindingIdx)] = 1;
      }
    }
  }

  for (const auto& entry : compiled->extBindings) {
    if (entry.extIdx >= 0 && entry.extIdx < numExternalInputs && externalInputs[entry.extIdx] != nullptr) {
      NDArray* arr = externalInputs[entry.extIdx];
      bool staged = false;
      if (!bindTensor(arr, entry.tensor, false, staged)) {
        return fail("ACL external-input tensor binding failed: externalIndex=" +
                    std::to_string(entry.extIdx));
      }
    }
  }

  // The authoritative binding of a shared tensor is the key that is an input of
  // the segment (an external input, or an upstream slot), bound above. When every
  // key sharing the tensor is produced inside this segment, bind the first such
  // slot's array as its memory; every other sharing slot keeps its copy-out below.
  for (const auto& entry : compiled->deferredSharedBindings) {
    if (entry.tensor->allocator()->is_allocated()) continue;
    if (entry.slotIdx < 0 || entry.slotIdx >= totalOutputSlots || outputSlots[entry.slotIdx] == nullptr) continue;
    bool staged = false;
    if (!bindTensor(outputSlots[entry.slotIdx], entry.tensor, true, staged)) {
      return fail("ACL forwarded-slot tensor binding failed: slot=" + std::to_string(entry.slotIdx));
    }
    if (!staged && entry.producedBindingIdx >= 0) {
      copyOutFlags[static_cast<size_t>(entry.producedBindingIdx)] = 0;
    }
  }

  // Import each typed alias over its root's memory, after every primary is bound
  // (an imported array buffer, or an ACL allocation when its layout needs
  // staging) and before any function runs. The alias reads and writes the root's
  // own bytes -- a staged root's ACL-owned allocation included -- so no copy and
  // no conversion stands between the two types of one value. Aliases hold the
  // root's address for this execution only: the arrays are rebound on every call.
  for (const auto& alias : compiled->aliases) {
    const std::string value = std::string(alias.external ? "external input " : "slot ") + std::to_string(alias.index);
    if (alias.root->buffer() == nullptr || !alias.root->allocator()->is_allocated()) {
      return fail("ACL typed alias has no buffer to share: its root tensor for " + value + " is unbound");
    }
    if (alias.tensor->allocator()->is_allocated() && alias.tensor->buffer() == alias.root->buffer()) {
      continue;
    }
    if (alias.tensor->allocator()->is_allocated()) alias.tensor->allocator()->free();
    if (!static_cast<bool>(alias.tensor->allocator()->import_memory(alias.root->buffer()))) {
      return fail("ACL typed alias import failed: " + value);
    }
  }

  // Refresh each member's VALUE storage immediately before its function
  // range, on every call. A previous member may advance the STAGED
  // generator (kernelspec::RuntimeStateStaging, RuntimeStateStaging.h);
  // refreshing the entire segment at entry would give both the same draw.
  // The live generator is never touched here -- `staging` publishes every
  // staged copy exactly once, below, only after every function in the
  // segment and every output transfer has succeeded. A mid-segment failure
  // (an earlier member's draw with a later member's bindTensor/run failure)
  // therefore leaves the live generator exactly as it was on entry, instead
  // of a partially-advanced value from members that happened to run first.
  // ACL's process-wide scheduler defaults to one worker per detected core,
  // independent of libnd4j's own pool: left alone, an ACL function and the
  // framework's threads oversubscribe the cores (on big.LITTLE, the little ones
  // too). Its team is Environment's thread budget, re-read every execution so a
  // budget change applies; set_num_threads only runs when the size differs.
  {
    int budget = sd::Environment::getInstance().maxMasterThreads();
#if defined(__aarch64__)
    // Cap ACL's thread team to detected big/mid performance cores so heterogeneous
    // mobile SoCs (e.g. Tensor G3 1+4+4) do not stall every small op on LITTLE cores.
    const int perfCores = sd::detail::cpuDecodeSpinPoolMaxThreads();
    if (perfCores > 0 && (budget <= 0 || perfCores < budget)) {
      budget = perfCores;
    }
#endif
    if (budget > 0) {
      auto& scheduler = arm_compute::Scheduler::get();
      if (scheduler.num_threads() != static_cast<unsigned int>(budget)) {
        scheduler.set_num_threads(static_cast<unsigned int>(budget));
        DSP_DIAG(EXECUTE, "AclGraphBackend: ACL scheduler team set to %d threads (Environment maxMasterThreads)",
                 budget);
      }
    }
  }

  kernelspec::RuntimeStateStaging staging;
  size_t cursor = 0;
  for (const auto& member : compiled->centralMembers) {
    while (cursor < member.firstFunction) compiled->functions[cursor++].function->run();
    const auto& live = slots[member.slotIndex];
    const std::string binding = compiled->refreshRuntimeOperands(member, live, staging);
    if (!binding.empty()) return fail(binding);
    while (cursor < member.endFunction) compiled->functions[cursor++].function->run();
  }
  while (cursor < compiled->functions.size()) compiled->functions[cursor++].function->run();

  // Copy results back if needed (when import_memory wasn't used)
  for (size_t i = 0; i < compiled->producedSlotBindings.size(); ++i) {
    const auto& prod = compiled->producedSlotBindings[i];
    if (prod.slotIdx >= 0 && prod.slotIdx < totalOutputSlots && outputSlots[prod.slotIdx] != nullptr) {
      NDArray* arr = outputSlots[prod.slotIdx];
      if (copyOutFlags[i] != 0) {
        if (arr->dataBuffer()->primary() == nullptr) arr->dataBuffer()->allocatePrimary();
        copyAclTensorBytes(*arr, *prod.tensor, true);
      }
      arr->tickWriteHost();
    }
  }
  // Persistent staged tensors stay allocated inside compiled->ownedStagedTensors
  // until AclFunctionGroup::invalidate() or a switch back to zero-copy import_memory.

  // ACL's run() is synchronous. Publish only after every function and output
  // transfer succeeds, once per retained artifact rather than per decode token.
  // Publishing the staged generators here (rather than per-member, mid-
  // segment) is the fix: every draw this segment made is now committed
  // together, atomically with the rest of this call's success.
  staging.commit();
  if ((compiled->evidenceStages & static_cast<uint8_t>(kernelspec::CentralLaneEvidenceStage::EXECUTED)) != 0)
    compiled->recordEvidence(kernelspec::CentralLaneEvidenceStage::CACHE_REUSED);
  compiled->recordEvidence(kernelspec::CentralLaneEvidenceStage::EXECUTED);
  return Status::OK;
}

// ─── Cache invalidation ─────────────────────────────────────────────────────

void AclGraphBackend::invalidateCache() {
  std::lock_guard<std::mutex> buildLock(buildMtx_);
  compiledArtifacts_.invalidateAll();
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_ARMCOMPUTE
