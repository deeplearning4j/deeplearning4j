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

// See AclLaneMetadata.h for why this file exists and what it does and does
// not prove. Every ExprOp/TensorOp assignment below is expanded from the same
// SD_ACL_EXPR_TRANSLATIONS / SD_ACL_TENSOR_TRANSLATIONS lists
// AclKernelExprLane.cpp's aclExprTable()/aclTensorTable() expand (same vendor
// ops named, same rejects with the same reasons), and the non-token
// declarations (covers()/contracts()/coversMonoid()/monoidSemantics()/
// holdsInputs()/holdsOutputs()) and the lane traits come from the one
// declareAclTensorFacts / aclLaneTraits in this header and file, so the real
// lane and this projection state one vendor op list.
//
// Unconditionally compiled on every backend: no `#if HAVE_ARMCOMPUTE`
// anywhere in this file, no <arm_compute/...> include, no ACL API call.

#include <graph/kernelspec/AclLaneMetadata.h>

#include <graph/kernelspec/CalibratedContraction.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/RowDispatchTemplates.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace sd {
namespace graph {

std::string AclMetadataLane::bindTypes(const kernelspec::LaneTypes& types) {
  // The lane's one type domain (aclLaneStorageDomain, AclLaneMetadata.h), the same predicate
  // AclKernelExprLane.cpp's aclLaneComputes answers. BFLOAT16 widens back through
  // arm_compute::NEDepthConvertLayer (a distinct vendor function from NECast, whose own data-type
  // table documents `BFLOAT16 -> F32` directly -- AclKernelExprLane.cpp's aclCastConvert has the
  // real branch).
  if (!aclLaneStorageDomain(types.compute) || !aclLaneStorageDomain(types.storage))
    return "ACL has no exact compute/storage representation for this dispatch";
  integral = types.compute == DataType::INT32 || types.compute == DataType::BOOL;
  compute = types.compute;
  scalars = types.scalars;
  return "";
}

// The generic mapped-call hook the shared dispatch templates detect
// (KernelTemplates.h's HasMappedProgramCall), mirroring AclExprLane::
// emitMappedCall (AclKernelExprLane.cpp). It exists so the detector answers
// the same for this lane as for the real one: admission reads it through
// contractRegions / admitSlot / the program fingerprint, and each of those
// resolves the registered mappings (aclPrimitiveMappings below) without ever
// calling it. Every call site of emitMappedCall (KernelTemplates.h's
// emitContract, RowDispatchTemplates.h's wholeMatmulInput and emitMemberStage)
// is reached only from emitDispatch / emitDispatchStage / emitDispatchRange,
// which nothing instantiates for this lane, so the body is never invoked. A
// plain exception, not THROW_EXCEPTION, for the reason aclMetadataExprStatement
// (below) gives.
std::vector<AclMetadataLane::Value> AclMetadataLane::emitMappedCall(const kernelspec::ResolvedProgramCall&,
                                                                    const std::vector<Value>&) {
  throw std::logic_error("ACL admission metadata cannot emit a mapped call; the real ACL lane (HAVE_ARMCOMPUTE) emits");
}

// The ONE ACL API-mapping list: AclKernelExprLane.cpp's real registration
// (aclKernelLane) and this file's checkable registration
// (aclMetadataKernelLane) both pass it as their KernelLane's mappings, so
// admission on either reads the identical regions. It is pure kernelspec data
// -- no arm_compute type, call or constant -- which is why it lives in this
// always-compiled file.
//
// The calibrated packed-weight contraction (kernelspec::CalibratedContraction.h)
// is the one quantized CONTRACT region this lane delegates, registered here so
// the central admission/coverage/audit machinery (resolveProgramMapping,
// RowDispatch.cpp; any coverage probe that walks a lane's declared mappings)
// sees ACL as covering CALIBRATED_CONTRACT/1 -- the same visibility NNAPI's
// own "CALIBRATED_CONTRACT/1" entry (NnapiLaneMetadata.cpp's
// nnapiApiMappings) gives that lane. The real binding
// (AclKernelExprLane.cpp's aclCalibratedAdmission/aclCalibratedCall) never
// calls AclExprLane::emitMappedCall for it -- NEGEMMLowpMatrixMultiplyCore's
// weight operand is the GGML-decoded, per-channel-requantized filter
// (kernelspec::convertCalibratedWeights), never the packed bytes the ordinary
// Value-based operand flow would otherwise hand this lane -- exactly why
// NNAPI's own calibrated path (nnapiCalibratedCall) bypasses its generic
// emitMappedCall ABI too and builds its vendor operation directly from the
// row's actual NDArray.
std::vector<kernelspec::ProgramApiMapping> aclPrimitiveMappings() {
  // NEGEMM takes no transpose flags here: the canonical axes are the shared
  // dense CONTRACT/1 constraint set (kernelspec::denseContractMapping).
  kernelspec::ProgramApiMapping dense =
      kernelspec::denseContractMapping("acl.neon.negemm", "NEGEMM", 2504, DataType::FLOAT32, {});
  kernelspec::ProgramApiMapping calibrated;
  calibrated.semantic = "CALIBRATED_CONTRACT/1";
  calibrated.route = kernelspec::ProgramRoute::DELEGATE;
  calibrated.api = "acl.neon.negemmlowp";
  calibrated.entry = "NEGEMMLowpMatrixMultiplyCore";
  calibrated.revision = 2504;
  calibrated.capabilities = kernelspec::deviceCapabilityBit(kernelspec::DeviceCapability::MATRIX_UNIT) |
                            kernelspec::deviceCapabilityBit(kernelspec::DeviceCapability::INT8);
  calibrated.operands = {0, 1};
  calibrated.results = {0};
  // Dense floating activation/result (never AFFINE_SYMM_I8 themselves); the
  // projected quantized tuple below is the region's own CONTRACT boundary.
  calibrated.computeTypes = {DataType::FLOAT32};
  calibrated.storageTypes = {DataType::FLOAT32};
  calibrated.contracts = {kernelspec::calibratedContractSignature()};
  // Every central attribute projected verbatim (same source/target name),
  // from CalibratedContraction.h's calibratedContractAttributeNames() --
  // NnapiLaneMetadata.cpp's nnapiApiMappings reads the identical shared list
  // for this region, rather than either file restating it.
  for (const std::string& attr : kernelspec::calibratedContractAttributeNames()) {
    calibrated.attributes.push_back({attr, attr, {}});
  }
  return {dense, calibrated};
}

namespace {

using kernelspec::ExprOp;
using kernelspec::TensorOp;

// Never actually invoked: nothing calls emitDispatch on this lane (only
// admitDispatch/admitDispatchRange do, and neither one calls a statement).
// A plain exception, not THROW_EXCEPTION, so an accidental call never trips
// THROW_EXCEPTION's safeSetErrorContext side effect on this thread -- the
// same reason CpuKernelExprMetadata's metadataExprStatement avoids it.
AclMetadataLane::Value aclMetadataExprStatement(AclMetadataLane&,
                                                const kernelspec::ExprStatementArgs<AclMetadataLane::Value>&) {
  throw std::logic_error("ACL admission metadata cannot emit IR; the real ACL lane (HAVE_ARMCOMPUTE) emits");
}

std::vector<AclMetadataLane::Value> aclMetadataTensorStatement(
    AclMetadataLane&, const kernelspec::TensorTokenArgs<AclMetadataLane::Value>&) {
  throw std::logic_error(
      "ACL admission metadata cannot emit a tensor primitive; the real ACL lane (HAVE_ARMCOMPUTE) emits");
}

}  // namespace

// The lane-wide traits both registrations declare (AclLaneMetadata.h): the real lane (aclKernelLane,
// AclKernelExprLane.cpp) and this file's checkable registration pass this one value, so they cannot drift.
//   - DELEGATION over a whole-tensor value space, DEVICE_BLOCK fold order: the vendor's reductions fold in the
//     NEON kernel's own block order.
//   - No native-region mechanism (LaneTableTraits::nativeRegions stays null) and no native-region random-generator
//     binding: a vendor op list supplies no native kernel, so a slot that needs one is declined, never run as a
//     region of the ACL graph.
//   - SEPARATE FMA policy: one independent NEON kernel per ExprOp, no cross-dispatch fusion.
//   - retypesStorageViewsInRange is read by admission (RowDispatchTemplates.h, admitDispatchRange): a multi-member
//     range with a storage-retype edge is declined unless the lane declares it, and a value read at its other
//     storage type gets a second tensor typed over the same memory (AclGraphBackend.cpp readAs), a bit-exact
//     retype inside one range.
//   - The position region an expanded OFFSET / BELOW enters: bindTypes binds INT32 compute over any storage it
//     holds (aclLaneStorageDomain), never INT64 (erasedIndexRegionMismatch checks the declaration against
//     bindTypes). The lane expands both over its IOTA constant.
kernelspec::LaneTableTraits aclLaneTraits() {
  return kernelspec::LaneTableTraits{true, kernelspec::LaneFoldOrder::DEVICE_BLOCK}
      .declared(kernelspec::LaneKind::DELEGATION)
      .withFmaPolicy(kernelspec::NativeFmaPolicy::SEPARATE)
      .retypingStorageViewsInRange()
      .withIndexRegionTypes({DataType::INT32});
}

// External linkage: AclLaneMetadata.h declares this in sd::graph, and
// KernelSpecConsistency.cpp's formatCheckableLaneExprOutcomeReport reads it
// from another translation unit.
// Mirrors AclKernelExprLane.cpp's aclExprTable(): every ExprOp that table
// assigns is assigned here too, with the same vendor op named and the same
// reject reason stated, so seal() sees the identical coverage and the vendor
// op list prints identically. Expands SD_ACL_EXPR_TRANSLATIONS
// (AclLaneMetadata.h) -- the ONE list -- exactly like
// CpuKernelExprMetadata.h's cpuMetadataTables() expands its own macro list,
// so no literal `ExprOp::FMOD` (etc.) text sits next to `.reject` at this
// call site (see the macro's own doc comment for why).
const kernelspec::ExprLaneTable<AclMetadataLane>& aclMetadataExprTable() {
  static const kernelspec::ExprLaneTable<AclMetadataLane> table = [] {
    kernelspec::ExprLaneTable<AclMetadataLane> lane;
    // The same declaration as the real table: a vendor op list. Every ExprOp the vendor implements is mapped to the
    // arm_compute function named in the list, every one it does not is a stated reject, and an op the list leaves
    // unassigned is a composite whose outcome seal() derives from its reach (COMPOSE, or a derived reject). The table
    // hosts no native region and supplies nothing.
    lane.delegatingVendorOps();
    // The real table's carrier fact (aclExprTable): positions rest on the S32 / F32 compute carrier.
    lane.positionsOnNarrowCarrier();
    // STATEMENT is unused here on purpose: a real statement name (kexprNeg,
    // kexprActivation, ...) is never looked up by an expansion that drops
    // its macro argument, so this metadata TU never needs those
    // AclKernelExprLane.cpp-local (HAVE_ARMCOMPUTE-gated) symbols to exist.
    // VENDOR and REASON are NOT dropped: they are the table data the report prints.
#define SD_ACL_MAP(OP, STATEMENT, VENDOR) lane.map(ExprOp::OP, aclMetadataExprStatement, nullptr, VENDOR);
#define SD_ACL_ADMIT(OP, STATEMENT, ADMISSION, VENDOR) \
  lane.map(ExprOp::OP, aclMetadataExprStatement, ADMISSION, VENDOR);
#define SD_ACL_REJECT(OP, REASON) lane.reject(ExprOp::OP, REASON);
    SD_ACL_EXPR_TRANSLATIONS(AclMetadataLane, SD_ACL_MAP, SD_ACL_ADMIT, SD_ACL_REJECT)
#undef SD_ACL_MAP
#undef SD_ACL_ADMIT
#undef SD_ACL_REJECT
    lane.seal(kernelspec::kEngineAcl);
    return lane;
  }();
  return table;
}

namespace {

// Mirrors AclKernelExprLane.cpp's aclTensorTable(): the same emit/expand/
// reject assignment per TensorOp (SD_ACL_TENSOR_TRANSLATIONS, the ONE list,
// vendor op names and reject reasons included) and the same covers()/
// contracts()/coversMonoid()/monoidSemantics()/holdsInputs()/holdsOutputs()
// declarations (declareAclTensorFacts, one definition for both tables) --
// all SDK-free DataType facts.
const kernelspec::TensorLaneTable<AclMetadataLane>& aclMetadataTensorTable() {
  static const kernelspec::TensorLaneTable<AclMetadataLane> table = [] {
    kernelspec::TensorLaneTable<AclMetadataLane> lane;
    // STATEMENT is unused here on purpose, for the reason aclMetadataExprTable() gives; VENDOR and REASON are the
    // table data the report prints.
#define SD_ACL_EMIT(OP, STATEMENT, VENDOR) lane.emit(TensorOp::OP, aclMetadataTensorStatement, VENDOR);
#define SD_ACL_EXPAND(OP) lane.expand(TensorOp::OP);
#define SD_ACL_TOKEN_REJECT(OP, REASON) lane.reject(TensorOp::OP, REASON);
    SD_ACL_TENSOR_TRANSLATIONS(SD_ACL_EMIT, SD_ACL_EXPAND, SD_ACL_TOKEN_REJECT)
#undef SD_ACL_EMIT
#undef SD_ACL_EXPAND
#undef SD_ACL_TOKEN_REJECT
    declareAclTensorFacts(lane);
    lane.seal(kernelspec::kEngineAcl);
    return lane;
  }();
  return table;
}

const kernelspec::KernelLane<AclMetadataLane>& aclMetadataKernelLane() {
  static const kernelspec::KernelLane<AclMetadataLane> lane{
      aclMetadataExprTable(), aclMetadataTensorTable(),
      // The same traits the real lane registers (aclKernelLane, AclKernelExprLane.cpp): one value, aclLaneTraits().
      aclLaneTraits(),
      // The same mappings the real lane registers (aclPrimitiveMappings,
      // above), so admission resolves the identical CONTRACT/1 and
      // CALIBRATED_CONTRACT/1 regions on either registration.
      aclPrimitiveMappings()};
  return lane;
}

}  // namespace

void ensureAclLaneMetadata() {
  // registerCheckableLaneTables stores `&aclMetadataKernelLane` (a function
  // pointer) only; it never calls it, so this static initializer can never
  // trigger seal() at library load -- the same lazy-accessor contract
  // kernelspec::registerLaneTables documents (RowDispatch.h).
  static const bool registered =
      kernelspec::registerCheckableLaneTables<AclMetadataLane>(kernelspec::kEngineAcl, &aclMetadataKernelLane);
  (void)registered;
}

namespace {
[[maybe_unused]] const bool kAclLaneMetadataRegistered = [] {
  ensureAclLaneMetadata();
  return true;
}();
}  // namespace

}  // namespace graph
}  // namespace sd
