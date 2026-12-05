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

// See NnapiLaneMetadata.h for why this file exists and what it does and
// does not prove. Every ExprOp/TensorOp assignment below is the one vendor op
// list NnapiKernelExprLane.cpp's nnapiExprTable()/nnapiTensorTable() expand
// too (SD_NNAPI_EXPR_TRANSLATIONS / SD_NNAPI_TENSOR_TRANSLATIONS: the same
// map/reject per token, each naming the ANEURALNETWORKS_* operation or the
// reason NNAPI has none), and the covers()/coversMonoid()/contracts()/
// holdsInputs()/holdsOutputs() declarations and the lane traits are the one
// definition declareNnapiTensorFacts / nnapiLaneTraits give both
// registrations. Nothing is transcribed by hand: the checkable table is the
// real table's own list.
//
// Unconditionally compiled on every backend: no `#if HAVE_NNAPI` anywhere
// in this file, no <android/NeuralNetworks.h> include, no NNAPI API call.

#include <graph/kernelspec/NnapiLaneMetadata.h>

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/CalibratedContraction.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/RowDispatchTemplates.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace sd {
namespace graph {

kernelspec::RouteVerdict NnapiMetadataLane::bindTypes(const kernelspec::LaneTypes& types) {
  const bool integralCompute = types.compute == DataType::INT32 || types.compute == DataType::BOOL;
  if (!integralCompute && types.compute != DataType::FLOAT32)
    return kernelspec::RouteVerdict::libraryLimit(
        "NNAPI_COMPUTE_TYPE",
        "NNAPI computes KernelExpr bodies in FLOAT32, INT32 or BOOL, not " + DataTypeUtils::asString(types.compute));
  // A BFLOAT16 output storage would be reached by narrowing into it, which NNAPI cannot do exactly: the named NARROW
  // gap (nnapiBf16NarrowLimit), the same verdict conversionRejection gives a NARROW into BFLOAT16.
  if (types.storage == DataType::BFLOAT16)
    return kernelspec::RouteVerdict::decline(kernelspec::RouteCause::LANE_TABLE_NARROW,
                                             kernelspec::routeTensorPrimitive(kernelspec::TensorOp::NARROW),
                                             std::string(kernelspec::kLaneTableNarrowPrefix) + "nnapi: " +
                                                 nnapiBf16NarrowLimit());
  if (!nnapiLaneStorageDomain(types.storage))
    return kernelspec::RouteVerdict::libraryLimit(
        "NNAPI_STORAGE_TYPE",
        "NNAPI has no operand type for output storage " + DataTypeUtils::asString(types.storage));
  compute = types.compute;
  storage = types.storage;
  integral = integralCompute;
  scalars = types.scalars;
  return "";
}

// The generic mapped-call hook the shared dispatch templates detect
// (KernelTemplates.h's HasMappedProgramCall), mirroring NnapiExprLane::
// emitMappedCall (NnapiKernelExprLane.cpp). It exists so the detector answers
// the same for this lane as for the real one: admission reads it through
// contractRegions / admitSlot / the program fingerprint, and each of those
// resolves the registered mappings (nnapiApiMappings below) without ever
// calling it. Every call site of emitMappedCall (KernelTemplates.h's
// emitContract, RowDispatchTemplates.h's wholeMatmulInput and emitMemberStage)
// is reached only from emitDispatch / emitDispatchStage / emitDispatchRange,
// which nothing instantiates for this lane, so the body is never invoked. A
// plain exception, not THROW_EXCEPTION -- see AclLaneMetadata.cpp's comment on
// the same choice.
std::vector<NnapiMetadataLane::Value> NnapiMetadataLane::emitMappedCall(const kernelspec::ResolvedProgramCall&,
                                                                        const std::vector<Value>&) {
  throw std::logic_error("NNAPI admission metadata cannot emit a mapped call; the real NNAPI lane (HAVE_NNAPI) emits");
}

// The ONE NNAPI API-mapping list: NnapiKernelExprLane.cpp's real registration
// (nnapiKernelLane) and this file's checkable registration
// (nnapiMetadataKernelLane) both pass it as their KernelLane's mappings, so
// admission on either reads the identical regions. It is pure kernelspec data
// -- no NNAPI SDK type, call or constant -- which is why it lives in this
// always-compiled file.
std::vector<kernelspec::ProgramApiMapping> nnapiApiMappings() {
  using Attribute = kernelspec::ProgramAttribute;
  using Kind = Attribute::Kind;
  kernelspec::ProgramApiMapping mapping = kernelspec::denseContractMapping(
      "android.nnapi", kNnapiBatchMatmulEntry, 6, DataType::FLOAT32,
      {{kNnapiBatchMatmulAdjointLeft, "", {"", Kind::INTEGERS, {0}, {}, ""}},
       {kNnapiBatchMatmulAdjointRight, "", {"", Kind::INTEGERS, {0}, {}, ""}}});
  // The calibrated packed-weight contraction (kernelspec::
  // CalibratedContraction.h) is the one quantized CONTRACT region this lane
  // delegates: an int8 symmetric activation x int8 per-output-channel filter
  // (requantized from the packed bytes through the ONE shared ggml decode)
  // -> int32 accumulator -> int8 result, exactly NNAPI per-channel INT8
  // CONV_2D (NnapiGraphBackend's buildQ4KConvOperation binds it). Route /
  // api / entry stay the same versioned vendor ABI every other mapping here
  // declares; the central CALIBRATED_CONTRACT/1 attributes are each projected
  // (identical source and target name) rather than re-derived, so selection
  // and identity remain the central describer's and no attribute is omitted.
  // Capability and boundary tuple come from the central metadata too: the
  // Edge TPU profile declares INT8 (and quantizedFormats GGML_Q4_K) exactly
  // for the device this lowering targets (populateNnapiDeviceProfile).
  kernelspec::ProgramApiMapping calibrated;
  calibrated.semantic = "CALIBRATED_CONTRACT/1";
  calibrated.route = kernelspec::ProgramRoute::DELEGATE;
  calibrated.api = "android.nnapi";
  calibrated.entry = "CONV_2D";
  calibrated.revision = 6;
  calibrated.capabilities = kernelspec::deviceCapabilityBit(kernelspec::DeviceCapability::MATRIX_UNIT) |
                            kernelspec::deviceCapabilityBit(kernelspec::DeviceCapability::INT8);
  calibrated.operands = {0, 1};
  calibrated.results = {0};
  // The region's compute/storage are the presented row's own (the evidence
  // tuple F32 x I8 -> F32/F16; the INT32 accumulator and the INT8 boundary
  // storages are the projected quantized tuple's own fields below).
  calibrated.computeTypes = {DataType::FLOAT32, DataType::HALF};
  calibrated.storageTypes = {DataType::FLOAT32, DataType::HALF};
  // The one shared CALIBRATED_CONTRACT/1 tuple (CalibratedContraction.h/.cpp):
  // also read by AclLaneMetadata.cpp's aclPrimitiveMappings and by
  // describeCalibratedContraction itself, never restated per lane.
  calibrated.contracts = {kernelspec::calibratedContractSignature()};
  // Every central attribute is projected verbatim (same source and target
  // name), one entry per attribute the region publishes, in region order --
  // an omission is a rejection, never an ABI default. The name list itself
  // is CalibratedContraction.h's calibratedContractAttributeNames(), not
  // restated here (AclLaneMetadata.cpp's aclPrimitiveMappings reads the
  // identical shared list for this same region).
  for (const std::string& name : kernelspec::calibratedContractAttributeNames()) {
    calibrated.attributes.push_back({name, name, {}});
  }
  return {mapping, calibrated};
}

namespace {

using kernelspec::ExprOp;
using kernelspec::TensorOp;

// Never actually invoked: nothing calls emitDispatch on this lane. A plain
// exception, not THROW_EXCEPTION -- see AclLaneMetadata.cpp's comment on
// the same choice.
NnapiMetadataLane::Value nnapiMetadataExprStatement(
    NnapiMetadataLane&, const kernelspec::ExprStatementArgs<NnapiMetadataLane::Value>&) {
  throw std::logic_error("NNAPI admission metadata cannot emit a model; the real NNAPI lane (HAVE_NNAPI) emits");
}

std::vector<NnapiMetadataLane::Value> nnapiMetadataTensorStatement(
    NnapiMetadataLane&, const kernelspec::TensorTokenArgs<NnapiMetadataLane::Value>&) {
  throw std::logic_error(
      "NNAPI admission metadata cannot emit a tensor primitive; the real NNAPI lane (HAVE_NNAPI) emits");
}

const kernelspec::TensorLaneTable<NnapiMetadataLane>& nnapiMetadataTensorTable();

// NOT a template -- see NnapiLaneMetadata.h's header comment. Internal
// linkage (anonymous namespace): the real NnapiKernelExprLane.cpp defines
// its own, separate, same-named function over NnapiExprLane; the two never
// collide because each is local to its own translation unit, and the
// SD_NNAPI_EXPR_TRANSLATIONS macro resolves the bare name independently at
// each expansion site.
kernelspec::RouteVerdict admitStorageRoundCastable(const NnapiMetadataLane& lane, const kernelspec::ExprNode&) {
  kernelspec::RouteVerdict illegal =
      nnapiMetadataTensorTable().conversionRejection(kernelspec::TensorOp::NARROW, lane.compute, lane.storage);
  if (!illegal.empty()) return illegal;
  return nnapiMetadataTensorTable().conversionRejection(kernelspec::TensorOp::WIDEN, lane.storage, lane.compute);
}

}  // namespace

// The lane-wide traits both registrations declare (NnapiLaneMetadata.h): the real
// registration (nnapiKernelLane, NnapiKernelExprLane.cpp) passes the same value.
// A DELEGATION lane over whole tensors with NNAPI's native FMA policy
// (kNnapiNativeFmaPolicy, VENDOR_DECIDES, shared with the ADD/SUB admission) and
// no native-region mechanism: NNAPI's public API has no custom-operation or
// extension point, so a vendor op list supplies no native kernel. The position
// region an expanded OFFSET / BELOW enters: bindTypes computes in FLOAT32,
// INT32 or BOOL, never INT64, so the index region is INT32 only
// (erasedIndexRegionMismatch checks the declaration against bindTypes); the
// lane expands both over its IOTA constant.
kernelspec::LaneTableTraits nnapiLaneTraits() {
  return kernelspec::LaneTableTraits{/*wholeSpace=*/true}
      .declared(kernelspec::LaneKind::DELEGATION)
      .withFmaPolicy(kNnapiNativeFmaPolicy)
      .withIndexRegionTypes({DataType::INT32});
}

// External linkage: NnapiLaneMetadata.h declares this in sd::graph, and
// KernelSpecConsistency.cpp's formatCheckableLaneExprOutcomeReport reads it
// from another translation unit.
// Expands SD_NNAPI_EXPR_TRANSLATIONS (NnapiLaneMetadata.h) -- the ONE list the
// real nnapiExprTable() (NnapiKernelExprLane.cpp) expands too, exactly like
// AclLaneMetadata.cpp's aclMetadataExprTable() -- so seal() sees the identical
// vendor op list. STATEMENT is unused here on purpose (every metadata statement
// throws: nothing emits on this lane); VENDOR and REASON are the table data the
// vendor op list report prints. The table is sealed as a vendor op list
// (delegatingVendorOps): a rejected op is the vendor's terminal answer, and no
// op is supplied.
const kernelspec::ExprLaneTable<NnapiMetadataLane>& nnapiMetadataExprTable() {
  static const kernelspec::ExprLaneTable<NnapiMetadataLane> table = [] {
    kernelspec::ExprLaneTable<NnapiMetadataLane> lane;
    lane.delegatingVendorOps();
    // The real table's carrier fact (nnapiExprTable): positions rest on the INT32 / FLOAT32 compute code.
    lane.positionsOnNarrowCarrier();
#define SD_NNAPI_MAP(OP, STATEMENT, VENDOR) lane.map(ExprOp::OP, nnapiMetadataExprStatement, nullptr, VENDOR);
#define SD_NNAPI_ADMIT(OP, STATEMENT, ADMISSION, VENDOR) \
  lane.map(ExprOp::OP, nnapiMetadataExprStatement, ADMISSION, VENDOR);
#define SD_NNAPI_REJECT(OP, REASON) lane.reject(ExprOp::OP, REASON);
    SD_NNAPI_EXPR_TRANSLATIONS(NnapiMetadataLane, SD_NNAPI_MAP, SD_NNAPI_ADMIT, SD_NNAPI_REJECT)
#undef SD_NNAPI_MAP
#undef SD_NNAPI_ADMIT
#undef SD_NNAPI_REJECT
    lane.seal(kernelspec::kEngineNnapi);
    return lane;
  }();
  return table;
}

namespace {

// Expands SD_NNAPI_TENSOR_TRANSLATIONS (NnapiLaneMetadata.h) -- the ONE TensorOp
// list the real nnapiTensorTable() (NnapiKernelExprLane.cpp) expands too -- and
// declares the facts that are not tokens through declareNnapiTensorFacts (the
// operand types, the contraction, the reductions' coverage and library
// semantics, presentsWholeTensors, the vendor-op-list seal), the one definition
// the real table calls as well. STATEMENT is unused here on purpose (every
// metadata statement throws: nothing emits on this lane).
const kernelspec::TensorLaneTable<NnapiMetadataLane>& nnapiMetadataTensorTable() {
  static const kernelspec::TensorLaneTable<NnapiMetadataLane> table = [] {
    kernelspec::TensorLaneTable<NnapiMetadataLane> lane;
#define SD_NNAPI_EMIT(OP, STATEMENT, VENDOR) lane.emit(TensorOp::OP, nnapiMetadataTensorStatement, VENDOR);
#define SD_NNAPI_EXPAND(OP) lane.expand(TensorOp::OP);
#define SD_NNAPI_TOKEN_REJECT(OP, REASON) lane.reject(TensorOp::OP, REASON);
    SD_NNAPI_TENSOR_TRANSLATIONS(SD_NNAPI_EMIT, SD_NNAPI_EXPAND, SD_NNAPI_TOKEN_REJECT)
#undef SD_NNAPI_EMIT
#undef SD_NNAPI_EXPAND
#undef SD_NNAPI_TOKEN_REJECT
    declareNnapiTensorFacts(lane);
    lane.seal(kernelspec::kEngineNnapi);
    return lane;
  }();
  return table;
}

const kernelspec::KernelLane<NnapiMetadataLane>& nnapiMetadataKernelLane() {
  static const kernelspec::KernelLane<NnapiMetadataLane> lane{
      nnapiMetadataExprTable(), nnapiMetadataTensorTable(),
      // The one trait set (NnapiLaneMetadata.h / above): the real registration (nnapiKernelLane,
      // NnapiKernelExprLane.cpp) passes the same value.
      nnapiLaneTraits(),
      // The same mappings the real lane registers (nnapiApiMappings, above),
      // so admission resolves the identical CONTRACT/1 and
      // CALIBRATED_CONTRACT/1 regions on either registration.
      nnapiApiMappings()};
  return lane;
}

}  // namespace

void ensureNnapiLaneMetadata() {
  // registerCheckableLaneTables stores `&nnapiMetadataKernelLane` (a
  // function pointer) only; it never calls it, so this static initializer
  // can never trigger seal() at library load -- the same lazy-accessor
  // contract kernelspec::registerLaneTables documents (RowDispatch.h).
  static const bool registered =
      kernelspec::registerCheckableLaneTables<NnapiMetadataLane>(kernelspec::kEngineNnapi, &nnapiMetadataKernelLane);
  (void)registered;
}

namespace {
[[maybe_unused]] const bool kNnapiLaneMetadataRegistered = [] {
  ensureNnapiLaneMetadata();
  return true;
}();
}  // namespace

}  // namespace graph
}  // namespace sd
