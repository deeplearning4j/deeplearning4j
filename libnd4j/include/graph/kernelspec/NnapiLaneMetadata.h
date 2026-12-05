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
// NNAPI's compiler-free admission surface (ADR-0141 addendum) and the vendor
// op list of the NNAPI delegation lane (ADR-0184).
// See AclLaneMetadata.h's header comment for the full rationale -- this file
// is the exact same idea applied to NnapiKernelExprLane.cpp's tables.
//
// NnapiKernelExprLane.cpp's real ExprLaneTable<NnapiExprLane> /
// TensorLaneTable<NnapiExprLane> are wholly inside `#if HAVE_NNAPI`. On a
// non-Android host (HAVE_NNAPI == 0) none of that ever compiles, so a
// structural defect in the table's SHAPE is invisible until an Android
// build happens to exercise it.
//
// NnapiLaneMetadata.{h,cpp} is the SDK-free projection of that same shape,
// compiled and sealed on EVERY build (CPU, CUDA and Vulkan alike, hence
// graph/kernelspec) regardless of HAVE_NNAPI. It never includes
// <android/NeuralNetworks.h> and never calls an NNAPI API.
//
// This is NOT the planner-visible registration. NnapiLaneMetadata.cpp
// registers this table into kernelspec::registerCheckableLaneTables (the
// catalog-gate-only registry, RowDispatch.h), never
// kernelspec::registerLaneTables (the registry GraphBackend admission
// reads). NnapiGraphBackend itself, and the real kEngineNnapi registration
// in NnapiKernelExprLane.cpp, both stay entirely inside `#if HAVE_NNAPI`: a
// dispatch can be admitted onto engine "nnapi" ONLY when the real backend
// and its real table are compiled in (an Android toolchain). Registering this
// metadata table can never make "nnapi" selectable on a non-Android host. It
// is what lets the delegation vendor op list report (DelegationVendorOpList.h)
// print the NNAPI block on a host that has no NNAPI SDK: the checkable table
// is the real table's own list, not a copy of it.
//
// The ONE lists (ADR-0141, ADR-0184): SD_NNAPI_EXPR_TRANSLATIONS and
// SD_NNAPI_TENSOR_TRANSLATIONS below are the vendor op list of the lane --
// the ANEURALNETWORKS_* operation each ExprOp / TensorOp token translates to,
// and a stated reason for every token NNAPI implements no operation for.
// NnapiKernelExprLane.cpp (real statements) and NnapiLaneMetadata.cpp
// (metadata-only statement) both expand them, and declareNnapiTensorFacts /
// nnapiLaneTraits are the one definition of everything else the two tables
// and the two registrations declare, so the checkable table cannot differ
// from the real one.
//
// Single-source predicate and single-source table shape, the same treatment
// as AclLaneMetadata.h: admitDivNotIntegral below is a TEMPLATE over `Lane`,
// reading only the portable `integral` field both NnapiExprLane (the real
// lane) and NnapiMetadataLane carry, so NnapiKernelExprLane.cpp instantiates
// it over NnapiExprLane instead of keeping its own separately-named copy.
// admitStorageRoundCastable is NOT a template here: its logic calls back
// into ITS OWN TU's tensor table (nnapiTensorTable()'s
// TensorLaneTable<NnapiExprLane> in the real file,
// nnapiMetadataTensorTable()'s TensorLaneTable<NnapiMetadataLane> here) via
// TensorLaneTable<Lane>::conversionRejection, so each TU defines its own
// same-named, internal-linkage admitStorageRoundCastable -- the X-macro
// below passes the bare name, which the preprocessor substitutes at each
// expansion site, where ordinary (non-template) lookup finds that TU's own
// local overload. See SD_NNAPI_EXPR_TRANSLATIONS below.

#ifndef LIBND4J_NNAPI_LANE_METADATA_H
#define LIBND4J_NNAPI_LANE_METADATA_H

#include <config.h>

#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/KernelLaneTables.h>
#include <graph/kernelspec/NumericsPermission.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/RowDispatch.h>

#include <string>
#include <vector>

namespace sd {
namespace graph {

// Every operand type NNAPI's lane ever binds at all -- the element kinds nnapiStorageElements()
// (NnapiElements.h) maps: FLOAT32 and FLOAT16 floats (no BFLOAT16 or FLOAT64 tensor type), INT32
// and BOOL (TENSOR_BOOL8). One predicate for NnapiMetadataLane::bindTypes and the holds/covers
// declarations below; INT8/UINT8 stay unmapped (no scale/zero-point plumbing). BFLOAT16 is not in it: a BFLOAT16
// input binds as its bytes and is read as its exact FLOAT32 widen (holdsInputs below; NnapiKernelExprLane.cpp's
// nnapiBf16Widen), and nothing narrows into it (nnapiBf16NarrowLimit), so it is never a storage the lane computes.
inline bool nnapiLaneStorageDomain(DataType type) {
  const kernelspec::ElementTypeInfo& info = kernelspec::elementTypeInfo(type);
  return info.kind == kernelspec::ElementKind::F32 || info.kind == kernelspec::ElementKind::F16 ||
         info.kind == kernelspec::ElementKind::S32 || info.isBool();
}

// The lane's value space: an admission-only placeholder, never an operand
// index into a real ANeuralNetworksModel. This struct holds no builder or
// model of its own: like AclMetadataLane (AclLaneMetadata.h), it has no
// emission hook beyond the fail-closed emitMappedCall both twins share, and
// its probeEmission (declared on the struct below under `#if HAVE_NNAPI`;
// AclMetadataLane's is under `#if HAVE_ARMCOMPUTE`) delegates to the real
// lane's own probeEmission instead of building anything itself. The shared
// admission walk (KernelExprEmitter.h's
// checkExprLane/legality, MapTemplates.h's admitIndexRead) DOES call a small
// lane-contract subset -- inputCount()/scalarCount()/integerWidth()/bind()
// -- so those stay, mirrored from NnapiExprLane's own
// (NnapiKernelExprLane.cpp) exactly.
struct NnapiMetadataValue {};

struct NnapiMetadataLane {
  using Value = NnapiMetadataValue;
  using Index = LongType;
  static constexpr bool wholeSpace = true;

  // Portable mirrors of NnapiExprLane's own `compute` / `storage` /
  // `integral` / `scalars` / `inputTotal` fields (NnapiKernelExprLane.cpp):
  // bindTypes/bind below set them the same way, without the
  // ANeuralNetworksOperandType-coded side of that lane's bindTypes.
  DataType compute = DataType::FLOAT32;
  DataType storage = DataType::FLOAT32;
  bool integral = false;
  std::vector<double> scalars;
  int inputTotal = 0;
  DataType accumulatorType() const { return compute; }
  int inputCount() const { return inputTotal; }
  int scalarCount() const { return static_cast<int>(scalars.size()); }
  // Mirrors NnapiExprLane::integerWidth(): admission accepts INTEGRAL
  // compute only at exactly INT32, so this is always 32 when integral.
  int integerWidth() const { return integral ? 32 : 0; }
  // The walk's lane contract (KernelExprEmitter.h), mirrored from
  // NnapiExprLane the same way every other accessor above is: bindTypes
  // (NnapiLaneMetadata.cpp) binds `compute` to types.compute verbatim, so
  // accumulatorType() above and boundCompute() here answer the same field.
  DataType boundCompute() const { return compute; }
  double scalarValue(int ordinal) const { return scalars.at(static_cast<size_t>(ordinal)); }

  // Mirrors NnapiExprLane::bindTypes (NnapiKernelExprLane.cpp).
  kernelspec::RouteVerdict bindTypes(const kernelspec::LaneTypes& types);

  // Mirrors NnapiExprLane::bind (NnapiKernelExprLane.cpp), minus storing the
  // real operand Values themselves -- this lane never emits, so only the
  // input count the shared admission walk reads (inputCount(),
  // KernelExprEmitter.h's checkExprLane) needs to be correct.
  void bind(const kernelspec::ExprGraph&, std::vector<Value> values) {
    inputTotal = static_cast<int>(values.size());
  }

  // Mirrors NnapiExprLane::emitMappedCall (NnapiKernelExprLane.cpp): the
  // generic mapped-call hook KernelTemplates.h's HasMappedProgramCall detects.
  // Admission reads the detection (RowDispatchTemplates.h's contractRegions,
  // admitSlot and program fingerprint resolve the registered mappings only
  // when it holds), so this lane declares it to answer the same as the real
  // one. Defined in NnapiLaneMetadata.cpp; it never runs, because every call
  // site is an emission path (emitDispatch) that nothing instantiates here.
  std::vector<Value> emitMappedCall(const kernelspec::ResolvedProgramCall& call, const std::vector<Value>& operands);

  // Mirrors NnapiExprLane's `graph` / bindExprGraph: the body graph the walk
  // binds (KernelExprEmitter.h's ExprGraphScope), read by admitNnapiSum.
  mutable const kernelspec::ExprGraph* graph = nullptr;
  const kernelspec::ExprGraph* bindExprGraph(const kernelspec::ExprGraph* body) const {
    const kernelspec::ExprGraph* previous = graph;
    graph = body;
    return previous;
  }

#if HAVE_NNAPI
  // ADR-0141 (EmissionProbe.h): this member exists so the checkable twin's
  // HasProbeEmission<NnapiMetadataLane> equals HasProbeEmission<NnapiExprLane>;
  // the static_assert in NnapiKernelExprLane.cpp pins that equality. The twin
  // is registered through registerCheckableLaneTables (NnapiLaneMetadata.cpp),
  // while the planner-visible kEngineNnapi registration registers the real
  // NnapiExprLane (NnapiKernelExprLane.cpp), so crossCheckProbeCoverage
  // (KernelSpecConsistency.cpp), which walks registeredLaneTables() only,
  // reads the real lane's flag; no gate reads the twin's.
  // It holds no ANeuralNetworksModel of its own (this file is deliberately
  // SDK-free and compiled on every backend regardless of HAVE_NNAPI -- see
  // this file's header comment), so an Android build delegates to the real
  // lane's own probeEmission against nnapiKernelLane() -- the same shape
  // AclMetadataLane (AclLaneMetadata.h, under HAVE_ARMCOMPUTE), CpuMetadataLane
  // (CpuKernelExprLane.cpp) and VulkanMetadataLane
  // (VulkanLaneMetadata.h/VulkanOpLowerings.cpp) use. Defined in
  // NnapiKernelExprLane.cpp, which is itself entirely `#if HAVE_NNAPI`, next
  // to NnapiExprLane::probeEmission. On a build without HAVE_NNAPI this member
  // does not exist, so HasProbeEmission<NnapiMetadataLane> is false_type there;
  // the real lane is not built and kEngineNnapi is not registered either.
  kernelspec::ProbeResult probeEmission(const kernelspec::KernelLane<NnapiMetadataLane>& tables,
                                        const kernelspec::RowDispatch& dispatch);
#endif  // HAVE_NNAPI
};

// NNAPI's native FMA/contraction policy (LaneTableTraits::fmaPolicy), the one
// declaration both registrations (nnapiKernelLane, NnapiKernelExprLane.cpp;
// nnapiMetadataKernelLane, NnapiLaneMetadata.cpp) and admitNnapiSum read. The
// lane emits each ADD/SUB/MUL as its own ANEURALNETWORKS_* operation, but the
// device driver compiles the model and decides any floating-point contraction
// of a product into a sum itself; nothing in the NNAPI contract pins it and the
// lane has no per-node barrier. VENDOR_DECIDES: a product-fed sum is admitted
// only under the approximate-numerics permission (FmaSumContraction.h).
inline constexpr kernelspec::NativeFmaPolicy kNnapiNativeFmaPolicy = kernelspec::NativeFmaPolicy::VENDOR_DECIDES;

// The NNAPI BATCH_MATMUL ABI entry and its two boolean attributes, declared
// once: nnapiApiMappings (the registered dense CONTRACT/1 mapping,
// NnapiLaneMetadata.cpp) names them and NnapiExprLane::emitMappedCall (the
// vendor ABI interpreter, NnapiKernelExprLane.cpp) matches a resolved call
// against the same names.
inline constexpr const char* kNnapiBatchMatmulEntry = "BATCH_MATMUL";
inline constexpr const char* kNnapiBatchMatmulAdjointLeft = "adj_x";
inline constexpr const char* kNnapiBatchMatmulAdjointRight = "adj_y";

// DIV: ANEURALNETWORKS_DIV on TENSOR_INT32 is documented FLOOR division
// (NeuralNetworksTypes.h: "performs floor division, -5 // 2 = -3"), while
// KernelExpr's integral DIV truncates toward zero (C), so the two differ for
// every negative inexact quotient. The truncating quotient is the floor
// quotient corrected by one when the remainder is non-zero and the signs
// differ, and that correction needs the product floor(x / y) * y to be formed
// without overflow -- INT32 ADD / SUB / MUL overflow is unspecified in NNAPI, so
// the correction is not bit-exact over the whole INT32 domain (INT_MIN and its
// neighbours). The lane therefore delegates only the floating DIV
// (TENSOR_FLOAT32 / TENSOR_FLOAT16 round to nearest like native) and declines an
// INTEGRAL invocation with that reason. Reads only `lane.integral`: true of
// NnapiExprLane (the real lane, NnapiKernelExprLane.cpp) and NnapiMetadataLane
// alike.
template <typename Lane>
kernelspec::RouteVerdict admitDivNotIntegral(const Lane& lane, const kernelspec::ExprNode&) {
  if (!lane.integral) return kernelspec::RouteVerdict();
  return "ANEURALNETWORKS_DIV on TENSOR_INT32 is floor division while KernelExpr's integral DIV truncates toward "
         "zero, and the truncating correction needs INT32 multiply and subtract overflow semantics NNAPI leaves "
         "unspecified, so no bit-exact integral quotient is delegated";
}

// ADD/SUB admission under kNnapiNativeFmaPolicy, over the shared walk
// (kernelspec::admitFmaSum). Reads only the portable `integral` / `compute` /
// `storage` / `graph` fields both lanes carry. An integral sum has no
// contraction to decide; a float one with no bound graph declines (the
// pointer overload's fail-closed answer). This lane maps no node policy, so
// an annotated node (computeType / noContraction) never reaches here.
template <typename Lane>
kernelspec::RouteVerdict admitNnapiSum(const Lane& lane, const kernelspec::ExprNode& node) {
  if (lane.integral || !kernelspec::elementTypeInfo(lane.compute).isFloat()) return kernelspec::RouteVerdict();
  const DataType computeType = lane.compute;
  const int bits = kernelspec::elementTypeInfo(computeType).storageBits;
  const int storageBits =
      lane.storage == DataType::UNKNOWN ? 0 : kernelspec::elementTypeInfo(lane.storage).storageBits;
  return kernelspec::admitFmaSum(
      lane.graph, node,
      kernelspec::contractionWalkPolicy(
          kNnapiNativeFmaPolicy, computeType, [computeType]() { return computeType; },
          [bits, storageBits]() { return kernelspec::storageRoundIsIdentity(bits, storageBits); }, nullptr));
}

// EXP/LOG/SIN/POW/TANH: NNAPI has a direct operation code for each
// (ANEURALNETWORKS_EXP/LOG/SIN/POW/TANH, TENSOR_FLOAT16 and TENSOR_FLOAT32),
// but it runs on whichever vendor driver Android selects for the model
// (Hexagon DSP / Mali / Adreno GPU / a dedicated NPU / NNAPI's own CPU
// reference) with no source to inspect, no documented accuracy bound (the
// NNAPI contract allows an accelerator's result to differ from the CPU
// reference) and no bit-for-bit check against native's sd_exp/sd_log/sd_sin/
// sd_pow/sd_tanh. The vendor implements the op, so the lane runs it; its
// distance from native is a parity-test tolerance (NumericsPermission.h), never
// a decline. Same predicate shape as admitAclTranscendental (AclLaneMetadata.h).
//
// COS and TAN have no ANEURALNETWORKS_* operation code (NeuralNetworksTypes.h
// lists no cosine or tangent), so they have no entry here: composeCos /
// composeTan (KernelExprMath.cpp) reach SIN, which seal() maps above, so their
// outcome derives from that reach.
template <typename Lane>
kernelspec::RouteVerdict admitNnapiTranscendental(const Lane& lane, const kernelspec::ExprNode&) {
  if (lane.compute != DataType::FLOAT32)
    return "NNAPI's transcendental operations take TENSOR_FLOAT16 or TENSOR_FLOAT32 and this lane computes "
           "FLOAT32 only";
  return kernelspec::RouteVerdict();
}

// The ONE ExprOp list (ADR-0141, this file's header comment; ADR-0184, the
// vendor op list of the NNAPI delegation lane): every ExprOp
// NnapiKernelExprLane.cpp's nnapiExprTable() assigns. NnapiKernelExprLane.cpp
// (LANE=NnapiExprLane, real statements) and NnapiLaneMetadata.cpp
// (LANE=NnapiMetadataLane, metadata-only statement) both expand this exact
// macro. `admitStorageRoundCastable` is a bare name, not a template -- see
// this header's comment above. The real statement names (kexprInput,
// kexprUnary, ...) are tokens in the list but unused by the metadata
// expansion (its SD_NNAPI_MAP/SD_NNAPI_ADMIT macros ignore the STATEMENT
// parameter), so this metadata TU never needs those NnapiKernelExprLane.cpp-
// local (HAVE_NNAPI-gated) symbols to exist.
//
//   MAP(op, statement, vendorOp)              a scalar statement, no admission
//   ADMIT(op, statement, admission, vendorOp) a scalar statement with its admission
//   REJECT(op, reason)                        the vendor implements no operation for `op`
//
// `vendorOp` names the NNAPI operation code the statement translates to (the
// whole chain of operations, joined with '+', when the vendor's own convention
// needs a fix-up: the narrow/widen pair of a storage round, the cast, fold and
// lookup of an index gather). Every REJECT states what the vendor lacks; a
// rejected op is the vendor op list's terminal answer (ExprLaneTable::reject
// on a table sealed with delegatingVendorOps()), never a native supply: NNAPI's
// public API has no custom-operation or extension point a framework can use to
// splice host code into a compiled ANeuralNetworksModel, so this lane runs no
// native region and a slot reaching a rejected op runs on another lane. An op
// this list does not name is a composite whose shared composition
// (KernelExprMath.cpp) the central translation expands onto the operations
// named here -- MIN, MAX, CEIL, TRUNC, RINT, ROUND, COS, TAN, ERF, ERFC, ... --
// and seal() derives its outcome from that reach: COMPOSE when every op it
// reaches is listed, a derived reject otherwise. ROTL/ROTR are integral-only
// ops the central integral composition expands before any walk, so a
// delegation lane states nothing for them (KernelExprEmitter.h's seal()).
// This list states no composition of its own and supplies no native kernel or
// region; a derived COMPOSE is the one central composition over listed vendor ops
// (user ruling 2026-11-21), reported as a DELEGATION_COMPOSED line.
//
// MIN/MAX are not mapped to ANEURALNETWORKS_MINIMUM / MAXIMUM: the NNAPI
// reference documents no NaN rule for either, so every vendor driver is free to
// differ from native's position-asymmetric sd_min/sd_max on a NaN operand (and
// from each other). The central composition over CMP_* and SELECT is bit-exact.
// FMA is left unassigned for the same derivation (composeFmaTernary reaches only
// MUL and ADD), and so is every composition that reaches only listed ops.
#define SD_NNAPI_EXPR_TRANSLATIONS(LANE, MAP, ADMIT, REJECT)                                                         \
  /* Operands and constants: the lane's own model operands, never an operation of the vendor. */                     \
  MAP(INPUT, kexprInput, "ANeuralNetworksModel_addOperand")                                                         \
  MAP(SCALAR_PARAM, kexprConstant, "ANeuralNetworksModel_setOperandValue(constant)")                               \
  MAP(CONST_F, kexprConstant, "ANeuralNetworksModel_setOperandValue(constant)")                                    \
  MAP(NEG, kexprUnary, "ANEURALNETWORKS_NEG")                                                                       \
  MAP(ABS, kexprUnary, "ANEURALNETWORKS_ABS")                                                                       \
  MAP(SQRT, kexprUnary, "ANEURALNETWORKS_SQRT")                                                                     \
  MAP(FLOOR, kexprUnary, "ANEURALNETWORKS_FLOOR")                                                                   \
  MAP(NOT, kexprNot, "ANEURALNETWORKS_LOGICAL_NOT")                                                                 \
  ADMIT(ADD, kexprArith, admitNnapiSum<LANE>, "ANEURALNETWORKS_ADD")                                                \
  ADMIT(SUB, kexprArith, admitNnapiSum<LANE>, "ANEURALNETWORKS_SUB")                                                \
  MAP(MUL, kexprArith, "ANEURALNETWORKS_MUL")                                                                       \
  ADMIT(DIV, kexprArith, admitDivNotIntegral<LANE>, "ANEURALNETWORKS_DIV")                                          \
  MAP(CMP_LT, kexprCompare, "ANEURALNETWORKS_LESS")                                                                 \
  MAP(CMP_LE, kexprCompare, "ANEURALNETWORKS_LESS_EQUAL")                                                           \
  MAP(CMP_GT, kexprCompare, "ANEURALNETWORKS_GREATER")                                                              \
  MAP(CMP_GE, kexprCompare, "ANEURALNETWORKS_GREATER_EQUAL")                                                        \
  MAP(CMP_EQ, kexprCompare, "ANEURALNETWORKS_EQUAL")                                                                \
  MAP(CMP_NE, kexprCompare, "ANEURALNETWORKS_NOT_EQUAL")                                                            \
  MAP(AND, kexprLogical, "ANEURALNETWORKS_LOGICAL_AND")                                                             \
  MAP(OR, kexprLogical, "ANEURALNETWORKS_LOGICAL_OR")                                                               \
  MAP(SELECT, kexprSelect, "ANEURALNETWORKS_SELECT")                                                                \
  ADMIT(STORAGE_ROUND, kexprStorageRound, admitStorageRoundCastable,                                                \
        "ANEURALNETWORKS_CAST(narrow)+ANEURALNETWORKS_CAST(widen)")                                                 \
  /* ExprOp::FMA (contractFmaSumGraph's SERIAL_FMA K-step) is left unassigned on purpose: its own central */       \
  /* composition (KernelExprMath.cpp) reaches only MUL/ADD, both mapped above, so seal() derives COMPOSE. */       \
  /* EXP/LOG/SIN/POW/TANH: real ANEURALNETWORKS_* operation codes; the vendor implements them, so they */        \
  /* run (NumericsPermission.h tolerance). COS/TAN have no operation code; composeCos/composeTan */                \
  /* reach SIN, so seal() derives their outcome. */                                                               \
  ADMIT(EXP, kexprNnapiTranscendental, admitNnapiTranscendental<LANE>, "ANEURALNETWORKS_EXP")                       \
  ADMIT(LOG, kexprNnapiTranscendental, admitNnapiTranscendental<LANE>, "ANEURALNETWORKS_LOG")                       \
  ADMIT(SIN, kexprNnapiTranscendental, admitNnapiTranscendental<LANE>, "ANEURALNETWORKS_SIN")                       \
  ADMIT(POW, kexprArith, admitNnapiTranscendental<LANE>, "ANEURALNETWORKS_POW")                                     \
  ADMIT(TANH, kexprNnapiTranscendental, admitNnapiTranscendental<LANE>, "ANEURALNETWORKS_TANH")                    \
  REJECT(LOG10,                                                                                                     \
         "NNAPI has ANEURALNETWORKS_LOG (the natural logarithm) and no base-10 logarithm operation code: "         \
         "log(x) / ln(10) is two roundings where native's log10 is ADR-0196's composition, rounded once")          \
  REJECT(LOG2,                                                                                                      \
         "NNAPI has ANEURALNETWORKS_LOG (the natural logarithm) and no base-2 logarithm operation code: "          \
         "log(x) / ln(2) is two roundings where native's log2 is ADR-0196's composition, rounded once")            \
  REJECT(FMOD,                                                                                                      \
         "NNAPI has no fmod or mod operation code, and x - y * trunc(x / y) over ANEURALNETWORKS_DIV and "         \
         "ANEURALNETWORKS_FLOOR rounds the quotient: it is not bit-exact against native fmod once |x / y| "        \
         "exceeds 2^24, and ANEURALNETWORKS_DIV on TENSOR_INT32 is floor division, so no exact integral fmod "     \
         "exists either")                                                                                          \
  REJECT(BIT_AND,                                                                                                   \
         "NNAPI has no bitwise operation code: ANEURALNETWORKS_LOGICAL_AND takes TENSOR_BOOL8 only, not this "     \
         "lane's INT32 carrier")                                                                                   \
  REJECT(BIT_OR,                                                                                                    \
         "NNAPI has no bitwise operation code: ANEURALNETWORKS_LOGICAL_OR takes TENSOR_BOOL8 only, not this "      \
         "lane's INT32 carrier")                                                                                   \
  REJECT(BIT_XOR,                                                                                                   \
         "NNAPI has no bitwise operation code: no ANEURALNETWORKS_* operation computes an exclusive or of "        \
         "TENSOR_INT32 operands")                                                                                  \
  REJECT(BIT_NOT,                                                                                                   \
         "NNAPI has no bitwise operation code: ANEURALNETWORKS_LOGICAL_NOT takes TENSOR_BOOL8 only, not this "     \
         "lane's INT32 carrier")                                                                                   \
  REJECT(SHL,                                                                                                       \
         "NNAPI has no shift operation code, and ANEURALNETWORKS_MUL by a power of two does not reproduce "        \
         "native's shift: INT32 overflow is unspecified and a count of the type's width and above is not "         \
         "representable")                                                                                          \
  REJECT(SHR,                                                                                                       \
         "NNAPI has no shift operation code, and ANEURALNETWORKS_DIV by a power of two cannot take a "             \
         "per-element count (no integer power operation) or a count of the type's width and above")                \
  REJECT(POSITION_WORD,                                                                                             \
         "POSITION_WORD is the low or high 32-bit word of an element's full flat index, the counter of a "         \
         "Philox4x32-10 row: NNAPI implements no operation that exposes it, and the row's mixing network "         \
         "(32-bit multiply-high, XOR, shifts) has no vendor operation either (BIT_XOR, SHL, SHR)")                 \
  /* OUTPUT_COORD (ADR-0134) / REDUCE_POSITION (ADR-0141): per-element coordinate leaves. The coordinate */       \
  /* of an element is a function of the output (or reduced-axes) extents alone, so like FILL it is a */           \
  /* model-build-time constant: the exact TENSOR_INT32 / TENSOR_FLOAT32 integer values written into the */        \
  /* model as an operand value, a named operand and not an operation of the vendor. NNAPI has no range */         \
  /* or iota operation code (ANEURALNETWORKS_FILL fills one scalar), so this is the only route. */                \
  MAP(OUTPUT_COORD, kexprOutputCoord, "ANeuralNetworksModel_setOperandValue(constant)")                            \
  /* OUTPUT_EXTENT: the bound OUTPUT_COORD's coordinate stays below -- the extent of one output axis, */           \
  /* resolved against the same lane.shape. The same model-build-time constant FILL is (a whole-shape */            \
  /* TENSOR_INT32 / TENSOR_FLOAT32 operand of one value), not an operation of the vendor. */                      \
  MAP(OUTPUT_EXTENT, kexprOutputExtent, "ANeuralNetworksModel_setOperandValue(constant)")                          \
  MAP(REDUCE_POSITION, kexprReduceOrdinal, "ANeuralNetworksModel_setOperandValue(constant)")                       \
  /* INPUT_GATHER (ADR-0134/0141): the gather the vendor implements. kexprGather casts each per-axis */            \
  /* coordinate to TENSOR_INT32, folds them row-major with ANEURALNETWORKS_MUL and ANEURALNETWORKS_ADD, */         \
  /* and reuses TAKE's reshape-then-EMBEDDING_LOOKUP idiom (Tensor G3 compiles ANEURALNETWORKS_GATHER for */       \
  /* no operand type). */                                                                                          \
  MAP(INPUT_GATHER, kexprGather,                                                                                    \
      "ANEURALNETWORKS_CAST+ANEURALNETWORKS_MUL+ANEURALNETWORKS_ADD+ANEURALNETWORKS_RESHAPE+"                      \
      "ANEURALNETWORKS_EMBEDDING_LOOKUP")                                                                          \
  REJECT(BOUNDED_LOOP,                                                                                              \
         "ANEURALNETWORKS_WHILE is a model-level construct over subgraph models, not a per-element bounded "       \
         "loop inside one operation graph")                                                                        \
  REJECT(BITCAST,                                                                                                   \
         "NNAPI has no bit-reinterpreting operation: ANEURALNETWORKS_CAST converts values, never bits")            \
  MAP(TRUTH, kexprTruth, "ANEURALNETWORKS_NOT_EQUAL")                                                               \
  /* ExprOp::CONVERT (ADR-0165 Decision 1, step 2): mirrors tokenNarrow's own dispatch */                         \
  /* (NnapiKernelExprLane.cpp's kexprConvert) over this lane's ANEURALNETWORKS_CAST / NOT_EQUAL / */              \
  /* nnapiSaturatingFloatToInt32 primitives -- never a second conversion path of its own. */                     \
  MAP(CONVERT, kexprConvert, "ANEURALNETWORKS_CAST/ANEURALNETWORKS_NOT_EQUAL")

// ── Vendor fusion, and the vendor operations this list does not carry (ADR-0184) ────────────────────────────────────
//
// A vendor fusion is a LOWERING rule over consecutive operations this list names, never a delegated row. The pinned
// NNAPI NDK (NeuralNetworksTypes.h) has two fusion mechanisms and the lane has no rule for either:
//   * The fuse_code operand (ANEURALNETWORKS_FUSED_RELU / FUSED_RELU1 / FUSED_RELU6) of ADD, SUB, MUL and DIV and of
//     the convolution, pooling and FULLY_CONNECTED families. Every ADD / SUB / MUL / DIV this lane emits, and its
//     calibrated CONV_2D, passes ANEURALNETWORKS_FUSED_NONE. The fused activations are max(0, x), min(1, max(-1, x))
//     and min(6, max(0, x)): clamps native expresses as MAX / MIN picks by operand position, and the NNAPI contract
//     documents no NaN rule for them (the reason MIN / MAX are unlisted, above), so an ADD followed by a clamp has no
//     fused NNAPI form that reproduces the listed operations bit for bit. ANEURALNETWORKS_RELU / RELU1 / RELU6 are not
//     listed either, so the documented fusions have no listed consumer.
//   * The driver's own compilation of the model: a vendor driver may fuse any operations of a compiled model. The
//     lane relies on none of it and states no fused model; every operation it emits is one this list names.
// The rule is added, over listed operations, when this list names an operation a fuse code folds with native's exact
// semantics; NnapiModelPublicationContractTest pins that every fuse code the lane emits is FUSED_NONE.
//
// The NNAPI operations the NDK carries and this list does not, each with the vendor fact that stops it (the central
// dispatcher runs the operation on another lane or as the native op, ADR-0184 §1):
//   ATTENTION     no NNAPI operation computes attention or scaled dot-product attention; BATCH_MATMUL, SOFTMAX and a
//                 second BATCH_MATMUL are a composition of vendor operations, not an operation of the vendor.
//   RECURRENCE    ANEURALNETWORKS_LSTM and ANEURALNETWORKS_RNN run ONE time step; UNIDIRECTIONAL_SEQUENCE_LSTM / _RNN
//                 and BIDIRECTIONAL_SEQUENCE_LSTM / _RNN (feature level 3) run a sequence but take every gate's input
//                 weights, recurrent weights and bias as a SEPARATE tensor (input_to_input / forget / cell / output
//                 weights, ...), fix the gate activation to sigmoid and document no accumulation order for the gate
//                 matrix products. Native's packed gate-concatenated weight and bias operands reach those tensors only
//                 through SLICE and TRANSPOSE operations, a composition, and no bit-exact gate sum is claimable.
//   NORM          SOFTMAX, LOG_SOFTMAX, L2_NORMALIZATION, LOCAL_RESPONSE_NORMALIZATION and INSTANCE_NORMALIZATION state
//                 the formula and no accumulation order for their sums or accuracy for their exponentials, while
//                 native's norm rows fold in a fixed order and parity is bit-exact: no vendor result the translation
//                 can claim. A norm row lowers through this list's operations, and declareNnapiTensorFacts declines
//                 the floating sums (nativeFoldOrder = false).
//   REDUCE        carried: the REDUCE token is REDUCE_SUM / REDUCE_PROD / REDUCE_MAX / REDUCE_MIN / ARGMAX / ARGMIN,
//                 and each (monoid, type) pair is admitted only where declareNnapiTensorFacts says the vendor
//                 reproduces native's rule.
//   TOP-K         ANEURALNETWORKS_TOPK_V2 (feature level 3) orders equal values LARGER index first while native's top_k
//                 orders them smaller index first (OrderContract.h), documents no NaN placement, and returns
//                 TENSOR_INT32 indices only (the lane binds no INT64 operand). Native's tie order is reproduced only by
//                 reversing the last axis before the operation and remapping the indices after it, a composition of
//                 three operations; the lane delegates no top_k and the slot runs on another lane.
//   SORT, IN_TOP_K  NNAPI has no sort or in-top-k operation.
//
// The ONE TensorOp list of the NNAPI vendor op list, expanded by NnapiKernelExprLane.cpp's nnapiTensorTable() and
// NnapiLaneMetadata.cpp's nnapiMetadataTensorTable() exactly like the ExprOp list above.
//
//   EMIT(op, statement, vendorOp)  a tensor statement the vendor implements, named
//   EXPAND(op)                     the central structural expansion over the emitted primitives
//   REJECT(op, reason)             the vendor implements no operation for `op`
//
// CHUNK/POSITIONS/LOOP/PRECEDES are not listed: the lane presents whole tensors and folds through REDUCE
// (declareNnapiTensorFacts: presentsWholeTensors()), a presentation choice and not a missing vendor operation.
#define SD_NNAPI_TENSOR_TRANSLATIONS(EMIT, EXPAND, REJECT)                                                          \
  EMIT(WIDEN, tokenWiden, "ANEURALNETWORKS_CAST/ANEURALNETWORKS_SELECT")                                           \
  EMIT(NARROW, tokenNarrow, "ANEURALNETWORKS_CAST/ANEURALNETWORKS_NOT_EQUAL")                                      \
  EMIT(FILL, tokenFill, "ANeuralNetworksModel_setOperandValue(constant)")                                          \
  EMIT(BROADCAST, tokenBroadcast, "ANEURALNETWORKS_TILE")                                                          \
  EMIT(RESHAPE, tokenReshape, "ANEURALNETWORKS_RESHAPE")                                                           \
  EMIT(HALVES, tokenHalves, "ANEURALNETWORKS_SPLIT")                                                               \
  EMIT(SELECT, tokenSelect, "ANEURALNETWORKS_SELECT")                                                              \
  EMIT(REDUCE, tokenReduce,                                                                                        \
       "ANEURALNETWORKS_REDUCE_SUM/ANEURALNETWORKS_REDUCE_PROD/ANEURALNETWORKS_REDUCE_MAX/"                        \
       "ANEURALNETWORKS_REDUCE_MIN/ANEURALNETWORKS_ARGMAX/ANEURALNETWORKS_ARGMIN")                                 \
  EMIT(CONTRACT, tokenContract, "ANEURALNETWORKS_BATCH_MATMUL")                                                    \
  /* READ is the central expansion over PERMUTE / PREFIX / RESHAPE / BROADCAST below; NNAPI elementwise */        \
  /* operations broadcast, so an expanded READ is presented in kept. */                                          \
  EXPAND(READ)                                                                                                     \
  /* OFFSET / BELOW are the central expansions bound + sum(IOTA * scale) and IOTA < bound over the emitted */     \
  /* IOTA constant below, the vendor's own ADD / MUL / LESS operations doing the arithmetic. */                    \
  EXPAND(OFFSET)                                                                                                   \
  EXPAND(BELOW)                                                                                                    \
  EMIT(PERMUTE, tokenPermute, "ANEURALNETWORKS_TRANSPOSE")                                                         \
  EMIT(PREFIX, tokenPrefix, "ANEURALNETWORKS_RESHAPE+ANEURALNETWORKS_SLICE")                                       \
  /* IOTA: the position operand of the index family -- a model-build-time constant (a function of the */          \
  /* extents alone, like FILL): the exact TENSOR_INT32 / TENSOR_FLOAT32 integer values written into the */         \
  /* model as an operand value. NNAPI has no range, iota or arange operation code, so this is the only route. */   \
  EMIT(IOTA, tokenIota, "ANeuralNetworksModel_setOperandValue(constant)")                                          \
  EMIT(TAKE, tokenTake, "ANEURALNETWORKS_RESHAPE+ANEURALNETWORKS_EMBEDDING_LOOKUP")                                \
  /* PAD: operands[0] extended along its last axis with the resolved constant (ANEURALNETWORKS_PAD_V2, the */    \
  /* high side of the last dimension only). Only an expanded REDUCE asks for it. */                              \
  EMIT(PAD, tokenPad, "ANEURALNETWORKS_PAD_V2")                                                                    \
  REJECT(WHEN,                                                                                                     \
         "an NNAPI model has no per-element run-time branch: ANEURALNETWORKS_IF takes subgraph models, not a "    \
         "condition over elements")

// The conversion pairs the lane's per-type covers admit but it has no statement for (TensorLaneTable::conversionPairs).
// INT64 is a NARROW source only: the plan holds a position at INT64 (ExprWalkPlan::positionValue) while this lane
// rides it on its TENSOR_INT32 / TENSOR_FLOAT32 compute code (nnapiRecordedStatement), and tokenNarrow converts from
// that code. A WIDEN from INT64 would read INT64 storage, which no operand this lane binds holds (nnapiStorageElements
// has no INT64 entry; holdsInputs declares none). Why the pair is not this lane's, or "".
//
// Why NNAPI never NARROWs a value into BFLOAT16 (ADR-0141 2026-11-27 "NNAPI BFLOAT16 operands"). Native's narrowing
// (types/bfloat16.h operator=(float)) rounds the float's bits to nearest even and keeps the sign of a zero
// (-0.0 -> 0x8000). NNAPI has no bfloat16 operand type and no bit-reinterpreting operation (REJECT(BITCAST) above), so
// a bf16 code could be built only from value operations, and no NNAPI value operation observes the sign of a zero:
// every comparison treats -0 == +0, and only a division or reciprocal square root by zero would expose it, which the
// NDK leaves unspecified (as it does a subnormal comparison operand). A device-measured Tensor G3 fact that
// DIV(1, -0) = -inf and that comparisons keep subnormals would make the composition exact; until then the narrowing
// is this named decline, which the coverage census reports as the lane's BFLOAT16 gap.
inline const char* nnapiBf16NarrowLimit() {
  return "NNAPI has no bit-reinterpreting operation, and no value operation observes the sign of zero, so native's "
         "round-to-nearest-even BFLOAT16 narrow (-0.0 -> 0x8000) has no exact NNAPI composition";
}

inline std::string nnapiUncomputableConversion(kernelspec::TensorOp op, DataType from, DataType to) {
  if (op == kernelspec::TensorOp::WIDEN && from == DataType::INT64)
    return "an NNAPI operand holds no INT64 storage to widen from; INT64 is only a position's NARROW source";
  if (op == kernelspec::TensorOp::NARROW && to == DataType::BFLOAT16) return nnapiBf16NarrowLimit();
  return "";
}

// The facts about the vendor's operand types, contractions and reductions that are not tokens: shared by
// NnapiKernelExprLane.cpp's nnapiTensorTable() and NnapiLaneMetadata.cpp's nnapiMetadataTensorTable(), so the real
// table and its projection state them once. `Table` is TensorLaneTable<NnapiExprLane> or
// TensorLaneTable<NnapiMetadataLane>.
template <typename Table>
void declareNnapiTensorFacts(Table& lane) {
  using kernelspec::ReduceMonoid;
  using kernelspec::TensorOp;
  // The presentation choice: the lane presents whole tensors and folds through REDUCE, so the streamed-fold
  // tokens (CHUNK / POSITIONS / LOOP / PRECEDES) are realized through it, never a missing vendor operation.
  lane.presentsWholeTensors();
  lane.delegatingVendorOps();
  // tokenIota's constant carries exact integer positions in TENSOR_INT32 or TENSOR_FLOAT32 (the lane's two compute
  // codes); admitOffset reads this coverage.
  lane.covers(TensorOp::IOTA, {DataType::FLOAT32, DataType::INT32});
  // tokenTake reads through ANEURALNETWORKS_EMBEDDING_LOOKUP, whose value tensor is TENSOR_FLOAT16 (feature level 4),
  // TENSOR_FLOAT32 or TENSOR_INT32 (feature level 3) or quantized; it has no TENSOR_BOOL8 tuple.
  lane.covers(TensorOp::TAKE, {DataType::FLOAT32, DataType::HALF, DataType::INT32});
  // tokenContract always emits ordinary ANEURALNETWORKS_BATCH_MATMUL. This storage list is only one admission
  // condition; bindTypes and the primitive statements must also express the exact compute/storage contract. Do not add
  // packed UINT8/GGML_Q4_K here: this statement stays the plain f32 BATCH_MATMUL translation, and declared coverage
  // must match what it actually emits: every compute type kexprConstant's lane.computeCode can hold is
  // TENSOR_FLOAT32 or TENSOR_INT32 (never TENSOR_FLOAT16 or a BFLOAT16 representation), so F32 x F32 -> F32 is the one
  // exact tuple tokenContract implements. A calibrated packed row (kernelspec::describeCalibratedContraction
  // supported) never reaches this statement: its NNAPI vendor ABI is the central CALIBRATED_CONTRACT/1 delegation
  // (nnapiApiMappings' CONV_2D mapping) emitted by nnapiCalibratedCall, selected before the ordinary tables.
  lane.covers(TensorOp::CONTRACT, {DataType::FLOAT32})
      .contracts({kernelspec::denseContractSignature(DataType::FLOAT32, DataType::FLOAT32, DataType::FLOAT32)})
      .require(TensorOp::CONTRACT, kernelspec::DeviceCapability::MATRIX_UNIT);
  // ANEURALNETWORKS_CAST's verified round-trip matrix (ADR-0141 "Conversions, ordered picks, quotients and native
  // regions are table facts"): tokenWiden/tokenNarrow and kexprStorageRound's two CASTs widen from / narrow to FLOAT32,
  // FLOAT16 or INT32 through ANEURALNETWORKS_CAST exactly. BOOL is covered too, but never through that unverified CAST
  // row (the NDK documents TENSOR_BOOL8 -> TENSOR_BOOL8 only): tokenNarrow's numeric -> BOOL leg is
  // ANEURALNETWORKS_NOT_EQUAL against an own-type zero and tokenWiden's BOOL -> numeric leg is
  // ANEURALNETWORKS_SELECT(b, 1, 0) -- both vendor operations are unconditionally exact. INT64 is listed as a source
  // because a NARROW's source is read from this list (conversionRejection): a position the plan holds at INT64 is stored
  // from its TENSOR_INT32 / TENSOR_FLOAT32 code (tokenNarrow's provenance rule), and nnapiUncomputableConversion refuses
  // every WIDEN from INT64. BFLOAT16 widens exactly: its input binds as its bytes and arrives as its exact FLOAT32
  // value (nnapiBf16Widen: DEQUANTIZE, CAST, SPLIT, ADD/MUL, EMBEDDING_LOOKUP over the 65536-row table), so it
  // converts on as that FLOAT32. It is listed as a NARROW target only so nnapiUncomputableConversion names the gap
  // (nnapiBf16NarrowLimit) instead of a bare missing entry.
  lane.covers(TensorOp::WIDEN, {DataType::FLOAT32, DataType::HALF, DataType::INT32, DataType::BOOL, DataType::INT64,
                                DataType::BFLOAT16})
      .covers(TensorOp::NARROW, {DataType::FLOAT32, DataType::HALF, DataType::INT32, DataType::BOOL, DataType::BFLOAT16})
      .conversionPairs(nnapiUncomputableConversion);
  // tokenPad's ANEURALNETWORKS_PAD_V2 takes TENSOR_FLOAT16, TENSOR_FLOAT32 and quantized tensors (no TENSOR_INT32 or
  // TENSOR_BOOL8 tuple), and this lane's compute type is FLOAT32 or INT32.
  lane.covers(TensorOp::PAD, {DataType::FLOAT32});
  // The vendor's reductions, declared as table data (ADR-0154): the central legality
  // (TensorLaneTable::monoidTypeRejection / reduceMonoidLegality) admits a (monoid, accumulator) pair only when these
  // reproduce native's rule for it bit for bit; every other pair declines with the rule it breaks.
  //   types: the NDK documents ANEURALNETWORKS_REDUCE_SUM / REDUCE_PROD for TENSOR_FLOAT16 and TENSOR_FLOAT32 only and
  //     REDUCE_MAX / REDUCE_MIN for those plus quantized (no TENSOR_INT32 tuple at all), so SUM / PROD / MAX / MIN
  //     cover FLOAT32; ANEURALNETWORKS_ARGMAX / ARGMIN also take TENSOR_INT32.
  //   fold order: the driver folds a floating SUM / PROD in an order the NNAPI contract does not specify, so a floating
  //     SUM / PROD declines (nativeFoldOrder = false).
  //   NaN rule: the reference documents none for a vendor MAX / MIN / ARGMAX / ARGMIN, so no parity receipt shows it
  //     returns native's first NaN or skips NaNs, and a floating MAX / MIN / ARGMAX / ARGMIN declines (UNPROVEN).
  //   tie rule: ANEURALNETWORKS_ARGMAX / ARGMIN document no tie-break, so they decline at every type.
  //   integer SUM / PROD: NNAPI documents no integer tuple, and its INT32 overflow is unspecified, so none is claimed.
  //   MOMENTS (a 3-slot online FoldState) and ONLINE_SOFTMAX declare no coverage: one NNAPI reduction folds one
  //     operand into one tensor, so the central legality declines them.
  //   REDUCE storage: the two types tokenReduce ever emits across every monoid (FLOAT32 for SUM / PROD / MAX / MIN and
  //     for ARGMAX / ARGMIN; INT32 for ARGMAX / ARGMIN), declared so admission does not advertise BOOL8 / FLOAT16 /
  //     INT64 / DOUBLE storage tokenReduce never emits.
  lane.covers(TensorOp::REDUCE, {DataType::FLOAT32, DataType::INT32});
  lane.coversMonoid(ReduceMonoid::SUM, {DataType::FLOAT32})
      .coversMonoid(ReduceMonoid::PROD, {DataType::FLOAT32})
      .coversMonoid(ReduceMonoid::MAX, {DataType::FLOAT32})
      .coversMonoid(ReduceMonoid::MIN, {DataType::FLOAT32})
      .coversMonoid(ReduceMonoid::ARGMAX, {DataType::FLOAT32, DataType::INT32})
      .coversMonoid(ReduceMonoid::ARGMIN, {DataType::FLOAT32, DataType::INT32});
  kernelspec::LibraryReduceSemantics librarySemantics;
  librarySemantics.nan = kernelspec::LibraryNanRule::UNPROVEN;
  librarySemantics.tie = kernelspec::LibraryTieRule::UNPROVEN;
  librarySemantics.nativeFoldOrder = false;
  librarySemantics.integerWraps = false;
  lane.monoidSemantics(librarySemantics);
  // Operand storage (ADR-0141, "operand storage is a lane-table declaration"): every operand this lane binds at all --
  // dataTypeToNnapiCode and NnapiGraphBackend::toNnapiOperandType both read the one shared
  // kernelspec::nnapiStorageElements() table (kernelspec/NnapiElements.h), so this is the one admission-time fact both
  // the compiled-graph dispatch and NnapiGraphBackend::buildModel's operand construction read.
  // A BFLOAT16 input is held as its bytes (TENSOR_QUANT8_ASYMM_SIGNED [elements, 2]) and read exactly; no output is
  // BFLOAT16 (nnapiBf16NarrowLimit).
  lane.holdsInputs({DataType::FLOAT32, DataType::HALF, DataType::INT32, DataType::BOOL, DataType::BFLOAT16})
      .holdsOutputs({DataType::FLOAT32, DataType::HALF, DataType::INT32, DataType::BOOL});
}

// The lane-wide traits both registrations declare (defined in NnapiLaneMetadata.cpp): a DELEGATION lane over a
// whole-tensor value space with no native-region mechanism -- NNAPI has no custom-operation or extension point, so a
// vendor op list supplies no native kernel and runs no native region -- and NNAPI's native FMA policy
// (kNnapiNativeFmaPolicy). The index region is INT32 only (bindTypes computes in FLOAT32, INT32 or BOOL, never
// INT64): OFFSET and BELOW expand over the lane's IOTA constant.
kernelspec::LaneTableTraits nnapiLaneTraits();

// The table this lane's checkable registration builds and seals. Declared
// here (defined in NnapiLaneMetadata.cpp) so a catalog-report consumer
// (KernelSpecConsistency.cpp) can read a resolved op's live outcome through
// ExprLaneTable's own public composed(op)/statement(op)/rejectionReason(op)
// accessors, the same table seal() already builds -- never a second copy of
// the admission result.
const kernelspec::ExprLaneTable<NnapiMetadataLane>& nnapiMetadataExprTable();

// The ONE NNAPI API-mapping list (defined in NnapiLaneMetadata.cpp): pure
// kernelspec data with no NNAPI SDK type, so the real lane's registration
// (NnapiKernelExprLane.cpp's nnapiKernelLane) and this file's checkable
// registration (nnapiMetadataKernelLane) pass the identical regions as their
// KernelLane's mappings. A mapping resolves only on a device profile that
// enumerates its API and capabilities (resolveProgramRegionMapping).
std::vector<kernelspec::ProgramApiMapping> nnapiApiMappings();

// Idempotent; safe to call from any TU that needs "nnapi"'s checkable table
// registered before reading kernelspec::checkableLaneTables(). Registers
// ONLY into the checkable-only registry -- see this file's header comment.
void ensureNnapiLaneMetadata();

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_NNAPI_LANE_METADATA_H
