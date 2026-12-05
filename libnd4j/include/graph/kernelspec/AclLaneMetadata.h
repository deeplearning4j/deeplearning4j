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
// ACL's compiler-free admission surface (ADR-0141 addendum, ADR-0184):
// AclKernelExprLane.cpp's real ExprLaneTable<AclExprLane> / TensorLaneTable
// <AclExprLane> are the VENDOR OP LIST of the ACL delegation lane
// (delegatingVendorOps(), LaneKind::DELEGATION): every token the vendor
// implements is mapped / emitted to a named arm_compute function, and every
// token it does not is a stated reject(op, reason). The tables, their admission
// predicates and the covers()/contracts()/coversMonoid() declarations are
// wholly inside `#if HAVE_ARMCOMPUTE`. On an x86 host (HAVE_ARMCOMPUTE == 0)
// none of that ever compiles, so a structural defect in the table's SHAPE (an
// ExprOp left unassigned, a cycle seal() would catch) is invisible until an
// ARM build happens to exercise it.
//
// AclLaneMetadata.{h,cpp} is the SDK-free projection of that same shape,
// compiled and sealed on EVERY build -- CPU, CUDA and Vulkan alike, which is
// why it lives in graph/kernelspec and not in a backend directory a device
// build excludes. It never includes <arm_compute/...> and never calls an ACL
// API. Every statement below THROWS if ever invoked -- they exist only so
// seal() can see every ExprOp/TensorOp assigned, exactly like the real lane's
// own statements, never to compute a result. (They are never invoked in
// practice: nothing calls emitDispatch on this lane -- see below.)
//
// This is NOT the planner-visible registration. AclLaneMetadata.cpp
// registers this table into kernelspec::registerCheckableLaneTables (the
// catalog-gate-only registry, RowDispatch.h), never
// kernelspec::registerLaneTables (the registry GraphBackend admission
// reads via kernelspec::findLaneTables / admitOnRegisteredLane).
// AclGraphBackend itself, and the real kEngineAcl registration in
// AclKernelExprLane.cpp, both stay entirely inside `#if HAVE_ARMCOMPUTE`: a
// dispatch can be admitted onto engine "acl" ONLY when the real backend and
// its real table are compiled in. Registering this metadata table can never
// make "acl" selectable on a host with no ARM Compute Library -- see
// RowDispatch.h's registerCheckableLaneTables doc. The vendor op list report
// (DelegationVendorOpList.h) reads the checkable registry for the delegation
// backends a build does not compile, so the list this table states is
// printed, and asserted, on every host.
//
// Single-source predicates and single-source table shape: the admission
// predicates below (admitAclFloat32 / admitAclActivation / admitAclArithmetic /
// admitAclApproximateTranscendental) are TEMPLATES over `Lane`, reading only
// the lane's portable `compute` (sd::DataType) field -- the real AclExprLane
// (AclKernelExprLane.cpp) already carries that exact field (kept in sync with
// its SDK-typed `computeType` by its own bindTypes), so AclKernelExprLane.cpp
// instantiates these same templates over AclExprLane instead of keeping its own
// separately-named copies; this header instantiates them over AclMetadataLane.
// One definition, two instantiations -- the CpuKernelExprMetadata.h precedent
// (cpuAdmitBitcast<Lane>/cpuAdmitSum<Lane>) for the identical reason.
//
// SD_ACL_EXPR_TRANSLATIONS and SD_ACL_TENSOR_TRANSLATIONS below are the
// matching single lists for the TABLE SHAPE: AclKernelExprLane.cpp's
// aclExprTable() / aclTensorTable() (the real, HAVE_ARMCOMPUTE-gated tables)
// and this file's aclMetadataExprTable() / aclMetadataTensorTable() (the
// SDK-free, always-compiled admission-only tables) both expand them, so they
// cannot structurally diverge -- ADR-0141's "the admission table and the
// emission table must expand from one list", and ADR-0184's "the checkable
// projection states the same vendor op list as the real lane". The non-token
// declarations (declareAclTensorFacts: operand types, contractions, reductions)
// and the lane traits (aclLaneTraits, defined in AclLaneMetadata.cpp) are
// single-source the same way. The real statement names (kexprInput, kexprNeg,
// kexprActivation, tokenWiden, ...) are tokens in the lists but unused by the
// metadata expansion (AclLaneMetadata.cpp's SD_ACL_MAP / SD_ACL_ADMIT /
// SD_ACL_EMIT macros ignore the STATEMENT parameter and pass
// aclMetadataExprStatement / aclMetadataTensorStatement unconditionally
// instead) -- an unused macro argument is never looked up, so the metadata TU
// never needs those AclKernelExprLane.cpp-local (HAVE_ARMCOMPUTE-gated)
// symbols to exist. The vendor-op name and every reject() reason are NOT
// dropped by that expansion: both tables carry them, so the vendor op list the
// report prints is identical for the real lane and its projection.

#ifndef LIBND4J_ACL_LANE_METADATA_H
#define LIBND4J_ACL_LANE_METADATA_H

#include <config.h>

#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/KernelLaneTables.h>
#include <graph/kernelspec/NativeFloatStorage.h>
#include <graph/kernelspec/NumericsPermission.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/RowDispatch.h>

#include <string>
#include <vector>

namespace sd {
namespace graph {

// The types ACL's lane ever computes or stores in at all, one predicate for AclKernelExprLane.cpp's
// dataTypeToArmCode and AclMetadataLane::bindTypes: the native float storages of at most 32 bits
// (FLOAT32 computes; HALF and BFLOAT16 only ever as a STORAGE width -- nativeFloatCompute resolves
// either to FLOAT32 compute before any lane's bindTypes runs), INT32 and BOOL. Every other
// storage-mapped type (aclStorageElements(), AclElements.h) is declined here, never re-mapped.
inline bool aclLaneStorageDomain(DataType type) {
  const kernelspec::ElementTypeInfo& info = kernelspec::elementTypeInfo(type);
  return (kernelspec::isNativeFloatStorage(type) && info.storageBits <= 32) ||
         (info.kind == kernelspec::ElementKind::S32) || info.isBool();
}

// The lane's value space: an admission-only placeholder, never an IR/tensor
// domain. No EMISSION hook (loadTensor/storeTensor/positions/leader/...)
// exists on AclMetadataLane because emitDispatch (RowDispatchTemplates.h)
// is never instantiated for it. Two members answer the lane-capability
// detections as AclExprLane does: the fail-closed emitMappedCall below
// (HasMappedProgramCall) and, under `#if HAVE_ARMCOMPUTE`, probeEmission
// (HasProbeEmission), which delegates to AclExprLane's.
// admitDispatch/admitDispatchRange's shared
// walk (KernelExprEmitter.h's checkExprLane/legality, MapTemplates.h's
// admitIndexRead) DOES call a small, lane-contract subset --
// inputCount()/scalarCount()/integerWidth()/bind() -- so those stay, mirrored
// from AclExprLane's own (AclKernelExprLane.cpp) exactly, same as
// CpuKernelExprMetadata.h's CpuLaneTypeMetadata does for CPU-MLIR.
struct AclMetadataValue {};

struct AclMetadataLane {
  using Value = AclMetadataValue;
  using Index = LongType;
  static constexpr bool wholeSpace = true;

  // Portable mirrors of AclExprLane's own `compute` / `integral` / `scalars`
  // / `inputTotal` fields (AclKernelExprLane.cpp): bindTypes/bind below set
  // them the same way, from the same decline condition (aclLaneComputes
  // there), without the arm_compute::DataType side of that lane's bindTypes.
  DataType compute = DataType::FLOAT32;
  bool integral = false;
  std::vector<double> scalars;
  int inputTotal = 0;
  DataType accumulatorType() const { return compute; }
  int inputCount() const { return inputTotal; }
  int scalarCount() const { return static_cast<int>(scalars.size()); }
  // Mirrors AclExprLane::integerWidth(): BOOL is held 8-bit (U8), every
  // other integral compute (INT32) is 32-bit; floating compute is never
  // integral, so this answers 0 for it.
  int integerWidth() const { return integral ? (compute == DataType::BOOL ? 8 : 32) : 0; }
  // The walk's lane contract (KernelExprEmitter.h), mirrored from
  // AclExprLane the same way every other accessor above is: bindTypes
  // (AclLaneMetadata.cpp) binds `compute` to types.compute verbatim, so
  // accumulatorType() above and boundCompute() here answer the same field.
  DataType boundCompute() const { return compute; }
  double scalarValue(int ordinal) const { return scalars.at(static_cast<size_t>(ordinal)); }

  // Mirrors AclExprLane::bindTypes (AclKernelExprLane.cpp): ACL's lane
  // computes only FLOAT32, INT32 or BOOL (aclLaneComputes there); any other
  // compute/storage type is declined before any statement is ever walked.
  std::string bindTypes(const kernelspec::LaneTypes& types);

  // Mirrors AclExprLane::bind (AclKernelExprLane.cpp), minus the SDK-typed
  // broadcast-rank bookkeeping that only matters once real AclValue tensors
  // are read -- this lane never emits, so only the input count the shared
  // admission walk reads (inputCount(), KernelExprEmitter.h's checkExprLane)
  // needs to be correct.
  void bind(const kernelspec::ExprGraph&, std::vector<Value> values) {
    inputTotal = static_cast<int>(values.size());
  }

  // Mirrors AclExprLane::emitMappedCall (AclKernelExprLane.cpp): the generic
  // mapped-call hook KernelTemplates.h's HasMappedProgramCall detects.
  // Admission reads the detection (RowDispatchTemplates.h's contractRegions,
  // admitSlot and program fingerprint resolve the registered mappings only
  // when it holds), so this lane declares it to answer the same as the real
  // one. Defined in AclLaneMetadata.cpp; it never runs, because every call
  // site is an emission path (emitDispatch) that nothing instantiates here.
  std::vector<Value> emitMappedCall(const kernelspec::ResolvedProgramCall& call, const std::vector<Value>& operands);

#if HAVE_ARMCOMPUTE
  // ADR-0141 (EmissionProbe.h): this member exists so the checkable twin's
  // HasProbeEmission<AclMetadataLane> equals HasProbeEmission<AclExprLane>;
  // the static_assert in AclKernelExprLane.cpp pins that equality. The twin
  // is registered through registerCheckableLaneTables (AclLaneMetadata.cpp),
  // while the planner-visible kEngineAcl registration registers the real
  // AclExprLane (AclKernelExprLane.cpp), so crossCheckProbeCoverage
  // (KernelSpecConsistency.cpp), which walks registeredLaneTables() only,
  // reads the real lane's flag; no gate reads the twin's.
  // It holds no arm_compute tensor or function of its own (this file is
  // deliberately SDK-free -- see this file's header comment), so an ARM build
  // delegates to the real lane's own probeEmission against aclKernelLane() --
  // the same shape NnapiMetadataLane (NnapiLaneMetadata.h, under HAVE_NNAPI),
  // CpuMetadataLane (CpuKernelExprLane.cpp) and VulkanMetadataLane
  // (VulkanLaneMetadata.h/VulkanOpLowerings.cpp) use. Defined in
  // AclKernelExprLane.cpp, which is itself entirely `#if HAVE_ARMCOMPUTE`,
  // next to AclExprLane::probeEmission. On a build without HAVE_ARMCOMPUTE
  // this member does not exist, so HasProbeEmission<AclMetadataLane> is
  // false_type there; the real lane is not built and kEngineAcl is not
  // registered either.
  kernelspec::ProbeResult probeEmission(const kernelspec::KernelLane<AclMetadataLane>& tables,
                                        const kernelspec::RowDispatch& dispatch);
#endif  // HAVE_ARMCOMPUTE
};

// Reads only `lane.compute` (sd::DataType): true of AclExprLane (the real
// lane, AclKernelExprLane.cpp) and AclMetadataLane (below) alike.
template <typename Lane>
kernelspec::RouteVerdict admitAclFloat32(const Lane& lane, const kernelspec::ExprNode&) {
  if (lane.compute == DataType::FLOAT32) return kernelspec::RouteVerdict();
  return "ACL25.04 NEON floating primitive requires FLOAT32 compute in this lane";
}

template <typename Lane>
kernelspec::RouteVerdict admitAclActivation(const Lane& lane, const kernelspec::ExprNode&) {
  // NEActivationLayer.h in the pinned ACL25.04 SDK has F16/F32 and quantized
  // tuples, not BFLOAT16. Hardware BF16 capability does not add a vendor
  // kernel.
  if (lane.compute == DataType::FLOAT32) return kernelspec::RouteVerdict();
  return "ACL25.04 NEActivationLayer has no BFLOAT16 or integer activation tuple; "
         "the exact mapped activation primitive requires FLOAT32->FLOAT32";
}

template <typename Lane>
kernelspec::RouteVerdict admitAclArithmetic(const Lane& lane, const kernelspec::ExprNode&) {
  if (lane.compute == DataType::FLOAT32 || lane.compute == DataType::INT32) return kernelspec::RouteVerdict();
  return "ACL25.04 arithmetic primitive requires FLOAT32 or INT32 compute";
}

// EXP/LOG/SIN/POW's NEExpLayer/NELogLayer/NESinLayer/NEElementwisePower and
// TANH's NEActivationLayer(TANH) are each a vendor minimax-polynomial
// approximation, never checked bit-for-bit against native's own
// sd_exp/sd_log/sd_sin/sd_pow/sd_tanh (AclKernelExprLane.cpp's own header
// comment). The vendor implements the op, so the lane runs it; its distance
// from native is a parity-test tolerance (NumericsPermission.h), never a
// decline.
template <typename Lane>
kernelspec::RouteVerdict admitAclTranscendental(const Lane& lane, const kernelspec::ExprNode&) {
  if (lane.compute != DataType::FLOAT32)
    return "ACL25.04 NEON transcendental primitive requires FLOAT32 compute in this lane";
  return kernelspec::RouteVerdict();
}

// The HALF-storage dense CONTRACT tuple tokenContract (AclKernelExprLane.cpp)
// implements by WIDEN -> FLOAT32 NEGEMM -> NARROW: left=right=HALF (the row's
// own storage, dispatchContractSignature's requested tuple for a prologue-less
// matmul, RowDispatch.cpp), compute=accumulator=FLOAT32 (nativeFloatCompute),
// result=HALF narrowed by STORAGE_ROUND. denseContractSignature cannot express
// this (it forces result == accumulator), so this tuple is built by hand, once,
// for the real lane's table and its projection alike.
inline kernelspec::ContractSignature aclHalfContractSignature() {
  kernelspec::ContractSignature signature;
  signature.left = signature.right = DataType::HALF;
  signature.compute = signature.accumulator = DataType::FLOAT32;
  signature.result = DataType::HALF;
  signature.narrowing = kernelspec::ContractNarrowing::STORAGE_ROUND;
  return signature;
}

// The identical WIDEN -> FLOAT32 CONTRACT -> NARROW template as
// aclHalfContractSignature immediately above, over BFLOAT16 instead of HALF:
// left=right=BFLOAT16 (storage), compute=accumulator=FLOAT32 (nativeFloatCompute,
// the same accumulator every mapped/admitted statement on this lane already
// uses), result=BFLOAT16 narrowed by STORAGE_ROUND. tokenContract's widen step
// and NECast/NEDepthConvertLayer's own verified round-trip matrix
// (AclKernelExprLane.cpp's aclCastConvert) are the only BFLOAT16-specific
// machinery either template needs; HALF and BFLOAT16 CONTRACT share one
// pipeline, not a second copy of it.
inline kernelspec::ContractSignature aclBf16ContractSignature() {
  kernelspec::ContractSignature signature;
  signature.left = signature.right = DataType::BFLOAT16;
  signature.compute = signature.accumulator = DataType::FLOAT32;
  signature.result = DataType::BFLOAT16;
  signature.narrowing = kernelspec::ContractNarrowing::STORAGE_ROUND;
  return signature;
}

// The ONE list (ADR-0141, this file's header comment's "must expand from one
// list" requirement; ADR-0184, the vendor op list of the ACL delegation lane):
// every ExprOp AclKernelExprLane.cpp's aclExprTable() assigns. AclKernelExprLane.cpp
// (LANE=AclExprLane, real statements) and AclLaneMetadata.cpp (LANE=AclMetadataLane,
// metadata-only statement) both expand this exact macro --
// CpuKernelExprMetadata.h's SD_CPU_EXPR_TRANSLATIONS is the precedent for this
// LANE-parameterized shape. Update this one list, not either expansion site,
// when the vendor gains, loses or re-admits an ExprOp.
//
//   MAP(op, statement, vendorOp)              a scalar statement, no admission
//   ADMIT(op, statement, admission, vendorOp) a scalar statement with its admission
//   REJECT(op, reason)                        the vendor implements no primitive for `op`
//
// `vendorOp` names the arm_compute function the statement translates to (the
// whole chain of functions, joined with '+', when the vendor's own convention
// needs a fix-up: the 0xff predicate canonicalization after a comparison, the
// narrow/widen pair of a storage round). Every REJECT states what the vendor
// lacks; a rejected op is the vendor op list's terminal answer (ExprLaneTable::
// reject on a table sealed with delegatingVendorOps()), never a native supply.
// An op this list does not name is a composite whose shared composition
// (KernelExprMath.cpp) the central translation expands onto the ops named here
// -- MIN, MAX, CEIL, TRUNC, RINT, ROUND, COS, TAN, ERF, ... -- and seal()
// derives its outcome from that reach: COMPOSE when every op it reaches is
// listed, a derived reject otherwise. ROTL/ROTR are integral-only ops the
// central integral composition expands before any walk, so a delegation lane
// states nothing for them (KernelExprEmitter.h's seal()). This list states no
// composition of its own and supplies no native kernel or region; a derived
// COMPOSE is the one central composition over listed vendor ops (user ruling
// 2026-11-21), reported as a DELEGATION_COMPOSED line.
//
// MIN/MAX are not mapped to NEElementwiseMin/NEElementwiseMax: those propagate
// a NaN operand symmetrically (the NEON FMAX/FMIN rule), while native's
// sd_min/sd_max pick by operand position, so a mapped vendor op would differ
// from native for a NaN. The central composition over CMP_* and SELECT is
// bit-exact. COS/TAN/RSQRT/ROUND likewise stay compositions: NEElementwiseUnaryLayer
// has RSQRT, ROUND and SIN but no COS, and its RSQRT/ROUND are not the native
// rounding.
#define SD_ACL_EXPR_TRANSLATIONS(LANE, MAP, ADMIT, REJECT)                                                      \
  /* Operands and constants: the lane's own arm_compute::Tensor, never a function of the vendor. */             \
  MAP(INPUT, kexprInput, "arm_compute::Tensor")                                                                \
  MAP(SCALAR_PARAM, kexprConstant, "arm_compute::Tensor(constant)")                                            \
  MAP(CONST_F, kexprConstant, "arm_compute::Tensor(constant)")                                                 \
  ADMIT(NEG, kexprNeg, admitAclFloat32<LANE>, "arm_compute::NENegLayer")                                       \
  ADMIT(ABS, kexprActivation, admitAclActivation<LANE>, "arm_compute::NEActivationLayer(ABS)")                 \
  ADMIT(SQRT, kexprActivation, admitAclActivation<LANE>, "arm_compute::NEActivationLayer(SQRT)")               \
  MAP(NOT, kexprNot, "arm_compute::NELogicalNot")                                                              \
  ADMIT(ADD, kexprArith, admitAclArithmetic<LANE>, "arm_compute::NEArithmeticAddition")                        \
  ADMIT(SUB, kexprArith, admitAclArithmetic<LANE>, "arm_compute::NEArithmeticSubtraction")                     \
  ADMIT(MUL, kexprArith, admitAclArithmetic<LANE>, "arm_compute::NEPixelWiseMultiplication")                   \
  /* NEElementwiseDivision has F16/F32 tuples only: an integer quotient through F32 is inexact. */             \
  ADMIT(DIV, kexprArith, admitAclFloat32<LANE>, "arm_compute::NEElementwiseDivision")                          \
  MAP(CMP_LT, kexprCompare, "arm_compute::NEElementwiseComparison(Less)+NESelect")                             \
  MAP(CMP_LE, kexprCompare, "arm_compute::NEElementwiseComparison(LessEqual)+NESelect")                        \
  MAP(CMP_GT, kexprCompare, "arm_compute::NEElementwiseComparison(Greater)+NESelect")                          \
  MAP(CMP_GE, kexprCompare, "arm_compute::NEElementwiseComparison(GreaterEqual)+NESelect")                     \
  MAP(CMP_EQ, kexprCompare, "arm_compute::NEElementwiseComparison(Equal)+NESelect")                            \
  MAP(CMP_NE, kexprCompare, "arm_compute::NEElementwiseComparison(NotEqual)+NESelect")                         \
  MAP(AND, kexprLogical, "arm_compute::NELogicalAnd")                                                          \
  MAP(OR, kexprLogical, "arm_compute::NELogicalOr")                                                            \
  MAP(SELECT, kexprSelect, "arm_compute::NESelect")                                                            \
  MAP(STORAGE_ROUND, kexprStorageRound, "arm_compute::NECast(narrow)+NECast(widen)")                           \
  /* ExprOp::FMA (contractFmaSumGraph's SERIAL_FMA K-step) is left unassigned on purpose: its own */           \
  /* central composition (KernelExprMath.cpp) reaches only MUL/ADD, both ADMIT()'d above, so seal() */         \
  /* derives COMPOSE for it. A hand-declared outcome would only re-fight that derivation (ADR-0141). */        \
  ADMIT(FLOOR, kexprFloor, admitAclFloat32<LANE>, "arm_compute::NEFloor")                                      \
  /* EXP/LOG/SIN/POW/TANH: vendor NEExpLayer/NELogLayer/NESinLayer/NEElementwisePower/ */                      \
  /* NEActivationLayer(TANH); the vendor implements them, so they run (NumericsPermission.h tolerance). */     \
  /* COS/TAN have no vendor op; composeCos/composeTan reach SIN, so seal() derives their outcome. */           \
  ADMIT(EXP, kexprTranscendental, admitAclTranscendental<LANE>, "arm_compute::NEExpLayer")                     \
  ADMIT(LOG, kexprTranscendental, admitAclTranscendental<LANE>, "arm_compute::NELogLayer")                     \
  ADMIT(SIN, kexprTranscendental, admitAclTranscendental<LANE>, "arm_compute::NESinLayer")                     \
  ADMIT(POW, kexprArith, admitAclTranscendental<LANE>, "arm_compute::NEElementwisePower")                      \
  ADMIT(TANH, kexprActivation, admitAclTranscendental<LANE>,                                                   \
        "arm_compute::NEActivationLayer(TANH)")                                                                \
  REJECT(LOG10,                                                                                                \
         "ACL25.04 NELogLayer is the natural logarithm and the library has no base-10 logarithm: log(x) / "    \
         "ln(10) is two roundings where native's log10 is ADR-0196's composition, rounded once")               \
  REJECT(LOG2,                                                                                                 \
         "ACL25.04 NELogLayer is the natural logarithm and the library has no base-2 logarithm: log(x) / "     \
         "ln(2) is two roundings where native's log2 is ADR-0196's composition, rounded once")                 \
  REJECT(FMOD,                                                                                                 \
         "ACL25.04 has no fmod function: the only vendor route is x - y * floor(x / y) over "                  \
         "NEElementwiseDivision and NEFloor, which rounds the quotient and is not bit-exact against native "   \
         "fmod once |x / y| exceeds 2^24, and an exact integral fmod needs an integer divide that "            \
         "NEElementwiseDivision (F16 and F32 tuples only) does not have")                                      \
  REJECT(BIT_AND,                                                                                              \
         "ACL25.04 NEBitwiseAnd takes U8 tensors only and this lane computes INT32 and BOOL, so no vendor "    \
         "bitwise function takes its integer carrier")                                                         \
  REJECT(BIT_OR,                                                                                               \
         "ACL25.04 NEBitwiseOr takes U8 tensors only and this lane computes INT32 and BOOL, so no vendor "     \
         "bitwise function takes its integer carrier")                                                         \
  REJECT(BIT_XOR,                                                                                              \
         "ACL25.04 NEBitwiseXor takes U8 tensors only and this lane computes INT32 and BOOL, so no vendor "    \
         "bitwise function takes its integer carrier")                                                         \
  REJECT(BIT_NOT,                                                                                              \
         "ACL25.04 NEBitwiseNot takes U8 tensors only and this lane computes INT32 and BOOL, so no vendor "    \
         "bitwise function takes its integer carrier")                                                         \
  REJECT(SHL,                                                                                                  \
         "ACL25.04 has no integer shift function, and NEPixelWiseMultiplication by a power of two does not "   \
         "reproduce native's shift for a negative operand or a count of the type's width and above")           \
  REJECT(SHR,                                                                                                  \
         "ACL25.04 has no integer shift function, and NEPixelWiseMultiplication by a power of two does not "   \
         "reproduce native's shift for a negative operand or a count of the type's width and above")           \
  REJECT(POSITION_WORD,                                                                                        \
         "POSITION_WORD is the low or high 32-bit word of an element's full flat index, the counter of a "     \
         "Philox4x32-10 row: ACL25.04 implements no function that exposes it, and the row's mixing network "   \
         "(32-bit multiply-high, XOR, shifts) has no vendor function either (BIT_XOR, SHL, SHR)")             \
  /* OUTPUT_COORD (ADR-0134) / REDUCE_POSITION (ADR-0141): per-element coordinate leaves. The coordinate */    \
  /* of an element is a function of the output (or reduced-axes) extents alone, so like FILL it is a */        \
  /* model-build-time constant the lane hands the vendor as an arm_compute::Tensor whose contents are */       \
  /* the exact S32 or F32 integer values -- a named operand, not a vendor function. ACL's NERange is */        \
  /* one-dimensional and takes a configure-time float start/step, so it is not the route. */                   \
  MAP(OUTPUT_COORD, kexprOutputCoord, "arm_compute::Tensor(constant)")                                         \
  /* OUTPUT_EXTENT: the bound OUTPUT_COORD's coordinate stays below -- the extent of one output axis, */       \
  /* resolved against the same lane.shape. The same model-build-time constant FILL is (a whole-shape */        \
  /* arm_compute::Tensor of one S32 or F32 value), not a vendor function. */                                  \
  MAP(OUTPUT_EXTENT, kexprOutputExtent, "arm_compute::Tensor(constant)")                                       \
  MAP(REDUCE_POSITION, kexprReduceOrdinal, "arm_compute::Tensor(constant)")                                    \
  /* INPUT_GATHER (ADR-0134/0141): the gather the vendor implements. kexprGather casts each per-axis */        \
  /* coordinate to S32, folds them row-major into one flat index with NEPixelWiseMultiplication and */         \
  /* NEArithmeticAddition, and gathers the flattened operand with NEGather (tokenTake's idiom). */             \
   MAP(INPUT_GATHER, kexprGather, "arm_compute::NECast+NEPixelWiseMultiplication+NEArithmeticAddition+NEReshape+NEGather")  \
  REJECT(BOUNDED_LOOP,                                                                                         \
         "ACL25.04 builds a fixed function sequence at configure time and has no per-element bounded-loop "    \
         "function")                                                                                           \
  REJECT(BITCAST,                                                                                              \
         "ACL25.04 has no bit-reinterpreting function: NECast and NEDepthConvertLayer convert values, "        \
         "never bits")                                                                                         \
  MAP(TRUTH, kexprTruth, "arm_compute::NEElementwiseComparison(NotEqual)+NESelect")                            \
  /* ExprOp::CONVERT (ADR-0165 Decision 1, step 2): conversionRuleOf-driven, over this lane's own */           \
  /* AclConversionLane/aclCastConvert cast primitives (AclKernelExprLane.cpp's kexprConvert) -- never */       \
  /* a second conversion path of its own. NEDepthConvertLayer carries the BFLOAT16 widen NECast lacks. */      \
  MAP(CONVERT, kexprConvert, "arm_compute::NECast/NEDepthConvertLayer")

// ── Vendor fusion, and the vendor ops this list does not carry (ADR-0184) ──────────────────────────────────────────
//
// A vendor fusion is a LOWERING rule over consecutive ops this list names, never a delegated row. The pinned ACL
// v25.04 SDK documents no fusion between two ops this list names, so the lane has no fusion rule:
//   * NEArithmeticAddition, NEArithmeticSubtraction, NEPixelWiseMultiplication and every NEElementwise* function
//     (NEElementwiseDivision, NEElementwisePower, NEElementwiseComparison, ...) state their fused activation
//     argument as "Currently not supported" (arm_compute/runtime/NEON/functions headers).
//   * NEConvolutionLayer and NEBatchNormalizationLayer take a fused activation, "Only RELU, BOUNDED_RELU and
//     LU_BOUNDED_RELU supported", and this list names neither function.
//   * NEGEMM takes an ActivationLayerInfo through GEMMInfo ("Activation to apply after the matrix multiplication")
//     and documents no set the call folds in. The activations this list names are NEActivationLayer(ABS), (SQRT) and
//     (TANH); rewriting an already configured NEGEMM plus one of them into a single call changes no result and
//     rests on nothing the vendor documents.
// RELU / BOUNDED_RELU / LU_BOUNDED_RELU are not listed (native's relu and clamp are MAX / MIN picks by operand
// position, and the vendor's NEON FMAX / FMIN do not pick that way -- the MIN / MAX note above), so the documented
// fusions have no listed consumer. The rule is added, over listed ops, when this list names an activation a function
// above folds with native's exact semantics; AclCentralDispatchContractTest pins the listed activations.
//
// The vendor ops the SDK carries and this list does not, each with the vendor fact that stops it (the central
// dispatcher runs the op on another lane or as the native op, ADR-0184 §1):
//   ATTENTION     ACL v25.04 has no attention or scaled-dot-product function.
//   RECURRENCE    NELSTMLayer and NERNNLayer run ONE time step (they take output_state_in / cell_state_in and give
//                 the next state): a native lstmLayer or static_rnn over a sequence is a loop of vendor calls with
//                 carried state, a composition of vendor ops and not an op of the vendor.
//   NORM          NESoftmaxLayer, NENormalizationLayer, NEBatchNormalizationLayer, NEMeanStdDevNormalizationLayer and
//                 NEL2NormalizeLayer document the formula and no accumulation order for their sums, while native's
//                 norm rows fold in a fixed order and parity is bit-exact: no vendor result the translation can
//                 claim. A norm row lowers through this list's ops, and declareAclTensorFacts declines the sums.
//   REDUCE        carried: the REDUCE token is NEReductionOperation / NEArgMinMaxLayer, and each (monoid, type) pair
//                 is admitted only where declareAclTensorFacts says the vendor reproduces native's rule.
//   TOP-K, SORT   ACL v25.04 has no top-k or sort function.
//
// The ONE TensorOp list of the ACL vendor op list, expanded by AclKernelExprLane.cpp's aclTensorTable() and
// AclLaneMetadata.cpp's aclMetadataTensorTable() exactly like the ExprOp list above.
//
//   EMIT(op, statement, vendorOp)  a tensor statement the vendor implements, named
//   EXPAND(op)                     the central structural expansion over the emitted primitives
//   REJECT(op, reason)             the vendor implements no primitive for `op`
//
// CHUNK/POSITIONS/LOOP/PRECEDES are not listed: the lane presents whole tensors and folds through REDUCE
// (declareAclTensorFacts: presentsWholeTensors()), a presentation choice and not a missing vendor op.
#define SD_ACL_TENSOR_TRANSLATIONS(EMIT, EXPAND, REJECT)                                                        \
  EMIT(WIDEN, tokenWiden, "arm_compute::NECast/NEDepthConvertLayer")                                           \
  EMIT(NARROW, tokenNarrow, "arm_compute::NECast")                                                             \
  EMIT(FILL, tokenFill, "arm_compute::Tensor(constant)")                                                       \
  EMIT(BROADCAST, tokenBroadcast, "arm_compute::NETile")                                                       \
  EMIT(RESHAPE, tokenReshape, "arm_compute::NEReshapeLayer")                                                   \
  EMIT(SELECT, tokenSelect, "arm_compute::NESelect")                                                           \
  EMIT(REDUCE, tokenReduce, "arm_compute::NEReductionOperation/NEArgMinMaxLayer")                              \
  EMIT(CONTRACT, tokenContract, "arm_compute::NEGEMM")                                                         \
  /* READ is the central expansion over PERMUTE / PREFIX / RESHAPE / BROADCAST below; ACL's elementwise */     \
  /* functions broadcast, so an expanded READ is presented in kept. PREFIX slices through NESlice, so a */      \
  /* strict-prefix READ is admitted rather than declined (prefixRejection). */                                 \
  EXPAND(READ)                                                                                                 \
  /* OFFSET / BELOW are the central expansions bound + sum(IOTA * scale) and IOTA < bound over the emitted */  \
  /* IOTA constant below, the vendor's own elementwise functions doing the arithmetic. */                      \
  EXPAND(OFFSET)                                                                                               \
  EXPAND(BELOW)                                                                                                \
  EMIT(PERMUTE, tokenPermute, "arm_compute::NEPermute")                                                        \
  EMIT(PREFIX, tokenPrefix, "arm_compute::NESlice")                                                            \
  /* IOTA: the position operand of the index family -- a model-build-time constant (a function of the */       \
  /* extents alone, like FILL), handed to the vendor as an arm_compute::Tensor of exact S32 / F32 */           \
  /* integer values. NERange is not the route: it takes a configure-time float start/end/step and the */       \
  /* vendor documents no rounding rule for large spans. */                                                     \
  EMIT(IOTA, tokenIota, "arm_compute::Tensor(constant)")                                                       \
  EMIT(HALVES, tokenHalves, "arm_compute::NESplit")                                                            \
   EMIT(TAKE, tokenTake, "arm_compute::NEReshape+NEGather")                                                     \
  /* PAD: operands[0] extended along its last axis with the resolved constant (NEPadLayer, constant */         \
  /* mode, the high side of the innermost ACL dimension only). Only an expanded REDUCE asks for it. */         \
  EMIT(PAD, tokenPad, "arm_compute::NEPadLayer")                                                               \
  REJECT(WHEN, "an ACL function sequence has no run-time branch")

// The conversion pairs the lane's per-type covers admit but it has no statement for (TensorLaneTable::conversionPairs).
// INT64 is a NARROW source only: the plan holds a position at INT64 (ExprWalkPlan::positionValue) while this lane
// rides it on its S32 / F32 compute carrier (aclRecordedStatement), and tokenNarrow converts from that carrier. A WIDEN
// from INT64 would read INT64 storage, which no ACL tensor holds (dataTypeToArmCode has no INT64 code; holdsInputs
// declares none). Why the pair is not this lane's, or "".
inline std::string aclUncomputableConversion(kernelspec::TensorOp op, DataType from, DataType) {
  if (op == kernelspec::TensorOp::WIDEN && from == DataType::INT64)
    return "an ACL tensor holds no INT64 storage to widen from; INT64 is only a position's NARROW source";
  return "";
}

// The facts about the vendor's operand types, contractions and reductions that are not tokens: shared by
// AclKernelExprLane.cpp's aclTensorTable() and AclLaneMetadata.cpp's aclMetadataTensorTable(), so the real table and
// its projection state them once. `Table` is TensorLaneTable<AclExprLane> or TensorLaneTable<AclMetadataLane>.
template <typename Table>
void declareAclTensorFacts(Table& lane) {
  using kernelspec::ReduceMonoid;
  using kernelspec::TensorOp;
  // The presentation choice: the lane presents whole tensors and folds through REDUCE, so the streamed-fold
  // tokens (CHUNK / POSITIONS / LOOP / PRECEDES) are realized through it, never a missing vendor op.
  lane.presentsWholeTensors();
  lane.delegatingVendorOps();
  // tokenIota's constant carries exact integer positions in S32 or F32 (the index-family operand types);
  // tokenTake flattens the operand and its S32 indices and gathers through NEGather: F32, S32 and the U8 BOOL.
  lane.covers(TensorOp::IOTA, {DataType::INT32, DataType::FLOAT32});
  lane.covers(TensorOp::TAKE, {DataType::FLOAT32, DataType::INT32, DataType::BOOL});
  // tokenContract's arm_compute::NEGEMM always lands on the FLOAT32 compute type this lane pins; a CONTRACT whose
  // row binds any other accumulator type is EXPANDed (ContractOrder::expand), never routed through tokenContract.
  // MATRIX_UNIT is required because the statement is ACL's own GEMM primitive, the "matrix-capable path" the other
  // vendor lanes require it for; applyAclNeonDeviceFacts (DeviceClassFacts.cpp) declares matrixUnitTypes =
  // {FLOAT32, HALF, BFLOAT16}, every operand type this statement takes (HALF and BFLOAT16 widened onto NEGEMM's
  // FLOAT32). F16 CONTRACT is admitted (ContractSignature narrowing = STORAGE_ROUND), not through NEGEMM's native
  // F16 path -- NEGEMM's data-type table ties every operand to one dtype, so a native F16 NEGEMM can never hand this
  // lane the FLOAT32-typed value every downstream statement requires: WIDEN -> FLOAT32 CONTRACT -> NARROW through
  // NECast / NEDepthConvertLayer. A quantized INT8 CONTRACT is the central CALIBRATED_CONTRACT/1 region
  // (aclPrimitiveMappings), never a TensorLaneTable covers()/contracts() entry.
  lane.covers(TensorOp::CONTRACT, {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16})
      .contracts({kernelspec::denseContractSignature(DataType::FLOAT32, DataType::FLOAT32, DataType::FLOAT32),
                  aclHalfContractSignature(), aclBf16ContractSignature()})
      .require(TensorOp::CONTRACT, kernelspec::DeviceCapability::MATRIX_UNIT);
  // arm_compute::NECast's verified round-trip matrix: F32 and S32 through NECast directly; F16 round-trips through
  // NECast both directions (a pure format conversion, never hardware F16 arithmetic -- compute stays FLOAT32
  // through nativeFloatCompute); BOOL (held in U8) through NEElementwiseComparison + NESelect canonicalization,
  // bit-exact by construction; BFLOAT16 widens through arm_compute::NEDepthConvertLayer, whose own data-type table
  // documents `BFLOAT16 -> F32` directly, and narrows through NECast. INT64 is listed as a source because a NARROW's
  // source is read from this list (conversionRejection): a position the plan holds at INT64 is stored from its S32 / F32
  // carrier (tokenNarrow's provenance rule), and aclUncomputableConversion refuses every WIDEN from INT64.
  lane.covers(TensorOp::WIDEN, {DataType::FLOAT32, DataType::INT32, DataType::BOOL, DataType::HALF, DataType::BFLOAT16,
                                DataType::INT64})
      .covers(TensorOp::NARROW,
              {DataType::FLOAT32, DataType::INT32, DataType::BOOL, DataType::HALF, DataType::BFLOAT16})
      .conversionPairs(aclUncomputableConversion);
  // tokenPad's NEPadLayer constant is the resolved literal in F32, S32 or the U8 BOOL.
  lane.covers(TensorOp::PAD, {DataType::FLOAT32, DataType::INT32, DataType::BOOL});
  // The vendor's reductions, declared as table data (ADR-0154): the central legality
  // (TensorLaneTable::monoidTypeRejection / reduceMonoidLegality) admits a (monoid, accumulator) pair only when these
  // reproduce native's rule for it bit for bit; every other pair declines with the rule it breaks.
  //   fold order: NEReductionOperation folds SUM / PROD in the NEON lane-and-tree order of its kernel, not native's
  //     order, so a floating SUM / PROD declines (nativeFoldOrder = false); an integer SUM / PROD wraps modulo 2^32
  //     exactly as native's.
  //   NaN rule: a vendor MAX / MIN keeps a NaN by the NEON FMAX / FMIN rule, and no parity receipt shows it returns
  //     native's first NaN with its bits or skips NaNs, so a floating MAX / MIN declines (UNPROVEN); integers hold
  //     no NaN.
  //   tie rule: NEArgMinMaxLayer documents no tie-break and no NaN rule, so ARGMAX / ARGMIN decline at every type.
  //   MOMENTS (a 3-slot online FoldState) and ONLINE_SOFTMAX declare no coverage: NEReductionOperation folds one
  //     operand into one tensor, so the central legality declines them.
  //   NEReductionOperation / NEArgMinMaxLayer take F32 and S32; BOOL (U8) has no unquantized tuple.
  lane.coversMonoid(ReduceMonoid::SUM, {DataType::FLOAT32, DataType::INT32})
      .coversMonoid(ReduceMonoid::PROD, {DataType::FLOAT32, DataType::INT32})
      .coversMonoid(ReduceMonoid::MAX, {DataType::FLOAT32, DataType::INT32})
      .coversMonoid(ReduceMonoid::MIN, {DataType::FLOAT32, DataType::INT32})
      .coversMonoid(ReduceMonoid::ARGMAX, {DataType::FLOAT32, DataType::INT32})
      .coversMonoid(ReduceMonoid::ARGMIN, {DataType::FLOAT32, DataType::INT32});
  kernelspec::LibraryReduceSemantics librarySemantics;
  librarySemantics.nan = kernelspec::LibraryNanRule::UNPROVEN;
  librarySemantics.tie = kernelspec::LibraryTieRule::UNPROVEN;
  librarySemantics.nativeFoldOrder = false;
  librarySemantics.integerWraps = true;
  lane.monoidSemantics(librarySemantics);
  // Operand storage (ADR-0141, "operand storage is a lane-table declaration"): the same five types aclLaneComputes /
  // dataTypeToArmCode already gate in bindTypes, declared here too so central admission (operandStorageRejection) and
  // the coverage registry read the one fact instead of each re-deriving it from bindTypes' own decline.
  lane.holdsInputs({DataType::FLOAT32, DataType::INT32, DataType::BOOL, DataType::HALF, DataType::BFLOAT16})
      .holdsOutputs({DataType::FLOAT32, DataType::INT32, DataType::BOOL, DataType::HALF, DataType::BFLOAT16});
}

// The lane-wide traits both registrations declare (defined in AclLaneMetadata.cpp): a DELEGATION lane over a whole
// -tensor value space with no native-region mechanism -- a vendor op list supplies no native kernel and runs no
// native region -- one independent NEON kernel per ExprOp (no cross-dispatch fusion), and bit-exact storage retypes
// inside one range.
kernelspec::LaneTableTraits aclLaneTraits();

// The table this lane's checkable registration builds and seals. Declared
// here (defined in AclLaneMetadata.cpp) so a catalog-report consumer
// (KernelSpecConsistency.cpp) can read a resolved op's live outcome through
// ExprLaneTable's own public composed(op)/statement(op)/rejectionReason(op)
// accessors, the same table seal() already builds -- never a second copy of
// the admission result.
const kernelspec::ExprLaneTable<AclMetadataLane>& aclMetadataExprTable();

// The ONE ACL API-mapping list (defined in AclLaneMetadata.cpp): pure
// kernelspec data with no arm_compute type, so the real lane's registration
// (AclKernelExprLane.cpp's aclKernelLane) and this file's checkable
// registration (aclMetadataKernelLane) pass the identical regions as their
// KernelLane's mappings. A mapping resolves only on a device profile that
// enumerates its API and capabilities (resolveProgramRegionMapping).
std::vector<kernelspec::ProgramApiMapping> aclPrimitiveMappings();

// Idempotent; safe to call from any TU that needs "acl"'s checkable table
// registered before reading kernelspec::checkableLaneTables(). Registers
// ONLY into the checkable-only registry -- see this file's header comment.
void ensureAclLaneMetadata();

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_ACL_LANE_METADATA_H
