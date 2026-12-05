/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for additional information
 * regarding copyright ownership.
 ******************************************************************************/
#ifndef LIBND4J_CPU_KERNEL_EXPR_METADATA_H
#define LIBND4J_CPU_KERNEL_EXPR_METADATA_H

#include <array/DataTypeUtils.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/RowDispatch.h>

#include <string>
#include <unordered_set>
#include <vector>

// One declaration of the CPU-MLIR translator's primitive surface. The compiler
// binds these names to real MLIR statements; compiler-free AOT admission reads
// the same declarations without taking a compiler statement address or including
// LLVM/MLIR. These are capabilities, NOT compiler/runtime availability receipts.
//
// Metadata and compiler tables must expand the same declarations, including
// control-flow primitives; a source mapping is not by itself a runtime parity
// receipt.
#define SD_CPU_EXPR_TRANSLATIONS(LANE, MAP, COMPOSE, LIBM) \
  MAP(INPUT, typedPrimitive<kexprInput>, nullptr) \
  MAP(SCALAR_PARAM, typedPrimitive<kexprConstant>, nullptr) \
  MAP(CONST_F, typedPrimitive<kexprConstant>, nullptr) \
  MAP(NEG, typedPrimitive<kexprNeg>, nullptr) \
  MAP(ABS, typedPrimitive<kexprAbs>, nullptr) \
  MAP(SQRT, typedPrimitive<kexprSqrt>, nullptr) \
  MAP(ADD, typedPrimitive<kexprAdd>, cpuAdmitSum<LANE>) \
  MAP(SUB, typedPrimitive<kexprSub>, cpuAdmitSum<LANE>) \
  MAP(MUL, typedPrimitive<kexprMul>, nullptr) \
  MAP(DIV, typedPrimitive<kexprDiv>, nullptr) \
  MAP(SELECT, typedPrimitive<kexprSelect>, nullptr) \
  MAP(FMA, typedPrimitive<kexprFma>, nullptr) \
  MAP(STORAGE_ROUND, typedPrimitive<kexprStorageRound>, nullptr) \
  COMPOSE(MIN) COMPOSE(MAX) \
  MAP(CMP_LT, typedPrimitive<kexprCompare>, nullptr) \
  MAP(CMP_LE, typedPrimitive<kexprCompare>, nullptr) \
  MAP(CMP_GT, typedPrimitive<kexprCompare>, nullptr) \
  MAP(CMP_GE, typedPrimitive<kexprCompare>, nullptr) \
  MAP(CMP_EQ, typedPrimitive<kexprCompare>, nullptr) \
  MAP(CMP_NE, typedPrimitive<kexprCompare>, nullptr) \
  MAP(NOT, kexprLogical, nullptr) \
  MAP(AND, kexprLogical, nullptr) \
  MAP(OR, kexprLogical, nullptr) \
  LIBM(typedPrimitive<kexprLibm>) \
  MAP(BIT_AND, kexprBitwise, nullptr) \
  MAP(BIT_OR, kexprBitwise, nullptr) \
  MAP(BIT_XOR, kexprBitwise, nullptr) \
  MAP(BIT_NOT, kexprBitwise, nullptr) \
  MAP(SHL, kexprShift, nullptr) \
  MAP(SHR, kexprShift, nullptr) \
  MAP(MUL_HI, kexprMulHi, nullptr) \
  MAP(POSITION_WORD, kexprPositionWord, nullptr) \
  MAP(OUTPUT_COORD, kexprOutputCoord, nullptr) \
  MAP(OUTPUT_EXTENT, kexprOutputExtent, nullptr) \
  MAP(SCALAR_INTEGRAL, kexprScalarIntegral, nullptr) \
  MAP(INPUT_GATHER, kexprInputGather, nullptr) \
  MAP(REDUCE_POSITION, kexprReduceOrdinal, nullptr) \
  COMPOSE(LGAMMA) COMPOSE(DIGAMMA) COMPOSE(POLYGAMMA) \
  MAP(BOUNDED_LOOP, kexprBoundedLoop, nullptr) \
  COMPOSE(IGAMMA) COMPOSE(IGAMMAC) \
  MAP(BITCAST, kexprBitcast, cpuAdmitBitcast<LANE>) \
  MAP(TRUTH, typedPrimitive<kexprTruth>, nullptr) \
  /* CONVERT reads its operand in the walk's source type (exprConvertSource) and */ \
  /* yields its target type, as BITCAST moves bits: never typedPrimitive, whose  */ \
  /* float-walk wrapper widens a 16-bit float operand/result to the compute type. */ \
  MAP(CONVERT, kexprConvert, nullptr) \
  COMPOSE(EXP_SCALED)

// PERMUTE / PREFIX / IOTA are outside this per-position lane's presentation
// (TensorLaneTable::presentsPositions): READ, OFFSET and BELOW are emitted
// directly.
#define SD_CPU_TENSOR_TRANSLATIONS(EMIT, EXPAND) \
  EMIT(WIDEN, kexprWiden) EMIT(NARROW, kexprNarrow) \
  EMIT(FILL, kexprFill) EMIT(BROADCAST, kexprBroadcast) \
  EMIT(RESHAPE, kexprReshape) EMIT(HALVES, kexprHalves) \
  EMIT(BELOW, kexprBelow) EMIT(SELECT, kexprTensorSelect) \
  EXPAND(REDUCE) EMIT(CHUNK, kexprChunk) \
  EMIT(POSITIONS, kexprPositions) EMIT(LOOP, kexprLoop) \
  EMIT(PRECEDES, kexprPrecedes) EXPAND(CONTRACT) \
  EMIT(READ, kexprRead) EMIT(OFFSET, kexprOffset) \
  EMIT(TAKE, kexprTake) EMIT(WHEN, kexprWhen) \
  EMIT(PAD, kexprPad)

// CONTRACT is EXPAND: the shared streamed contraction template
// (KernelTemplates.h admitStreamedContract / emitStreamedContract) folds a
// position's own K operands from this lane's CHUNK / LOOP / FILL / WIDEN tokens
// and its scalar MUL / ADD / FMA statements, in the dispatcher's ContractOrder:
// one running accumulator seeded at +0, K ascending, one K position per round.
//   SERIAL_FMA (Mmul iArg 3)   acc = fma(l, r, acc)        native's matmulSerial
//   every other contraction    acc = acc + l * r, with the product rounded on
//                              its own (NativeFmaPolicy::SEPARATE below, as
//                              MLIREngine's FPOpFusion::Strict builds it):
//                              native's usualGemm
// That is native's own K order at every K and every dtype, the order ADR-0184
// rule 5 requires of every lane and the same declaration JitSimtLane.h's NVRTC
// / PTX lanes and the reference streamed lane make. No lane-local dot is
// written, and the table states no covers(CONTRACT) tuple and no contractTile,
// because an EMIT of CONTRACT here could be neither reached nor native's order:
//  * A CONTRACT EMIT is selected only for the operand geometry its table
//    declares (TensorLaneTable::contractGeometry, TILES when undeclared) and a
//    per-position lane presents POSITION_VECTORS (contractGeometryOf,
//    RowDispatch.h), so contractExpandsFor answers EXPAND for every call here:
//    an EMIT statement and tuples over it would be declarations nothing
//    reaches.
//  * Declaring POSITION_VECTORS would not make an EMIT native's. A SERIAL_FMA
//    call EXPANDs on every lane, and an EMITted contraction folds each K tile
//    from +0 and adds it to the carried accumulator (emitStreamedContract),
//    (((0 + p0) + p1) + ...) restarted on every tile of min(K,
//    LaneTableTraits::kMaxContractTile) rounded down to a power of two: not
//    native's single ascending chain once K spans two tiles (K = 7 already
//    splits 4 + 3).
//  * An EINSUM contraction is told to EMIT or EXPAND by the geometry alone
//    (dispatchExpandsContract, RowDispatchTemplates.h), so an operand tuple
//    the table does not list (DOUBLE, an integer) would decline where it
//    expands now.
// The accumulator is the dispatch compute type, never raw HALF or BFLOAT16:
// MatmulContract's gemmAccumulator (helpers/matmul.h mixedGemmComputeType)
// returns FLOAT32 for every HALF / BFLOAT16 / FLOAT32 operand combination that
// does not involve DOUBLE, so native's own K-contraction never accumulates in a
// 16-bit float. The pipeline keeps bf16 as raw 16-bit bits that only scalar
// compute may carry (mlir/passes/BFloat16Storage.h); kexprChunk widens each
// bf16 element to an exact f32 before the template's WIDEN.
// kexprWhen is one scf.if per invocation over that invocation's own i1 (one
// position per invocation, no row collective), so a PER_LANE region is honored
// as is.
// coversMonoid(MOMENTS, ...) is admission documentation, not an admission
// gate: REDUCE is EXPAND(REDUCE) just above, and TensorLaneTable::
// monoidTypeRejection (KernelTemplates.h) answers "" unconditionally unless
// mode(REDUCE) == EMIT, so this declaration changes no admitted reduce's
// meaning -- VARIANCE/STANDARD_DEVIATION's MOMENTS pass (ReduceContract.h)
// already admits on this lane purely through admitPasses's EXPAND branch.
// FIRST_MATCH/LAST_MATCH need no entry of their own: reduceProgramOf gives
// their pass plain MIN/MAX (ReduceContract.cpp's matchPositionProgram), never
// the ReduceMonoid::FIRST_MATCH/LAST_MATCH literal, so a coversMonoid keyed
// on those two ordinals would itself be unreachable dead declaration.
#define SD_CPU_TENSOR_CAPABILITIES(TABLE) \
  TABLE.predicates({kernelspec::PredicateScope::PER_LANE}); \
  TABLE.coversMonoid(kernelspec::ReduceMonoid::MOMENTS, {DataType::FLOAT32, DataType::DOUBLE});

namespace sd {
namespace graph {

// The lane's value space holds scalar positions and vector tiles;
// positions share the Value C++ type (Index == Value). The metadata lane and the
// compiler lane take their Value / Index pair from this one declaration, so a
// central admission rule that reads the pair (RowDispatchTemplates.h admitScan:
// a prefix scan needs Value == Index) answers identically in both builds.
template <typename V>
struct CpuLaneValueSpace {
  using Value = V;
  using Index = V;
};

// Compile-time Value-space and erased traits share this declaration. The
// compiler lane inherits it; the metadata lane owns no IR/compiler objects.
struct CpuLaneTypeMetadata {
  static constexpr bool wholeSpace = false;
  static kernelspec::LaneTableTraits traits() {
    // No contractTile: CONTRACT is EXPANDed (SD_CPU_TENSOR_TRANSLATIONS above), a
    // one-K-position round that no tile bound reads (contractOrderFor).
    kernelspec::LaneTableTraits result{wholeSpace, kernelspec::LaneFoldOrder::HOST_CHUNKS};
    // Every term this lane's ADD/SUB walks converts and rounds on its own
    // (cpuSumRejection below reads this field instead of a separate local
    // NativeFmaPolicy::SEPARATE literal): no statement looks through a child
    // or emits fma, matching CpuComputeScope's doc comment in
    // CpuKernelExprLane.cpp ("both JIT and AOT code generation use
    // MLIREngine's FPOpFusion::Strict target").
    result = result.withFmaPolicy(kernelspec::NativeFmaPolicy::SEPARATE);
    // ADR-0144/G1: cpu_mlir's own fused_kernel ABI now carries a
    // data-dependent-extent (compaction) dispatch's KernelStages scratch as
    // host-owned memref arguments (CpuIRBuilder::buildModule), so its own
    // scratch survives past one invocation's call -- MlirCpuGraphBackend's
    // DynamicOutputResizer-carrying executeSegment overload grows/shrinks the
    // real output through it. Hexagon re-registers these SAME tables
    // (HexagonLaneTables.cpp) but has no persistent scratch ABI or host
    // count-readback of its own: that re-registration explicitly overrides
    // this one field back to false, so flipping it here never widens
    // Hexagon's own admission or AOT export.
    result = result.sizingDataDependentExtents();
    // ADR-0194 section 5: a stage that counts its rows from the SHAPE_TABLE opens its row loop in bindSlot, once
    // the table is read, with stageRowCount as its stop (CpuKernelExprLane.cpp).
    result = result.readingStageRowsFromShapeTable();
    // ADR-0194 R1: a range's one SHAPE_TABLE is a typed runtime memref of fused_kernel (CpuIRBuilder::buildModule),
    // staged per call from every member's live iArgs (MlirCpuGraphBackend::executeSegment, rangeShapeTableBytes);
    // each member's SCALAR_INTEGRAL reads its own words (kexprScalarIntegral). Hexagon's re-registration overrides
    // this back to false: its binder stages no range table.
    result = result.bindingRangeShapeTable();
    // ADR-0184 decision 3 (a RowGraph LOOP) and every family whose stages carry KernelStages::loops: a loop
    // range is ONE scf.for in fused_kernel around its stages' kernels (CpuExprLane::beginStageLoop,
    // LaneStageLoopRegion in RowDispatch.h), so the module holds every stage once whatever the trip count.
    // Hexagon re-registers these tables (HexagonLaneTables.cpp) and builds the same module without the parallel
    // runtime (HexagonIRBuilder.cpp): its row loops are inline scf.for at the same insertion point, so a stage loop
    // is one more enclosing scf.for there too.
    result = result.runningStageLoops();
    // ADR-0202 CWU-4.2 / ADR-0201 D2: admission is compositional and the emission probe is retired
    // (LaneTableTraits::emissionProbeRetired). Neither CpuMetadataLane nor CpuExprLane implements
    // probeEmission; an emission defect is a production THROW (productionEmissionVerdict), never a
    // predicted decline. Hexagon copies these traits (HexagonLaneTables.cpp
    // hexagonTraitsWithoutDataDependentExtents), so its duplicate probe sweep retires with this one.
    result = result.retiringEmissionProbe();
    // cpu_mlir (and hexagon, which reuses these tables) translates central
    // programs into its own IR: a LOWERING lane (LaneKind.h).
    return result.declared(kernelspec::LaneKind::LOWERING);
  }
  bool integral = false;
  bool computeSigned = true;
  int computeIntBits = 0;
  // bindTypes() zeroes computeIntBits for a floating compute (it only widths
  // an integer/BOOL one, via IntegralHolding), so computeIntBits/integral
  // alone cannot tell FLOAT32 apart from DOUBLE; this holds types.compute
  // verbatim instead, for accumulatorType() below
  // (TensorLaneTable::coversMonoid / LaneAccumulator, KernelTemplates.h,
  // ADR-0154).
  DataType computeType = DataType::UNKNOWN;
  int inputTotal = 0;
  std::vector<double> scalars;
  int inputCount() const { return inputTotal; }
  int scalarCount() const { return static_cast<int>(scalars.size()); }
  int integerWidth() const { return integral ? computeIntBits : 0; }
  DataType accumulatorType() const { return computeType; }
  // The walk's lane contract (KernelExprEmitter.h).
  DataType boundCompute() const { return computeType; }
  double scalarValue(int ordinal) const { return scalars.at(static_cast<size_t>(ordinal)); }
  std::string bindTypes(const kernelspec::LaneTypes& types);
};

// Storage ABI, shared with CpuIRBuilder's typed memref construction. BOOL is
// byte storage but i1 expression compute; half/bfloat storage computes in f32.
unsigned cpuFusedKernelElementBits(DataType type);
bool cpuFloat(DataType type);
bool cpuInteger(DataType type);
bool cpuUnsignedCompute(DataType type);
std::string cpuSumRejection(const kernelspec::ExprNode& node);

// Derived from the one shared width rule (ElementTypeTable.h's
// kspecBitcastWidthOk, the same rule MlirNarrowing.h's kspecBitcastElement
// applies when it actually builds the mlir::Type) instead of a locally
// re-derived {32, 64} list -- which silently disagreed with the shared rule
// by excluding width 16 (a HALF integer representation <-> f16 bitcast),
// and would only have been caught by kexprBitcast's own emission-time throw
// after this admission function had already said "". The floating (non-
// integral) case is never narrower here: bindTypes above restricts floating
// compute to FLOAT32 (32 bits) or DOUBLE (64 bits), both already covered.
template <typename Lane>
kernelspec::RouteVerdict cpuAdmitBitcast(const Lane& lane, const kernelspec::ExprNode&) {
  if (lane.integral && !kernelspec::kspecBitcastWidthOk(static_cast<unsigned>(lane.integerWidth())))
    return "CPU BITCAST needs a 16/32/64-bit integer representation for IEEE FLOAT16/FLOAT32/DOUBLE";
  return kernelspec::RouteVerdict();
}

template <typename Lane>
kernelspec::RouteVerdict cpuAdmitSum(const Lane&, const kernelspec::ExprNode& node) {
  return cpuSumRejection(node);
}

// The compute types this lane computes in, as a node scope or a bound compute:
// a float of at least 32 bits (FLOAT32, DOUBLE; HALF / BFLOAT16 compute through
// FLOAT32), an integer, or BOOL.
inline bool cpuComputesIn(DataType type) {
  const kernelspec::ElementTypeInfo& info = kernelspec::elementTypeInfo(type);
  return (info.isFloat() && info.storageBits >= 32) || info.isInteger() || info.isBool();
}

// Empty when this lane can scope a node to `node.computeType` (UNKNOWN inherits
// the walk), otherwise why not -- the one answer the metadata lane's and the
// compiler lane's node policy share.
inline kernelspec::RouteVerdict cpuAdmitComputeScope(const kernelspec::ExprNode& node) {
  if (node.computeType == DataType::UNKNOWN || cpuComputesIn(node.computeType)) return kernelspec::RouteVerdict();
  return "the CPU-MLIR lane holds no " + DataTypeUtils::asString(node.computeType) + " node compute scope";
}

// Rescopes the integer / float state of `lane` (the metadata lane, or the
// compiler lane's admission-only dry run) to `node.computeType`: an integer or
// BOOL scope is held in an integer register of its own width and signedness
// (BOOL as the 1-bit truth value), a float scope is never integral.
template <typename Lane>
void cpuApplyNodeScopeState(Lane& scoped, const kernelspec::ExprNode& node) {
  const kernelspec::ElementTypeInfo& info = kernelspec::elementTypeInfo(node.computeType);
  scoped.integral = info.isInteger() || info.isBool();
  if (!scoped.integral) return;
  const kernelspec::IntegralHolding holding = kernelspec::integralHoldingOf(node.computeType, /*oneBitTruth=*/true);
  scoped.computeSigned = holding.isSigned;
  scoped.computeIntBits = holding.bits;
  scoped.computeType = node.computeType;
}

// A computeType node (e.g. a FLOAT32 / DOUBLE reflection -- CpuComputeScope's
// `scope()` in CpuKernelExprLane.cpp rescopes the compiler lane to it) is
// meaningful inside an INTEGRAL walk too: exprIntegralComposition
// (KernelExprMath.cpp) emits POW/ATAN2/EXP/LOG/... at a non-float storage as
// exactly this kind of node, mirroring native's generic platformmath.h
// p_pow<T>/p_atan2<T>/... fallback. Admission must rescope identically to
// emission (ADR-0141 "admission == build") without ever building real IR, so
// this rescopes only the lane's type state on a copy -- the fields a node's
// own per-op admission could read -- the same thing
// CpuComputeScope::scopeAdmission does for the compiler lane's own
// admission-only (no builder) dry run. Named once here so the metadata lane
// (the catalog gate and admitDispatch) and the compiler lane's admission can
// never drift apart on it.
template <typename Lane>
kernelspec::RouteVerdict cpuAdmitNodePolicy(const Lane& lane, const kernelspec::ExprNode& node,
                                            typename kernelspec::ExprLaneTable<Lane>::Admission original) {
  const kernelspec::RouteVerdict unsupported = cpuAdmitComputeScope(node);
  if (!unsupported.empty()) return unsupported;
  Lane scoped = lane;
  if (node.computeType != DataType::UNKNOWN) cpuApplyNodeScopeState(scoped, node);
  return original ? original(scoped, node) : kernelspec::RouteVerdict();
}

// Ensure the same metadata is registered before a compiler-free AOT consumer
// aliases it. Does not initialize or claim availability of a compiler/device.
void ensureCpuKernelLaneMetadata();
std::string admitCpuDispatchRange(const std::vector<kernelspec::RowDispatch>& members,
                                  const std::vector<LongType>& segmentOutputs);

// Exact module ABI boundary shared by compiler export and AOT runtime binding.
// Requested IDs are flat output-slot IDs, not operation indices.
std::unordered_set<int> cpuKernelExternallyVisibleOutputs(
    NativeSlot* slots, int startSlot, int endSlot, int totalSlots,
    NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
    const int* requestedOutputSlotIndices = nullptr, int numRequestedOutputs = 0);

}  // namespace graph
}  // namespace sd
#endif  // LIBND4J_CPU_KERNEL_EXPR_METADATA_H
