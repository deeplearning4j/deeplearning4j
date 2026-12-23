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
 *  SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_KERNELSPEC_SPIRVEXPRLANE_H
#define LIBND4J_KERNELSPEC_SPIRVEXPRLANE_H

// The per-invocation scalar statement state (SpirvExprLane, renamed from
// VulkanExprLane) and the kexpr* ExprOp statement table it binds
// (kernelspec::ExprLaneTable<VulkanSimtLane> in VulkanOpLowerings.cpp calls
// these on it). Moved out of graph/vulkan/VulkanOpLowerings.cpp
// (ADR-0141/0154 lane-sharing cleanup): every statement here is written in
// MLIR arith/math ops over kernelspec::SpirvLaneTypeState and the shared
// SpirvNumericPrimitives.h primitives, with no Vulkan API or SPIR-V-target-
// specific op anywhere in it, so Level Zero's future Kernel-flavor emission
// lane reuses this table verbatim instead of a per-backend copy.
//
// VulkanExprArgs is renamed SpirvExprArgs here (it travels with the lane, no
// alias kept under the old name). vulkanNarrowScalar, VulkanScalarStatement
// and vulkanExpressionRegister stay Vulkan-named but have since moved to
// graph/kernelspec/SpirvSimtLane.h (the flavor-templated SIMT lane) rather
// than VulkanOpLowerings.cpp -- still retyped to SpirvExprLane/SpirvExprArgs,
// same as here. VulkanNodeScope itself was renamed SpirvNodeScope there
// (ADR-0141/0154/0160): it is not a template, so the SpirvNodeTypes type and
// spirvNodeTypesOf/spirvApplyNodeTypes/spirvScopedNodeTypes functions it
// calls (SpirvLaneTypeState.h) had to already be kernelspec-named and
// declared in this layer, not reached through a graph/vulkan include.
//
// No cross-namespace call: kexprSum's FMA pairing decision now reads
// spirvFmaPolicy() below, a backend-neutral function of this file's own
// kernelspec::FmaSumContraction.h vocabulary (NativeFmaPolicy::
// CONTRACT_ONE_PRODUCT, the same constant kernelspec::spirvLaneTableTraits()
// sets identically for every SpirvFlavor). graph/vulkan/VulkanLaneMetadata.h's
// own vulkanFmaPolicy delegates to this function rather than re-deriving it,
// so SpirvExprLane.h has no dependency on VulkanLaneMetadata.h having been
// included first -- needed because SpirvSimtLane.h now pulls this header in
// for every TU that includes it (VulkanOpLowerings.cpp, VulkanSegmentRecorder
// .cpp, NativeDynamicShapePlan.cpp, and Level Zero's future table-builder).
//
// Include only from translation units already compiled against MLIR
// (HAVE_MLIR), same contract as KernelExprMlirEmitter.h and
// graph/kernelspec/SpirvSimtPrimitives.h / SpirvNumericPrimitives.h.

#include <graph/kernelspec/ElementTypeMlir.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelExprMlirEmitter.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/SpirvLaneTypeState.h>
#include <graph/kernelspec/SpirvNumericPrimitives.h>

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/Dialect/Math/IR/Math.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/Location.h>
#include <mlir/IR/Value.h>

#include <llvm/Support/Casting.h>

#include <cstddef>
#include <cstdint>
#include <optional>

namespace sd {
namespace kernelspec {

// Flat kernel argument `argument`'s current element offset: word `argument` of a
// stage's trailing offsets table (VulkanSegmentRecorder::recordOp writes one i64 per
// argument, inputs then outputs, and refreshes it on every replay), as an index. The
// one implementation of the argumentBase hook for every SPIR-V lane -- the SIMT lane's
// tensor-level loads/stores and the scalar lane's INPUT_GATHER loads -- so no read of
// a view can address its parent's base instead.
inline mlir::Value spirvArgumentElementOffset(mlir::OpBuilder& b, mlir::Location l, mlir::Value offsets,
                                              int argument) {
  if (!offsets) THROW_EXCEPTION("SPIR-V lane: argumentBase read before the stage's offsets table was bound");
  const mlir::Value index = b.create<mlir::arith::ConstantIndexOp>(l, argument);
  const mlir::Value offsetWord = b.create<mlir::memref::LoadOp>(l, offsets, mlir::ValueRange{index});
  return b.create<mlir::arith::IndexCastOp>(l, b.getIndexType(), offsetWord);
}

// The type facts (integral, signedness, widths, scalars, device, the walked
// graph) are SpirvLaneTypeState's, the state the admission predicates read
// too (VulkanLaneMetadata.h's VulkanMetadataLane binds the same shared
// type). The mlir types below are derived from it by syncTypes and never
// set any other way, so emission writes exactly the types admission
// decided on.
struct SpirvExprLane : SpirvLaneTypeState {
  using Value = mlir::Value;
  using Index = mlir::Value;

  SpirvExprLane(mlir::OpBuilder& builder, mlir::Location location) : b(builder), loc(location) {}

  mlir::OpBuilder& b;
  mlir::Location loc;
  mlir::FloatType compute;  // null when computeFloatBits is 0
  mlir::FloatType storage;  // null when the output is not a float format
  // ADR-0141 M1 integral compute (KernelComputeType::INTEGRAL): `compute`/
  // `storage` above stay null and this takes over. The op's one shared
  // integer storage type is also its compute type (KernelExpr.h's integral
  // contract), so `computeSigned` alone (the output dtype's signedness,
  // kernelExprUnsigned) decides DIV/SHR/MIN/MAX/compare.
  mlir::IntegerType computeInt;
  std::vector<mlir::Value> inputs;

  // The MAP position (section 5 (j)): the index READ / OFFSET / POSITION_WORD
  // address from. VulkanSimtLane keeps it current.
  mlir::Value index;

  // The open kernel's output-0 shape (VulkanSimtLane::beginKernel binds this from
  // DispatchKernel::outputs[0].shape before any statement runs). ExprOp::OUTPUT_COORD
  // (below) is the only leaf that reads it -- every other leaf/operand already has its
  // shape from its own bound operand, mirroring CpuExprLane::kernelOutputs.
  std::vector<LongType> outputShape;

  // ExprOp::INPUT_GATHER's two pieces of state (ADR-0134/0141): every input's raw memref
  // and SlotOperand (shape + strides), bound by SpirvSimtLane::beginKernel from the same
  // kernel.inputs/inputs_ its own loadTensor (section (g)) addresses through -- this inner
  // scalar lane otherwise only ever sees `inputs` above (the pre-fetched per-position
  // value, never a raw memref), so a computed-coordinate read needs its own copy of both.
  std::vector<mlir::Value> gatherMemrefs;
  std::vector<SlotOperand> gatherOperands;
  // The stage's trailing element-offset table (one i64 word per flat kernel argument,
  // VulkanSegmentRecorder::recordOp), bound by SpirvSimtLane::beginKernel with the two
  // vectors above. Every argument is bound as its WHOLE backing allocation, so a gathered
  // read of a view must add the view's current element offset exactly as the outer lane's
  // tensor-level loadTensor does; without it a nonzero-offset view was read from its
  // parent's first element (FusedLlmOpsLayoutTest.visionEmbeddingMergeOfSteppedViews).
  mlir::Value gatherOffsets;

  // Index arithmetic kernelspec::stridedElementOffset (RowDispatch.h section 5a) drives
  // generically over any Lane offering multiply/add/constant on its Index type -- the same
  // three primitives CpuExprLane's own add/mul/constant provide for its Index space. Index
  // and Value coincide here (both plain mlir::Value; no index-vs-compute-type split the way
  // CpuExprLane's asIndex() bridges), so these operate directly on Value.
  Value multiply(Value x, Value y) { return b.create<mlir::arith::MulIOp>(loc, x, y); }
  Value add(Value x, Value y) { return b.create<mlir::arith::AddIOp>(loc, x, y); }
  Value constant(LongType v) { return b.create<mlir::arith::ConstantIndexOp>(loc, v); }

  // The argumentBase hook stridedElementOffset detects (HasArgumentBase, RowDispatch.h
  // section 5a): argument `argument`'s current element offset from the offsets table.
  // SpirvSimtLane::argumentBase reads the same table through the same function.
  Index argumentBase(int argument) { return spirvArgumentElementOffset(b, loc, gatherOffsets, argument); }

  // ADR-0194: the open kernel's SHAPE_TABLE records, the outer SIMT lane's own
  // (SpirvSimtLane::beginKernel binds this with gatherOffsets; null outside a
  // kernel). A gathered read of an input the table holds addresses through its
  // run-time strides, exactly as the outer lane's loadTensor does; any other
  // input keeps its operand's literal stride.
  const KernelShapeTable<Index>* gatherShapeTable = nullptr;
  bool runtimeExtents(int argument) const { return gatherShapeTable != nullptr && gatherShapeTable->holds(argument); }
  // HasRuntimeStrides: an input the table does not hold keeps its gathered
  // operand's literal strides, so zero-stride axes drop out of the text.
  bool runtimeStrides(int argument) const { return runtimeExtents(argument); }
  Index argumentExtent(int argument, int axis) {
    if (!runtimeExtents(argument))
      THROW_EXCEPTION("SpirvExprLane: argumentExtent of an argument the kernel's shape table does not hold");
    const auto& extents = gatherShapeTable->extents.at(static_cast<size_t>(argument));
    if (axis < 0 || static_cast<size_t>(axis) >= extents.size())
      THROW_EXCEPTION("SpirvExprLane: argumentExtent axis out of range");
    return extents[static_cast<size_t>(axis)];
  }
  Index argumentStride(int argument, int axis) {
    if (runtimeExtents(argument)) {
      const auto& strides = gatherShapeTable->strides.at(static_cast<size_t>(argument));
      if (axis < 0 || static_cast<size_t>(axis) >= strides.size())
        THROW_EXCEPTION("SpirvExprLane: argumentStride axis out of range");
      return strides[static_cast<size_t>(axis)];
    }
    if (argument < 0 || static_cast<size_t>(argument) >= gatherOperands.size())
      THROW_EXCEPTION("SpirvExprLane: argumentStride of an input this row did not bind for gather");
    const SlotOperand& operand = gatherOperands[static_cast<size_t>(argument)];
    if (axis < 0 || static_cast<size_t>(axis) >= operand.strides.size())
      THROW_EXCEPTION("SpirvExprLane: argumentStride axis out of range");
    return constant(operand.strides[static_cast<size_t>(axis)]);
  }

  // ExprOp::INPUT_GATHER leaf (section (g)'s one computed-coordinate load, reached from the
  // scalar ExprGraph walk instead of the tensor-level MAP driver): the identical
  // stridedElementOffset + memref::LoadOp SpirvSimtLane::loadTensor already uses, built from
  // this lane's own copy of the input's memref/operand (gatherMemrefs/gatherOperands above)
  // since this inner lane has no access to the outer SIMT lane's inputs_/inputOperands_.
  Value loadTensor(int input, const std::vector<Index>& coords) {
    if (input < 0 || static_cast<size_t>(input) >= gatherMemrefs.size()) {
      THROW_EXCEPTION("SpirvExprLane: loadTensor of an input this row did not bind for gather");
    }
    const SlotOperand& operand = gatherOperands.at(static_cast<size_t>(input));
    const mlir::Value address = kernelspec::stridedElementOffset(*this, operand, input, coords);
    return b.create<mlir::memref::LoadOp>(loc, gatherMemrefs[static_cast<size_t>(input)], mlir::ValueRange{address});
  }

  // The mlir types of the bound type state.
  void syncTypes() {
    compute = computeFloatBits == 64 ? b.getF64Type() : computeFloatBits == 32 ? b.getF32Type() : mlir::FloatType{};
    computeInt = computeIntBits != 0 ? b.getIntegerType(static_cast<unsigned>(computeIntBits)) : mlir::IntegerType{};
    if (storageElement == "f16") storage = b.getF16Type();
    else if (storageElement == "bf16") storage = b.getBF16Type();
    else if (storageElement == "f32") storage = b.getF32Type();
    else if (storageElement == "f64") storage = b.getF64Type();
    else storage = {};
  }
  IeeeOps ieee() const { return IeeeOps{b, loc, compute.isF64()}; }

  // Installs `values` as the INPUT values the next walk reads (SimtLane's
  // bind, after it unwraps each SimtValue to its register).
  void bind(std::vector<mlir::Value> values) {
    inputs = std::move(values);
    inputTotal = static_cast<int>(inputs.size());
  }

  // The primitives the central walk decides a float comparison / truth test
  // with on a device whose comparisons are not IEEE-exact
  // (KernelExprEmitter.h's LaneBitPredicates; defined below).
  MlirConversionLane exprConversionLane();
  sd::DataType exprValueType(const mlir::Value& value) const;
  static mlir::Value exprConversionValue(const mlir::Value& value) { return value; }
};

using SpirvExprArgs = ExprStatementArgs<mlir::Value>;

inline mlir::Value notBool(mlir::OpBuilder& b, mlir::Location l, mlir::Value v) {
  return b.create<mlir::arith::XOrIOp>(
      l, v, b.create<mlir::arith::ConstantIntOp>(l, 1, 1u));
}

inline mlir::Value kexprInput(SpirvExprLane& lane, const SpirvExprArgs& args) {
  return lane.inputs[static_cast<size_t>(args.node.index)];
}

// ExprOp::BITCAST: the operand's bits as the same-width value of the other
// representation (arith.bitcast), a float's integer pattern or an integer's
// float. The typed plan reads the operand in its own held type and holds the
// result in kspecBitcastResultType of that type, so the node policy
// (emitVulkanNodePolicy) converts neither side.
inline mlir::Value kexprBitcast(SpirvExprLane& lane, const SpirvExprArgs& args) {
  const mlir::Type to = kspecBitcastElement(lane.b, args.a->getType());
  if (!to) {
    THROW_EXCEPTION("kexprBitcast: an integer with no same-width float");
    return {};
  }
  return lane.b.create<mlir::arith::BitcastOp>(lane.loc, to, *args.a);
}

// kspecIntegralDataType's (KernelExprMlirEmitter.h) float counterpart: the
// sd::DataType a non-integer MLIR value's own type holds, so a central
// composition (composeTruth, composeSaturatingFloatToInt) can be called
// without re-deriving its DataType from the lane's declared compute state.
// Vulkan's float COMPUTE is always f32 or f64 (SpirvLaneTypeState's doc
// comment: a 16-bit format is storage-only), but a NARROW operand may still
// arrive as a real f16/bf16 value, so every float width is covered. An
// overload of kspecFloatDataType(mlir::Type) (ElementTypeMlir.h), not a
// separate name: both resolve the same shared mapping, which covers
// FLOAT8/FLOAT8_E5M2 as real DataType values instead of aborting. No
// lane-local duplicate of a central mapping.
inline sd::DataType kspecFloatDataType(mlir::Value value) {
  return kspecFloatDataType(value.getType());
}

// The sd::DataType a scalar operand's own representation holds, for a
// central composition that needs the exact DataType rather than the lane's
// declared compute state: `declared` when the caller already knows it (a
// declared raw-truthiness predicate's storage type -- ExprStatementArgs::
// rawTruthinessOf -- or a NARROW's explicit `from`), otherwise BOOL for an
// i1 value, kernelspec::integerDataType(width, isSigned) for another
// integer (the width read from the value itself, exactly
// kspecIntegralDataType's own convention), or kspecFloatDataType for a
// float.
inline sd::DataType kexprOperandDataType(mlir::Value value, sd::DataType declared, bool isSigned) {
  return kspecOperandDataType(value, declared, isSigned);
}

inline MlirConversionLane SpirvExprLane::exprConversionLane() {
  // Scalar statement values: the shape carrier is any scalar type.
  return MlirConversionLane{b, loc, b.getI1Type()};
}

inline sd::DataType SpirvExprLane::exprValueType(const mlir::Value& value) const {
  return kexprOperandDataType(value, sd::DataType::UNKNOWN, computeSigned);
}

// ExprOp::TRUTH: native truthiness (ConversionCompositions.h's
// composeTruth over MlirConversionLane) -- a float's bits without the sign
// bit decide it (NaN and every subnormal true, +-0 false), a BITCAST-based
// test a driver without DenormPreserve/SignedZeroInfNanPreserve cannot
// flush, unlike a plain float compare. A declared raw predicate (ADR-0154;
// args.rawTruthinessOf(node.a), set by selectionSignature's
// predicateInputs) is tested in its own storage type: the typed plan reads a
// raw-truthiness operand in the type it holds (ExprStatementArgs::operandTypeOf),
// so emitVulkanNodePolicy hands it over unconverted. KernelSpec.cpp's
// validateSignature enforces that a predicateInputs operand is consumed only
// by this op -- CMP_* never sees one -- so this is the one place that reads
// it, not a CMP_NE/CMP_EQ structural special case.
inline mlir::Value kexprTruth(SpirvExprLane& lane, const SpirvExprArgs& args) {
  const mlir::Value value = *args.a;
  // node.a is the operand's own node index into the graph; rawTruthinessOf
  // looks that child up in rawValues (NOT args.rawTruthiness, which is only
  // ever set on the node that IS the declared-predicate INPUT itself).
  // kspecRawTruthDataType (KernelExprMlirEmitter.h) disambiguates a declared
  // BOOL predicate -- storage width (i8) on the wire, never BOOL's 1-bit
  // canonical type, unless `value` is already i1 -- before kexprOperandDataType
  // (which otherwise returns `declared` unchanged) or composeTruth see it.
  const sd::DataType declared = kspecRawTruthDataType(value, args.rawTruthinessOf(args.node.a));
  const sd::DataType type = kexprOperandDataType(value, declared, lane.computeSigned);
  MlirConversionLane conv{lane.b, lane.loc, value.getType()};
  return composeTruth(conv, value, type);
}

// A literal the walk resolved (ExprLiteral: its type, and an integer's exact
// bits): an integer in the register SPIR-V holds its type in (BOOL's byte,
// IntegralHolding oneBitTruth=false), a float in the compute type.
inline mlir::Value literalValue(SpirvExprLane& lane, const ExprLiteral& literal) {
  if (literal.integral)
    return kspecIntegerConstant(lane.b, lane.loc, lane.b.getIntegerType(integralHoldingOf(literal.type, false).bits),
                                static_cast<int64_t>(literal.bits));
  return floatConst(lane.b, lane.loc, lane.compute, literal.value);
}

inline mlir::Value kexprConstant(SpirvExprLane& lane, const SpirvExprArgs& args) {
  return literalValue(lane, args.resolvedLiteral());
}

// Ordered IEEE comparisons: false on NaN except NE, -0 == +0.
//
// CMP_* never sees a declared raw-truthiness predicate: KernelSpec.cpp's
// validateSignature enforces that a predicateInputs operand is consumed only
// by ExprOp::TRUTH (kexprTruth, above), and a truthiness test of a value in
// KernelSpecOpTable.cpp is truthy(), never a literal ne(x, 0.0) / eq(x, 0.0).
// Every operand CMP_* receives is read in the type the typed plan gives the
// comparison (ExprStatementArgs::operandTypeOf, converted by
// emitVulkanNodePolicy) -- including a needsReducePosition pass's finalize,
// where the folded INT64 accumulator and its literal threshold (the walk's
// INT64 carrier literal) already agree. The ordering domain is the walk's
// (ExprStatementArgs::compare).
inline mlir::Value kexprCompare(SpirvExprLane& lane, const SpirvExprArgs& args) {
  const ExprCompareOrder& order = args.compareOrder();
  if (!order.isFloat()) return kspecIntegerCompare(lane.b, lane.loc, args.node.op, *args.a, *args.b, order.isSigned());
  // The device's own IEEE comparison: this statement runs only where the
  // device registered comparisons as exact (VulkanDeviceContext.cpp's
  // FloatEnvironment: DenormPreserve and SignedZeroInfNanPreserve for every
  // compute width, which VulkanPipelineCache declares as execution modes). A
  // device without them never reaches here: the central walk decides each
  // float CMP_* on bit patterns (KernelExprEmitter.h's emitPredicateOnBits
  // over exprConversionLane). The operands compare in the type they arrive in:
  // a binary64 operand compares in binary64 under any compute type, never
  // narrowed to it (the typed plan reads a pair a computeType scope produced
  // in that scope's type even in an unscoped comparison). A narrower operand
  // widens exactly into the compared type: a REDUCE / NORM fold combine may
  // present a just-loaded narrower CHUNK value next to the compute-typed
  // identity.
  const auto holdsDouble = [](mlir::Value v) {
    auto type = llvm::dyn_cast<mlir::FloatType>(v.getType());
    return type && type.isF64();
  };
  const mlir::FloatType comparedType =
      holdsDouble(*args.a) || holdsDouble(*args.b) ? lane.b.getF64Type() : lane.ieee().ft();
  const auto widen = [&](mlir::Value v) -> mlir::Value {
    auto type = llvm::dyn_cast<mlir::FloatType>(v.getType());
    return (type && type != comparedType) ? convertFloat(lane.b, lane.loc, v, comparedType) : v;
  };
  const mlir::Value a = widen(*args.a);
  const mlir::Value u = widen(*args.b);
  MlirConversionLane conv{lane.b, lane.loc, comparedType};
  return conv.compare(args.node.op, a, u, kspecFloatDataType(a));
}

inline mlir::Value kexprLogical(SpirvExprLane& lane, const SpirvExprArgs& args) {
  switch (args.node.op) {
    case ExprOp::NOT:
      return notBool(lane.b, lane.loc, *args.a);
    case ExprOp::AND:
      return lane.b.create<mlir::arith::AndIOp>(lane.loc, *args.a, *args.b);
    case ExprOp::OR:
      return lane.b.create<mlir::arith::OrIOp>(lane.loc, *args.a, *args.b);
    default:
      llvm_unreachable("KernelExpr op is not a Vulkan logical op");
  }
}

inline mlir::Value kexprSelect(SpirvExprLane& lane, const SpirvExprArgs& args) {
  // ADR-0154: matchPositionProgram's map select(cond, sentinel, REDUCE_POSITION) (or the reverse
  // arm order) pairs the position carrier's own always-INT64 value beside its sentinel; both arms
  // already arrive at that same INT64 width (kexprConstant renders the sentinel's
  // positionCarrierConst-tagged node directly at INT64), so this statement needs no
  // width-mismatch special case of its own.
  mlir::Value b = *args.b;
  mlir::Value c = *args.c;
  // Integers have no -0/NaN bit pattern to preserve, so a plain arith.select
  // is exact for an integral body regardless of args.booleanResult (which
  // only distinguishes the float path's "the value happens to be i1" case
  // from one that needs selectIeeeBits's sign/NaN-preserving reconstruction).
  //
  // Audit (DSP diagnostics COMPILE category): MLIR declines an arith.select
  // whose two arms disagree on element type with a context-free "same type"
  // line; the audit prints both arms' exact types at full level. Reusable diagnostic, never a change to the emission.
  if (selectArmAuditTypesDiffer(args.a, &b, &c)) diagnoseSelectArmAudit(args.a, b, c);
  // A position select (matchPositionProgram's map, ExprStatementArgs::positionOperand) or an
  // integer-typed select under a float row (e.g. window_family::Walk::select over integer bounds)
  // picks between non-float arms: integers have no -0/NaN bit pattern to preserve, so plain select.
  if (lane.integral || args.booleanResult || args.positionOperand() || !llvm::isa<mlir::FloatType>(b.getType())) {
    return lane.b.create<mlir::arith::SelectOp>(lane.loc, *args.a, b, c);
  }
  return selectIeeeBits(lane.b, lane.loc, *args.a, b, c);
}

// FAST_EXP_APPROX (KernelExpr.h). At f32, GLSL.std.450's Exp2 (MathToSPIRV's
// lowering of mlir::math::Exp2Op) over x*log2(e): the nearest SPIR-V hardware
// primitive to __expf's ex2.approx.f32, NOT claimed bit-exact with it. At f64,
// the mlir::math::ExpOp marker VulkanF64MathExpansionPass (VulkanF64Math.cpp)
// rewrites into the exact double-double exp. Shared by Vulkan and Level Zero.
inline mlir::Value emitFastExpApprox(mlir::OpBuilder& b, mlir::Location l, mlir::Value x) {
  auto floatType = mlir::cast<mlir::FloatType>(x.getType());
  if (floatType.isF64()) return b.create<mlir::math::ExpOp>(l, x);
  // kLog2EF64 (KernelExprMath.h) rounds correctly to f32 through floatConst's
  // getFloatAttr, bit-identical to nvcc's own log2(e) constant for __expf.
  mlir::Value log2e = floatConst(b, l, floatType, kLog2EF64);
  mlir::Value scaled = b.create<mlir::arith::MulFOp>(l, x, log2e);
  return b.create<mlir::math::Exp2Op>(l, scaled);
}

inline mlir::Value kexprUnary(SpirvExprLane& lane, const SpirvExprArgs& args) {
  mlir::OpBuilder& b = lane.b;
  const mlir::Location l = lane.loc;
  const mlir::Value x = *args.a;
  if (lane.integral) {
    // Only NEG/ABS/FLOOR/CEIL/RINT/TRUNC are in exprOpHasIntegralMeaning
    // among this table's ops still mapped to this statement -- ROUND is now
    // COMPOSE(ROUND) (VulkanLaneMetadata.h), reaching this switch's own
    // FLOOR/ABS cases through composeRoundHalfAway's graph instead of a
    // dedicated ROUND case here, including under INTEGRAL compute (the
    // composition is width-blind and reduces to x exactly: fraction 0,
    // ABS(MIN) wrapping back). KernelSpec::validate already rejects an
    // integral body that reaches any of the transcendental cases below, so
    // this switch never falls through to the default for those.
    switch (args.node.op) {
      case ExprOp::NEG: return kspecIntegerNeg(b, l, x);
      case ExprOp::ABS: return kspecIntegerAbs(b, l, x, lane.computeSigned);
      case ExprOp::FLOOR:
      case ExprOp::CEIL:
      case ExprOp::RINT:
      case ExprOp::TRUNC:
        return x;  // identity under INTEGRAL compute (KernelExpr.h's contract)
      default:
        llvm_unreachable("KernelExpr op has no integral meaning for this unary statement");
    }
  }
  switch (args.node.op) {
    case ExprOp::NEG: return b.create<mlir::arith::NegFOp>(l, x);
    case ExprOp::ABS: return b.create<mlir::math::AbsFOp>(l, x);
    // SQRT_SEED (KernelExpr.h): GLSL.std.450 Sqrt, whose precision Vulkan's
    // table inherits from 1 / InverseSqrt (observed: sqrt(5.0f) one ulp low).
    // SQRT itself is COMPOSE(SQRT) (VulkanLaneMetadata.h): KernelExprMath.cpp's
    // composeRoundedSqrt refines this seed to the correctly rounded root.
    case ExprOp::SQRT_SEED: return b.create<mlir::math::SqrtOp>(l, x);
    case ExprOp::EXP: return emitExpAccurate(b, l, x, lane.device.fp64 && lane.device.int64);
    case ExprOp::TANH: return emitTanhAccurate(b, l, x);
    case ExprOp::FAST_EXP_APPROX: return emitFastExpApprox(b, l, x);
    case ExprOp::LOG: return emitLogAccurate(b, l, x);
    case ExprOp::LOG10: return emitLogBaseAccurate(b, l, x, LogarithmBase::TEN);
    case ExprOp::LOG2: return emitLogBaseAccurate(b, l, x, LogarithmBase::TWO);
    case ExprOp::LOG1P: return emitLog1pIeee(b, l, x);
    case ExprOp::SIN: return emitSin(b, l, x, lane.device.fp64 && lane.device.int64);
    case ExprOp::COS: return emitCos(b, l, x, lane.device.fp64 && lane.device.int64);
    case ExprOp::TAN: return emitTan(b, l, x);
    case ExprOp::ATAN: return emitAtan(b, l, x);
    case ExprOp::ERF: return emitErf(b, l, x);
    case ExprOp::FLOOR: return b.create<mlir::math::FloorOp>(l, x);
    case ExprOp::CEIL: return b.create<mlir::math::CeilOp>(l, x);
    case ExprOp::RINT: return b.create<mlir::math::RoundEvenOp>(l, x);
    case ExprOp::TRUNC: return b.create<mlir::math::TruncOp>(l, x);
    default:
      llvm_unreachable("KernelExpr op is not a Vulkan unary statement");
  }
}

inline mlir::Value kexprArithmetic(SpirvExprLane& lane, const SpirvExprArgs& args) {
  mlir::OpBuilder& b = lane.b;
  const mlir::Value x = *args.a;
  const mlir::Value y = *args.b;
  if (lane.integral) {
    // MUL/DIV only -- ADD/SUB route through kexprSum below
    // (FmaSumContraction.h: the fma-contraction lookahead applies there
    // whether or not the body ends up integral). Only MUL/DIV/ADD/SUB are
    // in exprOpHasIntegralMeaning
    // among this table's ops (POW/FMOD/ATAN2 are not -- an integer FMOD is
    // composed from FLOOR/DIV/MUL/SUB at the KernelSpec-body level instead
    // of being a dedicated integral token); KernelSpec::validate already
    // rejects a body that reaches the other cases, so this never falls
    // through.
    switch (args.node.op) {
      case ExprOp::MUL: return b.create<mlir::arith::MulIOp>(lane.loc, x, y);
      case ExprOp::DIV: return kspecIntegerDiv(b, lane.loc, x, y, lane.computeSigned);
      default:
        llvm_unreachable("KernelExpr op has no integral meaning for this arithmetic statement");
    }
  }
  // Each body operation rounds separately: no driver contraction into an FMA.
  // (ADD/SUB routes through kexprSum, which emits the one explicit fma this
  // policy admits and NoContraction-tags everything else; see
  // FmaSumContraction.h.)
  const mlir::Location exact = spirvSeparatelyRoundedLoc(lane.loc);
  switch (args.node.op) {
    case ExprOp::MUL: return b.create<mlir::arith::MulFOp>(exact, x, y);
    case ExprOp::DIV: return emitRoundedDivide(b, lane.loc, x, y);
    case ExprOp::POW: return emitPow(b, lane.loc, x, y, lane.device.fp64 && lane.device.int64);
    default:
      llvm_unreachable("KernelExpr op is not a Vulkan arithmetic statement");
  }
}

// FMOD: mapped separately from kexprArithmetic above, not
// folded into its switch, since it goes through emitFmodExact (IeeeOps
// doc comment far above) instead of arith.RemFOp -- the one shared
// implementation every FMOD/MOD/REVERSE_MOD call site in this file uses.
inline mlir::Value kexprFmodExact(SpirvExprLane& lane, const SpirvExprArgs& args) {
  return emitFmodExact(lane.b, lane.loc, *args.a, *args.b);
}

// ADD/SUB with fma contraction: the pairing is the one
// kernelspec::spirvFmaPolicy (FmaSumContraction.h, included above) decided
// on, emitted as mlir::math::FmaOp (VulkanPipelineCache's NoContraction-
// decoration walk treats spirv::GLFmaOp, FmaOp's SPIR-V lowering, as exempt).
inline mlir::Value kexprSum(SpirvExprLane& lane, const SpirvExprArgs& args) {
  mlir::OpBuilder& b = lane.b;
  const mlir::Value x = *args.a;
  const mlir::Value y = *args.b;
  const bool difference = args.node.op == ExprOp::SUB;
  if (lane.integral)
    return difference ? mlir::Value(b.create<mlir::arith::SubIOp>(lane.loc, x, y))
                       : mlir::Value(b.create<mlir::arith::AddIOp>(lane.loc, x, y));

  const mlir::Location exact = spirvSeparatelyRoundedLoc(lane.loc);
  if (args.node.noContraction) {
    return difference ? mlir::Value(b.create<mlir::arith::SubFOp>(exact, x, y))
                       : mlir::Value(b.create<mlir::arith::AddFOp>(exact, x, y));
  }
  const FmaSumWalkPolicy policy = spirvFmaPolicy(lane.computeFloatBits, lane.storageFloatBits, lane.graph);
  const FmaPairing pairing = decideFmaPairing(*lane.graph, args.node, policy);
  if (!pairing.fma) {
    return difference ? mlir::Value(b.create<mlir::arith::SubFOp>(exact, x, y))
                       : mlir::Value(b.create<mlir::arith::AddFOp>(exact, x, y));
  }

  // The product's factors are the walk's ancestor values, never passed through this node's
  // scope: bring each to the scoped compute type the node policy gives the MUL's own operands
  // (Triton's kexprSum casts them the same way), so a computeType-scoped sum fuses in one type.
  const auto scoped = [&](mlir::Value v) -> mlir::Value {
    return v.getType() == lane.compute ? v : convertFloat(b, lane.loc, v, lane.compute);
  };
  mlir::Value mulA = scoped(args.values[static_cast<size_t>(pairing.multiplicand)]);
  const mlir::Value mulB = scoped(args.values[static_cast<size_t>(pairing.multiplier)]);
  if (pairing.negateMultiplicand) mulA = b.create<mlir::arith::NegFOp>(exact, mulA);
  mlir::Value addend = pairing.productIsLeft ? y : x;
  if (pairing.negateAddend) addend = b.create<mlir::arith::NegFOp>(exact, addend);
  return b.create<mlir::math::FmaOp>(exact, mulA, mulB, addend);
}

// ExprOp::FMA: an explicit single-rounding a*b+c node (contractFmaSumGraph's
// SERIAL_FMA K-step), built directly as mlir::math::FmaOp -- the identical
// op kexprSum's own ADD(MUL)-pattern contraction above already emits, so
// VulkanPipelineCache's NoContraction-decoration walk (which already treats
// spirv::GLFmaOp, FmaOp's SPIR-V lowering via GLSL.std.450 Fma, as the
// exempt/intended fused primitive for CONTRACT_ONE_PRODUCT) needs no change
// to recognize this node too. Never routed through spirvFmaPolicy/
// decideFmaPairing: there is no ADD(MUL) pattern to find here, only this
// lane's own always-fused primitive for an explicit node, so this reaches
// FmaOp unconditionally regardless of NativeFmaPolicy. FmaOp has no integer
// or i1 form, and an integral walk never reaches it: ExprOp::FMA's integral
// composition (exprIntegralComposition, KernelExprMath.cpp) expands the node
// into its MUL and ADD before any statement runs (ExprLaneTable::composedBody).
inline mlir::Value kexprFma(SpirvExprLane& lane, const SpirvExprArgs& args) {
  mlir::OpBuilder& b = lane.b;
  const mlir::Location exact = spirvSeparatelyRoundedLoc(lane.loc);
  return b.create<mlir::math::FmaOp>(exact, *args.a, *args.b, *args.c);
}

// ADR-0141 M1 integral compute. BIT_AND/BIT_OR/BIT_XOR/BIT_NOT are
// exprOpIsIntegralOnly -- KernelSpec::validate admits them only into an
// INTEGRAL body, so this table entry is only ever reached with lane.integral
// set; there is no float fallback to write.
inline mlir::Value kexprBitwise(SpirvExprLane& lane, const SpirvExprArgs& args) {
  switch (args.node.op) {
    case ExprOp::BIT_AND: return lane.b.create<mlir::arith::AndIOp>(lane.loc, *args.a, *args.b);
    case ExprOp::BIT_OR: return lane.b.create<mlir::arith::OrIOp>(lane.loc, *args.a, *args.b);
    case ExprOp::BIT_XOR: return lane.b.create<mlir::arith::XOrIOp>(lane.loc, *args.a, *args.b);
    case ExprOp::BIT_NOT: {
      mlir::Value allOnes = kspecIntegerConstant(lane.b, lane.loc, args.a->getType(), -1);
      return lane.b.create<mlir::arith::XOrIOp>(lane.loc, *args.a, allOnes);
    }
    default:
      llvm_unreachable("KernelExpr op is not a Vulkan bitwise statement");
  }
}

// Also exprOpIsIntegralOnly; same reasoning as kexprBitwise above. The value and its count are read in the one
// integer type the typed plan states for the shift (ExprStatementArgs::operandTypeOf; emitVulkanNodePolicy
// converted an operand that holds another), so the signedness of the right shift -- arithmetic or logical -- is
// that type's.
inline mlir::Value kexprShift(SpirvExprLane& lane, const SpirvExprArgs& args) {
  const IntegralHolding holding = integralHoldingOf(args.operandTypeOf(0), false);
  if (!holding.valid())
    THROW_EXCEPTION((std::string("SpirvExprLane: ") + exprOpName(args.node.op) + " reads its operand as " +
                     DataTypeUtils::asString(args.operandTypeOf(0)) + ", which is not an integer")
                        .c_str());
  return kspecIntegerShift(lane.b, lane.loc, *args.a, *args.b, holding.isSigned, args.node.op == ExprOp::SHL);
}

// ExprOp::MUL_HI: high half of the unsigned widening product, regardless of
// T's own signedness (KernelExpr.h's documented contract). SPIR-V's
// OpUMulExtended, via MLIR's arith.mului_extended, computes the exact
// low/high halves of the full 2*bits(T)-bit unsigned product in one native
// op -- an exact map, not an emulation, and the reason Vulkan (unlike
// MLX/OpenVINO) does not need KernelExprMath.cpp's composeMulHi fallback.
inline mlir::Value kexprMulHi(SpirvExprLane& lane, const SpirvExprArgs& args) {
  auto extended = lane.b.create<mlir::arith::MulUIExtendedOp>(lane.loc, *args.a, *args.b);
  return extended.getHigh();
}

// ExprOp::POSITION_WORD: word node.index (0 low, 1 high) of the MAP position
// (lane.index, section 5 (j)), in the integral compute width: the shared
// Philox counter split (KernelExprMlirEmitter.h's kspecPositionWord; ADR-0141
// RNG contract, ADR-0126). A device with shaderInt64 splits the 64-bit
// counter. A device without it takes the 32-bit word pair: its `index` lowers
// to i32 and VulkanPipelineCache refuses any module whose addressing exceeds
// 32-bit indices on it (vulkanModuleNeeds64BitIndex), so every position it
// runs fits 32 bits -- word 0 is the position itself and word 1 is exactly 0,
// with no 64-bit operation emitted. ExprGraph::validate() rejects any other
// node.index.
inline mlir::Value kexprPositionWord(SpirvExprLane& lane, const SpirvExprArgs& args) {
  const bool counter64 = lane.device.unrestricted() || lane.device.int64;
  return kspecPositionWord(lane.b, lane.loc, lane.index, args.node.index, lane.computeInt,
                                       counter64 ? 64 : kPositionWordBits);
}

// ExprOp::OUTPUT_COORD: the destination element's own coordinate along output axis `args.node.index`,
// folded from `lane.index` (the same MAP position POSITION_WORD reads) under `lane.outputShape`
// (KernelExprMlirEmitter.h's kspecReadAxisCoordinate; ADR-0134) -- Vulkan reuses the identical MLIR
// arithmetic CPU-MLIR's kexprOutputCoord does, the same way this lane already reuses
// kspecReadPosition/kspecReadShiftedPosition for READ/INPUT_SHIFTED. Converted to the row's compute
// type: UIToFP under float compute, a plain IndexCast under an integral row.
// The integer a count leaf (OUTPUT_COORD, OUTPUT_EXTENT) leaves in under an integral row: the integer the typed plan
// holds the node in (args.held; INT64 for a position, typeExprWalk's position pass), so the count is never cast into a
// narrower integer compute first (an INT8 row's coordinate 300 is 300, as native's INT64 is); else computeInt. A device
// without shaderInt64 runs the i64 through its INT64_WORD_PAIR legalization (VulkanLaneMetadata.h's REQUIRE(POSITIONS,
// INT64) note), as REDUCE_POSITION's i64 registers already do.
inline mlir::Type spirvCountLeafInt(SpirvExprLane& lane, const SpirvExprArgs& args) {
  if (args.held != DataType::UNKNOWN && elementTypeInfo(args.held).isInteger())
    return lane.b.getIntegerType(elementTypeInfo(args.held).valueBits);
  return lane.computeInt;
}

inline mlir::Value kexprOutputCoord(SpirvExprLane& lane, const SpirvExprArgs& args) {
  if (lane.outputShape.empty())
    THROW_EXCEPTION("SpirvExprLane: OUTPUT_COORD reached before beginKernel bound an output shape");
  mlir::Value coord = kernelspec::kspecReadAxisCoordinate(lane.b, lane.loc, lane.index, lane.outputShape,
                                                          static_cast<int>(args.node.index));
  if (lane.compute) {
    mlir::Value asInt = lane.b.create<mlir::arith::IndexCastOp>(lane.loc, lane.b.getI64Type(), coord);
    return lane.b.create<mlir::arith::UIToFPOp>(lane.loc, lane.compute, asInt);
  }
  return lane.b.create<mlir::arith::IndexCastOp>(lane.loc, spirvCountLeafInt(lane, args), coord);
}

// ExprOp::OUTPUT_EXTENT: the extent of output axis `args.node.index` under the same `lane.outputShape`
// kexprOutputCoord unravels `lane.index` against (KernelExprMlirEmitter.h's kspecOutputAxisExtent, which
// resolves a negative index from the end through exprOutputCoordAxis -- the one resolver every lane shares).
// The shape is frozen when the kernel is built, so the value is one `index` constant, converted to the row's
// compute type exactly as kexprOutputCoord converts a coordinate (UIToFP under float compute, a plain
// IndexCast under an integral row). Vulkan and Level Zero share this statement.
inline mlir::Value kexprOutputExtent(SpirvExprLane& lane, const SpirvExprArgs& args) {
  if (lane.outputShape.empty())
    THROW_EXCEPTION("SpirvExprLane: OUTPUT_EXTENT reached before beginKernel bound an output shape");
  mlir::Value extent = lane.b.create<mlir::arith::ConstantIndexOp>(
      lane.loc, kernelspec::kspecOutputAxisExtent(lane.outputShape, static_cast<int>(args.node.index)));
  if (lane.compute) {
    mlir::Value asInt = lane.b.create<mlir::arith::IndexCastOp>(lane.loc, lane.b.getI64Type(), extent);
    return lane.b.create<mlir::arith::UIToFPOp>(lane.loc, lane.compute, asInt);
  }
  return lane.b.create<mlir::arith::IndexCastOp>(lane.loc, spirvCountLeafInt(lane, args), extent);
}

// ExprOp::SCALAR_INTEGRAL: runtime integral scalar `args.node.index` of the call (KernelExpr.h), read from the open
// kernel's SHAPE_TABLE argument words (ADR-0194, ruling 4551550c: read once in SpirvSimtLane::beginKernel via
// readKernelShapeTable into gatherShapeTable->arguments; R2: memberArguments[activeRangeMember()]). Cast via signed
// arith.index_cast into exact INT64 (args.held) under every walk; consumers convert it via emitVulkanNodePolicy.
// Shared by Vulkan SHADER and Level Zero KERNEL flavors.
inline mlir::Value kexprScalarIntegral(SpirvExprLane& lane, const SpirvExprArgs& args) {
  if (lane.gatherShapeTable == nullptr)
    THROW_EXCEPTION("SpirvExprLane: SCALAR_INTEGRAL reached before beginKernel bound the kernel's SHAPE_TABLE");
  const int member = activeRangeMember();
  const auto& spans = lane.gatherShapeTable->memberArguments;
  if (member < 0 || static_cast<size_t>(member) >= spans.size() || args.node.index < 0)
    THROW_EXCEPTION("SpirvExprLane: SCALAR_INTEGRAL names a slot the open kernel's SHAPE_TABLE does not carry");
  const auto& span = spans[static_cast<size_t>(member)];
  const size_t word = integralScalarArgumentWord(span, args.node.index);
  if (word >= span.end || word >= lane.gatherShapeTable->arguments.size())
    THROW_EXCEPTION("SpirvExprLane: SCALAR_INTEGRAL names a slot the open kernel's SHAPE_TABLE does not carry");
  const mlir::Type target = args.held != DataType::UNKNOWN && elementTypeInfo(args.held).isInteger()
                                ? lane.b.getIntegerType(elementTypeInfo(args.held).valueBits)
                                : lane.b.getI64Type();
  return lane.b.create<mlir::arith::IndexCastOp>(lane.loc, target, lane.gatherShapeTable->arguments[word]);
}

// ExprOp::INPUT_GATHER: reads input `args.gatherInput` at the coordinates `args.gatherCoords` already
// gives (one already-emitted value per axis of that input, in that input's own real axis order --
// ExprGraph::gatherInfo's contract). Delegates to this lane's own loadTensor (above), which SpirvSimtLane
// ::beginKernel gave the memref/operand metadata for every input (gatherMemrefs/gatherOperands) -- the
// identical stridedElementOffset + memref::LoadOp SpirvSimtLane's own (outer, tensor-level) loadTensor
// uses. Each coordinate is an ordinary child of the row's graph, so it arrives in the row's compute type
// (OUTPUT_COORD is UIToFP under float compute); stridedElementOffset's arithmetic is index-typed, so a
// floating coordinate converts to the position integer first (the truncation Triton's kexprInputGather
// and NVRTC's C conversion give, at kexprPositionWord's counter width), then every integer to index.
// Returns the element in its stored type: the walk converts it (KernelExprEmitter.h's ExprGatherSources).
inline mlir::Value kexprInputGather(SpirvExprLane& lane, const SpirvExprArgs& args) {
  if (args.gatherCoords == nullptr)
    THROW_EXCEPTION("SpirvExprLane: INPUT_GATHER reached with no gather coordinates bound");
  const bool counter64 = lane.device.unrestricted() || lane.device.int64;
  std::vector<mlir::Value> coords;
  coords.reserve(args.gatherCoords->size());
  for (mlir::Value coord : *args.gatherCoords) {
    if (mlir::isa<mlir::FloatType>(coord.getType()))
      coord = lane.b.create<mlir::arith::FPToSIOp>(lane.loc, lane.b.getIntegerType(counter64 ? 64 : kPositionWordBits), coord);
    if (!coord.getType().isIndex())
      coord = lane.b.create<mlir::arith::IndexCastOp>(lane.loc, lane.b.getIndexType(), coord);
    coords.push_back(coord);
  }
  return lane.loadTensor(args.gatherInput, coords);
}

// ExprOp::STORAGE_ROUND (KernelExpr.h: round to the op's storage dtype, then
// return to compute dtype): the shared composeStorageRoundFrom over this
// lane's conversions. The operand is rounded from the float type it holds -- a
// computeType scope can make it wider than the node's compute type -- once into
// the lane's storage, and the rounded value returns in lane.compute, the type
// the typed plan holds the node in (ADR-0161; typeExprWalk's STORAGE_ROUND
// rule): the walk's compute type, or the node's own scope. A lane with no float
// compute type holds the node in its operand's type, as the plan does when the
// compute type is no float.
inline mlir::Value kexprStorageRound(SpirvExprLane& lane, const SpirvExprArgs& args) {
  const DataType storageDt = lane.storage ? kspecFloatDataType(lane.storage) : lane.boundStorage;
  if (lane.integral || storageDt == DataType::UNKNOWN || !elementTypeInfo(storageDt).isFloat()) return *args.a;
  auto held = llvm::cast<mlir::FloatType>(args.a->getType());
  VulkanNarrowConversionLane conv(lane.b, lane.loc, held, args.a->getType());
  const DataType compute = lane.compute ? kspecFloatDataType(lane.compute) : kspecFloatDataType(held);
  return composeStorageRoundFrom(conv, *args.a, kspecFloatDataType(held), storageDt, compute);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SPIRVEXPRLANE_H
