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

#ifndef LIBND4J_KERNELSPEC_KERNELEXPRMLIREMITTER_H
#define LIBND4J_KERNELSPEC_KERNELEXPRMLIREMITTER_H

// Shared MLIR interpreter for KernelExpr graphs (ADR-0116). One emission
// walk serves every MLIR-value-based backend; precision-sensitive primitives
// (exp/log/div/pow/...) and constant materialization go through a per-backend
// policy so Triton can substitute its __nv_* libdevice emitters and Vulkan its
// linalg-body constants while CPU uses the stock math dialect.
//
// This header requires MLIR headers on the include path. Include it only from
// translation units already compiled against MLIR (HAVE_MLIR builds, or a
// Triton build's vendored MLIR). It is intentionally header-only so it adds no
// unconditioned translation unit to non-MLIR builds.
//
// Type contract (mirrors the existing category emitters): all `inputs` share
// one float compute type (scalar or statically-shaped tensor); the caller
// performs promotion beforehand. Comparisons produce i1(-shaped) values.
// SCALAR_PARAM / CONST_F are materialized as splat constants of
// `typeExemplar`'s type — baked, matching today's Triton/Vulkan behavior.

#include <graph/kernelspec/ConversionCompositionsMlir.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/LayoutIndexTemplates.h>
#include <graph/kernelspec/PositionWordComposition.h>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#if __has_include("mlir/Dialect/Math/IR/Math.h")
#include "mlir/Dialect/Math/IR/Math.h"
#define SD_KSPEC_HAS_MATH 1
#endif

#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

// Per-backend emission hooks. Everything not covered here (add/sub/mul/
// neg/compares/select/logic) is emitted directly as arith ops. MIN/MAX are
// composeMinTernary/composeMaxTernary (KernelExprMath.cpp), so a graph
// reaching this interpreter carries their compare/select, never the nodes.
struct MlirEmitPolicy {
  using UnaryFn = std::function<mlir::Value(mlir::OpBuilder&, mlir::Location, mlir::Value)>;
  using BinaryFn = std::function<mlir::Value(mlir::OpBuilder&, mlir::Location, mlir::Value, mlir::Value)>;
  using SplatFn = std::function<mlir::Value(mlir::OpBuilder&, mlir::Location, mlir::Value /*typeExemplar*/, double)>;

  UnaryFn expFn, logFn, sqrtFn, tanhFn, sinFn, cosFn, erfFn, absFn, floorFn, ceilFn, roundFn;
  // EXPM1 / LOG1P must be accurate near 0. Never wire them to math.expm1 /
  // math.log1p on a pipeline that runs MathToLLVM or MathToSPIRV: both
  // rewrite them to exp(x) - 1 / log(1 + x), the cancellation they exist to
  // avoid. Use a libm/libdevice call or the default policy's Kahan forms.
  UnaryFn expm1Fn, log1pFn;
  BinaryFn divFn, powFn;
  SplatFn splatFn;
  // Must be supplied explicitly by the caller, after resolving storage dtype.
  // A missing hook is an error, never an identity conversion.
  UnaryFn storageRoundFn;
  // I2 compatibility additions; retain the existing field order. This dormant
  // interpreter is not the backend-translator architecture from ADR-0137 §1.6.
  UnaryFn erfcFn, rintFn, asinFn, acosFn, atanFn, sinhFn, coshFn;
  UnaryFn asinhFn, acoshFn, atanhFn, truncFn;
  BinaryFn atan2Fn, fmodFn;
  // ADR-0141 M1 additions.
  UnaryFn tanFn;
};

// emitKernelExpr makes one bottom-up pass over a FIXED node array and has no
// hook at all for MIN/MAX (this struct's own doc comment above: a graph
// reaching the interpreter must already carry composeMinTernary/
// composeMaxTernary's compare/select, never the bare node) -- so a caller
// whose graph might still hold either, or an EXP/EXPM1 token with its own
// expFn/expm1Fn hook left null (a caller with a true native primitive wires
// it and skips this), must pre-expand them first, through the exact same
// shared exprComposition every other EXP/EXPM1/MIN-composing lane
// instantiates (never a backend-local reimplementation of that math).
// Centralizes what used to be an ad hoc composed-set at each call site
// (erfTail's EXP token and composeTanhScalar's MIN/EXPM1 tokens --
// KernelExprMath.cpp, ADR-0141's single-source fix -- are the current
// producers) so a future one cannot silently drift out of sync with which
// hooks `policy` actually wires.
inline ExprGraph preExpandForMlirPolicy(const ExprGraph& graph, const MlirEmitPolicy& policy, int width) {
  std::vector<uint8_t> composed(static_cast<size_t>(kExprOpCount), 0);
  composed[static_cast<size_t>(ExprOp::MIN)] = 1;
  composed[static_cast<size_t>(ExprOp::MAX)] = 1;
  if (!policy.expFn) composed[static_cast<size_t>(ExprOp::EXP)] = 1;
  if (!policy.expm1Fn) composed[static_cast<size_t>(ExprOp::EXPM1)] = 1;
  return composeExprGraphToFixpoint(graph, composed, width, false);
}

// Splat/scalar float constant of the exemplar's type. Shaped exemplars must be
// statically shaped (true for Triton block tensors and Vulkan loop bodies).
inline mlir::Value kspecSplatConstant(mlir::OpBuilder& builder, mlir::Location loc,
                                      mlir::Value typeExemplar, double value) {
  auto type = typeExemplar.getType();
  if (auto shaped = mlir::dyn_cast<mlir::ShapedType>(type)) {
    auto floatType = mlir::dyn_cast<mlir::FloatType>(shaped.getElementType());
    if (!floatType) {
      THROW_EXCEPTION("kernelspec: splat constant requires a float element type");
      return {};
    }
    auto elem = builder.getFloatAttr(floatType, value);
    auto dense = mlir::DenseElementsAttr::get(shaped, llvm::ArrayRef<mlir::Attribute>{elem});
    return builder.create<mlir::arith::ConstantOp>(loc, dense);
  }
  auto floatType = mlir::dyn_cast<mlir::FloatType>(type);
  if (!floatType) {
    THROW_EXCEPTION("kernelspec: splat constant requires a float type");
    return {};
  }
  return builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(floatType, value));
}

// i1(-shaped) constant with the same shape as `boolExemplar` (an existing
// comparison result). Used for NOT via xor-with-true.
inline mlir::Value kspecBoolConstantLike(mlir::OpBuilder& builder, mlir::Location loc,
                                         mlir::Value boolExemplar, bool value) {
  auto type = boolExemplar.getType();
  if (auto shaped = mlir::dyn_cast<mlir::ShapedType>(type)) {
    auto elem = builder.getBoolAttr(value);
    auto dense = mlir::DenseElementsAttr::get(shaped, llvm::ArrayRef<mlir::Attribute>{elem});
    return builder.create<mlir::arith::ConstantOp>(loc, dense);
  }
  return builder.create<mlir::arith::ConstantOp>(loc, builder.getIntegerAttr(type, value ? 1 : 0));
}

// ---------------------------------------------------------------------------
// ADR-0141 M1 integral compute. Every value under KernelComputeType::INTEGRAL
// is one scalar (or statically-shaped tensor, same convention as the splat
// helpers above) integer type -- the op's declared storage type, which is
// also its compute type (KernelExpr.h's documented contract: under INTEGRAL
// compute, INPUT values stay in the shared integer storage type and every
// value in the body is that type). These free functions hold the few
// integer operations whose native C/C++ semantics are not simply "the
// matching arith op": NEG/ABS wrap on two's complement, DIV is C's
// truncating quotient with the two points C leaves undefined (x / 0,
// MIN / -1) defined to 0 and MIN, and SHL/SHR clamp an out-of-range count to
// the token's own definition (0, or the sign fill for a signed right shift)
// instead of hitting arith's poison on a shift of bits(T) or more. Every
// other integral op (ADD/SUB/MUL -- wrap by definition under arith's default
// no-overflow-flag semantics --, comparisons, MIN/MAX, SELECT, the plain
// bitwise ops) is one arith op and callers emit it directly; a wrapper is
// not worth it for those.
//
// Mirrors MlxKernelExprLane.cpp's kexprDivide/kexprShift (the lane ADR-0141
// M1 shipped first, compared element-for-element with the native ops) --
// same guards, re-expressed as arith ops instead of MLX array ops. `select`
// does not short-circuit the branch it discards, so every guard below
// replaces the operand BEFORE the otherwise-undefined op executes, never
// after.

inline mlir::Value kspecIntegerConstant(mlir::OpBuilder& builder, mlir::Location loc, mlir::Type type,
                                        int64_t value) {
  if (auto shaped = mlir::dyn_cast<mlir::ShapedType>(type)) {
    auto intType = mlir::dyn_cast<mlir::IntegerType>(shaped.getElementType());
    if (!intType) {
      THROW_EXCEPTION("kernelspec: integer constant requires an integer element type");
      return {};
    }
    auto elem = builder.getIntegerAttr(intType, value);
    auto dense = mlir::DenseElementsAttr::get(shaped, llvm::ArrayRef<mlir::Attribute>{elem});
    return builder.create<mlir::arith::ConstantOp>(loc, dense);
  }
  auto intType = mlir::dyn_cast<mlir::IntegerType>(type);
  if (!intType) {
    THROW_EXCEPTION("kernelspec: integer constant requires an integer type");
    return {};
  }
  return builder.create<mlir::arith::ConstantOp>(loc, builder.getIntegerAttr(intType, value));
}

// 0 - x. Two's complement negation of MIN wraps to MIN, matching native.
inline mlir::Value kspecIntegerNeg(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value x) {
  return builder.create<mlir::arith::SubIOp>(loc, kspecIntegerConstant(builder, loc, x.getType(), 0), x);
}

// The ONE definition of each INTEGRAL rule below is ConversionCompositions.h's
// compose* template (ADR-0154); these are its arith-dialect instantiations
// over MlirConversionLane, kept as the entry points the MLIR lanes (CPU-MLIR,
// Triton, Vulkan) already call. The DataType the composition needs is the
// value's own integer width with the lane's compute signedness.
inline DataType kspecIntegralDataType(mlir::Value value, bool isSigned) {
  auto shaped = mlir::dyn_cast<mlir::ShapedType>(value.getType());
  auto intType = mlir::dyn_cast<mlir::IntegerType>(shaped ? shaped.getElementType() : value.getType());
  // An i1 is BOOL held as its truth value (integralHoldingOf, oneBitTruth).
  const DataType type = !intType                ? DataType::UNKNOWN
                        : intType.getWidth() == 1 ? DataType::BOOL
                                                  : integerDataType(static_cast<int>(intType.getWidth()), isSigned);
  if (type == DataType::UNKNOWN) THROW_EXCEPTION("kernelspec: an INTEGRAL rule needs an integer value");
  return type;
}

// ExprStatementArgs::rawTruthinessOf reports a raw-truthiness operand's
// DataType as the predicate's own NDArray dtype (KernelExprMapInput::storage),
// not necessarily the width the mlir::Value it arrived in actually holds. A
// declared predicate is read unwidened (KernelSpec.cpp's validateSignature /
// selectionSignature's predicateInputs), so a BOOL predicate keeps BOOL's one
// storage byte on the wire (i8); ConversionCompositions.h's composeTruth must
// receive that byte's own integer DataType (UINT8), never BOOL's 1-bit
// canonical type, or its `isBool()` branch hands the i8 tensor straight back
// into an arith.select / arith.cmpi expecting i1 ('arith.select' op operand
// #0 must be bool-like' / 'arith.cmpi' op requires all operands to have the
// same type). A value already computed in BOOL's 1-bit truth representation
// (kspecIntegralDataType's own i1 case, e.g. a prior TRUTH/comparison result)
// is unaffected -- its mlir::Value is already i1, so this returns BOOL
// unchanged and composeTruth's identity fast path is correct. Every other raw
// type (UINT8, INT32, ...) is already its own storage width and passes
// through unchanged. Shared by every MLIR lane's ExprOp::TRUTH statement
// (CPU-MLIR's kexprTruth, Triton's kexprTruth, Vulkan's kexprTruth) so this
// disambiguation is expressed once instead of re-derived identically three
// times (ADR-0154).
inline DataType kspecRawTruthDataType(mlir::Value value, DataType declared) {
  if (declared != DataType::BOOL) return declared;
  auto shaped = mlir::dyn_cast<mlir::ShapedType>(value.getType());
  auto intType = mlir::dyn_cast<mlir::IntegerType>(shaped ? shaped.getElementType() : value.getType());
  if (intType && intType.getWidth() == 1) return DataType::BOOL;
  if (!intType) THROW_EXCEPTION("kernelspec: a raw BOOL predicate needs an integer value");
  return integerDataType(static_cast<int>(intType.getWidth()), false);
}

// The DataType an operand's own mlir representation holds (a scalar or a
// shaped value's element type), for a central composition (composeTruth) that
// needs the exact type rather than the lane's declared compute state:
// `declared` when the caller already knows it (kspecRawTruthDataType's
// answer for a declared predicate), otherwise BOOL for an i1, the value's own
// integer width with `isSigned`, or kspecFloatDataType for a float. Never the
// compute type by assumption: an unmarked comparison result arrives as i1 and
// a 16-bit float as its own width, and composeTruth bitcasts by the type it is
// given (a FLOAT32 claim over an i1 is the size-1 -> size-32 tt.bitcast).
// Shared by every MLIR lane's ExprOp::TRUTH statement (CPU-MLIR, Triton,
// Vulkan).
inline DataType kspecOperandDataType(mlir::Value value, DataType declared, bool isSigned) {
  if (declared != DataType::UNKNOWN) return declared;
  const mlir::Type element = mlir::getElementTypeOrSelf(value.getType());
  if (element.isInteger(1)) return DataType::BOOL;
  if (mlir::isa<mlir::FloatType>(element)) return kspecFloatDataType(element);
  auto intType = mlir::dyn_cast<mlir::IntegerType>(element);
  if (!intType) THROW_EXCEPTION("kernelspec: an operand needs a BOOL, integer or float value");
  return integerDataType(static_cast<int>(intType.getWidth()), isSigned);
}

// composeIntegerAbs: unsigned abs is the identity; signed abs of MIN wraps to
// MIN (two's complement has no positive counterpart for MIN).
inline mlir::Value kspecIntegerAbs(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value x, bool isSigned) {
  MlirConversionLane lane{builder, loc, x.getType()};
  return composeIntegerAbs(lane, x, kspecIntegralDataType(x, isSigned));
}

// composeIntegerQuotient: C's truncating quotient with x / 0 = 0 and, for
// signed T, MIN / -1 = MIN; both undefined points divide by 1 instead.
inline mlir::Value kspecIntegerDiv(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value a, mlir::Value b,
                                   bool isSigned) {
  MlirConversionLane lane{builder, loc, b.getType()};
  return composeIntegerQuotient(lane, a, b, kspecIntegralDataType(b, isSigned));
}

// composeIntegerShift: the count read as an unsigned value of the operand's
// width; a count of bits(T) or more gives 0 (SHL, unsigned SHR) or the sign
// fill (signed SHR). `a` and `n` share the one INTEGRAL compute type.
inline mlir::Value kspecIntegerShift(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value a, mlir::Value n,
                                     bool isSigned, bool left) {
  MlirConversionLane lane{builder, loc, a.getType()};
  return composeIntegerShift(lane, a, n, kspecIntegralDataType(a, isSigned), left);
}

// CMP_LT/LE/GT/GE/EQ/NE for an INTEGRAL body: exact, no NaN/ordering
// handling (integers have neither), signed or unsigned per the storage
// type.
inline mlir::Value kspecIntegerCompare(mlir::OpBuilder& builder, mlir::Location loc, ExprOp op, mlir::Value a,
                                       mlir::Value b, bool isSigned) {
  using P = mlir::arith::CmpIPredicate;
  P predicate;
  switch (op) {
    case ExprOp::CMP_LT: predicate = isSigned ? P::slt : P::ult; break;
    case ExprOp::CMP_LE: predicate = isSigned ? P::sle : P::ule; break;
    case ExprOp::CMP_GT: predicate = isSigned ? P::sgt : P::ugt; break;
    case ExprOp::CMP_GE: predicate = isSigned ? P::sge : P::uge; break;
    case ExprOp::CMP_EQ: predicate = P::eq; break;
    case ExprOp::CMP_NE: predicate = P::ne; break;
    default: THROW_EXCEPTION("kernelspec: op is not an integer comparison"); return {};
  }
  return builder.create<mlir::arith::CmpIOp>(loc, predicate, a, b);
}

// ExprOp::POSITION_WORD for the MLIR lanes (CPU-MLIR, Triton, Vulkan):
// PositionWordComposition.h's composePositionWord over MlirConversionLane.
// `position` is the flat position as an `index` value or an integer (scalar
// or shaped) of any width, read unsigned; the word comes back zero-extended
// in `wordType`'s integer element, shaped like `position`. `positionBits` is
// the width the lane holds positions at: 64, or 32 for a target whose
// positions are proven to fit 32 bits (then no 64-bit operation is emitted).
inline mlir::Value kspecPositionWord(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value position, int word,
                                     mlir::Type wordType, int positionBits = 64) {
  const bool narrow = positionBits <= kPositionWordBits;
  const mlir::IntegerType heldElement = builder.getIntegerType(narrow ? 32 : 64);
  mlir::Value held = position;
  if (position.getType().isIndex()) {
    held = builder.create<mlir::arith::IndexCastUIOp>(loc, heldElement, position);
  } else {
    auto element = mlir::dyn_cast<mlir::IntegerType>(mlir::getElementTypeOrSelf(position.getType()));
    if (!element) {
      THROW_EXCEPTION("kspecPositionWord: the position is neither an index nor an integer");
      return {};
    }
    const mlir::Type heldType = kspecWithElementType(position.getType(), heldElement);
    if (element.getWidth() < heldElement.getWidth())
      held = builder.create<mlir::arith::ExtUIOp>(loc, heldType, position);
    else if (element.getWidth() > heldElement.getWidth())
      held = builder.create<mlir::arith::TruncIOp>(loc, heldType, position);
  }
  auto wordElement = mlir::dyn_cast<mlir::IntegerType>(mlir::getElementTypeOrSelf(wordType));
  if (!wordElement) {
    THROW_EXCEPTION("kspecPositionWord: a position word is an integer");
    return {};
  }
  const DataType wordData = wordElement.getWidth() == 1
                                ? DataType::BOOL
                                : integerDataType(static_cast<int>(wordElement.getWidth()), false);
  MlirConversionLane lane{builder, loc, held.getType()};
  return composePositionWord(lane, held, narrow ? DataType::UINT32 : DataType::UINT64, word, wordData);
}

// The position a MAP READ at `scales` takes for the C-order `index` of
// `space` (kernelExprPosition), folded in index arithmetic.
inline mlir::Value kspecReadPosition(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value index,
                                     const std::vector<LongType>& space, const std::vector<LongType>& scales) {
  const KernelExprPosition read = kernelExprPosition(space, scales);
  if (read.atIndex) return index;
  auto constant = [&](LongType value) -> mlir::Value {
    return builder.create<mlir::arith::ConstantIndexOp>(loc, value);
  };
  mlir::Value position = constant(0);
  for (const KernelExprPositionTerm& term : read.terms) {
    mlir::Value coord = builder.create<mlir::arith::DivUIOp>(loc, index, constant(term.divisor));
    coord = builder.create<mlir::arith::RemUIOp>(loc, coord, constant(term.extent));
    coord = builder.create<mlir::arith::MulIOp>(loc, coord, constant(term.scale));
    position = builder.create<mlir::arith::AddIOp>(loc, position, coord);
  }
  return position;
}

// ExprOp::OUTPUT_COORD's coordinate: axis `axis`'s own 0-based index, unraveled from the destination
// element's flat `index` under the output's own dense C-order shape `outputShape` -- exactly the per-axis
// divisor/extent term kspecReadPosition above already derives for a READ (divisor[axis] = product of
// outputShape's extents after axis, extent = outputShape[axis]), taken unscaled for exactly one axis
// instead of summed and scaled across every axis. Shared so CPU/Vulkan's scalar-index lanes and Triton's
// tensor-valued lane fold the identical arithmetic (ADR-0141/ADR-0134): the result is always a
// non-negative integer index value; the caller converts it to the row's compute type (an int-to-float
// conversion under float compute, left as the index width under INTEGRAL compute) -- this function never
// does that conversion itself.
//
// `axisIndex` is the node's own ExprNode::index, passed through unresolved by the CPU and Vulkan lanes: a
// negative one counts from the end of `outputShape` (exprOutputCoordAxis), and one outside the shape throws
// here instead of reading past its extents.
inline mlir::Value kspecReadAxisCoordinate(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value index,
                                            const std::vector<LongType>& outputShape, int axisIndex) {
  const int axis = exprOutputCoordAxis(static_cast<int32_t>(axisIndex), outputShape.size());
  if (axis < 0) {
    THROW_EXCEPTION("kspecReadAxisCoordinate: OUTPUT_COORD axis is outside the output's own rank");
    return {};
  }
  LongType divisor = 1;
  for (size_t d = static_cast<size_t>(axis) + 1; d < outputShape.size(); ++d) divisor *= outputShape[d];
  auto constant = [&](LongType value) -> mlir::Value {
    return builder.create<mlir::arith::ConstantIndexOp>(loc, value);
  };
  mlir::Value coord = builder.create<mlir::arith::DivUIOp>(loc, index, constant(divisor));
  if (axis == 0) return coord;  // the outermost axis never needs the modulus (index is already bounded).
  return builder.create<mlir::arith::RemUIOp>(loc, coord, constant(outputShape[static_cast<size_t>(axis)]));
}

// ExprOp::OUTPUT_EXTENT's value: the extent of output axis `axisIndex` under the output's own shape
// `outputShape` -- the very `extent` kspecReadAxisCoordinate takes its modulus by -- as a plain non-negative
// integer for the caller to materialize in its own value space (a scalar `index` constant on the CPU, Vulkan
// and Level Zero lanes, a splatted tensor on Triton's). `axisIndex` is the node's own ExprNode::index, passed
// through unresolved exactly as kspecReadAxisCoordinate takes it: a negative one counts from the end of
// `outputShape` (exprOutputCoordAxis), and one outside the shape throws here instead of reading past its extents.
inline LongType kspecOutputAxisExtent(const std::vector<LongType>& outputShape, int axisIndex) {
  const int axis = exprOutputCoordAxis(static_cast<int32_t>(axisIndex), outputShape.size());
  if (axis < 0) {
    THROW_EXCEPTION("kspecOutputAxisExtent: OUTPUT_EXTENT axis is outside the output's own rank");
    return 0;
  }
  return outputShape[static_cast<size_t>(axis)];
}

// ExprOp::INPUT_SHIFTED's position (cross's length-3 stencil): same as
// kspecReadPosition's READ, except the last axis of `space` is read at
// (ownLastAxisIndex + offset) mod extent instead of plainly. `scales` is the
// input's own real (possibly strided/view) per-axis addressing, exactly as
// kspecReadPosition already takes it -- only the last axis's coordinate
// differs, never its stride.
//
// Decomposition: fold every axis except the last with kernelExprPosition
// itself, by zeroing the last entry of `scales` (an operand whose other axes
// are dense with the output -- cross's own precondition, no broadcast on any
// axis -- makes kernelExprPosition's atIndex fast path compare `scales` to
// the output's own dense strides; a last scale of 0 can never match a dense
// stride of 1, so this always takes the general per-term fold and correctly
// contributes 0 for the last axis, including at rank 1 where it is the only
// axis and the base position is legitimately 0). Then add the shifted last
// axis's own contribution back in with its real scale.
//
// ADR-0141 (lowering is derived from the KernelSpec, never redeclared per
// backend): this template is the ONE place the
// shift-fold algorithm is spelled out. Every MLIR-value-based lane
// instantiates it through its own value-space only: `constant` materializes
// a literal in that lane's value kind (a plain index constant for the
// scalar-index lanes below; a splatted tensor constant for Triton's
// tensor-valued `index`), and `computeBase` folds the non-shifted axes with
// whatever base-position primitive that lane already uses for a plain READ
// (kspecReadPosition for the scalar-index lanes; Triton's own foldPosition).
// Lanes must not re-derive the zero-last-scale / mod-extent / scale / add
// arithmetic themselves -- TritonKernelExprLane.cpp's foldShiftedPosition
// instantiates this same template instead of repeating it (previously it
// duplicated this formula in tensor-valued form; see that file's own comment
// for the instantiation). The empty-space/scales early return intentionally
// always yields `index` directly (matching the scalar lanes' original
// behavior) rather than threading through `computeBase` -- cross's own shape
// contract (last axis size 3, `setSameMode(true)`) means `space`/`scales` are
// never actually empty for a real invocation, so this is a defensive,
// practically unreachable path, not a behavior change for any real case.
// The ConstantFn/BaseFn split is still MLIR-value-specific (the base-position
// fold differs by lane: kspecReadPosition's scalar form for CPU/Vulkan,
// Triton's own foldPosition for its tensor-valued index), but the shift
// itself -- zero the last scale, wrap (coordinate + offset) mod extent,
// rescale, add to base -- is spelled out exactly once, in
// kernelspec::shiftedAxisCoordinate (LayoutIndexTemplates.h), via a
// same-mlir::Value Primitives adapter below. Non-MLIR lanes (NVRTC/PTX text
// and PTX-register codegen) instantiate the identical LayoutIndexTemplates.h
// template directly, through their own text/register Primitives -- see
// NvrtcKernelExprLane.h / PtxKernelExprLane.h -- so there is exactly one
// place this algorithm is written down, not one per value domain.
template <typename ConstantFn, typename BaseFn>
inline mlir::Value kspecFoldShiftedPosition(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value index,
                                            const std::vector<LongType>& space,
                                            const std::vector<LongType>& scales, int64_t offset,
                                            ConstantFn&& constant, BaseFn&& computeBase) {
  if (space.empty() || scales.empty()) return index;
  std::vector<LongType> baseScales = scales;
  baseScales.back() = 0;
  const mlir::Value base = computeBase(baseScales);
  const LongType extent = space.back();
  mlir::Value lastCoord = builder.create<mlir::arith::RemUIOp>(loc, index, constant(extent));
  // kernelspec::shiftedAxisCoordinate's Primitives surface, forwarding
  // `constant` onto the caller's own ConstantFn (named `wrap` here to avoid
  // shadowing the outer `constant` parameter) and everything else onto plain
  // mlir::arith ops -- the same one-line-forward idiom LayoutIndexTemplates.h
  // callers already use (see JitLayoutProgram.h's JitLayoutTextLane).
  struct Adapter {
    ConstantFn& wrap;
    mlir::OpBuilder& builder;
    mlir::Location loc;
    mlir::Value constant(LongType v) const { return wrap(v); }
    mlir::Value add(mlir::Value a, mlir::Value b) const { return builder.create<mlir::arith::AddIOp>(loc, a, b); }
    mlir::Value signedRemainder(mlir::Value a, mlir::Value b) const {
      return builder.create<mlir::arith::RemSIOp>(loc, a, b);
    }
    mlir::Value less(mlir::Value a, mlir::Value b) const {
      return builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, a, b);
    }
    mlir::Value select(mlir::Value cond, mlir::Value t, mlir::Value f) const {
      return builder.create<mlir::arith::SelectOp>(loc, cond, t, f);
    }
  };
  Adapter adapter{constant, builder, loc};
  // Already inside namespace sd::kernelspec (this file's own namespace), so
  // the shared template is called unqualified, matching this file's existing
  // convention for e.g. kernelExprPosition above. shiftedAxisCoordinate takes
  // `extent` as a Value (not a host LongType): MLIR lanes materialize it
  // via adapter.constant(extent) at the call site because it is known here;
  // NVRTC/PTX's own instantiation passes a kernel-runtime value directly
  // instead (shape.v[shiftAxis]), since shiftAxis is itself a runtime launch
  // argument there -- see LayoutIndexTemplates.h's doc comment.
  mlir::Value shifted = shiftedAxisCoordinate(lastCoord, offset, adapter.constant(extent), adapter);
  if (scales.back() != 1) shifted = builder.create<mlir::arith::MulIOp>(loc, shifted, constant(scales.back()));
  return builder.create<mlir::arith::AddIOp>(loc, base, shifted);
}

// Scalar-index lanes' (CPU, Vulkan) instantiation of kspecFoldShiftedPosition:
// constants are plain index constants, and the base position reuses
// kspecReadPosition directly. Lane code beyond this point supplies no
// algorithm of its own -- see kspecFoldShiftedPosition's doc comment.
inline mlir::Value kspecReadShiftedPosition(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value index,
                                            const std::vector<LongType>& space,
                                            const std::vector<LongType>& scales, int64_t offset) {
  auto constant = [&](LongType value) -> mlir::Value {
    return builder.create<mlir::arith::ConstantIndexOp>(loc, value);
  };
  auto computeBase = [&](const std::vector<LongType>& baseScales) -> mlir::Value {
    return kspecReadPosition(builder, loc, index, space, baseScales);
  };
  return kspecFoldShiftedPosition(builder, loc, index, space, scales, offset, constant, computeBase);
}

// `allOutputs`, when non-null, is resized to `graph.outputCount()` and filled
// with every output's value (output 0 first), so a multi-output KernelSpec
// body (KernelOutputSpec) still runs its expression DAG exactly once -- the
// node walk below is unconditional over every node regardless of how many
// outputs the graph has -- while the return value stays output 0 (the root)
// for every existing single-output caller (ADR-0141: one body evaluation
// feeds N stores, not N re-evaluations).
inline mlir::Value emitKernelExpr(mlir::OpBuilder& builder, mlir::Location loc,
                                  const ExprGraph& graph,
                                  llvm::ArrayRef<mlir::Value> inputs,
                                  llvm::ArrayRef<double> scalarValues,
                                  mlir::Value typeExemplar,
                                  const MlirEmitPolicy& policy,
                                  llvm::SmallVectorImpl<mlir::Value>* allOutputs = nullptr) {
  auto err = graph.validate();
  if (!err.empty()) {
    const std::string message = "kernelspec: invalid expression: " + err;
    THROW_EXCEPTION(message.c_str());
    return {};
  }
  if (static_cast<int32_t>(inputs.size()) < graph.inputArity()) {
    const std::string message = "kernelspec: expression needs " + std::to_string(graph.inputArity()) +
                                " inputs, got " + std::to_string(inputs.size());
    THROW_EXCEPTION(message.c_str());
    return {};
  }
  if (static_cast<int32_t>(scalarValues.size()) < graph.scalarArity()) {
    const std::string message = "kernelspec: expression needs " + std::to_string(graph.scalarArity()) +
                                " scalar values, got " + std::to_string(scalarValues.size());
    THROW_EXCEPTION(message.c_str());
    return {};
  }

  auto requireHook = [](const auto& fn, const char* what) {
    if (!fn) {
      const std::string message = std::string("kernelspec: emit policy has no hook for ") + what;
      THROW_EXCEPTION(message.c_str());
    }
  };

  const auto& nodes = graph.nodes();
  llvm::SmallVector<mlir::Value, 32> memo(nodes.size());

  for (size_t i = 0; i < nodes.size(); i++) {
    const auto& n = nodes[i];
    auto A = [&]() { return memo[n.a]; };
    auto B = [&]() { return memo[n.b]; };
    auto C = [&]() { return memo[n.c]; };

    switch (n.op) {
      case ExprOp::INPUT:
        memo[i] = inputs[n.index];
        break;
      case ExprOp::SCALAR_PARAM:
        requireHook(policy.splatFn, "splat");
        memo[i] = policy.splatFn(builder, loc, typeExemplar, scalarValues[n.index]);
        break;
      case ExprOp::CONST_F:
        requireHook(policy.splatFn, "splat");
        memo[i] = policy.splatFn(builder, loc, typeExemplar, n.f);
        break;

      case ExprOp::NEG:
        memo[i] = builder.create<mlir::arith::NegFOp>(loc, A());
        break;
      case ExprOp::ABS:
        requireHook(policy.absFn, "abs");
        memo[i] = policy.absFn(builder, loc, A());
        break;
      case ExprOp::EXP:
        requireHook(policy.expFn, "exp");
        memo[i] = policy.expFn(builder, loc, A());
        break;
      case ExprOp::LOG:
        requireHook(policy.logFn, "log");
        memo[i] = policy.logFn(builder, loc, A());
        break;
      case ExprOp::EXPM1:
        requireHook(policy.expm1Fn, "expm1");
        memo[i] = policy.expm1Fn(builder, loc, A());
        break;
      case ExprOp::LOG1P:
        requireHook(policy.log1pFn, "log1p");
        memo[i] = policy.log1pFn(builder, loc, A());
        break;
      case ExprOp::SQRT:
        requireHook(policy.sqrtFn, "sqrt");
        memo[i] = policy.sqrtFn(builder, loc, A());
        break;
      case ExprOp::TANH:
        requireHook(policy.tanhFn, "tanh");
        memo[i] = policy.tanhFn(builder, loc, A());
        break;
      case ExprOp::SIN:
        requireHook(policy.sinFn, "sin");
        memo[i] = policy.sinFn(builder, loc, A());
        break;
      case ExprOp::COS:
        requireHook(policy.cosFn, "cos");
        memo[i] = policy.cosFn(builder, loc, A());
        break;
      case ExprOp::TAN:
        requireHook(policy.tanFn, "tan");
        memo[i] = policy.tanFn(builder, loc, A());
        break;
      case ExprOp::ERF:
        requireHook(policy.erfFn, "erf");
        memo[i] = policy.erfFn(builder, loc, A());
        break;
      case ExprOp::ERFC:
        requireHook(policy.erfcFn, "erfc");
        memo[i] = policy.erfcFn(builder, loc, A());
        break;
      case ExprOp::RINT:
        requireHook(policy.rintFn, "rint");
        memo[i] = policy.rintFn(builder, loc, A());
        break;
      case ExprOp::ASIN:
        requireHook(policy.asinFn, "asin");
        memo[i] = policy.asinFn(builder, loc, A());
        break;
      case ExprOp::ACOS:
        requireHook(policy.acosFn, "acos");
        memo[i] = policy.acosFn(builder, loc, A());
        break;
      case ExprOp::ATAN:
        requireHook(policy.atanFn, "atan");
        memo[i] = policy.atanFn(builder, loc, A());
        break;
      case ExprOp::SINH:
        requireHook(policy.sinhFn, "sinh");
        memo[i] = policy.sinhFn(builder, loc, A());
        break;
      case ExprOp::COSH:
        requireHook(policy.coshFn, "cosh");
        memo[i] = policy.coshFn(builder, loc, A());
        break;
      case ExprOp::ASINH:
        requireHook(policy.asinhFn, "asinh");
        memo[i] = policy.asinhFn(builder, loc, A());
        break;
      case ExprOp::ACOSH:
        requireHook(policy.acoshFn, "acosh");
        memo[i] = policy.acoshFn(builder, loc, A());
        break;
      case ExprOp::ATANH:
        requireHook(policy.atanhFn, "atanh");
        memo[i] = policy.atanhFn(builder, loc, A());
        break;
      case ExprOp::TRUNC:
        requireHook(policy.truncFn, "trunc");
        memo[i] = policy.truncFn(builder, loc, A());
        break;
      case ExprOp::FLOOR:
        requireHook(policy.floorFn, "floor");
        memo[i] = policy.floorFn(builder, loc, A());
        break;
      case ExprOp::CEIL:
        requireHook(policy.ceilFn, "ceil");
        memo[i] = policy.ceilFn(builder, loc, A());
        break;
      case ExprOp::ROUND:
        requireHook(policy.roundFn, "round");
        memo[i] = policy.roundFn(builder, loc, A());
        break;
      case ExprOp::STORAGE_ROUND:
        requireHook(policy.storageRoundFn, "storage_round");
        memo[i] = policy.storageRoundFn(builder, loc, A());
        break;
      case ExprOp::NOT:
        memo[i] = builder.create<mlir::arith::XOrIOp>(loc, A(), kspecBoolConstantLike(builder, loc, A(), true));
        break;

      case ExprOp::ADD:
        memo[i] = builder.create<mlir::arith::AddFOp>(loc, A(), B());
        break;
      case ExprOp::SUB:
        memo[i] = builder.create<mlir::arith::SubFOp>(loc, A(), B());
        break;
      case ExprOp::MUL:
        memo[i] = builder.create<mlir::arith::MulFOp>(loc, A(), B());
        break;
      case ExprOp::DIV:
        requireHook(policy.divFn, "div");
        memo[i] = policy.divFn(builder, loc, A(), B());
        break;
      case ExprOp::POW:
        requireHook(policy.powFn, "pow");
        memo[i] = policy.powFn(builder, loc, A(), B());
        break;
      case ExprOp::ATAN2:
        requireHook(policy.atan2Fn, "atan2");
        memo[i] = policy.atan2Fn(builder, loc, A(), B());
        break;
      case ExprOp::FMOD:
        requireHook(policy.fmodFn, "fmod");
        memo[i] = policy.fmodFn(builder, loc, A(), B());
        break;
      case ExprOp::MIN:
      case ExprOp::MAX: {
        const std::string message = std::string("kernelspec: ") + exprOpName(n.op) +
                                    " composes (composeMinTernary/composeMaxTernary) before this interpreter";
        THROW_EXCEPTION(message.c_str());
        return {};
      }

      case ExprOp::CMP_LT:
        memo[i] = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, A(), B());
        break;
      case ExprOp::CMP_LE:
        memo[i] = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLE, A(), B());
        break;
      case ExprOp::CMP_GT:
        memo[i] = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, A(), B());
        break;
      case ExprOp::CMP_GE:
        memo[i] = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGE, A(), B());
        break;
      case ExprOp::CMP_EQ:
        memo[i] = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OEQ, A(), B());
        break;
      case ExprOp::CMP_NE:
        memo[i] = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::UNE, A(), B());
        break;
      case ExprOp::TRUTH:
        // This interpreter computes in float: truth is the unordered x != 0
        // (KernelExprMath.cpp's composeTruthCompare), NaN true, +-0 false.
        requireHook(policy.splatFn, "splat");
        memo[i] = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::UNE, A(),
                                                      policy.splatFn(builder, loc, typeExemplar, 0.0));
        break;
      case ExprOp::AND:
        memo[i] = builder.create<mlir::arith::AndIOp>(loc, A(), B());
        break;
      case ExprOp::OR:
        memo[i] = builder.create<mlir::arith::OrIOp>(loc, A(), B());
        break;

      case ExprOp::SELECT:
        memo[i] = builder.create<mlir::arith::SelectOp>(loc, A(), B(), C());
        break;

      case ExprOp::FMA:
        // Single-rounding a*b+c (ExprOp::FMA's doc comment). This TU already
        // includes the Math dialect header; math::FmaOp lowers to llvm.fma
        // under the same strict-FP pipeline CPU-MLIR's own direct statement
        // uses (CpuKernelExprLane.cpp), so a direct create here -- the same
        // shape as ADD/SUB/MUL/SELECT above, not a policy hook -- is correct
        // for any caller that reaches this generic interpreter with an FMA
        // node. (StableHLO's own lane rejects ExprOp::FMA outright and never
        // builds a graph containing one, so this case is unreached from that
        // consumer today; it exists so the switch has no silent gap.)
        memo[i] = builder.create<mlir::math::FmaOp>(loc, A(), B(), C());
        break;

      // Integer-only: this emitter computes in float.
      case ExprOp::BIT_AND:
      case ExprOp::BIT_OR:
      case ExprOp::BIT_XOR:
      case ExprOp::BIT_NOT:
      case ExprOp::SHL:
      case ExprOp::SHR:
      case ExprOp::MUL_HI:
      case ExprOp::WORDS_TO_64:
      case ExprOp::HIGH_WORD_64: {
        const std::string message = std::string("kernelspec: the float MLIR emitter has no ") + exprOpName(n.op);
        THROW_EXCEPTION(message.c_str());
        return {};
      }
    }
  }

  if (allOutputs != nullptr) {
    allOutputs->resize(static_cast<size_t>(graph.outputCount()));
    for (int32_t k = 0; k < graph.outputCount(); ++k) (*allOutputs)[static_cast<size_t>(k)] = memo[graph.outputIndex(k)];
  }
  return memo[graph.rootIndex()];
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_KERNELEXPRMLIREMITTER_H
