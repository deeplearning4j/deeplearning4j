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
// Exact IEEE-754 binary64 on devices without shaderFloat64 (ADR-0178 Phase 4, option (a)).
//
// The algorithms are graph/kernelspec/SoftFloat64.h's: ONE definition, instantiated over the word primitives of every
// lane that has a device with no f64 -- this MLIR pass (Vulkan and, through the same translation unit, the Level Zero
// chip), the StableHLO lane (stablehlo ops on ui64 tensors), the MLX lane (mlx operations on uint64 arrays) and the
// catalog self-check (plain uint64_t). This file keeps only what is MLIR's: the arith-dialect word primitives
// (MlirWordPrims), the retyping of f64 values to i64, the operation-by-operation rewrite, the wide-integer
// legalization and the subnormal arithmetic pass. The description below states the algorithms for the reader of this
// pass; the header is the code.
//
// A Vulkan device that lacks Float64 still has to compute every DOUBLE expression node a FLOAT32 program carries
// (bilinear resize's positions, weights and cascade, floordiv's quotient, cross, summary statistics): the lane admits
// every dtype the native op admits and computes it exactly, never narrows. Double-float (two f32) is not binary64 (a
// 48-bit significand, FLOAT32's exponent range, no binary64 rounding), so it is not an option. This pass computes
// binary64 itself: every f64 value of the module becomes the i64 holding its IEEE bit pattern, and every f64 operation
// becomes integer arithmetic that returns the bits the hardware instruction would, round to nearest even, for every
// operand including subnormals, signed zeros, infinities and NaNs.
//
// It runs after VulkanF64MathExpansionPass (the transcendentals are already arithmetic by then) and only when the
// target environment has no Float64 capability; with Float64 the pass does nothing, so every existing kernel is
// unchanged. A module with no f64 value is left untouched too.
//
// Representation. A value is lowered in place: a block argument, scf result or memref.load that is f64 is retyped to
// i64 (a memref<..xf64> to memref<..xi64>, the same bytes); an arith/math operation that computes on f64 is replaced
// by the integer sequence below and its uses are rewired to the i64 result. An f64 operation this pass does not
// implement is reported by name (never computed in f32). Integers only: no float instruction executes for an f64
// value, so the device's float controls (subnormal flushing, NaN folding) cannot change a result, and the f32/f16/
// bf16 <-> f64 conversions are the bit-level algorithms below, which makes the f32 <-> f64 subnormal legalizations the
// pipeline would otherwise add unnecessary for them.
//
// Algorithms (W = a 64-bit word, "jam" = OR the shifted-out bits into bit 0, the sticky bit):
//   unpack        sign, biased exponent and a 53-bit significand with bit 52 set; a subnormal is normalized by a
//                 binary-search leading-zero count (math.ctlz has no 64-bit SPIR-V lowering), so the exponent is an
//                 ordinary signed integer that may go below 1.
//   round/pack    the one rounding step. The value is sig / 2^62 * 2^(e - bias) with 2^62 <= sig < 2^63, the 10 bits
//                 below the 53 kept ones being guard, round and sticky. A result below the normal range is first
//                 right-shifted with jam by 1 - e (a shift of 64 or more leaves only the sticky bit), round to nearest
//                 even is one compare, and the packed pattern is (e - 1) * 2^52 + significand, so a carry out of the
//                 significand increments the exponent and an overflow to the all-ones exponent is an infinity with no
//                 special case. The same routine, parameterized by the fraction width, rounds to binary32/16/bf16.
//   addf, subf    operands ordered by magnitude, the smaller shifted right with jam by the exponent difference, then
//                 a 64-bit add (carry: shift right 1 with jam) or subtract (cancellation: normalize by the
//                 leading-zero count). Exact zero from cancellation is +0 (round to nearest).
//   mulf          the exact 106-bit product from four 32x32 -> 64 partial products (no 128-bit type is needed), its
//                 top 64 bits with the rest jammed, one normalizing shift.
//   divf          restoring long division of the two significands, one quotient bit per iteration for 63
//                 iterations (an scf.for), the final remainder being the sticky bit: correctly rounded.
//   sqrt          the digit-by-digit square root over 56 result bits (an scf.for), the final remainder being the
//                 sticky bit: correctly rounded. rsqrt is 1 / sqrt in the two roundings C's 1.0 / sqrt(x) has.
//   fma           the exact product as a 128-bit (hi, lo) pair with its leading bit at bit 126, the addend aligned
//                 into the same 128-bit window (right shift with jam), a 128-bit add or subtract, one rounding.
//   cmpf          every predicate from the sign-magnitude bit patterns (ordered/unordered, NaN, +0 == -0).
//   maximumf/minimumf/maxnumf/minnumf   NaN propagation or NaN skipping as the op states, -0 < +0.
//   floor/ceil/round/roundeven/trunc    integer masks over the fraction bits (round: half away from zero).
//   absf/negf/copysign                  one AND/XOR/OR of the sign bit.
//   extf (f16/bf16/f32 -> f64)          exact; a subnormal source is normalized, a NaN is quieted.
//   truncf (f64 -> f32/f16/bf16)        the round/pack routine at the narrow format: round to nearest even,
//                                       subnormal results exact, overflow to infinity.
//   sitofp/uitofp (i8..i64 -> f64)      magnitude, leading-zero count, round/pack (round to nearest even above 2^53).
//   fptosi/fptoui (f64 -> iN)           truncation toward zero; NaN is 0 and an out-of-range value saturates (arith
//                                       leaves it undefined; hardware conversions saturate or answer the minimum).
//   bitcast f64 <-> i64                 the identity.
//
// NaN results. An operation producing a NaN from non-NaN operands (inf - inf, 0 * inf, 0 / 0, sqrt of a negative) gives
// the positive quiet NaN 0x7FF8000000000000; a NaN operand is returned quieted (payload kept), the first NaN operand
// first, as x86 and the GPU hardware do. IEEE leaves the payload and sign unspecified; every consumer in the lanes
// tests isNaN, never a payload.
//
// Without Int64. The words are i64 only in this pass's output. When the target environment also lacks Int64, the
// module's i64 operations are legalized afterwards (legalizeWideIntegers, below) with MLIR's upstream wide-integer
// emulation (an i64 becomes vector<2xi32>, arith.WideIntEmulationConverter(32)), the scf structural conversions
// carrying loop and if results, and the memref conversions turning a memref<..xi64> (the f64 storage) into
// memref<..xvector<2xi32>>, the same bytes (alloc, load and store; any other memref operation on such a buffer is
// reported by name). The emulation is applied to the whole module, so an i64 operation upstream cannot split is
// reported by name -- except the ones legalizeWideIntegers rewrites first (division and remainder, the high word of a
// widening product, int -> f32/f16 in one rounding, a runtime shift amount that may be 0). Upstream splits a shift by
// executing a 32-bit shift by 32 when the amount is zero and selecting around it (undefined in SPIR-V), so SoftF64
// never lets the emulation see a zero shift amount (SoftF64::shift), and legalizeWideIntegers guards any other.
//
// The same legalization is VulkanWideIntegerPass (ADR-0184, TypeLegalization::INT64_WORD_PAIR): a module with no f64
// still holds 64-bit integers (an INT64 tensor, a position register, the trailing element-offset table of every
// carrier), and on a device without Int64 they run as 32-bit word pairs through the one routine.
//
#include <config.h>
#include <graph/vulkan/VulkanOpLowerings.h>

// The Level Zero chip (ADR-0160) compiles this translation unit too: its KERNEL-flavor producer runs the same passes in
// the same order, so a tier without FP64 computes DOUBLE through the one exact soft-f64 and not a copy of it.
#if ((defined(HAVE_VULKAN) && HAVE_VULKAN) || (defined(HAVE_LEVELZERO) && HAVE_LEVELZERO)) && defined(HAVE_MLIR) && \
    HAVE_MLIR

#include <mlir/Analysis/DataFlow/DeadCodeAnalysis.h>
#include <mlir/Analysis/DataFlow/IntegerRangeAnalysis.h>
#include <mlir/Analysis/DataFlowFramework.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Arith/Transforms/Passes.h>
#include <mlir/Dialect/Arith/Transforms/WideIntEmulationConverter.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/GPU/IR/GPUDialect.h>
#include <mlir/Dialect/Math/IR/Math.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/Dialect/MemRef/Transforms/Transforms.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/SCF/Transforms/Patterns.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVOps.h>
#include <mlir/Dialect/SPIRV/IR/TargetAndABI.h>
#include <mlir/Dialect/Vector/IR/VectorOps.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/OwningOpRef.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/IRMapping.h>
#include <mlir/IR/Matchers.h>
#include <mlir/IR/SymbolTable.h>
#include <mlir/Interfaces/InferIntRangeInterface.h>
#include <mlir/Interfaces/LoopLikeInterface.h>
#include <mlir/Interfaces/SideEffectInterfaces.h>
#include <mlir/Pass/Pass.h>
#include <mlir/Transforms/DialectConversion.h>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVector.h>

#include <graph/kernelspec/SoftFloat32.h>
#include <graph/kernelspec/SoftFloat64.h>
// The shared legalization sequence (addSpirvLegalizationPasses): its target-profile predicates, the conversion
// legalizations and the bf16 / half software lowerings.
#include <graph/kernelspec/MlirHalfWiden.h>
#include <graph/kernelspec/SpirvPassPipeline.h>
#include <mlir/passes/BFloat16Storage.h>
// The range prover read by the unsigned widening and the 64-bit divisions, and the range an emitter states for it.
#include <graph/kernelspec/SpirvIndexRange.h>
#include <graph/vulkan/VulkanIndexRangeProver.h>

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace sd {
namespace graph {

namespace {

// The binary64 algorithms are NOT here: graph/kernelspec/SoftFloat64.h is their one definition, which the Vulkan,
// Level Zero, StableHLO and MLX lowerings all lower through. This file binds that header's word primitives to MLIR's
// arith dialect (MlirWordPrims, SoftF64 below) and rewrites the operations of a module through them. The format,
// rounding and predicate vocabulary below is the header's own.
using Format = kernelspec::SoftFloatFormat;
constexpr Format kF64 = kernelspec::kSoftF64;
constexpr Format kF32 = kernelspec::kSoftF32;
constexpr Format kF16 = kernelspec::kSoftF16;
constexpr Format kBF16 = kernelspec::kSoftBF16;

using IntegralMode = kernelspec::SoftFloatRounding;

enum class ShiftKind { LEFT, RIGHT_LOGICAL };

// True for an arith.constant integer other than zero
bool isNonZeroIntegerConstant(mlir::Value value) {
  auto definition = value.getDefiningOp<mlir::arith::ConstantOp>();
  if (!definition) return false;
  auto attribute = llvm::dyn_cast<mlir::IntegerAttr>(definition.getValue());
  return attribute && !attribute.getValue().isZero();
}

// A counted loop carrying values: an scf.for over the index range [0, trips) (the `loop` primitive of both word
// widths below).
std::vector<mlir::Value> scfCountedLoop(mlir::OpBuilder& b, mlir::Location loc, int64_t trips,
                                        const std::vector<mlir::Value>& inits,
                                        const std::function<std::vector<mlir::Value>(const std::vector<mlir::Value>&)>& body) {
  mlir::Value lower = b.create<mlir::arith::ConstantIndexOp>(loc, 0);
  mlir::Value upper = b.create<mlir::arith::ConstantIndexOp>(loc, trips);
  mlir::Value step = b.create<mlir::arith::ConstantIndexOp>(loc, 1);
  auto forOp = b.create<mlir::scf::ForOp>(loc, lower, upper, step, mlir::ValueRange(inits));
  {
    mlir::OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(forOp.getBody());
    std::vector<mlir::Value> carried(forOp.getRegionIterArgs().begin(), forOp.getRegionIterArgs().end());
    std::vector<mlir::Value> next = body(carried);
    b.create<mlir::scf::YieldOp>(loc, mlir::ValueRange(next));
  }
  return std::vector<mlir::Value>(forOp.getResults().begin(), forOp.getResults().end());
}

// The word primitives of the central soft-f64 (kernelspec/SoftFloat64.h) on MLIR's arith dialect, at one insertion
// point: a word is an i64 (an f64 value's IEEE bit pattern), a boolean an i1. `hasInt64` says whether the target has
// Int64; without it the module's i64 operations are split into 32-bit words afterwards (legalizeWideIntegers), and a
// variable shift amount must never be zero when it reaches that emulation.
class MlirWordPrims {
 public:
  using Value = mlir::Value;

  MlirWordPrims(mlir::OpBuilder& builder, mlir::Location location, bool hasInt64)
      : b(builder), loc(location), int64Available(hasInt64), i64(builder.getI64Type()) {}

  Value c(uint64_t v) {
    return b.create<mlir::arith::ConstantOp>(loc, i64, b.getIntegerAttr(i64, static_cast<int64_t>(v)));
  }
  Value bConst(bool v) { return b.create<mlir::arith::ConstantOp>(loc, b.getI1Type(), b.getBoolAttr(v)); }
  Value Add(Value x, Value y) { return b.create<mlir::arith::AddIOp>(loc, x, y); }
  Value Sub(Value x, Value y) { return b.create<mlir::arith::SubIOp>(loc, x, y); }
  Value Mul(Value x, Value y) { return b.create<mlir::arith::MulIOp>(loc, x, y); }
  Value And(Value x, Value y) { return b.create<mlir::arith::AndIOp>(loc, x, y); }
  Value Or(Value x, Value y) { return b.create<mlir::arith::OrIOp>(loc, x, y); }
  Value Xor(Value x, Value y) { return b.create<mlir::arith::XOrIOp>(loc, x, y); }
  // Shifts. Every amount the central algorithms emit is below 64. MLIR's wide-integer emulation (used when the
  // device has no Int64) splits a 64-bit shift into two 32-bit halves and, for an amount of zero, executes a 32-bit
  // shift by 32 whose value it then selects: a shift by the bit width is undefined in SPIR-V, so a zero amount would
  // return a wrong high half. Without Int64 a variable amount therefore goes through a select that never lets the
  // emulated shift see zero.
  Value Shl(Value x, Value y) { return shift(x, y, ShiftKind::LEFT); }
  Value Shru(Value x, Value y) { return shift(x, y, ShiftKind::RIGHT_LOGICAL); }
  Value Shrs(Value x, Value y) { return b.create<mlir::arith::ShRSIOp>(loc, x, y); }
  Value cmpI(mlir::arith::CmpIPredicate p, Value x, Value y) { return b.create<mlir::arith::CmpIOp>(loc, p, x, y); }
  Value Eq(Value x, Value y) { return cmpI(mlir::arith::CmpIPredicate::eq, x, y); }
  Value Ne(Value x, Value y) { return cmpI(mlir::arith::CmpIPredicate::ne, x, y); }
  Value Ult(Value x, Value y) { return cmpI(mlir::arith::CmpIPredicate::ult, x, y); }
  Value Ugt(Value x, Value y) { return cmpI(mlir::arith::CmpIPredicate::ugt, x, y); }
  Value Uge(Value x, Value y) { return cmpI(mlir::arith::CmpIPredicate::uge, x, y); }
  Value Slt(Value x, Value y) { return cmpI(mlir::arith::CmpIPredicate::slt, x, y); }
  Value Sle(Value x, Value y) { return cmpI(mlir::arith::CmpIPredicate::sle, x, y); }
  Value Sgt(Value x, Value y) { return cmpI(mlir::arith::CmpIPredicate::sgt, x, y); }
  Value Sge(Value x, Value y) { return cmpI(mlir::arith::CmpIPredicate::sge, x, y); }
  Value Sel(Value cond, Value t, Value f) { return b.create<mlir::arith::SelectOp>(loc, cond, t, f); }
  Value bAnd(Value p, Value q) { return b.create<mlir::arith::AndIOp>(loc, p, q); }
  Value bOr(Value p, Value q) { return b.create<mlir::arith::OrIOp>(loc, p, q); }
  Value bNot(Value p) { return b.create<mlir::arith::XOrIOp>(loc, p, bConst(true)); }

  // A counted loop carrying words: an scf.for over the index range [0, trips).
  std::vector<Value> loop(int64_t trips, const std::vector<Value>& inits,
                          const std::function<std::vector<Value>(const std::vector<Value>&)>& body) {
    return scfCountedLoop(b, loc, trips, inits, body);
  }

 private:
  mlir::OpBuilder& b;
  mlir::Location loc;
  bool int64Available;
  mlir::IntegerType i64;

  Value rawShift(Value x, Value amount, ShiftKind kind) {
    if (kind == ShiftKind::LEFT) return b.create<mlir::arith::ShLIOp>(loc, x, amount);
    return b.create<mlir::arith::ShRUIOp>(loc, x, amount);
  }

  Value shift(Value x, Value amount, ShiftKind kind) {
    if (int64Available || isNonZeroIntegerConstant(amount)) return rawShift(x, amount, kind);
    Value isZero = Eq(amount, c(0));
    Value guarded = Sel(isZero, c(1), amount);
    return Sel(isZero, x, rawShift(x, guarded, kind));
  }
};

// arith.cmpf's predicate as the central soft-f64's: the same sixteen values.
kernelspec::SoftFloatPredicate softPredicate(mlir::arith::CmpFPredicate predicate) {
  using M = mlir::arith::CmpFPredicate;
  using S = kernelspec::SoftFloatPredicate;
  switch (predicate) {
    case M::AlwaysFalse: return S::AlwaysFalse;
    case M::OEQ: return S::OEQ;
    case M::OGT: return S::OGT;
    case M::OGE: return S::OGE;
    case M::OLT: return S::OLT;
    case M::OLE: return S::OLE;
    case M::ONE: return S::ONE;
    case M::ORD: return S::ORD;
    case M::UEQ: return S::UEQ;
    case M::UGT: return S::UGT;
    case M::UGE: return S::UGE;
    case M::ULT: return S::ULT;
    case M::ULE: return S::ULE;
    case M::UNE: return S::UNE;
    case M::UNO: return S::UNO;
    case M::AlwaysTrue: return S::AlwaysTrue;
  }
  return S::AlwaysFalse;
}

// The word primitives of the central 32-bit soft float (kernelspec/SoftFloat32.h) on MLIR's arith dialect: a word is
// an i32 (a binary32 / binary16 bit pattern, zero-extended), a boolean an i1. Every shift amount SoftFloat32 emits is
// in [0, 31], so a shift is the native instruction on every target; MulHiLo is arith.mului_extended (SPIR-V
// OpUMulExtended, as SpirvExprLane.h's exact product already emits). No 64-bit integer is created.
class MlirWord32Prims {
 public:
  using Value = mlir::Value;

  MlirWord32Prims(mlir::OpBuilder& builder, mlir::Location location)
      : b(builder), loc(location), i32(builder.getI32Type()) {}

  // The attribute takes the word's two's-complement value, which always fits the signed 32-bit range.
  Value c(uint32_t v) {
    return b.create<mlir::arith::ConstantOp>(loc, i32, b.getIntegerAttr(i32, static_cast<int64_t>(static_cast<int32_t>(v))));
  }
  Value bConst(bool v) { return b.create<mlir::arith::ConstantOp>(loc, b.getI1Type(), b.getBoolAttr(v)); }
  Value Add(Value x, Value y) { return b.create<mlir::arith::AddIOp>(loc, x, y); }
  Value Sub(Value x, Value y) { return b.create<mlir::arith::SubIOp>(loc, x, y); }
  Value And(Value x, Value y) { return b.create<mlir::arith::AndIOp>(loc, x, y); }
  Value Or(Value x, Value y) { return b.create<mlir::arith::OrIOp>(loc, x, y); }
  Value Xor(Value x, Value y) { return b.create<mlir::arith::XOrIOp>(loc, x, y); }
  void MulHiLo(Value x, Value y, Value& hi, Value& lo) {
    auto product = b.create<mlir::arith::MulUIExtendedOp>(loc, x, y);
    hi = product.getHigh();
    lo = product.getLow();
  }
  Value Shl(Value x, Value y) { return b.create<mlir::arith::ShLIOp>(loc, x, y); }
  Value Shru(Value x, Value y) { return b.create<mlir::arith::ShRUIOp>(loc, x, y); }
  Value Shrs(Value x, Value y) { return b.create<mlir::arith::ShRSIOp>(loc, x, y); }
  Value cmpI(mlir::arith::CmpIPredicate p, Value x, Value y) { return b.create<mlir::arith::CmpIOp>(loc, p, x, y); }
  Value Eq(Value x, Value y) { return cmpI(mlir::arith::CmpIPredicate::eq, x, y); }
  Value Ne(Value x, Value y) { return cmpI(mlir::arith::CmpIPredicate::ne, x, y); }
  Value Ult(Value x, Value y) { return cmpI(mlir::arith::CmpIPredicate::ult, x, y); }
  Value Ugt(Value x, Value y) { return cmpI(mlir::arith::CmpIPredicate::ugt, x, y); }
  Value Uge(Value x, Value y) { return cmpI(mlir::arith::CmpIPredicate::uge, x, y); }
  Value Slt(Value x, Value y) { return cmpI(mlir::arith::CmpIPredicate::slt, x, y); }
  Value Sle(Value x, Value y) { return cmpI(mlir::arith::CmpIPredicate::sle, x, y); }
  Value Sgt(Value x, Value y) { return cmpI(mlir::arith::CmpIPredicate::sgt, x, y); }
  Value Sge(Value x, Value y) { return cmpI(mlir::arith::CmpIPredicate::sge, x, y); }
  Value Sel(Value cond, Value t, Value f) { return b.create<mlir::arith::SelectOp>(loc, cond, t, f); }
  Value bAnd(Value p, Value q) { return b.create<mlir::arith::AndIOp>(loc, p, q); }
  Value bOr(Value p, Value q) { return b.create<mlir::arith::OrIOp>(loc, p, q); }
  Value bNot(Value p) { return b.create<mlir::arith::XOrIOp>(loc, p, bConst(true)); }
  std::vector<Value> loop(int64_t trips, const std::vector<Value>& inits,
                          const std::function<std::vector<Value>(const std::vector<Value>&)>& body) {
    return scfCountedLoop(b, loc, trips, inits, body);
  }

 private:
  mlir::OpBuilder& b;
  mlir::Location loc;
  mlir::IntegerType i32;
};

// The central binary32 / binary16 arithmetic on MLIR values: every value it takes and returns is an i32 bit pattern
// (or an i1).
using SoftF32 = kernelspec::SoftFloat32<MlirWord32Prims>;

// The central binary64 arithmetic on MLIR values: every value it takes and returns is an i64 bit pattern (or an i1).
class SoftF64 : public kernelspec::SoftFloat64<MlirWordPrims> {
 public:
  using Central = kernelspec::SoftFloat64<MlirWordPrims>;

  SoftF64(mlir::OpBuilder& builder, mlir::Location location, bool hasInt64) : Central(builder, location, hasInt64) {}

  using Central::compare;
  // compare by arith.cmpf's own predicate enum
  V compare(mlir::arith::CmpFPredicate predicate, V x, V y, Format fmt = kF64) {
    return Central::compare(softPredicate(predicate), x, y, fmt);
  }
};

// ── classification of the operations that touch f64 ─────────────────────────────────────────────────────────────

bool isF64Like(mlir::Type type) {
  if (type.isF64()) return true;
  if (auto shaped = llvm::dyn_cast<mlir::ShapedType>(type)) return shaped.getElementType().isF64();
  return false;
}

bool bearsF64(mlir::Operation* op) {
  for (mlir::Type type : op->getOperandTypes())
    if (isF64Like(type)) return true;
  for (mlir::Type type : op->getResultTypes())
    if (isF64Like(type)) return true;
  return false;
}

// A vector or tensor of f64 (a memref of f64 is storage: its element is lowered with the access)
bool isShapedF64(mlir::Type type) {
  auto shaped = llvm::dyn_cast<mlir::ShapedType>(type);
  return shaped && !llvm::isa<mlir::MemRefType>(type) && shaped.getElementType().isF64();
}

bool bearsShapedF64(mlir::Operation* op) {
  for (mlir::Type type : op->getOperandTypes())
    if (isShapedF64(type)) return true;
  for (mlir::Type type : op->getResultTypes())
    if (isShapedF64(type)) return true;
  return false;
}

mlir::Type softType(mlir::Type type) {
  mlir::Builder builder(type.getContext());
  if (type.isF64()) return builder.getI64Type();
  if (auto memory = llvm::dyn_cast<mlir::MemRefType>(type)) {
    if (memory.getElementType().isF64())
      return llvm::cast<mlir::MemRefType>(memory.cloneWith(std::nullopt, builder.getI64Type()));
  }
  return type;
}

// The operations replaced by an integer sequence. Anything else that bears f64 must be in isRetyped() or is reported.
bool isReplaced(mlir::Operation* op) {
  return llvm::isa<mlir::arith::ConstantOp, mlir::arith::AddFOp, mlir::arith::SubFOp, mlir::arith::MulFOp,
                   mlir::arith::DivFOp, mlir::arith::NegFOp, mlir::arith::CmpFOp, mlir::arith::ExtFOp,
                   mlir::arith::TruncFOp, mlir::arith::SIToFPOp, mlir::arith::UIToFPOp, mlir::arith::FPToSIOp,
                   mlir::arith::FPToUIOp, mlir::arith::BitcastOp, mlir::arith::MaximumFOp, mlir::arith::MinimumFOp,
                   mlir::arith::MaxNumFOp, mlir::arith::MinNumFOp, mlir::math::FmaOp, mlir::math::SqrtOp,
                   mlir::math::RsqrtOp, mlir::math::FloorOp, mlir::math::CeilOp, mlir::math::RoundOp,
                   mlir::math::RoundEvenOp, mlir::math::TruncOp, mlir::math::AbsFOp, mlir::math::CopySignOp,
                   mlir::math::IsNaNOp, mlir::math::IsInfOp, mlir::math::IsFiniteOp>(op);
}

// The operations that only carry or move an f64 value: their f64 results are retyped in place, their operands are
// already the lowered values.
bool isRetyped(mlir::Operation* op) {
  if (llvm::isa<mlir::arith::SelectOp, mlir::memref::LoadOp, mlir::memref::StoreOp, mlir::memref::DimOp,
                mlir::memref::SubViewOp, mlir::memref::CastOp, mlir::memref::ReinterpretCastOp, mlir::memref::AllocOp,
                mlir::memref::AllocaOp, mlir::memref::ExtractStridedMetadataOp, mlir::func::ReturnOp>(op))
    return true;
  return llvm::isa_and_nonnull<mlir::scf::SCFDialect>(op->getDialect());
}

// ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
//  64-bit integers on a device without shaderInt64 (ADR-0184, TypeLegalization::INT64_WORD_PAIR)
//
//  A device without the Int64 capability holds and computes every 64-bit integer of a module as the exact (low, high)
//  pair of 32-bit words: an INT64 / UINT64 tensor, a position register, the trailing element-offset table every
//  carrier takes (VulkanSegmentRecorder), the words of the soft-float binary64 above. The value is the 64-bit
//  arithmetic's for every operand (DeviceTypeLegalization.h's WordPair reference states each operation), never a
//  narrowing.
//
//  MLIR's upstream wide-integer emulation (i64 -> vector<2xi32>) splits add, subtract, multiply, compare, select,
//  min/max, bitwise, extension, truncation, the index casts and the integer <-> float conversions. This legalization
//  first rewrites, in i64 arithmetic that the emulation then splits, what upstream cannot split or splits inexactly:
//    divsi/divui/remsi/remui   the 32-bit device instruction when both operands fit it (the guard
//                              VulkanWideIntegerDivisionPass gives a device with Int64), restoring long division
//                              (one quotient bit per step, 64 steps) in the else branch only;
//    mulsi/mului_extended      the high word of the exact 128-bit product from four 32 x 32 -> 64 partial products;
//    sitofp/uitofp -> f32/f16  one rounding to nearest even: the bit length of the high word, the top 32 bits with
//                              the bits below jammed into bit 0 (sticky) converted by the device's own i32 -> f32,
//                              scaled by the exact power of two (upstream converts the two halves separately, which
//                              rounds twice above 2^24);
//    shli/shrui/shrsi          by a runtime amount: an amount of 0 is the operand itself and never reaches the split,
//                              whose 32-bit shift by 32 is undefined in SPIR-V.
//  A register tile of 64-bit integers (SpirvSimtLane.h's spirv.CompositeConstruct of the scalar components) has no
//  word-pair form: a tile only ever read back component by component is forwarded (its construct is then dead and
//  erased); any other use is reported by name.
// ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

bool isWideInteger(mlir::Type type) {
  auto integer = llvm::dyn_cast<mlir::IntegerType>(type);
  return integer && integer.getWidth() == 64;
}

// A type that holds a 64-bit integer: the integer itself, a vector of it, a memref of either.
bool holdsWideInteger(mlir::Type type) {
  if (auto memory = llvm::dyn_cast<mlir::MemRefType>(type)) return holdsWideInteger(memory.getElementType());
  if (auto vector = llvm::dyn_cast<mlir::VectorType>(type)) return holdsWideInteger(vector.getElementType());
  return isWideInteger(type);
}

// A vector of 64-bit integers, or a memref of them.
bool isWideVector(mlir::Type type) {
  if (auto memory = llvm::dyn_cast<mlir::MemRefType>(type)) type = memory.getElementType();
  auto vector = llvm::dyn_cast<mlir::VectorType>(type);
  return vector && holdsWideInteger(vector.getElementType());
}

bool moduleHoldsWideInteger(mlir::ModuleOp module) {
  bool found = false;
  module.walk([&](mlir::Operation* op) {
    if (found) return;
    for (mlir::Type type : op->getResultTypes()) {
      if (holdsWideInteger(type)) {
        found = true;
        return;
      }
    }
    for (mlir::Region& region : op->getRegions()) {
      for (mlir::Block& block : region) {
        for (mlir::BlockArgument argument : block.getArguments()) {
          if (holdsWideInteger(argument.getType())) {
            found = true;
            return;
          }
        }
      }
    }
  });
  return found;
}

// SpirvSimtLane.h's register tile of a run (vulkanRegisterPack) is a spirv.CompositeConstruct of the scalar
// components, and vulkanRegisterComponent reads a component back as the construct's own constituent. A construct of
// 64-bit integers whose every use is such a read is dead once the reads are forwarded.
void forwardWideRegisterTiles(mlir::ModuleOp module) {
  llvm::SmallVector<mlir::Operation*, 8> extracts;
  module.walk([&](mlir::spirv::CompositeExtractOp extract) {
    auto construct = extract.getComposite().getDefiningOp<mlir::spirv::CompositeConstructOp>();
    if (!construct || !isWideVector(construct->getResult(0).getType()) || extract.getIndices().size() != 1) return;
    const int64_t at = llvm::cast<mlir::IntegerAttr>(extract.getIndices()[0]).getInt();
    if (at < 0 || at >= static_cast<int64_t>(construct.getConstituents().size())) return;
    extract.getResult().replaceAllUsesWith(construct.getConstituents()[static_cast<size_t>(at)]);
    extracts.push_back(extract);
  });
  for (mlir::Operation* extract : extracts) extract->erase();
  llvm::SmallVector<mlir::Operation*, 8> constructs;
  module.walk([&](mlir::spirv::CompositeConstructOp construct) {
    if (construct->use_empty() && isWideVector(construct->getResult(0).getType())) constructs.push_back(construct);
  });
  for (mlir::Operation* construct : constructs) construct->erase();
}

// Whatever vector of 64-bit integers the forwarding left has no word-pair form: reported, never narrowed.
bool rejectWideVectors(mlir::ModuleOp module) {
  bool valid = true;
  module.walk([&](mlir::Operation* op) {
    for (mlir::Type type : op->getResultTypes()) {
      if (!isWideVector(type)) continue;
      op->emitOpError("holds a vector of 64-bit integers: a register tile of INT64 values has no 32-bit word-pair "
                      "form, and the wide-integer legalization (VulkanSoftFloat64.cpp) is scalar");
      valid = false;
      return;
    }
    for (mlir::Region& region : op->getRegions()) {
      for (mlir::Block& block : region) {
        for (mlir::BlockArgument argument : block.getArguments()) {
          if (!isWideVector(argument.getType())) continue;
          op->emitOpError("carries a vector of 64-bit integers into a region: a register tile of INT64 values has no "
                          "32-bit word-pair form, and the wide-integer legalization (VulkanSoftFloat64.cpp) is "
                          "scalar");
          valid = false;
          return;
        }
      }
    }
  });
  return valid;
}

// The arith vocabulary the rewrites below are written in, at one insertion point.
struct WideOps {
  mlir::OpBuilder& b;
  mlir::Location loc;

  mlir::Value c64(int64_t value) const { return b.create<mlir::arith::ConstantOp>(loc, b.getI64IntegerAttr(value)); }
  mlir::Value c32(int32_t value) const { return b.create<mlir::arith::ConstantOp>(loc, b.getI32IntegerAttr(value)); }
  mlir::Value add(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::AddIOp>(loc, x, y); }
  mlir::Value sub(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::SubIOp>(loc, x, y); }
  mlir::Value mul(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::MulIOp>(loc, x, y); }
  mlir::Value shl(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::ShLIOp>(loc, x, y); }
  mlir::Value shru(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::ShRUIOp>(loc, x, y); }
  mlir::Value bitAnd(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::AndIOp>(loc, x, y); }
  mlir::Value bitOr(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::OrIOp>(loc, x, y); }
  mlir::Value compare(mlir::arith::CmpIPredicate predicate, mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::CmpIOp>(loc, predicate, x, y);
  }
  mlir::Value pick(mlir::Value condition, mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::SelectOp>(loc, condition, x, y);
  }
  mlir::Value negate(mlir::Value x) const { return sub(c64(0), x); }
};

// The quotient and remainder of the unsigned 64-bit a / d, d != 0: restoring long division, one quotient bit per
// iteration from the top bit of a down (the 64-step loop DeviceTypeLegalization.h's wordPairDivModUnsigned states;
// every shift is a constant). The remainder stays below d, which may exceed 2^63, so the doubled remainder's carry out
// of bit 63 is kept: it forces the subtraction, whose wrapped difference is then exact.
std::pair<mlir::Value, mlir::Value> unsignedDivRem(const WideOps& w, mlir::Value a, mlir::Value d) {
  mlir::OpBuilder& b = w.b;
  const mlir::Value zero = w.c64(0);
  const mlir::Value one = w.c64(1);
  const mlir::Value top = w.c64(63);
  const mlir::Value first = b.create<mlir::arith::ConstantIndexOp>(w.loc, 0);
  const mlir::Value last = b.create<mlir::arith::ConstantIndexOp>(w.loc, 64);
  const mlir::Value stride = b.create<mlir::arith::ConstantIndexOp>(w.loc, 1);
  auto loop = b.create<mlir::scf::ForOp>(
      w.loc, first, last, stride, mlir::ValueRange{zero, zero, a},
      [&](mlir::OpBuilder& nested, mlir::Location nestedLoc, mlir::Value, mlir::ValueRange state) {
        const WideOps n{nested, nestedLoc};
        const mlir::Value quotient = state[0];
        const mlir::Value remainder = state[1];
        const mlir::Value rest = state[2];
        const mlir::Value carry = n.compare(mlir::arith::CmpIPredicate::ne, n.shru(remainder, top), zero);
        const mlir::Value doubled = n.bitOr(n.shl(remainder, one), n.shru(rest, top));
        const mlir::Value subtract = n.bitOr(carry, n.compare(mlir::arith::CmpIPredicate::uge, doubled, d));
        const mlir::Value reduced = n.pick(subtract, n.sub(doubled, d), doubled);
        const mlir::Value bit = nested.create<mlir::arith::ExtUIOp>(nestedLoc, nested.getI64Type(), subtract);
        nested.create<mlir::scf::YieldOp>(
            nestedLoc, mlir::ValueRange{n.bitOr(n.shl(quotient, one), bit), reduced, n.shl(rest, one)});
      });
  return {loop.getResult(0), loop.getResult(1)};
}

// The truncating signed division and remainder (the remainder has the dividend's sign) through the unsigned one on
// the magnitudes; INT64_MIN's magnitude 2^63 is exact as an unsigned value.
std::pair<mlir::Value, mlir::Value> signedDivRem(const WideOps& w, mlir::Value a, mlir::Value d) {
  using P = mlir::arith::CmpIPredicate;
  const mlir::Value zero = w.c64(0);
  const mlir::Value negativeA = w.compare(P::slt, a, zero);
  const mlir::Value negativeD = w.compare(P::slt, d, zero);
  const mlir::Value magnitudeA = w.pick(negativeA, w.negate(a), a);
  const mlir::Value magnitudeD = w.pick(negativeD, w.negate(d), d);
  const std::pair<mlir::Value, mlir::Value> magnitudes = unsignedDivRem(w, magnitudeA, magnitudeD);
  const mlir::Value differ = w.b.create<mlir::arith::XOrIOp>(w.loc, negativeA, negativeD);
  return {w.pick(differ, w.negate(magnitudes.first), magnitudes.first),
          w.pick(negativeA, w.negate(magnitudes.second), magnitudes.second)};
}

// The 32-bit instruction of the 64-bit divui / divsi / remui / remsi `op` on its truncated operands, extended back the
// way `op` reads them. It equals `op` whenever both operands fit it (divideWide).
mlir::Value narrowDivide(mlir::OpBuilder& b, mlir::Location loc, mlir::Operation* op, mlir::Value a, mlir::Value d) {
  const mlir::Type narrow = b.getI32Type();
  const mlir::Type wide = b.getI64Type();
  const mlir::Value x = b.create<mlir::arith::TruncIOp>(loc, narrow, a);
  const mlir::Value y = b.create<mlir::arith::TruncIOp>(loc, narrow, d);
  mlir::Value low;
  if (llvm::isa<mlir::arith::DivSIOp>(op)) {
    low = b.create<mlir::arith::DivSIOp>(loc, x, y);
  } else if (llvm::isa<mlir::arith::DivUIOp>(op)) {
    low = b.create<mlir::arith::DivUIOp>(loc, x, y);
  } else if (llvm::isa<mlir::arith::RemSIOp>(op)) {
    low = b.create<mlir::arith::RemSIOp>(loc, x, y);
  } else {
    low = b.create<mlir::arith::RemUIOp>(loc, x, y);
  }
  if (llvm::isa<mlir::arith::DivSIOp, mlir::arith::RemSIOp>(op))
    return b.create<mlir::arith::ExtSIOp>(loc, wide, low).getResult();
  return b.create<mlir::arith::ExtUIOp>(loc, wide, low).getResult();
}

// An i64 divui / divsi / remui / remsi: the 32-bit instruction whenever both operands fit it (signed: both in
// [INT32_MIN, INT32_MAX] and not INT32_MIN / -1, the one 32-bit overflow; unsigned: both below 2^32), the long division
// otherwise -- in the else branch of an scf.if, so a kernel whose operands fit never runs the 64-step loop. When the
// range prover holds both operands inside that range for every invocation (`provenNarrow`,
// VulkanIndexRangeProver::divisionFits32), the guard is always true and the 32-bit instruction is the whole operation,
// so the long division is not emitted. ADR-0194 Vulkan leg: a row index widened unsigned (a zero high word) keeps a
// guard that no cleanup folds, and its fallback loop survived into every kernel that divides a row.
mlir::Value divideWide(mlir::Operation* op, bool provenNarrow) {
  using P = mlir::arith::CmpIPredicate;
  mlir::OpBuilder b(op);
  const mlir::Location loc = op->getLoc();
  const WideOps w{b, loc};
  const mlir::Value a = op->getOperand(0);
  const mlir::Value d = op->getOperand(1);
  if (provenNarrow) return narrowDivide(b, loc, op, a, d);
  const bool isSigned = llvm::isa<mlir::arith::DivSIOp, mlir::arith::RemSIOp>(op);
  const bool wantsQuotient = llvm::isa<mlir::arith::DivSIOp, mlir::arith::DivUIOp>(op);
  const mlir::Type wide = b.getI64Type();
  const mlir::Type narrow = b.getI32Type();

  mlir::Value fits;
  if (!isSigned) {
    fits = w.compare(P::ult, w.bitOr(a, d), w.c64(int64_t{1} << 32));
  } else {
    auto held = [&](mlir::Value v) -> mlir::Value {
      const mlir::Value low = b.create<mlir::arith::TruncIOp>(loc, narrow, v);
      return w.compare(P::eq, b.create<mlir::arith::ExtSIOp>(loc, wide, low), v);
    };
    const mlir::Value notOverflow =
        w.bitOr(w.compare(P::ne, a, w.c64(std::numeric_limits<int32_t>::min())), w.compare(P::ne, d, w.c64(-1)));
    fits = w.bitAnd(w.bitAnd(held(a), held(d)), notOverflow);
  }

  // The result type is the yielded i64 of the then region (scf.if infers it from the terminator).
  auto branch = b.create<mlir::scf::IfOp>(
      loc, fits,
      [&](mlir::OpBuilder& nested, mlir::Location nestedLoc) {
        nested.create<mlir::scf::YieldOp>(nestedLoc, mlir::ValueRange{narrowDivide(nested, nestedLoc, op, a, d)});
      },
      [&](mlir::OpBuilder& nested, mlir::Location nestedLoc) {
        const WideOps n{nested, nestedLoc};
        const std::pair<mlir::Value, mlir::Value> parts = isSigned ? signedDivRem(n, a, d) : unsignedDivRem(n, a, d);
        nested.create<mlir::scf::YieldOp>(nestedLoc, mlir::ValueRange{wantsQuotient ? parts.first : parts.second});
      });
  return branch.getResult(0);
}

// An i64 mului_extended / mulsi_extended: the low word is the wrapped product; the high word of the exact unsigned
// product is Hacker's Delight's mulhu on 32-bit limbs (each partial product is below 2^64), and the signed high word
// subtracts the operand of each negative factor.
void lowerMulExtended(mlir::Operation* op) {
  using P = mlir::arith::CmpIPredicate;
  mlir::OpBuilder b(op);
  const WideOps w{b, op->getLoc()};
  const mlir::Value a = op->getOperand(0);
  const mlir::Value d = op->getOperand(1);
  const mlir::Value mask = w.c64(0xFFFFFFFFLL);
  const mlir::Value thirtyTwo = w.c64(32);
  const mlir::Value u0 = w.bitAnd(a, mask);
  const mlir::Value u1 = w.shru(a, thirtyTwo);
  const mlir::Value v0 = w.bitAnd(d, mask);
  const mlir::Value v1 = w.shru(d, thirtyTwo);
  const mlir::Value w0 = w.mul(u0, v0);
  const mlir::Value t = w.add(w.mul(u1, v0), w.shru(w0, thirtyTwo));
  const mlir::Value w1 = w.add(w.mul(u0, v1), w.bitAnd(t, mask));
  mlir::Value high = w.add(w.add(w.mul(u1, v1), w.shru(t, thirtyTwo)), w.shru(w1, thirtyTwo));
  if (llvm::isa<mlir::arith::MulSIExtendedOp>(op)) {
    const mlir::Value zero = w.c64(0);
    high = w.sub(w.sub(high, w.pick(w.compare(P::slt, a, zero), d, zero)),
                 w.pick(w.compare(P::slt, d, zero), a, zero));
  }
  op->getResult(0).replaceAllUsesWith(w.mul(a, d));
  op->getResult(1).replaceAllUsesWith(high);
  op->erase();
}

// The float32 nearest to the unsigned 64-bit `value`, rounded once to nearest even. A value below 2^32 is the device's
// own i32 -> f32. Above, the high word's bit length n (1..32) names the top 32 bits of the value, `value >> n`; the n
// bits below them are jammed into bit 0 (a sticky bit, below the 8 bits a 32-bit word loses to a 24-bit significand,
// so it only ever breaks a tie), that word converts to f32 in one rounding, and 2^n scales it exactly.
mlir::Value nearestF32OfUnsigned(const WideOps& w, mlir::Value value) {
  using P = mlir::arith::CmpIPredicate;
  mlir::OpBuilder& b = w.b;
  const mlir::Type word = b.getI32Type();
  const mlir::Type f32 = b.getF32Type();
  const mlir::Value high = b.create<mlir::arith::TruncIOp>(w.loc, word, w.shru(value, w.c64(32)));
  const mlir::Value low = b.create<mlir::arith::TruncIOp>(w.loc, word, value);
  const mlir::Value highIsZero = w.compare(P::eq, high, w.c32(0));

  // The bit length of `high` by a binary search of 32-bit comparisons (math.ctlz has no 64-bit lowering and none is
  // needed here).
  mlir::Value remaining = high;
  mlir::Value length = w.c32(0);
  for (const int32_t step : {16, 8, 4, 2, 1}) {
    const mlir::Value reaches = w.compare(P::uge, remaining, w.c32(int32_t{1} << step));
    length = w.pick(reaches, w.add(length, w.c32(step)), length);
    remaining = w.pick(reaches, w.shru(remaining, w.c32(step)), remaining);
  }
  length = w.add(length, remaining);

  const mlir::Value amount = b.create<mlir::arith::ExtUIOp>(w.loc, b.getI64Type(), length);
  const mlir::Value window = w.shru(value, amount);
  const mlir::Value sticky = w.compare(P::ne, w.shl(window, amount), value);
  const mlir::Value jammed = w.bitOr(b.create<mlir::arith::TruncIOp>(w.loc, word, window),
                                     b.create<mlir::arith::ExtUIOp>(w.loc, word, sticky));
  const mlir::Value scale =
      b.create<mlir::arith::BitcastOp>(w.loc, f32, w.shl(w.add(w.c32(127), length), w.c32(23)));
  const mlir::Value scaled =
      b.create<mlir::arith::MulFOp>(w.loc, b.create<mlir::arith::UIToFPOp>(w.loc, f32, jammed), scale);
  const mlir::Value fromLow = b.create<mlir::arith::UIToFPOp>(w.loc, f32, low);
  return w.pick(highIsZero, fromLow, scaled);
}

// The float32 nearest to the signed 64-bit `value`: the magnitude's (INT64_MIN's 2^63 is exact unsigned) conversion,
// negated exactly.
mlir::Value nearestF32OfSigned(const WideOps& w, mlir::Value value) {
  const mlir::Value negative = w.compare(mlir::arith::CmpIPredicate::slt, value, w.c64(0));
  const mlir::Value magnitude = w.pick(negative, w.negate(value), value);
  const mlir::Value converted = nearestF32OfUnsigned(w, magnitude);
  return w.pick(negative, w.b.create<mlir::arith::NegFOp>(w.loc, converted), converted);
}

// The operations upstream's emulation cannot split (or splits inexactly), rewritten into i64 arithmetic it can.
void lowerWideIntegerOperations(mlir::ModuleOp module) {
  std::vector<mlir::Operation*> worklist;
  module.walk([&](mlir::Operation* op) {
    if (llvm::isa<mlir::arith::DivSIOp, mlir::arith::DivUIOp, mlir::arith::RemSIOp, mlir::arith::RemUIOp,
                  mlir::arith::MulUIExtendedOp, mlir::arith::MulSIExtendedOp>(op)) {
      if (isWideInteger(op->getResult(0).getType())) worklist.push_back(op);
    } else if (llvm::isa<mlir::arith::SIToFPOp, mlir::arith::UIToFPOp>(op)) {
      const mlir::Type result = op->getResult(0).getType();
      if (isWideInteger(op->getOperand(0).getType()) && (result.isF32() || result.isF16())) worklist.push_back(op);
    }
  });
  // Every division is decided on the module as it stands, before any operation is rewritten: the prover's analysis is
  // of these values. A rewrite replaces a result with an equal value, so a later decision made on the old value stands.
  // The prover is built only for a module that divides.
  std::optional<VulkanIndexRangeProver> prover;
  std::vector<char> provenNarrow(worklist.size(), 0);
  for (size_t i = 0; i < worklist.size(); ++i) {
    if (!llvm::isa<mlir::arith::DivSIOp, mlir::arith::DivUIOp, mlir::arith::RemSIOp, mlir::arith::RemUIOp>(worklist[i]))
      continue;
    if (!prover) prover.emplace(module.getOperation());
    provenNarrow[i] = prover->divisionFits32(worklist[i]) ? 1 : 0;
  }
  for (size_t i = 0; i < worklist.size(); ++i) {
    mlir::Operation* op = worklist[i];
    if (llvm::isa<mlir::arith::MulUIExtendedOp, mlir::arith::MulSIExtendedOp>(op)) {
      lowerMulExtended(op);
    } else if (llvm::isa<mlir::arith::SIToFPOp, mlir::arith::UIToFPOp>(op)) {
      mlir::OpBuilder b(op);
      const WideOps w{b, op->getLoc()};
      const mlir::Value source = op->getOperand(0);
      mlir::Value converted =
          llvm::isa<mlir::arith::SIToFPOp>(op) ? nearestF32OfSigned(w, source) : nearestF32OfUnsigned(w, source);
      // f16 is exact in f32 below 65520 and an infinity above it, so the one rounding to f16 of the f32 is the one
      // rounding of the integer.
      if (op->getResult(0).getType().isF16())
        converted = b.create<mlir::arith::TruncFOp>(op->getLoc(), b.getF16Type(), converted);
      op->getResult(0).replaceAllUsesWith(converted);
      op->erase();
    } else {
      mlir::Value replacement = divideWide(op, provenNarrow[i] != 0);
      op->getResult(0).replaceAllUsesWith(replacement);
      op->erase();
    }
  }
}

// A shift of an i64 by a runtime amount that may be 0: upstream's split computes its high word with a 32-bit shift by
// (32 - amount), which for an amount of 0 is a shift by 32 -- undefined in SPIR-V -- so the amount it sees is never 0
// (the operand itself is selected for that case). A constant amount is exact as it stands except 0, which is the
// operand.
void guardWideShifts(mlir::ModuleOp module) {
  std::vector<mlir::Operation*> shifts;
  module.walk([&](mlir::Operation* op) {
    if (!llvm::isa<mlir::arith::ShLIOp, mlir::arith::ShRUIOp, mlir::arith::ShRSIOp>(op)) return;
    if (isWideInteger(op->getResult(0).getType())) shifts.push_back(op);
  });
  for (mlir::Operation* op : shifts) {
    const mlir::Value value = op->getOperand(0);
    const mlir::Value amount = op->getOperand(1);
    llvm::APInt constant;
    if (mlir::matchPattern(amount, mlir::m_ConstantInt(&constant))) {
      if (constant.isZero()) {
        op->getResult(0).replaceAllUsesWith(value);
        op->erase();
      }
      continue;
    }
    mlir::OpBuilder b(op);
    const mlir::Location loc = op->getLoc();
    const WideOps w{b, loc};
    const mlir::Value isZero = w.compare(mlir::arith::CmpIPredicate::eq, amount, w.c64(0));
    const mlir::Value safe = w.pick(isZero, w.c64(1), amount);
    mlir::Value shifted;
    if (llvm::isa<mlir::arith::ShLIOp>(op)) {
      shifted = b.create<mlir::arith::ShLIOp>(loc, value, safe);
    } else if (llvm::isa<mlir::arith::ShRUIOp>(op)) {
      shifted = b.create<mlir::arith::ShRUIOp>(loc, value, safe);
    } else {
      shifted = b.create<mlir::arith::ShRSIOp>(loc, value, safe);
    }
    op->getResult(0).replaceAllUsesWith(w.pick(isZero, value, shifted));
    op->erase();
  }
}

// The wide-integer emulation of the i64 words: i64 -> vector<2xi32>, upstream's arith patterns plus the scf and
// function signature conversions that carry the loop and if results and the entry arguments. A memref<..xi64> (the
// retyped memref<..xf64>, an INT64 tensor, the element-offset table) becomes memref<..xvector<2xi32>>: the same bytes,
// low half first, with alloc/load/store converted; any other memref operation on such a buffer is reported by the
// conversion.
// A func.call / func.return carrying i64 words (VulkanSubnormalArithmeticPass's soft-arm functions, SoftArmFunctions)
// rebuilt over the converted values: the wide-integer conversion is 1:1 (i64 -> vector<2xi32>).
struct WideIntegerCallConversion : public mlir::OpConversionPattern<mlir::func::CallOp> {
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(mlir::func::CallOp call, OpAdaptor adaptor,
                                      mlir::ConversionPatternRewriter& rewriter) const override {
    llvm::SmallVector<mlir::Type, 2> results;
    if (mlir::failed(getTypeConverter()->convertTypes(call.getResultTypes(), results))) return mlir::failure();
    rewriter.replaceOpWithNewOp<mlir::func::CallOp>(call, call.getCallee(), results, adaptor.getOperands());
    return mlir::success();
  }
};

struct WideIntegerReturnConversion : public mlir::OpConversionPattern<mlir::func::ReturnOp> {
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(mlir::func::ReturnOp ret, OpAdaptor adaptor,
                                      mlir::ConversionPatternRewriter& rewriter) const override {
    rewriter.replaceOpWithNewOp<mlir::func::ReturnOp>(ret, adaptor.getOperands());
    return mlir::success();
  }
};

// An arith.bitcast with a 64-bit integer side on a target with Float64 but no Int64 (the subnormal arms' bitsOf /
// floatOf of a binary64, a row dispatch's word view of an f64): upstream's emulation has no bitcast pattern, so the
// converted vector<2xi32> is reinterpreted through a one-element f64 vector. The 64 bits are unchanged and the low
// word is component 0 (SPIR-V OpBitcast orders a vector's components from the least significant), the word order of
// the emulation's own i64 -> vector<2xi32> and of memref<..xvector<2xi32>>.
struct WideIntegerBitcastConversion : public mlir::OpConversionPattern<mlir::arith::BitcastOp> {
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(mlir::arith::BitcastOp cast, OpAdaptor adaptor,
                                      mlir::ConversionPatternRewriter& rewriter) const override {
    const mlir::Type result = getTypeConverter()->convertType(cast.getType());
    if (!result) return rewriter.notifyMatchFailure(cast, "result type has no wide-integer conversion");
    const mlir::Value source = adaptor.getIn();
    const mlir::Location loc = cast.getLoc();
    if (source.getType() == result) {
      rewriter.replaceOp(cast, source);
      return mlir::success();
    }
    if (auto words = llvm::dyn_cast<mlir::VectorType>(result); words && source.getType().isF64()) {
      const auto single = mlir::VectorType::get({1}, source.getType());
      const mlir::Value vector = rewriter.create<mlir::vector::FromElementsOp>(loc, single, mlir::ValueRange{source});
      rewriter.replaceOpWithNewOp<mlir::vector::BitCastOp>(cast, words, vector);
      return mlir::success();
    }
    if (llvm::isa<mlir::VectorType>(source.getType()) && result.isF64()) {
      const auto single = mlir::VectorType::get({1}, result);
      const mlir::Value vector = rewriter.create<mlir::vector::BitCastOp>(loc, single, source);
      rewriter.replaceOpWithNewOp<mlir::vector::ExtractOp>(cast, vector, llvm::ArrayRef<int64_t>{0});
      return mlir::success();
    }
    return rewriter.notifyMatchFailure(cast, "bitcast of a 64-bit integer to a type other than i64 or f64");
  }
};

bool applyWideIntegerConversion(mlir::ModuleOp module) {
  mlir::MLIRContext* context = module.getContext();
  mlir::arith::WideIntEmulationConverter converter(32);
  mlir::memref::populateMemRefWideIntEmulationConversions(converter);
  mlir::ConversionTarget target(*context);
  target.addDynamicallyLegalOp<mlir::func::FuncOp>([&converter](mlir::func::FuncOp function) {
    return converter.isSignatureLegal(function.getFunctionType()) && converter.isLegal(&function.getBody());
  });
  auto legal = [&converter](mlir::Operation* op) { return converter.isLegal(op); };
  target.addDynamicallyLegalDialect<mlir::arith::ArithDialect, mlir::math::MathDialect,
                                    mlir::memref::MemRefDialect>(legal);
  target.addDynamicallyLegalOp<mlir::func::CallOp, mlir::func::ReturnOp>(legal);
  target.addLegalDialect<mlir::vector::VectorDialect>();
  mlir::RewritePatternSet patterns(context);
  mlir::arith::populateArithWideIntEmulationPatterns(converter, patterns);
  mlir::memref::populateMemRefWideIntEmulationPatterns(converter, patterns);
  mlir::scf::populateSCFStructuralTypeConversionsAndLegality(converter, patterns, target);
  mlir::populateFunctionOpInterfaceTypeConversionPattern<mlir::func::FuncOp>(patterns, converter);
  patterns.add<WideIntegerCallConversion, WideIntegerReturnConversion, WideIntegerBitcastConversion>(converter,
                                                                                                    context);
  return mlir::succeeded(mlir::applyPartialConversion(module, target, std::move(patterns)));
}

// Every 64-bit integer of the module as its 32-bit word pair, exactly: the rewrites above, then the upstream split.
bool legalizeWideIntegers(mlir::ModuleOp module) {
  forwardWideRegisterTiles(module);
  if (!rejectWideVectors(module)) return false;
  lowerWideIntegerOperations(module);
  guardWideShifts(module);
  return applyWideIntegerConversion(module);
}

// Shared private func.func helpers for VulkanSoftFloat64Pass (analogous to SoftArmFunctions below).
// Outlining heavy IEEE-754 binary64 software operations into private module-level functions avoids
// duplicating 1,000-2,000 word-pair instructions at every call site AND prevents MLIR's
// GreedyPatternRewriteDriver::processWorklist -> wouldOpBeTriviallyDead from walking thousands of
// pure inlined arith/vector ops inside 0-result gpu.launch/scf.if regions in O(N^2) time.
class SoftFloat64Functions {
 public:
  SoftFloat64Functions(mlir::ModuleOp module, bool hasInt64)
      : module_(module), symbols_(module), hasInt64_(hasInt64) {}

  template <typename EmitFn>
  mlir::Value callI64(mlir::OpBuilder& callBuilder, mlir::Location loc, const std::string& key,
                      mlir::ValueRange operands, EmitFn&& emitBody) {
    mlir::func::FuncOp callee =
        getOrBuild(key, operands.size(), callBuilder.getI64Type(),
                   [&](SoftF64& s, mlir::OpBuilder&, mlir::Location, mlir::Block* entry) { return emitBody(s, entry); });
    return callBuilder.create<mlir::func::CallOp>(loc, callee, operands).getResult(0);
  }

  // Returns an i1 predicate via an i32 (0/1) helper result so SPIR-V function signatures stay
  // universal across Vulkan drivers (Broadcom V3D, NVIDIA, AMD, Mali, Lavapipe).
  template <typename EmitFn>
  mlir::Value callBool(mlir::OpBuilder& callBuilder, mlir::Location loc, const std::string& key,
                       mlir::ValueRange operands, EmitFn&& emitBody) {
    mlir::Type i32 = callBuilder.getI32Type();
    mlir::func::FuncOp callee =
        getOrBuild(key, operands.size(), i32,
                   [&](SoftF64& s, mlir::OpBuilder& fnBuilder, mlir::Location fnLoc, mlir::Block* entry) {
                     mlir::Value pred = emitBody(s, entry);
                     return fnBuilder.create<mlir::arith::ExtUIOp>(fnLoc, i32, pred).getResult();
                   });
    mlir::Value raw = callBuilder.create<mlir::func::CallOp>(loc, callee, operands).getResult(0);
    mlir::Value zero = callBuilder.create<mlir::arith::ConstantOp>(loc, callBuilder.getI32IntegerAttr(0));
    return callBuilder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, raw, zero);
  }

 private:
  template <typename EmitFn>
  mlir::func::FuncOp getOrBuild(const std::string& key, size_t arity, mlir::Type resultType, EmitFn&& emitBody) {
    auto found = functions_.find(key);
    if (found != functions_.end()) return found->second;
    mlir::MLIRContext* context = module_.getContext();
    const mlir::Location loc = module_.getLoc();
    mlir::OpBuilder fnBuilder(context);
    const mlir::IntegerType i64 = fnBuilder.getI64Type();
    const llvm::SmallVector<mlir::Type, 3> inputs(arity, i64);
    auto fn = mlir::func::FuncOp::create(loc, "__sd_softf64_" + key, fnBuilder.getFunctionType(inputs, {resultType}));
    fn.setPrivate();
    mlir::Block* entry = fn.addEntryBlock();
    fnBuilder.setInsertionPointToStart(entry);
    SoftF64 s(fnBuilder, loc, hasInt64_);
    mlir::Value result = emitBody(s, fnBuilder, loc, entry);
    fnBuilder.create<mlir::func::ReturnOp>(loc, result);
    symbols_.insert(fn);
    functions_.emplace(key, fn);
    return fn;
  }

  mlir::ModuleOp module_;
  mlir::SymbolTable symbols_;
  bool hasInt64_;
  std::map<std::string, mlir::func::FuncOp> functions_;
};

struct VulkanSoftFloat64Pass
    : public mlir::PassWrapper<VulkanSoftFloat64Pass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VulkanSoftFloat64Pass)

  explicit VulkanSoftFloat64Pass(bool deferWideInt = false) : deferWideInt_(deferWideInt) {}

  llvm::StringRef getArgument() const override { return "vulkan-soft-float64"; }
  llvm::StringRef getDescription() const override {
    return "Compute IEEE-754 binary64 exactly on integer words for a Vulkan target without the Float64 capability";
  }

  void getDependentDialects(mlir::DialectRegistry& registry) const override {
    registry.insert<mlir::arith::ArithDialect, mlir::math::MathDialect, mlir::scf::SCFDialect,
                    mlir::memref::MemRefDialect, mlir::func::FuncDialect, mlir::vector::VectorDialect>();
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    mlir::spirv::TargetEnv targetEnv(mlir::spirv::lookupTargetEnvOrDefault(module.getOperation()));
    // With hardware binary64 there is nothing to emulate.
    if (targetEnv.allows(mlir::spirv::Capability::Float64)) return;
    const bool hasInt64 = targetEnv.allows(mlir::spirv::Capability::Int64);

    // Classify every operation that bears f64, collecting the ones to replace in program order (before any value is
    // retyped: a comparison's operands are retyped, its i1 result never is). An operation this pass does not lower is
    // reported by name.
    bool valid = true;
    bool any = false;
    std::vector<mlir::Operation*> worklist;
    module.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation* op) {
      if (!bearsF64(op)) return;
      any = true;
      if (bearsShapedF64(op)) {
        op->emitOpError("holds a vector or tensor of f64: the soft-float binary64 lowering (VulkanSoftFloat64.cpp) "
                        "is scalar");
        valid = false;
        return;
      }
      if (isReplaced(op)) {
        worklist.push_back(op);
        return;
      }
      if (isRetyped(op)) return;
      op->emitOpError("on f64 has no soft-float binary64 lowering (VulkanSoftFloat64.cpp): the device has no "
                      "shaderFloat64 and this operation is not one the exact integer implementation covers");
      valid = false;
    });
    module.walk([&](mlir::Block* block) {
      for (mlir::BlockArgument argument : block->getArguments())
        if (isF64Like(argument.getType())) any = true;
    });
    if (!valid) {
      signalPassFailure();
      return;
    }
    if (!any) return;

    // Block arguments (function arguments, loop-carried values) and the results of the carrying operations become
    // i64 in place; every f64-computing operation is then replaced, in program order, by its integer sequence over
    // those retyped values.
    module.walk([&](mlir::Block* block) {
      for (mlir::BlockArgument argument : block->getArguments())
        if (isF64Like(argument.getType())) argument.setType(softType(argument.getType()));
    });
    module.walk([&](mlir::Operation* op) {
      if (!isRetyped(op)) return;
      for (mlir::OpResult result : op->getResults())
        if (isF64Like(result.getType())) result.setType(softType(result.getType()));
    });
    module.walk([&](mlir::func::FuncOp function) {
      llvm::SmallVector<mlir::Type, 4> inputs;
      for (mlir::Type type : function.getFunctionType().getInputs()) inputs.push_back(softType(type));
      llvm::SmallVector<mlir::Type, 2> results;
      for (mlir::Type type : function.getFunctionType().getResults()) results.push_back(softType(type));
      function.setType(mlir::FunctionType::get(function.getContext(), inputs, results));
    });

    SoftFloat64Functions helpers(module, hasInt64);
    for (mlir::Operation* op : worklist) {
      if (!lower(op, hasInt64, helpers)) {
        signalPassFailure();
        return;
      }
    }

    // Nothing f64 may remain.
    bool leftover = false;
    module.walk([&](mlir::Operation* op) {
      if (!bearsF64(op)) return;
      op->emitOpError("still holds an f64 value after the soft-float binary64 lowering");
      leftover = true;
    });
    if (leftover) {
      signalPassFailure();
      return;
    }

    if (!hasInt64 && !deferWideInt_ && !emulateWideIntegers(module)) signalPassFailure();
  }

  // The wide-integer legalization of the i64 words (legalizeWideIntegers above: the exact rewrites of what upstream
  // cannot split, then i64 -> vector<2xi32>, the scf and function signature conversions carrying the loop and if
  // results and the entry arguments). Also used by VulkanSubnormalArithmeticPass, whose soft arms compute on the same
  // i64 words, and by VulkanWideIntegerPass, which legalizes every other 64-bit integer of the module.
  static bool emulateWideIntegers(mlir::ModuleOp module) { return legalizeWideIntegers(module); }

 private:
  bool deferWideInt_ = false;
  // Replaces one f64-computing operation by its integer sequence. Every operand that was f64 is already the i64.
  static bool lower(mlir::Operation* op, bool hasInt64, SoftFloat64Functions& helpers) {
    for (mlir::Value operand : op->getOperands()) {
      if (operand.getType().isF64()) {
        op->emitOpError("has an f64 operand no soft-float lowering produced");
        return false;
      }
    }
    mlir::OpBuilder builder(op);
    const mlir::Location loc = op->getLoc();
    const bool outline = op->getParentOfType<mlir::gpu::GPUModuleOp>() == nullptr;
    SoftF64 s(builder, loc, hasInt64);
    mlir::Value replacement;

    if (auto constant = llvm::dyn_cast<mlir::arith::ConstantOp>(op)) {
      auto attribute = llvm::dyn_cast<mlir::FloatAttr>(constant.getValue());
      if (!attribute || !attribute.getType().isF64()) {
        op->emitOpError("has an f64 constant that is not a scalar float attribute");
        return false;
      }
      replacement = s.c(attribute.getValue().bitcastToAPInt().getZExtValue());
    } else if (llvm::isa<mlir::arith::AddFOp>(op)) {
      replacement = outline ? helpers.callI64(builder, loc, "add", {op->getOperand(0), op->getOperand(1)},
                                              [](SoftF64& fn, mlir::Block* e) { return fn.add(e->getArgument(0), e->getArgument(1)); })
                            : s.add(op->getOperand(0), op->getOperand(1));
    } else if (llvm::isa<mlir::arith::SubFOp>(op)) {
      replacement = outline ? helpers.callI64(builder, loc, "sub", {op->getOperand(0), op->getOperand(1)},
                                              [](SoftF64& fn, mlir::Block* e) { return fn.sub(e->getArgument(0), e->getArgument(1)); })
                            : s.sub(op->getOperand(0), op->getOperand(1));
    } else if (llvm::isa<mlir::arith::MulFOp>(op)) {
      replacement = outline ? helpers.callI64(builder, loc, "mul", {op->getOperand(0), op->getOperand(1)},
                                              [](SoftF64& fn, mlir::Block* e) { return fn.mul(e->getArgument(0), e->getArgument(1)); })
                            : s.mul(op->getOperand(0), op->getOperand(1));
    } else if (llvm::isa<mlir::arith::DivFOp>(op)) {
      replacement = outline ? helpers.callI64(builder, loc, "div", {op->getOperand(0), op->getOperand(1)},
                                              [](SoftF64& fn, mlir::Block* e) { return fn.div(e->getArgument(0), e->getArgument(1)); })
                            : s.div(op->getOperand(0), op->getOperand(1));
    } else if (llvm::isa<mlir::arith::NegFOp>(op)) {
      replacement = s.negf(op->getOperand(0));
    } else if (auto compare = llvm::dyn_cast<mlir::arith::CmpFOp>(op)) {
      const mlir::arith::CmpFPredicate pred = compare.getPredicate();
      replacement = outline
                        ? helpers.callBool(builder, loc, "cmp_" + std::to_string(static_cast<int>(pred)),
                                           {op->getOperand(0), op->getOperand(1)},
                                           [pred](SoftF64& fn, mlir::Block* e) {
                                             return fn.compare(pred, e->getArgument(0), e->getArgument(1));
                                           })
                        : s.compare(pred, op->getOperand(0), op->getOperand(1));
    } else if (llvm::isa<mlir::arith::ExtFOp>(op)) {
      // The source goes through binary32 (exact for f16 and bf16, and legalized by the pipeline's own f16/bf16 passes),
      // so no 16-bit integer type, which needs its own SPIR-V capability, is ever introduced.
      mlir::Type source = op->getOperand(0).getType();
      mlir::Value single = op->getOperand(0);
      if (source.isF16() || source.isBF16()) {
        single = builder.create<mlir::arith::ExtFOp>(loc, builder.getF32Type(), single);
      } else if (!source.isF32()) {
        op->emitOpError("extends from a type other than f16, bf16 or f32");
        return false;
      }
      mlir::Value word = builder.create<mlir::arith::BitcastOp>(loc, builder.getI32Type(), single);
      mlir::Value pattern = builder.create<mlir::arith::ExtUIOp>(loc, builder.getI64Type(), word);
      replacement = outline ? helpers.callI64(builder, loc, "extend_f32", {pattern},
                                              [](SoftF64& fn, mlir::Block* e) { return fn.extend(e->getArgument(0), kF32); })
                            : s.extend(pattern, kF32);
    } else if (auto truncate = llvm::dyn_cast<mlir::arith::TruncFOp>(op)) {
      if (truncate.getRoundingmode().has_value() &&
          *truncate.getRoundingmode() != mlir::arith::RoundingMode::to_nearest_even) {
        op->emitOpError("truncates f64 with a rounding mode other than to-nearest-even");
        return false;
      }
      mlir::Type target = op->getResult(0).getType();
      if (target.isF32()) {
        mlir::Value pattern = outline
                                  ? helpers.callI64(builder, loc, "narrow_f32", {op->getOperand(0)},
                                                    [](SoftF64& fn, mlir::Block* e) { return fn.narrow(e->getArgument(0), kF32); })
                                  : s.narrow(op->getOperand(0), kF32);
        mlir::Value word = builder.create<mlir::arith::TruncIOp>(loc, builder.getI32Type(), pattern);
        replacement = builder.create<mlir::arith::BitcastOp>(loc, target, word);
      } else if (target.isF16() || target.isBF16()) {
        // Rounded once, straight from binary64, to the narrow format (never through binary32: that would round
        // twice). The narrow value is then widened exactly to binary32 bits and returned through an exact truncf, so
        // no 16-bit integer type appears.
        const Format format = target.isF16() ? kF16 : kBF16;
        const std::string key = target.isF16() ? "narrow_f16_as_f32" : "narrow_bf16_as_f32";
        mlir::Value single = outline ? helpers.callI64(builder, loc, key, {op->getOperand(0)},
                                                       [format](SoftF64& fn, mlir::Block* e) {
                                                         mlir::Value narrow = fn.narrow(e->getArgument(0), format);
                                                         return fn.narrow(fn.extend(narrow, format), kF32);
                                                       })
                                     : s.narrow(s.extend(s.narrow(op->getOperand(0), format), format), kF32);
        mlir::Value word = builder.create<mlir::arith::TruncIOp>(loc, builder.getI32Type(), single);
        mlir::Value exact = builder.create<mlir::arith::BitcastOp>(loc, builder.getF32Type(), word);
        replacement = builder.create<mlir::arith::TruncFOp>(loc, target, exact);
      } else {
        op->emitOpError("truncates f64 to a type other than f16, bf16 or f32");
        return false;
      }
    } else if (llvm::isa<mlir::arith::SIToFPOp, mlir::arith::UIToFPOp>(op)) {
      auto source = llvm::dyn_cast<mlir::IntegerType>(op->getOperand(0).getType());
      if (!source || source.getWidth() > 64) {
        op->emitOpError("converts from an integer type wider than i64");
        return false;
      }
      const bool isSigned = llvm::isa<mlir::arith::SIToFPOp>(op);
      mlir::Value word = op->getOperand(0);
      if (source.getWidth() < 64) {
        word = isSigned ? mlir::Value(builder.create<mlir::arith::ExtSIOp>(loc, builder.getI64Type(), word))
                        : mlir::Value(builder.create<mlir::arith::ExtUIOp>(loc, builder.getI64Type(), word));
      }
      replacement = outline ? helpers.callI64(builder, loc, isSigned ? "from_si64" : "from_ui64", {word},
                                              [isSigned](SoftF64& fn, mlir::Block* e) {
                                                return fn.fromInteger(e->getArgument(0), isSigned);
                                              })
                            : s.fromInteger(word, isSigned);
    } else if (llvm::isa<mlir::arith::FPToSIOp, mlir::arith::FPToUIOp>(op)) {
      auto target = llvm::dyn_cast<mlir::IntegerType>(op->getResult(0).getType());
      if (!target || target.getWidth() > 64) {
        op->emitOpError("converts to an integer type wider than i64");
        return false;
      }
      const int width = static_cast<int>(target.getWidth());
      const bool isSigned = llvm::isa<mlir::arith::FPToSIOp>(op);
      const std::string key = (isSigned ? "to_si" : "to_ui") + std::to_string(width);
      mlir::Value word = outline ? helpers.callI64(builder, loc, key, {op->getOperand(0)},
                                                   [width, isSigned](SoftF64& fn, mlir::Block* e) {
                                                     return fn.toInteger(e->getArgument(0), width, isSigned);
                                                   })
                                 : s.toInteger(op->getOperand(0), width, isSigned);
      replacement = target.getWidth() < 64
                        ? mlir::Value(builder.create<mlir::arith::TruncIOp>(loc, target, word))
                        : word;
    } else if (llvm::isa<mlir::arith::BitcastOp>(op)) {
      // f64 <-> i64: the word already is the bit pattern (the operand is the lowered i64 either way; the result type
      // is still the original f64 or i64)
      mlir::Type from = op->getOperand(0).getType();
      mlir::Type to = op->getResult(0).getType();
      if (!(from.isInteger(64) && (to.isInteger(64) || to.isF64()))) {
        op->emitOpError("bitcasts f64 to or from a type other than i64");
        return false;
      }
      replacement = op->getOperand(0);
    } else if (llvm::isa<mlir::arith::MaximumFOp>(op)) {
      replacement = outline ? helpers.callI64(builder, loc, "max_nan", {op->getOperand(0), op->getOperand(1)},
                                              [](SoftF64& fn, mlir::Block* e) {
                                                return fn.maxMin(e->getArgument(0), e->getArgument(1), true, true);
                                              })
                            : s.maxMin(op->getOperand(0), op->getOperand(1), /*maximum=*/true, /*propagateNaN=*/true);
    } else if (llvm::isa<mlir::arith::MinimumFOp>(op)) {
      replacement = outline ? helpers.callI64(builder, loc, "min_nan", {op->getOperand(0), op->getOperand(1)},
                                              [](SoftF64& fn, mlir::Block* e) {
                                                return fn.maxMin(e->getArgument(0), e->getArgument(1), false, true);
                                              })
                            : s.maxMin(op->getOperand(0), op->getOperand(1), /*maximum=*/false, /*propagateNaN=*/true);
    } else if (llvm::isa<mlir::arith::MaxNumFOp>(op)) {
      replacement = outline ? helpers.callI64(builder, loc, "max_num", {op->getOperand(0), op->getOperand(1)},
                                              [](SoftF64& fn, mlir::Block* e) {
                                                return fn.maxMin(e->getArgument(0), e->getArgument(1), true, false);
                                              })
                            : s.maxMin(op->getOperand(0), op->getOperand(1), /*maximum=*/true, /*propagateNaN=*/false);
    } else if (llvm::isa<mlir::arith::MinNumFOp>(op)) {
      replacement = outline ? helpers.callI64(builder, loc, "min_num", {op->getOperand(0), op->getOperand(1)},
                                              [](SoftF64& fn, mlir::Block* e) {
                                                return fn.maxMin(e->getArgument(0), e->getArgument(1), false, false);
                                              })
                            : s.maxMin(op->getOperand(0), op->getOperand(1), /*maximum=*/false, /*propagateNaN=*/false);
    } else if (llvm::isa<mlir::math::FmaOp>(op)) {
      replacement = outline ? helpers.callI64(builder, loc, "fma",
                                              {op->getOperand(0), op->getOperand(1), op->getOperand(2)},
                                              [](SoftF64& fn, mlir::Block* e) {
                                                return fn.fma(e->getArgument(0), e->getArgument(1), e->getArgument(2));
                                              })
                            : s.fma(op->getOperand(0), op->getOperand(1), op->getOperand(2));
    } else if (llvm::isa<mlir::math::SqrtOp>(op)) {
      replacement = outline ? helpers.callI64(builder, loc, "sqrt", {op->getOperand(0)},
                                              [](SoftF64& fn, mlir::Block* e) { return fn.sqrt(e->getArgument(0)); })
                            : s.sqrt(op->getOperand(0));
    } else if (llvm::isa<mlir::math::RsqrtOp>(op)) {
      replacement = outline ? helpers.callI64(builder, loc, "rsqrt", {op->getOperand(0)},
                                              [](SoftF64& fn, mlir::Block* e) { return fn.rsqrt(e->getArgument(0)); })
                            : s.rsqrt(op->getOperand(0));
    } else if (llvm::isa<mlir::math::FloorOp>(op)) {
      replacement = outline ? helpers.callI64(builder, loc, "floor", {op->getOperand(0)},
                                              [](SoftF64& fn, mlir::Block* e) {
                                                return fn.roundIntegral(e->getArgument(0), IntegralMode::FLOOR);
                                              })
                            : s.roundIntegral(op->getOperand(0), IntegralMode::FLOOR);
    } else if (llvm::isa<mlir::math::CeilOp>(op)) {
      replacement = outline ? helpers.callI64(builder, loc, "ceil", {op->getOperand(0)},
                                              [](SoftF64& fn, mlir::Block* e) {
                                                return fn.roundIntegral(e->getArgument(0), IntegralMode::CEIL);
                                              })
                            : s.roundIntegral(op->getOperand(0), IntegralMode::CEIL);
    } else if (llvm::isa<mlir::math::RoundOp>(op)) {
      replacement = outline ? helpers.callI64(builder, loc, "round_away", {op->getOperand(0)},
                                              [](SoftF64& fn, mlir::Block* e) {
                                                return fn.roundIntegral(e->getArgument(0), IntegralMode::ROUND_AWAY);
                                              })
                            : s.roundIntegral(op->getOperand(0), IntegralMode::ROUND_AWAY);
    } else if (llvm::isa<mlir::math::RoundEvenOp>(op)) {
      replacement = outline ? helpers.callI64(builder, loc, "round_even", {op->getOperand(0)},
                                              [](SoftF64& fn, mlir::Block* e) {
                                                return fn.roundIntegral(e->getArgument(0), IntegralMode::ROUND_EVEN);
                                              })
                            : s.roundIntegral(op->getOperand(0), IntegralMode::ROUND_EVEN);
    } else if (llvm::isa<mlir::math::TruncOp>(op)) {
      replacement = outline ? helpers.callI64(builder, loc, "trunc", {op->getOperand(0)},
                                              [](SoftF64& fn, mlir::Block* e) {
                                                return fn.roundIntegral(e->getArgument(0), IntegralMode::TRUNC);
                                              })
                            : s.roundIntegral(op->getOperand(0), IntegralMode::TRUNC);
    } else if (llvm::isa<mlir::math::AbsFOp>(op)) {
      replacement = s.absf(op->getOperand(0));
    } else if (llvm::isa<mlir::math::CopySignOp>(op)) {
      replacement = s.copysign(op->getOperand(0), op->getOperand(1));
    } else if (llvm::isa<mlir::math::IsNaNOp>(op)) {
      replacement = s.isNaN(op->getOperand(0));
    } else if (llvm::isa<mlir::math::IsInfOp>(op)) {
      replacement = s.isInf(op->getOperand(0));
    } else if (llvm::isa<mlir::math::IsFiniteOp>(op)) {
      replacement = s.isFinite(op->getOperand(0));
    } else {
      op->emitOpError("on f64 has no soft-float binary64 lowering (VulkanSoftFloat64.cpp)");
      return false;
    }
    op->getResult(0).replaceAllUsesWith(replacement);
    op->erase();
    return true;
  }
};

// ── exact gradual underflow on a device that flushes float subnormals (ADR-0177 amendment) ──────────────────────
//
// A device whose float controls do not preserve a width's subnormals (VkPhysicalDeviceFloatControlsProperties'
// shaderDenormPreserveFloat16/32/64 false; the RTX 4090 preserves f16 only) may read a subnormal operand of +, -, *,
// /, fma, sqrt, neg, abs, a comparison, min/max or floor/ceil/round/trunc as a zero of the same sign, and round a
// subnormal result to one. Native's IEEE result keeps them (gradual underflow), and the user's decision is that every
// device returns native's result: the backend lowering handles it, never admission. This pass rewrites every such
// operation of a flushing width:
//   +, -, *, /, fma, sqrt, rsqrt   scf.if (an integer test on the operand bit patterns) { a call of the module's one
//                                  function for that operation and format (SoftArmFunctions): SoftFloat32 on the
//                                  operands' own 32-bit patterns for binary32 / binary16, SoftFloat64 for binary64;
//                                  one rounding to the operand's format: round to nearest even, gradual underflow
//                                  included } else { the original operation }. The result crosses the branch as
//                                  the integer bit pattern, so no float instruction (a select) touches it. The
//                                  test admits only operands for which the hardware result could differ: add/sub
//                                  when both magnitudes are below 2^(fraction + 3 - bias) (a larger operand makes
//                                  the exact result's spacing at least the smallest normal, and a subnormal partner
//                                  of it lies below a quarter of its ulp, so it cannot change the rounding); mul,
//                                  div, fma, sqrt, rsqrt when any operand is subnormal, or when the exponents of
//                                  normal operands put the product / quotient (fma: the product's 2 * (fraction + 1)
//                                  bit spacing) below the smallest normal.
//   neg, abs, copysign             one integer operation on the sign bit.
//   cmpf, maximumf/minimumf/       decided on the bit patterns (SoftF64::compare / maxMin at the format).
//   maxnumf/minnumf
//   floor, ceil, round,            the hardware result, except for a subnormal operand: -1 / -0 / +0 / +1 by sign
//   roundeven, trunc               and mode.
// Conversions have their own legalizations (MlirFloatWiden, MlirHalfWiden, MlirSubnormalNarrow.h), and the central
// walk already decides the lanes' own comparisons on bit patterns. Transcendentals the device computes with GLSL.std.450
// instructions (exp2, log2, sin, ...) are not rewritten here: their subnormal operands and results stay covered by
// the declared FloatEnvironment fact and widenDeterminateUnderflowGraph until ADR-0179's shared compositions replace
// them with the arithmetic above.

// The format an operation of float `type` computes in, when `type` is one of the flushing widths (bit 0x1 f16, 0x2
// f32, 0x4 f64, the DenormPreserve bits a device does NOT have).
std::optional<Format> flushingFormat(mlir::Type type, uint8_t widths) {
  if (type.isF16() && (widths & 0x1u) != 0) return kF16;
  if (type.isF32() && (widths & 0x2u) != 0) return kF32;
  if (type.isF64() && (widths & 0x4u) != 0) return kF64;
  return std::nullopt;
}

bool readsSubnormals(mlir::Operation* op) {
  return llvm::isa<mlir::arith::AddFOp, mlir::arith::SubFOp, mlir::arith::MulFOp, mlir::arith::DivFOp,
                   mlir::arith::NegFOp, mlir::arith::CmpFOp, mlir::arith::MaximumFOp, mlir::arith::MinimumFOp,
                   mlir::arith::MaxNumFOp, mlir::arith::MinNumFOp, mlir::math::FmaOp, mlir::math::SqrtOp,
                   mlir::math::RsqrtOp, mlir::math::FloorOp, mlir::math::CeilOp, mlir::math::RoundOp,
                   mlir::math::RoundEvenOp, mlir::math::TruncOp, mlir::math::AbsFOp, mlir::math::CopySignOp,
                   mlir::spirv::DotOp>(op);
}

// The float type an operation computes in: a comparison's operand type, every other operation's result type.
mlir::Type computeTypeOf(mlir::Operation* op) {
  if (llvm::isa<mlir::arith::CmpFOp>(op)) return op->getOperand(0).getType();
  return op->getResult(0).getType();
}

// The soft arm of a guarded operation: the SoftF64 computation its scf.if takes when the hardware result could differ.
enum class SoftArm { ADD, SUB, MUL, DIV, FMA, SQRT, RSQRT };

// Each soft arm is defined ONCE per module, per (arm, format), as a private function every guarded operation of that
// kind calls. An arm is many integer operations (unpack, align, normalize, round/pack; a counted loop for div and
// sqrt), while the guard that selects it is a few: inlined at every operation, the arms multiplied a module's size by
// that factor, and a FLOAT32 polygamma kernel (thousands of float operations, ten composed pow/log) reached 200k SPIR-V
// instructions and about 90 s of MLIR passes per module. The functions are created at the top of the module; GPU
// outlining (KernelOutlining.cpp) clones every symbol a kernel references into its gpu.module, and
// SpirvModuleCompiler::addGpuToSpirvPasses's KernelCalleeToSpirvPass lowers them to spirv.func and their calls to
// spirv.FunctionCall ahead of GPUToSPIRV, which has no func.func pattern of its own. A device compiler still inlines
// every call, so an arm's size is paid once per call site at pipeline creation.
// No arm computes on a native 64-bit integer, on any target, with no device key. NVIDIA 570.144 (driver 0x8ea40000, RTX
// 4090 and RTX 3070 Ti alike) executes valid SPIR-V on native i64 wrongly in kernel context (spirv-val clean; no
// OpUndef/OpPhi/Function variable reads an undefined value; no variable shift reaches 64): a narrow-range i64
// OpISub/OpSelect returns the right low word and a garbage high word, e.g. ISub of (0x37a, 0) and (0, 0) gave (0x37a,
// 0xffffff80) where llvmpipe gave (0x37a, 0). The faulting op moves with the surrounding code and the garbage depends on
// the lane, so no single op can be legalized; the same helper in isolation is exact. Effect: avgpool2d_bp FLOAT 8/64,
// BFLOAT16 5/64 wrong (ADR-0194 Vulkan leg). Evidence, minimal module and value table: incident INC-5aa1d237ab5e.
//   binary32 / binary16  SoftFloat32 on the operands' own patterns in native 32-bit words: (i32, ...) -> i32, the
//                        pattern zero-extended. Its significand product is one arith.mului_extended and no step needs
//                        a wider integer, so the arm is native 32-bit arithmetic on every device. (Before, these arms
//                        extended to binary64 and ran SoftFloat64 on word pairs: about 1,200 instructions an arm, which
//                        the driver inlined 1,553 times into pnormpool2d_bp FLOAT for a 255 s pipeline compile.)
//   binary64             SoftFloat64 on (low, high) 32-bit word pairs (TypeLegalization::INT64_WORD_PAIR), built in a
//                        scratch module, legalized there by legalizeWideIntegers (the exact split of the module-wide
//                        legalization) and moved into this module: a vector<2xi32> per operand and for the result.
// The cost lands only on subnormal operands; the guards around the calls and the kernel's main-body 64-bit integers
// stay native.
class SoftArmFunctions {
 public:
  explicit SoftArmFunctions(mlir::ModuleOp module) : module_(module), symbols_(module) {}

  mlir::func::FuncOp get(SoftArm arm, const Format& fmt) {
    const std::pair<int, unsigned> key{static_cast<int>(arm), static_cast<unsigned>(fmt.width())};
    auto found = functions_.find(key);
    if (found != functions_.end()) return found->second;
    mlir::func::FuncOp built = fmt.isBinary64() ? buildWordPair(arm, fmt) : buildWord32(arm, fmt);
    if (!built) return {};
    // Inserts at the end of the module and renames on a collision, so the arm never shadows a symbol of the module.
    symbols_.insert(built);
    functions_.emplace(key, built);
    return built;
  }

 private:
  static unsigned arityOf(SoftArm arm) {
    return arm == SoftArm::FMA ? 3u : (arm == SoftArm::SQRT || arm == SoftArm::RSQRT) ? 1u : 2u;
  }
  static std::string nameFor(SoftArm arm, const Format& fmt) {
    return std::string("__sd_subnormal_") + nameOf(arm) + "_f" + std::to_string(fmt.width());
  }

  // A binary32 / binary16 arm: SoftFloat32 on native 32-bit words, (i32, ...) -> i32, built unlinked for get() to
  // insert. Nothing in it is a 64-bit integer, so it needs no legalization on any target.
  mlir::func::FuncOp buildWord32(SoftArm arm, const Format& fmt) {
    if (!SoftF32::fits(fmt)) {
      module_.emitError("the soft-float arm '" + nameFor(arm, fmt) + "' names a format SoftFloat32 does not compute");
      return {};
    }
    mlir::MLIRContext* context = module_.getContext();
    const mlir::Location loc = module_.getLoc();
    mlir::OpBuilder builder(context);
    const mlir::IntegerType i32 = builder.getI32Type();
    const llvm::SmallVector<mlir::Type, 3> inputs(arityOf(arm), i32);
    auto function = mlir::func::FuncOp::create(loc, nameFor(arm, fmt), builder.getFunctionType(inputs, {i32}));
    function.setPrivate();
    mlir::Block* entry = function.addEntryBlock();
    builder.setInsertionPointToStart(entry);
    SoftF32 s(builder, loc);
    auto operand = [&](unsigned at) { return mlir::Value(entry->getArgument(at)); };
    mlir::Value bits;
    switch (arm) {
      case SoftArm::ADD: bits = s.add(operand(0), operand(1), fmt); break;
      case SoftArm::SUB: bits = s.sub(operand(0), operand(1), fmt); break;
      case SoftArm::MUL: bits = s.mul(operand(0), operand(1), fmt); break;
      case SoftArm::DIV: bits = s.div(operand(0), operand(1), fmt); break;
      case SoftArm::FMA: bits = s.fma(operand(0), operand(1), operand(2), fmt); break;
      case SoftArm::SQRT: bits = s.sqrt(operand(0), fmt); break;
      case SoftArm::RSQRT: bits = s.rsqrt(operand(0), fmt); break;
    }
    builder.create<mlir::func::ReturnOp>(loc, bits);
    return function;
  }

  // A binary64 arm: SoftFloat64 legalized to word pairs in a scratch module, returned unlinked for get() to insert.
  // SoftFloat64's arithmetic rounds into binary64 only; every narrower format's arm is buildWord32's.
  mlir::func::FuncOp buildWordPair(SoftArm arm, const Format& fmt) {
    if (!fmt.isBinary64()) {
      module_.emitError("the soft-float arm '" + nameFor(arm, fmt) +
                        "' is not binary64: SoftFloat64 arms round into binary64 only, narrower formats are SoftFloat32's");
      return {};
    }
    mlir::MLIRContext* context = module_.getContext();
    const mlir::Location loc = module_.getLoc();
    mlir::OpBuilder builder(context);
    mlir::OwningOpRef<mlir::ModuleOp> scratch = mlir::ModuleOp::create(loc);
    builder.setInsertionPointToEnd(scratch->getBody());
    const mlir::IntegerType i64 = builder.getI64Type();
    const llvm::SmallVector<mlir::Type, 3> inputs(arityOf(arm), i64);
    const std::string name = nameFor(arm, fmt);
    auto function = builder.create<mlir::func::FuncOp>(loc, name, builder.getFunctionType(inputs, {i64}));
    function.setPrivate();

    mlir::Block* entry = function.addEntryBlock();
    builder.setInsertionPointToStart(entry);
    // Built for the word pair: a variable shift amount never reaches the emulation as zero (MlirWordPrims::shift).
    SoftF64 s(builder, loc, /*hasInt64=*/false);
    auto operand = [&](unsigned at) { return mlir::Value(entry->getArgument(at)); };
    mlir::Value bits;
    switch (arm) {
      case SoftArm::ADD: bits = s.add(operand(0), operand(1)); break;
      case SoftArm::SUB: bits = s.sub(operand(0), operand(1)); break;
      case SoftArm::MUL: bits = s.mul(operand(0), operand(1)); break;
      case SoftArm::DIV: bits = s.div(operand(0), operand(1)); break;
      case SoftArm::FMA: bits = s.fma(operand(0), operand(1), operand(2)); break;
      case SoftArm::SQRT: bits = s.sqrt(operand(0)); break;
      case SoftArm::RSQRT: bits = s.rsqrt(operand(0)); break;
    }
    builder.create<mlir::func::ReturnOp>(loc, bits);

    if (!legalizeWideIntegers(*scratch)) {
      module_.emitError("the soft-float arm '" + name +
                        "' has no 32-bit word-pair legalization (VulkanSoftFloat64.cpp legalizeWideIntegers)");
      return {};
    }
    mlir::func::FuncOp legalized = scratch->lookupSymbol<mlir::func::FuncOp>(name);
    if (!legalized) {
      module_.emitError("the soft-float arm '" + name + "' is missing after its word-pair legalization");
      return {};
    }
    legalized->remove();
    return legalized;
  }

  static const char* nameOf(SoftArm arm) {
    switch (arm) {
      case SoftArm::ADD: return "add";
      case SoftArm::SUB: return "sub";
      case SoftArm::MUL: return "mul";
      case SoftArm::DIV: return "div";
      case SoftArm::FMA: return "fma";
      case SoftArm::SQRT: return "sqrt";
      case SoftArm::RSQRT: return "rsqrt";
    }
    return "arm";
  }

  mlir::ModuleOp module_;
  mlir::SymbolTable symbols_;
  std::map<std::pair<int, unsigned>, mlir::func::FuncOp> functions_;
};

// One operation of a flushing width, rewritten at its own position.
class SubnormalRewrite {
 public:
  using V = mlir::Value;

  SubnormalRewrite(mlir::OpBuilder& builder, mlir::Operation* op, Format format, bool hasInt64,
                   SoftArmFunctions& softArms)
      : s(builder, op->getLoc(), hasInt64),
        b(builder),
        loc(op->getLoc()),
        fmt(format),
        floatType(computeTypeOf(op)),
        word(builder.getIntegerType(format.width())),
        arms(softArms) {}

  SoftF64 s;

  // A float operand's bit pattern, zero-extended into an i64 word (data movement: never flushed)
  V bitsOf(V value) {
    V native = b.create<mlir::arith::BitcastOp>(loc, word, value);
    if (fmt.width() == 64) return native;
    return b.create<mlir::arith::ExtUIOp>(loc, b.getI64Type(), native);
  }
  // `fmt`'s pattern in the low bits of an i64 word as the native-width integer, and as the float
  V nativeOf(V bits) {
    if (fmt.width() == 64) return bits;
    return b.create<mlir::arith::TruncIOp>(loc, word, bits);
  }
  V floatOf(V bits) { return b.create<mlir::arith::BitcastOp>(loc, floatType, nativeOf(bits)); }

  V exponent(V bits) {
    return s.And(s.Shru(bits, s.c(static_cast<uint64_t>(fmt.fraction))), s.c(fmt.maxExponent()));
  }
  V magnitude(V bits) { return s.And(bits, s.c(fmt.magnitude())); }
  V subnormal(V bits) { return s.bAnd(s.Eq(exponent(bits), s.c(0)), s.Ne(magnitude(bits), s.c(0))); }
  V normal(V bits) {
    V e = exponent(bits);
    return s.bAnd(s.Ne(e, s.c(0)), s.Ne(e, s.c(fmt.maxExponent())));
  }

  // An i64 bit pattern as the vector<2xi32> word pair of the wide-integer emulation: the low word is component 0
  // (EmulateWideInt.cpp constructResultVector {low, high}), and the inverse.
  V wordPair(V bits) {
    const mlir::IntegerType i32 = b.getI32Type();
    V low = b.create<mlir::arith::TruncIOp>(loc, i32, bits);
    V high = b.create<mlir::arith::TruncIOp>(loc, i32, b.create<mlir::arith::ShRUIOp>(loc, bits, s.c(32)));
    return b.create<mlir::vector::FromElementsOp>(loc, mlir::VectorType::get({2}, i32), mlir::ValueRange{low, high});
  }
  // An i64 bit pattern of a binary32 / binary16 value as the i32 word a SoftFloat32 arm takes (the pattern stays
  // zero-extended)
  V word32(V bits) { return b.create<mlir::arith::TruncIOp>(loc, b.getI32Type(), bits); }
  V fromWordPair(V words) {
    const mlir::IntegerType i64 = b.getI64Type();
    V low = b.create<mlir::arith::ExtUIOp>(
        loc, i64, b.create<mlir::vector::ExtractOp>(loc, words, llvm::ArrayRef<int64_t>{0}));
    V high = b.create<mlir::arith::ExtUIOp>(
        loc, i64, b.create<mlir::vector::ExtractOp>(loc, words, llvm::ArrayRef<int64_t>{1}));
    return b.create<mlir::arith::OrIOp>(loc, b.create<mlir::arith::ShLIOp>(loc, high, s.c(32)), low);
  }

  // scf.if (predicate) { the module's `arm` function on the operands' bits } else { the original operation }, joined
  // as the integer bit pattern
  V guarded(mlir::Operation* op, V predicate, SoftArm arm, std::initializer_list<V> operandBits) {
    mlir::func::FuncOp function = arms.get(arm, fmt);
    if (!function) return {};
    auto branch = b.create<mlir::scf::IfOp>(loc, mlir::TypeRange{word}, predicate, true);
    {
      mlir::OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(branch.thenBlock());
      // A binary32 / binary16 arm takes each operand's pattern as an i32 word and returns one; a binary64 arm takes
      // and returns the (low, high) 32-bit word pair (SoftArmFunctions).
      const bool word32Arm = !fmt.isBinary64();
      llvm::SmallVector<V, 3> words;
      for (V bits : operandBits) words.push_back(word32Arm ? word32(bits) : wordPair(bits));
      auto call = b.create<mlir::func::CallOp>(loc, function, mlir::ValueRange(words));
      V result = call.getResult(0);
      if (fmt.width() == 64) result = fromWordPair(result);
      if (word32Arm && fmt.width() < 32) result = b.create<mlir::arith::TruncIOp>(loc, word, result);
      b.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{result});
    }
    {
      mlir::OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(branch.elseBlock());
      mlir::Operation* hardware = b.clone(*op);
      V native = b.create<mlir::arith::BitcastOp>(loc, word, hardware->getResult(0));
      b.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{native});
    }
    return b.create<mlir::arith::BitcastOp>(loc, floatType, branch.getResult(0));
  }

  // The rewritten value of `op` (its one result)
  V rewrite(mlir::Operation* op) {
    auto operand = [&](unsigned at) { return bitsOf(op->getOperand(at)); };
    const uint64_t bias = static_cast<uint64_t>(fmt.bias());

    if (llvm::isa<mlir::arith::AddFOp, mlir::arith::SubFOp>(op)) {
      const bool subtract = llvm::isa<mlir::arith::SubFOp>(op);
      V x = operand(0), y = operand(1);
      V limit = s.c(static_cast<uint64_t>(fmt.fraction + 3) << fmt.fraction);
      V tiny = s.bAnd(s.Ult(magnitude(x), limit), s.Ult(magnitude(y), limit));
      V bothZero = s.Eq(s.Or(magnitude(x), magnitude(y)), s.c(0));
      return guarded(op, s.bAnd(tiny, s.bNot(bothZero)), subtract ? SoftArm::SUB : SoftArm::ADD, {x, y});
    }
    if (llvm::isa<mlir::arith::MulFOp>(op)) {
      V x = operand(0), y = operand(1);
      V small = s.bAnd(s.bAnd(normal(x), normal(y)), s.Ult(s.Add(exponent(x), exponent(y)), s.c(bias + 2)));
      V predicate = s.bOr(s.bOr(subnormal(x), subnormal(y)), small);
      return guarded(op, predicate, SoftArm::MUL, {x, y});
    }
    if (llvm::isa<mlir::arith::DivFOp>(op)) {
      V x = operand(0), y = operand(1);
      V small = s.bAnd(s.bAnd(normal(x), normal(y)),
                       s.Ult(s.Add(exponent(x), s.c(bias)), s.Add(exponent(y), s.c(2))));
      V predicate = s.bOr(s.bOr(subnormal(x), subnormal(y)), small);
      return guarded(op, predicate, SoftArm::DIV, {x, y});
    }
    if (llvm::isa<mlir::math::FmaOp>(op)) {
      V x = operand(0), y = operand(1), z = operand(2);
      const uint64_t spacingFloor = bias + 2ULL * static_cast<uint64_t>(fmt.fraction) + 3ULL;
      V small = s.bAnd(s.bAnd(normal(x), normal(y)), s.Ult(s.Add(exponent(x), exponent(y)), s.c(spacingFloor)));
      V predicate = s.bOr(s.bOr(s.bOr(subnormal(x), subnormal(y)), subnormal(z)), small);
      return guarded(op, predicate, SoftArm::FMA, {x, y, z});
    }
    if (llvm::isa<mlir::math::SqrtOp, mlir::math::RsqrtOp>(op)) {
      const bool reciprocal = llvm::isa<mlir::math::RsqrtOp>(op);
      V x = operand(0);
      return guarded(op, subnormal(x), reciprocal ? SoftArm::RSQRT : SoftArm::SQRT, {x});
    }
    if (llvm::isa<mlir::arith::NegFOp>(op)) return floatOf(s.Xor(operand(0), s.c(fmt.signBit())));
    if (llvm::isa<mlir::math::AbsFOp>(op)) return floatOf(magnitude(operand(0)));
    if (llvm::isa<mlir::math::CopySignOp>(op))
      return floatOf(s.Or(magnitude(operand(0)), s.And(operand(1), s.c(fmt.signBit()))));
    if (auto compare = llvm::dyn_cast<mlir::arith::CmpFOp>(op))
      return s.compare(compare.getPredicate(), operand(0), operand(1), fmt);
    if (llvm::isa<mlir::arith::MaximumFOp, mlir::arith::MinimumFOp, mlir::arith::MaxNumFOp, mlir::arith::MinNumFOp>(
            op)) {
      const bool maximum = llvm::isa<mlir::arith::MaximumFOp, mlir::arith::MaxNumFOp>(op);
      const bool propagateNaN = llvm::isa<mlir::arith::MaximumFOp, mlir::arith::MinimumFOp>(op);
      return floatOf(s.maxMin(operand(0), operand(1), maximum, propagateNaN, fmt));
    }
    // floor / ceil / round / roundeven / trunc: a subnormal's integral value is a constant by sign and mode
    V x = operand(0);
    V signBits = s.And(x, s.c(fmt.signBit()));
    V negative = s.Ne(signBits, s.c(0));
    V tinyResult = signBits;
    if (llvm::isa<mlir::math::FloorOp>(op))
      tinyResult = s.Sel(negative, s.c(fmt.signBit() | fmt.oneBits()), s.c(0));
    else if (llvm::isa<mlir::math::CeilOp>(op))
      tinyResult = s.Sel(negative, s.c(fmt.signBit()), s.c(fmt.oneBits()));
    mlir::Operation* hardware = b.clone(*op);
    V hardwareBits = bitsOf(hardware->getResult(0));
    return floatOf(s.Sel(subnormal(x), tinyResult, hardwareBits));
  }

 private:
  mlir::OpBuilder& b;
  mlir::Location loc;
  Format fmt;
  mlir::Type floatType;
  mlir::IntegerType word;
  SoftArmFunctions& arms;
};

// Native 32-bit rewrite for binary32 / binary16 operations on flushing devices:
// every guard, sign/magnitude bit-op, compare, and max/min runs in native i32
// with zero i64 casts or emulated 64-bit integer instructions.
class SubnormalRewrite32 {
 public:
  using V = mlir::Value;

  SubnormalRewrite32(mlir::OpBuilder& builder, mlir::Operation* op, Format format, SoftArmFunctions& softArms)
      : p(builder, op->getLoc()),
        b(builder),
        loc(op->getLoc()),
        fmt(format),
        floatType(computeTypeOf(op)),
        word(builder.getIntegerType(format.width())),
        arms(softArms) {}

  MlirWord32Prims p;

  V bitsOf(V value) {
    V native = b.create<mlir::arith::BitcastOp>(loc, word, value);
    if (fmt.width() == 32) return native;
    return b.create<mlir::arith::ExtUIOp>(loc, b.getI32Type(), native);
  }
  V nativeOf(V bits) {
    if (fmt.width() == 32) return bits;
    return b.create<mlir::arith::TruncIOp>(loc, word, bits);
  }
  V floatOf(V bits) { return b.create<mlir::arith::BitcastOp>(loc, floatType, nativeOf(bits)); }

  V exponent(V bits) {
    return p.And(p.Shru(bits, p.c(static_cast<uint32_t>(fmt.fraction))),
                 p.c(static_cast<uint32_t>(fmt.maxExponent())));
  }
  V magnitude(V bits) { return p.And(bits, p.c(static_cast<uint32_t>(fmt.magnitude()))); }
  V subnormal(V bits) { return p.bAnd(p.Eq(exponent(bits), p.c(0)), p.Ne(magnitude(bits), p.c(0))); }
  V normal(V bits) {
    V e = exponent(bits);
    return p.bAnd(p.Ne(e, p.c(0)), p.Ne(e, p.c(static_cast<uint32_t>(fmt.maxExponent()))));
  }

  // Bijection from non-NaN IEEE-754 sign-magnitude bits (zero-extended in i32)
  // to monotonically ordered signed i32 where -0 < +0.
  V orderedKey(V bits) {
    V aligned = fmt.width() == 32 ? bits : p.Shl(bits, p.c(static_cast<uint32_t>(32 - fmt.width())));
    return p.Xor(aligned, p.And(p.Shrs(aligned, p.c(31)), p.c(0x7FFFFFFFu)));
  }

  V compare(mlir::arith::CmpFPredicate pred, V x, V y) {
    using P = mlir::arith::CmpFPredicate;
    if (pred == P::AlwaysFalse) return p.bConst(false);
    if (pred == P::AlwaysTrue) return p.bConst(true);
    const uint32_t infBits = static_cast<uint32_t>(fmt.infBits());
    V mx = magnitude(x), my = magnitude(y);
    V unordered = p.bOr(p.Ugt(mx, p.c(infBits)), p.Ugt(my, p.c(infBits)));
    V ordered = p.bNot(unordered);
    V bothZero = p.Eq(p.Or(mx, my), p.c(0));
    V equal = p.bOr(p.Eq(x, y), bothZero);
    V kx = orderedKey(x), ky = orderedKey(y);
    V less = p.bAnd(p.bNot(bothZero), p.Slt(kx, ky));
    V greater = p.bAnd(p.bNot(bothZero), p.Sgt(kx, ky));
    switch (pred) {
      case P::OEQ: return p.bAnd(ordered, equal);
      case P::OGT: return p.bAnd(ordered, greater);
      case P::OGE: return p.bAnd(ordered, p.bOr(greater, equal));
      case P::OLT: return p.bAnd(ordered, less);
      case P::OLE: return p.bAnd(ordered, p.bOr(less, equal));
      case P::ONE: return p.bAnd(ordered, p.bNot(equal));
      case P::ORD: return ordered;
      case P::UEQ: return p.bOr(unordered, equal);
      case P::UGT: return p.bOr(unordered, greater);
      case P::UGE: return p.bOr(unordered, p.bOr(greater, equal));
      case P::ULT: return p.bOr(unordered, less);
      case P::ULE: return p.bOr(unordered, p.bOr(less, equal));
      case P::UNE: return p.bOr(unordered, p.bNot(equal));
      case P::UNO: return unordered;
      default: return p.bConst(false);
    }
  }

  V maxMin(V x, V y, bool maximum, bool propagateNaN) {
    const uint32_t infBits = static_cast<uint32_t>(fmt.infBits());
    const uint32_t quietBit = static_cast<uint32_t>(fmt.quietBit());
    V nanX = p.Ugt(magnitude(x), p.c(infBits)), nanY = p.Ugt(magnitude(y), p.c(infBits));
    V quietX = p.Or(x, p.c(quietBit)), quietY = p.Or(y, p.c(quietBit));
    V lessSZ = p.Slt(orderedKey(x), orderedKey(y));
    V res = maximum ? p.Sel(lessSZ, y, x) : p.Sel(lessSZ, x, y);
    if (propagateNaN) return p.Sel(nanX, quietX, p.Sel(nanY, quietY, res));
    return p.Sel(nanX, p.Sel(nanY, quietX, y), p.Sel(nanY, x, res));
  }

  V guarded(mlir::Operation* op, V predicate, SoftArm arm, std::initializer_list<V> operandBits) {
    mlir::func::FuncOp function = arms.get(arm, fmt);
    if (!function) return {};
    auto branch = b.create<mlir::scf::IfOp>(loc, mlir::TypeRange{word}, predicate, true);
    {
      mlir::OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(branch.thenBlock());
      llvm::SmallVector<V, 3> words(operandBits.begin(), operandBits.end());
      auto call = b.create<mlir::func::CallOp>(loc, function, mlir::ValueRange(words));
      V result = call.getResult(0);
      if (fmt.width() < 32) result = b.create<mlir::arith::TruncIOp>(loc, word, result);
      b.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{result});
    }
    {
      mlir::OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(branch.elseBlock());
      mlir::Operation* hardware = b.clone(*op);
      V native = b.create<mlir::arith::BitcastOp>(loc, word, hardware->getResult(0));
      b.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{native});
    }
    return b.create<mlir::arith::BitcastOp>(loc, floatType, branch.getResult(0));
  }

  V rewrite(mlir::Operation* op) {
    auto operand = [&](unsigned at) { return bitsOf(op->getOperand(at)); };
    const uint32_t bias = static_cast<uint32_t>(fmt.bias());

    if (auto dot = llvm::dyn_cast<mlir::spirv::DotOp>(op)) {
      auto vecTy = llvm::dyn_cast<mlir::VectorType>(dot.getVector1().getType());
      if (!vecTy || vecTy.getRank() != 1) return {};
      const int64_t n = vecTy.getNumElements();
      mlir::func::FuncOp mulFn = arms.get(SoftArm::MUL, fmt);
      mlir::func::FuncOp addFn = arms.get(SoftArm::ADD, fmt);
      if (!mulFn || !addFn) return {};
      llvm::SmallVector<V, 4> lhsBits, rhsBits;
      V allSafe = p.bConst(true);
      // Under minBiasedExp = 88 (|v| == 0 or >= 2^-39), every product is >= 2^-78 and
      // even 48-bit FMA cancellation stays >= 2^-124 > 2^-126 (f32 min normal), so
      // hardware spirv.Dot can never read or produce a subnormal.
      const uint32_t minBiasedExp = fmt.width() == 32 ? 88u : 0u;
      const uint32_t safeThresh = (minBiasedExp << static_cast<uint32_t>(fmt.fraction)) - 1u;
      for (int64_t i = 0; i < n; ++i) {
        V lv = b.create<mlir::vector::ExtractOp>(loc, dot.getVector1(), llvm::ArrayRef<int64_t>{i});
        V rv = b.create<mlir::vector::ExtractOp>(loc, dot.getVector2(), llvm::ArrayRef<int64_t>{i});
        V lb = bitsOf(lv);
        V rb = bitsOf(rv);
        lhsBits.push_back(lb);
        rhsBits.push_back(rb);
        if (minBiasedExp > 0) {
          V lOk = p.Uge(p.Sub(magnitude(lb), p.c(1)), p.c(safeThresh));
          V rOk = p.Uge(p.Sub(magnitude(rb), p.c(1)), p.c(safeThresh));
          allSafe = p.bAnd(allSafe, p.bAnd(lOk, rOk));
        } else {
          allSafe = p.bConst(false);
        }
      }
      auto branch = b.create<mlir::scf::IfOp>(loc, mlir::TypeRange{word}, allSafe, true);
      {
        mlir::OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(branch.thenBlock());
        mlir::Operation* hardware = b.clone(*op);
        V native = b.create<mlir::arith::BitcastOp>(loc, word, hardware->getResult(0));
        b.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{native});
      }
      {
        mlir::OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(branch.elseBlock());
        V acc;
        for (int64_t i = 0; i < n; ++i) {
          V prod = b.create<mlir::func::CallOp>(loc, mulFn, mlir::ValueRange{lhsBits[i], rhsBits[i]}).getResult(0);
          acc = (i == 0) ? prod
                         : b.create<mlir::func::CallOp>(loc, addFn, mlir::ValueRange{acc, prod}).getResult(0);
        }
        if (fmt.width() < 32) acc = b.create<mlir::arith::TruncIOp>(loc, word, acc);
        b.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{acc});
      }
      return b.create<mlir::arith::BitcastOp>(loc, floatType, branch.getResult(0));
    }

    if (llvm::isa<mlir::arith::AddFOp, mlir::arith::SubFOp>(op)) {
      const bool subtract = llvm::isa<mlir::arith::SubFOp>(op);
      V x = operand(0), y = operand(1);
      V limit = p.c(static_cast<uint32_t>(fmt.fraction + 3) << fmt.fraction);
      V mx = magnitude(x), my = magnitude(y);
      V tiny = p.bAnd(p.Ult(mx, limit), p.Ult(my, limit));
      V bothZero = p.Eq(p.Or(mx, my), p.c(0));
      return guarded(op, p.bAnd(tiny, p.bNot(bothZero)), subtract ? SoftArm::SUB : SoftArm::ADD, {x, y});
    }
    if (llvm::isa<mlir::arith::MulFOp>(op)) {
      V x = operand(0), y = operand(1);
      V small = p.bAnd(p.bAnd(normal(x), normal(y)), p.Ult(p.Add(exponent(x), exponent(y)), p.c(bias + 2)));
      V predicate = p.bOr(p.bOr(subnormal(x), subnormal(y)), small);
      return guarded(op, predicate, SoftArm::MUL, {x, y});
    }
    if (llvm::isa<mlir::arith::DivFOp>(op)) {
      V x = operand(0), y = operand(1);
      V small = p.bAnd(p.bAnd(normal(x), normal(y)),
                       p.Ult(p.Add(exponent(x), p.c(bias)), p.Add(exponent(y), p.c(2))));
      V predicate = p.bOr(p.bOr(subnormal(x), subnormal(y)), small);
      return guarded(op, predicate, SoftArm::DIV, {x, y});
    }
    if (llvm::isa<mlir::math::FmaOp>(op)) {
      V x = operand(0), y = operand(1), z = operand(2);
      const uint32_t spacingFloor = bias + 2u * static_cast<uint32_t>(fmt.fraction) + 3u;
      V small = p.bAnd(p.bAnd(normal(x), normal(y)), p.Ult(p.Add(exponent(x), exponent(y)), p.c(spacingFloor)));
      V predicate = p.bOr(p.bOr(p.bOr(subnormal(x), subnormal(y)), subnormal(z)), small);
      return guarded(op, predicate, SoftArm::FMA, {x, y, z});
    }
    if (llvm::isa<mlir::math::SqrtOp, mlir::math::RsqrtOp>(op)) {
      const bool reciprocal = llvm::isa<mlir::math::RsqrtOp>(op);
      V x = operand(0);
      return guarded(op, subnormal(x), reciprocal ? SoftArm::RSQRT : SoftArm::SQRT, {x});
    }
    if (llvm::isa<mlir::arith::NegFOp>(op)) return floatOf(p.Xor(operand(0), p.c(static_cast<uint32_t>(fmt.signBit()))));
    if (llvm::isa<mlir::math::AbsFOp>(op)) return floatOf(magnitude(operand(0)));
    if (llvm::isa<mlir::math::CopySignOp>(op))
      return floatOf(p.Or(magnitude(operand(0)), p.And(operand(1), p.c(static_cast<uint32_t>(fmt.signBit())))));
    if (auto cmp = llvm::dyn_cast<mlir::arith::CmpFOp>(op)) return compare(cmp.getPredicate(), operand(0), operand(1));
    if (llvm::isa<mlir::arith::MaximumFOp, mlir::arith::MinimumFOp, mlir::arith::MaxNumFOp, mlir::arith::MinNumFOp>(op)) {
      const bool maximum = llvm::isa<mlir::arith::MaximumFOp, mlir::arith::MaxNumFOp>(op);
      const bool propagateNaN = llvm::isa<mlir::arith::MaximumFOp, mlir::arith::MinimumFOp>(op);
      return floatOf(maxMin(operand(0), operand(1), maximum, propagateNaN));
    }
    V x = operand(0);
    const uint32_t signBit = static_cast<uint32_t>(fmt.signBit());
    const uint32_t oneBits = static_cast<uint32_t>(fmt.oneBits());
    V signBits = p.And(x, p.c(signBit));
    V negative = p.Ne(signBits, p.c(0));
    V tinyResult = signBits;
    if (llvm::isa<mlir::math::FloorOp>(op))
      tinyResult = p.Sel(negative, p.c(signBit | oneBits), p.c(0));
    else if (llvm::isa<mlir::math::CeilOp>(op))
      tinyResult = p.Sel(negative, p.c(signBit), p.c(oneBits));
    mlir::Operation* hardware = b.clone(*op);
    V hardwareBits = bitsOf(hardware->getResult(0));
    return floatOf(p.Sel(subnormal(x), tinyResult, hardwareBits));
  }

 private:
  mlir::OpBuilder& b;
  mlir::Location loc;
  Format fmt;
  mlir::Type floatType;
  mlir::IntegerType word;
  SoftArmFunctions& arms;
};

// True iff an f32 literal value is non-subnormal and every finite nonzero value
// is an exact integer multiple of 2^-24 (|f| >= 2^-24 >> f32 min_norm = 2^-126).
// NaN and +/-Inf are included because SubnormalRewrite32's guard predicate is
// identically false for NaN/Inf and any fma/add/sub/mul with NaN/Inf yields
// NaN/Inf (never subnormal); composeFloatWiden(HALF -> FLOAT32) emits a
// canonical 0x7FFFFFFF NaN constant inside arith.select around arith.extf.
bool isSafeF16RangeConstantF32(float f) {
  if (std::isnan(f) || std::isinf(f) || f == 0.0f) return true;
  const float absF = std::fabs(f);
  if (absF >= 1.0f) return true;
  if (absF < std::ldexp(1.0f, -24)) return false;
  const float scaled = std::ldexp(absF, 24);
  return std::floor(scaled) == scaled;
}

// True iff `v` (an f32 SSA value) is provably in S_24: {NaN, +/-Inf, +/-0} U
// {exact integer multiples of 2^-24} (every finite nonzero value has |v| >= 2^-24).
bool isF16WidenedOrZeroF32(mlir::Value v, int depth = 0) {
  if (!v || !v.getType().isF32() || depth > 16) return false;
  if (auto ext = v.getDefiningOp<mlir::arith::ExtFOp>()) {
    return ext.getIn().getType().isF16();
  }
  if (llvm::isa_and_nonnull<mlir::arith::SIToFPOp, mlir::arith::UIToFPOp>(v.getDefiningOp())) {
    return true;  // Every converted integer is +/-0 or an exact integer (multiple of 1 = 2^24 * 2^-24).
  }
  if (auto cst = v.getDefiningOp<mlir::arith::ConstantOp>()) {
    if (auto flt = llvm::dyn_cast<mlir::FloatAttr>(cst.getValue())) {
      return isSafeF16RangeConstantF32(flt.getValue().convertToFloat());
    }
  }
  if (auto bc = v.getDefiningOp<mlir::arith::BitcastOp>()) {
    if (auto cst = bc.getIn().getDefiningOp<mlir::arith::ConstantOp>()) {
      if (auto intAttr = llvm::dyn_cast<mlir::IntegerAttr>(cst.getValue())) {
        if (intAttr.getValue().getBitWidth() == 32) {
          const llvm::APFloat apf(llvm::APFloat::IEEEsingle(), intAttr.getValue());
          return isSafeF16RangeConstantF32(apf.convertToFloat());
        }
      }
    }
  }
  if (auto neg = v.getDefiningOp<mlir::arith::NegFOp>()) {
    return isF16WidenedOrZeroF32(neg.getOperand(), depth + 1);
  }
  if (auto abs = v.getDefiningOp<mlir::math::AbsFOp>()) {
    return isF16WidenedOrZeroF32(abs.getOperand(), depth + 1);
  }
  if (auto cs = v.getDefiningOp<mlir::math::CopySignOp>()) {
    return isF16WidenedOrZeroF32(cs.getLhs(), depth + 1);
  }
  if (auto shuf = v.getDefiningOp<mlir::gpu::ShuffleOp>()) {
    if (mlir::cast<mlir::OpResult>(v).getResultNumber() == 0) {
      return isF16WidenedOrZeroF32(shuf.getValue(), depth + 1);
    }
  }
  if (auto sel = v.getDefiningOp<mlir::arith::SelectOp>()) {
    return isF16WidenedOrZeroF32(sel.getTrueValue(), depth + 1) &&
           isF16WidenedOrZeroF32(sel.getFalseValue(), depth + 1);
  }
  if (auto ifOp = v.getDefiningOp<mlir::scf::IfOp>()) {
    const unsigned resIdx = mlir::cast<mlir::OpResult>(v).getResultNumber();
    if (ifOp.getElseRegion().empty()) return false;
    auto thenYield = llvm::dyn_cast<mlir::scf::YieldOp>(ifOp.thenBlock()->getTerminator());
    auto elseYield = llvm::dyn_cast<mlir::scf::YieldOp>(ifOp.elseBlock()->getTerminator());
    if (!thenYield || !elseYield) return false;
    return isF16WidenedOrZeroF32(thenYield.getOperand(resIdx), depth + 1) &&
           isF16WidenedOrZeroF32(elseYield.getOperand(resIdx), depth + 1);
  }
  return false;
}

// Coinductive provenance proof: true iff `v` (an f32 SSA value) is provably in
// S_48: {NaN, +/-Inf, +/-0} U {exact integer multiples of 2^-48}. Closed under
// fma(S_24, S_24, S_48), addf(S_48, S_48), subf(S_48, S_48), mulf(S_24, S_24):
// every finite sum of integer multiples of 2^-48 is either 0, >= 2^-25 (where
// f32 ULP >= 2^-48 so RN preserves exact multiplicity of 2^-48), or in
// [2^-48, 2^-25) (where |S| = M * 2^-48 with M < 2^23, representable in f32
// with zero rounding error and biased exponent >= 79 >> 0). Consequently
// SubnormalRewrite32's own guard predicate is identically false on every input.
bool isExactMultipleOf2m48F32(mlir::Value v, llvm::SmallPtrSetImpl<mlir::Value>& visiting, int depth = 0) {
  if (!v || !v.getType().isF32()) return false;
  if (isF16WidenedOrZeroF32(v)) return true;
  if (visiting.contains(v)) return true;
  if (depth > 128 || visiting.size() > 256) return false;
  visiting.insert(v);
  if (auto blockArg = llvm::dyn_cast<mlir::BlockArgument>(v)) {
    auto* parentOp = blockArg.getOwner() != nullptr ? blockArg.getOwner()->getParentOp() : nullptr;
    if (auto forOp = llvm::dyn_cast_or_null<mlir::scf::ForOp>(parentOp)) {
      const unsigned argNum = blockArg.getArgNumber();
      if (argNum == 0) return false;  // induction variable, not iter_arg
      const unsigned iterIdx = argNum - 1u;
      if (iterIdx >= forOp.getInitArgs().size()) return false;
      auto yieldOp = llvm::dyn_cast<mlir::scf::YieldOp>(forOp.getBody()->getTerminator());
      if (!yieldOp || iterIdx >= yieldOp.getNumOperands()) return false;
      return isExactMultipleOf2m48F32(forOp.getInitArgs()[iterIdx], visiting, depth + 1) &&
             isExactMultipleOf2m48F32(yieldOp.getOperand(iterIdx), visiting, depth + 1);
    }
    return false;
  }
  if (auto forOp = v.getDefiningOp<mlir::scf::ForOp>()) {
    const unsigned resIdx = mlir::cast<mlir::OpResult>(v).getResultNumber();
    if (resIdx >= forOp.getInitArgs().size()) return false;
    auto yieldOp = llvm::dyn_cast<mlir::scf::YieldOp>(forOp.getBody()->getTerminator());
    if (!yieldOp || resIdx >= yieldOp.getNumOperands()) return false;
    return isExactMultipleOf2m48F32(forOp.getInitArgs()[resIdx], visiting, depth + 1) &&
           isExactMultipleOf2m48F32(yieldOp.getOperand(resIdx), visiting, depth + 1);
  }
  if (auto fma = v.getDefiningOp<mlir::math::FmaOp>()) {
    return isF16WidenedOrZeroF32(fma.getA()) && isF16WidenedOrZeroF32(fma.getB()) &&
           isExactMultipleOf2m48F32(fma.getC(), visiting, depth + 1);
  }
  if (auto add = v.getDefiningOp<mlir::arith::AddFOp>()) {
    return isExactMultipleOf2m48F32(add.getLhs(), visiting, depth + 1) &&
           isExactMultipleOf2m48F32(add.getRhs(), visiting, depth + 1);
  }
  if (auto sub = v.getDefiningOp<mlir::arith::SubFOp>()) {
    return isExactMultipleOf2m48F32(sub.getLhs(), visiting, depth + 1) &&
           isExactMultipleOf2m48F32(sub.getRhs(), visiting, depth + 1);
  }
  if (auto mul = v.getDefiningOp<mlir::arith::MulFOp>()) {
    return isF16WidenedOrZeroF32(mul.getLhs()) && isF16WidenedOrZeroF32(mul.getRhs());
  }
  if (auto neg = v.getDefiningOp<mlir::arith::NegFOp>()) {
    return isExactMultipleOf2m48F32(neg.getOperand(), visiting, depth + 1);
  }
  if (auto abs = v.getDefiningOp<mlir::math::AbsFOp>()) {
    return isExactMultipleOf2m48F32(abs.getOperand(), visiting, depth + 1);
  }
  if (auto cs = v.getDefiningOp<mlir::math::CopySignOp>()) {
    return isExactMultipleOf2m48F32(cs.getLhs(), visiting, depth + 1);
  }
  if (auto shuf = v.getDefiningOp<mlir::gpu::ShuffleOp>()) {
    if (mlir::cast<mlir::OpResult>(v).getResultNumber() == 0) {
      return isExactMultipleOf2m48F32(shuf.getValue(), visiting, depth + 1);
    }
  }
  if (auto sel = v.getDefiningOp<mlir::arith::SelectOp>()) {
    return isExactMultipleOf2m48F32(sel.getTrueValue(), visiting, depth + 1) &&
           isExactMultipleOf2m48F32(sel.getFalseValue(), visiting, depth + 1);
  }
  if (auto ifOp = v.getDefiningOp<mlir::scf::IfOp>()) {
    const unsigned resIdx = mlir::cast<mlir::OpResult>(v).getResultNumber();
    if (ifOp.getElseRegion().empty()) return false;
    auto thenYield = llvm::dyn_cast<mlir::scf::YieldOp>(ifOp.thenBlock()->getTerminator());
    auto elseYield = llvm::dyn_cast<mlir::scf::YieldOp>(ifOp.elseBlock()->getTerminator());
    if (!thenYield || !elseYield) return false;
    return isExactMultipleOf2m48F32(thenYield.getOperand(resIdx), visiting, depth + 1) &&
           isExactMultipleOf2m48F32(elseYield.getOperand(resIdx), visiting, depth + 1);
  }
  return false;
}

bool fmaCannotTouchF32Subnormal(mlir::math::FmaOp fma) {
  if (!fma.getType().isF32()) return false;
  if (!isF16WidenedOrZeroF32(fma.getA()) || !isF16WidenedOrZeroF32(fma.getB())) return false;
  llvm::SmallPtrSet<mlir::Value, 16> visiting;
  visiting.insert(fma.getResult());
  return isExactMultipleOf2m48F32(fma.getC(), visiting);
}

bool binaryOpCannotTouchF32Subnormal(mlir::Value lhs, mlir::Value rhs, mlir::Value result) {
  llvm::SmallPtrSet<mlir::Value, 16> visiting;
  if (result) visiting.insert(result);
  if (!isExactMultipleOf2m48F32(lhs, visiting)) return false;
  visiting.clear();
  if (result) visiting.insert(result);
  return isExactMultipleOf2m48F32(rhs, visiting);
}

bool opPreservedByHardware(mlir::Operation* op, const Format& fmt, uint32_t hwOps) {
  if (fmt.width() == 32) {
    // Ops inside an explicitly proven S_126 dynamic guard (where the else arm
    // executes the exact same arithmetic without this attribute so this pass
    // protects every subnormal-risk case) cannot touch an f32 subnormal.
    if (op->hasAttr("nd4j.subnormal_free")) return true;
    if (auto fma = llvm::dyn_cast<mlir::math::FmaOp>(op)) {
      if ((hwOps & kernelspec::kSpirvHwDenormF32Fma) != 0) return true;
      return fmaCannotTouchF32Subnormal(fma);
    }
    if (auto add = llvm::dyn_cast<mlir::arith::AddFOp>(op)) {
      if ((hwOps & kernelspec::kSpirvHwDenormF32BasicArith) != 0) return true;
      return binaryOpCannotTouchF32Subnormal(add.getLhs(), add.getRhs(), add.getResult());
    }
    if (auto sub = llvm::dyn_cast<mlir::arith::SubFOp>(op)) {
      if ((hwOps & kernelspec::kSpirvHwDenormF32BasicArith) != 0) return true;
      return binaryOpCannotTouchF32Subnormal(sub.getLhs(), sub.getRhs(), sub.getResult());
    }
    if (auto mul = llvm::dyn_cast<mlir::arith::MulFOp>(op)) {
      if ((hwOps & kernelspec::kSpirvHwDenormF32BasicArith) != 0) return true;
      // Both operands in S_48 => each finite nonzero operand has |x| >= 2^-48,
      // so |x * y| >= 2^-96 >> 2^-126 (f32 min_norm): neither operands nor product
      // can ever be subnormal.
      return binaryOpCannotTouchF32Subnormal(mul.getLhs(), mul.getRhs(), mul.getResult());
    }
    if (auto cmp = llvm::dyn_cast<mlir::arith::CmpFOp>(op)) {
      if ((hwOps & kernelspec::kSpirvHwDenormF32Cmp) != 0) return true;
      return binaryOpCannotTouchF32Subnormal(cmp.getLhs(), cmp.getRhs(), mlir::Value());
    }
    if (llvm::isa<mlir::spirv::DotOp>(op)) {
      return (hwOps & kernelspec::kSpirvHwDenormF32BasicArith) != 0;
    }
  }
  if (hwOps == 0) return false;
  if (fmt.width() == 32) {
    if (llvm::isa<mlir::arith::AddFOp, mlir::arith::SubFOp, mlir::arith::MulFOp, mlir::arith::DivFOp>(op)) {
      return (hwOps & kernelspec::kSpirvHwDenormF32BasicArith) != 0;
    }
    if (llvm::isa<mlir::arith::CmpFOp>(op)) {
      return (hwOps & kernelspec::kSpirvHwDenormF32Cmp) != 0;
    }
    if (llvm::isa<mlir::math::FmaOp>(op)) {
      return (hwOps & kernelspec::kSpirvHwDenormF32Fma) != 0;
    }
    if (llvm::isa<mlir::math::SqrtOp>(op)) {
      return (hwOps & kernelspec::kSpirvHwDenormF32Sqrt) != 0;
    }
    if (llvm::isa<mlir::arith::MaxNumFOp, mlir::arith::MinNumFOp>(op)) {
      return (hwOps & kernelspec::kSpirvHwDenormF32MinMax) != 0;
    }
    if (llvm::isa<mlir::math::FloorOp, mlir::math::CeilOp, mlir::math::TruncOp, mlir::math::RoundEvenOp>(op)) {
      return (hwOps & kernelspec::kSpirvHwDenormF32Round) != 0;
    }
    return false;
  }
  if (fmt.width() == 64) {
    if (llvm::isa<mlir::arith::AddFOp, mlir::arith::SubFOp, mlir::arith::MulFOp, mlir::arith::DivFOp>(op)) {
      return (hwOps & kernelspec::kSpirvHwDenormF64BasicArith) != 0;
    }
    if (llvm::isa<mlir::arith::CmpFOp>(op)) {
      return (hwOps & kernelspec::kSpirvHwDenormF64Cmp) != 0;
    }
    if (llvm::isa<mlir::math::FmaOp>(op)) {
      return (hwOps & kernelspec::kSpirvHwDenormF64Fma) != 0;
    }
    if (llvm::isa<mlir::math::SqrtOp>(op)) {
      return (hwOps & kernelspec::kSpirvHwDenormF64Sqrt) != 0;
    }
    if (llvm::isa<mlir::arith::MaxNumFOp, mlir::arith::MinNumFOp>(op)) {
      return (hwOps & kernelspec::kSpirvHwDenormF64MinMax) != 0;
    }
    if (llvm::isa<mlir::math::FloorOp, mlir::math::CeilOp, mlir::math::RoundEvenOp>(op)) {
      return (hwOps & kernelspec::kSpirvHwDenormF64Round) != 0;
    }
    return false;
  }
  return false;
}

// Wave 55B: Region-level S_safe cluster hoisting for pure straight-line f32 arithmetic blocks.
// Replaces N per-op SubnormalRewrite32 guards (N scf.ifs + N*10 bit-check ops) with ONE
// S_safe check over the cluster's external f32 inputs, a pure branch-free HW-FP32 (nd4j.subnormal_free)
// hot arm, and a straight-line DontInline SoftF32 cold arm (zero nested scf.ifs, zero VGPR bloat).
//
// Soundness proof via exact abstract domain (e_min, g):
// Every finite nonzero value of v satisfies |v| >= 2^(e_min - 127) AND v is an exact integer
// multiple of 2^(g - 127) (with +-0, +-Inf, NaN preserved identically by HW FP32).
//   - Guarded input (E_guard): (E_guard, E_guard - 23)
//   - F16/Int widened input:   (103, 103) (no runtime check needed)
//   - Finite constant c:       (exp, exp - 23 + ctz(mant)); zero/Inf/NaN => (254, 254)
//   - addf/subf(a, b):         requires e_min(a)>=1, e_min(b)>=1, g_out = min(g_a, g_b) >= 1 => (g_out, g_out)
//   - mulf(a, b):              requires e_min(a)>=1, e_min(b)>=1, e_prod = e_a + e_b - 127 >= 1
//                              => (min(e_prod, 253), max(min(e_prod, 253) - 23, g_a + g_b - 127))
//   - fma(a, b, c):            requires e_min(a,b,c)>=1, min(g_a + g_b - 127, g_c) >= 1 => (g_out, g_out)
//   - cmpf(a, b):              requires e_min(a)>=1, e_min(b)>=1
//   - negf/absf/copysign(a):   (e_a, g_a)
//   - select(cond, t, f):      (min(e_t, e_f), min(g_t, g_f))
struct SafeF32Bounds {
  int eMin;  // biased exponent lower bound for finite nonzero values (>= 1 => normal; 254 => zero/Inf/NaN)
  int g;     // granularity biased exponent: finite nonzero values are exact multiples of 2^(g - 127)
};

bool isInsideHandGuardedColdElse(mlir::Block* block) {
  for (mlir::Operation* parent = block->getParentOp(); parent != nullptr; parent = parent->getParentOp()) {
    auto ifOp = llvm::dyn_cast<mlir::scf::IfOp>(parent);
    if (!ifOp || ifOp.getElseRegion().empty()) continue;
    // Check if `block` is inside `ifOp`'s else region.
    bool inElse = false;
    for (mlir::Region* r = block->getParent(); r != nullptr; r = r->getParentRegion()) {
      if (r == &ifOp.getElseRegion()) {
        inElse = true;
        break;
      }
      if (r == &ifOp.getThenRegion()) break;
    }
    if (!inElse) continue;
    bool thenHasSubnormalFree = false;
    ifOp.getThenRegion().walk([&](mlir::Operation* op) {
      if (op->hasAttr("nd4j.subnormal_free")) {
        thenHasSubnormalFree = true;
        return mlir::WalkResult::interrupt();
      }
      return mlir::WalkResult::advance();
    });
    if (thenHasSubnormalFree) return true;
  }
  return false;
}

bool isF32ClusterTargetOp(mlir::Operation* op, uint32_t hwOps) {
  if (op->getNumRegions() != 0 || op->getNumResults() != 1) return false;
  if (opPreservedByHardware(op, kF32, hwOps)) return false;
  if (llvm::isa<mlir::arith::AddFOp, mlir::arith::SubFOp, mlir::arith::MulFOp, mlir::math::FmaOp>(op)) {
    return op->getResult(0).getType().isF32();
  }
  if (auto cmp = llvm::dyn_cast<mlir::arith::CmpFOp>(op)) {
    return cmp.getLhs().getType().isF32() && ((hwOps & kernelspec::kSpirvHwDenormF32Cmp) == 0);
  }
  if (llvm::isa<mlir::math::SqrtOp, mlir::math::RsqrtOp>(op)) {
    return op->getResult(0).getType().isF32() && ((hwOps & kernelspec::kSpirvHwDenormF32Sqrt) == 0);
  }
  return false;
}

bool isF32ClusterEligibleOp(mlir::Operation* op, uint32_t hwOps) {
  if (op->getNumRegions() != 0 || op->getNumResults() != 1) return false;
  if (isF32ClusterTargetOp(op, hwOps)) return true;
  if (op->hasAttr("nd4j.subnormal_free")) return false;
  if (llvm::isa<mlir::arith::NegFOp, mlir::math::AbsFOp, mlir::math::CopySignOp>(op)) {
    return op->getResult(0).getType().isF32();
  }
  if (auto sel = llvm::dyn_cast<mlir::arith::SelectOp>(op)) {
    return sel.getType().isF32();
  }
  if (auto cmp = llvm::dyn_cast<mlir::arith::CmpFOp>(op)) {
    return cmp.getLhs().getType().isF32();
  }
  return false;
}

std::optional<SafeF32Bounds> constantF32Bounds(mlir::Value v) {
  auto cst = v.getDefiningOp<mlir::arith::ConstantOp>();
  if (!cst) return std::nullopt;
  auto flt = llvm::dyn_cast<mlir::FloatAttr>(cst.getValue());
  if (!flt || !flt.getType().isF32()) return std::nullopt;
  const uint32_t bits = static_cast<uint32_t>(flt.getValue().bitcastToAPInt().getZExtValue());
  const uint32_t mag = bits & 0x7FFFFFFFu;
  const uint32_t exp = (mag >> 23u) & 0xFFu;
  if (mag == 0u || exp == 255u) return SafeF32Bounds{254, 254};
  if (exp == 0u) return SafeF32Bounds{0, -100};  // subnormal constant => never safe
  const uint32_t mant = mag & 0x7FFFFFu;
  int tz = 0;
  if (mant == 0u) {
    tz = 23;
  } else {
    while (((mant >> static_cast<unsigned>(tz)) & 1u) == 0u) ++tz;
  }
  return SafeF32Bounds{static_cast<int>(exp), static_cast<int>(exp) - 23 + tz};
}

mlir::Value emitIsSafeF32Guard(mlir::OpBuilder& b, mlir::Location loc, mlir::Value v, uint32_t minBiasedExp) {
  const mlir::IntegerType i32 = b.getI32Type();
  auto ci32 = [&](uint32_t c) -> mlir::Value {
    return b.create<mlir::arith::ConstantOp>(loc, i32, b.getI32IntegerAttr(static_cast<int32_t>(c)));
  };
  const mlir::Value bits = b.create<mlir::arith::BitcastOp>(loc, i32, v);
  const mlir::Value mag = b.create<mlir::arith::AndIOp>(loc, bits, ci32(0x7FFFFFFFu));
  const mlir::Value magMinus1 = b.create<mlir::arith::SubIOp>(loc, mag, ci32(1u));
  return b.create<mlir::arith::CmpIOp>(
      loc, mlir::arith::CmpIPredicate::uge, magMinus1, ci32((minBiasedExp << 23u) - 1u));
}

void hoistSubnormalSafeF32ClusterSlice(llvm::ArrayRef<mlir::Operation*> cluster, uint32_t hwOps,
                                       SoftArmFunctions& softArms) {
  if (cluster.size() < 2) return;

  auto tryPrefix = [&](uint32_t guardExp, size_t& outEndIdx,
                       llvm::SmallVectorImpl<mlir::Value>& outGuardInputs) -> int {
    outGuardInputs.clear();
    llvm::DenseMap<mlir::Value, SafeF32Bounds> bounds;
    llvm::SmallPtrSet<mlir::Value, 16> guardSet;

    auto lookupOrInit = [&](mlir::Value v) -> std::optional<SafeF32Bounds> {
      if (!v.getType().isF32()) return std::nullopt;
      auto it = bounds.find(v);
      if (it != bounds.end()) return it->second;
      if (auto cb = constantF32Bounds(v)) {
        if (cb->eMin < 1) return std::nullopt;
        bounds.try_emplace(v, *cb);
        return *cb;
      }
      if (isF16WidenedOrZeroF32(v)) {
        const SafeF32Bounds b{103, 103};
        bounds.try_emplace(v, b);
        return b;
      }
      if (guardSet.size() >= 8) return std::nullopt;
      guardSet.insert(v);
      outGuardInputs.push_back(v);
      const SafeF32Bounds b{static_cast<int>(guardExp), static_cast<int>(guardExp) - 23};
      bounds.try_emplace(v, b);
      return b;
    };

    size_t bestEnd = 0;
    int bestTargets = 0;
    int curTargets = 0;
    size_t bestGuardCount = 0;
    const size_t cap = std::min<size_t>(cluster.size(), 40u);

    for (size_t i = 0; i < cap; ++i) {
      mlir::Operation* op = cluster[i];
      if (llvm::isa<mlir::arith::AddFOp, mlir::arith::SubFOp>(op)) {
        auto ba = lookupOrInit(op->getOperand(0));
        auto bb = lookupOrInit(op->getOperand(1));
        if (!ba || !bb || ba->eMin < 1 || bb->eMin < 1) break;
        const int gOut = std::min(ba->g, bb->g);
        if (gOut < 1) break;
        bounds.try_emplace(op->getResult(0), SafeF32Bounds{gOut, gOut});
        if (isF32ClusterTargetOp(op, hwOps)) ++curTargets;
      } else if (llvm::isa<mlir::arith::MulFOp>(op)) {
        auto ba = lookupOrInit(op->getOperand(0));
        auto bb = lookupOrInit(op->getOperand(1));
        if (!ba || !bb || ba->eMin < 1 || bb->eMin < 1) break;
        if (ba->eMin == 254 || bb->eMin == 254) {
          bounds.try_emplace(op->getResult(0), SafeF32Bounds{254, 254});
        } else {
          const int eProd = ba->eMin + bb->eMin - 127;
          if (eProd < 1) break;
          const int eOut = std::min(eProd, 253);
          const int gOut = std::max(eOut - 23, ba->g + bb->g - 127);
          bounds.try_emplace(op->getResult(0), SafeF32Bounds{eOut, gOut});
        }
        if (isF32ClusterTargetOp(op, hwOps)) ++curTargets;
      } else if (auto fma = llvm::dyn_cast<mlir::math::FmaOp>(op)) {
        auto ba = lookupOrInit(fma.getA());
        auto bb = lookupOrInit(fma.getB());
        auto bc = lookupOrInit(fma.getC());
        if (!ba || !bb || !bc || ba->eMin < 1 || bb->eMin < 1 || bc->eMin < 1) break;
        const int gProd = (ba->eMin == 254 || bb->eMin == 254) ? 254 : (ba->g + bb->g - 127);
        const int gOut = std::min(gProd, bc->g);
        if (gOut < 1) break;
        bounds.try_emplace(op->getResult(0), SafeF32Bounds{gOut, gOut});
        if (isF32ClusterTargetOp(op, hwOps)) ++curTargets;
      } else if (auto cmp = llvm::dyn_cast<mlir::arith::CmpFOp>(op)) {
        auto ba = lookupOrInit(cmp.getLhs());
        auto bb = lookupOrInit(cmp.getRhs());
        if (!ba || !bb || ba->eMin < 1 || bb->eMin < 1) break;
        if (isF32ClusterTargetOp(op, hwOps)) ++curTargets;
      } else if (llvm::isa<mlir::math::SqrtOp, mlir::math::RsqrtOp>(op)) {
        auto ba = lookupOrInit(op->getOperand(0));
        if (!ba || ba->eMin < 1) break;
        // For finite x >= 2^(e_min - 127) with e_min >= 1:
        //   sqrt(x)  >= 2^((e_min - 127)/2) => e_out = floor((e_min + 127)/2) >= 64 (never subnormal)
        //   rsqrt(x) >  2^-64               => e_out = 63 (never subnormal)
        // Zero, negative (NaN), +Inf, and NaN are handled identically by hardware sqrt/rsqrt.
        const int eOut = llvm::isa<mlir::math::SqrtOp>(op) ? ((ba->eMin + 127) / 2) : 63;
        bounds.try_emplace(op->getResult(0), SafeF32Bounds{eOut, eOut - 23});
        if (isF32ClusterTargetOp(op, hwOps)) ++curTargets;
      } else if (llvm::isa<mlir::arith::NegFOp, mlir::math::AbsFOp>(op)) {
        auto ba = lookupOrInit(op->getOperand(0));
        if (!ba || ba->eMin < 1) break;
        bounds.try_emplace(op->getResult(0), *ba);
      } else if (auto cs = llvm::dyn_cast<mlir::math::CopySignOp>(op)) {
        auto ba = lookupOrInit(cs.getLhs());
        auto bb = lookupOrInit(cs.getRhs());
        if (!ba || !bb || ba->eMin < 1 || bb->eMin < 1) break;
        bounds.try_emplace(op->getResult(0), *ba);
      } else if (auto sel = llvm::dyn_cast<mlir::arith::SelectOp>(op)) {
        auto bt = lookupOrInit(sel.getTrueValue());
        auto bf = lookupOrInit(sel.getFalseValue());
        if (!bt || !bf || bt->eMin < 1 || bf->eMin < 1) break;
        bounds.try_emplace(op->getResult(0), SafeF32Bounds{std::min(bt->eMin, bf->eMin), std::min(bt->g, bf->g)});
      } else {
        break;
      }
      if (curTargets >= 2) {
        bestEnd = i + 1;
        bestTargets = curTargets;
        bestGuardCount = outGuardInputs.size();
      }
    }
    outEndIdx = bestEnd;
    outGuardInputs.resize(bestGuardCount);
    return bestTargets;
  };

  size_t endIdx = 0;
  uint32_t chosenGuardExp = 96u;
  llvm::SmallVector<mlir::Value, 8> guardInputs;
  int targets = tryPrefix(96u, endIdx, guardInputs);
  if (targets < 2) {
    targets = tryPrefix(104u, endIdx, guardInputs);
    chosenGuardExp = 104u;
  }
  if (targets < 2 || endIdx < 2) {
    if (cluster.size() > 2) hoistSubnormalSafeF32ClusterSlice(cluster.drop_front(1), hwOps, softArms);
    return;
  }
  // Wave 73: Tighten chosenGuardExp to the lowest provably-safe exponent that admits the
  // exact same cluster prefix (e.g. 26u = 2^-101 for Add/Sub chains, 76u = 2^-51 for Mul+Add
  // chains instead of 96u = 2^-31 / 104u = 2^-23), eliminating false-positive warp-wide trips
  // into DontInline SoftFloat32 on near-zero audio/neural activations while keeping the
  // tryPrefix SafeF32Bounds proof 100% intact.
  for (uint32_t candExp : {26u, 52u, 64u, 76u, 86u, 92u}) {
    if (candExp >= chosenGuardExp) break;
    size_t candEnd = 0;
    llvm::SmallVector<mlir::Value, 8> candInputs;
    const int candTargets = tryPrefix(candExp, candEnd, candInputs);
    if (candTargets >= targets && candEnd >= endIdx) {
      chosenGuardExp = candExp;
      endIdx = candEnd;
      targets = candTargets;
      guardInputs = std::move(candInputs);
      break;
    }
  }

  llvm::ArrayRef<mlir::Operation*> prefix = cluster.take_front(endIdx);
  llvm::DenseSet<mlir::Operation*> prefixSet(prefix.begin(), prefix.end());

  llvm::SmallVector<mlir::Value, 4> liveOuts;
  llvm::SmallVector<mlir::Type, 4> liveOutTypes;
  for (mlir::Operation* op : prefix) {
    mlir::Value res = op->getResult(0);
    bool usedOutside = false;
    for (mlir::Operation* user : res.getUsers()) {
      if (!prefixSet.contains(user)) {
        usedOutside = true;
        break;
      }
    }
    if (usedOutside) {
      liveOuts.push_back(res);
      liveOutTypes.push_back(res.getType());
    }
  }
  if (liveOuts.empty() || liveOuts.size() > 4) {
    if (cluster.size() > 2) hoistSubnormalSafeF32ClusterSlice(cluster.drop_front(1), hwOps, softArms);
    return;
  }

  // Recompute exact guardInputs used only by ops in `prefix` (in case dead ops trailed).
  // Already bounded by bestGuardCount above; verify SoftArmFunctions handles all cold ops.
  mlir::Operation* anchor = prefix.back();
  mlir::OpBuilder builder(anchor->getContext());
  builder.setInsertionPointAfter(anchor);
  const mlir::Location loc = anchor->getLoc();

  mlir::Value allSafe = builder.create<mlir::arith::ConstantIntOp>(loc, 1, 1);
  for (mlir::Value v : guardInputs) {
    allSafe = builder.create<mlir::arith::AndIOp>(loc, allSafe, emitIsSafeF32Guard(builder, loc, v, chosenGuardExp));
  }

  auto ifOp = builder.create<mlir::scf::IfOp>(loc, liveOutTypes, allSafe, /*withElseRegion=*/true);

  // Hot arm: exact cloned hardware FP32 ops tagged nd4j.subnormal_free (preserving NoContraction loc).
  {
    mlir::OpBuilder::InsertionGuard g(builder);
    builder.setInsertionPointToStart(ifOp.thenBlock());
    mlir::IRMapping hotMap;
    for (mlir::Operation* op : prefix) {
      mlir::Operation* cloned = builder.clone(*op, hotMap);
      if (llvm::isa<mlir::arith::AddFOp, mlir::arith::SubFOp, mlir::arith::MulFOp, mlir::math::FmaOp,
                    mlir::arith::CmpFOp, mlir::math::SqrtOp, mlir::math::RsqrtOp>(cloned)) {
        cloned->setAttr("nd4j.subnormal_free", builder.getUnitAttr());
      }
    }
    llvm::SmallVector<mlir::Value, 4> hotYields;
    for (mlir::Value out : liveOuts) hotYields.push_back(hotMap.lookup(out));
    builder.create<mlir::scf::YieldOp>(loc, hotYields);
  }

  // Cold arm: direct DontInline SoftF32 calls (no nested scf.ifs, zero VGPR bloat).
  {
    mlir::OpBuilder::InsertionGuard g(builder);
    builder.setInsertionPointToStart(ifOp.elseBlock());
    mlir::IRMapping coldMap;
    const mlir::IntegerType i32 = builder.getI32Type();
    const mlir::FloatType f32 = builder.getF32Type();
    auto toBits = [&](mlir::Location opLoc, mlir::Value v) -> mlir::Value {
      return builder.create<mlir::arith::BitcastOp>(opLoc, i32, coldMap.lookupOrDefault(v));
    };
    for (mlir::Operation* op : prefix) {
      const mlir::Location opLoc = op->getLoc();
      if (llvm::isa<mlir::arith::AddFOp, mlir::arith::SubFOp, mlir::arith::MulFOp, mlir::math::FmaOp,
                    mlir::math::SqrtOp, mlir::math::RsqrtOp>(op)) {
        SoftArm arm = SoftArm::ADD;
        llvm::SmallVector<mlir::Value, 3> args;
        if (llvm::isa<mlir::arith::AddFOp>(op)) {
          arm = SoftArm::ADD;
          args = {toBits(opLoc, op->getOperand(0)), toBits(opLoc, op->getOperand(1))};
        } else if (llvm::isa<mlir::arith::SubFOp>(op)) {
          arm = SoftArm::SUB;
          args = {toBits(opLoc, op->getOperand(0)), toBits(opLoc, op->getOperand(1))};
        } else if (llvm::isa<mlir::arith::MulFOp>(op)) {
          arm = SoftArm::MUL;
          args = {toBits(opLoc, op->getOperand(0)), toBits(opLoc, op->getOperand(1))};
        } else if (llvm::isa<mlir::math::SqrtOp>(op)) {
          arm = SoftArm::SQRT;
          args = {toBits(opLoc, op->getOperand(0))};
        } else if (llvm::isa<mlir::math::RsqrtOp>(op)) {
          arm = SoftArm::RSQRT;
          args = {toBits(opLoc, op->getOperand(0))};
        } else {
          arm = SoftArm::FMA;
          args = {toBits(opLoc, op->getOperand(0)), toBits(opLoc, op->getOperand(1)),
                  toBits(opLoc, op->getOperand(2))};
        }
        mlir::func::FuncOp fn = softArms.get(arm, kF32);
        mlir::Value resBits = builder.create<mlir::func::CallOp>(opLoc, fn, mlir::ValueRange(args)).getResult(0);
        mlir::Value resF32 = builder.create<mlir::arith::BitcastOp>(opLoc, f32, resBits);
        coldMap.map(op->getResult(0), resF32);
      } else {
        // cmpf, negf, absf, copysign, select: cloned cleanly; Phase 2 lowers cmpf/negf/absf/copysign
        // to branch-free integer ops (zero nested scf.ifs).
        builder.clone(*op, coldMap);
      }
    }
    llvm::SmallVector<mlir::Value, 4> coldYields;
    for (mlir::Value out : liveOuts) coldYields.push_back(coldMap.lookup(out));
    builder.create<mlir::scf::YieldOp>(loc, coldYields);
  }

  for (size_t i = 0; i < liveOuts.size(); ++i) {
    liveOuts[i].replaceAllUsesWith(ifOp.getResult(static_cast<unsigned>(i)));
  }
  for (auto it = prefix.rbegin(); it != prefix.rend(); ++it) {
    (*it)->erase();
  }

  if (endIdx < cluster.size()) {
    hoistSubnormalSafeF32ClusterSlice(cluster.drop_front(endIdx), hwOps, softArms);
  }
}

void hoistSubnormalSafeF32Clusters(mlir::ModuleOp module, uint32_t hwOps, SoftArmFunctions& softArms) {
  if ((hwOps & kernelspec::kSpirvHwDenormF32BasicArith) != 0) return;
  llvm::SmallVector<mlir::Block*, 32> blocks;
  module.walk([&](mlir::gpu::LaunchOp launch) {
    launch.getBody().walk([&](mlir::Block* block) {
      if (!isInsideHandGuardedColdElse(block)) blocks.push_back(block);
    });
  });

  for (mlir::Block* block : blocks) {
    llvm::SmallVector<mlir::Operation*, 64> ops;
    for (mlir::Operation& op : block->without_terminator()) ops.push_back(&op);

    llvm::SmallVector<mlir::Operation*, 32> curCluster;
    llvm::DenseSet<mlir::Operation*> inCluster;
    auto flushCluster = [&]() {
      if (curCluster.size() >= 2) {
        hoistSubnormalSafeF32ClusterSlice(curCluster, hwOps, softArms);
      }
      curCluster.clear();
      inCluster.clear();
    };

    for (mlir::Operation* op : ops) {
      if (isF32ClusterEligibleOp(op, hwOps)) {
        curCluster.push_back(op);
        inCluster.insert(op);
        continue;
      }
      if (curCluster.empty()) continue;

      // Allow pure read-only ops (e.g. memref.load, index arithmetic, constants) to stay before
      // the hoisted scf.if as long as they do not depend on any op in the current cluster.
      const bool readOnlyNoRegion =
          op->getNumRegions() == 0 && !llvm::isa<mlir::func::CallOp, mlir::gpu::BarrierOp>(op) &&
          (mlir::isPure(op) || llvm::isa<mlir::memref::LoadOp>(op));
      bool dependsOnCluster = false;
      if (readOnlyNoRegion) {
        for (mlir::Value operand : op->getOperands()) {
          if (mlir::Operation* def = operand.getDefiningOp()) {
            if (inCluster.contains(def)) {
              dependsOnCluster = true;
              break;
            }
          }
        }
      }
      if (!readOnlyNoRegion || dependsOnCluster) {
        flushCluster();
      }
    }
    flushCluster();
  }
}

struct VulkanSubnormalArithmeticPass
    : public mlir::PassWrapper<VulkanSubnormalArithmeticPass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VulkanSubnormalArithmeticPass)

  explicit VulkanSubnormalArithmeticPass(uint8_t widths, uint32_t hwOps = 0)
      : flushingWidths(widths), hardwarePreservedOps(hwOps) {}

  llvm::StringRef getArgument() const override { return "vulkan-subnormal-arithmetic"; }
  llvm::StringRef getDescription() const override {
    return "Return native's IEEE result, gradual underflow included, for every float operation of a width whose "
           "subnormals the device flushes";
  }

  void getDependentDialects(mlir::DialectRegistry& registry) const override {
    registry.insert<mlir::arith::ArithDialect, mlir::math::MathDialect, mlir::scf::SCFDialect,
                    mlir::memref::MemRefDialect, mlir::func::FuncDialect, mlir::vector::VectorDialect>();
  }

  void runOnOperation() override {
    if (flushingWidths == 0) return;
    mlir::ModuleOp module = getOperation();
    mlir::spirv::TargetEnv targetEnv(mlir::spirv::lookupTargetEnvOrDefault(module.getOperation()));
    const bool hasInt64 = targetEnv.allows(mlir::spirv::Capability::Int64);

    // Wave 55B: Hoist region-level S_safe guards across straight-line f32 arithmetic clusters
    // before per-op rewriting. SoftArmFunctions builds pure i32 helpers so the walk below never
    // collects any op inside them.
    SoftArmFunctions softArms(module);
    if (flushingFormat(mlir::Float32Type::get(module.getContext()), flushingWidths).has_value()) {
      hoistSubnormalSafeF32Clusters(module, hardwarePreservedOps, softArms);
    }

    // Collected before any rewrite: the hardware operation each guarded rewrite keeps in its else branch is a clone
    // this walk never sees.
    bool valid = true;
    std::vector<std::pair<mlir::Operation*, Format>> worklist;
    module.walk([&](mlir::Operation* op) {
      if (!readsSubnormals(op)) return;
      mlir::Type type = computeTypeOf(op);
      if (auto shaped = llvm::dyn_cast<mlir::ShapedType>(type)) {
        auto fmt = flushingFormat(shaped.getElementType(), flushingWidths);
        if (!fmt) return;
        if (opPreservedByHardware(op, *fmt, hardwarePreservedOps)) return;
        op->emitOpError("computes on a vector or tensor of a float width whose subnormals the device flushes: the "
                        "subnormal arithmetic legalization (VulkanSoftFloat64.cpp) is scalar");
        valid = false;
        return;
      }
      if (auto format = flushingFormat(type, flushingWidths)) {
        if (!opPreservedByHardware(op, *format, hardwarePreservedOps)) worklist.emplace_back(op, *format);
      }
    });
    if (!valid) {
      signalPassFailure();
      return;
    }
    if (worklist.empty()) return;

    for (const auto& [op, format] : worklist) {
      mlir::OpBuilder builder(op);
      mlir::Value replacement;
      if (!format.isBinary64()) {
        SubnormalRewrite32 rewrite(builder, op, format, softArms);
        replacement = rewrite.rewrite(op);
      } else {
        SubnormalRewrite rewrite(builder, op, format, hasInt64, softArms);
        replacement = rewrite.rewrite(op);
      }
      // A soft arm without a word-pair legalization reported its error on the module: no fallback.
      if (!replacement) {
        signalPassFailure();
        return;
      }
      op->getResult(0).replaceAllUsesWith(replacement);
      op->erase();
    }

    if (!hasInt64 && !VulkanSoftFloat64Pass::emulateWideIntegers(module)) signalPassFailure();
  }

 private:
  uint8_t flushingWidths;
  uint32_t hardwarePreservedOps;
};

// Every 64-bit integer of the module as its exact 32-bit word pair, for a target environment without the Int64
// capability (ADR-0184, TypeLegalization::INT64_WORD_PAIR; legalizeWideIntegers above is the legalization). With the
// capability the pass does nothing, so every kernel of a device with shaderInt64 is unchanged; a module with no 64-bit
// integer is left untouched too. Every carrier takes the trailing memref<Nxi64> element-offset table, so on a device
// without Int64 every carrier module is legalized.
struct VulkanWideIntegerPass : public mlir::PassWrapper<VulkanWideIntegerPass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VulkanWideIntegerPass)

  llvm::StringRef getArgument() const override { return "vulkan-wide-integer"; }
  llvm::StringRef getDescription() const override {
    return "Compute every 64-bit integer exactly on (low, high) 32-bit word pairs for a Vulkan target without the "
           "Int64 capability";
  }

  void getDependentDialects(mlir::DialectRegistry& registry) const override {
    registry.insert<mlir::arith::ArithDialect, mlir::math::MathDialect, mlir::scf::SCFDialect,
                    mlir::memref::MemRefDialect, mlir::func::FuncDialect, mlir::vector::VectorDialect>();
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    mlir::spirv::TargetEnv targetEnv(mlir::spirv::lookupTargetEnvOrDefault(module.getOperation()));
    if (targetEnv.allows(mlir::spirv::Capability::Int64) || !moduleHoldsWideInteger(module)) return;
    if (!legalizeWideIntegers(module)) signalPassFailure();
  }
};

// ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
//  8- and 16-bit integer / BOOL scalar compute on devices without shaderInt8 / shaderInt16 (e.g. Raspberry Pi 4B
//  Broadcom V3D 4.2.14.0: storage8=yes, storage16=yes, int8=no, int16=no, fp16=no, fp64=no, int64=no).
//
//  MLIR's MemRefToSPIRV emulates memref<...xi8> and memref<...xi16> storage buffers as packed 32-bit words via
//  bit-field extraction and atomic insert (emulateLT32BitScalarTypes), but ArithToSPIRV rejects unsigned i8/i16 ops
//  ("bitwidth emulation is not implemented yet on unsigned op") and does not preserve 8/16-bit wrap-around or signed
//  semantics on signed i8/i16 ops. This pass promotes every scalar (and register-tile vector) i8 (when !Int8) and i16
//  (when !Int16) computation to canonical zero-extended i32 ([0, (1<<W)-1], high 32-W bits == 0), preserving bit-exact
//  8/16-bit wrap-around, signedness, comparisons, conversions and BOOL truth values while leaving memref<...xi8>/i16
//  loads and stores at the memory boundary bridged by arith.extui (iW -> i32) and arith.trunci (i32 -> iW).
// ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

bool isEmulatedNarrowScalar(mlir::Type type, bool emulateInt8, bool emulateInt16) {
  auto integer = llvm::dyn_cast<mlir::IntegerType>(type);
  if (!integer || !integer.isSignless()) return false;
  const unsigned w = integer.getWidth();
  return (emulateInt8 && w == 8) || (emulateInt16 && w == 16);
}

bool isEmulatedNarrowValueType(mlir::Type type, bool emulateInt8, bool emulateInt16) {
  if (isEmulatedNarrowScalar(type, emulateInt8, emulateInt16)) return true;
  if (auto vec = llvm::dyn_cast<mlir::VectorType>(type))
    return isEmulatedNarrowScalar(vec.getElementType(), emulateInt8, emulateInt16);
  return false;
}

unsigned narrowScalarBitWidth(mlir::Type type) {
  if (auto integer = llvm::dyn_cast<mlir::IntegerType>(type)) return integer.getWidth();
  if (auto vec = llvm::dyn_cast<mlir::VectorType>(type)) {
    if (auto elem = llvm::dyn_cast<mlir::IntegerType>(vec.getElementType())) return elem.getWidth();
  }
  return 0;
}

mlir::Type promotedNarrowValueType(mlir::Type type, bool emulateInt8, bool emulateInt16) {
  if (isEmulatedNarrowScalar(type, emulateInt8, emulateInt16)) return mlir::IntegerType::get(type.getContext(), 32);
  if (auto vec = llvm::dyn_cast<mlir::VectorType>(type)) {
    if (isEmulatedNarrowScalar(vec.getElementType(), emulateInt8, emulateInt16)) {
      return mlir::VectorType::get(vec.getShape(), mlir::IntegerType::get(type.getContext(), 32));
    }
  }
  return type;
}

bool opHasNarrowScalarIO(mlir::Operation* op, bool emulateInt8, bool emulateInt16) {
  for (mlir::Type t : op->getOperandTypes())
    if (isEmulatedNarrowValueType(t, emulateInt8, emulateInt16)) return true;
  for (mlir::Type t : op->getResultTypes())
    if (isEmulatedNarrowValueType(t, emulateInt8, emulateInt16)) return true;
  return false;
}

bool isSignedNarrowCmp(mlir::arith::CmpIPredicate pred) {
  switch (pred) {
    case mlir::arith::CmpIPredicate::slt:
    case mlir::arith::CmpIPredicate::sle:
    case mlir::arith::CmpIPredicate::sgt:
    case mlir::arith::CmpIPredicate::sge: return true;
    default: return false;
  }
}

bool isNarrowRetypedOnly(mlir::Operation* op, bool emulateInt8, bool emulateInt16) {
  if (llvm::isa<mlir::arith::SelectOp, mlir::arith::AndIOp, mlir::arith::OrIOp, mlir::arith::XOrIOp,
                mlir::arith::DivUIOp, mlir::arith::CeilDivUIOp, mlir::arith::RemUIOp, mlir::arith::ShRUIOp,
                mlir::arith::MinUIOp, mlir::arith::MaxUIOp, mlir::arith::UIToFPOp, mlir::math::CtPopOp,
                mlir::gpu::ShuffleOp, mlir::func::CallOp, mlir::func::ReturnOp, mlir::spirv::CompositeConstructOp,
                mlir::spirv::CompositeExtractOp>(op))
    return true;
  if (auto cmp = llvm::dyn_cast<mlir::arith::CmpIOp>(op)) return !isSignedNarrowCmp(cmp.getPredicate());
  if (llvm::isa_and_nonnull<mlir::scf::SCFDialect>(op->getDialect())) return true;
  // MemRef descriptor/metadata ops only carry memref<...xiW>, never narrow scalar operands/results.
  if (llvm::isa<mlir::memref::DimOp, mlir::memref::SubViewOp, mlir::memref::CastOp, mlir::memref::ReinterpretCastOp,
                mlir::memref::AllocOp, mlir::memref::AllocaOp, mlir::memref::DeallocOp,
                mlir::memref::ExtractStridedMetadataOp>(op))
    return !opHasNarrowScalarIO(op, emulateInt8, emulateInt16);
  return false;
}

bool isNarrowReplacedOp(mlir::Operation* op) {
  if (llvm::isa<mlir::arith::ConstantOp, mlir::arith::AddIOp, mlir::arith::SubIOp, mlir::arith::MulIOp,
                mlir::arith::ShLIOp, mlir::arith::DivSIOp, mlir::arith::CeilDivSIOp, mlir::arith::FloorDivSIOp,
                mlir::arith::RemSIOp, mlir::arith::ShRSIOp, mlir::arith::MinSIOp, mlir::arith::MaxSIOp,
                mlir::arith::SIToFPOp, mlir::arith::FPToSIOp, mlir::arith::FPToUIOp, mlir::arith::ExtUIOp,
                mlir::arith::ExtSIOp, mlir::arith::TruncIOp, mlir::arith::IndexCastOp, mlir::arith::IndexCastUIOp,
                mlir::arith::AddUIExtendedOp, mlir::arith::MulUIExtendedOp, mlir::arith::MulSIExtendedOp,
                mlir::math::AbsIOp, mlir::math::CountLeadingZerosOp, mlir::math::CountTrailingZerosOp>(op))
    return true;
  if (auto cmp = llvm::dyn_cast<mlir::arith::CmpIOp>(op)) return isSignedNarrowCmp(cmp.getPredicate());
  return false;
}

mlir::Value maskNarrowI32(mlir::OpBuilder& b, mlir::Location loc, mlir::Value v32, unsigned width) {
  const uint32_t mask = (width >= 32u) ? 0xFFFFFFFFu : ((uint32_t{1} << width) - 1u);
  mlir::Value maskConst = b.create<mlir::arith::ConstantIntOp>(loc, static_cast<int32_t>(mask), 32);
  return b.create<mlir::arith::AndIOp>(loc, v32, maskConst);
}

mlir::Value sextNarrowI32(mlir::OpBuilder& b, mlir::Location loc, mlir::Value v32, unsigned width) {
  const int32_t shiftAmt = static_cast<int32_t>(32u - width);
  mlir::Value shift = b.create<mlir::arith::ConstantIntOp>(loc, shiftAmt, 32);
  mlir::Value shl = b.create<mlir::arith::ShLIOp>(loc, v32, shift);
  return b.create<mlir::arith::ShRSIOp>(loc, shl, shift);
}

struct NarrowOpRecord {
  mlir::Operation* op = nullptr;
  llvm::SmallVector<mlir::Type, 4> origOperandTypes;
  llvm::SmallVector<mlir::Type, 2> origResultTypes;
};

struct VulkanNarrowIntegerPass
    : public mlir::PassWrapper<VulkanNarrowIntegerPass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VulkanNarrowIntegerPass)

  explicit VulkanNarrowIntegerPass(std::function<bool(mlir::OpPassManager&, const char*)> cleanup = {})
      : cleanup_(std::move(cleanup)) {}

  llvm::StringRef getArgument() const override { return "vulkan-narrow-integer"; }
  llvm::StringRef getDescription() const override {
    return "Emulate 8- and 16-bit integer/BOOL scalar compute in 32-bit integers for Vulkan targets without "
           "shaderInt8 or shaderInt16";
  }

  void getDependentDialects(mlir::DialectRegistry& registry) const override {
    registry.insert<mlir::arith::ArithDialect, mlir::math::MathDialect, mlir::scf::SCFDialect,
                    mlir::memref::MemRefDialect, mlir::func::FuncDialect, mlir::gpu::GPUDialect,
                    mlir::vector::VectorDialect>();
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    mlir::spirv::TargetEnv targetEnv(mlir::spirv::lookupTargetEnvOrDefault(module.getOperation()));
    const bool emulateInt8 = !targetEnv.allows(mlir::spirv::Capability::Int8);
    const bool emulateInt16 = !targetEnv.allows(mlir::spirv::Capability::Int16);
    if (!emulateInt8 && !emulateInt16) return;

    bool valid = true;
    bool any = false;
    llvm::SmallVector<std::pair<mlir::memref::LoadOp, mlir::Type>, 16> narrowLoads;
    llvm::SmallVector<std::pair<mlir::memref::StoreOp, mlir::Type>, 16> narrowStores;
    llvm::SmallVector<NarrowOpRecord, 32> worklist;

    module.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation* op) {
      if (auto load = llvm::dyn_cast<mlir::memref::LoadOp>(op)) {
        if (isEmulatedNarrowScalar(load.getType(), emulateInt8, emulateInt16)) {
          any = true;
          narrowLoads.push_back({load, load.getType()});
        }
        return;
      }
      if (auto store = llvm::dyn_cast<mlir::memref::StoreOp>(op)) {
        mlir::Type valTy = store.getValueToStore().getType();
        if (isEmulatedNarrowScalar(valTy, emulateInt8, emulateInt16)) {
          any = true;
          narrowStores.push_back({store, valTy});
        }
        return;
      }
      if (!opHasNarrowScalarIO(op, emulateInt8, emulateInt16)) return;
      any = true;
      if (isNarrowReplacedOp(op)) {
        // Scalar arithmetic only; composite vector ops (CompositeConstruct/Extract) are in isNarrowRetypedOnly.
        for (mlir::Type t : op->getOperandTypes()) {
          if (llvm::isa<mlir::VectorType>(t) && isEmulatedNarrowValueType(t, emulateInt8, emulateInt16)) {
            op->emitOpError("holds a narrow-integer vector in arithmetic: VulkanNarrowIntegerPass is scalar");
            valid = false;
            return;
          }
        }
        for (mlir::Type t : op->getResultTypes()) {
          if (llvm::isa<mlir::VectorType>(t) && isEmulatedNarrowValueType(t, emulateInt8, emulateInt16)) {
            op->emitOpError("produces a narrow-integer vector in arithmetic: VulkanNarrowIntegerPass is scalar");
            valid = false;
            return;
          }
        }
        NarrowOpRecord rec;
        rec.op = op;
        rec.origOperandTypes.assign(op->getOperandTypes().begin(), op->getOperandTypes().end());
        rec.origResultTypes.assign(op->getResultTypes().begin(), op->getResultTypes().end());
        worklist.push_back(std::move(rec));
        return;
      }
      if (isNarrowRetypedOnly(op, emulateInt8, emulateInt16)) return;
      op->emitOpError("on narrow integer (i8/i16) has no VulkanNarrowIntegerPass lowering on a device without "
                      "shaderInt8/shaderInt16");
      valid = false;
    });

    module.walk([&](mlir::Block* block) {
      for (mlir::BlockArgument arg : block->getArguments())
        if (isEmulatedNarrowValueType(arg.getType(), emulateInt8, emulateInt16)) any = true;
    });

    if (!valid) {
      signalPassFailure();
      return;
    }
    if (!any) return;

    // 1. Bridge narrow memref.load results to canonical zero-extended i32 via arith.extui.
    llvm::DenseSet<mlir::Operation*> boundaryExtOps;
    for (auto& [load, origTy] : narrowLoads) {
      mlir::OpBuilder b(load->getContext());
      b.setInsertionPointAfter(load);
      mlir::Value ext = b.create<mlir::arith::ExtUIOp>(load.getLoc(), b.getI32Type(), load.getResult());
      boundaryExtOps.insert(ext.getDefiningOp());
      load.getResult().replaceAllUsesExcept(ext, ext.getDefiningOp());
    }

    // 2. Retype block arguments, func.func signatures, and structural/passthrough op results in place.
    module.walk([&](mlir::Block* block) {
      for (mlir::BlockArgument arg : block->getArguments()) {
        if (isEmulatedNarrowValueType(arg.getType(), emulateInt8, emulateInt16)) {
          arg.setType(promotedNarrowValueType(arg.getType(), emulateInt8, emulateInt16));
        }
      }
    });
    module.walk([&](mlir::func::FuncOp fn) {
      llvm::SmallVector<mlir::Type, 4> inputs;
      bool changed = false;
      for (mlir::Type t : fn.getFunctionType().getInputs()) {
        mlir::Type nt = promotedNarrowValueType(t, emulateInt8, emulateInt16);
        changed |= (nt != t);
        inputs.push_back(nt);
      }
      llvm::SmallVector<mlir::Type, 2> results;
      for (mlir::Type t : fn.getFunctionType().getResults()) {
        mlir::Type nt = promotedNarrowValueType(t, emulateInt8, emulateInt16);
        changed |= (nt != t);
        results.push_back(nt);
      }
      if (changed) fn.setType(mlir::FunctionType::get(fn.getContext(), inputs, results));
    });
    module.walk([&](mlir::Operation* op) {
      if (boundaryExtOps.contains(op)) return;
      if (llvm::isa<mlir::memref::LoadOp, mlir::memref::StoreOp>(op)) return;
      if (!isNarrowRetypedOnly(op, emulateInt8, emulateInt16)) return;
      for (mlir::OpResult res : op->getResults()) {
        if (isEmulatedNarrowValueType(res.getType(), emulateInt8, emulateInt16)) {
          res.setType(promotedNarrowValueType(res.getType(), emulateInt8, emulateInt16));
        }
      }
    });

    // 3. Lower every recorded arithmetic / comparison / conversion op in program order.
    for (const NarrowOpRecord& rec : worklist) {
      mlir::Operation* op = rec.op;
      mlir::OpBuilder b(op);
      const mlir::Location loc = op->getLoc();
      mlir::Type i32 = b.getI32Type();

      if (auto cst = llvm::dyn_cast<mlir::arith::ConstantOp>(op)) {
        auto intAttr = llvm::dyn_cast<mlir::IntegerAttr>(cst.getValue());
        if (!intAttr) {
          op->emitOpError("non-integer constant on narrow integer type");
          signalPassFailure();
          return;
        }
        const int32_t zextVal = static_cast<int32_t>(intAttr.getValue().getZExtValue());
        mlir::Value repl = b.create<mlir::arith::ConstantIntOp>(loc, zextVal, 32);
        cst.getResult().replaceAllUsesWith(repl);
        op->erase();
        continue;
      }

      if (auto add = llvm::dyn_cast<mlir::arith::AddIOp>(op)) {
        const unsigned w = narrowScalarBitWidth(rec.origResultTypes[0]);
        mlir::Value sum = b.create<mlir::arith::AddIOp>(loc, add.getLhs(), add.getRhs());
        add.getResult().replaceAllUsesWith(maskNarrowI32(b, loc, sum, w));
        op->erase();
        continue;
      }
      if (auto sub = llvm::dyn_cast<mlir::arith::SubIOp>(op)) {
        const unsigned w = narrowScalarBitWidth(rec.origResultTypes[0]);
        mlir::Value diff = b.create<mlir::arith::SubIOp>(loc, sub.getLhs(), sub.getRhs());
        sub.getResult().replaceAllUsesWith(maskNarrowI32(b, loc, diff, w));
        op->erase();
        continue;
      }
      if (auto mul = llvm::dyn_cast<mlir::arith::MulIOp>(op)) {
        const unsigned w = narrowScalarBitWidth(rec.origResultTypes[0]);
        mlir::Value prod = b.create<mlir::arith::MulIOp>(loc, mul.getLhs(), mul.getRhs());
        mul.getResult().replaceAllUsesWith(maskNarrowI32(b, loc, prod, w));
        op->erase();
        continue;
      }
      if (auto shl = llvm::dyn_cast<mlir::arith::ShLIOp>(op)) {
        const unsigned w = narrowScalarBitWidth(rec.origResultTypes[0]);
        mlir::Value shifted = b.create<mlir::arith::ShLIOp>(loc, shl.getLhs(), shl.getRhs());
        shl.getResult().replaceAllUsesWith(maskNarrowI32(b, loc, shifted, w));
        op->erase();
        continue;
      }

      if (auto cmp = llvm::dyn_cast<mlir::arith::CmpIOp>(op)) {
        const unsigned w = narrowScalarBitWidth(rec.origOperandTypes[0]);
        mlir::Value lhs = sextNarrowI32(b, loc, cmp.getLhs(), w);
        mlir::Value rhs = sextNarrowI32(b, loc, cmp.getRhs(), w);
        mlir::Value repl = b.create<mlir::arith::CmpIOp>(loc, cmp.getPredicate(), lhs, rhs);
        cmp.getResult().replaceAllUsesWith(repl);
        op->erase();
        continue;
      }

      if (auto div = llvm::dyn_cast<mlir::arith::DivSIOp>(op)) {
        const unsigned w = narrowScalarBitWidth(rec.origResultTypes[0]);
        mlir::Value q = b.create<mlir::arith::DivSIOp>(loc, sextNarrowI32(b, loc, div.getLhs(), w),
                                                       sextNarrowI32(b, loc, div.getRhs(), w));
        div.getResult().replaceAllUsesWith(maskNarrowI32(b, loc, q, w));
        op->erase();
        continue;
      }
      if (auto cdiv = llvm::dyn_cast<mlir::arith::CeilDivSIOp>(op)) {
        const unsigned w = narrowScalarBitWidth(rec.origResultTypes[0]);
        mlir::Value q = b.create<mlir::arith::CeilDivSIOp>(loc, sextNarrowI32(b, loc, cdiv.getLhs(), w),
                                                           sextNarrowI32(b, loc, cdiv.getRhs(), w));
        cdiv.getResult().replaceAllUsesWith(maskNarrowI32(b, loc, q, w));
        op->erase();
        continue;
      }
      if (auto fdiv = llvm::dyn_cast<mlir::arith::FloorDivSIOp>(op)) {
        const unsigned w = narrowScalarBitWidth(rec.origResultTypes[0]);
        mlir::Value q = b.create<mlir::arith::FloorDivSIOp>(loc, sextNarrowI32(b, loc, fdiv.getLhs(), w),
                                                            sextNarrowI32(b, loc, fdiv.getRhs(), w));
        fdiv.getResult().replaceAllUsesWith(maskNarrowI32(b, loc, q, w));
        op->erase();
        continue;
      }
      if (auto rem = llvm::dyn_cast<mlir::arith::RemSIOp>(op)) {
        const unsigned w = narrowScalarBitWidth(rec.origResultTypes[0]);
        mlir::Value r = b.create<mlir::arith::RemSIOp>(loc, sextNarrowI32(b, loc, rem.getLhs(), w),
                                                       sextNarrowI32(b, loc, rem.getRhs(), w));
        rem.getResult().replaceAllUsesWith(maskNarrowI32(b, loc, r, w));
        op->erase();
        continue;
      }
      if (auto shrsi = llvm::dyn_cast<mlir::arith::ShRSIOp>(op)) {
        const unsigned w = narrowScalarBitWidth(rec.origResultTypes[0]);
        // Shift amount rhs is already canonical unsigned [0, (1<<w)-1]; sign-extend only lhs.
        mlir::Value s = b.create<mlir::arith::ShRSIOp>(loc, sextNarrowI32(b, loc, shrsi.getLhs(), w), shrsi.getRhs());
        shrsi.getResult().replaceAllUsesWith(maskNarrowI32(b, loc, s, w));
        op->erase();
        continue;
      }
      if (auto mins = llvm::dyn_cast<mlir::arith::MinSIOp>(op)) {
        const unsigned w = narrowScalarBitWidth(rec.origResultTypes[0]);
        mlir::Value m = b.create<mlir::arith::MinSIOp>(loc, sextNarrowI32(b, loc, mins.getLhs(), w),
                                                       sextNarrowI32(b, loc, mins.getRhs(), w));
        mins.getResult().replaceAllUsesWith(maskNarrowI32(b, loc, m, w));
        op->erase();
        continue;
      }
      if (auto maxs = llvm::dyn_cast<mlir::arith::MaxSIOp>(op)) {
        const unsigned w = narrowScalarBitWidth(rec.origResultTypes[0]);
        mlir::Value m = b.create<mlir::arith::MaxSIOp>(loc, sextNarrowI32(b, loc, maxs.getLhs(), w),
                                                       sextNarrowI32(b, loc, maxs.getRhs(), w));
        maxs.getResult().replaceAllUsesWith(maskNarrowI32(b, loc, m, w));
        op->erase();
        continue;
      }
      if (auto absi = llvm::dyn_cast<mlir::math::AbsIOp>(op)) {
        const unsigned w = narrowScalarBitWidth(rec.origResultTypes[0]);
        mlir::Value a = b.create<mlir::math::AbsIOp>(loc, sextNarrowI32(b, loc, absi.getOperand(), w));
        absi.getResult().replaceAllUsesWith(maskNarrowI32(b, loc, a, w));
        op->erase();
        continue;
      }
      if (auto ctlz = llvm::dyn_cast<mlir::math::CountLeadingZerosOp>(op)) {
        const unsigned w = narrowScalarBitWidth(rec.origResultTypes[0]);
        mlir::Value lz32 = b.create<mlir::math::CountLeadingZerosOp>(loc, ctlz.getOperand());
        mlir::Value bias = b.create<mlir::arith::ConstantIntOp>(loc, static_cast<int32_t>(32u - w), 32);
        ctlz.getResult().replaceAllUsesWith(b.create<mlir::arith::SubIOp>(loc, lz32, bias));
        op->erase();
        continue;
      }
      if (auto cttz = llvm::dyn_cast<mlir::math::CountTrailingZerosOp>(op)) {
        const unsigned w = narrowScalarBitWidth(rec.origResultTypes[0]);
        mlir::Value sentinel = b.create<mlir::arith::ConstantIntOp>(loc, static_cast<int32_t>(uint32_t{1} << w), 32);
        mlir::Value guarded = b.create<mlir::arith::OrIOp>(loc, cttz.getOperand(), sentinel);
        cttz.getResult().replaceAllUsesWith(b.create<mlir::math::CountTrailingZerosOp>(loc, guarded));
        op->erase();
        continue;
      }

      if (auto addExt = llvm::dyn_cast<mlir::arith::AddUIExtendedOp>(op)) {
        const unsigned w = narrowScalarBitWidth(rec.origResultTypes[0]);
        const uint32_t mask = (uint32_t{1} << w) - 1u;
        mlir::Value sum = b.create<mlir::arith::AddIOp>(loc, addExt.getLhs(), addExt.getRhs());
        mlir::Value maskConst = b.create<mlir::arith::ConstantIntOp>(loc, static_cast<int32_t>(mask), 32);
        mlir::Value lo = b.create<mlir::arith::AndIOp>(loc, sum, maskConst);
        mlir::Value carry = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ugt, sum, maskConst);
        addExt.getSum().replaceAllUsesWith(lo);
        addExt.getOverflow().replaceAllUsesWith(carry);
        op->erase();
        continue;
      }
      if (auto mulu = llvm::dyn_cast<mlir::arith::MulUIExtendedOp>(op)) {
        const unsigned w = narrowScalarBitWidth(rec.origResultTypes[0]);
        mlir::Value prod = b.create<mlir::arith::MulIOp>(loc, mulu.getLhs(), mulu.getRhs());
        mlir::Value lo = maskNarrowI32(b, loc, prod, w);
        mlir::Value shift = b.create<mlir::arith::ConstantIntOp>(loc, static_cast<int32_t>(w), 32);
        mlir::Value hi = maskNarrowI32(b, loc, b.create<mlir::arith::ShRUIOp>(loc, prod, shift), w);
        mulu.getLow().replaceAllUsesWith(lo);
        mulu.getHigh().replaceAllUsesWith(hi);
        op->erase();
        continue;
      }
      if (auto muls = llvm::dyn_cast<mlir::arith::MulSIExtendedOp>(op)) {
        const unsigned w = narrowScalarBitWidth(rec.origResultTypes[0]);
        mlir::Value prod = b.create<mlir::arith::MulIOp>(loc, sextNarrowI32(b, loc, muls.getLhs(), w),
                                                         sextNarrowI32(b, loc, muls.getRhs(), w));
        mlir::Value lo = maskNarrowI32(b, loc, prod, w);
        mlir::Value shift = b.create<mlir::arith::ConstantIntOp>(loc, static_cast<int32_t>(w), 32);
        mlir::Value hi = maskNarrowI32(b, loc, b.create<mlir::arith::ShRSIOp>(loc, prod, shift), w);
        muls.getLow().replaceAllUsesWith(lo);
        muls.getHigh().replaceAllUsesWith(hi);
        op->erase();
        continue;
      }

      if (auto sitofp = llvm::dyn_cast<mlir::arith::SIToFPOp>(op)) {
        const unsigned w = narrowScalarBitWidth(rec.origOperandTypes[0]);
        mlir::Value repl =
            b.create<mlir::arith::SIToFPOp>(loc, rec.origResultTypes[0], sextNarrowI32(b, loc, sitofp.getIn(), w));
        sitofp.getResult().replaceAllUsesWith(repl);
        op->erase();
        continue;
      }
      if (auto fptosi = llvm::dyn_cast<mlir::arith::FPToSIOp>(op)) {
        const unsigned w = narrowScalarBitWidth(rec.origResultTypes[0]);
        mlir::Value wide = b.create<mlir::arith::FPToSIOp>(loc, i32, fptosi.getIn());
        fptosi.getResult().replaceAllUsesWith(maskNarrowI32(b, loc, wide, w));
        op->erase();
        continue;
      }
      if (auto fptoui = llvm::dyn_cast<mlir::arith::FPToUIOp>(op)) {
        const unsigned w = narrowScalarBitWidth(rec.origResultTypes[0]);
        mlir::Value wide = b.create<mlir::arith::FPToUIOp>(loc, i32, fptoui.getIn());
        fptoui.getResult().replaceAllUsesWith(maskNarrowI32(b, loc, wide, w));
        op->erase();
        continue;
      }

      if (auto extui = llvm::dyn_cast<mlir::arith::ExtUIOp>(op)) {
        const mlir::Type origSrc = rec.origOperandTypes[0];
        const mlir::Type origDst = rec.origResultTypes[0];
        const bool srcNarrow = isEmulatedNarrowScalar(origSrc, emulateInt8, emulateInt16);
        const bool dstNarrow = isEmulatedNarrowScalar(origDst, emulateInt8, emulateInt16);
        mlir::Value in = extui.getIn();
        mlir::Value repl;
        if (!srcNarrow && dstNarrow) {
          // e.g. i1 -> iW (or native i8 -> emulated i16): zero-extend directly into canonical i32.
          repl = (in.getType() == i32) ? in : mlir::Value(b.create<mlir::arith::ExtUIOp>(loc, i32, in));
        } else if (srcNarrow && dstNarrow) {
          // Emulated i8 -> emulated i16: already canonical zero-extended i32 in [0, 255].
          repl = in;
        } else {
          // srcNarrow -> non-narrow dst (native i16, i32, or i64).
          const unsigned dstW = narrowScalarBitWidth(origDst);
          if (dstW == 32) {
            repl = in;
          } else if (dstW > 32) {
            repl = b.create<mlir::arith::ExtUIOp>(loc, origDst, in);
          } else {
            repl = b.create<mlir::arith::TruncIOp>(loc, origDst, in);
          }
        }
        extui.getResult().replaceAllUsesWith(repl);
        op->erase();
        continue;
      }

      if (auto extsi = llvm::dyn_cast<mlir::arith::ExtSIOp>(op)) {
        const mlir::Type origSrc = rec.origOperandTypes[0];
        const mlir::Type origDst = rec.origResultTypes[0];
        const bool srcNarrow = isEmulatedNarrowScalar(origSrc, emulateInt8, emulateInt16);
        const bool dstNarrow = isEmulatedNarrowScalar(origDst, emulateInt8, emulateInt16);
        const unsigned srcW = narrowScalarBitWidth(origSrc);
        const unsigned dstW = narrowScalarBitWidth(origDst);
        mlir::Value in = extsi.getIn();
        mlir::Value repl;
        if (srcW == 1 && dstNarrow) {
          const uint32_t mask = (uint32_t{1} << dstW) - 1u;
          mlir::Value ones = b.create<mlir::arith::ConstantIntOp>(loc, static_cast<int32_t>(mask), 32);
          mlir::Value zero = b.create<mlir::arith::ConstantIntOp>(loc, 0, 32);
          repl = b.create<mlir::arith::SelectOp>(loc, in, ones, zero);
        } else if (!srcNarrow && dstNarrow) {
          mlir::Value s = b.create<mlir::arith::ExtSIOp>(loc, i32, in);
          repl = maskNarrowI32(b, loc, s, dstW);
        } else if (srcNarrow && dstNarrow) {
          repl = maskNarrowI32(b, loc, sextNarrowI32(b, loc, in, srcW), dstW);
        } else {
          mlir::Value s = sextNarrowI32(b, loc, in, srcW);
          if (dstW == 32) {
            repl = s;
          } else if (dstW > 32) {
            repl = b.create<mlir::arith::ExtSIOp>(loc, origDst, s);
          } else {
            repl = b.create<mlir::arith::TruncIOp>(loc, origDst, s);
          }
        }
        extsi.getResult().replaceAllUsesWith(repl);
        op->erase();
        continue;
      }

      if (auto trunci = llvm::dyn_cast<mlir::arith::TruncIOp>(op)) {
        const mlir::Type origSrc = rec.origOperandTypes[0];
        const mlir::Type origDst = rec.origResultTypes[0];
        const bool srcNarrow = isEmulatedNarrowScalar(origSrc, emulateInt8, emulateInt16);
        const bool dstNarrow = isEmulatedNarrowScalar(origDst, emulateInt8, emulateInt16);
        const unsigned dstW = narrowScalarBitWidth(origDst);
        mlir::Value in = trunci.getIn();
        mlir::Value repl;
        if (srcNarrow && !dstNarrow) {
          // e.g. iW -> i1 (or emulated i16 -> native i8)
          repl = b.create<mlir::arith::TruncIOp>(loc, origDst, in);
        } else if (srcNarrow && dstNarrow) {
          // emulated i16 -> emulated i8
          repl = maskNarrowI32(b, loc, in, dstW);
        } else {
          // non-narrow src (i64, i32, or native i16) -> emulated iW
          mlir::Value as32 = in;
          const unsigned srcW = narrowScalarBitWidth(origSrc);
          if (srcW > 32) {
            as32 = b.create<mlir::arith::TruncIOp>(loc, i32, in);
          } else if (srcW < 32) {
            as32 = b.create<mlir::arith::ExtUIOp>(loc, i32, in);
          }
          repl = maskNarrowI32(b, loc, as32, dstW);
        }
        trunci.getResult().replaceAllUsesWith(repl);
        op->erase();
        continue;
      }

      if (auto idxCast = llvm::dyn_cast<mlir::arith::IndexCastOp>(op)) {
        const mlir::Type origSrc = rec.origOperandTypes[0];
        const mlir::Type origDst = rec.origResultTypes[0];
        mlir::Value repl;
        if (isEmulatedNarrowScalar(origSrc, emulateInt8, emulateInt16)) {
          repl = b.create<mlir::arith::IndexCastOp>(
              loc, origDst, sextNarrowI32(b, loc, idxCast.getIn(), narrowScalarBitWidth(origSrc)));
        } else {
          mlir::Value as32 = b.create<mlir::arith::IndexCastOp>(loc, i32, idxCast.getIn());
          repl = maskNarrowI32(b, loc, as32, narrowScalarBitWidth(origDst));
        }
        idxCast.getResult().replaceAllUsesWith(repl);
        op->erase();
        continue;
      }

      if (auto idxCastUi = llvm::dyn_cast<mlir::arith::IndexCastUIOp>(op)) {
        const mlir::Type origSrc = rec.origOperandTypes[0];
        const mlir::Type origDst = rec.origResultTypes[0];
        mlir::Value repl;
        if (isEmulatedNarrowScalar(origSrc, emulateInt8, emulateInt16)) {
          repl = b.create<mlir::arith::IndexCastUIOp>(loc, origDst, idxCastUi.getIn());
        } else {
          mlir::Value as32 = b.create<mlir::arith::IndexCastUIOp>(loc, i32, idxCastUi.getIn());
          repl = maskNarrowI32(b, loc, as32, narrowScalarBitWidth(origDst));
        }
        idxCastUi.getResult().replaceAllUsesWith(repl);
        op->erase();
        continue;
      }

      op->emitOpError("unexpected narrow-integer op in VulkanNarrowIntegerPass worklist");
      signalPassFailure();
      return;
    }

    // 4. Bridge canonical i32 values back to narrow memref.store operands via arith.trunci.
    llvm::DenseSet<mlir::Operation*> boundaryTruncOps;
    for (auto& [store, origTy] : narrowStores) {
      mlir::OpBuilder b(store);
      mlir::Value trunc = b.create<mlir::arith::TruncIOp>(store.getLoc(), origTy, store.getValueToStore());
      boundaryTruncOps.insert(trunc.getDefiningOp());
      store.getValueMutable().assign(trunc);
    }

    // 5. Verify no non-boundary scalar narrow integer remains anywhere in the module.
    bool leftover = false;
    module.walk([&](mlir::Operation* op) {
      if (llvm::isa<mlir::memref::LoadOp, mlir::memref::StoreOp>(op)) return;
      if (boundaryExtOps.contains(op) || boundaryTruncOps.contains(op)) return;
      if (!opHasNarrowScalarIO(op, emulateInt8, emulateInt16)) return;
      op->emitOpError("still holds a narrow integer (i8/i16) after VulkanNarrowIntegerPass");
      leftover = true;
    });
    if (leftover) {
      signalPassFailure();
      return;
    }

    if (cleanup_) {
      mlir::OpPassManager nestedPm(mlir::ModuleOp::getOperationName());
      if (!cleanup_(nestedPm, "after narrow integer emulation") || mlir::failed(runPipeline(nestedPm, module))) {
        signalPassFailure();
      }
    }
  }

 private:
  std::function<bool(mlir::OpPassManager&, const char*)> cleanup_;
};

}  // namespace

std::unique_ptr<mlir::Pass> createVulkanSoftFloat64Pass() { return std::make_unique<VulkanSoftFloat64Pass>(); }

std::unique_ptr<mlir::Pass> createVulkanWideIntegerPass() { return std::make_unique<VulkanWideIntegerPass>(); }

std::unique_ptr<mlir::Pass> createVulkanSubnormalArithmeticPass(uint8_t flushingWidths,
                                                                uint32_t hardwarePreservedOps) {
  return std::make_unique<VulkanSubnormalArithmeticPass>(flushingWidths, hardwarePreservedOps);
}

// ── VulkanIndexRangeProver (VulkanIndexRangeProver.h) ─────────────────────────

namespace {

// IntegerRangeAnalysis that also reads the range an emitter states on an operation (kernelspec::kSpirvIndexRangeAttribute,
// SpirvIndexRange.h: [low, high] every result provably holds, e.g. a NARROW SHAPE_TABLE extent). Each 64-bit-storage
// result's inferred range is intersected with the statement before it joins the lattice. An operation with no
// statement, or one that infers no range, is visited exactly as upstream visits it
// (IntegerRangeAnalysis::visitOperation). A statement only narrows what is inferred to what the emitter proves, so the
// fixpoint stays sound. It is placed on straight-line values only, so upstream's widening of a loop-variant yielded
// result does not arise for them.
class StatedIntegerRangeAnalysis final : public mlir::dataflow::IntegerRangeAnalysis {
 public:
  using IntegerRangeAnalysis::IntegerRangeAnalysis;

  mlir::LogicalResult visitOperation(mlir::Operation* op,
                                     llvm::ArrayRef<const mlir::dataflow::IntegerValueRangeLattice*> operands,
                                     llvm::ArrayRef<mlir::dataflow::IntegerValueRangeLattice*> results) override {
    const auto stated = op->getAttrOfType<mlir::DenseI64ArrayAttr>(kernelspec::kSpirvIndexRangeAttribute);
    auto inferrable = llvm::dyn_cast<mlir::InferIntRangeInterface>(op);
    if (!stated || stated.size() != 2 || !inferrable) return IntegerRangeAnalysis::visitOperation(op, operands, results);
    llvm::SmallVector<mlir::IntegerValueRange> argRanges;
    argRanges.reserve(operands.size());
    for (const mlir::dataflow::IntegerValueRangeLattice* lattice : operands) argRanges.push_back(lattice->getValue());
    const int64_t low = stated[0];
    const int64_t high = stated[1];
    auto join = [&](mlir::Value value, const mlir::IntegerValueRange& inferred) {
      auto result = llvm::dyn_cast<mlir::OpResult>(value);
      if (!result) return;
      mlir::IntegerValueRange bounded = inferred;
      if (!inferred.isUninitialized() && inferred.getValue().smin().getBitWidth() == 64) {
        const mlir::ConstantIntRanges statement = mlir::ConstantIntRanges::fromSigned(
            llvm::APInt(64, static_cast<uint64_t>(low), true), llvm::APInt(64, static_cast<uint64_t>(high), true));
        bounded = mlir::IntegerValueRange(inferred.getValue().intersection(statement));
      }
      mlir::dataflow::IntegerValueRangeLattice* lattice = results[result.getResultNumber()];
      propagateIfChanged(lattice, lattice->join(bounded));
    };
    inferrable.inferResultRangesFromOptional(argRanges, join);
    return mlir::success();
  }
};

constexpr int64_t kProverInt32Min = std::numeric_limits<int32_t>::min();
constexpr int64_t kProverInt32Max = std::numeric_limits<int32_t>::max();
constexpr int64_t kProverUint32Max = std::numeric_limits<uint32_t>::max();
// A row's slice is a few dozen values; past this depth a value is not proven.
constexpr int kProverMaxDepth = 64;

bool proverIntegral(mlir::Type type) { return type.isIndex() || llvm::isa<mlir::IntegerType>(type); }

// An operation that reads its index operands unsigned: their 32-bit and 64-bit unsigned readings agree only in
// [0, UINT32_MAX].
bool proverReadsUnsigned(mlir::Operation* op) {
  if (llvm::isa<mlir::arith::DivUIOp, mlir::arith::CeilDivUIOp, mlir::arith::RemUIOp, mlir::arith::MinUIOp,
                mlir::arith::MaxUIOp, mlir::arith::ShRUIOp>(op))
    return true;
  if (auto cmp = llvm::dyn_cast<mlir::arith::CmpIOp>(op)) {
    switch (cmp.getPredicate()) {
      case mlir::arith::CmpIPredicate::ult:
      case mlir::arith::CmpIPredicate::ule:
      case mlir::arith::CmpIPredicate::ugt:
      case mlir::arith::CmpIPredicate::uge:
        return true;
      default:
        return false;
    }
  }
  return false;
}

// addi / subi / muli with no overflow flags. On operands that each fit a signed 32-bit integer the 64-bit result is
// exact, and its low 32 bits are the 32-bit result. A flag would make a 32-bit overflow poison instead.
bool proverLowWordExact(mlir::Operation* op) {
  if (!llvm::isa<mlir::arith::AddIOp, mlir::arith::SubIOp, mlir::arith::MulIOp>(op)) return false;
  auto flagged = llvm::dyn_cast<mlir::arith::ArithIntegerOverflowFlagsInterface>(op);
  return !flagged || flagged.getOverflowAttr().getValue() == mlir::arith::IntegerOverflowFlags::none;
}

}  // namespace

VulkanIndexRangeProver::VulkanIndexRangeProver(mlir::Operation* root) {
  solver_.load<mlir::dataflow::DeadCodeAnalysis>();
  solver_.load<StatedIntegerRangeAnalysis>();
  ready_ = mlir::succeeded(solver_.initializeAndRun(root));
}

bool VulkanIndexRangeProver::nonNegative(mlir::Value value) {
  if (!value.getType().isIndex()) return false;
  const std::optional<std::pair<int64_t, int64_t>> range = provenRange(value);
  return range && range->first >= 0 && range->second <= kProverInt32Max;
}

std::optional<std::pair<int64_t, int64_t>> VulkanIndexRangeProver::provenRange(mlir::Value value) {
  return rangeRead(value, false);
}

bool VulkanIndexRangeProver::divisionFits32(mlir::Operation* op) {
  if (op->getNumOperands() != 2) return false;
  const bool isSigned = llvm::isa<mlir::arith::DivSIOp, mlir::arith::RemSIOp>(op);
  const bool isUnsigned = llvm::isa<mlir::arith::DivUIOp, mlir::arith::RemUIOp>(op);
  if (!isSigned && !isUnsigned) return false;
  const std::optional<std::pair<int64_t, int64_t>> a = rangeRead(op->getOperand(0), isUnsigned);
  const std::optional<std::pair<int64_t, int64_t>> d = rangeRead(op->getOperand(1), isUnsigned);
  if (!a || !d) return false;
  if (isUnsigned) return a->first >= 0 && a->second <= kProverUint32Max && d->first >= 0 && d->second <= kProverUint32Max;
  if (a->first < kProverInt32Min || a->second > kProverInt32Max || d->first < kProverInt32Min ||
      d->second > kProverInt32Max)
    return false;
  // The one 32-bit overflow, INT32_MIN / -1, cannot occur when either operand's range excludes its value.
  return a->first > kProverInt32Min || d->first > -1 || d->second < -1;
}

std::optional<std::pair<int64_t, int64_t>> VulkanIndexRangeProver::signedRange(mlir::Value value) {
  const auto* lattice = solver_.lookupState<mlir::dataflow::IntegerValueRangeLattice>(value);
  if (lattice == nullptr || lattice->getValue().isUninitialized()) return std::nullopt;
  const mlir::ConstantIntRanges& range = lattice->getValue().getValue();
  if (range.smin().getBitWidth() > 64) return std::nullopt;
  return std::make_pair(range.smin().getSExtValue(), range.smax().getSExtValue());
}

std::optional<std::pair<int64_t, int64_t>> VulkanIndexRangeProver::rangeRead(mlir::Value value, bool unsignedRead) {
  if (!ready_ || !proverIntegral(value.getType()) || !sliceFits(value, unsignedRead, 0)) return std::nullopt;
  return signedRange(value);
}

bool VulkanIndexRangeProver::sliceFits(mlir::Value value, bool unsignedRead, int depth) {
  if (depth > kProverMaxDepth) return false;
  const bool readUnsigned = unsignedRead && value.getType().isIndex();
  llvm::DenseMap<mlir::Value, bool>& decided = readUnsigned ? fitsUnsigned_ : fitsSigned_;
  const auto known = decided.find(value);
  if (known != decided.end()) return known->second;
  // False while this value's own slice is decided: a slice reaching its own value again proves nothing. SSA slices are
  // acyclic here (loop-carried and other region values are refused), so this only guards the impossible case. A false
  // cached by the depth cut-off is conservative: it only keeps a general form.
  decided[value] = false;
  const bool fits = producerFits(value, readUnsigned, depth);
  decided[value] = fits;
  return fits;
}

bool VulkanIndexRangeProver::producerFits(mlir::Value value, bool unsignedRead, int depth) {
  const mlir::Type type = value.getType();
  if (!proverIntegral(type)) return true;
  if (type.isIndex()) {
    const std::optional<std::pair<int64_t, int64_t>> range = signedRange(value);
    if (!range) return false;
    if (unsignedRead && range->first < 0) return false;
    if (range->first < kProverInt32Min || range->second > kProverInt32Max) {
      mlir::Operation* producer = value.getDefiningOp();
      if (!unsignedRead || range->second > kProverUint32Max || producer == nullptr || !proverLowWordExact(producer))
        return false;
      for (mlir::Value operand : producer->getOperands())
        if (!sliceFits(operand, false, depth + 1)) return false;
      return true;
    }
  }
  if (auto argument = llvm::dyn_cast<mlir::BlockArgument>(value)) return blockArgumentFits(argument, depth);
  mlir::Operation* producer = value.getDefiningOp();
  if (producer == nullptr || producer->getNumRegions() != 0) return false;
  const bool readerUnsigned = proverReadsUnsigned(producer);
  for (mlir::Value operand : producer->getOperands())
    if (!sliceFits(operand, readerUnsigned, depth + 1)) return false;
  return true;
}

bool VulkanIndexRangeProver::blockArgumentFits(mlir::BlockArgument argument, int depth) {
  mlir::Operation* owner = argument.getOwner()->getParentOp();
  if (auto launch = llvm::dyn_cast_or_null<mlir::gpu::LaunchOp>(owner))
    return argument.getOwner() == &launch.getBody().front();
  auto loop = llvm::dyn_cast_or_null<mlir::LoopLikeOpInterface>(owner);
  if (!loop) return false;
  const std::optional<mlir::Value> inductionVariable = loop.getSingleInductionVar();
  if (!inductionVariable || *inductionVariable != argument) return false;
  const std::optional<mlir::OpFoldResult> lower = loop.getSingleLowerBound();
  const std::optional<mlir::OpFoldResult> upper = loop.getSingleUpperBound();
  const std::optional<mlir::OpFoldResult> step = loop.getSingleStep();
  if (!lower || !upper || !step) return false;
  const std::optional<std::pair<int64_t, int64_t>> lowerRange = boundRange(*lower, depth);
  const std::optional<std::pair<int64_t, int64_t>> upperRange = boundRange(*upper, depth);
  const std::optional<std::pair<int64_t, int64_t>> stepRange = boundRange(*step, depth);
  if (!lowerRange || !upperRange || !stepRange || stepRange->first < 1) return false;
  // Every bound fits 32 bits (boundRange), so this sum cannot overflow 64.
  return upperRange->second - 1 + stepRange->second <= kProverInt32Max;
}

// A loop bound's signed [min, max] within 32 bits, its computation's slice checked when it is a value.
std::optional<std::pair<int64_t, int64_t>> VulkanIndexRangeProver::boundRange(mlir::OpFoldResult bound, int depth) {
  if (auto attribute = llvm::dyn_cast<mlir::Attribute>(bound)) {
    auto integer = llvm::dyn_cast<mlir::IntegerAttr>(attribute);
    if (!integer || integer.getValue().getBitWidth() > 64) return std::nullopt;
    const int64_t constant = integer.getValue().getSExtValue();
    if (constant < kProverInt32Min || constant > kProverInt32Max) return std::nullopt;
    return std::make_pair(constant, constant);
  }
  const mlir::Value value = llvm::dyn_cast_if_present<mlir::Value>(bound);
  if (!value || !proverIntegral(value.getType()) || !sliceFits(value, false, depth + 1)) return std::nullopt;
  const std::optional<std::pair<int64_t, int64_t>> range = signedRange(value);
  if (!range || range->first < kProverInt32Min || range->second > kProverInt32Max) return std::nullopt;
  return range;
}

namespace {

// Every SPIR-V invocation builtin (LocalInvocationId, WorkgroupId, NumWorkgroups, WorkgroupSize, GlobalInvocationId,
// SubgroupLocalInvocationId, SubgroupId, NumSubgroups, SubgroupSize) is an unsigned 32-bit integer, and upstream
// GPUToSPIRV widens one to `index` with OpUConvert (GPUToSPIRV.cpp, the launch-config conversions). A lane that widens
// a builtin-valued `index` itself (arith.index_cast, e.g. SimtTokens.h's simtPositions over the thread id) asks for a
// sign extension instead: OpSConvert of the 32-bit index once it lowers, or a sign-extended high word under
// INT64_WORD_PAIR. This pass makes such a widening the unsigned one (arith.index_castui: OpUConvert, or a zero high
// word) whenever the operand is provably non-negative on the target, where the sign and zero extensions are the same
// value; the widened value, and all arithmetic on positions after it, stay signed, as the central position contract (a
// signed 64-bit position register, LaneIndexBridge) requires. Two deciders, in order:
//   - BuiltinValueEvaluator (below): an operand EQUAL to a builtin -- a gpu.launch's block / thread id or grid / block
//     size argument, or a gpu id / dimension operation -- by exact identities alone, each holding for every input: a
//     lane builds its row from the builtins (SpirvSimtLane.h: blockId * rowsPerGroup + threadId / lanesPerRow), which
//     equals the thread id when the grid is one workgroup wide and a row takes one lane. The pass runs ahead of every
//     wide-integer legalization, before any cleanup has folded that row, so it decides the equality itself.
//   - VulkanIndexRangeProver (VulkanIndexRangeProver.h): any other operand that IntegerRangeAnalysis proves
//     non-negative at the target's index width. Examples: that same row on a grid more than one workgroup wide, or a
//     row bounded by a NARROW SHAPE_TABLE extent (the range SpirvSimtLane.h states on it).
// Why the second decider exists (ADR-0194 Vulkan leg, 2026-11-25): lavapipe (llvmpipe, LLVM 14.0.0) evaluates a signed
// 64-bit comparison of the OpSConvert of a non-negative builtin-derived row wrongly. Serving the cached kernels of
// VulkanConvPoolResizeTest's 48 red cases (resize_nearest_neighbor [2,5,7,3]->[2,9,9,3], max/avgpool2d_bp
// FLOAT/HALF/BF16) with ONLY the OpSConvert of the row WorkgroupId.x * C + LocalInvocationId.x changed to OpUConvert
// turned all 48 green with no other case changing; the same kernels served unchanged through the same path stayed
// 48 red. The SPIR-V is valid either way; the unsigned widening is the one the value's range defines.
class BuiltinValueEvaluator {
 public:
  // What an `index` value provably holds: the constant 0, exactly one builtin's value, or neither.
  enum class Held { UNKNOWN, ZERO, BUILTIN };

  explicit BuiltinValueEvaluator(mlir::ModuleOp module) {
    module.walk([&](mlir::gpu::LaunchOp launch) {
      const mlir::gpu::KernelDim3 blockIds = launch.getBlockIds();
      const mlir::gpu::KernelDim3 threadIds = launch.getThreadIds();
      // gpu.launch FoldLaunchArguments (GPUDialect.cpp): an id whose size OPERAND is the constant 1 is 0.
      sizeOf_[blockIds.x] = launch.getGridSizeX();
      sizeOf_[blockIds.y] = launch.getGridSizeY();
      sizeOf_[blockIds.z] = launch.getGridSizeZ();
      sizeOf_[threadIds.x] = launch.getBlockSizeX();
      sizeOf_[threadIds.y] = launch.getBlockSizeY();
      sizeOf_[threadIds.z] = launch.getBlockSizeZ();
      for (const mlir::gpu::KernelDim3& dims : {blockIds, threadIds, launch.getGridSize(), launch.getBlockSize()}) {
        builtins_.insert(dims.x);
        builtins_.insert(dims.y);
        builtins_.insert(dims.z);
      }
    });
  }

  Held evaluate(mlir::Value value, int depth = 0) {
    // Conservative by construction: a depth cut-off, an unrecognized producer, a block argument that is not a launch
    // builtin and a size that is not the constant 1 all answer UNKNOWN, which leaves the cast signed.
    if (depth > kMaxDepth) return Held::UNKNOWN;
    if (auto known = held_.find(value); known != held_.end()) return known->second;
    const Held result = evaluateUncached(value, depth);
    // A depth-cut UNKNOWN cached here is conservative: it only ever leaves a cast signed.
    held_[value] = result;
    return result;
  }

 private:
  Held evaluateUncached(mlir::Value value, int depth) {
    if (mlir::matchPattern(value, mlir::m_Zero())) return Held::ZERO;
    // An id ranges over [0, size), so the id of a dimension whose size operand is the constant 1 is 0 (gpu.launch
    // FoldLaunchArguments, mlir/lib/Dialect/GPU/IR/GPUDialect.cpp:1179-1195).
    if (auto size = sizeOf_.find(value); size != sizeOf_.end() && mlir::matchPattern(size->second, mlir::m_One()))
      return Held::ZERO;
    if (builtins_.contains(value)) return Held::BUILTIN;
    mlir::Operation* producer = value.getDefiningOp();
    if (producer == nullptr) return Held::UNKNOWN;
    if (llvm::isa<mlir::gpu::ThreadIdOp, mlir::gpu::BlockIdOp, mlir::gpu::GlobalIdOp, mlir::gpu::BlockDimOp,
                  mlir::gpu::GridDimOp, mlir::gpu::LaneIdOp, mlir::gpu::SubgroupIdOp, mlir::gpu::NumSubgroupsOp,
                  mlir::gpu::SubgroupSizeOp, mlir::gpu::ClusterIdOp, mlir::gpu::ClusterDimOp,
                  mlir::gpu::ClusterBlockIdOp, mlir::gpu::ClusterDimBlocksOp>(producer))
      return Held::BUILTIN;
    // x + 0 = x (arith::AddIOp::fold, mlir/lib/Dialect/Arith/IR/ArithOps.cpp:395); 0 + x = x by commutativity of the
    // wrapping add.
    if (auto add = llvm::dyn_cast<mlir::arith::AddIOp>(producer)) {
      const Held lhs = evaluate(add.getLhs(), depth + 1);
      const Held rhs = evaluate(add.getRhs(), depth + 1);
      if (lhs == Held::ZERO) return rhs;
      if (rhs == Held::ZERO) return lhs;
      return Held::UNKNOWN;
    }
    // x * 0 = 0 (arith::MulIOp::fold, ArithOps.cpp:520); 0 * x = 0 by commutativity of the wrapping multiply.
    if (auto mul = llvm::dyn_cast<mlir::arith::MulIOp>(producer)) {
      if (evaluate(mul.getLhs(), depth + 1) == Held::ZERO || evaluate(mul.getRhs(), depth + 1) == Held::ZERO)
        return Held::ZERO;
      return Held::UNKNOWN;
    }
    // x /u 1 = x (arith::DivUIOp::fold, ArithOps.cpp:688). No rule for 0 /u y: it is not an identity at y = 0.
    if (auto div = llvm::dyn_cast<mlir::arith::DivUIOp>(producer)) {
      if (mlir::matchPattern(div.getRhs(), mlir::m_One())) return evaluate(div.getLhs(), depth + 1);
      return Held::UNKNOWN;
    }
    // x %u 1 = 0 (arith::RemUIOp::fold, ArithOps.cpp:906). No rule for 0 %u y, for the same reason.
    if (auto rem = llvm::dyn_cast<mlir::arith::RemUIOp>(producer)) {
      if (mlir::matchPattern(rem.getRhs(), mlir::m_One())) return Held::ZERO;
      return Held::UNKNOWN;
    }
    return Held::UNKNOWN;
  }

  // A row's expression is a handful of operations deep; past this the operand is not a builtin's value.
  static constexpr int kMaxDepth = 16;
  llvm::DenseMap<mlir::Value, mlir::Value> sizeOf_;
  llvm::DenseSet<mlir::Value> builtins_;
  llvm::DenseMap<mlir::Value, Held> held_;
};

class SpirvBuiltinUnsignedWideningPass final
    : public mlir::PassWrapper<SpirvBuiltinUnsignedWideningPass, mlir::OperationPass<mlir::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SpirvBuiltinUnsignedWideningPass)

  llvm::StringRef getArgument() const override { return "sd-spirv-builtin-unsigned-widening"; }
  llvm::StringRef getDescription() const override {
    return "Widen a provably non-negative index unsigned (arith.index_cast -> arith.index_castui)";
  }

  void runOnOperation() override {
    BuiltinValueEvaluator evaluator(getOperation());
    // Built on the first operand the evaluator does not settle: a module whose casts are all builtins runs no analysis.
    std::optional<VulkanIndexRangeProver> prover;
    std::vector<mlir::arith::IndexCastOp> casts;
    getOperation().walk([&](mlir::arith::IndexCastOp cast) {
      const mlir::Value source = cast.getIn();
      if (!source.getType().isIndex()) return;
      if (evaluator.evaluate(source) == BuiltinValueEvaluator::Held::BUILTIN) {
        casts.push_back(cast);
        return;
      }
      if (!prover) prover.emplace(getOperation().getOperation());
      if (prover->nonNegative(source)) casts.push_back(cast);
    });
    for (mlir::arith::IndexCastOp cast : casts) {
      mlir::OpBuilder builder(cast);
      const mlir::Value widened =
          builder.create<mlir::arith::IndexCastUIOp>(cast.getLoc(), cast.getType(), cast.getIn());
      cast.getResult().replaceAllUsesWith(widened);
      cast.erase();
    }
  }
};

// Runs BF16 storage legalization AFTER Stage 1 (createVulkanOpLoweringPass) has actually emitted any
// intermediate bf16 truncf/extf/select operations (e.g. fused FLOAT -> BFLOAT16 -> FLOAT/DOUBLE segments
// whose module inputs/outputs are f32/f64 and therefore carry no bf16 before Stage 1 runs).
// Also skips ArithEmulateUnsupportedFloats when no bf16 arithmetic/math op exists, because MLIR's
// ArithEmulateUnsupportedFloats maps bf16 -> f32 and erases explicit f32->bf16->f32 rounding pairs.
class VulkanDeferredBFloat16LoweringPass
    : public mlir::PassWrapper<VulkanDeferredBFloat16LoweringPass, mlir::OperationPass<mlir::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VulkanDeferredBFloat16LoweringPass)

  explicit VulkanDeferredBFloat16LoweringPass(const char* producer,
                                              std::function<bool(mlir::OpPassManager&, const char*)> cleanup)
      : producer_(producer), cleanup_(std::move(cleanup)) {}

  mlir::StringRef getArgument() const final { return "vulkan-deferred-bf16-lowering"; }
  mlir::StringRef getDescription() const final {
    return "Lower bf16 storage and conversions after Stage 1 lowering emits intermediate bf16 ops";
  }

  void runOnOperation() final {
    mlir::ModuleOp module = getOperation();
    if (sd::mlirpasses::firstBFloat16Operation(module) == nullptr) return;
    bool needsBf16ArithEmulation = false;
    module.walk([&](mlir::Operation* op) {
      if (needsBf16ArithEmulation) return;
      if (llvm::isa<mlir::arith::TruncFOp, mlir::arith::ExtFOp, mlir::arith::BitcastOp, mlir::arith::SelectOp,
                    mlir::arith::ConstantOp, mlir::memref::LoadOp, mlir::memref::StoreOp, mlir::func::ReturnOp>(op)) {
        return;
      }
      if (kernelspec::spirvSubgroupBitMover(op)) return;
      if (mlir::Dialect* d = op->getDialect(); d != nullptr && llvm::isa<mlir::scf::SCFDialect>(d)) return;
      auto hasBf16Value = [](mlir::TypeRange types) {
        for (mlir::Type t : types) {
          if (t.isBF16()) return true;
          if (auto vec = llvm::dyn_cast<mlir::VectorType>(t); vec && vec.getElementType().isBF16()) return true;
        }
        return false;
      };
      if (hasBf16Value(op->getOperandTypes()) || hasBf16Value(op->getResultTypes())) {
        needsBf16ArithEmulation = true;
      }
    });
    mlir::OpPassManager nestedPm(mlir::ModuleOp::getOperationName());
    if (needsBf16ArithEmulation) {
#ifdef SD_MLIR_HAS_MATH_DIALECT
      mlir::math::MathExtendToSupportedTypesOptions mathOptions;
      mathOptions.extraTypeStrs.push_back("f16");
      nestedPm.addPass(mlir::math::createMathExtendToSupportedTypes(mathOptions));
#endif
      mlir::arith::ArithEmulateUnsupportedFloatsOptions emulateOptions;
      emulateOptions.sourceTypeStrs.push_back("bf16");
      emulateOptions.targetTypeStr = "f32";
      nestedPm.addPass(mlir::arith::createArithEmulateUnsupportedFloats(emulateOptions));
    }
    nestedPm.addPass(
        std::make_unique<sd::mlirpasses::BFloat16StoragePass>(producer_, &kernelspec::spirvSubgroupBitMover));
    if (cleanup_ && !cleanup_(nestedPm, "after the BF16 software lowering")) {
      signalPassFailure();
      return;
    }
    if (mlir::failed(runPipeline(nestedPm, module))) {
      signalPassFailure();
    }
  }

 private:
  const char* producer_;
  std::function<bool(mlir::OpPassManager&, const char*)> cleanup_;
};

// Recursively inspect MLIR types (peeling ShapedType / ComplexType) to see if any
// operation or function signature in `module` references a type matching `pred`.
template <typename Pred>
bool moduleHasTypeMatching(mlir::ModuleOp module, Pred&& pred) {
  auto matches = [&](auto& self, mlir::Type t) -> bool {
    if (!t) return false;
    if (pred(t)) return true;
    if (auto shaped = llvm::dyn_cast<mlir::ShapedType>(t)) return self(self, shaped.getElementType());
    if (auto complex = llvm::dyn_cast<mlir::ComplexType>(t)) return self(self, complex.getElementType());
    if (auto fn = llvm::dyn_cast<mlir::FunctionType>(t)) {
      for (mlir::Type it : fn.getInputs())
        if (self(self, it)) return true;
      for (mlir::Type rt : fn.getResults())
        if (self(self, rt)) return true;
    }
    return false;
  };
  bool found = false;
  module.walk([&](mlir::Operation* op) {
    if (found) return mlir::WalkResult::interrupt();
    for (mlir::Type t : op->getOperandTypes()) {
      if (matches(matches, t)) {
        found = true;
        return mlir::WalkResult::interrupt();
      }
    }
    for (mlir::Type t : op->getResultTypes()) {
      if (matches(matches, t)) {
        found = true;
        return mlir::WalkResult::interrupt();
      }
    }
    if (auto func = llvm::dyn_cast<mlir::FunctionOpInterface>(op)) {
      if (matches(matches, func.getFunctionType())) {
        found = true;
        return mlir::WalkResult::interrupt();
      }
    }
    return mlir::WalkResult::advance();
  });
  return found;
}

bool moduleContainsF64(mlir::ModuleOp module) {
  return moduleHasTypeMatching(module, [](mlir::Type t) { return t.isF64(); });
}

bool moduleContainsI64(mlir::ModuleOp module) {
  return moduleHasTypeMatching(module, [](mlir::Type t) { return t.isInteger(64); });
}

bool moduleContainsF16(mlir::ModuleOp module) {
  return moduleHasTypeMatching(module, [](mlir::Type t) { return t.isF16(); });
}

// Run cleanup (Canonicalizer + CSE) before 64-bit emulation only when the module
// actually contains f64 (when !fp64) or i64 (when !int64) operations.
class VulkanPreEmulationCleanupPass
    : public mlir::PassWrapper<VulkanPreEmulationCleanupPass, mlir::OperationPass<mlir::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VulkanPreEmulationCleanupPass)

  VulkanPreEmulationCleanupPass(bool checkF64, bool checkI64,
                                std::function<bool(mlir::OpPassManager&, const char*)> cleanup)
      : checkF64_(checkF64), checkI64_(checkI64), cleanup_(std::move(cleanup)) {}

  mlir::StringRef getArgument() const final { return "vulkan-pre-emulation-cleanup"; }
  mlir::StringRef getDescription() const final {
    return "Run Canonicalizer + CSE before 64-bit emulation only when f64/i64 ops are present";
  }

  void runOnOperation() final {
    if (!cleanup_) return;
    mlir::ModuleOp module = getOperation();
    const bool needed = (checkF64_ && moduleContainsF64(module)) || (checkI64_ && moduleContainsI64(module));
    if (!needed) return;
    mlir::OpPassManager nestedPm(mlir::ModuleOp::getOperationName());
    if (!cleanup_(nestedPm, "before 64-bit emulation")) {
      signalPassFailure();
      return;
    }
    if (mlir::failed(runPipeline(nestedPm, module))) signalPassFailure();
  }

 private:
  bool checkF64_;
  bool checkI64_;
  std::function<bool(mlir::OpPassManager&, const char*)> cleanup_;
};

// Run VulkanSoftFloat64Pass(+optional inter-stage cleanup) only when f64 is present
// after Stage 1 lowering; skips redundant Canonicalizer+CSE on pure f32/i32 shaders.
class VulkanDeferredSoftFloat64Pass
    : public mlir::PassWrapper<VulkanDeferredSoftFloat64Pass, mlir::OperationPass<mlir::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VulkanDeferredSoftFloat64Pass)

  VulkanDeferredSoftFloat64Pass(bool deferWideInt, std::function<bool(mlir::OpPassManager&, const char*)> cleanup)
      : deferWideInt_(deferWideInt), cleanup_(std::move(cleanup)) {}

  mlir::StringRef getArgument() const final { return "vulkan-deferred-soft-f64"; }
  mlir::StringRef getDescription() const final {
    return "Run soft-f64 legalization and inter-stage cleanup only when f64 ops are present";
  }

  void runOnOperation() final {
    mlir::ModuleOp module = getOperation();
    if (!moduleContainsF64(module)) return;
    mlir::OpPassManager nestedPm(mlir::ModuleOp::getOperationName());
    nestedPm.addPass(std::make_unique<VulkanSoftFloat64Pass>(deferWideInt_));
    if (deferWideInt_ && cleanup_ && !cleanup_(nestedPm, "between soft-f64 and wide-int")) {
      signalPassFailure();
      return;
    }
    if (mlir::failed(runPipeline(nestedPm, module))) signalPassFailure();
  }

 private:
  bool deferWideInt_;
  std::function<bool(mlir::OpPassManager&, const char*)> cleanup_;
};

// Run HALF software lowering + cleanup only when f16 is actually present after Stage 1
// lowering (matching VulkanDeferredBFloat16LoweringPass above).
class VulkanDeferredHalfLoweringPass
    : public mlir::PassWrapper<VulkanDeferredHalfLoweringPass, mlir::OperationPass<mlir::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VulkanDeferredHalfLoweringPass)

  VulkanDeferredHalfLoweringPass(const char* producer,
                                 std::function<bool(mlir::OpPassManager&, const char*)> cleanup)
      : producer_(producer), cleanup_(std::move(cleanup)) {}

  mlir::StringRef getArgument() const final { return "vulkan-deferred-half-lowering"; }
  mlir::StringRef getDescription() const final {
    return "Lower f16 storage and arithmetic after Stage 1 lowering only when f16 ops are present";
  }

  void runOnOperation() final {
    mlir::ModuleOp module = getOperation();
    if (!moduleContainsF16(module)) return;
    mlir::PassManager nestedPm(module.getContext());
    nestedPm.enableVerifier(false);
    sd::mlirpasses::addHalfSoftwareLowering(nestedPm, producer_, &kernelspec::spirvSubgroupBitMover,
                                            &kernelspec::populateHalfBitsConversionPatterns);
    if (cleanup_ && !cleanup_(nestedPm, "after the HALF software lowering")) {
      signalPassFailure();
      return;
    }
    if (mlir::failed(runPipeline(nestedPm, module))) signalPassFailure();
  }

 private:
  const char* producer_;
  std::function<bool(mlir::OpPassManager&, const char*)> cleanup_;
};

}  // namespace

bool addSpirvLegalizationPasses(mlir::PassManager& pm, mlir::ModuleOp module,
                                const kernelspec::SpirvTargetProfile& profile, const SpirvLegalizationStage& stage) {
  (void)module;
  auto cleanup = [&](const char* stageName) { return !stage.cleanup || stage.cleanup(pm, stageName); };

  // Builtins first, before the 64-bit integer group (VulkanSoftFloat64Pass and VulkanWideIntegerPass both legalize
  // wide integers): a builtin widens unsigned on every target, natively (OpUConvert) and on the 32-bit word pair (a
  // zero high word) alike.
  pm.addPass(std::make_unique<SpirvBuiltinUnsignedWideningPass>());

  // The f64 / 64-bit integer group. When software 64-bit emulation is active (!fp64 or !int64), fold
  // constants and prune dead branches BEFORE expanding f64/i64 ops (e.g. MatchCondition's 15 mode
  // branches) and again between soft-f64 and wide-int so Canonicalizer never sees an unpruned 100x
  // expansion of dead bitwise ops on fp64-less/int64-less devices such as Raspberry Pi 4 v3dv.
  // Each pre/inter-stage cleanup is gated at pass execution time on the presence of f64/i64 ops so
  // pure-f32/i32 shaders skip redundant Canonicalizer+CSE passes.
  bool integerGroup = false;
  if (!profile.fp64 || !profile.int64) {
    pm.addPass(std::make_unique<VulkanPreEmulationCleanupPass>(!profile.fp64, !profile.int64, stage.cleanup));
  }
  if (profile.flavor == kernelspec::SpirvFlavor::SHADER || !profile.fp64) {
    pm.addPass(createVulkanF64MathExpansionPass());
    integerGroup = true;
  }
  if (!profile.fp64) {
    pm.addPass(std::make_unique<VulkanDeferredSoftFloat64Pass>(!profile.int64, stage.cleanup));
    integerGroup = true;
  }
  if (!profile.int64) {
    pm.addPass(createVulkanWideIntegerPass());
    integerGroup = true;
  }
  if (stage.afterIntegerLegalization) {
    stage.afterIntegerLegalization(pm);
    integerGroup = true;
  }
  if (integerGroup && !cleanup("after the Stage 1 lowerings")) return false;

  // BF16 (the Triton contract: bf16 carriers, f32 compute, RNE store), checked at pass execution time
  // after Stage 1 lowering has materialized any intermediate bf16 ops (e.g. fused f32 -> bf16 -> f32/f64).
  pm.addPass(std::make_unique<VulkanDeferredBFloat16LoweringPass>(stage.producer, stage.cleanup));
  // HALF (TypeLegalization::FP16_WIDEN_NARROW, ADR-0184) where it is not native. Checked at pass execution
  // time (after Stage 1 lowering materializes any NARROW/bitcast f16 ops) so pure-f32 shaders pay zero
  // Canonicalizer+CSE cost on devices without native fp16 storage (e.g. Raspberry Pi 4B V3D).
  if (!kernelspec::spirvNativeHalfStorage(profile)) {
    pm.addPass(std::make_unique<VulkanDeferredHalfLoweringPass>(stage.producer, stage.cleanup));
  }
  // 8- and 16-bit integer / BOOL scalar compute on devices without shaderInt8 or shaderInt16 (e.g. Raspberry Pi 4B
  // Broadcom V3D 4.2): promote all i8 (when !int8) and i16 (when !int16) compute ops to exact 32-bit integer arithmetic
  // while leaving memref<...xi8/i16> boundary loads/stores for MemRefToSPIRV's packed 32-bit word emulation. Placed
  // before VulkanSubnormalArithmeticPass (and running cleanup only when narrow-int ops exist) so pure-f32 shaders pay
  // zero Canonicalizer cost over soft-subnormal expansions.
  if (!profile.int8 || !profile.int16) {
    pm.addPass(std::make_unique<VulkanNarrowIntegerPass>(stage.cleanup));
  }
  // Uniform subnormals (ADR-0177 amendment) for each hardware width whose subnormals the target flushes, after the
  // bf16 / half lowerings (their compute is f32 by then) and before the conversion legalizations, which own extf /
  // truncf.
  const uint8_t flushingWidths = kernelspec::spirvFlushingFloatWidths(profile);
  if (flushingWidths != 0) {
    pm.addPass(createVulkanSubnormalArithmeticPass(flushingWidths, profile.hardwareDenormPreserveOps));
  }
  // FLOAT32 <-> DOUBLE: the FConvert operand of the widen is binary32, so the exactness gate is the Float32 bit
  // (or an empirically proved hardware f32 <-> f64 conversion probe).
  if ((kernelspec::spirvEffectiveDenormPreserveMask(profile) & 0x2u) == 0 &&
      (profile.hardwareDenormPreserveOps & kernelspec::kSpirvHwDenormF32F64Conv) == 0) {
    pm.addPass(kernelspec::createF32F64SubnormalWidenPass());
    // The widen / narrow legalization computes on the binary64 bit pattern in i64 (sign at bit 63, the magnitude mask
    // 0x7FFF_FFFF_FFFF_FFFF), after the wide-integer group above: without Int64 those words are split here, as
    // VulkanSubnormalArithmeticPass splits its own. A module with no 64-bit integer left is untouched.
    if (!profile.int64) pm.addPass(createVulkanWideIntegerPass());
  }
  // HALF <-> FLOAT32: exact natively only with f16 and f32 subnormals and f16 infinities / NaNs preserved.
  if (!kernelspec::spirvHalfConversionNativeExact(profile)) pm.addPass(kernelspec::createF16F32SubnormalWidenPass());
  return true;
}

}  // namespace graph
}  // namespace sd

#endif  // (HAVE_VULKAN || HAVE_LEVELZERO) && HAVE_MLIR
