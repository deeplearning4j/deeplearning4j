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

#if HAVE_MLIR

#include <graph/cpu/CpuIRBuilder.h>
#include <graph/GraphAnalysisUtils.h>
#include <graph/DspDiagnostics.h>
#include <graph/LegacyOpTypeCodes.h>
#include <helpers/logger.h>
#include <helpers/shape.h>
#include <system/Environment.h>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"

#if __has_include("mlir/Dialect/Math/IR/Math.h")
#include "mlir/Dialect/Math/IR/Math.h"
#define SD_CPUIR_HAS_MATH 1
#endif

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cmath>
#include <functional>
#include <limits>
#include <sstream>
#include <unordered_set>
#include <vector>

namespace sd {
namespace graph {

namespace {

std::string toLower(const std::string& s) {
  std::string result = s;
  std::transform(result.begin(), result.end(), result.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return result;
}

// ── Reduction contract ──────────────────────────────────────────────────────
// Mirrors classifyOrderedReduction/buildOrderedReductionLayout in TritonIRBuilder_module.cpp
// and the argument resolution of the native reduce_* ops. Every REDUCTION-category op the
// CPU builder admits must classify here; anything else is rejected by analyzeSegment so the
// segment executes natively instead of computing a different reduction.
enum class CpuReductionKind {
  SUM,
  MEAN,
  MAX,
  MIN,
  PROD,
  NORM1,      // sum(|x|)
  NORM2,      // sqrt(sum(x^2))
  NORM_MAX,   // max(|x|)
  VARIANCE,   // sum((x - mean)^2) / (n or n - 1)
  STDEV,      // sqrt(variance)
  LOGSUMEXP,  // log(sum(exp(x - shift))) + shift
  UNSUPPORTED
};

// Lower-case and drop '_' so reduce_sum / ReduceSum / reducesum and norm_max / normmax agree.
std::string reductionKey(const std::string& opName) {
  std::string key;
  key.reserve(opName.size());
  for (unsigned char c : opName) {
    if (c == '_') continue;
    key.push_back(static_cast<char>(std::tolower(c)));
  }
  return key;
}

CpuReductionKind classifyCpuReduction(const std::string& opName) {
  const std::string key = reductionKey(opName);
  if (key == "reducesum" || key == "sum") return CpuReductionKind::SUM;
  if (key == "reducemean" || key == "mean") return CpuReductionKind::MEAN;
  if (key == "reducemax" || key == "max") return CpuReductionKind::MAX;
  if (key == "reducemin" || key == "min") return CpuReductionKind::MIN;
  if (key == "reduceprod" || key == "prod") return CpuReductionKind::PROD;
  if (key == "reducenorm1" || key == "norm1") return CpuReductionKind::NORM1;
  if (key == "reducenorm2" || key == "norm2") return CpuReductionKind::NORM2;
  if (key == "reducenormmax" || key == "normmax") return CpuReductionKind::NORM_MAX;
  if (key == "reducevariance") return CpuReductionKind::VARIANCE;
  if (key == "reducestdev") return CpuReductionKind::STDEV;
  if (key == "reducelogsumexp" || key == "logsumexp") return CpuReductionKind::LOGSUMEXP;
  return CpuReductionKind::UNSUPPORTED;
}

bool cpuReductionNeedsMathDialect(CpuReductionKind kind) {
  switch (kind) {
    case CpuReductionKind::NORM1:
    case CpuReductionKind::NORM2:
    case CpuReductionKind::NORM_MAX:
    case CpuReductionKind::STDEV:
    case CpuReductionKind::LOGSUMEXP:
      return true;
    default:
      return false;
  }
}

// Legacy op numbers (loops/legacy_ops.h).
constexpr int kLegacyStatsVariance = 0;              // SUMMARY_STATS_OPS: Variance ("var")
constexpr int kLegacyStatsStandardDeviation = 1;     // SUMMARY_STATS_OPS: StandardDeviation ("std")
constexpr int kLegacyTransformSameClipByValue = 19;  // TRANSFORM_SAME_OPS: ops.h ClipByValue

// The legacy summary-stats variance / standard deviation (LegacyStatsOp). Its iArgs are
// [biasCorrected, dims...], unlike the reduce_* ops, so it is identified by family and number.
bool isLegacyStatsVarianceSlot(const NativeSlot& slot) {
  return slot.legacy.legacyOpType == LEGACY_STATS &&
         (slot.legacy.legacyOpNum == kLegacyStatsVariance ||
          slot.legacy.legacyOpNum == kLegacyStatsStandardDeviation);
}

// The declared custom op clipbyvalue: its registered name or its one DECLARE_SYN "ClipByValue"
// (the name the Java op sends), on a declarable slot. No case folding, and "clamp" /
// "clip_by_value" are not libnd4j ops (same contract as TritonIRBuilder_module.cpp).
bool isDeclarableClipByValueSlot(const NativeSlot& slot) {
  return slot.legacy.legacyOpType == LEGACY_NOT_SET &&
         (slot.ident.opName == "clipbyvalue" || slot.ident.opName == "ClipByValue");
}

// The legacy TRANSFORM_SAME ops.h ClipByValue: bounds are extraParams (tArgs), cast to the
// element type, z = d1 > params[1] ? params[1] : (d1 < params[0] ? params[0] : d1), no lo < hi check.
bool isLegacyClipByValueSlot(const NativeSlot& slot) {
  return slot.legacy.legacyOpType == LEGACY_TRANSFORM_SAME &&
         slot.legacy.legacyOpNum == kLegacyTransformSameClipByValue;
}

// ── Legacy TRANSFORM_STRICT activations ──────────────────────────────────────
// The Java ops Tanh, HardSigmoid, SELU, Erf, Erfc, GELU, PreciseGELU and Mish are BaseTransformStrictOp:
// their slots carry LEGACY_TRANSFORM_STRICT and the loops/legacy_ops.h number, and eager runs the
// ops.h functor (X = float) per element. emitUnaryElementwise reproduces exactly those functors, so a
// slot is lowered only when its name AND its legacy family/number name the same functor. The
// declarable tanh / selu / hardsigmoid ops are declined: they dispatch to platform helpers (oneDNN,
// MLIR, ACL, Accelerate) whose results are not the ops.h formulas.
struct CpuStrictActivation {
  const char* opName;  // Java opName() == slot name
  int strictOpNum;     // TRANSFORM_STRICT_OPS number (loops/legacy_ops.h)
  bool needsMath;      // lowering uses the MLIR math dialect (erf/erfc call libm directly)
};

const CpuStrictActivation* findCpuStrictActivation(const std::string& lowerName) {
  static const CpuStrictActivation kActivations[] = {
      {"tanh", 29, true},  {"hard_sigmoid", 36, false}, {"selu", 42, true},          {"erf", 45, false},
      {"erfc", 50, false}, {"gelu", 53, true},          {"precise_gelu", 55, true}, {"mish", 57, true},
  };
  for (const auto& activation : kActivations) {
    if (lowerName == activation.opName) return &activation;
  }
  return nullptr;
}

const CpuStrictActivation* findCpuStrictActivationByNum(int strictOpNum) {
  for (const char* name : {"tanh", "hard_sigmoid", "selu", "erf", "erfc", "gelu", "precise_gelu", "mish"}) {
    const CpuStrictActivation* activation = findCpuStrictActivation(name);
    if (activation->strictOpNum == strictOpNum) return activation;
  }
  return nullptr;
}

// precise_gelu is not keyed by the shared category table; a legacy strict slot carrying one of the
// numbers above is unary element-wise whatever the table says about its name.
bool isCpuStrictActivationSlot(const NativeSlot& slot) {
  return slot.legacy.legacyOpType == LEGACY_TRANSFORM_STRICT &&
         findCpuStrictActivationByNum(slot.legacy.legacyOpNum) != nullptr;
}

// The category the CPU builder lowers a slot under: the shared table by exact op name, except for
// the legacy ops identified by family and number above (whose slot names the table does not key).
TritonOpCategory cpuCategoryOf(const NativeSlot& slot) {
  if (isLegacyStatsVarianceSlot(slot)) return TritonOpCategory::REDUCTION;
  if (isLegacyClipByValueSlot(slot)) return TritonOpCategory::UNARY_ELEMENTWISE;
  if (isCpuStrictActivationSlot(slot)) return TritonOpCategory::UNARY_ELEMENTWISE;
  const auto& table = getOpCategoryTable();
  auto it = table.find(slot.ident.opName);
  return it != table.end() ? it->second : TritonOpCategory::UNSUPPORTED;
}

// The reduce_* name emitReductionOp classifies for a slot (legacy stats map to their reduce form).
std::string cpuReductionOpName(const NativeSlot& slot) {
  if (isLegacyStatsVarianceSlot(slot)) {
    return slot.legacy.legacyOpNum == kLegacyStatsVariance ? "reduce_variance" : "reduce_stdev";
  }
  return slot.ident.opName;
}

// Same resolution as reduce_variance / reduce_stdev: when bArgs are present they are
// {keepDims, biasCorrected} and tArgs are ignored; otherwise tArgs carry the same pair.
// LegacyStatsOp: biasCorrected = INT_ARG(0) > 0.
bool resolveReductionBiasCorrected(const NativeSlot& slot) {
  if (isLegacyStatsVarianceSlot(slot)) {
    return slot.args.numIArgs > 0 && slot.args.iArgs != nullptr && slot.args.iArgs[0] > 0;
  }
  if (slot.args.numBArgs > 0) {
    return slot.args.numBArgs > 1 && slot.args.bArgs != nullptr && slot.args.bArgs[1];
  }
  if (slot.args.numTArgs > 1 && slot.args.tArgs != nullptr) return slot.args.tArgs[1] != 0.0;
  return false;
}

// Reduction axes from iArgs (negative axes normalized, duplicates collapsed, returned sorted);
// no iArgs means a full reduction, as in the native reduce ops. Axes delivered as an input
// tensor are rejected by the caller: their values are not part of the compiled-kernel cache key.
// LegacyStatsOp reads dims from iArgs[1..]; no dims, or the single dim INT_MAX, is a full
// reduction there.
bool resolveReductionAxes(const NativeSlot& slot, int rank, std::vector<int>& axes, std::string& reason) {
  axes.clear();
  const LongType* dims = slot.args.iArgs;
  int numDims = slot.args.iArgs != nullptr ? slot.args.numIArgs : 0;
  if (isLegacyStatsVarianceSlot(slot)) {
    if (numDims < 1) {
      reason = "legacy summary-stats slot has no biasCorrected iArg";
      return false;
    }
    dims += 1;
    numDims -= 1;
    if (numDims == 1 && dims[0] == static_cast<LongType>(std::numeric_limits<int>::max())) numDims = 0;
  }
  std::vector<bool> reduced(static_cast<size_t>(std::max(rank, 0)), false);
  if (numDims > 0) {
    for (int i = 0; i < numDims; i++) {
      LongType axis = dims[i];
      if (axis < 0) axis += rank;
      if (axis < 0 || axis >= rank) {
        reason = "reduction axis " + std::to_string(dims[i]) + " out of range for rank " +
                 std::to_string(rank);
        return false;
      }
      reduced[static_cast<size_t>(axis)] = true;
    }
  } else {
    std::fill(reduced.begin(), reduced.end(), true);
  }
  for (int d = 0; d < rank; d++) {
    if (reduced[static_cast<size_t>(d)]) axes.push_back(d);
  }
  return true;
}

std::vector<LongType> shapeVectorOf(NDArray* array) {
  std::vector<LongType> shape;
  const int rank = array->rankOf();
  shape.reserve(static_cast<size_t>(rank));
  for (int d = 0; d < rank; d++) shape.push_back(array->sizeAt(d));
  return shape;
}

// Categories the builder fuses into one flat element-wise scf.for (see buildModule). COMPARISON is
// declined because its output is BOOL, which the f32-only kernel ABI (every buffer bound as a flat
// memref<?xf32>) cannot carry; LOGICAL and TERNARY produce or consume BOOL arrays for the same
// reason, and ROPE has no CPU lowering. Admission declines all of them.
bool isCpuElementwiseCategory(TritonOpCategory category) {
  return category == TritonOpCategory::BINARY_ELEMENTWISE ||
         category == TritonOpCategory::UNARY_ELEMENTWISE ||
         category == TritonOpCategory::IDENTITY ||
         category == TritonOpCategory::CAST;
}

// ── Exact element-wise lowerings ─────────────────────────────────────────────
// The ops emitBinaryElementwise / emitUnaryElementwise reproduce bit-for-bit (FLOAT32 in and
// out, the ops.h formula with sd_exp's [-88, 88] clamp, sd_log's 0 -> SD_EPSILON, select-based
// min/max/relu and no contraction). Keys are case-folded op names. The legacy strict activations
// (tanh, gelu, precise_gelu, erf, erfc, mish, selu, hard_sigmoid) are admitted by name AND legacy
// number through findCpuStrictActivation above. Anything else -- atan2, mod, multiply_no_nan, ... --
// is declined at admission and fails lowering, so it runs natively instead of computing something
// different.
const std::unordered_set<std::string>& cpuExactBinaryOps() {
  static const std::unordered_set<std::string> ops = {
      "add", "subtract", "sub", "multiply", "mul", "divide", "div", "realdiv",
      "minimum", "min", "min_pairwise", "minpairwise",
      "maximum", "max", "max_pairwise", "maxpairwise",
      "floormod", "reversedivide", "reversesubtract", "squaredsubtract",
#ifdef SD_CPUIR_HAS_MATH
      "pow", "floordiv", "swish_mul", "swishmul",
#endif
  };
  return ops;
}

// Unary ops with no argument contract (one input, tArgs unused).
const std::unordered_set<std::string>& cpuExactPlainUnaryOps() {
  static const std::unordered_set<std::string> ops = {
      "neg", "square", "reciprocal", "sign", "hardtanh",
#ifdef SD_CPUIR_HAS_MATH
      "abs", "sqrt", "rsqrt", "ceil", "floor", "round", "sin", "cos",
      "exp", "expm1", "log", "log1p", "logsigmoid", "sigmoid", "silu", "swish", "softplus", "softsign", "elu",
#endif
  };
  return ops;
}

// Scalar ops: the second operand is tArgs[0] (BaseScalarOp), which must be present.
const std::unordered_set<std::string>& cpuExactScalarOps() {
  static const std::unordered_set<std::string> ops = {
      "add_scalar", "subtract_scalar", "sub_scalar", "multiply_scalar", "mul_scalar",
      "divide_scalar", "div_scalar", "rsub_scalar", "rdiv_scalar",
      // RELU6 / LeakyRELU scalar transforms: the cutoff / alpha is T_ARG(0) with no default.
      "relu6", "leakyrelu",
  };
  return ops;
}

// Whether buildModule lowers this element-wise slot exactly; `reason` says why not.
bool checkCpuElementwiseLowering(const NativeSlot& slot, TritonOpCategory category, std::string& reason) {
  const std::string lower = toLower(slot.ident.opName);
  const int numInputs = slot.wiring.numInputs;
  const int numTArgs = slot.args.tArgs != nullptr ? slot.args.numTArgs : 0;
  switch (category) {
    case TritonOpCategory::IDENTITY:
      if (lower == "identity" && numInputs == 1) return true;
      // assign(x): copy of x; assign(target, source): the output takes the source values.
      if (lower == "assign" && (numInputs == 1 || numInputs == 2)) return true;
      reason = "identity op with an argument shape the CPU MLIR builder does not lower";
      return false;
    case TritonOpCategory::CAST:
      // Admission already requires FLOAT32 input and output: the cast is a copy.
      if (numInputs == 1) return true;
      reason = "cast with " + std::to_string(numInputs) + " inputs";
      return false;
    case TritonOpCategory::BINARY_ELEMENTWISE:
      if (numInputs != 2) {
        reason = "binary op with " + std::to_string(numInputs) + " inputs (operands from tArgs are not lowered)";
        return false;
      }
      if (cpuExactBinaryOps().count(lower) == 0) {
        reason = "binary op without an exact CPU MLIR lowering";
        return false;
      }
      return true;
    case TritonOpCategory::UNARY_ELEMENTWISE: {
      if (isLegacyClipByValueSlot(slot)) {
        if (numInputs == 1 && numTArgs >= 2) return true;
        reason = "legacy ClipByValue needs one input and both bounds as extraParams";
        return false;
      }
      if (isDeclarableClipByValueSlot(slot)) {
        // clip_by_value.cpp: three or more inputs -> bounds are element 0 of inputs 1 and 2;
        // otherwise the bounds are T_ARG(0) < T_ARG(1), REQUIRE'd (a failing check stays native).
        if (numInputs >= 3) return true;
        if (numInputs == 1 && numTArgs >= 2 && slot.args.tArgs[0] < slot.args.tArgs[1]) return true;
        reason = "clipbyvalue needs bound inputs 1 and 2, or one input and tArg bounds with lo < hi";
        return false;
      }
      if (numInputs != 1) {
        reason = "unary op with " + std::to_string(numInputs) + " inputs";
        return false;
      }
      if (lower == "relu") {
        // Declarable relu: cutoff = T_ARG(0), default 0. The legacy scalar RELU always carries its
        // scalar in tArgs[0]; without it the cutoff is unknown.
        if (numTArgs >= 1 || slot.legacy.legacyOpType == LEGACY_NOT_SET) return true;
        reason = "legacy relu without its scalar cutoff";
        return false;
      }
      if (cpuExactScalarOps().count(lower) != 0) {
        if (numTArgs >= 1) return true;
        reason = "scalar op without its scalar operand in tArg 0";
        return false;
      }
      if (slot.legacy.legacyOpType == LEGACY_NOT_SET &&
          (lower == "tanh" || lower == "selu" || lower == "hardsigmoid")) {
        reason = "declarable " + lower + " may dispatch to a platform helper (oneDNN, MLIR, ACL, Accelerate) " +
                 "whose result is not the ops.h formula; only the legacy transform-strict op is lowered";
        return false;
      }
      if (const CpuStrictActivation* activation = findCpuStrictActivation(lower)) {
        if (slot.legacy.legacyOpType != LEGACY_TRANSFORM_STRICT ||
            slot.legacy.legacyOpNum != activation->strictOpNum) {
          reason = lower + " slot is not the legacy TRANSFORM_STRICT op " +
                   std::to_string(activation->strictOpNum) + " (legacy type " +
                   std::to_string(slot.legacy.legacyOpType) + ", number " +
                   std::to_string(slot.legacy.legacyOpNum) + ")";
          return false;
        }
#ifndef SD_CPUIR_HAS_MATH
        if (activation->needsMath) {
          reason = lower + " needs the MLIR math dialect (powf/copysign/exp/log), which this build lacks";
          return false;
        }
#endif
        return true;
      }
      if (isCpuStrictActivationSlot(slot)) {
        reason = "legacy transform-strict op " + std::to_string(slot.legacy.legacyOpNum) + " arrived under the name '" +
                 slot.ident.opName + "', which does not name that functor";
        return false;
      }
      if (cpuExactPlainUnaryOps().count(lower) != 0) return true;
      reason = "unary op without an exact CPU MLIR lowering";
      return false;
    }
    default:
      reason = "not an element-wise category";
      return false;
  }
}

NDArray* resolveBoundArray(int srcIdx, NDArray** externalInputs, int numExternalInputs,
                           NDArray** outputSlots, int totalOutputSlots) {
  if (srcIdx < 0) {
    const int extIdx = -(srcIdx + 1);
    return (externalInputs != nullptr && extIdx < numExternalInputs) ? externalInputs[extIdx] : nullptr;
  }
  return (outputSlots != nullptr && srcIdx < totalOutputSlots) ? outputSlots[srcIdx] : nullptr;
}

#ifdef SD_CPUIR_HAS_MATH
// sd::math::sd_exp: the argument is clamped to [-88, 88] before exp (NaN passes through).
mlir::Value emitSdExp(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value x, mlir::Type type) {
  auto hi = builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(type, 88.0));
  auto lo = builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(type, -88.0));
  auto above = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, x, hi);
  mlir::Value clamped = builder.create<mlir::arith::SelectOp>(loc, above, hi, x);
  auto below = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, clamped, lo);
  clamped = builder.create<mlir::arith::SelectOp>(loc, below, lo, clamped);
  return builder.create<mlir::math::ExpOp>(loc, clamped);
}

// sd::math::sd_log (p_log): an exact zero is replaced by SD_EPSILON before log.
mlir::Value emitSdLog(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value x, mlir::Type type) {
  auto zero = builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(type, 0.0));
  auto eps = builder.create<mlir::arith::ConstantOp>(
      loc, builder.getFloatAttr(type, static_cast<double>(static_cast<float>(SD_EPSILON))));
  auto isZero = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OEQ, x, zero);
  mlir::Value safe = builder.create<mlir::arith::SelectOp>(loc, isZero, eps, x);
  return builder.create<mlir::math::LogOp>(loc, safe);
}
#endif

// A direct call to the C math library function `name` (f32 -> f32), declared once per module as a
// private external func. Used where eager calls a libm function that MLIREngine's CPU pipeline
// cannot lower from the math dialect (math.erf / math.erfc have no MathToLLVM pattern): the JIT
// resolves the symbol from the process, i.e. the same libm the eager kernels call.
mlir::Value emitLibmUnaryCall(mlir::OpBuilder& builder, mlir::Location loc, llvm::StringRef name,
                              mlir::Value x) {
  mlir::Operation* scope = builder.getInsertionBlock()->getParentOp();
  auto module = mlir::isa<mlir::ModuleOp>(scope) ? mlir::cast<mlir::ModuleOp>(scope)
                                                  : scope->getParentOfType<mlir::ModuleOp>();
  if (!module) return mlir::Value();
  const mlir::Type type = x.getType();
  auto callee = module.lookupSymbol<mlir::func::FuncOp>(name);
  if (!callee) {
    mlir::OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(module.getBody());
    callee = builder.create<mlir::func::FuncOp>(loc, name, builder.getFunctionType({type}, {type}));
    callee.setPrivate();
  }
  return builder.create<mlir::func::CallOp>(loc, callee, mlir::ValueRange{x}).getResult(0);
}

#ifdef SD_CPUIR_HAS_MATH
// sd::math::sd_expm1<float, float>: the argument is clamped to [-88, 88] like sd_exp (NaN passes
// through the ordered compares), then p_expm1<float> = expm1f. The call goes to the process libm
// (the same expm1f the eager kernels call) rather than math.expm1: MathToLLVM (the only math
// lowering in MLIREngine's CPU pipelines) rewrites math.expm1 / math.log1p to exp(x) - 1 /
// log(1 + x), which cancel near 0. f32 only, like every CpuIRBuilder slot.
// Null when the declaration cannot be placed; callers then fail the lowering (the slot runs
// natively).
mlir::Value emitSdExpm1(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value x, mlir::Type type) {
  auto hi = builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(type, 88.0));
  auto lo = builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(type, -88.0));
  auto above = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, x, hi);
  mlir::Value clamped = builder.create<mlir::arith::SelectOp>(loc, above, hi, x);
  auto below = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, clamped, lo);
  clamped = builder.create<mlir::arith::SelectOp>(loc, below, lo, clamped);
  return emitLibmUnaryCall(builder, loc, "expm1f", clamped);
}

// sd::math::sd_log1p<float, float>: x == -1 is sd_log(0) = p_log<float>(SD_EPSILON) =
// logf(SD_EPSILON) (folded here with the same libm); otherwise p_log1p<float> = log1pf (x < -1 NaN,
// +inf +inf, NaN NaN). Null when the declaration cannot be placed.
mlir::Value emitSdLog1p(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value x, mlir::Type type) {
  mlir::Value log1p = emitLibmUnaryCall(builder, loc, "log1pf", x);
  if (!log1p) return mlir::Value();
  const float pole = std::log(static_cast<float>(SD_EPSILON));
  auto minusOne = builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(type, -1.0));
  auto poleValue =
      builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(type, static_cast<double>(pole)));
  auto isPole = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OEQ, x, minusOne);
  return builder.create<mlir::arith::SelectOp>(loc, isPole, poleValue, log1p);
}
#endif

// A flat memref covers the addressed storage span, not the logical length. MLIREngine binds
// its base at buffer() + minimum relative offset; all emitted indices include the opposite
// bias, so negative element strides still produce nonnegative, in-bounds memref indices.
LongType cpuMinimumOffset(NDArray* array) {
  LongType minimum = 0;
  for (int d = 0; d < array->rankOf(); d++) {
    if (array->stridesOf()[d] < 0) minimum += (array->sizeAt(d) - 1) * array->stridesOf()[d];
  }
  return minimum;
}

mlir::Value emitLogicalOffset(mlir::OpBuilder& builder, mlir::Location loc,
                              mlir::Value linear, NDArray* array, bool fortran = false) {
  mlir::Value offset = builder.create<mlir::arith::ConstantIndexOp>(loc, -cpuMinimumOffset(array));
  mlir::Value rest = linear;
  const int rank = array->rankOf();
  for (int step = 0; step < rank; step++) {
    const int d = fortran ? step : rank - 1 - step;
    auto extent = builder.create<mlir::arith::ConstantIndexOp>(loc, array->sizeAt(d));
    mlir::Value coord = builder.create<mlir::arith::RemUIOp>(loc, rest, extent);
    rest = builder.create<mlir::arith::DivUIOp>(loc, rest, extent);
    if (array->sizeAt(d) == 1) continue;
    auto stride = builder.create<mlir::arith::ConstantIndexOp>(loc, array->stridesOf()[d]);
    auto term = builder.create<mlir::arith::MulIOp>(loc, coord, stride);
    offset = builder.create<mlir::arith::AddIOp>(loc, offset, term);
  }
  return offset;
}

// ── Shape-manipulation contract ──────────────────────────────────────────────
// Logical coordinates are projected through each array's own strides. The eager ops reduce to:
//   reshape (reshape.cpp)     z->assign(x): logical C order on both sides, whatever the 'c'/'f' order
//                             marker (the marker only shapes the output descriptor) -> logical copy.
//   expand_dims / squeeze     same element sequence, new extents -> flat copy.
//   permute / transpose       z[c] = x[c permuted]; no permutation = x->transpose() (reversed axes).
//   flatten (flatten.cpp)     input e lands at the sum of the preceding lengths; 'f' walks each input
//                             with dimension 0 fastest, any other order in logical C order.
// A shape, permutation or axis delivered as an input tensor is declined: the f32-only ABI rejects
// that operand and its values are not part of the compiled-kernel cache key.
enum class CpuShapeLoweringKind {
  FLAT_COPY,  // out[i] = in[i]
  PERMUTE,    // out[c_0..c_{r-1}] = in[c at input dim permutation[d] for each output dim d]
  FLATTEN     // inputs concatenated in order, each in C or F element order
};

struct CpuShapeLowering {
  CpuShapeLoweringKind kind = CpuShapeLoweringKind::FLAT_COPY;
  std::vector<int> permutation;      // PERMUTE: output dimension d reads input dimension permutation[d]
  bool fortranOrderFlatten = false;  // FLATTEN: iArg 0 == 'f'
  bool viewOnly = false;             // eager returns without writing a shared-buffer shape view
};

constexpr const char* kCpuShapeTensorOperandReason =
    "takes its shape/permutation/axis from an input tensor; the f32-only ABI rejects that operand and "
    "the values are not in the kernel cache key";

// Shape ops whose second and later inputs are a shape / permutation / axis tensor.
bool isCpuSingleSourceShapeOp(const std::string& lower) {
  return lower == "reshape" || lower == "permute" || lower == "transpose" || lower == "expand_dims" ||
         lower == "expanddims" || lower == "squeeze";
}

// The permutation eager applies (permute.cpp normalizePermutationForInput, transpose.cpp).
bool resolveCpuPermutation(const std::string& lower, const NativeSlot& slot, NDArray* in, std::vector<int>& perm,
                           std::string& reason) {
  const int rank = in->rankOf();
  const int numIArgs = slot.args.iArgs != nullptr ? slot.args.numIArgs : 0;
  perm.clear();
  if (numIArgs == 0) {
    // permute (one input, no iArgs) and transpose (no permutation): z->assign(x->transpose()).
    for (int d = rank - 1; d >= 0; d--) perm.push_back(d);
    return true;
  }
  std::vector<LongType> requested(slot.args.iArgs, slot.args.iArgs + numIArgs);
  if (lower == "transpose") {
    // transpose.cpp hands iArgs to NDArray::permute as given: no negative-axis or rank adaptation.
    if (numIArgs != rank) {
      reason = "transpose permutation has " + std::to_string(numIArgs) + " entries for a rank-" +
               std::to_string(rank) + " input";
      return false;
    }
  } else {
    // permute.cpp: negative axes wrap by the permutation's own rank; a shorter permutation is
    // padded over leading size-1 input dimensions; a longer one throws in eager.
    const int permRank = numIArgs;
    for (auto& axis : requested) {
      if (axis < 0) axis += permRank;
      if (axis < 0 || axis >= permRank) {
        reason = "permute axis outside its permutation rank " + std::to_string(permRank) + " (eager throws)";
        return false;
      }
    }
    if (permRank < rank) {
      const int leading = rank - permRank;
      for (int d = 0; d < leading; d++) {
        if (in->sizeAt(d) != 1) {
          reason = "shorter permute permutation over a leading input dimension of size " +
                   std::to_string(in->sizeAt(d)) + " (eager throws)";
          return false;
        }
      }
      std::vector<LongType> adapted;
      adapted.reserve(static_cast<size_t>(rank));
      for (int d = 0; d < leading; d++) adapted.push_back(d);
      for (LongType axis : requested) adapted.push_back(axis + leading);
      requested = adapted;
    } else if (permRank > rank) {
      reason = "permute permutation rank " + std::to_string(permRank) + " exceeds the input rank " +
               std::to_string(rank) + " (eager throws)";
      return false;
    }
  }
  std::vector<bool> seen(static_cast<size_t>(rank), false);
  for (LongType axis : requested) {
    if (axis < 0 || axis >= rank || seen[static_cast<size_t>(axis)]) {
      reason = lower + " permutation does not name every input axis exactly once";
      return false;
    }
    seen[static_cast<size_t>(axis)] = true;
    perm.push_back(static_cast<int>(axis));
  }
  return true;
}

// Resolves logical shape semantics; `reason` names every decline.
bool resolveCpuShapeLowering(const NativeSlot& slot, const std::vector<NDArray*>& inputs, NDArray* out,
                             CpuShapeLowering& lowering, std::string& reason) {
  const std::string lower = toLower(slot.ident.opName);
  const int numIArgs = slot.args.iArgs != nullptr ? slot.args.numIArgs : 0;
  lowering = CpuShapeLowering();
  if (lower == "flatten") {
    if (inputs.empty()) {
      reason = "flatten has no inputs";
      return false;
    }
    if (numIArgs < 1) {
      reason = "flatten has no order in iArg 0";
      return false;
    }
    const LongType order = slot.args.iArgs[0];
    if (order != 'c' && order != 'f') {
      reason = "flatten order iArg " + std::to_string(order) + " is neither 'c' (99) nor 'f' (102)";
      return false;
    }
    LongType total = 0;
    for (NDArray* in : inputs) total += in->lengthOf();
    if (total != out->lengthOf()) {
      reason = "flatten input lengths sum to " + std::to_string(total) + " but the output has length " +
               std::to_string(out->lengthOf());
      return false;
    }
    lowering.kind = CpuShapeLoweringKind::FLATTEN;
    lowering.fortranOrderFlatten = order == 'f';
    return true;
  }
  if (lower == "flatten_2d" || lower == "flatten2d") {
    reason = "flatten_2d has no CPU MLIR lowering";
    return false;
  }
  if (!isCpuSingleSourceShapeOp(lower)) {
    reason = "shape op without a CPU MLIR lowering (only reshape, flatten, permute, transpose, expand_dims and "
             "squeeze are lowered)";
    return false;
  }
  if (inputs.size() != 1) {
    reason = std::string(kCpuShapeTensorOperandReason);
    return false;
  }
  NDArray* in = inputs[0];
  if (lower == "reshape") {
    // reshape.cpp handleOptionalOrder: a negative iArg 0 is -1 (dynamic), -99 ('c') or -102 ('f').
    if (numIArgs > 0 && slot.args.iArgs[0] < 0) {
      const LongType marker = -slot.args.iArgs[0];
      if (marker != 1 && marker != 'c' && marker != 'f') {
        reason = "reshape order marker " + std::to_string(slot.args.iArgs[0]) +
                 " is not -99 ('c'), -102 ('f') or -1 (eager rejects it)";
        return false;
      }
    }
    if (in->lengthOf() != out->lengthOf()) {
      // reshape.cpp broadcasts a length-1 input over a larger output; that fill is not lowered.
      reason = "reshape changes the element count (" + std::to_string(in->lengthOf()) + " -> " +
               std::to_string(out->lengthOf()) + ")";
      return false;
    }
    lowering.kind = CpuShapeLoweringKind::FLAT_COPY;
    return true;
  }
  if (lower == "expand_dims" || lower == "expanddims" || lower == "squeeze") {
    if (in->lengthOf() != out->lengthOf()) {
      reason = lower + " changes the element count";
      return false;
    }
    lowering.kind = CpuShapeLoweringKind::FLAT_COPY;
    return true;
  }
  // permute / transpose
  const int rank = in->rankOf();
  if (rank == 0) {
    // permute.cpp assigns a scalar whatever its iArgs; transpose's iArgs must index a rank-0 input.
    if (lower == "transpose" && numIArgs > 0) {
      reason = "transpose of a rank-0 input with an explicit permutation";
      return false;
    }
    if (in->lengthOf() != out->lengthOf()) {
      reason = lower + " of a scalar into an output of length " + std::to_string(out->lengthOf());
      return false;
    }
    lowering.kind = CpuShapeLoweringKind::FLAT_COPY;
    return true;
  }
  std::vector<int> perm;
  if (!resolveCpuPermutation(lower, slot, in, perm, reason)) return false;
  if (out->rankOf() != rank) {
    reason = lower + " output rank " + std::to_string(out->rankOf()) + " differs from input rank " +
             std::to_string(rank);
    return false;
  }
  for (int d = 0; d < rank; d++) {
    if (out->sizeAt(d) != in->sizeAt(perm[static_cast<size_t>(d)])) {
      reason = lower + " output extent " + std::to_string(out->sizeAt(d)) + " of dimension " + std::to_string(d) +
               " is not input extent " + std::to_string(in->sizeAt(perm[static_cast<size_t>(d)])) +
               " of the permuted axis";
      return false;
    }
  }
  // Size-1 dimensions never move an element: when the non-unit axes keep their relative order the
  // permuted logical C sequence equals the input's, so the copy is flat.
  int lastAxis = -1;
  bool orderKept = true;
  for (int d = 0; d < rank; d++) {
    const int axis = perm[static_cast<size_t>(d)];
    if (in->sizeAt(axis) == 1) continue;
    if (axis < lastAxis) {
      orderKept = false;
      break;
    }
    lastAxis = axis;
  }
  if (orderKept) {
    lowering.kind = CpuShapeLoweringKind::FLAT_COPY;
    return true;
  }
  lowering.kind = CpuShapeLoweringKind::PERMUTE;
  lowering.permutation = perm;
  return true;
}

// Aliasing between a shape slot's output and its inputs. reshape/permute return without writing
// when the output shares the input's DataBuffer (a view), so a shared buffer at another address is
// declined; a same-address single-input flat copy writes every element onto itself (the view
// result); any other overlap would read elements the kernel already overwrote.
bool checkCpuShapeAliasing(const NativeSlot& slot, CpuShapeLowering& lowering,
                           const std::vector<NDArray*>& inputs, NDArray* out,
                           std::string& reason) {
  const std::string lower = toLower(slot.ident.opName);
  if (inputs.size() == 1 && inputs[0]->dataBuffer() == out->dataBuffer()) {
    NDArray* in = inputs[0];
    const bool sameShape = shapeVectorOf(in) == shapeVectorOf(out);
    // These are the explicit view returns in the eager shape op bodies. A shape descriptor
    // can change strides/order/base without writing; later slots must load that descriptor.
    if ((lower == "reshape" && !sameShape) || (lower == "permute" && in->rankOf() > 0) ||
        lower == "expand_dims" || lower == "expanddims" ||
        (lower == "squeeze" && in->rankOf() > 0 && !(in->rankOf() == 1 && in->lengthOf() == 1))) {
      lowering.viewOnly = true;
      return true;
    }
  }
  auto storageRange = [](NDArray* array) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(array->buffer());
    LongType maximum = 0;
    for (int d = 0; d < array->rankOf(); d++) {
      if (array->stridesOf()[d] > 0) maximum += (array->sizeAt(d) - 1) * array->stridesOf()[d];
    }
    return std::make_pair(base - static_cast<uintptr_t>(-cpuMinimumOffset(array)) * sizeof(float),
                          base + static_cast<uintptr_t>(maximum + 1) * sizeof(float));
  };
  const auto outRange = storageRange(out);
  for (size_t e = 0; e < inputs.size(); e++) {
    NDArray* in = inputs[e];
    const auto inRange = storageRange(in);
    const bool sameStart = in->buffer() == out->buffer();
    const bool overlaps = inRange.first < outRange.second && outRange.first < inRange.second;
    if (!overlaps) continue;
    bool sameMapping = shapeVectorOf(in) == shapeVectorOf(out) && in->rankOf() == out->rankOf();
    for (int d = 0; sameMapping && d < in->rankOf(); d++) {
      if (in->sizeAt(d) > 1 && in->stridesOf()[d] != out->stridesOf()[d]) sameMapping = false;
    }
    if (sameStart && sameMapping && inputs.size() == 1 &&
        (lowering.kind == CpuShapeLoweringKind::FLAT_COPY ||
         (lowering.kind == CpuShapeLoweringKind::FLATTEN && !lowering.fortranOrderFlatten))) {
      continue;
    }
    if (sameStart && inputs.size() == 1 && lowering.kind == CpuShapeLoweringKind::PERMUTE) {
      bool permutedView = true;
      for (int d = 0; d < out->rankOf(); d++) {
        if (out->sizeAt(d) > 1 && out->stridesOf()[d] != in->stridesOf()[lowering.permutation[d]])
          permutedView = false;
      }
      if (permutedView) {
        lowering.viewOnly = true;
        continue;
      }
    }
    reason = "output memory overlaps input " + std::to_string(e) + " and the copy is not element-for-element";
    return false;
  }
  return true;
}

// Capability check for the flat memref<?xf32> ABI and for the per-op lowering contracts that
// buildModule relies on. Anything outside them is rejected here so the segment runs natively.
bool checkCpuSegmentAdmission(NativeSlot* slots, int startSlot, int endSlot,
                              NDArray** externalInputs, int numExternalInputs,
                              NDArray** outputSlots, int totalOutputSlots,
                              std::string& reason) {
  for (int i = startSlot; i <= endSlot; i++) {
    auto& slot = slots[i];
    const std::string where = "slot " + std::to_string(i) + " ('" + slot.ident.opName + "')";
    const TritonOpCategory category = cpuCategoryOf(slot);

    // Only categories buildModule lowers exactly. Normalization, matmul, convolution, constant
    // generation and the fused LLM/attention ops have no CPU MLIR lowering that reproduces the
    // native kernels (BLAS accumulation order, per-op epsilon/axis contracts, in-place scratch),
    // and comparison/logical/ternary/ROPE need BOOL or paired operands the flat f32 ABI lacks.
    if (category != TritonOpCategory::REDUCTION && category != TritonOpCategory::DATA_MOVEMENT &&
        category != TritonOpCategory::SHAPE_MANIPULATION && !isCpuElementwiseCategory(category)) {
      reason = where + " is in an op category the CPU MLIR builder has no exact lowering for";
      return false;
    }
    // Named before the generic operand check below, which would only report a non-FLOAT32 input.
    if (category == TritonOpCategory::SHAPE_MANIPULATION && slot.wiring.numInputs >= 2 &&
        isCpuSingleSourceShapeOp(toLower(slot.ident.opName))) {
      reason = where + " " + kCpuShapeTensorOperandReason;
      return false;
    }
    if (slot.wiring.numOutputs != 1) {
      reason = where + " has " + std::to_string(slot.wiring.numOutputs) +
               " outputs; the CPU MLIR builder lowers single-output ops only";
      return false;
    }
    for (int o = 0; o < slot.wiring.numOutputs; o++) {
      NDArray* out = resolveBoundArray(slot.wiring.outputSlotIndices[o], externalInputs, numExternalInputs,
                                       outputSlots, totalOutputSlots);
      if (!CpuIRBuilder::isFlatF32MemrefCompatible(out)) {
        reason = where + " output " + std::to_string(o) +
                 " is missing, empty, not FLOAT32 or has an invalid addressed storage span";
        return false;
      }
    }
    for (int inp = 0; inp < slot.wiring.numInputs; inp++) {
      NDArray* in = resolveBoundArray(slot.wiring.inputSourceIndices[inp], externalInputs, numExternalInputs,
                                      outputSlots, totalOutputSlots);
      if (!CpuIRBuilder::isFlatF32MemrefCompatible(in)) {
        reason = where + " input " + std::to_string(inp) +
                 " is missing, empty, not FLOAT32 or has an invalid addressed storage span";
        return false;
      }
    }

    NDArray* out0 = resolveBoundArray(slot.wiring.outputSlotIndices[0], externalInputs, numExternalInputs,
                                      outputSlots, totalOutputSlots);

    if (category == TritonOpCategory::DATA_MOVEMENT) {
      // buildModule's DATA_MOVEMENT case emits only concat and tile. Every other op in the
      // category (gather/gather_nd/scatter_nd*: integer index operands and bounds/duplicate
      // rules; top_k/in_top_k: ranking with an INT64/BOOL output; split/stack/strided_slice/...)
      // has no lowering there, so it runs natively instead of being compiled.
      const std::string lower = toLower(slot.ident.opName);
      if (lower == "concat") {
        // concat: axis = INT_ARG(0) (negative from the rank); with B_ARG(0) the axis is the last
        // input instead, which is not part of the kernel cache key. Every input has the output's
        // rank and extents except along the axis, whose extents sum to the output's.
        if (slot.args.numBArgs > 0 && slot.args.bArgs != nullptr && slot.args.bArgs[0]) {
          reason = where + " takes its concat axis from an input tensor";
          return false;
        }
        if (slot.args.numIArgs < 1 || slot.args.iArgs == nullptr || slot.wiring.numInputs < 1) {
          reason = where + " has no concat axis in iArg 0";
          return false;
        }
        const int rank = out0->rankOf();
        LongType axis = slot.args.iArgs[0];
        if (axis < 0) axis += rank;
        if (rank < 1 || axis < 0 || axis >= rank) {
          reason = where + " concat axis " + std::to_string(slot.args.iArgs[0]) + " is out of range for rank " +
                   std::to_string(rank);
          return false;
        }
        LongType axisSum = 0;
        for (int inp = 0; inp < slot.wiring.numInputs; inp++) {
          NDArray* in = resolveBoundArray(slot.wiring.inputSourceIndices[inp], externalInputs, numExternalInputs,
                                          outputSlots, totalOutputSlots);
          if (in->rankOf() != rank) {
            reason = where + " concat input " + std::to_string(inp) + " has rank " + std::to_string(in->rankOf()) +
                     " but the output has rank " + std::to_string(rank);
            return false;
          }
          for (int d = 0; d < rank; d++) {
            if (d != axis && in->sizeAt(d) != out0->sizeAt(d)) {
              reason = where + " concat input " + std::to_string(inp) + " differs from the output off the axis";
              return false;
            }
          }
          axisSum += in->sizeAt(static_cast<int>(axis));
        }
        if (axisSum != out0->sizeAt(static_cast<int>(axis))) {
          reason = where + " concat input extents along the axis do not sum to the output's";
          return false;
        }
        continue;
      }
      if (lower == "tile") {
        // tile: out[c] = in[c mod in.shape] per dimension, for repeats from iArgs or an integer
        // input (the latter is already declined by the f32 operand check). Same rank on both
        // sides and every output extent a whole multiple of the input extent.
        if (slot.wiring.numInputs != 1) {
          reason = where + " takes its tile repeats from an input tensor";
          return false;
        }
        NDArray* in = resolveBoundArray(slot.wiring.inputSourceIndices[0], externalInputs, numExternalInputs,
                                        outputSlots, totalOutputSlots);
        const int rank = out0->rankOf();
        if (in->rankOf() != rank) {
          reason = where + " tile input rank " + std::to_string(in->rankOf()) + " differs from output rank " +
                   std::to_string(rank);
          return false;
        }
        for (int d = 0; d < rank; d++) {
          if (in->sizeAt(d) <= 0 || out0->sizeAt(d) % in->sizeAt(d) != 0) {
            reason = where + " tile output extent " + std::to_string(out0->sizeAt(d)) + " of dimension " +
                     std::to_string(d) + " is not a whole multiple of the input extent";
            return false;
          }
        }
        continue;
      }
      reason = where + " is a data-movement op the CPU MLIR builder has no lowering for";
      return false;
    }

    if (category == TritonOpCategory::SHAPE_MANIPULATION) {
      // reshape / expand_dims / squeeze / flatten 'c' copy logical C-order elements,
      // permute / transpose remap coordinates, flatten 'f' walks each input with dimension 0
      // fastest (resolveCpuShapeLowering). Every other shape op runs natively.
      std::vector<NDArray*> inputs;
      for (int inp = 0; inp < slot.wiring.numInputs; inp++) {
        inputs.push_back(resolveBoundArray(slot.wiring.inputSourceIndices[inp], externalInputs, numExternalInputs,
                                           outputSlots, totalOutputSlots));
      }
      CpuShapeLowering lowering;
      std::string shapeReason;
      if (!resolveCpuShapeLowering(slot, inputs, out0, lowering, shapeReason) ||
          !checkCpuShapeAliasing(slot, lowering, inputs, out0, shapeReason)) {
        reason = where + " " + shapeReason;
        return false;
      }
      continue;
    }

    if (isCpuElementwiseCategory(category)) {
      std::string lowering;
      if (!checkCpuElementwiseLowering(slot, category, lowering)) {
        reason = where + ": " + lowering;
        return false;
      }
      // Each operand projects a logical C-order index through its own layout. Only equal
      // lengths or a single-element broadcast are currently lowered.
      // clipbyvalue with >= 3 inputs reads only element 0 of its bound inputs, like native.
      const bool clipBounds = isDeclarableClipByValueSlot(slot) && slot.wiring.numInputs >= 3;
      const LongType outLen = out0->lengthOf();
      for (int inp = 0; inp < slot.wiring.numInputs; inp++) {
        if (clipBounds && inp >= 1) {
          // Native reads element 0 of each bound. A multi-element bound produced by an element-wise
          // op of this segment would arrive as a per-element SSA value of the same batch instead.
          const int boundSrc = slot.wiring.inputSourceIndices[inp];
          NDArray* bound = resolveBoundArray(boundSrc, externalInputs, numExternalInputs, outputSlots,
                                             totalOutputSlots);
          if (bound->lengthOf() != 1) {
            for (int p = startSlot; p < i; p++) {
              if (!isCpuElementwiseCategory(cpuCategoryOf(slots[p]))) continue;
              for (int po = 0; po < slots[p].wiring.numOutputs; po++) {
                if (slots[p].wiring.outputSlotIndices[po] == boundSrc) {
                  reason = where + " clip bound " + std::to_string(inp) +
                           " is a multi-element tensor computed element-wise inside the segment";
                  return false;
                }
              }
            }
          }
          continue;
        }
        NDArray* in = resolveBoundArray(slot.wiring.inputSourceIndices[inp], externalInputs, numExternalInputs,
                                        outputSlots, totalOutputSlots);
        const LongType inLen = in->lengthOf();
        if (inLen != outLen && inLen != 1) {
          reason = where + " input " + std::to_string(inp) + " has length " + std::to_string(inLen) +
                   " but output length is " + std::to_string(outLen) +
                   "; the flat element-wise loop cannot broadcast it";
          return false;
        }
      }
      continue;
    }

    if (category == TritonOpCategory::REDUCTION) {
      const CpuReductionKind kind = classifyCpuReduction(cpuReductionOpName(slot));
      if (kind == CpuReductionKind::UNSUPPORTED) {
        reason = where + " is not a reduction the CPU MLIR builder can lower";
        return false;
      }
#ifndef SD_CPUIR_HAS_MATH
      if (cpuReductionNeedsMathDialect(kind)) {
        reason = where + " needs the MLIR math dialect, which this build lacks";
        return false;
      }
#endif
      if (slot.wiring.numInputs != 1) {
        reason = where + " receives its axes as an input tensor; only iArgs axes are compiled";
        return false;
      }
      NDArray* in = resolveBoundArray(slot.wiring.inputSourceIndices[0], externalInputs, numExternalInputs,
                                      outputSlots, totalOutputSlots);
      std::vector<int> axes;
      std::string axisReason;
      if (!resolveReductionAxes(slot, in->rankOf(), axes, axisReason)) {
        reason = where + ": " + axisReason;
        return false;
      }
      LongType expectedOutLen = 1;
      const int rank = in->rankOf();
      for (int d = 0; d < rank; d++) {
        if (!std::binary_search(axes.begin(), axes.end(), d)) expectedOutLen *= in->sizeAt(d);
      }
      if (out0->lengthOf() != expectedOutLen) {
        reason = where + " output length " + std::to_string(out0->lengthOf()) +
                 " does not match the reduced length " + std::to_string(expectedOutLen);
        return false;
      }
    }
  }
  return true;
}

}  // namespace

bool CpuIRBuilder::isFlatF32MemrefCompatible(NDArray* array) {
  if (array == nullptr || array->isEmpty() || array->dataType() != sd::DataType::FLOAT32) return false;
  if (array->lengthOf() <= 0 || array->dataBuffer() == nullptr || array->offset() < 0) return false;
  LongType minimum = 0, maximum = 0;
  const LongType limit = std::numeric_limits<LongType>::max();
  for (int d = 0; d < array->rankOf(); d++) {
    const LongType extent = array->sizeAt(d), stride = array->stridesOf()[d];
    if (extent <= 0 || stride == std::numeric_limits<LongType>::min()) return false;
    const LongType magnitude = stride < 0 ? -stride : stride;
    if (magnitude != 0 && extent - 1 > limit / magnitude) return false;
    const LongType reach = (extent - 1) * magnitude;
    if (stride < 0) {
      if (reach > limit + minimum) return false;
      minimum -= reach;
    } else {
      if (reach > limit - maximum) return false;
      maximum += reach;
    }
  }
  if (maximum > limit + minimum - 1 || array->offset() < -minimum) return false;
  const size_t storageElements = array->dataBuffer()->getLenInBytes() / sizeof(float);
  return static_cast<size_t>(array->offset()) < storageElements &&
         static_cast<size_t>(maximum) < storageElements - static_cast<size_t>(array->offset());
}

// ═══════════════════════════════════════════════════════════════════════════════
// Static analysis methods
// ═══════════════════════════════════════════════════════════════════════════════

bool CpuIRBuilder::isMlirMappable(const std::string& opName) {
  // The legacy summary-stats Variance / StandardDeviation slot names; analyzeSegment admits them
  // only on a LEGACY_STATS slot with op number 0 / 1 (see isLegacyStatsVarianceSlot).
  if (opName == "var" || opName == "std") return true;
  // The legacy TRANSFORM_STRICT activations (precise_gelu is not keyed by the category table);
  // analyzeSegment admits them only on a LEGACY_TRANSFORM_STRICT slot with the matching number.
  const std::string lower = toLower(opName);
  if (const CpuStrictActivation* activation = findCpuStrictActivation(lower)) {
#ifndef SD_CPUIR_HAS_MATH
    if (activation->needsMath) return false;
#endif
    (void)activation;
    return true;
  }
  const auto& table = getOpCategoryTable();
  auto it = table.find(opName);
  if (it == table.end()) {
    DSP_DIAG(BACKEND, "CpuIRBuilder::isMlirMappable: op '%s' not in category table", opName.c_str());
    return false;
  }
  // Name-level pre-filter mirroring checkCpuSegmentAdmission's op lists, so segments are not formed
  // around ops that admission always declines; analyzeSegment still decides per slot (arguments,
  // legacy family, shapes, dtypes).
  switch (it->second) {
    case TritonOpCategory::REDUCTION: {
      const CpuReductionKind kind = classifyCpuReduction(opName);
      if (kind == CpuReductionKind::UNSUPPORTED) return false;
#ifndef SD_CPUIR_HAS_MATH
      if (cpuReductionNeedsMathDialect(kind)) return false;
#endif
      return true;
    }
    case TritonOpCategory::DATA_MOVEMENT:
      return lower == "concat" || lower == "tile";
    case TritonOpCategory::SHAPE_MANIPULATION:
      return lower == "reshape" || lower == "flatten" || lower == "permute" || lower == "transpose" ||
             lower == "expand_dims" || lower == "expanddims" || lower == "squeeze";
    case TritonOpCategory::BINARY_ELEMENTWISE:
      return cpuExactBinaryOps().count(lower) != 0;
    case TritonOpCategory::UNARY_ELEMENTWISE:
      return lower == "relu" || opName == "clipbyvalue" || opName == "ClipByValue" ||
             cpuExactScalarOps().count(lower) != 0 || cpuExactPlainUnaryOps().count(lower) != 0;
    case TritonOpCategory::IDENTITY:
    case TritonOpCategory::CAST:
      return true;
    default:
      return false;
  }
}

SegmentProfile CpuIRBuilder::profileSegment(NativeSlot* slots, int startSlot, int endSlot,
                                             NDArray** outputSlots, int totalOutputSlots) {
  return GraphAnalysisUtils::profileSegment(slots, startSlot, endSlot, outputSlots, totalOutputSlots);
}

std::unordered_set<int> CpuIRBuilder::computeExternallyVisibleOutputs(
    NativeSlot* slots, int startSlot, int endSlot, int totalSlots) {
  return GraphAnalysisUtils::computeExternallyVisibleOutputs(slots, startSlot, endSlot, totalSlots);
}

SegmentAnalysis CpuIRBuilder::analyzeSegment(NativeSlot* slots, int startSlot, int endSlot,
                                              int totalSlots,
                                              NDArray** externalInputs, int numExternalInputs,
                                              NDArray** outputSlots, int totalOutputSlots) {
  auto profile = profileSegment(slots, startSlot, endSlot, outputSlots, totalOutputSlots);
  SegmentAnalysis analysis;

  // Category counts by the CPU builder's own per-slot classification (cpuCategoryOf), which also
  // covers the legacy ops the shared table does not key (summary-stats var/std, ClipByValue).
  int numUnsupported = 0;
  for (int i = startSlot; i <= endSlot; i++) {
    switch (cpuCategoryOf(slots[i])) {
      case TritonOpCategory::BINARY_ELEMENTWISE:
      case TritonOpCategory::UNARY_ELEMENTWISE: analysis.numElementwise++; break;
      case TritonOpCategory::REDUCTION: analysis.numReduction++; break;
      case TritonOpCategory::SHAPE_MANIPULATION: analysis.numShapeManip++; break;
      case TritonOpCategory::DATA_MOVEMENT: analysis.numDataMovement++; break;
      case TritonOpCategory::IDENTITY: analysis.numIdentity++; break;
      case TritonOpCategory::CAST: analysis.numCast++; break;
      case TritonOpCategory::UNSUPPORTED: numUnsupported++; break;
      default: break;
    }
  }

  // Count unique input args
  std::unordered_set<int> internalSlotOutputs;
  for (int i = startSlot; i <= endSlot; i++) {
    for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
      internalSlotOutputs.insert(slots[i].wiring.outputSlotIndices[o]);
    }
  }

  std::unordered_set<int> seenInputs;
  int inputArgCount = 0;
  for (int i = startSlot; i <= endSlot; i++) {
    for (int inp = 0; inp < slots[i].wiring.numInputs; inp++) {
      int srcIdx = slots[i].wiring.inputSourceIndices[inp];
      if (seenInputs.count(srcIdx)) continue;
      seenInputs.insert(srcIdx);
      if (srcIdx < 0) {
        int extIdx = -(srcIdx + 1);
        if (extIdx < numExternalInputs && externalInputs && externalInputs[extIdx]) inputArgCount++;
      } else if (!internalSlotOutputs.count(srcIdx)) {
        if (srcIdx < totalOutputSlots && outputSlots && outputSlots[srcIdx]) inputArgCount++;
      }
    }
  }

  auto externalOutputs = computeExternallyVisibleOutputs(slots, startSlot, endSlot, totalSlots);
  int outputArgCount = static_cast<int>(externalOutputs.size());

  analysis.totalInputArgs = inputArgCount;
  analysis.totalOutputArgs = outputArgCount;
  analysis.totalArgs = inputArgCount + outputArgCount + 1;

  // Every slot must pass the exact-lowering admission; an op without a category is declined first.
  std::string admissionFailure;

  if (numUnsupported > 0) {
    analysis.canCompile = false;
    analysis.failureReason = "Segment contains unsupported ops";
  } else if (!checkCpuSegmentAdmission(slots, startSlot, endSlot, externalInputs, numExternalInputs,
                                       outputSlots, totalOutputSlots, admissionFailure)) {
    analysis.canCompile = false;
    analysis.failureReason = admissionFailure;
  } else {
    analysis.canCompile = true;

    // Admission only passes element-wise, reduction, data-movement (concat/tile) and shape ops.
    if (analysis.numReduction > 0) {
      analysis.pattern = SegmentKernelPattern::REDUCTION_1D;
    } else if (analysis.numDataMovement > 0 || analysis.numShapeManip > 0) {
      analysis.pattern = SegmentKernelPattern::WHOLE_GRAPH;
    } else {
      analysis.pattern = SegmentKernelPattern::ELEMENTWISE_1D;
    }
  }

  DSP_DIAG(COMPILE, "CpuIRBuilder::analyzeSegment [%d-%d]: %d ops, canCompile=%s, "
            "elem=%d reduce=%d shape=%d data=%d identity=%d cast=%d",
            startSlot, endSlot, profile.totalOps,
            analysis.canCompile ? "true" : "false",
            analysis.numElementwise, analysis.numReduction, analysis.numShapeManip,
            analysis.numDataMovement, analysis.numIdentity, analysis.numCast);

  return analysis;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Scalar emit helpers (inside scf.for body)
// ═══════════════════════════════════════════════════════════════════════════════

mlir::Value CpuIRBuilder::emitBinaryElementwise(mlir::OpBuilder& builder, mlir::Location loc,
                                                  const std::string& opName,
                                                  mlir::Value lhs, mlir::Value rhs,
                                                  mlir::Type resultType) {
  std::string lower = toLower(opName);

  if (lower == "add") return builder.create<mlir::arith::AddFOp>(loc, lhs, rhs);
  if (lower == "subtract" || lower == "sub") return builder.create<mlir::arith::SubFOp>(loc, lhs, rhs);
  if (lower == "multiply" || lower == "mul") return builder.create<mlir::arith::MulFOp>(loc, lhs, rhs);
  if (lower == "divide" || lower == "div" || lower == "realdiv")
    return builder.create<mlir::arith::DivFOp>(loc, lhs, rhs);
  // sd_min / sd_max are `a < b ? a : b` / `a > b ? a : b`: a NaN operand yields the other
  // operand's lane per that select, which arith.minimumf/maximumf (NaN-propagating, -0 < +0) do not.
  if (lower == "minimum" || lower == "min" || lower == "min_pairwise" || lower == "minpairwise") {
    auto lt = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, lhs, rhs);
    return builder.create<mlir::arith::SelectOp>(loc, lt, lhs, rhs);
  }
  if (lower == "maximum" || lower == "max" || lower == "max_pairwise" || lower == "maxpairwise") {
    auto gt = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, lhs, rhs);
    return builder.create<mlir::arith::SelectOp>(loc, gt, lhs, rhs);
  }
  if (lower == "floormod") {
    // ops.h FloorMod: m = fmodf(d1, d2); (d1 < 0) == (d2 < 0) ? m : fmodf(m + d2, d2).
    // arith.remf is fmodf.
    auto zero = builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(resultType, 0.0));
    mlir::Value m = builder.create<mlir::arith::RemFOp>(loc, lhs, rhs);
    auto lhsNeg = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, lhs, zero);
    auto rhsNeg = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, rhs, zero);
    auto sameSign = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, lhsNeg, rhsNeg);
    auto shifted = builder.create<mlir::arith::AddFOp>(loc, m, rhs);
    mlir::Value adjusted = builder.create<mlir::arith::RemFOp>(loc, shifted, rhs);
    return builder.create<mlir::arith::SelectOp>(loc, sameSign, m, adjusted);
  }
  if (lower == "reversedivide") return builder.create<mlir::arith::DivFOp>(loc, rhs, lhs);
  if (lower == "reversesubtract") return builder.create<mlir::arith::SubFOp>(loc, rhs, lhs);
  if (lower == "squaredsubtract") {
    auto diff = builder.create<mlir::arith::SubFOp>(loc, lhs, rhs);
    return builder.create<mlir::arith::MulFOp>(loc, diff, diff);
  }
#ifdef SD_CPUIR_HAS_MATH
  if (lower == "pow") return builder.create<mlir::math::PowFOp>(loc, lhs, rhs);  // sd_pow<float> = powf
  if (lower == "floordiv") {
    // FloorDiv: sd_divide<X, Y, double>, floor in double, cast to the output type.
    auto f64 = builder.getF64Type();
    auto lhsD = builder.create<mlir::arith::ExtFOp>(loc, f64, lhs);
    auto rhsD = builder.create<mlir::arith::ExtFOp>(loc, f64, rhs);
    auto quotient = builder.create<mlir::arith::DivFOp>(loc, lhsD, rhsD);
    auto floored = builder.create<mlir::math::FloorOp>(loc, quotient);
    return builder.create<mlir::arith::TruncFOp>(loc, resultType, floored);
  }
  if (lower == "swish_mul" || lower == "swishmul") {
    // siluAndMul: Swish (x * sd_sigmoid(x), rounded to the element type) times y.
    auto one = builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(resultType, 1.0));
    auto negX = builder.create<mlir::arith::NegFOp>(loc, lhs);
    auto denom = builder.create<mlir::arith::AddFOp>(loc, one, emitSdExp(builder, loc, negX, resultType));
    auto sigmoid = builder.create<mlir::arith::DivFOp>(loc, one, denom);
    auto xSig = builder.create<mlir::arith::MulFOp>(loc, lhs, sigmoid);
    return builder.create<mlir::arith::MulFOp>(loc, xSig, rhs);
  }
#endif

  // No exact lowering (mod, atan2, multiply_no_nan, ...): admission declines these; a null value
  // makes buildModule discard the module so the segment runs natively.
  DSP_DIAG(FALLBACK, "CpuIRBuilder: binary op '%s' has no exact CPU MLIR lowering", opName.c_str());
  return mlir::Value();
}

mlir::Value CpuIRBuilder::emitUnaryElementwise(mlir::OpBuilder& builder, mlir::Location loc,
                                                 const std::string& opName,
                                                 mlir::Value input, mlir::Type resultType,
                                                 const double* tArgs, int numTArgs) {
  std::string lower = toLower(opName);
  auto constF = [&](double val) -> mlir::Value {
    return builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(resultType, val));
  };

  auto cmpF = [&](mlir::arith::CmpFPredicate pred, mlir::Value a, mlir::Value b) -> mlir::Value {
    return builder.create<mlir::arith::CmpFOp>(loc, pred, a, b);
  };
  auto select = [&](mlir::Value cond, mlir::Value a, mlir::Value b) -> mlir::Value {
    return builder.create<mlir::arith::SelectOp>(loc, cond, a, b);
  };
  using Pred = mlir::arith::CmpFPredicate;
  // The scalar operand / activation parameter (BaseScalarOp scalar, T_ARG(0)); cast to the
  // element type exactly as the native scalar NDArray is.
  const bool hasT0 = numTArgs > 0 && tArgs != nullptr;
  const double t0 = hasT0 ? tArgs[0] : 0.0;

  // ── Plain arithmetic / selects (ops.h formulas) ──
  if (lower == "relu") {
    // RELU scalar: x < cutoff ? cutoff : x (cutoff = T_ARG(0), 0 when the declarable op has none;
    // admission declines a legacy relu without its scalar). -0.0 and NaN pass through, unlike maximumf.
    auto cutoff = constF(t0);
    return select(cmpF(Pred::OLT, input, cutoff), cutoff, input);
  }
  if (lower == "relu6") {
    // RELU6: relu = RELU(x, T_ARG(0)); relu < 6 ? relu : 6.
    if (!hasT0) return mlir::Value();
    auto cutoff = constF(t0);
    auto six = constF(6.0);
    auto relu = select(cmpF(Pred::OLT, input, cutoff), cutoff, input);
    return select(cmpF(Pred::OLT, relu, six), relu, six);
  }
  if (lower == "leakyrelu") {
    // LeakyRELU: x < 0 ? alpha * x : x, alpha = the scalar (no default on the scalar op).
    if (!hasT0) return mlir::Value();
    auto scaled = builder.create<mlir::arith::MulFOp>(loc, constF(t0), input);
    return select(cmpF(Pred::OLT, input, constF(0.0)), scaled, input);
  }
  if (lower == "hardtanh") {
    // HardTanh: x < -1 ? -1 : (x > 1 ? 1 : x).
    auto minusOne = constF(-1.0);
    auto one = constF(1.0);
    auto upper = select(cmpF(Pred::OGT, input, one), one, input);
    return select(cmpF(Pred::OLT, input, minusOne), minusOne, upper);
  }
  if (lower == "neg") return builder.create<mlir::arith::NegFOp>(loc, input);
  if (lower == "square") return builder.create<mlir::arith::MulFOp>(loc, input, input);
  if (lower == "reciprocal") return builder.create<mlir::arith::DivFOp>(loc, constF(1.0), input);
  if (lower == "sign") {
    // Sign: (x > 0) - (x < 0) converted to the element type (NaN -> +0).
    auto zero = constF(0.0);
    auto posVal = select(cmpF(Pred::OGT, input, zero), constF(1.0), zero);
    return select(cmpF(Pred::OLT, input, zero), constF(-1.0), posVal);
  }
  // Scalar ops: d1 op scalar (reverse forms: scalar op d1). The scalar has no default.
  const bool isScalarOp = lower == "add_scalar" || lower == "subtract_scalar" || lower == "sub_scalar" ||
                          lower == "multiply_scalar" || lower == "mul_scalar" || lower == "divide_scalar" ||
                          lower == "div_scalar" || lower == "rsub_scalar" || lower == "rdiv_scalar";
  if (isScalarOp && !hasT0) return mlir::Value();
  if (lower == "add_scalar") return builder.create<mlir::arith::AddFOp>(loc, input, constF(t0));
  if (lower == "subtract_scalar" || lower == "sub_scalar") return builder.create<mlir::arith::SubFOp>(loc, input, constF(t0));
  if (lower == "multiply_scalar" || lower == "mul_scalar") return builder.create<mlir::arith::MulFOp>(loc, input, constF(t0));
  if (lower == "divide_scalar" || lower == "div_scalar") return builder.create<mlir::arith::DivFOp>(loc, input, constF(t0));
  if (lower == "rsub_scalar") return builder.create<mlir::arith::SubFOp>(loc, constF(t0), input);
  if (lower == "rdiv_scalar") return builder.create<mlir::arith::DivFOp>(loc, constF(t0), input);

  // ── Legacy TRANSFORM_STRICT activations (admitted only on the matching legacy op number) ──
  // Float literals are the f32 values eager uses (static_cast<X>(...) of the ops.h constants).
  auto constF32 = [&](float val) -> mlir::Value { return constF(static_cast<double>(val)); };
  if (lower == "hard_sigmoid") {
    // ops.h HardSigmoid: sd_min(1, sd_max(0, 0.2f * d1 + 0.5f)) with sd_max(a, b) = a > b ? a : b and
    // sd_min(a, b) = a < b ? a : b (NaN passes through both).
    auto inner = builder.create<mlir::arith::AddFOp>(
        loc, builder.create<mlir::arith::MulFOp>(loc, constF32(0.2f), input), constF32(0.5f));
    auto zero = constF(0.0);
    auto one = constF(1.0);
    auto lowered = select(cmpF(Pred::OGT, zero, inner), zero, inner);
    return select(cmpF(Pred::OLT, one, lowered), one, lowered);
  }
  // ops.h Erf / Erfc: sd_erf / sd_erfc -> p_erf<float> / p_erfc<float> = erff / erfcf.
  if (lower == "erf") return emitLibmUnaryCall(builder, loc, "erff", input);
  if (lower == "erfc") return emitLibmUnaryCall(builder, loc, "erfcf", input);

#ifdef SD_CPUIR_HAS_MATH
  // ── libm-backed ops (math.* lowers to the same libm calls the native float kernels make) ──
  if (lower == "abs") return builder.create<mlir::math::AbsFOp>(loc, input);       // fabsf
  if (lower == "sqrt") return builder.create<mlir::math::SqrtOp>(loc, input);      // sqrtf
  if (lower == "rsqrt") {
    // RSqrt: 1 / sd_sqrt(x), a rounded division (math.rsqrt may lower to an estimate).
    return builder.create<mlir::arith::DivFOp>(loc, constF(1.0), builder.create<mlir::math::SqrtOp>(loc, input));
  }
  if (lower == "ceil") return builder.create<mlir::math::CeilOp>(loc, input);
  if (lower == "floor") return builder.create<mlir::math::FloorOp>(loc, input);
  if (lower == "round") return builder.create<mlir::math::RoundOp>(loc, input);    // roundf
  if (lower == "sin") return builder.create<mlir::math::SinOp>(loc, input);
  if (lower == "cos") return builder.create<mlir::math::CosOp>(loc, input);
  // Exp/Log are sd_exp (argument clamped to [-88, 88]) and sd_log (0 -> SD_EPSILON).
  if (lower == "exp") return emitSdExp(builder, loc, input, resultType);
  if (lower == "log") return emitSdLog(builder, loc, input, resultType);
  // Log1p: sd_log1p (log1pf; the pole x == -1 is sd_log(0) = logf(SD_EPSILON)).
  if (lower == "log1p") return emitSdLog1p(builder, loc, input, resultType);
  if (lower == "expm1") return emitSdExpm1(builder, loc, input, resultType);
  if (lower == "logsigmoid") {
    // ops.h LogSigmoid: -sd_log1p(sd_exp(-x)), not log of a rounded sigmoid.
    auto expNeg = emitSdExp(builder, loc, builder.create<mlir::arith::NegFOp>(loc, input), resultType);
    auto logPart = emitSdLog1p(builder, loc, expNeg, resultType);
    if (!logPart) return mlir::Value();
    return builder.create<mlir::arith::NegFOp>(loc, logPart);
  }
  auto sdSigmoid = [&](mlir::Value x) -> mlir::Value {
    // sd_sigmoid: 1 / (1 + sd_exp(-x)) in the element type.
    auto one = constF(1.0);
    auto expNeg = emitSdExp(builder, loc, builder.create<mlir::arith::NegFOp>(loc, x), resultType);
    return builder.create<mlir::arith::DivFOp>(loc, one, builder.create<mlir::arith::AddFOp>(loc, one, expNeg));
  };
  if (lower == "sigmoid") return sdSigmoid(input);
  if (lower == "silu" || lower == "swish") {
    // Swish: x * sd_sigmoid(x); silu: Sigmoid stored, then multiplied by x (same rounding).
    return builder.create<mlir::arith::MulFOp>(loc, input, sdSigmoid(input));
  }
  // sd_softplus<float, float>: absX = x < 0 ? -x : x; maxVal = x > 0 ? x : 0;
  // maxVal + sd_log1p(sd_exp(-absX)). Shared by softplus and mish. Null when the libm
  // declaration cannot be placed (the slot then runs natively).
  auto sdSoftplus = [&](mlir::Value x) -> mlir::Value {
    auto zero = constF(0.0);
    auto negX = builder.create<mlir::arith::NegFOp>(loc, x);
    auto absX = select(cmpF(Pred::OLT, x, zero), negX, x);
    auto maxVal = select(cmpF(Pred::OGT, x, zero), x, zero);
    auto expNeg = emitSdExp(builder, loc, builder.create<mlir::arith::NegFOp>(loc, absX), resultType);
    auto logPart = emitSdLog1p(builder, loc, expNeg, resultType);
    if (!logPart) return mlir::Value();
    return builder.create<mlir::arith::AddFOp>(loc, maxVal, logPart);
  };
  if (lower == "softplus") return sdSoftplus(input);
  if (lower == "softsign") {
    // sd_softsign: x / (1 + sd_abs(x)), sd_abs<float> = fabsf.
    auto absX = builder.create<mlir::math::AbsFOp>(loc, input);
    return builder.create<mlir::arith::DivFOp>(loc, input, builder.create<mlir::arith::AddFOp>(loc, constF(1.0), absX));
  }
  if (lower == "elu") {
    // sd_elu: x >= 0 ? x : alpha * sd_expm1(x), alpha = T_ARG(0) (default 1).
    const double alpha = hasT0 ? t0 : 1.0;
    auto expMinus1 = emitSdExpm1(builder, loc, input, resultType);
    if (!expMinus1) return mlir::Value();
    auto negBranch = builder.create<mlir::arith::MulFOp>(loc, constF(alpha), expMinus1);
    return select(cmpF(Pred::OGE, input, constF(0.0)), input, negBranch);
  }

  // Match the loaded CPU artifact's compiler policy, not the JIT host's ISA.
  // The volatile inputs prevent constant folding; the separate product forces
  // an intermediate FLOAT32 rounding. This is evaluated once, not per element.
  // Only the eager multiply-add expression below (precise_gelu) opts into contraction;
  // the engine's general FP-fusion policy stays strict.
  static const bool eagerContractsMulAdd = []() {
    volatile float a = 0x1.000002p0f;
    volatile float b = 0x1.000002p0f;
    volatile float c = -0x1.000004p0f;
    const float expression = a * b + c;
    volatile float product = a * b;
    const float separate = product + c;
    return expression != separate;
  }();
  auto nativeMulAdd = [&](mlir::Value a, mlir::Value b, mlir::Value c) -> mlir::Value {
    if (eagerContractsMulAdd) return builder.create<mlir::math::FmaOp>(loc, a, b, c);
    return builder.create<mlir::arith::AddFOp>(
        loc, builder.create<mlir::arith::MulFOp>(loc, a, b), c);
  };

  // sd_tanh<float, float> (templatemath.h float specialization): sign = copysignfk(1.0f, x) (the
  // sign bit of x on 1.0f), av = sign * x, p = sd_pow<float>((float)M_E, -av * 2.f) = powf,
  // result = sign * ((1 - p) / (1 + p)).
  auto sdTanh = [&](mlir::Value x) -> mlir::Value {
    constexpr double kE = 2.71828182845904523536;  // M_E
    auto one = constF(1.0);
    auto sign = builder.create<mlir::math::CopySignOp>(loc, one, x);
    auto av = builder.create<mlir::arith::MulFOp>(loc, sign, x);
    auto exponent = builder.create<mlir::arith::MulFOp>(loc, builder.create<mlir::arith::NegFOp>(loc, av),
                                                        constF32(2.0f));
    auto p = builder.create<mlir::math::PowFOp>(loc, constF32(static_cast<float>(kE)), exponent);
    auto ratio = builder.create<mlir::arith::DivFOp>(loc, builder.create<mlir::arith::SubFOp>(loc, one, p),
                                                     builder.create<mlir::arith::AddFOp>(loc, one, p));
    return builder.create<mlir::arith::MulFOp>(loc, sign, ratio);
  };
  if (lower == "tanh") return sdTanh(input);  // ops.h Tanh: sd_tanh<X, X>(d1)
  if (lower == "mish") {
    // ops.h Mish: d1 * sd_tanh<X, X>(sd_softplus<X, X>(d1)).
    auto softplus = sdSoftplus(input);
    if (!softplus) return mlir::Value();
    return builder.create<mlir::arith::MulFOp>(loc, input, sdTanh(softplus));
  }
  if (lower == "gelu") {
    // ops.h GELU (sigmoid approximation): d1 * sd_sigmoid<X, X>(1.702f * d1).
    auto scaled = builder.create<mlir::arith::MulFOp>(loc, constF32(1.702f), input);
    return builder.create<mlir::arith::MulFOp>(loc, input, sdSigmoid(scaled));
  }
  if (lower == "precise_gelu") {
    // ops.h PreciseGELU: sp = sd_sqrt((X)2 / (X)M_PI) (sqrtf, correctly rounded, folded here);
    // xp = d1 + (X)0.044715 * sd_pow(d1, (X)3) (powf); (d1 / 2) * (1 + sd_tanh(sp * xp)).
    constexpr double kPi = 3.14159265358979323846;  // M_PI
    const float sp = std::sqrt(2.0f / static_cast<float>(kPi));
    auto cube = builder.create<mlir::math::PowFOp>(loc, input, constF32(3.0f));
    auto xp = nativeMulAdd(constF32(static_cast<float>(0.044715)), cube, input);
    auto t = sdTanh(builder.create<mlir::arith::MulFOp>(loc, constF32(sp), xp));
    auto half = builder.create<mlir::arith::DivFOp>(loc, input, constF32(2.0f));
    return builder.create<mlir::arith::MulFOp>(loc, half, builder.create<mlir::arith::AddFOp>(loc, constF(1.0), t));
  }
  if (lower == "selu") {
    // ops.h SELU: d1 > 0 ? L * d1 : L * (A * sd_expm1(d1)), A = (X)SELU_ALPHA, L = (X)SELU_LAMBDA.
    // Two separately rounded products (no multiply-add left to contract).
    const float alpha = static_cast<float>(1.6732632423543772848170429916717);   // SELU_ALPHA
    const float lambda = static_cast<float>(1.0507009873554804934193349852946);  // SELU_LAMBDA
    auto positive = builder.create<mlir::arith::MulFOp>(loc, constF32(lambda), input);
    auto expMinus1 = emitSdExpm1(builder, loc, input, resultType);
    if (!expMinus1) return mlir::Value();
    auto alphaExpm1 = builder.create<mlir::arith::MulFOp>(loc, constF32(alpha), expMinus1);
    auto negative = builder.create<mlir::arith::MulFOp>(loc, constF32(lambda), alphaExpm1);
    return select(cmpF(Pred::OGT, input, constF(0.0)), positive, negative);
  }
#endif

  // No exact lowering (clip forms -- lowered by the slot-aware clip path in buildModule -- and
  // anything unknown). Admission declines these; a null value makes buildModule discard the module
  // so the segment runs natively.
  DSP_DIAG(FALLBACK, "CpuIRBuilder: unary op '%s' has no exact CPU MLIR lowering", opName.c_str());
  return mlir::Value();
}

// ═══════════════════════════════════════════════════════════════════════════════
// Full-array emit helpers (emit their own loop nests)
// ═══════════════════════════════════════════════════════════════════════════════

bool CpuIRBuilder::emitReductionOp(mlir::OpBuilder& builder, mlir::Location loc,
                                    const std::string& opName,
                                    mlir::Value inputMemref, mlir::Value outputMemref,
                                    NDArray* inputArray, NDArray* outputArray,
                                    const std::vector<int>& reductionAxes,
                                    bool biasCorrected, mlir::Type elemType) {
  const CpuReductionKind kind = classifyCpuReduction(opName);
  auto f64Type = builder.getF64Type();

  // Split logical dimensions into kept/output and reduced; use the input's actual strides.
  const auto inputShape = shapeVectorOf(inputArray);
  const int rank = static_cast<int>(inputShape.size());
  std::vector<LongType> inStrides(inputArray->stridesOf(), inputArray->stridesOf() + rank);
  std::vector<bool> reduced(static_cast<size_t>(rank), false);
  for (int axis : reductionAxes) reduced[static_cast<size_t>(axis)] = true;

  std::vector<LongType> keptDims, keptStrides, redDims, redStrides;
  LongType outLen = 1, redLen = 1;
  for (int d = 0; d < rank; d++) {
    if (reduced[static_cast<size_t>(d)]) {
      redDims.push_back(inputShape[static_cast<size_t>(d)]);
      redStrides.push_back(inStrides[static_cast<size_t>(d)]);
      redLen *= inputShape[static_cast<size_t>(d)];
    } else {
      keptDims.push_back(inputShape[static_cast<size_t>(d)]);
      keptStrides.push_back(inStrides[static_cast<size_t>(d)]);
      outLen *= inputShape[static_cast<size_t>(d)];
    }
  }
  // When the reduced axes are exactly the trailing block, each output element owns the
  // contiguous run [o * redLen, (o + 1) * redLen) and no coordinate decomposition is needed.
  const int numReduced = static_cast<int>(reductionAxes.size());
  bool trailingBlock = true;
  LongType denseStride = 1;
  for (int d = rank - 1; d >= 0; d--) {
    if (inputShape[d] > 1 && inStrides[d] != denseStride) trailingBlock = false;
    denseStride *= inputShape[d];
  }
  for (int d = 0; d < rank; d++) {
    if (reduced[static_cast<size_t>(d)] != (d >= rank - numReduced)) {
      trailingBlock = false;
      break;
    }
  }

  auto cIndex = [&](LongType v) -> mlir::Value {
    return builder.create<mlir::arith::ConstantIndexOp>(loc, static_cast<int64_t>(v));
  };
  auto cFloat = [&](mlir::Type type, double v) -> mlir::Value {
    return builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(type, v));
  };
  // Input offset of C-order linear index `linear` over `dims`, whose input strides are `strides`.
  auto decompose = [&](mlir::Value linear, const std::vector<LongType>& dims,
                       const std::vector<LongType>& strides) -> mlir::Value {
    mlir::Value offset = cIndex(0);
    mlir::Value rest = linear;
    for (int i = static_cast<int>(dims.size()) - 1; i >= 0; i--) {
      mlir::Value coord = rest;
      if (i > 0) {
        auto dim = cIndex(dims[static_cast<size_t>(i)]);
        coord = builder.create<mlir::arith::RemUIOp>(loc, rest, dim);
        rest = builder.create<mlir::arith::DivUIOp>(loc, rest, dim);
      }
      auto contribution = builder.create<mlir::arith::MulIOp>(loc, coord, cIndex(strides[static_cast<size_t>(i)]));
      offset = builder.create<mlir::arith::AddIOp>(loc, offset, contribution);
    }
    return offset;
  };
  auto loadReduced = [&](mlir::Value base, mlir::Value k) -> mlir::Value {
    mlir::Value offset = trailingBlock ? builder.create<mlir::arith::AddIOp>(loc, base, k).getResult()
                                       : builder.create<mlir::arith::AddIOp>(loc, base, decompose(k, redDims, redStrides))
                                             .getResult();
    return builder.create<mlir::memref::LoadOp>(loc, inputMemref, mlir::SmallVector<mlir::Value, 1>{offset});
  };
  // One ordered pass over the reduced elements of the output element whose input base is `base`.
  auto fold = [&](mlir::Value base, mlir::Value init,
                  const std::function<mlir::Value(mlir::Value, mlir::Value)>& combine) -> mlir::Value {
    auto forOp = builder.create<mlir::scf::ForOp>(loc, cIndex(0), cIndex(redLen), cIndex(1),
                                                  mlir::SmallVector<mlir::Value, 1>{init});
    auto& body = forOp.getRegion().front();
    builder.setInsertionPointToStart(&body);
    mlir::Value elem = loadReduced(base, body.getArgument(0));
    mlir::Value next = combine(body.getArgument(1), elem);
    builder.create<mlir::scf::YieldOp>(loc, mlir::SmallVector<mlir::Value, 1>{next});
    builder.setInsertionPointAfter(forOp);
    return forOp.getResult(0);
  };

  // ── Outer loop: one output element per iteration ──
  auto outFor = builder.create<mlir::scf::ForOp>(loc, cIndex(0), cIndex(outLen), cIndex(1));
  builder.setInsertionPointToStart(outFor.getBody());
  mlir::Value o = outFor.getInductionVar();
  mlir::Value base = trailingBlock ? builder.create<mlir::arith::MulIOp>(loc, o, cIndex(redLen)).getResult()
                                   : decompose(o, keptDims, keptStrides);
  base = builder.create<mlir::arith::AddIOp>(loc, base, cIndex(-cpuMinimumOffset(inputArray)));

  mlir::Value result;
  switch (kind) {
    case CpuReductionKind::SUM:
    case CpuReductionKind::MEAN: {
      result = fold(base, cFloat(elemType, 0.0), [&](mlir::Value acc, mlir::Value x) -> mlir::Value {
        return builder.create<mlir::arith::AddFOp>(loc, acc, x);
      });
      if (kind == CpuReductionKind::MEAN) {
        result = builder.create<mlir::arith::DivFOp>(loc, result, cFloat(elemType, static_cast<double>(redLen)));
      }
      break;
    }
    case CpuReductionKind::MAX:
      // True identities (+-inf), as native reduce Max/Min (ops.h -infOrMax / +infOrMax).
      result = fold(base, cFloat(elemType, -std::numeric_limits<double>::infinity()),
                    [&](mlir::Value acc, mlir::Value x) -> mlir::Value {
                      return builder.create<mlir::arith::MaximumFOp>(loc, acc, x);
                    });
      break;
    case CpuReductionKind::MIN:
      result = fold(base, cFloat(elemType, std::numeric_limits<double>::infinity()),
                    [&](mlir::Value acc, mlir::Value x) -> mlir::Value {
                      return builder.create<mlir::arith::MinimumFOp>(loc, acc, x);
                    });
      break;
    case CpuReductionKind::PROD:
      result = fold(base, cFloat(elemType, 1.0), [&](mlir::Value acc, mlir::Value x) -> mlir::Value {
        return builder.create<mlir::arith::MulFOp>(loc, acc, x);
      });
      break;
#ifdef SD_CPUIR_HAS_MATH
    case CpuReductionKind::NORM1:
      result = fold(base, cFloat(elemType, 0.0), [&](mlir::Value acc, mlir::Value x) -> mlir::Value {
        return builder.create<mlir::arith::AddFOp>(loc, acc, builder.create<mlir::math::AbsFOp>(loc, x));
      });
      break;
    case CpuReductionKind::NORM2:
      result = fold(base, cFloat(elemType, 0.0), [&](mlir::Value acc, mlir::Value x) -> mlir::Value {
        return builder.create<mlir::arith::AddFOp>(loc, acc, builder.create<mlir::arith::MulFOp>(loc, x, x));
      });
      result = builder.create<mlir::math::SqrtOp>(loc, result);
      break;
    case CpuReductionKind::NORM_MAX:
      // |x| >= 0, so 0 is the identity.
      result = fold(base, cFloat(elemType, 0.0), [&](mlir::Value acc, mlir::Value x) -> mlir::Value {
        return builder.create<mlir::arith::MaximumFOp>(loc, acc, builder.create<mlir::math::AbsFOp>(loc, x));
      });
      break;
    case CpuReductionKind::LOGSUMEXP: {
      // Native reduce_logsumexp: shift = max over the slice, replaced by 0 when non-finite (TF
      // semantics; inf - inf would be NaN), then log(sum(exp(x - shift))) + shift with the eager
      // transform Exp / Log (sd_exp clamps to [-88, 88], sd_log maps 0 to SD_EPSILON).
      mlir::Value maxVal = fold(base, cFloat(elemType, -std::numeric_limits<double>::infinity()),
                                [&](mlir::Value acc, mlir::Value x) -> mlir::Value {
                                  return builder.create<mlir::arith::MaximumFOp>(loc, acc, x);
                                });
      auto selfDelta = builder.create<mlir::arith::SubFOp>(loc, maxVal, maxVal);
      auto maxIsFinite =
          builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::ORD, selfDelta, selfDelta);
      mlir::Value shift = builder.create<mlir::arith::SelectOp>(loc, maxIsFinite, maxVal, cFloat(elemType, 0.0));
      mlir::Value sumExp = fold(base, cFloat(elemType, 0.0), [&](mlir::Value acc, mlir::Value x) -> mlir::Value {
        auto shifted = builder.create<mlir::arith::SubFOp>(loc, x, shift);
        return builder.create<mlir::arith::AddFOp>(loc, acc, emitSdExp(builder, loc, shifted, elemType));
      });
      result = builder.create<mlir::arith::AddFOp>(loc, emitSdLog(builder, loc, sumExp, elemType), shift);
      break;
    }
#endif
    case CpuReductionKind::VARIANCE:
    case CpuReductionKind::STDEV: {
      // SummaryStatsData semantics: double accumulation, 0 for n <= 1, M2 / n or M2 / (n - 1).
      // Two passes per output (mean, then centred squares) keep the result stable without the
      // catastrophic cancellation of sum(x^2) - n * mean^2.
      if (redLen <= 1) {
        result = cFloat(f64Type, 0.0);
      } else {
        mlir::Value sum = fold(base, cFloat(f64Type, 0.0), [&](mlir::Value acc, mlir::Value x) -> mlir::Value {
          auto wide = builder.create<mlir::arith::ExtFOp>(loc, f64Type, x);
          return builder.create<mlir::arith::AddFOp>(loc, acc, wide);
        });
        mlir::Value mean = builder.create<mlir::arith::DivFOp>(loc, sum, cFloat(f64Type, static_cast<double>(redLen)));
        mlir::Value m2 = fold(base, cFloat(f64Type, 0.0), [&](mlir::Value acc, mlir::Value x) -> mlir::Value {
          auto wide = builder.create<mlir::arith::ExtFOp>(loc, f64Type, x);
          auto delta = builder.create<mlir::arith::SubFOp>(loc, wide, mean);
          auto sq = builder.create<mlir::arith::MulFOp>(loc, delta, delta);
          return builder.create<mlir::arith::AddFOp>(loc, acc, sq);
        });
        const double divisor = biasCorrected ? static_cast<double>(redLen - 1) : static_cast<double>(redLen);
        result = builder.create<mlir::arith::DivFOp>(loc, m2, cFloat(f64Type, divisor));
      }
#ifdef SD_CPUIR_HAS_MATH
      if (kind == CpuReductionKind::STDEV) result = builder.create<mlir::math::SqrtOp>(loc, result);
#endif
      if (result.getType() != elemType) result = builder.create<mlir::arith::TruncFOp>(loc, elemType, result);
      break;
    }
    default:
      // analyzeSegment admits only classified kinds (and math-dependent kinds only when the math
      // dialect is present); the caller discards the partially built module.
      DSP_DIAG(COMPILE, "CpuIRBuilder::emitReductionOp: reduction '%s' has no lowering", opName.c_str());
      return false;
  }

  auto outputIndex = emitLogicalOffset(builder, loc, o, outputArray);
  builder.create<mlir::memref::StoreOp>(loc, result, outputMemref, mlir::SmallVector<mlir::Value, 1>{outputIndex});
  builder.setInsertionPointAfter(outFor);
  return true;
}

void CpuIRBuilder::emitConcatOp(mlir::OpBuilder& builder, mlir::Location loc,
                                  const std::vector<mlir::Value>& inputMemrefs,
                                  mlir::Value outputMemref,
                                  const std::vector<NDArray*>& inputArrays,
                                  NDArray* outputArray,
                                  int axis, mlir::Type elemType) {
  const auto outputShape = shapeVectorOf(outputArray);
  // Logical C-order: a coordinate splits into (outer, j, inner) around `axis`, where inner is the
  // product of the extents after the axis. Input k element (outer, j, inner) is output element
  // (outer, offset_k + j, inner). Every input shares the output's extents off the axis.
  LongType inner = 1;
  for (size_t d = static_cast<size_t>(axis) + 1; d < outputShape.size(); d++) inner *= outputShape[d];
  const LongType outAxis = outputShape[static_cast<size_t>(axis)];

  auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
  auto one = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
  auto outBlockC = builder.create<mlir::arith::ConstantIndexOp>(loc, outAxis * inner);

  LongType axisOffset = 0;
  for (size_t k = 0; k < inputMemrefs.size(); k++) {
    const auto inShape = shapeVectorOf(inputArrays[k]);
    const LongType inAxis = inShape[static_cast<size_t>(axis)];
    LongType inLen = 1;
    for (LongType v : inShape) inLen *= v;
    if (inLen == 0) continue;

    auto lenC = builder.create<mlir::arith::ConstantIndexOp>(loc, inLen);
    auto inBlockC = builder.create<mlir::arith::ConstantIndexOp>(loc, inAxis * inner);
    auto offsetC = builder.create<mlir::arith::ConstantIndexOp>(loc, axisOffset * inner);

    auto loop = builder.create<mlir::scf::ForOp>(loc, zero, lenC, one);
    {
      auto& body = loop.getRegion().front();
      builder.setInsertionPointToStart(&body);
      mlir::Value iv = body.getArgument(0);
      // outer = i / (inAxis*inner); rest = i % (inAxis*inner) = j*inner + in
      mlir::Value outer = builder.create<mlir::arith::DivUIOp>(loc, iv, inBlockC);
      mlir::Value rest = builder.create<mlir::arith::RemUIOp>(loc, iv, inBlockC);
      // out = outer*(outAxis*inner) + offset*inner + (j*inner + in)
      mlir::Value outIdx = builder.create<mlir::arith::MulIOp>(loc, outer, outBlockC);
      outIdx = builder.create<mlir::arith::AddIOp>(loc, outIdx, offsetC);
      outIdx = builder.create<mlir::arith::AddIOp>(loc, outIdx, rest);
      auto inIdx = emitLogicalOffset(builder, loc, iv, inputArrays[k]);
      outIdx = emitLogicalOffset(builder, loc, outIdx, outputArray);
      auto elem = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[k], mlir::SmallVector<mlir::Value, 1>{inIdx});
      builder.create<mlir::memref::StoreOp>(loc, elem, outputMemref, mlir::SmallVector<mlir::Value, 1>{outIdx});
      builder.create<mlir::scf::YieldOp>(loc);
    }
    builder.setInsertionPointAfter(loop);
    axisOffset += inAxis;
  }
}

void CpuIRBuilder::emitTileOp(mlir::OpBuilder& builder, mlir::Location loc,
                                mlir::Value inputMemref, mlir::Value outputMemref,
                                NDArray* inputArray, NDArray* outputArray, mlir::Type elemType) {
  const auto inputShape = shapeVectorOf(inputArray);
  const auto outputShape = shapeVectorOf(outputArray);
  // out[c_0..c_{r-1}] = in[c_0 % in_0, ..., c_{r-1} % in_{r-1}], in each operand's layout.
  const int rank = static_cast<int>(outputShape.size());
  LongType outLen = 1;
  for (LongType v : outputShape) outLen *= v;

  std::vector<LongType> inStrides(inputArray->stridesOf(), inputArray->stridesOf() + rank);

  auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
  auto one = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
  auto n = builder.create<mlir::arith::ConstantIndexOp>(loc, outLen);

  auto loop = builder.create<mlir::scf::ForOp>(loc, zero, n, one);
  {
    auto& body = loop.getRegion().front();
    builder.setInsertionPointToStart(&body);
    mlir::Value iv = body.getArgument(0);
    mlir::Value remaining = iv;
    mlir::Value inIdx = builder.create<mlir::arith::ConstantIndexOp>(loc, -cpuMinimumOffset(inputArray));
    // Peel output coordinates from the innermost dimension outward.
    for (int d = rank - 1; d >= 0; d--) {
      auto outDim = builder.create<mlir::arith::ConstantIndexOp>(loc, outputShape[static_cast<size_t>(d)]);
      auto inDim = builder.create<mlir::arith::ConstantIndexOp>(loc, inputShape[static_cast<size_t>(d)]);
      auto inStride = builder.create<mlir::arith::ConstantIndexOp>(loc, inStrides[static_cast<size_t>(d)]);
      mlir::Value coord = builder.create<mlir::arith::RemUIOp>(loc, remaining, outDim);
      remaining = builder.create<mlir::arith::DivUIOp>(loc, remaining, outDim);
      mlir::Value inCoord = builder.create<mlir::arith::RemUIOp>(loc, coord, inDim);
      mlir::Value term = builder.create<mlir::arith::MulIOp>(loc, inCoord, inStride);
      inIdx = builder.create<mlir::arith::AddIOp>(loc, inIdx, term);
    }
    auto elem = builder.create<mlir::memref::LoadOp>(loc, inputMemref, mlir::SmallVector<mlir::Value, 1>{inIdx});
    auto outIdx = emitLogicalOffset(builder, loc, iv, outputArray);
    builder.create<mlir::memref::StoreOp>(loc, elem, outputMemref, mlir::SmallVector<mlir::Value, 1>{outIdx});
    builder.create<mlir::scf::YieldOp>(loc);
  }
  builder.setInsertionPointAfter(loop);
}

void CpuIRBuilder::emitFlatCopy(mlir::OpBuilder& builder, mlir::Location loc,
                                 mlir::Value inputMemref, mlir::Value outputMemref,
                                 NDArray* inputArray, NDArray* outputArray,
                                 int64_t nElements, int64_t outputOffset) {
  // out[outputOffset + i] = in[i]: logical C-order assign through each operand's strides
  // (reshape, expand_dims, squeeze, order-preserving permute, flatten 'c').
  auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
  auto one = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
  auto n = builder.create<mlir::arith::ConstantIndexOp>(loc, nElements);
  auto offset = builder.create<mlir::arith::ConstantIndexOp>(loc, outputOffset);

  auto loop = builder.create<mlir::scf::ForOp>(loc, zero, n, one);
  {
    auto& body = loop.getRegion().front();
    builder.setInsertionPointToStart(&body);
    mlir::Value iv = body.getArgument(0);
    auto inIdx = emitLogicalOffset(builder, loc, iv, inputArray);
    auto elem = builder.create<mlir::memref::LoadOp>(loc, inputMemref, mlir::SmallVector<mlir::Value, 1>{inIdx});
    mlir::Value outIdx = builder.create<mlir::arith::AddIOp>(loc, iv, offset);
    outIdx = emitLogicalOffset(builder, loc, outIdx, outputArray);
    builder.create<mlir::memref::StoreOp>(loc, elem, outputMemref, mlir::SmallVector<mlir::Value, 1>{outIdx});
    builder.create<mlir::scf::YieldOp>(loc);
  }
  builder.setInsertionPointAfter(loop);
}

void CpuIRBuilder::emitPermuteCopy(mlir::OpBuilder& builder, mlir::Location loc,
                                    mlir::Value inputMemref, mlir::Value outputMemref,
                                    NDArray* inputArray, NDArray* outputArray,
                                    const std::vector<int>& permutation) {
  // out[c_0..c_{r-1}] = in[...] with output dimension d walking input dimension permutation[d]
  // (NDArray::permute): outShape[d] = inShape[permutation[d]], and the output coordinate c_d
  // contributes c_d * inStride[permutation[d]] to the physical input offset.
  const auto inputShape = shapeVectorOf(inputArray);
  const int rank = static_cast<int>(permutation.size());
  std::vector<LongType> inStrides(inputArray->stridesOf(), inputArray->stridesOf() + rank);
  LongType total = 1;
  for (LongType extent : inputShape) total *= extent;

  auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
  auto one = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
  auto n = builder.create<mlir::arith::ConstantIndexOp>(loc, total);

  auto loop = builder.create<mlir::scf::ForOp>(loc, zero, n, one);
  {
    auto& body = loop.getRegion().front();
    builder.setInsertionPointToStart(&body);
    mlir::Value iv = body.getArgument(0);
    mlir::Value remaining = iv;
    mlir::Value inIdx = builder.create<mlir::arith::ConstantIndexOp>(loc, -cpuMinimumOffset(inputArray));
    // Peel output coordinates from the innermost output dimension outward.
    for (int d = rank - 1; d >= 0; d--) {
      const int src = permutation[static_cast<size_t>(d)];
      auto outDim = builder.create<mlir::arith::ConstantIndexOp>(loc, inputShape[static_cast<size_t>(src)]);
      auto inStride = builder.create<mlir::arith::ConstantIndexOp>(loc, inStrides[static_cast<size_t>(src)]);
      mlir::Value coord = builder.create<mlir::arith::RemUIOp>(loc, remaining, outDim);
      remaining = builder.create<mlir::arith::DivUIOp>(loc, remaining, outDim);
      mlir::Value term = builder.create<mlir::arith::MulIOp>(loc, coord, inStride);
      inIdx = builder.create<mlir::arith::AddIOp>(loc, inIdx, term);
    }
    auto elem = builder.create<mlir::memref::LoadOp>(loc, inputMemref, mlir::SmallVector<mlir::Value, 1>{inIdx});
    auto outIdx = emitLogicalOffset(builder, loc, iv, outputArray);
    builder.create<mlir::memref::StoreOp>(loc, elem, outputMemref, mlir::SmallVector<mlir::Value, 1>{outIdx});
    builder.create<mlir::scf::YieldOp>(loc);
  }
  builder.setInsertionPointAfter(loop);
}

void CpuIRBuilder::emitFortranOrderFlattenCopy(mlir::OpBuilder& builder, mlir::Location loc,
                                                mlir::Value inputMemref, mlir::Value outputMemref,
                                                NDArray* inputArray, NDArray* outputArray,
                                                int64_t outputOffset) {
  // helpers/cpu/flatten.cpp, order 'f': linear index i decomposes with dimension 0 fastest
  // (x_d = idx % shape[d]; idx /= shape[d] for d = 0..r-1), and z[offset + i] = x[coords . strides]
  // with the input's actual strides.
  const auto inputShape = shapeVectorOf(inputArray);
  const int rank = static_cast<int>(inputShape.size());
  std::vector<LongType> inStrides(inputArray->stridesOf(), inputArray->stridesOf() + rank);
  LongType total = 1;
  for (LongType extent : inputShape) total *= extent;

  auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
  auto one = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
  auto n = builder.create<mlir::arith::ConstantIndexOp>(loc, total);
  auto offset = builder.create<mlir::arith::ConstantIndexOp>(loc, outputOffset);

  auto loop = builder.create<mlir::scf::ForOp>(loc, zero, n, one);
  {
    auto& body = loop.getRegion().front();
    builder.setInsertionPointToStart(&body);
    mlir::Value iv = body.getArgument(0);
    mlir::Value remaining = iv;
    mlir::Value inIdx = builder.create<mlir::arith::ConstantIndexOp>(loc, -cpuMinimumOffset(inputArray));
    for (int d = 0; d < rank; d++) {
      auto dim = builder.create<mlir::arith::ConstantIndexOp>(loc, inputShape[static_cast<size_t>(d)]);
      auto stride = builder.create<mlir::arith::ConstantIndexOp>(loc, inStrides[static_cast<size_t>(d)]);
      mlir::Value coord = builder.create<mlir::arith::RemUIOp>(loc, remaining, dim);
      remaining = builder.create<mlir::arith::DivUIOp>(loc, remaining, dim);
      mlir::Value term = builder.create<mlir::arith::MulIOp>(loc, coord, stride);
      inIdx = builder.create<mlir::arith::AddIOp>(loc, inIdx, term);
    }
    auto elem = builder.create<mlir::memref::LoadOp>(loc, inputMemref, mlir::SmallVector<mlir::Value, 1>{inIdx});
    mlir::Value outIdx = builder.create<mlir::arith::AddIOp>(loc, iv, offset);
    outIdx = emitLogicalOffset(builder, loc, outIdx, outputArray);
    builder.create<mlir::memref::StoreOp>(loc, elem, outputMemref, mlir::SmallVector<mlir::Value, 1>{outIdx});
    builder.create<mlir::scf::YieldOp>(loc);
  }
  builder.setInsertionPointAfter(loop);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Module building — exact lowerings only (admission-checked); anything else fails the module
// ═══════════════════════════════════════════════════════════════════════════════

mlir::OwningOpRef<mlir::ModuleOp> CpuIRBuilder::buildModule(
    mlir::MLIRContext* context,
    NativeSlot* slots, int startSlot, int endSlot,
    int totalSlots,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots) {

  int segSize = endSlot - startSlot + 1;

  // Lowering re-checks admission: a caller that skips analyzeSegment (or a slot rewritten since)
  // must never reach an emitter that would compute something other than the eager op.
  {
    std::string admissionFailure;
    if (!checkCpuSegmentAdmission(slots, startSlot, endSlot, externalInputs, numExternalInputs,
                                  outputSlots, totalOutputSlots, admissionFailure)) {
      DSP_DIAG(COMPILE, "CpuIRBuilder::buildModule: segment [%d-%d] declined: %s",
               startSlot, endSlot, admissionFailure.c_str());
      return mlir::OwningOpRef<mlir::ModuleOp>();
    }
  }

  mlir::OpBuilder builder(context);
  auto loc = builder.getUnknownLoc();

  // ── Step 1: Collect unique buffer arguments ────────────────────────────

  struct BufferArg {
    int sourceIndex;
    bool isOutput;
    NDArray* array;
  };

  std::unordered_map<int, int> sourceToArgIdx;
  std::vector<BufferArg> bufferArgs;

  std::unordered_set<int> internalOutputs;
  for (int i = startSlot; i <= endSlot; i++) {
    for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
      internalOutputs.insert(slots[i].wiring.outputSlotIndices[o]);
    }
  }

  // Collect input buffer args
  for (int i = startSlot; i <= endSlot; i++) {
    for (int inp = 0; inp < slots[i].wiring.numInputs; inp++) {
      int srcIdx = slots[i].wiring.inputSourceIndices[inp];
      if (sourceToArgIdx.count(srcIdx)) continue;

      NDArray* arr = nullptr;
      if (srcIdx < 0) {
        int extIdx = -(srcIdx + 1);
        if (extIdx < numExternalInputs && externalInputs) arr = externalInputs[extIdx];
      } else if (!internalOutputs.count(srcIdx)) {
        if (srcIdx < totalOutputSlots && outputSlots) arr = outputSlots[srcIdx];
      } else {
        continue;
      }
      if (!arr) continue;

      int argIdx = static_cast<int>(bufferArgs.size());
      sourceToArgIdx[srcIdx] = argIdx;
      bufferArgs.push_back({srcIdx, false, arr});
    }
  }

  int numInputArgs = static_cast<int>(bufferArgs.size());

  // Collect output buffer args
  auto externalOutputSet = computeExternallyVisibleOutputs(slots, startSlot, endSlot, totalSlots);
  for (int i = startSlot; i <= endSlot; i++) {
    for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
      int outIdx = slots[i].wiring.outputSlotIndices[o];
      if (!externalOutputSet.count(outIdx)) continue;
      if (sourceToArgIdx.count(outIdx)) continue;

      NDArray* arr = nullptr;
      if (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots) arr = outputSlots[outIdx];
      if (!arr) continue;

      int argIdx = static_cast<int>(bufferArgs.size());
      sourceToArgIdx[outIdx] = argIdx;
      bufferArgs.push_back({outIdx, true, arr});
    }
  }

  // Also register internal intermediate outputs that have consumer ops needing
  // their memref (for non-element-wise ops that use full-array emitters)
  for (int i = startSlot; i <= endSlot; i++) {
    for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
      int outIdx = slots[i].wiring.outputSlotIndices[o];
      if (sourceToArgIdx.count(outIdx)) continue;
      // Check if any non-trivial consumer needs this as a full memref
      NDArray* arr = nullptr;
      if (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots) arr = outputSlots[outIdx];
      if (!arr) continue;

      int argIdx = static_cast<int>(bufferArgs.size());
      sourceToArgIdx[outIdx] = argIdx;
      bufferArgs.push_back({outIdx, true, arr});
    }
  }

  if (bufferArgs.empty()) {
    DSP_DIAG(COMPILE, "CpuIRBuilder::buildModule: no buffer args for segment [%d-%d]",
              startSlot, endSlot);
    return mlir::OwningOpRef<mlir::ModuleOp>();
  }

  // ── Step 2: Create module and function ─────────────────────────────────
  auto module = mlir::ModuleOp::create(loc);
  builder.setInsertionPointToEnd(module.getBody());

  auto f32Type = mlir::Float32Type::get(context);
  auto memrefType = mlir::MemRefType::get({mlir::ShapedType::kDynamic}, f32Type);
  auto indexType = mlir::IndexType::get(context);

  llvm::SmallVector<mlir::Type, 16> argTypes;
  for (size_t i = 0; i < bufferArgs.size(); i++) {
    argTypes.push_back(memrefType);
  }
  argTypes.push_back(indexType);  // n_elements

  auto funcType = builder.getFunctionType(argTypes, {});
  auto func = builder.create<mlir::func::FuncOp>(loc, "fused_kernel", funcType);
  func.setVisibility(mlir::SymbolTable::Visibility::Public);

  auto* entryBlock = func.addEntryBlock();
  builder.setInsertionPointToEnd(entryBlock);

  // The trailing index argument (n_elements = length of the first bound input, see
  // MLIREngine CompiledKernel::execute) is kept for the ABI but not used for loop bounds:
  // the kernel is cached per shape key, so every loop bound is the compile-time length of
  // the arrays it actually walks (an element-wise batch walks its own output length, which
  // differs from the first input's length whenever a reduction precedes it).

  // ── Step 3: Emit ops sequentially ──────────────────────────────────────
  // Element-wise ops are batched into a single scf.for loop.
  // Non-element-wise ops break the element-wise batch and emit their own structures.

  // Accumulate element-wise ops to batch them
  std::vector<int> currentEwBatch;
  LongType currentEwBatchLength = -1;  // output length shared by every slot of the batch
  std::unordered_map<int, mlir::Value> slotOutputToValue;
  bool buildFailed = false;
  std::string buildFailure;

  // Length of a slot's first output array (admission guarantees it is bound), -1 if absent.
  auto slotOutputLength = [&](NativeSlot& s) -> LongType {
    if (s.wiring.numOutputs <= 0) return -1;
    const int outIdx = s.wiring.outputSlotIndices[0];
    if (outIdx < 0 || outIdx >= totalOutputSlots || !outputSlots || !outputSlots[outIdx]) return -1;
    return outputSlots[outIdx]->lengthOf();
  };

  // An element-wise result must reach its memref when anything outside its own batch reads it:
  // a later batch, a non-element-wise op of this segment, or a consumer after the segment.
  auto consumedOutsideBatch = [&](int outIdx, const std::vector<int>& batch) -> bool {
    if (externalOutputSet.count(outIdx) || !internalOutputs.count(outIdx)) return true;
    for (int j = startSlot; j <= endSlot; j++) {
      if (std::find(batch.begin(), batch.end(), j) != batch.end()) continue;
      for (int inp = 0; inp < slots[j].wiring.numInputs; inp++) {
        if (slots[j].wiring.inputSourceIndices[inp] == outIdx) return true;
      }
    }
    return false;
  };

  auto flushElementwiseBatch = [&]() {
    if (currentEwBatch.empty()) return;
    if (currentEwBatchLength <= 0) {
      buildFailed = true;
      buildFailure = "element-wise batch has no bound output array";
      currentEwBatch.clear();
      return;
    }

    auto zeroIdx = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
    auto oneIdx = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
    auto batchLen = builder.create<mlir::arith::ConstantIndexOp>(loc, static_cast<int64_t>(currentEwBatchLength));

    auto forOp = builder.create<mlir::scf::ForOp>(loc, zeroIdx, batchLen, oneIdx);
    builder.setInsertionPointToStart(forOp.getBody());
    auto iv = forOp.getInductionVar();

    // SSA value map: when an op's output feeds another op in the same batch,
    // use the SSA Value directly instead of storing+loading through the memref.
    // This is the CPU equivalent of Triton's SSA intermediate elimination —
    // data stays in registers between fused ops, no global memory round-trip.
    std::unordered_map<int, mlir::Value> ssaValues;

    for (int slotIdx : currentEwBatch) {
      auto& slot = slots[slotIdx];
      std::string lower = toLower(slot.ident.opName);

      // Gather input values — prefer SSA values from previous ops in this batch.
      // The declarable clipbyvalue with >= 3 inputs takes its bounds as inputs 1 and 2 and reads
      // element 0 of each (e_any<T>(0)), never element iv.
      const bool clipInputBounds = isDeclarableClipByValueSlot(slot) && slot.wiring.numInputs >= 3;
      std::vector<mlir::Value> inputValues;
      for (int inp = 0; inp < slot.wiring.numInputs; inp++) {
        int srcIdx = slot.wiring.inputSourceIndices[inp];
        // First: check if a previous op in this batch produced this value
        auto ssaIt = ssaValues.find(srcIdx);
        if (ssaIt != ssaValues.end()) {
          inputValues.push_back(ssaIt->second);
        } else {
          // Fall back to loading from memref
          auto argIt = sourceToArgIdx.find(srcIdx);
          if (argIt != sourceToArgIdx.end()) {
            auto memref = entryBlock->getArgument(argIt->second);
            mlir::Value index = iv;
            // A single-element operand broadcasts over the batch (admission allows only
            // same-length or single-element operands); clip bounds are always element 0.
            const bool singleElement = bufferArgs[argIt->second].array->lengthOf() == 1;
            if ((clipInputBounds && inp >= 1) || singleElement)
              index = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
            index = emitLogicalOffset(builder, loc, index, bufferArgs[argIt->second].array);
            auto loaded = builder.create<mlir::memref::LoadOp>(loc, memref, mlir::SmallVector<mlir::Value,1>{index});
            inputValues.push_back(loaded);
          } else {
            // Admission binds every operand, so an unbound one means the module cannot be trusted.
            buildFailed = true;
            buildFailure = "slot " + std::to_string(slotIdx) + " ('" + slot.ident.opName + "') input " +
                           std::to_string(inp) + " has no bound memref";
            inputValues.push_back(
                builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(f32Type, 0.0)));
          }
        }
      }

      // Emit the op. Admission fixed the arity of every slot reaching here; a slot with no exact
      // lowering leaves result null and fails the whole module.
      mlir::Value result;
      const TritonOpCategory category = cpuCategoryOf(slot);
      const bool declarableClip = isDeclarableClipByValueSlot(slot);
      const bool legacyClip = isLegacyClipByValueSlot(slot);

      switch (category) {
        case TritonOpCategory::BINARY_ELEMENTWISE:
          if (inputValues.size() == 2)
            result = emitBinaryElementwise(builder, loc, lower, inputValues[0], inputValues[1], f32Type);
          break;
        case TritonOpCategory::UNARY_ELEMENTWISE:
          if (inputValues.empty()) break;
          if (declarableClip || legacyClip) {
            // Exactly the native helper: x > hi ? hi : (x < lo ? lo : x) (NaN passes through, and
            // an inverted range resolves the same way as eager). Bounds: declarable clipbyvalue with
            // >= 3 inputs reads element 0 of inputs 1 and 2 (gathered above); otherwise -- the
            // declarable two-tArg form and legacy transform ClipByValue -- tArgs[0] / tArgs[1].
            mlir::Value lo, hi;
            if (declarableClip && slot.wiring.numInputs >= 3) {
              if (inputValues.size() >= 3) {
                lo = inputValues[1];
                hi = inputValues[2];
              }
            } else if (slot.args.numTArgs >= 2 && slot.args.tArgs != nullptr) {
              lo = builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(f32Type, slot.args.tArgs[0]));
              hi = builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(f32Type, slot.args.tArgs[1]));
            }
            if (lo && hi) {
              auto x = inputValues[0];
              auto belowLo = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, x, lo);
              auto lowered = builder.create<mlir::arith::SelectOp>(loc, belowLo, lo, x);
              auto aboveHi = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, x, hi);
              result = builder.create<mlir::arith::SelectOp>(loc, aboveHi, hi, lowered);
            }
          } else if (inputValues.size() == 1) {
            result = emitUnaryElementwise(builder, loc, lower, inputValues[0], f32Type, slot.args.tArgs, slot.args.numTArgs);
          }
          break;
        case TritonOpCategory::IDENTITY:
          // assign(x, y) writes y into x's shape (admission requires equal or single-element y);
          // identity / single-input assign pass the input through.
          if (lower == "assign" && inputValues.size() == 2) result = inputValues[1];
          else if (inputValues.size() == 1) result = inputValues[0];
          break;
        case TritonOpCategory::CAST:
          // Admission admits FLOAT32 in and out only, so the cast is the identity.
          if (inputValues.size() == 1) result = inputValues[0];
          break;
        default:
          break;
      }

      if (!result) {
        buildFailed = true;
        if (buildFailure.empty())
          buildFailure = "slot " + std::to_string(slotIdx) + " ('" + slot.ident.opName +
                         "') has no exact CPU MLIR lowering";
        // Placeholder only keeps the IR well-formed until the failed module is discarded.
        result = builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(f32Type, 0.0));
      }

      // Register in SSA value map for downstream ops in this batch
      if (slot.wiring.numOutputs > 0) {
        int outIdx = slot.wiring.outputSlotIndices[0];
        ssaValues[outIdx] = result;

        // Store to the memref only when something outside this batch reads it (a later batch, a
        // full-array op of this segment such as a reduction, or a post-segment consumer).
        // Intermediates consumed only inside the batch stay in SSA registers.
        if (consumedOutsideBatch(outIdx, currentEwBatch)) {
          if (sourceToArgIdx.count(outIdx)) {
            auto memref = entryBlock->getArgument(sourceToArgIdx[outIdx]);
            auto index = emitLogicalOffset(builder, loc, iv, bufferArgs[sourceToArgIdx[outIdx]].array);
            builder.create<mlir::memref::StoreOp>(loc, result, memref, mlir::SmallVector<mlir::Value,1>{index});
          } else {
            buildFailed = true;
            buildFailure = "slot " + std::to_string(slotIdx) + " ('" + slot.ident.opName +
                           "') output is read outside its batch but has no bound memref";
          }
        }
      }
    }

    builder.setInsertionPointAfter(forOp);
    currentEwBatch.clear();
    currentEwBatchLength = -1;
  };

  // Process each slot
  for (int i = 0; i < segSize; i++) {
    int absSlot = startSlot + i;
    auto& slot = slots[absSlot];

    // Slot-aware category (legacy stats var/std are reductions, legacy ClipByValue is unary).
    const TritonOpCategory category = cpuCategoryOf(slot);
    bool isEw = isCpuElementwiseCategory(category);

    if (isEw) {
      // One batch = one flat loop over a single output length; a length change (e.g. an
      // element-wise op on a reduction's output) starts a new batch.
      const LongType len = slotOutputLength(slot);
      if (!currentEwBatch.empty() && len != currentEwBatchLength) flushElementwiseBatch();
      if (currentEwBatch.empty()) currentEwBatchLength = len;
      currentEwBatch.push_back(absSlot);
      continue;
    }

    // Non-element-wise op: flush the current batch, then emit specialized code
    flushElementwiseBatch();

    // Resolve memref args for this op's inputs and outputs
    auto getMemref = [&](int srcIdx) -> mlir::Value {
      auto it = sourceToArgIdx.find(srcIdx);
      if (it != sourceToArgIdx.end()) return entryBlock->getArgument(it->second);
      return mlir::Value();
    };

    switch (category) {
      case TritonOpCategory::REDUCTION: {
        if (slot.wiring.numInputs > 0 && slot.wiring.numOutputs > 0) {
          int inSrc = slot.wiring.inputSourceIndices[0];
          int outIdx = slot.wiring.outputSlotIndices[0];
          auto inMem = getMemref(inSrc);
          auto outMem = getMemref(outIdx);
          std::vector<int> axes;
          std::string axisReason;
          NDArray* inArr = inMem ? bufferArgs[sourceToArgIdx[inSrc]].array : nullptr;
          if (!inMem || !outMem || !inArr) {
            buildFailed = true;
            buildFailure = "reduction slot " + std::to_string(absSlot) + " has no bound input/output memref";
          } else if (!resolveReductionAxes(slot, inArr->rankOf(), axes, axisReason)) {
            buildFailed = true;
            buildFailure = "reduction slot " + std::to_string(absSlot) + ": " + axisReason;
          } else if (!emitReductionOp(builder, loc, cpuReductionOpName(slot), inMem, outMem, inArr,
                                      bufferArgs[sourceToArgIdx[outIdx]].array, axes, resolveReductionBiasCorrected(slot), f32Type)) {
            buildFailed = true;
            buildFailure = "reduction slot " + std::to_string(absSlot) + " ('" + slot.ident.opName +
                           "') has no CPU MLIR lowering";
          }
        } else {
          buildFailed = true;
          buildFailure = "reduction slot " + std::to_string(absSlot) + " has no input or output";
        }
        break;
      }
      case TritonOpCategory::DATA_MOVEMENT: {
        // checkCpuSegmentAdmission declines every data-movement op except concat and tile, and has
        // validated the shapes (same rank; concat extents agree off the axis; tile extents divide).
        std::string lower = toLower(slot.ident.opName);
        const int outIdx = slot.wiring.numOutputs > 0 ? slot.wiring.outputSlotIndices[0] : -1;
        auto outMem = outIdx >= 0 ? getMemref(outIdx) : mlir::Value();
        NDArray* outArr = outMem ? bufferArgs[sourceToArgIdx[outIdx]].array : nullptr;
        if (lower == "concat") {
          std::vector<mlir::Value> inMemrefs;
          std::vector<NDArray*> inArrays;
          bool allBound = outArr != nullptr && slot.wiring.numInputs >= 1 && slot.args.numIArgs >= 1 &&
                          slot.args.iArgs != nullptr;
          for (int inp = 0; allBound && inp < slot.wiring.numInputs; inp++) {
            const int src = slot.wiring.inputSourceIndices[inp];
            auto mem = getMemref(src);
            if (!mem) {
              allBound = false;
              break;
            }
            inMemrefs.push_back(mem);
            inArrays.push_back(bufferArgs[sourceToArgIdx[src]].array);
          }
          if (allBound) {
            const int rank = outArr->rankOf();
            LongType axis = slot.args.iArgs[0];
            if (axis < 0) axis += rank;
            emitConcatOp(builder, loc, inMemrefs, outMem, inArrays, outArr, static_cast<int>(axis),
                         f32Type);
          } else {
            buildFailed = true;
            buildFailure = "concat slot " + std::to_string(absSlot) + " has an unbound operand or no axis";
          }
        } else if (lower == "tile") {
          auto inMem = slot.wiring.numInputs == 1 ? getMemref(slot.wiring.inputSourceIndices[0]) : mlir::Value();
          if (inMem && outArr) {
            NDArray* inArr = bufferArgs[sourceToArgIdx[slot.wiring.inputSourceIndices[0]]].array;
            emitTileOp(builder, loc, inMem, outMem, inArr, outArr, f32Type);
          } else {
            buildFailed = true;
            buildFailure = "tile slot " + std::to_string(absSlot) + " has an unbound operand";
          }
        } else {
          // Admission declines these; reaching here means the module cannot be trusted.
          buildFailed = true;
          buildFailure = "data-movement op '" + slot.ident.opName + "' has no CPU MLIR lowering";
        }
        break;
      }
      case TritonOpCategory::SHAPE_MANIPULATION: {
        // Admission resolved and validated the lowering (resolveCpuShapeLowering); it is resolved
        // again here from the bound arrays so the emitted loops match what admission checked.
        const int outIdx = slot.wiring.numOutputs > 0 ? slot.wiring.outputSlotIndices[0] : -1;
        auto outMem = outIdx >= 0 ? getMemref(outIdx) : mlir::Value();
        NDArray* outArr = outMem ? bufferArgs[sourceToArgIdx[outIdx]].array : nullptr;
        std::vector<mlir::Value> inMemrefs;
        std::vector<NDArray*> inArrays;
        bool allBound = outArr != nullptr && slot.wiring.numInputs >= 1;
        for (int inp = 0; allBound && inp < slot.wiring.numInputs; inp++) {
          const int src = slot.wiring.inputSourceIndices[inp];
          auto mem = getMemref(src);
          if (!mem) {
            allBound = false;
            break;
          }
          inMemrefs.push_back(mem);
          inArrays.push_back(bufferArgs[sourceToArgIdx[src]].array);
        }
        if (!allBound) {
          buildFailed = true;
          buildFailure = "shape slot " + std::to_string(absSlot) + " has an unbound operand";
          break;
        }
        CpuShapeLowering lowering;
        std::string shapeReason;
        if (!resolveCpuShapeLowering(slot, inArrays, outArr, lowering, shapeReason) ||
            !checkCpuShapeAliasing(slot, lowering, inArrays, outArr, shapeReason)) {
          buildFailed = true;
          buildFailure = "shape slot " + std::to_string(absSlot) + " ('" + slot.ident.opName + "'): " + shapeReason;
          break;
        }
        if (lowering.viewOnly) break;
        switch (lowering.kind) {
          case CpuShapeLoweringKind::FLAT_COPY:
            emitFlatCopy(builder, loc, inMemrefs[0], outMem, inArrays[0], outArr, outArr->lengthOf(), 0);
            break;
          case CpuShapeLoweringKind::PERMUTE:
            emitPermuteCopy(builder, loc, inMemrefs[0], outMem, inArrays[0], outArr, lowering.permutation);
            break;
          case CpuShapeLoweringKind::FLATTEN: {
            // flatten.cpp: input e starts at the sum of the preceding input lengths.
            LongType offset = 0;
            for (size_t e = 0; e < inArrays.size(); e++) {
              if (lowering.fortranOrderFlatten) {
                emitFortranOrderFlattenCopy(builder, loc, inMemrefs[e], outMem, inArrays[e], outArr, offset);
              } else {
                emitFlatCopy(builder, loc, inMemrefs[e], outMem, inArrays[e], outArr, inArrays[e]->lengthOf(), offset);
              }
              offset += inArrays[e]->lengthOf();
            }
            break;
          }
        }
        break;
      }
      default:
        // NORMALIZATION, MATMUL, CONVOLUTION, POOLING, CONSTANT_GENERATION, COMPARISON, LOGICAL,
        // TERNARY, FUSED_LLM, ATTENTION, ...: no CPU MLIR lowering reproduces those eager kernels
        // within the f32-only ABI, so admission declines them and a slot that reaches here fails the
        // module rather than computing something different.
        buildFailed = true;
        buildFailure = "slot " + std::to_string(absSlot) + " ('" + slot.ident.opName +
                       "'): op category has no exact CPU MLIR lowering";
        break;
    }
  }

  // Flush any remaining element-wise batch
  flushElementwiseBatch();

  if (buildFailed) {
    // Never hand back a module that silently computes something else; the segment runs natively.
    DSP_DIAG(COMPILE, "CpuIRBuilder::buildModule: segment [%d-%d] rejected: %s",
             startSlot, endSlot, buildFailure.c_str());
    module.erase();
    return mlir::OwningOpRef<mlir::ModuleOp>();
  }

  builder.create<mlir::func::ReturnOp>(loc);

  DSP_DIAG(COMPILE, "CpuIRBuilder::buildModule: built module for segment [%d-%d] with %d buffer args "
            "and %d fused ops",
            startSlot, endSlot, static_cast<int>(bufferArgs.size()), segSize);

  return module;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLIR
