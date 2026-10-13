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
// TritonIRBuilder — Main module builders:
//   buildModule, buildSectionedModule
//

#include <config.h>

#if HAVE_TRITON

#include <graph/gpu/TritonIRBuilder.h>
#include <graph/gpu/TritonIRBuilder_internal.h>
#include <graph/gpu/SectionTypeConfig.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/gpu/TritonMatmulContract.h>
#include <graph/DspDiagnostics.h>
#include <graph/LegacyOpTypeCodes.h>
#include <array/ArrayOptions.h>
#include <array/DataTypeUtils.h>
#include <helpers/logger.h>
#include <helpers/shape.h>
#include <math/templatemath.h>
#include <system/Environment.h>
#include <system/common.h>
#include <system/type_boilerplate.h>
#include <types/types.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

// MLIR core
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/MLIRContext.h>

// Triton MLIR dialect
#include <triton/Dialect/Triton/IR/Dialect.h>
#include <triton/Dialect/Triton/IR/Types.h>

// Standard MLIR dialects
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/ControlFlow/IR/ControlFlow.h>
#include <mlir/Dialect/Math/IR/Math.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/UB/IR/UBOps.h>

namespace sd {
namespace graph {

using namespace ir_builder_internal;

// Maximum number of direct function arguments before switching to indirect
// argument passing via a pointer array.
static constexpr int TRITON_DIRECT_ARG_LIMIT = 200;

// MLIR integer types are signless: the NDArray dtype, not i8/i16/i32/i64,
// determines extension and integer/float conversion semantics for an explicit cast.
static mlir::Value emitDtypeCast(mlir::OpBuilder& builder, mlir::Location loc,
                                mlir::Value value, mlir::Type targetElemType,
                                DataType sourceDtype, DataType targetDtype) {
  auto sourceElemType = getElementType(value);
  auto tensorType = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
  auto shapedType = [&](mlir::Type elementType) -> mlir::Type {
    if (tensorType)
      return mlir::RankedTensorType::get(tensorType.getShape(), elementType,
                                         tensorType.getEncoding());
    return elementType;
  };
  auto targetType = shapedType(targetElemType);
  if (sourceElemType.isIntOrIndex() && DataTypeUtils::isU(sourceDtype)) {
    if (auto targetFloat = mlir::dyn_cast<mlir::FloatType>(targetElemType)) {
      // Convert directly, avoiding a double-rounded uint64 -> double -> float.
      // float16/bfloat16 are built from an unsigned value through
      // static_cast<float> (types/float16.h, types/bfloat16.h): f32 first.
      if (targetFloat.getWidth() < 32) {
        auto asFloat = builder.create<mlir::arith::UIToFPOp>(loc, shapedType(builder.getF32Type()), value);
        return castTo(builder, loc, asFloat, targetElemType);
      }
      return builder.create<mlir::arith::UIToFPOp>(loc, targetType, value);
    }
    if (targetElemType.isIntOrIndex() &&
        targetElemType.getIntOrFloatBitWidth() > sourceElemType.getIntOrFloatBitWidth()) {
      return builder.create<mlir::arith::ExtUIOp>(loc, targetType, value);
    }
  }
  if (mlir::isa<mlir::FloatType>(sourceElemType) && targetElemType.isIntOrIndex() &&
      !targetElemType.isInteger(1)) {
    if (targetElemType.getIntOrFloatBitWidth() < 32) {
      // Match native CUDA byte/short conversion, signed and unsigned: truncate
      // toward zero to int, then retain the low bits. Direct fptosi/fptoui i8/i16
      // can saturate before narrowing (e.g. DOUBLE 65537 -> BYTE becomes -1, not 1).
      // This preserves native behavior for finite values representable as int;
      // out-of-range floating conversion is not a portable C++ guarantee.
      auto integer = builder.create<mlir::arith::FPToSIOp>(loc, shapedType(builder.getI32Type()), value);
      return builder.create<mlir::arith::TruncIOp>(loc, targetType, integer);
    }
    if (DataTypeUtils::isU(targetDtype))
      return builder.create<mlir::arith::FPToUIOp>(loc, targetType, value);
  }
  return castTo(builder, loc, value, targetElemType);
}

// The forward normalization emitters replay one native CUDA kernel each
// (activations.cu softMaxCuda, rms_norm.cu rmsNormKernel, layer_norm.cu
// layerNormKernel) over a contiguous trailing row. A slot the native op
// computes some other way has no bit-exact lowering. Returns why the slot is
// rejected, or an empty string when the emitters reproduce it.
static std::string normalizationRejection(const NativeSlot& slot, const std::string& normKey, int inputRank,
                                          DataType inputType, DataType gainType, DataType biasType) {
  auto trailingAxis = [&](LongType axis) { return (axis < 0 ? axis + inputRank : axis) == inputRank - 1; };
  if (normKey == "softmax" || normKey == "log_softmax") {
    if (slot.args.numIArgs > 0 && slot.args.iArgs && !trailingAxis(slot.args.iArgs[0]))
      return "normalizes dimension " + std::to_string(slot.args.iArgs[0]) + ", not the trailing one";
    return "";
  }
  if (normKey == "layer_norm") {
    // layer_norm.cpp takes the fused kernel only for exactly one trailing
    // axis with FLOAT32/DOUBLE/HALF input, gain and bias; everything else
    // runs the decomposed mean/variance broadcast path.
    if (slot.args.numIArgs != 1 || !slot.args.iArgs || !trailingAxis(slot.args.iArgs[0]))
      return "does not normalize exactly the trailing axis (native runs the decomposed path)";
    auto fusedType = [](DataType t) { return t == DataType::FLOAT32 || t == DataType::DOUBLE || t == DataType::HALF; };
    if (!fusedType(inputType) || !fusedType(gainType) || (biasType != DataType::UNKNOWN && !fusedType(biasType)))
      return "has an input, gain or bias type outside the fused kernel's FLOAT32/DOUBLE/HALF";
    return "";
  }
  if (normKey == "rms_norm" || normKey == "skip_rms_norm") {
    // rmsNormKernel accumulates in double when input or gamma is double and
    // adds epsilon at double precision; the emitter carries epsilon as float.
    const bool doubleAcc = inputType == DataType::DOUBLE || gainType == DataType::DOUBLE;
    if (doubleAcc && slot.args.numTArgs > 0 && slot.args.tArgs) {
      const double epsilon = slot.args.tArgs[0];
      if (static_cast<double>(static_cast<float>(epsilon)) != epsilon)
        return "accumulates in double with an epsilon that a float cannot carry exactly";
    }
    return "";
  }
  return "has no forward emitter that replays its native kernel";
}

// rms_norm.cu rmsNormKernel builds the pre-norm row in its accumulator type
// (AggregateType<promote_type3<T, G, Z>>: double when input or gamma is
// double, float otherwise): v = x + skip, then v += bias, and only then
// squares and normalizes v. Returns v; `hidden` receives T(v), the kernel's
// second output. The bias is consumed here and must not reach the emitter.
static mlir::Value emitSkipRmsResidual(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value input,
                                       mlir::Value skip, mlir::Value bias, mlir::Value gamma,
                                       mlir::Type storageType, mlir::Value& hidden) {
  if (!mlir::isa<mlir::FloatType>(storageType)) {
    THROW_EXCEPTION("TritonIRBuilder: skip_rms_norm input must be a float type (native selects SD_FLOAT_TYPES)");
  }
  const bool doubleAcc = storageType.isF64() || getElementType(input).isF64() ||
                         (gamma && getElementType(gamma).isF64());
  mlir::Type accType = doubleAcc ? builder.getF64Type() : builder.getF32Type();
  mlir::Value v = castTo(builder, loc, input, accType);
  if (skip) v = builder.create<mlir::arith::AddFOp>(loc, v, castTo(builder, loc, skip, accType));
  if (bias) v = builder.create<mlir::arith::AddFOp>(loc, v, castTo(builder, loc, bias, accType));
  hidden = castTo(builder, loc, v, storageType);
  return v;
}

// TRANSFORM_SAME op number of ops.h ClipByValue (loops/legacy_ops.h TRANSFORM_SAME_OPS).
static constexpr int kLegacyTransformSameClipByValue = 19;

// The declared custom op clipbyvalue (ops/declarable/headers/transforms.h), matched
// exactly on a declarable slot: its registered name or the one synonym it declares,
// DECLARE_SYN(ClipByValue, clipbyvalue) (generic/transforms/clip_by_value.cpp), which
// is the name the Java ClipByValue op sends. No case folding: a legacy slot named
// "ClipByValue" is the legacy transform, and the plan loader resolves it to the
// legacy wrapper, not to this op.
static bool isDeclarableClipByValueSlot(const NativeSlot& slot) {
  return slot.legacy.legacyOpType == LEGACY_NOT_SET &&
         (slot.ident.opName == "clipbyvalue" || slot.ident.opName == "ClipByValue");
}

// The legacy transform ops.h ClipByValue, identified by its op family and number
// (its slot name is whatever the frontend called it). Its bounds are extraParams
// (the slot's tArgs), never inputs, and it has its own contract (see
// emitClipByValueSlot).
static bool isLegacyClipByValueSlot(const NativeSlot& slot) {
  return slot.legacy.legacyOpType == LEGACY_TRANSFORM_SAME &&
         slot.legacy.legacyOpNum == kLegacyTransformSameClipByValue;
}

static bool isClipByValueSlot(const NativeSlot& slot) {
  return isDeclarableClipByValueSlot(slot) || isLegacyClipByValueSlot(slot);
}

// True when slot output srcIdx is written by a slot of [startSlot, endSlot]: its
// buffer does not hold the value until this kernel stores it.
static bool isSlotProducedInRange(const NativeSlot* slots, int startSlot, int endSlot, int srcIdx) {
  if (srcIdx < 0) return false;
  for (int s = startSlot; s <= endSlot; ++s) {
    for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
      if (slots[s].wiring.outputSlotIndices[o] == srcIdx) return true;
    }
  }
  return false;
}

// clip_by_value with the native contract (generic/transforms/clip_by_value.cpp and
// helpers/{cpu,cuda}/clip):
//   z = x > hi ? (T)hi : (x < lo ? (T)lo : x)      compared in double
// lo/hi are ELEMENT 0 of inputs 1 and 2 when the op has three or more inputs
// (left->e<T>(0) for floating T, left->e<double>(0) for integer T) whatever the
// bound shapes are, otherwise the two tArgs (which eager requires to satisfy lo < hi).
//
// rawLo/rawHi are scalars holding the bounds in loDtype/hiDtype. Floating T: the
// bound is narrowed to T and compared in the SSA compute type; rounding is monotonic,
// so this selects the same lanes and produces the same (T)bound as the native
// double comparison. Integer T: x and the double bounds are compared in f64 and the
// result is (T)bound, exactly as native. Select semantics, not maximumf/minimumf,
// keep the native results for NaN bounds and signed zeros. Returns a null value when
// the contract cannot be expressed; the caller must then fail the module build.
static mlir::Value emitNativeClipByValue(mlir::OpBuilder& builder, mlir::Location loc,
                                         mlir::Value x, DataType xDtype, mlir::Type xStorageType,
                                         mlir::Value rawLo, DataType loDtype,
                                         mlir::Value rawHi, DataType hiDtype) {
  auto xType = mlir::dyn_cast<mlir::RankedTensorType>(x.getType());
  if (!xType || !rawLo || !rawHi || !xStorageType) return {};
  const bool floatingT = DataTypeUtils::isR(xDtype);
  const bool integerT = DataTypeUtils::isZ(xDtype) && xDtype != DataType::BOOL;
  if (!floatingT && !integerT) return {};
  if (xStorageType.isInteger(1)) return {};
  auto elemType = xType.getElementType();
  if (elemType.isInteger(1)) return {};
  if (floatingT && !mlir::isa<mlir::FloatType>(elemType)) return {};

  // (T)bound in the SSA compute type, splat across x's tensor type. float16 and
  // bfloat16 are constructed from every non-float source through static_cast<float>
  // (types/float16.h, types/bfloat16.h), so a double/integer bound is rounded to
  // float first and then to the 16-bit type, never in one step.
  auto boundAsResult = [&](mlir::Value bound, DataType boundDtype) -> mlir::Value {
    if ((xDtype == DataType::HALF || xDtype == DataType::BFLOAT16) && boundDtype != DataType::FLOAT32 &&
        boundDtype != xDtype) {
      bound = emitDtypeCast(builder, loc, bound, builder.getF32Type(), boundDtype, DataType::FLOAT32);
      boundDtype = DataType::FLOAT32;
    }
    auto stored = emitDtypeCast(builder, loc, bound, xStorageType, boundDtype, xDtype);
    auto widened = emitDtypeCast(builder, loc, stored, elemType, xDtype, xDtype);
    return builder.create<mlir::triton::SplatOp>(loc, xType, widened);
  };

  mlir::Value loResult;
  mlir::Value hiResult;
  mlir::Value aboveHi;
  mlir::Value belowLo;
  if (floatingT) {
    loResult = boundAsResult(rawLo, loDtype);
    hiResult = boundAsResult(rawHi, hiDtype);
    aboveHi = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, x, hiResult);
    belowLo = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, x, loResult);
  } else {
    auto f64Type = builder.getF64Type();
    auto loDouble = emitDtypeCast(builder, loc, rawLo, f64Type, loDtype, DataType::DOUBLE);
    auto hiDouble = emitDtypeCast(builder, loc, rawHi, f64Type, hiDtype, DataType::DOUBLE);
    auto xDouble = emitDtypeCast(builder, loc, x, f64Type, xDtype, DataType::DOUBLE);
    auto loSplat = builder.create<mlir::triton::SplatOp>(loc, xDouble.getType(), loDouble);
    auto hiSplat = builder.create<mlir::triton::SplatOp>(loc, xDouble.getType(), hiDouble);
    aboveHi = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, xDouble, hiSplat);
    belowLo = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, xDouble, loSplat);
    loResult = boundAsResult(loDouble, DataType::DOUBLE);
    hiResult = boundAsResult(hiDouble, DataType::DOUBLE);
  }
  auto lowerClipped = builder.create<mlir::arith::SelectOp>(loc, belowLo, loResult, x);
  return builder.create<mlir::arith::SelectOp>(loc, aboveHi, hiResult, lowerClipped);
}

// Resolves both calling conventions of clip_by_value for slot si and emits it with
// emitNativeClipByValue. Tensor bounds are read as element 0 straight from their
// kernel buffers (a scalar tt.load), never from the per-lane broadcast preload,
// which would hand each lane its own bound element whenever a bound has more than
// one element. On failure returns null and sets reason.
static mlir::Value emitClipByValueSlot(
    mlir::OpBuilder& builder, mlir::Location loc, const NativeSlot* slots, int startSlot,
    int endSlot, int si, mlir::Value x, DataType xDtype, mlir::Type xStorageType,
    const std::function<mlir::Value(int)>& boundPointer,
    const std::function<DataType(int)>& dtypeOf,
    const std::function<LongType(int)>& lengthOf, std::string& reason) {
  const auto& slot = slots[si];
  if (xDtype == DataType::UNKNOWN || !xStorageType) {
    reason = "input dtype is unknown";
    return {};
  }
  mlir::Value rawBounds[2];
  DataType boundDtypes[2] = {DataType::UNKNOWN, DataType::UNKNOWN};
  if (isLegacyClipByValueSlot(slot)) {
    // Legacy transform ops.h ClipByValue (LegacyTransformSameOp): params =
    // ExtraArguments(tArgs).argumentsAsT(T), i.e. params[i] = static_cast<T>(tArg i),
    // and z = d1 > params[1] ? params[1] : (d1 < params[0] ? params[0] : d1) in T.
    // Only input 0 is read and there is no lo < hi requirement.
    if (slot.wiring.numInputs != 1) {
      reason = "the legacy ClipByValue transform reads exactly one input";
      return {};
    }
    if (slot.args.numTArgs < 2 || slot.args.tArgs == nullptr) {
      reason = "the legacy ClipByValue transform needs its bounds as two extraParams (tArgs)";
      return {};
    }
    auto f64Type = builder.getF64Type();
    for (int b = 0; b < 2; ++b) {
      double bound = slot.args.tArgs[b];
      if (DataTypeUtils::isZ(xDtype) && xDtype != DataType::BOOL) {
        // static_cast<T>(double) truncates toward zero (undefined out of range), and
        // the integer comparison in T is exact in f64 only up to 32-bit T.
        if (DataTypeUtils::sizeOf(xDtype) > 4) {
          reason = "the legacy ClipByValue transform on 64-bit integers compares in T, which the f64 "
                   "comparison does not reproduce";
          return {};
        }
        if (!std::isfinite(bound)) {
          reason = "a legacy ClipByValue bound is not finite (static_cast to an integer T is undefined)";
          return {};
        }
        bound = std::trunc(bound);
        const bool isUnsigned = DataTypeUtils::isU(xDtype);
        const double bits = 8.0 * static_cast<double>(DataTypeUtils::sizeOf(xDtype));
        const double minT = isUnsigned ? 0.0 : -std::ldexp(1.0, static_cast<int>(bits) - 1);
        const double maxT = isUnsigned ? std::ldexp(1.0, static_cast<int>(bits)) - 1.0
                                       : std::ldexp(1.0, static_cast<int>(bits) - 1) - 1.0;
        if (bound < minT || bound > maxT) {
          reason = "a legacy ClipByValue bound is out of range for T (static_cast is undefined)";
          return {};
        }
      } else if (!DataTypeUtils::isR(xDtype)) {
        reason = "the legacy ClipByValue transform has no lowering for this input dtype";
        return {};
      }
      // Floating T: emitNativeClipByValue rounds the double bound to T exactly as
      // static_cast<T>(double) does and compares in the exact widening of T.
      rawBounds[b] = builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(f64Type, bound));
      boundDtypes[b] = DataType::DOUBLE;
    }
  } else if (!isDeclarableClipByValueSlot(slot)) {
    reason = "slot is neither the clipbyvalue custom op nor the legacy ClipByValue transform";
    return {};
  } else if (slot.wiring.numInputs >= 3) {
    // Native uses the bound inputs whenever there are three of them, even if tArgs exist.
    for (int b = 0; b < 2; ++b) {
      const int src = slot.wiring.inputSourceIndices[1 + b];
      if (isSlotProducedInRange(slots, startSlot, endSlot, src)) {
        reason = "a bound is produced inside this kernel; element 0 is not readable before it is stored";
        return {};
      }
      if (lengthOf(src) < 1) {
        reason = "a bound has unknown or zero length";
        return {};
      }
      boundDtypes[b] = dtypeOf(src);
      if (boundDtypes[b] == DataType::UNKNOWN || boundDtypes[b] == DataType::BOOL ||
          !(DataTypeUtils::isR(boundDtypes[b]) || DataTypeUtils::isZ(boundDtypes[b]))) {
        reason = "a bound has an unsupported dtype";
        return {};
      }
      mlir::Value ptr = boundPointer(src);
      if (!ptr) {
        reason = "a bound has no kernel buffer argument";
        return {};
      }
      rawBounds[b] = builder.create<mlir::triton::LoadOp>(loc, /*ptr=*/ptr,
                                                          /*cache=*/mlir::triton::CacheModifier::NONE,
                                                          /*evict=*/mlir::triton::EvictionPolicy::NORMAL,
                                                          /*isVolatile=*/false);
    }
  } else {
    if (slot.args.numTArgs < 2 || slot.args.tArgs == nullptr) {
      reason = "needs two tArgs or three inputs";
      return {};
    }
    const double lo = slot.args.tArgs[0];
    const double hi = slot.args.tArgs[1];
    if (!(lo < hi)) {
      // Eager REQUIRE_TRUE(left < right) rejects this call.
      reason = "left bound is not less than right bound";
      return {};
    }
    auto f64Type = builder.getF64Type();
    rawBounds[0] = builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(f64Type, lo));
    rawBounds[1] = builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(f64Type, hi));
    boundDtypes[0] = DataType::DOUBLE;
    boundDtypes[1] = DataType::DOUBLE;
  }
  auto clipped = emitNativeClipByValue(builder, loc, x, xDtype, xStorageType, rawBounds[0],
                                       boundDtypes[0], rawBounds[1], boundDtypes[1]);
  if (!clipped) reason = "input dtype or compute type cannot express the native clip";
  return clipped;
}

// The register RoPE emitter gathers each element's partner from the current SSA
// tile. A tile is safe when it contains whole heads, or when head-aligned sub-tiles
// still contain every possible pair. Split-half RoPE needs the entire rotary prefix
// in the first sub-tile; NeoX adjacent pairs only require even tile boundaries.
static bool hasBlockLocalRoPEPairs(int blockSize, int headDim,
                                   int ropeType, int rotateDims) {
  if (blockSize <= 0 || headDim <= 0) return false;
  rotateDims = (rotateDims > 0 && rotateDims < headDim) ? rotateDims : headDim;
  if (blockSize % headDim == 0) return true;
  if (headDim % blockSize != 0) return false;
  if (ropeType == 1) return blockSize % 2 == 0;
  return rotateDims <= blockSize;
}

template <typename T>
static void selectDatatypeLimit(mlir::OpBuilder& builder, mlir::Type elemType, bool maximum,
                                mlir::TypedAttr& limit) {
  const T value = maximum ? DataTypeUtils::max<T>() : DataTypeUtils::min<T>();
  if constexpr (std::is_integral_v<T>) {
    auto intType = mlir::dyn_cast<mlir::IntegerType>(elemType);
    if (intType && intType.getWidth() == sizeof(T) * 8)
      limit = builder.getIntegerAttr(intType, llvm::APInt(intType.getWidth(), static_cast<uint64_t>(value),
                                                          std::is_signed_v<T>));
  } else if (auto floatType = mlir::dyn_cast<mlir::FloatType>(elemType)) {
    if constexpr (std::is_same_v<T, double>) {
      limit = builder.getFloatAttr(floatType, value);
    } else {
      limit = builder.getFloatAttr(floatType, static_cast<double>(static_cast<float>(value)));
    }
  }
}

// min_max_datatype writes one limit of the dtype in its iArg 0: the min when iArg 1
// is 0, otherwise the max. The splat is built in the output's own element type,
// since an f32 splat cannot hold most integer limits.
static mlir::Value emitDatatypeLimitSplat(mlir::OpBuilder& builder, mlir::Location loc,
                                          mlir::RankedTensorType tensorType, const NativeSlot& slot,
                                          DataType outDtype, int si) {
  const std::string where = "TritonIRBuilder: min_max_datatype at slot " + std::to_string(si);
  if (slot.args.numIArgs < 2 || !slot.args.iArgs) {
    THROW_EXCEPTION((where + " needs iArgs {dtype, min|max}").c_str());
  }
  const DataType limitType = DataTypeUtils::fromInt(static_cast<int>(slot.args.iArgs[0]));
  if (limitType != outDtype) {
    THROW_EXCEPTION((where + " limit dtype " + DataTypeUtils::asString(limitType) + " differs from output dtype " +
                     DataTypeUtils::asString(outDtype)).c_str());
  }
  mlir::TypedAttr limit;
  BUILD_SINGLE_SELECTOR(limitType, selectDatatypeLimit,
                        (builder, tensorType.getElementType(), slot.args.iArgs[1] != 0, limit), SD_COMMON_TYPES);
  if (!limit) {
    THROW_EXCEPTION((where + " limit of " + DataTypeUtils::asString(limitType) +
                     " has no constant in its element type").c_str());
  }
  auto scalar = builder.create<mlir::arith::ConstantOp>(loc, tensorType.getElementType(), limit);
  return builder.create<mlir::triton::SplatOp>(loc, tensorType, scalar);
}

// range's {start, delta}, chosen as the op chooses them: input tensors first, then
// iArgs, then tArgs. One value is the limit, two are {start, limit}, three are
// {start, limit, delta}; the length comes from the output shape. A start or delta
// held in a tensor is data this kernel does not load.
static std::pair<float, float> rangeStartAndDelta(const NativeSlot& slot, int si) {
  const std::string where = "TritonIRBuilder: range at slot " + std::to_string(si);
  if (slot.wiring.numInputs > 0) {
    if (slot.wiring.numInputs == 1) return {0.0f, 1.0f};
    THROW_EXCEPTION((where + " takes start and delta from input tensors. Cannot compile.").c_str());
  }
  const bool fromIArgs = slot.args.numIArgs > 0;
  const int count = fromIArgs ? slot.args.numIArgs : slot.args.numTArgs;
  if (count <= 0 || (fromIArgs ? slot.args.iArgs == nullptr : slot.args.tArgs == nullptr)) {
    THROW_EXCEPTION((where + " has no inputs or args. Cannot compile.").c_str());
  }
  auto arg = [&](int i) {
    return static_cast<float>(fromIArgs ? static_cast<double>(slot.args.iArgs[i]) : slot.args.tArgs[i]);
  };
  return {count >= 2 ? arg(0) : 0.0f, count >= 3 ? arg(2) : 1.0f};
}

// ── Thread-safe MLIR context factory ──────────────────────────────────────────
// MLIR's global DialectRegistry is NOT thread-safe for concurrent context
// creation + loadDialect calls from parallel compilation workers.
// Serialize all MLIRContext creation behind a single mutex.
static std::mutex& getMlirContextMutex() {
  static std::mutex mtx;
  return mtx;
}

static mlir::MLIRContext* createMlirContextWithDialects() {
  std::lock_guard<std::mutex> lock(getMlirContextMutex());
  // THREADING::DISABLED is required here.  When hundreds of sub-segments are
  // compiled in parallel each creates its own MLIRContext.  With the default
  // Threading::ENABLED, every context spawns its own thread pool and those
  // pools share MLIR's global verification state (the op-verifier hook tables
  // are stored in a context-global side table that is lazily populated under
  // Threading::ENABLED).  Concurrent lazy population across contexts races and
  // can leave a context's hook table in a half-initialised state.  The verifier
  // then walks the ModuleOp, cannot locate the SymbolTable trait verifier for
  // tt.func, and emits "'tt.func' op symbol's parent must have the SymbolTable
  // trait".  Threading::DISABLED makes each context single-threaded and self-
  // contained, eliminating the race.  The parallelism we need is at the
  // segment level (worker thread pool in compileSegment), not inside MLIR.
  auto* ctx = new mlir::MLIRContext(mlir::MLIRContext::Threading::DISABLED);
  // Load all dialects that Triton 3.6's TritonDialect depends on.
  // TritonDialect.td declares dependentDialects: arith, math, scf, cf, ub.
  // Explicit registration ensures the context is fully initialized before
  // mlir::verify() is called.
  ctx->loadDialect<mlir::triton::TritonDialect>();
  ctx->loadDialect<mlir::arith::ArithDialect>();
  ctx->loadDialect<mlir::cf::ControlFlowDialect>();
  ctx->loadDialect<mlir::math::MathDialect>();
  ctx->loadDialect<mlir::scf::SCFDialect>();
  ctx->loadDialect<mlir::ub::UBDialect>();
  return ctx;
}

// Emit the same per-output reduction order used by reduce_same.cu:
//   1. choose 32/64/128/256 logical lanes from the total output length,
//   2. accumulate each lane at k = lane, lane + blockWidth, ...,
//   3. fold non-power-of-two lanes, then execute the fixed binary tree.
//
// The order is part of DSP replay correctness. A sequential or compensated sum
// is numerically reasonable, but it is not bit-identical to the native CUDA
// kernel and can change downstream recurrent state across execution paths.
template <typename LoadValueFn>
static mlir::Value emitNativeOrderedReduction(
    mlir::OpBuilder& builder, mlir::Location loc,
    mlir::RankedTensorType f32TensorType,
    int outputLength, int reductionSize, float identityValue,
    bool isMax, bool isMin, bool isProd,
    LoadValueFn&& loadValue) {
  // Native reduce Max/Min update as sd_max(x, acc) = x > acc ? x : acc from a +-inf identity, so
  // a NaN element never replaces the accumulator and NaN never enters a partial: the result
  // ignores NaN. maxnumf/minnumf return the non-NaN operand; maximumf/minimumf would propagate it.
  auto combine = [&](mlir::Value lhs, mlir::Value rhs) -> mlir::Value {
    if (isMax)
      return builder.create<mlir::arith::MaxNumFOp>(loc, lhs, rhs).getResult();
    if (isMin)
      return builder.create<mlir::arith::MinNumFOp>(loc, lhs, rhs).getResult();
    if (isProd)
      return builder.create<mlir::arith::MulFOp>(loc, lhs, rhs).getResult();
    return builder.create<mlir::arith::AddFOp>(loc, lhs, rhs).getResult();
  };
  auto splatIdentity = [&]() -> mlir::Value {
    auto elemType = f32TensorType.getElementType();
    auto scalarAttr =
        builder.getFloatAttr(elemType, static_cast<double>(identityValue));
    auto scalar =
        builder.create<mlir::arith::ConstantOp>(loc, elemType, scalarAttr);
    return builder.create<mlir::triton::SplatOp>(
        loc, f32TensorType, scalar).getResult();
  };

  int blockWidth;
  if (outputLength <= 32)
    blockWidth = 32;
  else if (outputLength <= 64)
    blockWidth = 64;
  else if (outputLength <= 128)
    blockWidth = 128;
  else
    blockWidth = 256;

  int activeLanes = std::min(blockWidth, reductionSize);
  if (activeLanes <= 0)
    return splatIdentity();

  std::vector<mlir::Value> partials;
  partials.reserve(activeLanes);
  for (int lane = 0; lane < activeLanes; lane++) partials.push_back(splatIdentity());
  const int fullEnd = (reductionSize / blockWidth) * blockWidth;
  if (fullEnd > blockWidth) {
    // Carry the native logical lanes independently. Expanding every k in C++
    // produced ~48k IR ops for a 2048-wide mean; the loop keeps code size bounded
    // by blockWidth without reassociating any lane's floating-point operations.
    auto begin = builder.create<mlir::arith::ConstantIntOp>(loc, 0, 32);
    auto end = builder.create<mlir::arith::ConstantIntOp>(loc, fullEnd, 32);
    auto step = builder.create<mlir::arith::ConstantIntOp>(loc, blockWidth, 32);
    auto loop = builder.create<mlir::scf::ForOp>(loc, begin, end, step,
                                               mlir::ValueRange(partials));
    builder.setInsertionPointToStart(loop.getBody());
    std::vector<mlir::Value> updated;
    updated.reserve(activeLanes);
    for (int lane = 0; lane < activeLanes; lane++) {
      auto laneIndex = builder.create<mlir::arith::ConstantIntOp>(loc, lane, 32);
      auto k = builder.create<mlir::arith::AddIOp>(loc, loop.getInductionVar(), laneIndex);
      updated.push_back(combine(loop.getRegionIterArgs()[lane], loadValue(k.getResult())));
    }
    builder.create<mlir::scf::YieldOp>(loc, updated);
    builder.setInsertionPointAfter(loop);
    for (int lane = 0; lane < activeLanes; lane++) partials[lane] = loop.getResult(lane);
    for (int lane = 0; lane < reductionSize - fullEnd; lane++) {
      auto k = builder.create<mlir::arith::ConstantIntOp>(loc, fullEnd + lane, 32);
      partials[lane] = combine(partials[lane], loadValue(k.getResult()));
    }
    DSP_DIAG(COMPILE, "Ordered reduction loop: reductionSize=%d lanes=%d rounds=%d tail=%d",
             reductionSize, activeLanes, fullEnd / blockWidth, reductionSize - fullEnd);
  } else {
    for (int lane = 0; lane < activeLanes; lane++) {
      for (int k = lane; k < reductionSize; k += blockWidth) {
        auto index = builder.create<mlir::arith::ConstantIntOp>(loc, k, 32);
        partials[lane] = combine(partials[lane], loadValue(index.getResult()));
      }
    }
  }

  int floorPow2 = activeLanes;
  while (floorPow2 & (floorPow2 - 1))
    floorPow2 &= floorPow2 - 1;

  if (floorPow2 != activeLanes) {
    for (int lane = floorPow2; lane < activeLanes; lane++)
      partials[lane - floorPow2] =
          combine(partials[lane - floorPow2], partials[lane]);
  }

  for (int activeThreads = floorPow2 >> 1;
       activeThreads > 0; activeThreads >>= 1) {
    for (int lane = 0; lane < activeThreads; lane++) {
      if (lane + activeThreads < activeLanes)
        partials[lane] =
            combine(partials[lane], partials[lane + activeThreads]);
    }
  }

  return partials[0];
}

// ── Ordered-reduction op classification ─────────────────────────────────────
// Shared by the 1D and sectioned REDUCTION emission paths. Every op routed
// here previously fell through to a plain sum when its name was not one of
// mean/max/min/prod — silently corrupting norm1/norm2/norm_max, variance,
// stdev, logsumexp, argmax and argmin results whenever REDUCTION sections
// compiled. Callers must treat UNSUPPORTED as "invalidate the module" so the
// segment executes natively instead of summing.
enum class OrderedReductionKind {
  SUM,
  MEAN,
  MAX,
  MIN,
  PROD,
  NORM1,       // sum(|x|)
  NORM2,       // sqrt(sum(x^2))
  NORM_MAX,    // max(|x|)
  VARIANCE,    // sum((x - mean)^2) / (n - biasCorrected)
  STDEV,       // sqrt(variance)
  LOGSUMEXP,   // log(sum(exp(x - max))) + max
  ARGMAX,      // index of first maximum along the axis
  ARGMIN,      // index of first minimum along the axis
  UNSUPPORTED
};

struct OrderedReductionSpec {
  OrderedReductionKind kind = OrderedReductionKind::UNSUPPORTED;
  bool biasCorrected = false;  // variance/stdev: divide by n-1 instead of n
};

template <typename SlotT>
static OrderedReductionSpec classifyOrderedReduction(const SlotT& slot) {
  // Exact declared names (C++ op names / Java opName()); none of these has a
  // synonym in tritonOpAliasTable(), and no case folding is applied.
  const std::string& op = slot.ident.opName;

  OrderedReductionSpec spec;
  if (op == "reduce_sum")
    spec.kind = OrderedReductionKind::SUM;
  else if (op == "reduce_mean")
    spec.kind = OrderedReductionKind::MEAN;
  else if (op == "reduce_max")
    spec.kind = OrderedReductionKind::MAX;
  else if (op == "reduce_min")
    spec.kind = OrderedReductionKind::MIN;
  else if (op == "reduce_prod")
    spec.kind = OrderedReductionKind::PROD;
  else if (op == "reduce_norm1")
    spec.kind = OrderedReductionKind::NORM1;
  else if (op == "reduce_norm2")
    spec.kind = OrderedReductionKind::NORM2;
  else if (op == "reduce_norm_max" || op == "reduce_normmax")
    spec.kind = OrderedReductionKind::NORM_MAX;
  else if (op == "reduce_variance")
    spec.kind = OrderedReductionKind::VARIANCE;
  else if (op == "reduce_stdev")
    spec.kind = OrderedReductionKind::STDEV;
  else if (op == "reduce_logsumexp")
    spec.kind = OrderedReductionKind::LOGSUMEXP;
  else if (op == "argmax")
    spec.kind = OrderedReductionKind::ARGMAX;
  else if (op == "argmin")
    spec.kind = OrderedReductionKind::ARGMIN;

  if (spec.kind == OrderedReductionKind::VARIANCE ||
      spec.kind == OrderedReductionKind::STDEV) {
    // Identical to reduce_variance/reduce_stdev: when ANY bArg is present the
    // bArgs {keepDims, biasCorrected} decide (a lone keepDims bArg means
    // biasCorrected = false, even if tArgs carry a second value); only a graph
    // without bArgs reads the {keepDims, biasCorrected} pair from tArgs.
    if (slot.args.numBArgs > 0) {
      if (slot.args.numBArgs > 1 && slot.args.bArgs) spec.biasCorrected = slot.args.bArgs[1];
    } else if (slot.args.numTArgs > 1 && slot.args.tArgs) {
      spec.biasCorrected = static_cast<bool>(slot.args.tArgs[1]);
    }
  }
  return spec;
}

// Resolves a reduction's axes the way the native reduce ops do. When the op
// receives its axes as input 1 (block.width() > 1), helpers::adjustAxis REPLACES
// the iArgs with that tensor's values, each negative value shifted by the input
// rank. The kernel bakes its axes at build time, so `axesArrayOf` only yields a
// tensor whose values cannot change between executions (a graph constant or a
// frozen constant slot); anything else declines. An empty axes tensor means "no
// reduction" natively (output = input), which a reduction layout does not
// express, so it declines too. Out-of-range axes fail the native op and decline.
template <typename SlotT, typename AxesArrayFn>
static bool resolveReductionAxesInput(const SlotT& slot, int rank, AxesArrayFn&& axesArrayOf,
                                      std::vector<int>& axes, bool& fromInput, std::string& reason) {
  axes.clear();
  fromInput = false;
  if (slot.wiring.numInputs <= 1) return true;
  fromInput = true;
  NDArray* axesArr = axesArrayOf(slot, reason);
  if (axesArr == nullptr) {
    if (reason.empty()) reason = "axes input tensor is not resolvable at build time";
    return false;
  }
  const LongType count = axesArr->lengthOf();
  if (count <= 0) {
    reason = "empty axes input (native: output = input, no reduction)";
    return false;
  }
  for (LongType e = 0; e < count; e++) {
    LongType axis = axesArr->e<LongType>(e);
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) {
      reason = "axes input value " + std::to_string(axesArr->e<LongType>(e)) +
               " is out of range for rank " + std::to_string(rank);
      return false;
    }
    axes.push_back(static_cast<int>(axis));
  }
  return true;
}

// The build-time view of a reduction's axes tensor (input 1): only a graph
// constant (external source typed SOURCE_CONSTANT) or the output of a frozen
// constant slot holds values every later execution shares.
template <typename SlotT, typename ResolveArrFn>
static NDArray* resolveConstantAxesArray(const SlotT* slots, int totalSlots, const SlotT& slot,
                                         ResolveArrFn&& resolveArray, std::string& reason) {
  const int src = slot.wiring.inputSourceIndices[1];
  if (src < 0) {
    const bool constant = slot.wiring.inputSourceTypes != nullptr &&
                          slot.wiring.inputSourceTypes[1] == SOURCE_CONSTANT;
    if (!constant) {
      reason = "axes input is a placeholder/variable whose values can change between executions";
      return nullptr;
    }
  } else {
    bool frozen = false;
    for (int s = 0; s < totalSlots && !frozen; s++) {
      for (int o = 0; o < slots[s].wiring.numOutputs; o++) {
        if (slots[s].wiring.outputSlotIndices[o] == src) {
          frozen = slots[s].frozenConstantSlot();
          break;
        }
      }
    }
    if (!frozen) {
      reason = "axes input is computed by slot output " + std::to_string(src) +
               ", which is not a frozen constant";
      return nullptr;
    }
  }
  NDArray* arr = resolveArray(src);
  if (arr == nullptr) reason = "axes input array is not materialized at build time";
  return arr;
}

struct OrderedReductionLayout {
  std::vector<int> reductionAxes;
  std::vector<int> nonReductionAxes;
  std::vector<int> inputStrides;
  std::vector<int> outputShape;
  std::vector<int> outputStrides;
  std::vector<int> reductionShape;
  std::vector<int> reductionStrides;
  int reductionSize = 0;
  int outputLength = 0;
  bool valid = false;

  mlir::Value reductionOffset(mlir::OpBuilder& builder, mlir::Location loc,
                              mlir::Value k, mlir::RankedTensorType tensorType) const {
    mlir::Value offset = builder.create<mlir::arith::ConstantIntOp>(loc, 0, 32);
    for (size_t i = 0; i < reductionAxes.size(); i++) {
      auto stride = builder.create<mlir::arith::ConstantIntOp>(loc, reductionStrides[i], 32);
      auto size = builder.create<mlir::arith::ConstantIntOp>(loc, reductionShape[i], 32);
      auto inputStride = builder.create<mlir::arith::ConstantIntOp>(loc, inputStrides[reductionAxes[i]], 32);
      auto quotient = builder.create<mlir::arith::DivSIOp>(loc, k, stride);
      auto coord = builder.create<mlir::arith::RemSIOp>(loc, quotient, size);
      auto contribution = builder.create<mlir::arith::MulIOp>(loc, coord, inputStride);
      offset = builder.create<mlir::arith::AddIOp>(loc, offset, contribution);
    }
    return builder.create<mlir::triton::SplatOp>(loc, tensorType, offset).getResult();
  }
};

// `inputAxes`, when non-null, are the normalized axes resolved from the op's
// axes input tensor (resolveReductionAxesInput); they replace the iArgs exactly
// as helpers::adjustAxis does natively.
template <typename SlotT>
static OrderedReductionLayout buildOrderedReductionLayout(
    const std::vector<LongType>& inputShape, const SlotT& slot,
    const std::vector<int>* inputAxes = nullptr) {
  OrderedReductionLayout layout;
  const int rank = static_cast<int>(inputShape.size());
  if (rank <= 0) return layout;

  for (LongType dim : inputShape) {
    if (dim <= 0 || dim > std::numeric_limits<int>::max()) return layout;
  }

  std::vector<bool> reduced(rank, false);
  if (inputAxes != nullptr) {
    if (inputAxes->empty()) return layout;
    for (int axis : *inputAxes) {
      if (axis < 0 || axis >= rank) return layout;
      reduced[axis] = true;
    }
  } else if (slot.args.numIArgs > 0 && slot.args.iArgs != nullptr) {
    for (int i = 0; i < slot.args.numIArgs; i++) {
      int axis = static_cast<int>(slot.args.iArgs[i]);
      if (axis < 0) axis += rank;
      if (axis < 0 || axis >= rank) return layout;
      reduced[axis] = true;
    }
  } else {
    // Empty dimensions mean a full reduction in ND4J reduction ops.
    std::fill(reduced.begin(), reduced.end(), true);
  }

  layout.inputStrides.assign(rank, 1);
  LongType inputStride = 1;
  for (int d = rank - 1; d >= 0; d--) {
    if (inputStride > std::numeric_limits<int>::max()) {
      return OrderedReductionLayout{};
    }
    layout.inputStrides[d] = static_cast<int>(inputStride);
    inputStride *= inputShape[d];
  }

  for (int d = 0; d < rank; d++) {
    if (reduced[d]) {
      layout.reductionAxes.push_back(d);
      layout.reductionShape.push_back(static_cast<int>(inputShape[d]));
    } else {
      layout.nonReductionAxes.push_back(d);
      layout.outputShape.push_back(static_cast<int>(inputShape[d]));
    }
  }
  if (layout.reductionAxes.empty()) return OrderedReductionLayout{};
  if (layout.outputShape.empty()) layout.outputShape.push_back(1);

  layout.outputStrides.assign(layout.outputShape.size(), 1);
  LongType outputStride = 1;
  for (int d = static_cast<int>(layout.outputShape.size()) - 1; d >= 0; d--) {
    if (outputStride > std::numeric_limits<int>::max()) {
      return OrderedReductionLayout{};
    }
    layout.outputStrides[d] = static_cast<int>(outputStride);
    outputStride *= layout.outputShape[d];
  }
  layout.reductionStrides.assign(layout.reductionShape.size(), 1);
  LongType reductionStride = 1;
  for (int d = static_cast<int>(layout.reductionShape.size()) - 1; d >= 0; d--) {
    if (reductionStride > std::numeric_limits<int>::max()) {
      return OrderedReductionLayout{};
    }
    layout.reductionStrides[d] = static_cast<int>(reductionStride);
    reductionStride *= layout.reductionShape[d];
  }

  const LongType outputLength = outputStride;
  const LongType reductionSize = reductionStride;
  if (outputLength <= 0 || outputLength > std::numeric_limits<int>::max() ||
      reductionSize <= 0 || reductionSize > std::numeric_limits<int>::max()) {
    return OrderedReductionLayout{};
  }
  layout.outputLength = static_cast<int>(outputLength);
  layout.reductionSize = static_cast<int>(reductionSize);
  layout.valid = true;
  return layout;
}

// Value+index companion to emitNativeOrderedReduction for argmax/argmin.
// Uses the same lane decomposition and folding order; ties resolve to the
// smallest reduction index to match the native IndexMax/IndexMin functors.
template <typename LoadValueFn>
static mlir::Value emitNativeOrderedArgReduction(
    mlir::OpBuilder& builder, mlir::Location loc,
    mlir::RankedTensorType f32TensorType,
    mlir::RankedTensorType i32TensorType,
    int outputLength, int reductionSize, bool isArgMin,
    LoadValueFn&& loadValue) {
  auto splatValue = [&](float v) -> mlir::Value {
    auto elemType = f32TensorType.getElementType();
    auto scalarAttr = builder.getFloatAttr(elemType, static_cast<double>(v));
    auto scalar = builder.create<mlir::arith::ConstantOp>(loc, elemType, scalarAttr);
    return builder.create<mlir::triton::SplatOp>(loc, f32TensorType, scalar).getResult();
  };
  auto splatIndex = [&](int v) -> mlir::Value {
    auto scalar = builder.create<mlir::arith::ConstantIntOp>(loc, v, 32);
    return builder.create<mlir::triton::SplatOp>(loc, i32TensorType, scalar).getResult();
  };

  struct ValueIndexPair {
    mlir::Value value;
    mlir::Value index;
  };
  auto combine = [&](const ValueIndexPair& lhs, const ValueIndexPair& rhs) -> ValueIndexPair {
    auto better = builder.create<mlir::arith::CmpFOp>(
        loc, isArgMin ? mlir::arith::CmpFPredicate::OLT : mlir::arith::CmpFPredicate::OGT,
        rhs.value, lhs.value);
    auto equal = builder.create<mlir::arith::CmpFOp>(
        loc, mlir::arith::CmpFPredicate::OEQ, rhs.value, lhs.value);
    auto smallerIndex = builder.create<mlir::arith::CmpIOp>(
        loc, mlir::arith::CmpIPredicate::slt, rhs.index, lhs.index);
    auto tie = builder.create<mlir::arith::AndIOp>(loc, equal, smallerIndex);
    auto takeRhs = builder.create<mlir::arith::OrIOp>(loc, better, tie);
    ValueIndexPair out;
    out.value = builder.create<mlir::arith::SelectOp>(loc, takeRhs, rhs.value, lhs.value);
    out.index = builder.create<mlir::arith::SelectOp>(loc, takeRhs, rhs.index, lhs.index);
    return out;
  };

  int blockWidth;
  if (outputLength <= 32)
    blockWidth = 32;
  else if (outputLength <= 64)
    blockWidth = 64;
  else if (outputLength <= 128)
    blockWidth = 128;
  else
    blockWidth = 256;

  // Native IndexMax/IndexMin start from (-inf / +inf, index 0) (ops.h DECLARE_INDEX_REDUCE_OP). A
  // finite +-FLT_MAX identity would beat a real element equal to -FLT_MAX / +FLT_MAX on the
  // smaller-index tie rule and return index 0 where native returns that element's index.
  const float identityValue = isArgMin ? std::numeric_limits<float>::infinity()
                                       : -std::numeric_limits<float>::infinity();
  int activeLanes = std::min(blockWidth, reductionSize);
  if (activeLanes <= 0) return splatIndex(0);

  std::vector<ValueIndexPair> partials;
  partials.reserve(activeLanes);
  for (int lane = 0; lane < activeLanes; lane++) {
    ValueIndexPair partial{splatValue(identityValue), splatIndex(0)};
    for (int k = lane; k < reductionSize; k += blockWidth) {
      auto index = builder.create<mlir::arith::ConstantIntOp>(loc, k, 32);
      ValueIndexPair candidate{loadValue(index.getResult()), splatIndex(k)};
      partial = combine(partial, candidate);
    }
    partials.push_back(partial);
  }

  int floorPow2 = activeLanes;
  while (floorPow2 & (floorPow2 - 1)) floorPow2 &= floorPow2 - 1;

  if (floorPow2 != activeLanes) {
    for (int lane = floorPow2; lane < activeLanes; lane++)
      partials[lane - floorPow2] = combine(partials[lane - floorPow2], partials[lane]);
  }

  for (int activeThreads = floorPow2 >> 1; activeThreads > 0; activeThreads >>= 1) {
    for (int lane = 0; lane < activeThreads; lane++) {
      if (lane + activeThreads < activeLanes)
        partials[lane] = combine(partials[lane], partials[lane + activeThreads]);
    }
  }

  return partials[0].index;
}

// Emit the fully post-processed value for one REDUCTION-category op using the
// native-ordered tree. Returns a null Value for UNSUPPORTED kinds — callers
// must then invalidate the module so the segment falls back to native
// execution instead of silently emitting a plain sum.
template <typename LoadValueFn>
static mlir::Value emitOrderedReductionValue(
    mlir::OpBuilder& builder, mlir::Location loc,
    mlir::RankedTensorType f32TensorType,
    mlir::RankedTensorType i32TensorType,
    int outputLength, int reductionSize,
    const OrderedReductionSpec& spec,
    LoadValueFn&& loadValue) {
  // MAX/MIN identities are the TRUE identities (+-inf), as in native reduce Max/Min
  // (ops.h: -infOrMax / +infOrMax): a row of all -inf (max) or all +inf (min) must reduce to that
  // infinity, not to +-FLT_MAX.
  constexpr float kFloatInf = std::numeric_limits<float>::infinity();
  auto splatF32 = [&](float v) -> mlir::Value {
    auto elemType = f32TensorType.getElementType();
    auto scalarAttr = builder.getFloatAttr(elemType, static_cast<double>(v));
    auto scalar = builder.create<mlir::arith::ConstantOp>(loc, elemType, scalarAttr);
    return builder.create<mlir::triton::SplatOp>(loc, f32TensorType, scalar).getResult();
  };
  auto sumOf = [&](auto&& load) -> mlir::Value {
    return emitNativeOrderedReduction(builder, loc, f32TensorType, outputLength,
                                      reductionSize, 0.0f, false, false, false, load);
  };

  switch (spec.kind) {
    case OrderedReductionKind::SUM:
      return sumOf(loadValue);
    case OrderedReductionKind::MEAN: {
      mlir::Value acc = sumOf(loadValue);
      // arith.divf lowers to approximate div.full.f32 in Triton. Native mean
      // rounds its FP32 division, observable for non-power-of-two widths.
      if (reductionSize > 0)
        acc = builder.create<mlir::triton::PreciseDivFOp>(
            loc, acc, splatF32(static_cast<float>(reductionSize))).getResult();
      return acc;
    }
    case OrderedReductionKind::MAX:
      return emitNativeOrderedReduction(builder, loc, f32TensorType, outputLength,
                                        reductionSize, -kFloatInf, true, false, false,
                                        loadValue);
    case OrderedReductionKind::MIN:
      return emitNativeOrderedReduction(builder, loc, f32TensorType, outputLength,
                                        reductionSize, kFloatInf, false, true, false,
                                        loadValue);
    case OrderedReductionKind::PROD:
      return emitNativeOrderedReduction(builder, loc, f32TensorType, outputLength,
                                        reductionSize, 1.0f, false, false, true,
                                        loadValue);
    case OrderedReductionKind::NORM1: {
      auto absLoad = [&](mlir::Value k) -> mlir::Value {
        return builder.create<mlir::math::AbsFOp>(loc, loadValue(k)).getResult();
      };
      return sumOf(absLoad);
    }
    case OrderedReductionKind::NORM2: {
      auto squareLoad = [&](mlir::Value k) -> mlir::Value {
        auto x = loadValue(k);
        return builder.create<mlir::arith::MulFOp>(loc, x, x).getResult();
      };
      mlir::Value acc = sumOf(squareLoad);
      // math.sqrt lowers to approximate sqrt.approx.f32; native norm2 post-processes with sqrtf.
      return builder.create<mlir::triton::PreciseSqrtOp>(loc, acc).getResult();
    }
    case OrderedReductionKind::NORM_MAX: {
      auto absLoad = [&](mlir::Value k) -> mlir::Value {
        return builder.create<mlir::math::AbsFOp>(loc, loadValue(k)).getResult();
      };
      // |x| >= 0, so 0 is a safe identity for the max tree.
      return emitNativeOrderedReduction(builder, loc, f32TensorType, outputLength,
                                        reductionSize, 0.0f, true, false, false,
                                        absLoad);
    }
    case OrderedReductionKind::VARIANCE:
    case OrderedReductionKind::STDEV: {
      // Two-pass mean-centered deviations: numerically stabler than
      // E[x^2] - E[x]^2 and matches the native summary-stats semantics.
      // Rounded division and sqrt, as in the MEAN case: arith.divf and math.sqrt lower to
      // approximate PTX, while native summary stats divide and take sqrtf exactly.
      mlir::Value sum = sumOf(loadValue);
      mlir::Value mean = builder.create<mlir::triton::PreciseDivFOp>(
          loc, sum, splatF32(static_cast<float>(std::max(reductionSize, 1)))).getResult();
      auto deviationLoad = [&](mlir::Value k) -> mlir::Value {
        auto centered = builder.create<mlir::arith::SubFOp>(loc, loadValue(k), mean);
        return builder.create<mlir::arith::MulFOp>(loc, centered, centered).getResult();
      };
      mlir::Value devSum = sumOf(deviationLoad);
      const float divisor = spec.biasCorrected
                                ? static_cast<float>(reductionSize - 1)
                                : static_cast<float>(reductionSize);
      mlir::Value variance = builder.create<mlir::triton::PreciseDivFOp>(
          loc, devSum, splatF32(divisor)).getResult();
      if (spec.kind == OrderedReductionKind::STDEV)
        variance = builder.create<mlir::triton::PreciseSqrtOp>(loc, variance).getResult();
      return variance;
    }
    case OrderedReductionKind::LOGSUMEXP: {
      // Max-shifted for numerical stability: log(sum(exp(x - s))) + s, with s = m when m is
      // finite and s = 0 otherwise (TF semantics, mirrored by native reduce_logsumexp): an
      // infinite shift would give inf - inf = NaN, so an all -inf row reduces to -inf and a row
      // holding +inf reduces to +inf.
      mlir::Value maxVal = emitNativeOrderedReduction(
          builder, loc, f32TensorType, outputLength, reductionSize, -kFloatInf,
          true, false, false, loadValue);
      auto selfDelta = builder.create<mlir::arith::SubFOp>(loc, maxVal, maxVal);
      auto maxIsFinite = builder.create<mlir::arith::CmpFOp>(
          loc, mlir::arith::CmpFPredicate::ORD, selfDelta, selfDelta);
      mlir::Value shift = builder.create<mlir::arith::SelectOp>(
          loc, maxIsFinite, maxVal, splatF32(0.0f)).getResult();
      // Native reduce_logsumexp applies transform::Exp and transform::Log (sd_exp / sd_log:
      // clamped expf, epsilon-guarded logf), not the approximate math.exp / math.log lowering.
      auto shiftedExpLoad = [&](mlir::Value k) -> mlir::Value {
        auto shifted = builder.create<mlir::arith::SubFOp>(loc, loadValue(k), shift);
        return TritonIRBuilder::emitNativeCudaExp(builder, loc, shifted);
      };
      mlir::Value expSum = sumOf(shiftedExpLoad);
      auto logSum = TritonIRBuilder::emitNativeCudaLog(builder, loc, expSum);
      return builder.create<mlir::arith::AddFOp>(loc, logSum, shift).getResult();
    }
    case OrderedReductionKind::ARGMAX:
      return emitNativeOrderedArgReduction(builder, loc, f32TensorType, i32TensorType,
                                           outputLength, reductionSize, false, loadValue);
    case OrderedReductionKind::ARGMIN:
      return emitNativeOrderedArgReduction(builder, loc, f32TensorType, i32TensorType,
                                           outputLength, reductionSize, true, loadValue);
    case OrderedReductionKind::UNSUPPORTED:
      break;
  }
  return mlir::Value();
}

// ── View-producing op stride computation ────────────────────────────────────
// When a Triton section consumes the output of a view-producing op (permute,
// transpose, reshape_no_copy), the live NDArray is often null at compilation
// time (cleanup nulls outputSlots between calls), and cachedShapeInfoMap has
// C-contiguous strides (from shape calculation, not actual view layout).
//
// This helper computes the ACTUAL non-contiguous strides by inspecting the
// source op's type and parameters.  For example, permute([0,2,1]) on input
// strides [32,8,1] produces output strides [32,1,8].
//
// Returns empty vector if the op is not a view-producing op or strides can't
// be computed (caller should fall back to C-contiguous assumption).
//
// outputSlotIdx is a plan output-slot index (the value of an inputSourceIndices entry),
// not a step index: multi-output ops shift the two apart, so the producing step is
// resolved from the output wiring.
static std::vector<LongType> computeViewStridesFromOp(
    NativeSlot* slots, int outputSlotIdx, int totalSlots,
    NDArray** outputSlots, int totalOutputSlots,
    const std::unordered_map<int, const LongType*>& cachedShapeInfoMap) {

  const int slotIdx = dsp::findProducingStepForOutputSlot(slots, totalSlots, outputSlotIdx);
  if (slotIdx < 0) return {};
  const auto& opName = slots[slotIdx].ident.opName;

  // Only handle permute and transpose — these are the view ops that produce
  // non-contiguous strides.  reshape_no_copy changes shape but preserves
  // contiguity ordering, so C-contiguous strides from shape calc are correct.
  bool isPermute = (opName == "permute");
  bool isTranspose = (opName == "transpose");
  if (!isPermute && !isTranspose) return {};

  // Get the source op's input shape (the array being permuted/transposed)
  if (slots[slotIdx].wiring.numInputs < 1) return {};
  int inputSrcIdx = slots[slotIdx].wiring.inputSourceIndices[0];

  // Resolve the input shape
  std::vector<LongType> inputShape;
  if (inputSrcIdx >= 0 && inputSrcIdx < totalOutputSlots &&
      outputSlots && outputSlots[inputSrcIdx]) {
    auto& arr = *outputSlots[inputSrcIdx];
    for (int d = 0; d < arr.rankOf(); d++)
      inputShape.push_back(arr.sizeAt(d));
  } else if (inputSrcIdx >= 0) {
    auto cit = cachedShapeInfoMap.find(inputSrcIdx);
    if (cit != cachedShapeInfoMap.end() && cit->second) {
      LongType rank = shape::rank(cit->second);
      for (int d = 0; d < rank; d++)
        inputShape.push_back(shape::shapeOf(cit->second)[d]);
    }
  }
  if (inputShape.empty()) return {};

  int rank = static_cast<int>(inputShape.size());

  // Compute C-contiguous strides of the INPUT array
  std::vector<LongType> inputStrides(rank);
  inputStrides[rank - 1] = 1;
  for (int d = rank - 2; d >= 0; d--) {
    inputStrides[d] = inputStrides[d + 1] * inputShape[d + 1];
  }

  // Get the permutation order
  std::vector<int> perm;
  if (isPermute) {
    // permute: iArgs contains the permutation order
    for (int i = 0; i < slots[slotIdx].args.numIArgs && i < rank; i++) {
      perm.push_back(static_cast<int>(slots[slotIdx].args.iArgs[i]));
    }
  } else if (isTranspose) {
    // transpose with no iArgs = full reverse (equivalent to permute(N-1, N-2, ..., 0))
    if (slots[slotIdx].args.numIArgs == 0) {
      for (int d = rank - 1; d >= 0; d--) perm.push_back(d);
    } else {
      for (int i = 0; i < slots[slotIdx].args.numIArgs && i < rank; i++) {
        perm.push_back(static_cast<int>(slots[slotIdx].args.iArgs[i]));
      }
    }
  }

  if (static_cast<int>(perm.size()) != rank) return {};

  // Output strides = input strides permuted by the permutation order
  // output_stride[i] = input_stride[perm[i]]
  std::vector<LongType> outputStrides(rank);
  for (int d = 0; d < rank; d++) {
    if (perm[d] < 0 || perm[d] >= rank) return {};  // Invalid perm
    outputStrides[d] = inputStrides[perm[d]];
  }

  DSP_DIAG(COMPILE, "computeViewStridesFromOp: slot %d op='%s' inputShape=[%s] "
           "inputStrides=[%s] perm=[%s] outputStrides=[%s]",
           slotIdx, opName.c_str(),
           [&]() { std::string s; for (int d = 0; d < rank; d++) { if (d) s += ","; s += std::to_string(inputShape[d]); } return s; }().c_str(),
           [&]() { std::string s; for (int d = 0; d < rank; d++) { if (d) s += ","; s += std::to_string(inputStrides[d]); } return s; }().c_str(),
           [&]() { std::string s; for (int d = 0; d < rank; d++) { if (d) s += ","; s += std::to_string(perm[d]); } return s; }().c_str(),
           [&]() { std::string s; for (int d = 0; d < rank; d++) { if (d) s += ","; s += std::to_string(outputStrides[d]); } return s; }().c_str());

  return outputStrides;
}

// Frees a build's module and context when an exception unwinds out of the
// build. Returned results own both; compileToGpuBinary frees them.
struct ModuleUnwindGuard {
  TritonIRModule& result;
  int exceptions = std::uncaught_exceptions();
  ~ModuleUnwindGuard() {
    if (std::uncaught_exceptions() <= exceptions) return;
    if (auto* mod = static_cast<mlir::ModuleOp*>(result.mlirModule)) {
      mod->erase();
      delete mod;
    }
    delete static_cast<mlir::MLIRContext*>(result.mlirContext);
    result.mlirModule = nullptr;
    result.mlirContext = nullptr;
  }
};

// Host shape info of plan source srcIdx (< 0: external input -(srcIdx + 1)) at
// compile time: the live array when its shape info is valid, else the producer's
// cached output shape; nullptr when neither is known.
static const LongType* attentionSourceShapeInfo(const NativeSlot* slots, int totalSlots, int srcIdx,
                                                NDArray** outputSlots, int totalOutputSlots,
                                                NDArray** externalInputs, int numExternalInputs) {
  if (srcIdx < 0) {
    const int extIdx = -(srcIdx + 1);
    NDArray* arr = extIdx < numExternalInputs && externalInputs ? externalInputs[extIdx] : nullptr;
    return arr && arr->hasValidShapeInfo() ? arr->shapeInfo() : nullptr;
  }
  NDArray* arr = srcIdx < totalOutputSlots && outputSlots ? outputSlots[srcIdx] : nullptr;
  if (arr && arr->hasValidShapeInfo()) return arr->shapeInfo();
  for (int s = 0; s < totalSlots; s++) {
    const auto& cached = slots[s].shapeCache.cachedOutputShapes;
    for (int o = 0; o < slots[s].wiring.numOutputs && o < static_cast<int>(cached.size()); o++) {
      if (slots[s].wiring.outputSlotIndices[o] == srcIdx && cached[o]) return cached[o];
    }
  }
  return nullptr;
}

// Mirrors the input decoding of dot_product_attention_v2 and
// onnx_multi_head_attention. An op the emitters cannot reproduce exactly gets a
// reason: its range is rejected and the op runs natively.
AttentionContract TritonIRBuilder::describeAttentionContract(
    const NativeSlot* slots, int slotIdx, int totalSlots,
    NDArray** outputSlots, int totalOutputSlots,
    NDArray** externalInputs, int numExternalInputs,
    const int* requestedOutputSlotIndices, int numRequestedOutputs) {
  AttentionContract c;
  auto reject = [&c](std::string why) {
    c.reason = std::move(why);
    return c;
  };
  // Each source is resolved once; the checks below read it repeatedly.
  std::unordered_map<int, const LongType*> shapeInfos;
  auto shapeInfoOf = [&](int s) -> const LongType* {
    auto known = shapeInfos.find(s);
    if (known == shapeInfos.end()) {
      known = shapeInfos.emplace(s, attentionSourceShapeInfo(slots, totalSlots, s, outputSlots, totalOutputSlots,
                                                             externalInputs, numExternalInputs)).first;
    }
    return known->second;
  };
  auto resolveShape = [&](int s) -> std::vector<LongType> {
    const LongType* info = shapeInfoOf(s);
    if (!info) return {};
    const LongType* dims = shape::shapeOf(info);
    return std::vector<LongType>(dims, dims + shape::rank(info));
  };
  // 0 for an empty array, 1 for a scalar, -1 when the source cannot be resolved.
  auto resolveLength = [&](int s) -> LongType {
    const LongType* info = shapeInfoOf(s);
    if (!info) return -1;
    return shape::isEmptyConst(info) ? 0 : shape::length(info);
  };
  auto resolveDtype = [&](int s) -> DataType {
    const LongType* info = shapeInfoOf(s);
    return info ? ArrayOptions::dataType(info) : DataType::UNKNOWN;
  };
  // Dense C-order (size-1 dims may carry any stride), the layout the emitters index with.
  auto isDenseCOrder = [&](int s) -> bool {
    const LongType* info = shapeInfoOf(s);
    if (!info) return false;
    LongType expected = 1;
    for (int d = static_cast<int>(shape::rank(info)) - 1; d >= 0; d--) {
      const LongType dim = shape::shapeOf(info)[d];
      if (dim != 1 && shape::stride(info)[d] != expected) return false;
      expected *= dim;
    }
    return true;
  };

  const NativeSlot& slot = slots[slotIdx];
  const SlotArgs& args = slot.args;
  const int n = slot.wiring.numInputs;
  auto src = [&](int i) { return slot.wiring.inputSourceIndices[i]; };
  // Absent (i >= n) and empty inputs both have length 0.
  auto lenOf = [&](int i) -> LongType { return i < n ? resolveLength(src(i)) : 0; };
  auto dimsOf = [&](int i) { return i < n ? resolveShape(src(i)) : std::vector<LongType>(); };
  auto rankOf = [&](int i) { return static_cast<int>(dimsOf(i).size()); };
  auto isFloat = [](DataType t) { return t == FLOAT32 || t == HALF || t == BFLOAT16; };
  auto addressable = [&](int s) {
    return resolveLength(s) <= std::numeric_limits<int>::max() && isDenseCOrder(s);
  };
  auto dimsStr = [](const std::vector<LongType>& d) {
    std::string s = "[";
    for (size_t i = 0; i < d.size(); i++) s += (i ? "," : "") + std::to_string(d[i]);
    return s + "]";
  };

  // Exactly two forward ops have an emitter contract. Every other attention op
  // (v1, the multi-head and flash/GQA variants, and all *_bp backward ops, whose
  // native inputs match no (dO, Q, K, V, O, L) BHSD backward emitter) is rejected.
  const std::string opKey = tritonOpKey(slot);
  const bool dpa = opKey == "dot_product_attention_v2";
  const bool onnx = opKey == "onnx_multi_head_attention";
  if (!dpa && !onnx) return reject("no emitter contract for this attention op");
  if (n < 3 || slot.wiring.numOutputs < 1) return reject("needs Q, K, V and an output");
  for (int i = 0; i < n; i++) {
    if (lenOf(i) < 0) return reject("input " + std::to_string(i) + " has no shape");
  }

  // DPA v2 inputs are (Q, V, K, ...); ONNX MHA inputs are (Q, K, V, ...).
  const int kIn = dpa ? 2 : 1;
  const int vIn = dpa ? 1 : 2;
  c.qSrc = src(0);
  c.kSrc = src(kIn);
  c.vSrc = src(vIn);
  c.outSlot = slot.wiring.outputSlotIndices[0];
  if (lenOf(0) == 0 || lenOf(kIn) == 0 || lenOf(vIn) == 0) return reject("Q, K or V is empty");
  const DataType qType = resolveDtype(c.qSrc);
  if (!isFloat(qType)) return reject("Q dtype " + DataTypeUtils::asString(qType) + " is not a float type");
  const auto qDims = dimsOf(0);
  auto kDims = dimsOf(kIn);
  auto vDims = dimsOf(vIn);
  LongType batch = 0, qHeads = 1, kvHeads = 1, seqQ = 0, seqK = 0, headDim = 0;
  LongType pastSeq = 0, curSeq = 0;
  double scale = 0.0;
  std::vector<int> operands = {c.kSrc, c.vSrc};  // share Q's dtype

  // Bias [.., seqQ, cols]. Rank 4 is [batch, 1 or qHeads, seqQ, C]; lower ranks
  // carry no batch or head index, which the emitters support only for batch 1.
  // allowWider: native slices a wider bias to its first cols columns, and the
  // emitters read those columns with the bias's own row pitch.
  auto takeBias = [&](int i, LongType cols, bool allowWider) -> std::string {
    const auto b = dimsOf(i);
    const int r = static_cast<int>(b.size());
    const std::string what = "bias input " + std::to_string(i) + " " + dimsStr(b);
    if (r < 2 || r > 4) return what + " is not rank 2-4";
    if (!isFloat(resolveDtype(src(i)))) return what + " is not a float type";
    if (b[r - 2] != seqQ || (allowWider ? b[r - 1] < cols : b[r - 1] != cols)) {
      return what + " does not match [.., " + std::to_string(seqQ) + ", " + std::to_string(cols) + "]";
    }
    const bool indexable = r == 4 ? b[0] == batch && (b[1] == 1 || b[1] == qHeads)
                                  : batch == 1 && (r == 2 || b[0] == 1);
    if (!indexable) return what + " cannot be indexed for batch " + std::to_string(batch);
    if (!addressable(src(i))) return what + " is not dense C-order within int32 offsets";
    c.hasBias = true;
    c.biasSrc = src(i);
    c.biasShape = b;
    return {};
  };

  if (dpa) {
    if (n > 11) return reject("more than 11 inputs");
    if (args.numTArgs > 1 && args.tArgs && args.tArgs[1] != 0.0) return reject("dropout");
    // Native ignores empty and rank-0 masks.
    if ((lenOf(3) > 0 && rankOf(3) > 0) || (lenOf(4) > 0 && rankOf(4) > 0)) {
      return reject("query/value mask");
    }
    if (lenOf(9) > 0 || lenOf(10) > 0) return reject("INT8 KV scale caches");
    if (lenOf(5) > 0 && rankOf(5) >= 2 && resolveDtype(src(5)) == INT8) return reject("INT8 KV cache");
    c.causal = args.numBArgs > 0 && args.bArgs && args.bArgs[0];
    scale = args.numTArgs > 0 && args.tArgs ? args.tArgs[0] : 1.0;

    if (qDims.size() == 3) {
      // [B, S, D]: one head.
      if (kDims.size() != 3 || kDims != vDims) return reject("rank-3 Q needs rank-3 K and V of one shape");
      batch = qDims[0];
      seqQ = qDims[1];
      headDim = qDims[2];
      if (kDims[0] != batch || kDims[2] != headDim) {
        return reject("K/V " + dimsStr(kDims) + " do not match Q " + dimsStr(qDims));
      }
    } else if (qDims.size() == 4) {
      // BSHD [B, S, H, D]; native promotes a rank-3 K/V [B, S, kvH * D].
      batch = qDims[0];
      seqQ = qDims[1];
      qHeads = qDims[2];
      headDim = qDims[3];
      for (auto* d : {&kDims, &vDims}) {
        if (d->size() == 3 && (*d)[2] % headDim == 0) {
          *d = {(*d)[0], (*d)[1], (*d)[2] / headDim, headDim};
        }
      }
      if (kDims.size() != 4 || kDims != vDims) return reject("K and V are not [B, S, kvH, D] of one shape");
      kvHeads = kDims[2];
      if (kDims[0] != batch || kDims[3] != headDim || kvHeads <= 0 || qHeads % kvHeads != 0) {
        return reject("K/V " + dimsStr(kDims) + " do not match Q " + dimsStr(qDims));
      }
    } else {
      return reject("Q rank " + std::to_string(qDims.size()) + " (the emitters take rank 3 or 4)");
    }
    seqK = kDims[1];

    // Inputs 5 and 6 are the key and value caches when both are present. With
    // a cache position (input 7) the op writes the current K/V into them and
    // attends over them; without one native ignores them.
    const bool caches = lenOf(5) > 0 && rankOf(5) >= 2 && lenOf(6) > 0 && rankOf(6) >= 2;
    if (caches && lenOf(7) > 0) {
      const auto kc = dimsOf(5);
      const auto vc = dimsOf(6);
      if (qDims.size() != 4) return reject("KV-cache attention with rank-3 Q");
      if (kc.size() != 4 || kc != vc || kc[0] != batch || kc[2] != kvHeads || kc[3] != headDim) {
        return reject("KV caches " + dimsStr(kc) + " / " + dimsStr(vc) + " are not [B, C, kvH, D]");
      }
      if (lenOf(7) != 1 || resolveDtype(src(7)) != INT64) return reject("cache position is not one INT64");
      if (seqK != seqQ) return reject("current K/V window differs from the query rows");
      // The GGUF emitter attends keys [0, P + seqQ) for every query row. Native
      // masks causally per row, which is the same key range when seqQ == 1, and
      // otherwise scans all C cache rows and leaves rows past P + seqQ to the
      // bias, which must mask them.
      if (c.causal && seqQ != 1) {
        return reject("causal KV-cache attention over " + std::to_string(seqQ) + " query rows");
      }
      if (!c.causal && lenOf(8) <= 0) return reject("non-causal KV-cache attention without a bias");
      c.gguf = true;
      c.keyCacheSrc = src(5);
      c.valueCacheSrc = src(6);
      c.cachePosSrc = src(7);
      seqK = kc[1];
      operands.push_back(c.keyCacheSrc);
      operands.push_back(c.valueCacheSrc);
      if (lenOf(8) > 0) {
        const std::string why = takeBias(8, seqK, false);
        if (!why.empty()) return reject(why);
      }
    } else {
      // Input 5 is a bias when input 6 is absent and it is [.., tq, tv].
      if (!(lenOf(6) > 0 && rankOf(6) >= 2) && lenOf(5) > 0 && rankOf(5) >= 2) {
        const auto b = dimsOf(5);
        const LongType rows = b[b.size() - 2], cols = b.back();
        if (rows == seqQ && cols == seqK) {
          const std::string why = takeBias(5, seqK, false);
          if (!why.empty()) return reject(why);
        } else if (rows == seqK && cols == seqQ) {
          return reject("bias input 5 is [.., tv, tq], which native applies untransposed");
        }
      }
      // Otherwise input 8, sliced to the key count when wider. Native ignores a
      // narrower one.
      if (!c.hasBias && lenOf(8) > 0 && rankOf(8) >= 2 && dimsOf(8).back() >= seqK) {
        const std::string why = takeBias(8, seqK, true);
        if (!why.empty()) return reject(why);
      }
    }
  } else {
    if (n > 7) return reject("more than 7 inputs");
    if (lenOf(6) > 0) return reject("in-place KV cache (cache position input 6)");
    if (args.numIArgs < 2 || !args.iArgs || args.iArgs[0] <= 0) return reject("head count or causal arg missing");
    if (qDims.size() != 3 || kDims.size() != 3 || kDims != vDims || kDims[0] != qDims[0]) {
      return reject("Q " + dimsStr(qDims) + " / K " + dimsStr(kDims) + " / V " + dimsStr(vDims) +
                    " are not rank 3 with K and V of one shape");
    }
    batch = qDims[0];
    seqQ = qDims[1];
    qHeads = args.iArgs[0];
    headDim = qDims[2] / qHeads;
    if (qDims[2] % qHeads != 0 || kDims[2] % headDim != 0) return reject("hidden sizes do not split into heads");
    kvHeads = kDims[2] / headDim;
    if (qHeads % kvHeads != 0) {
      return reject(std::to_string(qHeads) + " query heads do not group over " + std::to_string(kvHeads) +
                    " KV heads");
    }
    c.causal = args.iArgs[1] != 0;
    scale = args.numTArgs > 0 && args.tArgs ? args.tArgs[0] : 0.0;
    curSeq = kDims[1];
    // Past K/V [B, kvH, pastSeq, D] (BHSD) precede the current keys. Native
    // ignores empty, rank-0 and single-element placeholders.
    const bool pastK = lenOf(4) > 1 && rankOf(4) > 0;
    const bool pastV = lenOf(5) > 1 && rankOf(5) > 0;
    if (pastK != pastV) return reject("only one of past K/V is set");
    if (pastK) {
      const auto pk = dimsOf(4);
      const auto pv = dimsOf(5);
      if (pk.size() != 4 || pk != pv || pk[0] != batch || pk[1] != kvHeads || pk[3] != headDim) {
        return reject("past K/V " + dimsStr(pk) + " / " + dimsStr(pv) + " are not [B, kvH, S, D]");
      }
      c.dualBuffer = true;
      c.kIsBSHD = false;
      c.pastKSrc = src(4);
      c.pastVSrc = src(5);
      pastSeq = pk[2];
      operands.push_back(c.pastKSrc);
      operands.push_back(c.pastVSrc);
    }
    seqK = pastSeq + curSeq;
    if (lenOf(3) > 1 && rankOf(3) > 0) {
      const std::string why = takeBias(3, seqK, false);
      if (!why.empty()) return reject(why);
    }
  }

  // The emitters tile with int dimensions and index with int32 offsets.
  for (LongType d : {batch, qHeads, kvHeads, seqQ, seqK, headDim, pastSeq, curSeq}) {
    if (d < 0 || d > std::numeric_limits<int>::max()) return reject("a dimension exceeds int");
  }
  if (c.outSlot < 0) return reject("output 0 is not materialized");
  const auto outDims = resolveShape(c.outSlot);
  const DataType outType = resolveDtype(c.outSlot);
  if (outDims != qDims || outType != qType) {
    return reject("output " + dimsStr(outDims) + " " + DataTypeUtils::asString(outType) + " differs from Q " +
                  dimsStr(qDims) + " " + DataTypeUtils::asString(qType));
  }
  for (int s : operands) {
    if (resolveDtype(s) != qType) {
      return reject("K/V/cache dtype " + DataTypeUtils::asString(resolveDtype(s)) + " differs from Q");
    }
  }
  operands.push_back(c.qSrc);
  operands.push_back(c.outSlot);
  for (int s : operands) {
    if (!addressable(s)) return reject("buffer " + std::to_string(s) + " is not dense C-order within int32 offsets");
  }
  // The emitters write output 0 only, so present K/V (ONNX) and scores/logits
  // (DPA) must not be read.
  for (int o = 1; o < slot.wiring.numOutputs; o++) {
    const int aux = slot.wiring.outputSlotIndices[o];
    if (aux < 0) continue;
    bool read = false;
    for (int r = 0; r < numRequestedOutputs && requestedOutputSlotIndices && !read; r++) {
      read = requestedOutputSlotIndices[r] == aux;
    }
    for (int p = 0; p < totalSlots && !read; p++) {
      for (int i = 0; i < slots[p].wiring.numInputs && !read; i++) {
        read = slots[p].wiring.inputSourceIndices[i] == aux;
      }
    }
    if (read) return reject("output " + std::to_string(o) + " is read; the emitters write only output 0");
  }

  c.batch = static_cast<int>(batch);
  c.qHeads = static_cast<int>(qHeads);
  c.kvHeads = static_cast<int>(kvHeads);
  c.seqQ = static_cast<int>(seqQ);
  c.seqK = static_cast<int>(seqK);
  c.headDim = static_cast<int>(headDim);
  c.pastSeq = static_cast<int>(pastSeq);
  c.curSeq = static_cast<int>(curSeq);
  c.cacheMaxSeq = c.gguf ? c.seqK : 0;
  c.scale = static_cast<float>(scale > 0.0 ? scale : 1.0 / std::sqrt(static_cast<double>(headDim)));
  return c;
}

TritonIRModule TritonIRBuilder::buildModule(NativeSlot* slots, int startSlot, int endSlot,
                                            int totalSlots,
                                            NDArray** externalInputs, int numExternalInputs,
                                            NDArray** outputSlots, int totalOutputSlots,
                                            int* requestedOutputSlotIndices,
                                            int numRequestedOutputs) {
  TritonIRModule result;
  if (!triton_matmul::supports(slots, startSlot, endSlot, outputSlots, totalOutputSlots,
                              externalInputs, numExternalInputs)) return result;
  int segSize = endSlot - startSlot + 1;

  // Pre-compilation feasibility check — bail before MLIR allocation if infeasible
  auto analysis = analyzeSegment(slots, startSlot, endSlot, totalSlots,
                                  externalInputs, numExternalInputs,
                                  outputSlots, totalOutputSlots,
                                  requestedOutputSlotIndices, numRequestedOutputs);
  if (!analysis.canCompile) {
    DSP_DIAG(COMPILE, "TritonIRBuilder::buildModule: segment [%d-%d] failed pre-check: %s",
              startSlot, endSlot, analysis.failureReason.c_str());
    return result;  // result.valid = false
  }

  // Pure pointwise kernels share the domain-aware lowering used by pointwise
  // sections. One section is still one fused kernel; no intermediate launches
  // or materializations are added. The old section-wide preload cannot express
  // a shared source consumed under two distinct broadcast coordinate mappings.
  bool purePointwise = true;
  for (int si = startSlot; si <= endSlot && purePointwise; ++si) {
    const auto& slot = slots[si];
    auto cat = getOpCategory(slot.ident.opName);
    purePointwise = slot.wiring.numOutputs == 1 &&
        (cat == TritonOpCategory::BINARY_ELEMENTWISE || cat == TritonOpCategory::UNARY_ELEMENTWISE ||
         cat == TritonOpCategory::COMPARISON || cat == TritonOpCategory::LOGICAL ||
         cat == TritonOpCategory::TERNARY || cat == TritonOpCategory::CAST);
    if (slot.wiring.numOutputs == 1 && cat == TritonOpCategory::IDENTITY) {
      const std::string opKey = tritonOpKey(slot);
      purePointwise = opKey != "assign" && (slot.wiring.numInputs == 1 ||
          opKey == "broadcast_to");
    }
  }
  if (purePointwise) {
    return buildSectionedModule(slots, startSlot, endSlot, totalSlots,
        externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
        requestedOutputSlotIndices, numRequestedOutputs);
  }

  auto pattern = analysis.pattern;

  // Mixed segments with non-element-wise ops → sectioned cooperative kernel.
  // Matmul ranges, MATMUL_EPILOGUE included, lower here: the matmul section's
  // K-loop projects transposes, batch, strides and alpha/beta, and every epilogue
  // op stores its own output.
  // This handles mega-segments (WHOLE_GRAPH) and segments containing matmul,
  // attention, data movement, convolution, constant generation, or shape
  // manipulation ops that need their own grid mapping and cannot be fused
  // into the 1D element-wise skeleton.
  // ALL shape manipulation ops (permute, transpose, reshape, squeeze,
  // expand_dims, flatten) are treated as non-elementwise because they cause
  // zero-output bugs when SSA-forwarded in the 1D skeleton due to buffer
  // pointer resolution issues with ND4J view-based DataBuffers.
  {
    bool hasNonElementwiseOps = false;
    for (int i = startSlot; i <= endSlot; i++) {
      auto cat = getOpCategory(slots[i].ident.opName);
      if (cat == TritonOpCategory::MATMUL || cat == TritonOpCategory::FUSED_ATTENTION ||
          cat == TritonOpCategory::DATA_MOVEMENT || cat == TritonOpCategory::CONVOLUTION ||
          cat == TritonOpCategory::SHAPE_MANIPULATION) {
        hasNonElementwiseOps = true;
        break;
      }
    }
    if (hasNonElementwiseOps) {
      sd_debug("TritonIRBuilder::buildModule: segment [%d-%d] (%d ops) has non-elementwise ops, "
                "routing to buildSectionedModule()\n", startSlot, endSlot, segSize);
      return buildSectionedModule(slots, startSlot, endSlot, totalSlots,
                                   externalInputs, numExternalInputs,
                                   outputSlots, totalOutputSlots,
                                   requestedOutputSlotIndices, numRequestedOutputs);
    }
  }

  // Pure element-wise/reduction/normalization/cast/comparison/logical/ternary/identity segments
  // → existing 1D skeleton (already works)
  DSP_DIAG(COMPILE, "TritonIRBuilder::buildModule: segment [%d-%d] (%d ops), pattern=%d",
            startSlot, endSlot, segSize, static_cast<int>(pattern));
  result.kernelName = generateKernelName(slots, startSlot, endSlot);
  DSP_DIAG(COMPILE, "TritonIRBuilder::buildModule: kernel name generated, collecting categories...");

  // Build cached shape info map for shape resolution when outputSlots may be released.
  // Iterate ALL slots (not just current segment) so cross-segment inputs are included.
  // Also include slots where shapeCacheValid() is false but cachedOutputShapes is
  // non-empty — this handles cases where cleanup reset the slot state but shapes
  // were populated from a prior execution.
  std::unordered_map<int, const LongType*> cachedShapeInfoMap;
  for (int i = 0; i < totalSlots; i++) {
    if (!slots[i].shapeCache.cachedOutputShapes.empty()) {
      for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
        int outIdx = slots[i].wiring.outputSlotIndices[o];
        if (outIdx >= 0 && o < static_cast<int>(slots[i].shapeCache.cachedOutputShapes.size()) &&
            slots[i].shapeCache.cachedOutputShapes[o] != nullptr) {
          cachedShapeInfoMap[outIdx] = slots[i].shapeCache.cachedOutputShapes[o];
        }
      }
    }
  }

  // Shape resolution helpers.
  // Prefer the live warmup arrays when they exist: they reflect the actual runtime
  // metadata after slot-by-slot execution, while cached slot metadata can lag for
  // dynamic INT64 helper tensors that are later consumed by fused Triton kernels.
  auto resolveShapeLocal = [&](int srcIdx) -> std::vector<LongType> {
    if (srcIdx < 0) {
      int extIdx = -(srcIdx + 1);
      if (extIdx < numExternalInputs && externalInputs && externalInputs[extIdx]) {
        auto& arr = *externalInputs[extIdx];
        std::vector<LongType> s(arr.rankOf());
        for (int d = 0; d < arr.rankOf(); d++) s[d] = arr.sizeAt(d);
        return s;
      }
      return {};
    }
    if (srcIdx < totalOutputSlots && outputSlots && outputSlots[srcIdx]) {
      auto& arr = *outputSlots[srcIdx];
      std::vector<LongType> s(arr.rankOf());
      for (int d = 0; d < arr.rankOf(); d++) s[d] = arr.sizeAt(d);
      return s;
    }
    auto cit = cachedShapeInfoMap.find(srcIdx);
    if (cit != cachedShapeInfoMap.end() && cit->second) {
      LongType rank = shape::rank(cit->second);
      std::vector<LongType> s(rank);
      for (int d = 0; d < rank; d++) s[d] = shape::shapeOf(cit->second)[d];
      return s;
    }
    return {};
  };

  auto resolveDtypeLocal = [&](int srcIdx) -> DataType {
    if (srcIdx < 0) {
      int extIdx = -(srcIdx + 1);
      if (extIdx < numExternalInputs && externalInputs && externalInputs[extIdx])
        return externalInputs[extIdx]->dataType();
      return FLOAT32;
    }
    if (srcIdx < totalOutputSlots && outputSlots && outputSlots[srcIdx])
      return outputSlots[srcIdx]->dataType();
    auto cit = cachedShapeInfoMap.find(srcIdx);
    if (cit != cachedShapeInfoMap.end() && cit->second)
      return ArrayOptions::dataType(cit->second);
    return FLOAT32;
  };

  // Collect op categories and shapes for tile config
  std::vector<TritonOpCategory> categories;
  std::vector<std::vector<LongType>> shapes;

  for (int i = startSlot; i <= endSlot; i++) {
    auto cat = getOpCategory(slots[i].ident.opName);
    // Every op must be in the table. getOpCategory() throws if missing.
    categories.push_back(cat);

    if (slots[i].wiring.numOutputs > 0) {
      int outIdx = slots[i].wiring.outputSlotIndices[0];
      shapes.push_back(resolveShapeLocal(outIdx));
    } else {
      shapes.push_back({});
    }
  }
  DSP_DIAG(COMPILE, "TritonIRBuilder::buildModule: collected %d categories, selecting tile config...",
            (int)categories.size());

  // Select tile configuration
  int blockSize, numWarps, numStages;
  selectTileConfig(categories, shapes, blockSize, numWarps, numStages);
  result.numWarps = numWarps;
  result.numStages = numStages;

  // Create MLIR context and register dialects (thread-safe)
  auto mlirContext = createMlirContextWithDialects();
  // The result owns the context and module from here on, so every early return
  // and every exception frees them.
  result.mlirContext = mlirContext;
  ModuleUnwindGuard moduleGuard{result};

  mlir::OpBuilder builder(mlirContext);
  auto loc = builder.getUnknownLoc();

  // Create module
  auto moduleOp = mlir::ModuleOp::create(loc);
  result.mlirModule = new mlir::ModuleOp(moduleOp);
  builder.setInsertionPointToEnd(moduleOp.getBody());

  // ── Collect unique buffer references ──
  std::unordered_set<int> internalSlotOutputs;
  for (int i = startSlot; i <= endSlot; i++) {
    for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
      internalSlotOutputs.insert(slots[i].wiring.outputSlotIndices[o]);
    }
  }

  // ── Frozen constant slot handling ──
  // Frozen constant slots have outputs that were computed during the SBS warmup
  // and must NOT be recomputed by Triton (their inputs may have changed since
  // warmup, but the frozen value is correct by definition). Instead, frozen
  // slot outputs are treated as INPUTS to the kernel — loaded via tt.load from
  // the GPU buffer that already holds the correct warmup value. The op itself
  // is skipped in the IR emission loop (ssaValues already populated by tt.load).
  std::unordered_set<int> frozenSlotOutputs;
  for (int i = startSlot; i <= endSlot; i++) {
    if (slots[i].frozenConstantSlot()) {
      for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
        frozenSlotOutputs.insert(slots[i].wiring.outputSlotIndices[o]);
      }
    }
  }
  if (!frozenSlotOutputs.empty()) {
    DSP_DIAG(COMPILE, "TritonIRBuilder::buildModule: %d frozen constant outputs in [%d-%d] "
              "will be loaded as inputs (not recomputed)",
              static_cast<int>(frozenSlotOutputs.size()), startSlot, endSlot);
  }

  // Diagnostic: print slot wiring for small sub-kernels (or first sub-kernel in segment)
  if (DSP_DIAG_ENABLED(COMPILE) && endSlot - startSlot < 100) {
    for (int i = startSlot; i <= endSlot; i++) {
      std::string inSrcs;
      for (int inp = 0; inp < slots[i].wiring.numInputs; inp++) {
        if (!inSrcs.empty()) inSrcs += ",";
        inSrcs += std::to_string(slots[i].wiring.inputSourceIndices[inp]);
      }
      std::string outSlots2;
      for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
        if (!outSlots2.empty()) outSlots2 += ",";
        outSlots2 += std::to_string(slots[i].wiring.outputSlotIndices[o]);
      }
      bool allInternal = true;
      for (int inp = 0; inp < slots[i].wiring.numInputs; inp++) {
        int src = slots[i].wiring.inputSourceIndices[inp];
        if (src < 0 || !internalSlotOutputs.count(src)) { allInternal = false; break; }
      }
      // Also show resolved array info for non-internal inputs
      std::string inputInfo;
      for (int inp = 0; inp < slots[i].wiring.numInputs; inp++) {
        int src = slots[i].wiring.inputSourceIndices[inp];
        if (src < 0) {
          int extIdx = -(src + 1);
          if (extIdx < numExternalInputs && externalInputs[extIdx]) {
            auto* a = externalInputs[extIdx];
            inputInfo += " ext[" + std::to_string(src) + "]:len=" +
                         std::to_string(a->lengthOf()) + ",dt=" +
                         std::to_string(static_cast<int>(a->dataType()));
          }
        } else if (!internalSlotOutputs.count(src)) {
          if (src < totalSlots && outputSlots && outputSlots[src]) {
            auto* a = outputSlots[src];
            inputInfo += " cross[" + std::to_string(src) + "]:len=" +
                         std::to_string(a->lengthOf()) + ",dt=" +
                         std::to_string(static_cast<int>(a->dataType()));
          }
        }
      }
      DSP_DIAG_SLOT(COMPILE, i, "SLOT WIRING: [%d-%d] slot %d op='%s' inputs=[%s] outputs=[%s] allInternal=%d%s",
                startSlot, endSlot, i, slots[i].ident.opName.c_str(), inSrcs.c_str(),
                outSlots2.c_str(), allInternal ? 1 : 0, inputInfo.c_str());
    }
  }

  // Inputs: external inputs or outputs from slots BEFORE this segment
  std::vector<TritonKernelArg> inputArgs;
  std::unordered_set<int> seenInputs;

  // Pre-scan: identify external inputs that are ONLY consumed by CONST_GEN ops.
  // CONST_GEN ops (shape_of, create, zeros_like, etc.) generate output from metadata
  // (shape/dtype/tArgs) without reading input data buffers. Their external inputs may
  // have null DataBuffers at execution time (freed by Java GC after metadata was captured
  // at compile time). Skip adding these as kernel args since the generated MLIR won't
  // actually load from them.
  std::unordered_set<int> constGenOnlyInputs;
  {
    std::unordered_map<int, bool> inputHasNonConstGenConsumer;
    for (int i = startSlot; i <= endSlot; i++) {
      auto cat = getOpCategory(slots[i].ident.opName);
      bool isConstGen = (cat == TritonOpCategory::CONSTANT_GENERATION);
      for (int inp = 0; inp < slots[i].wiring.numInputs; inp++) {
        int srcIdx = slots[i].wiring.inputSourceIndices[inp];
        if (srcIdx >= 0) continue;  // Only care about external inputs here
        auto it = inputHasNonConstGenConsumer.find(srcIdx);
        if (it == inputHasNonConstGenConsumer.end()) {
          inputHasNonConstGenConsumer[srcIdx] = !isConstGen;
        } else if (!isConstGen) {
          it->second = true;
        }
      }
    }
    for (auto& kv : inputHasNonConstGenConsumer) {
      if (!kv.second) constGenOnlyInputs.insert(kv.first);
    }
    if (!constGenOnlyInputs.empty()) {
      DSP_DIAG(COMPILE, "TritonIRBuilder::buildModule: skipping %d external inputs consumed only by CONST_GEN ops",
                static_cast<int>(constGenOnlyInputs.size()));
    }
  }

  for (int i = startSlot; i <= endSlot; i++) {
    // For broadcast_to: skip input[1] (shape tensor) — it's metadata only, not data.
    // The IDENTITY emitter only forwards input[0]; loading the shape tensor would
    // read integer shape values as float, producing garbage.
    bool isBroadcastToSlot = false;
    if (slots[i].wiring.numInputs == 2) {
      auto cat = getOpCategoryFromName(slots[i].ident.opName);
      if (cat == TritonOpCategory::IDENTITY) {
        isBroadcastToSlot = slots[i].ident.opName == "broadcast_to";
      }
    }
    for (int inp = 0; inp < slots[i].wiring.numInputs; inp++) {
      // Skip shape tensor (input[1]) for broadcast_to
      if (isBroadcastToSlot && inp == 1) continue;
      int srcIdx = slots[i].wiring.inputSourceIndices[inp];
      if (seenInputs.count(srcIdx)) continue;

      if (srcIdx < 0) {
        seenInputs.insert(srcIdx);
        // Skip external inputs only consumed by CONST_GEN ops — they don't need data buffers
        if (constGenOnlyInputs.count(srcIdx)) continue;
        int extIdx = -(srcIdx + 1);
        if (extIdx < numExternalInputs && externalInputs[extIdx]) {
          TritonKernelArg arg;
          arg.slotIndex = srcIdx;
          arg.outputIndex = 0;
          arg.isOutput = false;
          arg.dtype = externalInputs[extIdx]->dataType();
          arg.shapeKnown = true;
          auto& arr = *externalInputs[extIdx];
          for (int d = 0; d < arr.rankOf(); d++) {
            arg.shape.push_back(arr.sizeAt(d));
            arg.strides.push_back(arr.strideAt(d));
          }
          inputArgs.push_back(arg);
          // Diagnostic: print compile-time values of small external inputs
          if (DSP_DIAG_ENABLED(COMPILE) && arr.lengthOf() <= 10) {
            arr.syncToHost();
            std::string vals;
            for (LongType e = 0; e < arr.lengthOf(); e++) {
              if (e > 0) vals += ",";
              char buf[64];
              if (arr.dataType() == INT64 || arr.dataType() == INT32) {
                snprintf(buf, sizeof(buf), "%lld", (long long)arr.e<LongType>(e));
              } else {
                snprintf(buf, sizeof(buf), "%.6f", arr.e<double>(e));
              }
              vals += buf;
            }
            DSP_DIAG(COMPILE, "COMPILE-TIME INPUT: segment [%d-%d] ext slot %d: values=[%s] len=%lld dt=%d",
                      startSlot, endSlot, srcIdx, vals.c_str(), (long long)arr.lengthOf(),
                      static_cast<int>(arr.dataType()));
          }
        }
      } else if (!internalSlotOutputs.count(srcIdx)) {
        seenInputs.insert(srcIdx);
        auto shape = resolveShapeLocal(srcIdx);
        auto dtype = resolveDtypeLocal(srcIdx);
        bool hasLiveArr = (srcIdx < totalOutputSlots && outputSlots && outputSlots[srcIdx]);
        // shape.empty() can mean "no shape found" OR "scalar (rank 0)".
        // Check cachedShapeInfoMap for valid scalar shapes to avoid false negatives.
        bool hasShape = !shape.empty() || cachedShapeInfoMap.count(srcIdx);
        if (hasLiveArr || hasShape) {
          TritonKernelArg arg;
          arg.slotIndex = srcIdx;
          arg.outputIndex = 0;
          arg.isOutput = false;
          arg.dtype = dtype;
          arg.shapeKnown = true;
          arg.shape = shape;
          // Extract actual strides from live NDArray for non-contiguous view detection
          if (hasLiveArr) {
            auto& arr = *outputSlots[srcIdx];
            for (int d = 0; d < arr.rankOf(); d++) {
              arg.strides.push_back(arr.strideAt(d));
            }
          } else {
            // Live array not available (cleanup nulled it between calls).
            // For view-producing ops (permute/transpose), compute actual strides
            // from the op's parameters — cachedShapeInfoMap has C-contiguous strides
            // from shape calculation, which is WRONG for views.
            if (srcIdx >= 0) {
              auto viewStrides = computeViewStridesFromOp(
                  slots, srcIdx, totalSlots, outputSlots, totalOutputSlots, cachedShapeInfoMap);
              if (!viewStrides.empty()) {
                arg.strides = viewStrides;
              }
            }
          }
          inputArgs.push_back(arg);
        } else {
          // Cross-segment input has neither live array nor cached shape.
          // This is a compilation error — the kernel cannot run without this input.
          DSP_DIAG(COMPILE, "TritonIRBuilder::buildModule: MISSING cross-segment input slot %d "
                    "for segment [%d-%d] (hasLiveArr=%d, shape.empty=%d, cachedShapeInfoMap.count=%d, "
                    "srcIdx<totalSlots=%d, srcIdx<totalOutputSlots=%d)",
                    srcIdx, startSlot, endSlot, hasLiveArr ? 1 : 0, shape.empty() ? 1 : 0,
                    static_cast<int>(cachedShapeInfoMap.count(srcIdx)),
                    srcIdx < totalSlots ? 1 : 0, srcIdx < totalOutputSlots ? 1 : 0);
          // Scan all slots for the producing op to diagnose why shape is missing
          for (int si2 = 0; si2 < totalSlots; si2++) {
            for (int o2 = 0; o2 < slots[si2].wiring.numOutputs; o2++) {
              if (slots[si2].wiring.outputSlotIndices[o2] == srcIdx) {
                DSP_DIAG(COMPILE, "  -> produced by op[%d] '%s' state=%d shapeCacheValid=%d "
                          "cachedOutputShapes.size=%d numOutputs=%d",
                          si2, slots[si2].ident.opName.c_str(), slots[si2].slotPhase.toLegacyCode(),
                          slots[si2].shapeCacheValid() ? 1 : 0,
                          static_cast<int>(slots[si2].shapeCache.cachedOutputShapes.size()),
                          slots[si2].wiring.numOutputs);
              }
            }
          }
          // Fail this compilation — return empty module. The segment will
          // fall back to slot-by-slot or raw CUDA graph capture.
          return result;
        }
      }
    }
  }

  // Add frozen constant slot outputs as INPUT args.
  // These slots' output buffers already contain the correct warmup values on GPU.
  // The kernel will tt.load them instead of recomputing, preserving the frozen values.
  for (int outIdx : frozenSlotOutputs) {
    if (seenInputs.count(outIdx)) continue;  // Already added as input (cross-segment ref)
    seenInputs.insert(outIdx);
    auto shape = resolveShapeLocal(outIdx);
    auto dtype = resolveDtypeLocal(outIdx);
    bool hasLiveArr = (outIdx < totalOutputSlots && outputSlots && outputSlots[outIdx]);
    bool hasShape = !shape.empty() || cachedShapeInfoMap.count(outIdx);
    if (!hasLiveArr && !hasShape) {
      // Frozen constant output has no live array and no cached shape — this happens
      // when post-freeze recompile occurs after releaseGpuIntermediates freed the slot.
      // The frozen constant cannot be loaded without shape info. Fail the build.
      DSP_DIAG(FALLBACK, "TritonIRBuilder: frozen constant output slot %d has no live array "
               "and no cached shape — cannot generate tt.load input arg. Failing module build.",
               outIdx);
      return result;  // valid = false; frees the owned context
    }
    TritonKernelArg arg;
    arg.slotIndex = outIdx;
    arg.outputIndex = 0;
    arg.isOutput = false;
    arg.dtype = dtype;
    arg.shapeKnown = true;
    arg.shape = shape;
    // Extract actual strides for frozen slot outputs (may be views)
    if (hasLiveArr) {
      auto& arr = *outputSlots[outIdx];
      for (int d = 0; d < arr.rankOf(); d++) {
        arg.strides.push_back(arr.strideAt(d));
      }
    } else if (outIdx >= 0) {
      auto viewStrides = computeViewStridesFromOp(
          slots, outIdx, totalSlots, outputSlots, totalOutputSlots, cachedShapeInfoMap);
      if (!viewStrides.empty()) {
        arg.strides = viewStrides;
      }
    }
    inputArgs.push_back(arg);
  }

  // Outputs: only externally-visible outputs need kernel args.
  // Purely internal intermediates are SSA-forwarded — no global store needed.
  // EXCEPTION: internal intermediates that are inputs to REDUCTION ops within this
  // segment need a buffer (SSA tensors can't be randomly indexed for segmented reduction).
  // Deduplicate: same output slot written by multiple ops only needs one kernel arg.
  auto externalOutputs = computeExternallyVisibleOutputs(
      slots, startSlot, endSlot, totalSlots,
      requestedOutputSlotIndices, numRequestedOutputs);

  // Find internal intermediates consumed by reduction ops
  std::unordered_set<int> reductionInputSlots;
  for (int i = startSlot; i <= endSlot; i++) {
    auto cat = getOpCategory(slots[i].ident.opName);
    if (cat == TritonOpCategory::REDUCTION) {
      for (int inp = 0; inp < slots[i].wiring.numInputs; inp++) {
        int srcIdx = slots[i].wiring.inputSourceIndices[inp];
        if (srcIdx >= 0 && internalSlotOutputs.count(srcIdx) && !externalOutputs.count(srcIdx)) {
          reductionInputSlots.insert(srcIdx);
        }
      }
    }
  }

  // Build set of input buffer addresses for aliasing detection.
  auto inputBufferAddrs = dsp::buildInputBufferAddressSet(
      inputArgs, outputSlots, totalOutputSlots, externalInputs, numExternalInputs);

  std::vector<TritonKernelArg> outputArgs;
  {
    std::unordered_set<int> seenOutputSlots;
    int skippedInternal = 0;
    for (int i = startSlot; i <= endSlot; i++) {
      for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
        int outIdx = slots[i].wiring.outputSlotIndices[o];
        if (outIdx < 0 || outIdx >= totalOutputSlots) continue;
        if (seenOutputSlots.count(outIdx)) continue;  // Deduplicate
        seenOutputSlots.insert(outIdx);
        // Frozen constant outputs are loaded as inputs — never stored by the kernel.
        if (frozenSlotOutputs.count(outIdx)) {
          skippedInternal++;
          continue;
        }
        if (!externalOutputs.count(outIdx) && !reductionInputSlots.count(outIdx)) {
          skippedInternal++;
          continue;  // Purely internal — SSA forwarded
        }

        // Keep externally-visible outputs even when their buffer aliases an input.
        // In-place fusion is restricted to single-consumer elementwise chains, so
        // same-index load/store is valid. Dropping this argument removes both the
        // external store and the output extent used to derive n_elements, causing
        // broadcast kernels to replay only the smaller input extent.
        if (dsp::isOutputAliasedWithInput(outIdx, outputSlots, totalOutputSlots, inputBufferAddrs)) {
          DSP_DIAG(COMPILE, "TritonIRBuilder: retaining aliased external output slot %d in segment [%d-%d]",
                   outIdx, startSlot, endSlot);
        }

        TritonKernelArg arg;
        arg.slotIndex = outIdx;
        arg.outputIndex = o;
        arg.isOutput = true;
        if (outputSlots && outIdx < totalOutputSlots && outputSlots[outIdx]) {
          arg.dtype = outputSlots[outIdx]->dataType();
          arg.shapeKnown = true;
          auto& arr = *outputSlots[outIdx];
          for (int d = 0; d < arr.rankOf(); d++) {
            arg.shape.push_back(arr.sizeAt(d));
            arg.strides.push_back(arr.strideAt(d));
          }
        } else {
          // Fall back to cached shape info when live array is not available
          auto cit = cachedShapeInfoMap.find(outIdx);
          if (cit != cachedShapeInfoMap.end() && cit->second) {
            arg.dtype = ArrayOptions::dataType(cit->second);
            arg.shapeKnown = true;
            LongType rank = shape::rank(cit->second);
            for (int d = 0; d < rank; d++) arg.shape.push_back(shape::shapeOf(cit->second)[d]);
          } else {
            // No live array and no cached shape — resolve dtype/shape from the producing op.
            // This happens when the output slot belongs to a view-capable op (reshape,
            // strided_slice, etc.) that doesn't pre-allocate its output. The producing op
            // (e.g. cast) needs the correct dtype to generate proper store instructions.
            auto producerCat = getOpCategory(slots[i].ident.opName);
            if (producerCat == TritonOpCategory::CAST && slots[i].args.numIArgs > 0 && slots[i].args.iArgs) {
              // Cast ops store target dtype in iArgs[0]
              arg.dtype = static_cast<DataType>(slots[i].args.iArgs[0]);
              DSP_DIAG(COMPILE, "TritonIRBuilder: output slot %d dtype resolved from cast iArgs[0]=%lld → dtype=%d",
                       outIdx, (long long)slots[i].args.iArgs[0], (int)arg.dtype);
            } else {
              // For non-cast ops, output dtype matches the primary input's dtype
              if (slots[i].wiring.numInputs > 0) {
                int inputSrc = slots[i].wiring.inputSourceIndices[0];
                arg.dtype = resolveDtypeLocal(inputSrc);
              }
            }
            // Derive shape from the primary input (most ops preserve shape)
            if (arg.shape.empty() && slots[i].wiring.numInputs > 0) {
              int inputSrc = slots[i].wiring.inputSourceIndices[0];
              auto inputShape = resolveShapeLocal(inputSrc);
              if (!inputShape.empty()) {
                arg.shapeKnown = true;
                arg.shape = inputShape;
              }
            }
          }
        }
        outputArgs.push_back(arg);
      }
    }
    if (skippedInternal > 0) {
      DSP_DIAG(FUSION, "TritonIRBuilder::buildModule: eliminated %d internal outputs, keeping %d external",
                skippedInternal, (int)outputArgs.size());
    }
  }

  // Combine: inputs first, then outputs
  result.args.insert(result.args.end(), inputArgs.begin(), inputArgs.end());
  result.args.insert(result.args.end(), outputArgs.begin(), outputArgs.end());

  int totalBufferArgs = static_cast<int>(result.args.size());
  bool useIndirectArgs = (totalBufferArgs + 1) > TRITON_DIRECT_ARG_LIMIT;  // +1 for n_elements
  // When CUDA graph capture is enabled, force indirect arg passing for ALL kernels.
  // Direct-arg kernels bake buffer pointers into CUDA graph kernel nodes, making them
  // impossible to update on replay (refreshArgTablesForReplay skips direct-arg kernels).
  // Indirect args use a pinned host buffer → H2D memcpy → device arg table pattern,
  // where the H2D memcpy is a graph node that copies fresh pointers each replay.
  if (!useIndirectArgs && sd::Environment::getInstance().tritonGraphCapture()) {
    useIndirectArgs = true;
    DSP_DIAG(COMPILE, "TritonIRBuilder::buildModule: forcing INDIRECT arg passing for graph capture compatibility "
              "(%d buffer args)", totalBufferArgs);
  }

  DSP_DIAG(COMPILE, "TritonIRBuilder::buildModule: %d input args, %d output args, %d total buffer args%s",
            (int)inputArgs.size(), (int)outputArgs.size(), totalBufferArgs,
            useIndirectArgs ? " (INDIRECT arg passing)" : " (direct)");

  // ── Build function signature ──
  // Direct mode: each arg is a tt.ptr<dtype>, plus n_elements : i32
  // Indirect mode: (argArray : !tt.ptr<i64>, n_elements : i32) — all buffer pointers
  //   are packed into a device-side array of int64 (pointer-sized values).
  //   The kernel unpacks them with scalar loads: ptr_i = load(argArray + i*8)
  std::vector<mlir::Type> funcArgTypes;
  if (!useIndirectArgs) {
    for (auto& arg : result.args) {
      auto elemType = getMLIRType(builder, arg.dtype);
      funcArgTypes.push_back(mlir::triton::PointerType::get(elemType, 1));
    }
  } else {
    // Indirect: single pointer to array of i64 (each holding a buffer pointer)
    auto i64Type = builder.getI64Type();
    funcArgTypes.push_back(mlir::triton::PointerType::get(i64Type, 1));  // argArray*
  }
  funcArgTypes.push_back(builder.getI32Type());  // n_elements

  DSP_DIAG(COMPILE, "TritonIRBuilder::buildModule: creating MLIR function with %d params (%d buffer args)...",
            (int)funcArgTypes.size(), totalBufferArgs);

  auto funcType = builder.getFunctionType(funcArgTypes, {});
  auto funcOp = builder.create<mlir::triton::FuncOp>(loc, result.kernelName, funcType);
  funcOp.setPublic();

  auto* entryBlock = funcOp.addEntryBlock();
  builder.setInsertionPointToStart(entryBlock);

  // If using indirect args, unpack buffer pointers from the arg array.
  // argUnpacked[i] holds the mlir::Value for the i-th buffer pointer, equivalent
  // to what entryBlock->getArgument(i) would return in direct mode.
  std::vector<mlir::Value> argUnpacked;
  if (useIndirectArgs) {
    auto i64Type = builder.getI64Type();
    auto argArrayPtr = entryBlock->getArgument(0);  // !tt.ptr<i64>
    for (int a = 0; a < totalBufferArgs; a++) {
      // Compute pointer to argArray[a]: argArrayPtr + a
      auto idxConst = builder.create<mlir::arith::ConstantIntOp>(loc, a, 64);
      auto elemPtr = builder.create<mlir::triton::AddPtrOp>(
          loc, argArrayPtr.getType(), argArrayPtr, idxConst);

      // Scalar load: i64 value = *elemPtr
      auto rawVal = builder.create<mlir::triton::LoadOp>(
          loc, /*ptr=*/elemPtr,
          /*cache=*/mlir::triton::CacheModifier::NONE,
          /*evict=*/mlir::triton::EvictionPolicy::NORMAL,
          /*isVolatile=*/false);

      // inttoptr: i64 -> tt.ptr<elemType>
      auto& argDesc = result.args[a];
      auto elemType = getMLIRType(builder, argDesc.dtype);
      auto targetPtrType = mlir::triton::PointerType::get(elemType, 1);
      auto castPtr = builder.create<mlir::triton::IntToPtrOp>(loc, targetPtrType, rawVal);
      argUnpacked.push_back(castPtr);
    }
    DSP_DIAG(COMPILE, "TritonIRBuilder::buildModule: unpacked %d buffer pointers from indirect arg array",
              totalBufferArgs);
  }

  // Helper lambda: get the mlir::Value for buffer arg at index 'a'
  auto getBufferArg = [&](int a) -> mlir::Value {
    if (useIndirectArgs) {
      return argUnpacked[a];
    } else {
      return entryBlock->getArgument(a);
    }
  };

  DSP_DIAG(COMPILE, "TritonIRBuilder::buildModule: MLIR function created, building kernel body...");

  // ── Grid configuration ──
  bool hasMatmul = std::find(categories.begin(), categories.end(), TritonOpCategory::MATMUL) != categories.end();

  if (hasMatmul) {
    result.gridX = 1;
    result.gridY = 1;
    result.gridZ = 1;
    result.blockX = blockSize;
    result.blockY = 1;
    result.blockZ = 1;
  } else {
    result.gridX = 1;  // Set at launch: ceil(n_elements / BLOCK_SIZE)
    result.gridY = 1;
    result.gridZ = 1;
    result.blockX = blockSize;
    result.blockY = 1;
    result.blockZ = 1;
  }

  // Segmented reductions require a SINGLE grid block: the bar.sync barrier
  // used to synchronize intermediate buffer writes before the reduction loop
  // is block-local and cannot synchronize across grid blocks.  With dynamic
  // grid the launch would create ceil(nElements/BLOCK_SIZE) blocks, and
  // blocks that finish writing their slice of the intermediate would race
  // ahead into the reduction loop before other blocks finish, reading stale
  // or zeroed data for the unwritten portion.
  bool hasReduction = std::find(categories.begin(), categories.end(),
      TritonOpCategory::REDUCTION) != categories.end();
  bool hasNormalization = std::find(categories.begin(), categories.end(),
      TritonOpCategory::NORMALIZATION) != categories.end();
  // Track multi-row normalization state for row-indexed addressing
  int64_t normLogicalRowLen = 0;  // logical elements per row (last dim)
  int64_t normNumRows = 0;       // number of rows (product of leading dims)
  int64_t normPaddedRowLen = 0;  // paddedRowLen for normalization
  bool normMultiRow = false;     // true if normalization needs per-row processing

  if (hasReduction || hasNormalization) {
    result.useDynamicGrid = false;

    // For normalization-only kernels, set blockSize = paddedRowLen so the grid
    // offsets, mask, and output store tensors match the normalization emitter's
    // tensor width.  For multi-row inputs (seqLen > 1), each block processes
    // one row: gridX = numRows.  For single-row inputs, gridX = 1.
    if (hasNormalization && !hasReduction && !hasMatmul) {
      for (int i = startSlot; i <= endSlot; i++) {
        if (slots[i].wiring.numInputs >= 1) {
          auto inputShape = resolveShapeLocal(slots[i].wiring.inputSourceIndices[0]);
          if (!inputShape.empty()) {
            int64_t totalElements = 1;
            for (auto d : inputShape) totalElements *= static_cast<int64_t>(d);

            // Every admitted normalization runs over the trailing axis
            // (normalizationRejection fails the module otherwise).
            int64_t rowLen = inputShape.back();
            int64_t nRows = (rowLen > 0) ? totalElements / rowLen : 1;
            // Compute paddedRowLen for ALL normalization kernels (single-row AND multi-row).
            // The normalization emitter always creates paddedRowLen-wide tensors, so blockSize
            // must match to prevent shape mismatches in the generic output store
            // (e.g., tensor<16xf32> value vs tensor<64x!tt.ptr<f32>> pointers).
            normLogicalRowLen = rowLen;
            normPaddedRowLen = 1;
            while (normPaddedRowLen < rowLen) normPaddedRowLen <<= 1;
            blockSize = static_cast<int>(std::min(normPaddedRowLen, (int64_t)4096));
            // R2 update: rows wider than the 4096 launch block cap are NOT truncated.
            // Loads/stores build normPaddedRowLen-wide tensors masked to logicalRowLen
            // (zero-filled tail), and the emitter reduces the full tensor axis, so a
            // blockSize clamp only lowers threads-per-block (grid covers the row).
            // Verified bit-exact on Qwen3.6-27B (hidden=5120, padded 8192) by
            // TestQwenNvfp4WindowParity#firstLayerRmsAndDenseGatesWindowVersusScalar
            // plus end-to-end MTP token parity. This diagnostic is informational only.
            if (normPaddedRowLen > 4096) {
              DSP_DIAG(COMPILE, "TritonIRBuilder::buildModule: normalization padded row width %lld "
                       "exceeds 4096 — blockSize clamped to 4096; loads/stores remain "
                       "paddedRowLen-wide masked to logical width %lld (correct wide-row math, "
                       "reduced thread count per block)",
                       (long long)normPaddedRowLen, (long long)normLogicalRowLen);
            }
            if (nRows > 1) {
              normNumRows = nRows;
              normMultiRow = true;
              result.gridX = static_cast<int>(nRows);
              DSP_DIAG(COMPILE, "TritonIRBuilder::buildModule: multi-row normalization "
                        "blockSize=%d (paddedRowLen), gridX=%d (numRows), logicalRowLen=%lld",
                        blockSize, result.gridX, (long long)normLogicalRowLen);
            } else {
              DSP_DIAG(COMPILE, "TritonIRBuilder::buildModule: single-row normalization "
                        "blockSize=%d (paddedRowLen), logicalRowLen=%lld",
                        blockSize, (long long)normLogicalRowLen);
            }
          }
          break;  // Only check first normalization op
        }
      }
    }
    if (!normMultiRow) {
      result.gridX = 1;
    }
    // A standalone reduction has no in-kernel producer or consumer: each lane
    // owns one compact output coordinate and reads only a prior phase's input.
    // Cover every output tile without changing the ordered reduction arithmetic.
    // Do not apply this to fused ranges: their intermediate-buffer barrier is
    // block-local, so their producer/reduction dependencies need phase boundaries.
    if (hasReduction && startSlot == endSlot && slots[startSlot].wiring.numInputs > 0) {
      // Same axes the emission resolves (an axes input tensor replaces iArgs);
      // when they cannot be resolved the emission fails the module anyway.
      auto gridAxesArray = [&](const NativeSlot& reductionSlot, std::string& why) -> NDArray* {
        return resolveConstantAxesArray(slots, totalSlots, reductionSlot, [&](int src) -> NDArray* {
          if (src < 0) {
            const int ext = -(src + 1);
            return (ext < numExternalInputs && externalInputs) ? externalInputs[ext] : nullptr;
          }
          return (src < totalOutputSlots && outputSlots) ? outputSlots[src] : nullptr;
        }, why);
      };
      const auto gridInputShape = resolveShapeLocal(slots[startSlot].wiring.inputSourceIndices[0]);
      std::vector<int> gridAxes;
      bool gridAxesFromInput = false;
      std::string gridAxesReason;
      const bool gridAxesResolved =
          resolveReductionAxesInput(slots[startSlot], static_cast<int>(gridInputShape.size()), gridAxesArray,
                                    gridAxes, gridAxesFromInput, gridAxesReason);
      const auto layout = gridAxesResolved
          ? buildOrderedReductionLayout(gridInputShape, slots[startSlot], gridAxesFromInput ? &gridAxes : nullptr)
          : OrderedReductionLayout{};
      if (layout.valid) {
        result.gridX = static_cast<int>(std::max<int64_t>(1,
            (static_cast<int64_t>(layout.outputLength) + blockSize - 1) / blockSize));
      }
    }
    DSP_DIAG(COMPILE, "TritonIRBuilder::buildModule: %s grid for %s (BLOCK_SIZE=%d, gridX=%d)",
              result.gridX > 1 ? "multi-block" : "single-block",
              hasNormalization ? "normalization" : "segmented reduction",
              blockSize, result.gridX);
  }

  // ── Kernel body: 1D element-wise pattern ──
  //
  //   pid = tt.get_program_id(0)
  //   offset_base = pid * BLOCK_SIZE
  //   offsets = offset_base + tl.arange(0, BLOCK_SIZE)
  //   mask = offsets < n_elements
  //   [load inputs]
  //   [fused ops via SSA]
  //   [store outputs]

  auto i32Type = builder.getI32Type();
  auto f32Type = builder.getF32Type();
  auto i32TensorType = mlir::RankedTensorType::get({blockSize}, i32Type);
  auto f32TensorType = mlir::RankedTensorType::get({blockSize}, f32Type);
  auto i1TensorType = mlir::RankedTensorType::get({blockSize}, builder.getI1Type());

  auto nElementsArg = entryBlock->getArgument(funcArgTypes.size() - 1);

  // 2a: Prologue — pid, offsets, mask
  auto pid = builder.create<mlir::triton::GetProgramIdOp>(
      loc, i32Type, mlir::triton::ProgramIDDim::X);

  auto blockSizeConst = builder.create<mlir::arith::ConstantIntOp>(loc, blockSize, 32);
  auto offsetBase = builder.create<mlir::arith::MulIOp>(loc, pid, blockSizeConst);

  auto range = builder.create<mlir::triton::MakeRangeOp>(loc, i32TensorType, 0, blockSize);

  auto splatBase = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, offsetBase);
  auto offsets = builder.create<mlir::arith::AddIOp>(loc, splatBase, range);

  auto splatN = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, nElementsArg);
  auto mask = builder.create<mlir::arith::CmpIOp>(
      loc, mlir::arith::CmpIPredicate::slt, offsets, splatN);

  // ── SSA value map: slotIndex/sourceIndex -> mlir::Value ──
  // This is the core fusion mechanism: ops share SSA values instead of going
  // through global memory stores/loads.
  std::unordered_map<int, mlir::Value> ssaValues;

  // Outputs that were stored inline by normalization (skip in generic store loop)
  std::unordered_set<int> normInlineStoredOutputs;

  // Map: kernel arg index -> slotIndex for reverse lookup
  std::unordered_map<int, int> slotToArgIdx;
  for (int a = 0; a < static_cast<int>(result.args.size()); a++) {
    slotToArgIdx[result.args[a].slotIndex] = a;
  }

  // 2b: Load inputs — tt.load for each external input arg.
  // Normalization handlers load their operands directly with row-aware tensor shapes;
  // preloading those operands here would flatten them to blockSize and break reduction
  // semantics.  Do not, however, skip every input merely because the segment contains
  // a normalization op: fused norm -> add chains also have bias inputs consumed by the
  // downstream elementwise op.  Those inputs must be preloaded into SSA.  Skip only
  // sources whose consumers in this segment are exclusively normalization ops.
  std::unordered_map<int, bool> inputHasNonNormalizationConsumer;
  if (hasNormalization) {
    for (int si = startSlot; si <= endSlot; si++) {
      bool isNormalization = getOpCategory(slots[si].ident.opName) == TritonOpCategory::NORMALIZATION;
      for (int inp = 0; inp < slots[si].wiring.numInputs; inp++) {
        int src = slots[si].wiring.inputSourceIndices[inp];
        auto inserted = inputHasNonNormalizationConsumer.emplace(src, !isNormalization);
        if (!inserted.second && !isNormalization) inserted.first->second = true;
      }
    }
  }
  auto isNormalizationOnlyInput = [&](int src) {
    auto it = inputHasNonNormalizationConsumer.find(src);
    return hasNormalization && it != inputHasNonNormalizationConsumer.end() && !it->second;
  };
  // RoPE addresses its cos/sin tables and position through their own shapes
  // and strides. They are not broadcast-compatible with the kernel's output
  // shape, so a generic preload of an operand only RoPE reads that way would
  // index past its end.
  std::unordered_map<int, bool> inputHasNonRoPEAuxiliaryConsumer;
  for (int si = startSlot; si <= endSlot; si++) {
    const bool isRoPE = getOpCategory(slots[si].ident.opName) == TritonOpCategory::ROPE;
    for (int inp = 0; inp < slots[si].wiring.numInputs; inp++) {
      const bool general = !isRoPE || inp == 0;
      auto inserted = inputHasNonRoPEAuxiliaryConsumer.emplace(slots[si].wiring.inputSourceIndices[inp], general);
      if (!inserted.second && general) inserted.first->second = true;
    }
  }
  auto isRoPEAuxiliaryOnlyInput = [&](int src) {
    auto it = inputHasNonRoPEAuxiliaryConsumer.find(src);
    return it != inputHasNonRoPEAuxiliaryConsumer.end() && !it->second;
  };
  // clipbyvalue with bound inputs reads ELEMENT 0 of inputs 1 and 2 as scalars
  // (emitClipByValueSlot loads them from their buffers). An operand read only that
  // way is not a per-lane broadcast operand: it neither enters the generic preload
  // nor defines the broadcast reference shape.
  std::unordered_map<int, bool> inputHasNonClipBoundConsumer;
  for (int si = startSlot; si <= endSlot; si++) {
    const bool clipBounds = isDeclarableClipByValueSlot(slots[si]) && slots[si].wiring.numInputs >= 3;
    for (int inp = 0; inp < slots[si].wiring.numInputs; inp++) {
      const bool general = !clipBounds || inp == 0;
      auto inserted = inputHasNonClipBoundConsumer.emplace(slots[si].wiring.inputSourceIndices[inp], general);
      if (!inserted.second && general) inserted.first->second = true;
    }
  }
  auto isClipBoundOnlyInput = [&](int src) {
    auto it = inputHasNonClipBoundConsumer.find(src);
    return it != inputHasNonClipBoundConsumer.end() && !it->second;
  };
  DSP_DIAG(COMPILE,
            "TritonIRBuilder::buildModule: hasNormalization=%d normalizationTrackedInputs=%d inputArgs.size=%d",
            hasNormalization ? 1 : 0, (int)inputHasNonNormalizationConsumer.size(), (int)inputArgs.size());
  
  // Compute max output element count and reference shape for broadcasting detection
  LongType maxOutputElements = 0;
  std::vector<LongType> refOutputShape;  // Shape with most elements (used as broadcast reference)
  for (auto& oarg : outputArgs) {
    LongType oElems = 1;
    for (auto d : oarg.shape) oElems *= d;
    if (oElems > maxOutputElements) {
      maxOutputElements = oElems;
      refOutputShape = oarg.shape;
    }
  }
  // Fallback: if output shapes are unavailable (empty), use max input element count/shape
  if (maxOutputElements <= 1) {
    for (auto& iarg : inputArgs) {
      if (isNormalizationOnlyInput(iarg.slotIndex) || isRoPEAuxiliaryOnlyInput(iarg.slotIndex) ||
          isClipBoundOnlyInput(iarg.slotIndex))
        continue;
      LongType iElems = 1;
      for (auto d : iarg.shape) iElems *= d;
      if (iElems > maxOutputElements) {
        maxOutputElements = iElems;
        refOutputShape = iarg.shape;
      }
    }
  }
  // Independent cast islands have no common broadcast domain. Each input
  // must be traversed in its own logical shape even when the launch spans
  // the largest output in the island.
  bool castOnlyRange = true;
  for (int si = startSlot; si <= endSlot; ++si) {
    if (getOpCategory(slots[si].ident.opName) != TritonOpCategory::CAST) {
      castOnlyRange = false;
      break;
    }
  }
  const auto groupOutputShape = refOutputShape;
  for (int a = 0; a < static_cast<int>(inputArgs.size()); a++) {
    auto& arg = inputArgs[a];
    const auto& refOutputShape = castOnlyRange ? arg.shape : groupOutputShape;
    
    // Normalization-only inputs are loaded by the normalization handler with
    // row-aware shapes. Inputs also consumed by another op must enter SSA here.
    if (isNormalizationOnlyInput(arg.slotIndex)) {
      DSP_DIAG(COMPILE, "TritonIRBuilder::buildModule: SKIPPING normalization-only preload for input arg %d slotIndex=%d",
                a, arg.slotIndex);
      continue;
    }
    if (isRoPEAuxiliaryOnlyInput(arg.slotIndex)) continue;
    if (isClipBoundOnlyInput(arg.slotIndex)) continue;
    
    auto funcArg = getBufferArg(a);  // tt.ptr<elemType>

    auto elemType = getMLIRType(builder, arg.dtype);
    auto ptrType = mlir::triton::PointerType::get(elemType, 1);
    auto ptrTensorType = mlir::RankedTensorType::get({blockSize}, ptrType);
    auto dataTensorType = mlir::RankedTensorType::get({blockSize}, elemType);

    // Compute this input's total element count for broadcast-aware indexing
    LongType inputElements = 1;
    for (auto d : arg.shape) inputElements *= d;

    mlir::Value logicalLoadOffsets = offsets;
    mlir::Value loadMask = mask;
    if (castOnlyRange) {
      auto inputBound = splatConstantI32(builder, loc, i32TensorType,
                                       static_cast<int>(inputElements));
      auto inputMask = builder.create<mlir::arith::CmpIOp>(
          loc, mlir::arith::CmpIPredicate::slt, offsets, inputBound);
      loadMask = builder.create<mlir::arith::AndIOp>(loc, mask, inputMask);
    }
    if (normMultiRow && normLogicalRowLen > 0) {
      // Generic epilogue operands (for example the bias following RMSNorm)
      // live in the same packed logical row space as normalization outputs.
      // The kernel block is padded to a power of two, so pid*blockSize would
      // rotate a [logicalRowLen] broadcast vector on every row.
      auto rowLen = builder.create<mlir::arith::ConstantIntOp>(
          loc, normLogicalRowLen, 32);
      auto rowBase = builder.create<mlir::arith::MulIOp>(loc, pid, rowLen);
      auto rowBaseSplat = builder.create<mlir::triton::SplatOp>(
          loc, i32TensorType, rowBase);
      logicalLoadOffsets = builder.create<mlir::arith::AddIOp>(
          loc, rowBaseSplat, range);
      auto rowLenSplat = builder.create<mlir::triton::SplatOp>(
          loc, i32TensorType, rowLen);
      loadMask = builder.create<mlir::arith::CmpIOp>(
          loc, mlir::arith::CmpIPredicate::slt, range, rowLenSplat);
    }
    mlir::Value loadOffsets = logicalLoadOffsets;
    // Non-contiguous view detection: if this input has non-C-contiguous strides
    // (e.g., from a permute view), we MUST use stride-based decomposition even
    // when no broadcasting is needed. The flat offset path assumes C-contiguous.
    bool inputIsNonContiguous = arg.isNonContiguous();
    if (inputIsNonContiguous) {
      DSP_DIAG(COMPILE, "TritonIRBuilder: input slot %d is NON-CONTIGUOUS (view), "
               "forcing stride-based indexing", arg.slotIndex);
    }
    if ((inputElements > 0 && inputElements < maxOutputElements && !refOutputShape.empty())
        || (inputIsNonContiguous && !refOutputShape.empty())) {
      // Broadcasting or non-contiguous input requires stride-based indexing.
      // Determine if simple modular indexing suffices (broadcast on outermost dims only)
      // or if we need stride-based indexing (broadcast on inner dims, or non-contiguous).

      // Left-pad input shape with 1s to match output rank.
      // When inRank > outRank, take only the RIGHTMOST outRank dims from input.
      int outRank = static_cast<int>(refOutputShape.size());
      int inRank = static_cast<int>(arg.shape.size());
      std::vector<LongType> paddedInputShape(outRank, 1);
      for (int d = 0; d < outRank; d++) {
        int srcDim = d + (inRank - outRank);  // maps output dim → input dim
        if (srcDim >= 0 && srcDim < inRank) {
          paddedInputShape[d] = arg.shape[srcDim];
        }
        // else: stays 1 (left-pad for inRank < outRank)
      }

      // Check if broadcast is only on outermost dimensions (simple case)
      // Simple = all broadcast dims are contiguous from the left
      // Non-contiguous views always need stride-based indexing.
      bool needsStrideBroadcast = inputIsNonContiguous;
      bool seenNonBroadcast = false;
      for (int d = 0; d < outRank && !needsStrideBroadcast; d++) {
        bool isBroadcast = (paddedInputShape[d] == 1 && refOutputShape[d] > 1);
        if (seenNonBroadcast && isBroadcast) {
          needsStrideBroadcast = true;  // Inner-dimension broadcast
          break;
        }
        if (!isBroadcast) seenNonBroadcast = true;
      }

      if (needsStrideBroadcast) {
        // Stride-based indexing: decompose flat output offset into N-dim coords,
        // then recompute input offset using actual input strides.
        // For non-contiguous views, actual strides reflect the view layout.
        // For broadcasts, broadcast dims have stride 0.

        // Compute output strides (row-major — output is always C-contiguous)
        std::vector<LongType> outStrides(outRank);
        outStrides[outRank - 1] = 1;
        for (int d = outRank - 2; d >= 0; d--) {
          outStrides[d] = outStrides[d + 1] * refOutputShape[d + 1];
        }

        // Compute input strides: use ACTUAL strides from the NDArray when available,
        // falling back to C-contiguous computation when no stride info exists.
        // Map output dims to input dims: srcDim = d + (inRank - outRank).
        std::vector<LongType> inStrides(outRank);
        bool hasActualStrides = (!arg.strides.empty() && static_cast<int>(arg.strides.size()) == inRank);
        for (int d = 0; d < outRank; d++) {
          int srcDim = d + (inRank - outRank);  // same mapping as paddedInputShape
          if (paddedInputShape[d] <= 1) {
            inStrides[d] = 0;  // broadcast dim (or rank-pad dim)
          } else if (hasActualStrides && srcDim >= 0 && srcDim < inRank) {
            inStrides[d] = arg.strides[srcDim];
          } else {
            // Fallback: C-contiguous stride = product of dims below
            LongType stride = 1;
            for (int dd = d + 1; dd < outRank; dd++) {
              stride *= paddedInputShape[dd];
            }
            inStrides[d] = stride;
          }
        }

        // Generate MLIR: decompose flat offset into per-dimension indices,
        // then recompute flat input index using input strides.
        // inputOffset = 0
        // for each dim d:
        //   dimIdx = (offsets / outStride[d]) % outDim[d]
        //   if inStride[d] > 0: inputOffset += dimIdx * inStride[d]
        mlir::Value inputOffset = splatConstantI32(builder, loc, i32TensorType, 0);
        for (int d = 0; d < outRank; d++) {
          if (inStrides[d] == 0) continue;  // broadcast dim, skip

          // dimIdx = (offsets / outStride[d]) % outDim[d]
          mlir::Value dimIdx = logicalLoadOffsets;
          if (outStrides[d] > 1) {
            auto strideConst = splatConstantI32(builder, loc, i32TensorType,
                                                 static_cast<int>(outStrides[d]));
            dimIdx = builder.create<mlir::arith::DivUIOp>(loc, dimIdx, strideConst);
          }
          if (refOutputShape[d] > 1) {  // mod by dim size (skip if dim=1)
            auto dimConst = splatConstantI32(builder, loc, i32TensorType,
                                              static_cast<int>(refOutputShape[d]));
            dimIdx = builder.create<mlir::arith::RemUIOp>(loc, dimIdx, dimConst);
          }
          // inputOffset += dimIdx * inStride[d]
          if (inStrides[d] == 1) {
            inputOffset = builder.create<mlir::arith::AddIOp>(loc, inputOffset, dimIdx);
          } else {
            auto inStrideConst = splatConstantI32(builder, loc, i32TensorType,
                                                   static_cast<int>(inStrides[d]));
            auto contrib = builder.create<mlir::arith::MulIOp>(loc, dimIdx, inStrideConst);
            inputOffset = builder.create<mlir::arith::AddIOp>(loc, inputOffset, contrib);
          }
        }
        loadOffsets = inputOffset;
      } else {
        // Simple broadcast: outermost dims only. Modular indexing is correct.
        auto inputSizeConst = builder.create<mlir::arith::ConstantIntOp>(
            loc, static_cast<int>(inputElements), 32);
        auto splatInputSize = builder.create<mlir::triton::SplatOp>(
            loc, i32TensorType, inputSizeConst);
        loadOffsets = builder.create<mlir::arith::RemUIOp>(
            loc, logicalLoadOffsets, splatInputSize);
      }
    }

    auto splatPtr = builder.create<mlir::triton::SplatOp>(loc, ptrTensorType, funcArg);
    auto ptrs = builder.create<mlir::triton::AddPtrOp>(loc, ptrTensorType, splatPtr, loadOffsets);
    mlir::Value ptrVal = ptrs.getResult();
    auto loaded = builder.create<mlir::triton::LoadOp>(loc,
                                                        /*ptr=*/ptrVal,
                                                        /*mask=*/loadMask,
                                                        /*other=*/mlir::Value(),
                                                        /*cache=*/mlir::triton::CacheModifier::NONE,
                                                        /*evict=*/mlir::triton::EvictionPolicy::NORMAL,
                                                        /*isVolatile=*/false);
    ssaValues[arg.slotIndex] = loaded;
  }

  // 2c: Fused op emission — iterate over slots, resolve inputs from ssaValues
  const auto& opTable = getOpTable();
  int catIdx = 0;
  int opsEmitted = 0;

  // Helper lambda: resolve source index to NDArray* for shape inspection
  auto resolveArr = [&](int srcIdx) -> NDArray* {
    if (srcIdx < 0) {
      int extIdx = -(srcIdx + 1);
      return (extIdx < numExternalInputs && externalInputs) ? externalInputs[extIdx] : nullptr;
    }
    return (srcIdx >= 0 && srcIdx < totalOutputSlots && outputSlots) ? outputSlots[srcIdx] : nullptr;
  };
  // A reduction's axes tensor (input 1) when its values are fixed for every execution.
  auto getSlotAxesArray = [&](const NativeSlot& reductionSlot, std::string& why) -> NDArray* {
    return resolveConstantAxesArray(slots, totalSlots, reductionSlot, resolveArr, why);
  };

  // Helper lambda: get kernel arg pointer for a given slot index
  auto getSlotArgPtr = [&](int slotIdx) -> mlir::Value {
    auto it = slotToArgIdx.find(slotIdx);
    if (it != slotToArgIdx.end()) {
      return getBufferArg(it->second);
    }
    return mlir::Value();
  };

  // Fused segments use one launch envelope sized to their largest output. Any
  // materialized intermediate may be smaller, so every direct load/store must
  // also be bounded by that slot's own element count.
  auto getSlotElementCount = [&](int slotIdx) -> LongType {
    if (auto* arr = resolveArr(slotIdx)) {
      return arr->lengthOf();
    }
    auto argIt = slotToArgIdx.find(slotIdx);
    if (argIt == slotToArgIdx.end()) return 0;
    const auto& argShape = result.args[argIt->second].shape;
    if (argShape.empty()) return 0;
    LongType elements = 1;
    for (auto d : argShape) elements *= d;
    return elements;
  };

  auto getSlotMask = [&](int slotIdx) -> mlir::Value {
    LongType slotElements = getSlotElementCount(slotIdx);
    if (slotElements <= 0) return mask.getResult();
    auto slotN = builder.create<mlir::arith::ConstantIntOp>(
        loc, static_cast<int>(std::min(slotElements, static_cast<LongType>(2147483647))), 32);
    auto slotNSplat =
        builder.create<mlir::triton::SplatOp>(loc, i32TensorType, slotN);
    auto slotBounds = builder.create<mlir::arith::CmpIOp>(
        loc, mlir::arith::CmpIPredicate::slt, offsets, slotNSplat);
    return builder.create<mlir::arith::AndIOp>(
        loc, mask.getResult(), slotBounds.getResult());
  };

  // Helper: load result back from output buffer into SSA for downstream consumers
  auto loadBackFromBuffer = [&](int outSlot, DataType /*dtype*/) -> mlir::Value {
    auto outArgPtr = getSlotArgPtr(outSlot);
    if (!outArgPtr) return mlir::Value();
    // Derive pointer type from actual MLIR arg (NOT from dtype parameter)
    auto ptrType = mlir::cast<mlir::triton::PointerType>(outArgPtr.getType());
    auto ptrTensorType = mlir::RankedTensorType::get({blockSize}, ptrType);
    auto splatPtr = builder.create<mlir::triton::SplatOp>(loc, ptrTensorType, outArgPtr);
    auto ptrs = builder.create<mlir::triton::AddPtrOp>(loc, ptrTensorType, splatPtr, offsets);
    auto outMask = getSlotMask(outSlot);
    return builder.create<mlir::triton::LoadOp>(loc, ptrs.getResult(), outMask,
        mlir::Value(), mlir::triton::CacheModifier::NONE,
        mlir::triton::EvictionPolicy::NORMAL, false);
  };

  // ─── Precision-matching truncation ───────────────────────────────────────────
  // Native execution writes each op's output to memory in its native dtype
  // (typically FP16 for half-precision models).  When Triton fuses multiple ops
  // into a single kernel, intermediates stay in FP32 registers, avoiding the
  // FP16 truncation that happens between native ops.  This makes the fused
  // result MORE precise but DIFFERENT from native — accumulated differences
  // cause divergent token selection in autoregressive decoding.
  //
  // Fix: after each op, if the native output would be FP16/BF16, insert
  // FP32→FP16→FP32 round-trip to emulate native per-op memory truncation.
  // The final store to memory performs the real FP16 truncation.
  auto emulateNativePrecision = [&](mlir::Value val, int slotIdx) -> mlir::Value {
    if (!val) return val;
    auto elemType = getElementType(val);
    // Only truncate if the current SSA type is wider than the native output type
    if (!mlir::isa<mlir::FloatType>(elemType) || getFloatBitWidth(elemType) <= 16)
      return val;  // Already FP16 or narrower — no truncation needed
    // Determine native output dtype from the output NDArray
    for (int o = 0; o < slots[slotIdx].wiring.numOutputs; o++) {
      int outIdx = slots[slotIdx].wiring.outputSlotIndices[o];
      if (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots[outIdx]) {
        auto nativeDtype = outputSlots[outIdx]->dataType();
        if (nativeDtype == DataType::HALF || nativeDtype == DataType::BFLOAT16) {
          // Round-trip: FP32 → FP16/BF16 (truncation) → FP32 (re-promote)
          auto narrowType = getMLIRType(builder, nativeDtype);
          val = castTo(builder, loc, val, narrowType);   // truncate
          val = castTo(builder, loc, val, builder.getF32Type());  // re-promote
        }
        break;  // Use first output's type (all outputs typically have the same dtype)
      }
    }
    return val;
  };

  // Every output a later slot in this range reads, and every output this kernel
  // stores, must carry an SSA value once its producing slot has been lowered. A
  // slot that leaves one unset (missing op-table row, missing operand value, a
  // branch without a lowering) was not computed by this kernel, so the module is
  // discarded and the segment runs natively — never a kernel that skips an op.
  std::unordered_set<int> requiredSlotOutputs;
  for (const auto& arg : outputArgs) requiredSlotOutputs.insert(arg.slotIndex);
  for (int s = startSlot; s <= endSlot; s++) {
    for (int inp = 0; inp < slots[s].wiring.numInputs; inp++) {
      requiredSlotOutputs.insert(slots[s].wiring.inputSourceIndices[inp]);
    }
  }
  int pendingLoweredSlot = -1;
  auto lowerSlotLeftOutputUnset = [&](int sIdx) -> int {
    for (int o = 0; o < slots[sIdx].wiring.numOutputs; o++) {
      const int outIdx = slots[sIdx].wiring.outputSlotIndices[o];
      if (!requiredSlotOutputs.count(outIdx)) continue;
      if (normInlineStoredOutputs.count(outIdx)) continue;
      if (ssaValues.find(outIdx) == ssaValues.end()) return outIdx;
    }
    return -1;
  };

  for (int si = startSlot; si <= endSlot; si++, catIdx++) {
    if (pendingLoweredSlot >= 0) {
      const int unsetOut = lowerSlotLeftOutputUnset(pendingLoweredSlot);
      if (unsetOut >= 0) {
        DSP_DIAG_SLOT(FALLBACK, pendingLoweredSlot,
                      "TritonIRBuilder::buildModule: slot %d (%s) produced no value for output slot %d. "
                      "Failing module build so the segment runs natively.",
                      pendingLoweredSlot, slots[pendingLoweredSlot].ident.opName.c_str(), unsetOut);
        result.valid = false;
        return result;
      }
      pendingLoweredSlot = -1;
    }
    auto& slot = slots[si];
    auto cat = categories[catIdx];

    // ── Comprehensive per-slot compile-time diagnostics (JIT path) ──
    if (DSP_DIAG_ENABLED(COMPILE)) {
      auto fmtShpJit = [](const std::vector<LongType>& s) -> std::string {
        std::string r;
        for (size_t i = 0; i < s.size(); i++) { if (i) r += ","; r += std::to_string(s[i]); }
        return r.empty() ? "empty" : r;
      };
      DSP_DIAG(COMPILE, "JIT SLOT[%d] op='%s' cat=%d inputs=%d outputs=%d iArgs=%d tArgs=%d bArgs=%d "
                "identity=%d view=%d fused=%d zeroOut=%d frozen=%d",
                si, slot.ident.opName.c_str(), static_cast<int>(cat),
                slot.wiring.numInputs, slot.wiring.numOutputs,
                slot.args.numIArgs, slot.args.numTArgs, slot.args.numBArgs,
                slot.isIdentityOp() ? 1 : 0, slot.isViewCapableOp() ? 1 : 0,
                slot.isInPlaceFused() ? 1 : 0, slot.needsZeroedOutput() ? 1 : 0,
                slot.frozenConstantSlot() ? 1 : 0);
      for (int inp = 0; inp < slot.wiring.numInputs; inp++) {
        int srcIdx = slot.wiring.inputSourceIndices[inp];
        auto srcShape = resolveShapeLocal(srcIdx);
        // srcIdx is an output-slot index, not a step index: label it with the producing op.
        const char* srcOp = srcIdx < 0 ? "EXT" : "?";
        const int srcStep = dsp::findProducingStepForOutputSlot(slots, totalSlots, srcIdx);
        if (srcStep >= 0) srcOp = slots[srcStep].ident.opName.c_str();
        bool exists = false;
        LongType len = -1;
        if (srcIdx >= 0 && srcIdx < totalOutputSlots && outputSlots && outputSlots[srcIdx]) {
          exists = true; len = outputSlots[srcIdx]->lengthOf();
        } else if (srcIdx < 0) {
          int ei = -(srcIdx + 1);
          if (ei < numExternalInputs && externalInputs && externalInputs[ei]) {
            exists = true; len = externalInputs[ei]->lengthOf();
          }
        }
        DSP_DIAG(COMPILE, "  input[%d] src=%d op='%s' shape=[%s] exists=%d len=%lld",
                  inp, srcIdx, srcOp, fmtShpJit(srcShape).c_str(),
                  exists, (long long)len);
      }
      for (int outp = 0; outp < slot.wiring.numOutputs; outp++) {
        int outIdx = slot.wiring.outputSlotIndices[outp];
        auto outShape = resolveShapeLocal(outIdx);
        DSP_DIAG(COMPILE, "  output[%d] slot=%d shape=[%s]",
                  outp, outIdx, fmtShpJit(outShape).c_str());
      }
      if (slot.args.numIArgs > 0 && slot.args.iArgs) {
        std::string iStr;
        for (int a = 0; a < slot.args.numIArgs && a < 20; a++) {
          if (a) iStr += ","; iStr += std::to_string(slot.args.iArgs[a]);
        }
        if (slot.args.numIArgs > 20) iStr += "...";
        DSP_DIAG(COMPILE, "  iArgs=[%s] (%d)", iStr.c_str(), slot.args.numIArgs);
      }
      if (slot.args.numTArgs > 0 && slot.args.tArgs) {
        char tBuf[256] = {0};
        int toff = 0;
        for (int a = 0; a < slot.args.numTArgs && a < 10 && toff < 240; a++) {
          toff += snprintf(tBuf + toff, sizeof(tBuf) - toff, "%s%.6g", a > 0 ? "," : "", slot.args.tArgs[a]);
        }
        DSP_DIAG(COMPILE, "  tArgs=[%s] (%d)", tBuf, slot.args.numTArgs);
      }
    }

    // Every slot of the range is lowered or the module is discarded: a mappable op
    // with no op-table row has no lowering here, so skipping it would ship a kernel
    // that never computes it. Frozen slots are loaded from their buffers, not lowered.
    pendingLoweredSlot = si;
    auto it = opTable.find(slot.ident.opName);
    if (it == opTable.end()) {
      if (slot.frozenConstantSlot() && lowerSlotLeftOutputUnset(si) < 0) continue;
      DSP_DIAG_SLOT(FALLBACK, si,
                    "TritonIRBuilder::buildModule: op '%s' at slot %d has no Triton op-table row. "
                    "Failing module build so the segment runs natively.",
                    slot.ident.opName.c_str(), si);
      result.valid = false;
      return result;
    }
    const auto& mapping = it->second;
    opsEmitted++;

    // Frozen constant slots: their output SSA values were already populated
    // by tt.load from the input args (the GPU buffer holds the correct warmup
    // value). Skip recomputation entirely — downstream ops will use the loaded
    // values via ssaValues[].
    if (slot.frozenConstantSlot()) {
      // Verify SSA values are available for all outputs (set by tt.load loop above)
      bool allSet = true;
      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        if (ssaValues.find(slot.wiring.outputSlotIndices[o]) == ssaValues.end()) {
          allSet = false;
          break;
        }
      }
      if (allSet) continue;
      // If SSA values are missing (frozen output not in inputArgs), this is a
      // compilation bug — the frozen constant should have been included in the
      // kernel's input argument list. Fail the entire module build so the segment
      // compilation path detects the failure and prevents execution with a broken
      // kernel (which would cause KERNEL_FAILURE at runtime).
      DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: frozen slot %d (%s) has missing SSA values — "
                    "compilation BUG (frozen constant not in inputArgs). Failing module build.",
                    si, slot.ident.opName.c_str());
      return result;  // valid = false; frees the owned context
    }

    if (cat == TritonOpCategory::BINARY_ELEMENTWISE) {
      // Binary: needs two inputs. The scalar-exponent pow is the separate UNARY
      // "pow" row, so a BINARY slot with fewer inputs has no exact lowering:
      // fail the module build so the segment runs natively.
      if (slot.wiring.numInputs < 2) {
        DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: binary op '%s' at slot %d has < 2 inputs — "
                      "failing module build",
                  slot.ident.opName.c_str(), si);
        return result;  // valid = false; frees the owned context
      }

      int lhsSrc = slot.wiring.inputSourceIndices[0];
      int rhsSrc = slot.wiring.inputSourceIndices[1];

      auto lhsIt = ssaValues.find(lhsSrc);
      auto rhsIt = ssaValues.find(rhsSrc);

      if (lhsIt == ssaValues.end() || rhsIt == ssaValues.end()) {
        DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: missing SSA value for binary op '%s' at slot %d "
                  "(lhs=%d:%s, rhs=%d:%s)",
                  slot.ident.opName.c_str(), si,
                  lhsSrc, lhsIt != ssaValues.end() ? "found" : "MISSING",
                  rhsSrc, rhsIt != ssaValues.end() ? "found" : "MISSING");
        continue;
      }

      auto opResult = emitBinaryElementwise(builder, loc, mapping, slot, lhsIt->second, rhsIt->second,
                                            resolveDtypeLocal(slot.wiring.inputSourceIndices[0]));
      opResult = emulateNativePrecision(opResult, si);

      // Store result SSA value for each output slot
      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        ssaValues[slot.wiring.outputSlotIndices[o]] = opResult;
      }

    } else if (cat == TritonOpCategory::UNARY_ELEMENTWISE) {
      // Unary: needs one input
      if (slot.wiring.numInputs < 1) {
        DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: unary op '%s' at slot %d has no inputs",
                  slot.ident.opName.c_str(), si);
        continue;
      }

      int inputSrc = slot.wiring.inputSourceIndices[0];
      auto inputIt = ssaValues.find(inputSrc);
      if (inputIt == ssaValues.end()) {
        DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: missing SSA value for unary op '%s' at slot %d (src=%d)",
                  slot.ident.opName.c_str(), si, inputSrc);
        continue;
      }

      mlir::Value opResult;
      if (isClipByValueSlot(slot)) {
        // Both clip_by_value calling conventions (and the legacy ClipByValue transform) with the native bound contract
        // (emitNativeClipByValue). A form that cannot be expressed exactly fails the
        // module build so the segment runs natively — never a different clip.
        auto dtypeOf = [&](int src) -> DataType {
          if (auto* arr = resolveArr(src)) return arr->dataType();
          auto argIt = slotToArgIdx.find(src);
          return argIt != slotToArgIdx.end() ? result.args[argIt->second].dtype : DataType::UNKNOWN;
        };
        const DataType xDtype = dtypeOf(inputSrc);
        mlir::Type xStorageType;
        if (xDtype != DataType::UNKNOWN) xStorageType = getMLIRType(builder, xDtype);
        std::string reason;
        opResult = emitClipByValueSlot(builder, loc, slots, startSlot, endSlot, si, inputIt->second,
                                       xDtype, xStorageType, getSlotArgPtr, dtypeOf,
                                       getSlotElementCount, reason);
        if (!opResult) {
          DSP_DIAG_SLOT(FALLBACK, si,
                        "TritonIRBuilder::buildModule: clip_by_value at slot %d cannot be lowered with "
                        "native semantics (%s). Failing module build.",
                        si, reason.c_str());
          result.valid = false;
          return result;
        }
      } else {
        opResult = emitUnaryElementwise(builder, loc, mapping, slot, inputIt->second, blockSize);
      }
      opResult = emulateNativePrecision(opResult, si);

      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        ssaValues[slot.wiring.outputSlotIndices[o]] = opResult;
      }

    } else if (cat == TritonOpCategory::COMPARISON) {
      // Comparison: produces bool tensor from 2 inputs or 1 input + scalar tArg
      if (slot.wiring.numInputs < 1) {
        DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: comparison op '%s' at slot %d has no inputs",
                  slot.ident.opName.c_str(), si);
        continue;
      }
      int lhsSrc = slot.wiring.inputSourceIndices[0];
      auto lhsIt = ssaValues.find(lhsSrc);
      if (lhsIt == ssaValues.end()) {
        DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: missing SSA value for comparison op '%s' at slot %d",
                  slot.ident.opName.c_str(), si);
        continue;
      }

      mlir::Value opResult;
      if (slot.wiring.numInputs >= 2) {
        // Standard 2-input comparison
        int rhsSrc = slot.wiring.inputSourceIndices[1];
        auto rhsIt = ssaValues.find(rhsSrc);
        if (rhsIt == ssaValues.end()) {
          DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: missing SSA value for comparison op '%s' at slot %d",
                    slot.ident.opName.c_str(), si);
          continue;
        }
        opResult = emitComparisonOp(builder, loc, slot.ident.opName, lhsIt->second, rhsIt->second, blockSize);
      } else if (slot.args.numTArgs > 0 && slot.args.tArgs) {
        // Scalar comparison: second operand comes from tArgs[0]
        auto lhsTensorType = mlir::cast<mlir::RankedTensorType>(lhsIt->second.getType());
        auto lhsElemType = lhsTensorType.getElementType();
        double scalarVal = slot.args.tArgs[0];
        mlir::Value rhsSplat;
        if (mlir::isa<mlir::FloatType>(lhsElemType)) {
          rhsSplat = splatConstantF32(builder, loc, lhsTensorType, static_cast<float>(scalarVal));
        } else {
          rhsSplat = splatConstantI32(builder, loc, lhsTensorType, static_cast<int>(scalarVal));
        }
        opResult = emitComparisonOp(builder, loc, slot.ident.opName, lhsIt->second, rhsSplat, blockSize);
      } else {
        DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: scalar comparison op '%s' at slot %d has no tArgs",
                  slot.ident.opName.c_str(), si);
        continue;
      }
      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        ssaValues[slot.wiring.outputSlotIndices[o]] = opResult;
      }

    } else if (cat == TritonOpCategory::LOGICAL) {
      // Logical: 1 or 2 inputs depending on op
      if (slot.wiring.numInputs < 1) {
        DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: logical op '%s' at slot %d has no inputs",
                  slot.ident.opName.c_str(), si);
        continue;
      }
      int lhsSrc = slot.wiring.inputSourceIndices[0];
      auto lhsIt = ssaValues.find(lhsSrc);
      if (lhsIt == ssaValues.end()) {
        DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: missing SSA value for logical op '%s' at slot %d",
                  slot.ident.opName.c_str(), si);
        continue;
      }
      // For NOT ops, rhs is unused (emitLogicalOp handles it internally)
      mlir::Value rhsVal = lhsIt->second;  // dummy for unary
      if (slot.wiring.numInputs >= 2) {
        int rhsSrc = slot.wiring.inputSourceIndices[1];
        auto rhsIt = ssaValues.find(rhsSrc);
        if (rhsIt != ssaValues.end()) rhsVal = rhsIt->second;
      }
      auto opResult = emitLogicalOp(builder, loc, slot.ident.opName, lhsIt->second, rhsVal, blockSize);
      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        ssaValues[slot.wiring.outputSlotIndices[o]] = opResult;
      }

    } else if (cat == TritonOpCategory::TERNARY) {
      // Ternary: where/select needs 3 inputs (condition, true_val, false_val)
      if (slot.wiring.numInputs < 3) {
        DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: ternary op '%s' at slot %d has < 3 inputs",
                  slot.ident.opName.c_str(), si);
        continue;
      }
      int condSrc = slot.wiring.inputSourceIndices[0];
      int trueSrc = slot.wiring.inputSourceIndices[1];
      int falseSrc = slot.wiring.inputSourceIndices[2];
      auto condIt = ssaValues.find(condSrc);
      auto trueIt = ssaValues.find(trueSrc);
      auto falseIt = ssaValues.find(falseSrc);
      if (condIt == ssaValues.end() || trueIt == ssaValues.end() || falseIt == ssaValues.end()) {
        DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: missing SSA value for ternary op '%s' at slot %d",
                  slot.ident.opName.c_str(), si);
        continue;
      }
      auto opResult = emitTernaryOp(builder, loc, condIt->second, trueIt->second, falseIt->second, blockSize);
      opResult = emulateNativePrecision(opResult, si);
      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        ssaValues[slot.wiring.outputSlotIndices[o]] = opResult;
      }

    } else if (cat == TritonOpCategory::IDENTITY) {
      // Identity/assign: SSA value forwarding, no IR op needed
      if (slot.wiring.numInputs < 1) {
        DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: identity op '%s' at slot %d has no inputs",
                  slot.ident.opName.c_str(), si);
        continue;
      }
      // For assign(target, source): output = source = input[1]
      // For identity(x): output = x = input[0]
      // For broadcast_to(data, shape): output = data = input[0]
      int inputIdx;
      if (slot.ident.opName == "broadcast_to") {
        inputIdx = 0;  // forward data tensor, not shape tensor
      } else {
        inputIdx = (slot.wiring.numInputs >= 2) ? 1 : 0;
      }
      int inputSrc = slot.wiring.inputSourceIndices[inputIdx];
      auto inputIt = ssaValues.find(inputSrc);
      if (inputIt == ssaValues.end()) {
        DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: missing SSA value for identity op '%s' at slot %d",
                  slot.ident.opName.c_str(), si);
        continue;
      }
      // Forward the SSA value directly — no computation needed
      DSP_DIAG_SLOT(COMPILE, si, "TritonIRBuilder: IDENTITY op '%s' at slot %d: numInputs=%d inputIdx=%d inputSrc=%d → forwarded to %d output(s)",
                slot.ident.opName.c_str(), si, slot.wiring.numInputs, inputIdx, inputSrc, slot.wiring.numOutputs);
      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        ssaValues[slot.wiring.outputSlotIndices[o]] = inputIt->second;
      }

    } else if (cat == TritonOpCategory::CAST) {
      // Cast: type conversion using the castTo() helper
      if (slot.wiring.numInputs < 1) {
        DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: cast op '%s' at slot %d has no inputs",
                  slot.ident.opName.c_str(), si);
        continue;
      }
      int inputSrc = slot.wiring.inputSourceIndices[0];
      auto inputIt = ssaValues.find(inputSrc);
      if (inputIt == ssaValues.end()) {
        DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: missing SSA value for cast op '%s' at slot %d",
                  slot.ident.opName.c_str(), si);
        continue;
      }
      // If cast elimination marked this as identity, forward the SSA value
      // without computing the cast (consistent with slot-by-slot identity path).
      if (slot.isIdentityOp()) {
        for (int o = 0; o < slot.wiring.numOutputs; o++) {
          ssaValues[slot.wiring.outputSlotIndices[o]] = inputIt->second;
        }
      } else {
        // Determine target type from the output slot's dtype.
        // Priority: dArgs[0] > iArgs[0] > output slot dtype.
        // Cast ops in libnd4j store the target dtype in iArgs[0] as an integer.
        // dArgs (extraTypes) may or may not be populated depending on the model format.
        // resolveDtypeLocal is the last resort but can return FLOAT32 (wrong) when
        // the output slot belongs to a view-capable op with no pre-allocated array.
        DataType targetDtype = FLOAT32;  // default
        if (slot.args.numDArgs > 0 && slot.args.dArgs) {
          targetDtype = slot.args.dArgs[0];
        } else if (slot.args.numIArgs > 0 && slot.args.iArgs) {
          // Cast ops store the target dtype in iArgs[0]
          targetDtype = static_cast<DataType>(slot.args.iArgs[0]);
        } else if (slot.wiring.numOutputs > 0) {
          int outIdx = slot.wiring.outputSlotIndices[0];
          targetDtype = resolveDtypeLocal(outIdx);
        }
        DSP_DIAG_SLOT(COMPILE, si, "TritonIRBuilder: cast at slot %d: numDArgs=%d numIArgs=%d targetDtype=%d (%s)",
                  si, slot.args.numDArgs, slot.args.numIArgs, (int)targetDtype,
                  DataTypeUtils::asString(targetDtype).c_str());
        auto targetElemType = getMLIRType(builder, targetDtype);
        auto opResult = emitDtypeCast(builder, loc, inputIt->second, targetElemType,
                                      resolveDtypeLocal(inputSrc), targetDtype);
        for (int o = 0; o < slot.wiring.numOutputs; o++) {
          ssaValues[slot.wiring.outputSlotIndices[o]] = opResult;
        }
      }

    } else if (cat == TritonOpCategory::REDUCTION) {
      // Segmented reduction: for each output element, accumulate over the reduction axis.
      // Unlike elementwise ops, reduction changes tensor size, so we can't use the SSA value
      // (which was loaded using output offsets). Instead, directly load from input buffer.
      if (slot.wiring.numInputs < 1) {
        DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: reduction op '%s' at slot %d has no inputs. "
                      "Failing module build.", slot.ident.opName.c_str(), si);
        result.valid = false;
        return result;
      }
      int inputSrc = slot.wiring.inputSourceIndices[0];

      // Resolve input shape
      auto inputShape = resolveShapeLocal(inputSrc);
      int inputRank = static_cast<int>(inputShape.size());
      if (inputRank == 0) {
        DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: reduction op '%s' has no input shape info. "
                      "Failing module build.", slot.ident.opName.c_str());
        result.valid = false;
        return result;
      }
      std::vector<int> inputReductionAxes;
      bool axesFromInput = false;
      std::string axesReason;
      if (!resolveReductionAxesInput(slot, inputRank, getSlotAxesArray, inputReductionAxes,
                                     axesFromInput, axesReason)) {
        DSP_DIAG_SLOT(FALLBACK, si,
                      "TritonIRBuilder: reduction op '%s' at slot %d: %s. Failing module build.",
                      slot.ident.opName.c_str(), si, axesReason.c_str());
        result.valid = false;
        return result;
      }
      const OrderedReductionLayout reductionLayout =
          buildOrderedReductionLayout(inputShape, slot, axesFromInput ? &inputReductionAxes : nullptr);
      if (!reductionLayout.valid) {
        DSP_DIAG_SLOT(FALLBACK, si,
                      "TritonIRBuilder: reduction op '%s' at slot %d has invalid axes/shape",
                      slot.ident.opName.c_str(), si);
        result.valid = false;
        return result;
      }
      const int reductionSize = reductionLayout.reductionSize;
      const int nOutputElements = reductionLayout.outputLength;
      DSP_DIAG_SLOT(COMPILE, si,
                    "TritonIRBuilder: reduction slot %d uses %d axes, reductionSize=%d, outputLength=%d",
                    si, static_cast<int>(reductionLayout.reductionAxes.size()),
                    reductionSize, nOutputElements);

      // Find the input arg for this input source.
      // If the input is an internal intermediate with a forced output buffer
      // (reductionInputSlots), store the SSA value to the buffer first.
      auto inputArgIt = slotToArgIdx.find(inputSrc);
      if (inputArgIt == slotToArgIdx.end()) {
        DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: reduction input slot %d not found in kernel args — cannot "
                      "compile segmented reduction. Failing module build.", inputSrc);
        result.valid = false;
        return result;
      }
      // If this is a reduction input slot (internal intermediate forced to have a buffer),
      // store the SSA value to the buffer NOW so we can load from it with proper offsets
      if (reductionInputSlots.count(inputSrc)) {
        auto ssaIt = ssaValues.find(inputSrc);
        if (ssaIt != ssaValues.end()) {
          int midArgIdx = inputArgIt->second;
          auto midFuncArg = getBufferArg(midArgIdx);
          // Derive pointer type from actual function arg (consistent with load side)
          auto midPtrType = mlir::cast<mlir::triton::PointerType>(midFuncArg.getType());
          auto midElemType = midPtrType.getPointeeType();
          auto midPtrTensorType = mlir::RankedTensorType::get({blockSize}, midPtrType);
          auto midSplatPtr = builder.create<mlir::triton::SplatOp>(loc, midPtrTensorType, midFuncArg);
          auto midPtrs = builder.create<mlir::triton::AddPtrOp>(loc, midPtrTensorType, midSplatPtr, offsets);
          mlir::Value midStoreVal = castTo(builder, loc, ssaIt->second, midElemType);

          // Per-buffer mask: the reduction input buffer may be SMALLER than the global
          // n_elements (e.g., cast output [2] in a kernel with n_elements=64). Using the
          // global mask would write past the buffer boundary, corrupting adjacent memory.
          mlir::Value midStoreMask = mask;  // default: global mask
          LongType midBufElements = 1;
          auto& midArg = result.args[midArgIdx];
          for (auto d : midArg.shape) midBufElements *= d;
          if (!midArg.shape.empty() && midBufElements > 0 &&
              midBufElements < static_cast<LongType>(maxOutputElements)) {
            auto midN = builder.create<mlir::arith::ConstantIntOp>(
                loc, static_cast<int>(std::min(midBufElements, static_cast<LongType>(2147483647))), 32);
            auto splatMidN = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, midN);
            midStoreMask = builder.create<mlir::arith::CmpIOp>(
                loc, mlir::arith::CmpIPredicate::slt, offsets, splatMidN);
            DSP_DIAG_SLOT(COMPILE, si, "TritonIRBuilder: reduction input slot %d: per-buffer mask (%lld elems vs %lld global)",
                      inputSrc, (long long)midBufElements, (long long)maxOutputElements);
          }
          builder.create<mlir::triton::StoreOp>(loc, midPtrs, midStoreVal, midStoreMask,
              mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL);
          DSP_DIAG_SLOT(COMPILE, si, "TritonIRBuilder: stored reduction input slot %d to buffer for segmented reduction", inputSrc);
          // Memory fence + block barrier to ensure all threads' stores are visible
          // before any thread loads from the buffer for reduction.
          // tt.elementwise_inline_asm with a tensor input runs the ASM on all threads,
          // which is required for bar.sync 0 to not deadlock.
          // "=r,r" declares one output register (per thread) and one input register.
          {
            auto dummyTensorType = mlir::RankedTensorType::get({blockSize}, builder.getI32Type());
            auto dummyZero = builder.create<mlir::arith::ConstantIntOp>(loc, 0, 32);
            auto dummyTensor = builder.create<mlir::triton::SplatOp>(loc, dummyTensorType, dummyZero);
            builder.create<mlir::triton::ElementwiseInlineAsmOp>(
                loc, mlir::TypeRange{dummyTensorType},
                "membar.gl; bar.sync 0; mov.b32 $0, $1;",
                "=r,r", /*isPure=*/false,
                /*pack=*/1, mlir::ValueRange{dummyTensor});
          }
        }
      }
      int argIdx = inputArgIt->second;
      auto inputPtrArg = getBufferArg(argIdx);

      // Derive pointer/element types from the ACTUAL function arg type, NOT from
      // result.args[argIdx].dtype which can disagree with the function signature
      // (e.g., when the output slot's live array has been released and dtype
      // resolution falls back to a different source).
      auto ptrType = mlir::cast<mlir::triton::PointerType>(inputPtrArg.getType());
      auto elemType = ptrType.getPointeeType();
      auto f32Type = builder.getF32Type();
      auto f32TensorType = mlir::RankedTensorType::get({blockSize}, f32Type);
      auto ptrTensorType = mlir::RankedTensorType::get({blockSize}, ptrType);

      // Segmented reduction: for each output offset i (from the block's offsets vector),
      // accumulate: acc = identity_val; for k=0..reductionSize-1:
      // acc = combine(acc, input[inputOffset(i, k)]). inputOffset unravels
      // compact output coordinates and every normalized reduction axis.

      // Classify the reduction algorithm. Unsupported kinds must not fall
      // through to a plain sum — invalidate the module for native fallback.
      const OrderedReductionSpec redSpec = classifyOrderedReduction(slot);
      if (redSpec.kind == OrderedReductionKind::UNSUPPORTED) {
        DSP_DIAG_SLOT(FALLBACK, si,
                  "TritonIRBuilder: reduction op '%s' at slot %d has no ordered-reduction "
                  "algorithm — invalidating module for native fallback",
                  slot.ident.opName.c_str(), si);
        result.valid = false;
        return result;
      }

      auto splatPtr =
          builder.create<mlir::triton::SplatOp>(loc, ptrTensorType, inputPtrArg);
      auto reductionOutputLength = builder.create<mlir::arith::ConstantIntOp>(
          loc, nOutputElements, 32);
      auto reductionOutputLengthSplat = builder.create<mlir::triton::SplatOp>(
          loc, i32TensorType, reductionOutputLength);
      auto reductionOutputMask = builder.create<mlir::arith::CmpIOp>(
          loc, mlir::arith::CmpIPredicate::slt, offsets,
          reductionOutputLengthSplat);
      auto loadValueAtK = [&](mlir::Value k) -> mlir::Value {
        // Compute the input flat offset for each compact output position and
        // flattened coordinate across every reduced axis.
        mlir::Value inputOffset =
            splatConstantI32(builder, loc, i32TensorType, 0);
        mlir::Value rem = offsets;
        for (size_t outDim = 0;
             outDim < reductionLayout.nonReductionAxes.size(); outDim++) {
          const int inputDim = reductionLayout.nonReductionAxes[outDim];
          auto outStride = splatConstantI32(
              builder, loc, i32TensorType,
              reductionLayout.outputStrides[outDim]);
          auto coord = builder.create<mlir::arith::DivSIOp>(
              loc, rem, outStride);
          if (outDim + 1 < reductionLayout.nonReductionAxes.size()) {
            rem = builder.create<mlir::arith::RemSIOp>(loc, rem, outStride);
          }
          auto inputStride = splatConstantI32(
              builder, loc, i32TensorType,
              reductionLayout.inputStrides[inputDim]);
          auto contribution = builder.create<mlir::arith::MulIOp>(
              loc, coord, inputStride);
          inputOffset = builder.create<mlir::arith::AddIOp>(
              loc, inputOffset, contribution);
        }
        inputOffset = builder.create<mlir::arith::AddIOp>(
            loc, inputOffset,
            reductionLayout.reductionOffset(builder, loc, k, i32TensorType));

        auto ptrs = builder.create<mlir::triton::AddPtrOp>(
            loc, ptrTensorType, splatPtr, inputOffset);
        auto loaded = builder.create<mlir::triton::LoadOp>(
            loc, ptrs.getResult(), reductionOutputMask.getResult(), mlir::Value(),
            mlir::triton::CacheModifier::NONE,
            mlir::triton::EvictionPolicy::NORMAL, false);
        return castTo(builder, loc, loaded, f32Type);
      };

      mlir::Value acc = emitOrderedReductionValue(
          builder, loc, f32TensorType, i32TensorType, nOutputElements,
          reductionSize, redSpec, loadValueAtK);

      // Cast back to output element type
      auto outSlotIdx = slot.wiring.outputSlotIndices[0];
      auto outDtype = resolveDtypeLocal(outSlotIdx);
      auto outElemType = getMLIRType(builder, outDtype);
      mlir::Value opResult = castTo(builder, loc, acc, outElemType);

      // Ensure result is a tensor (should be, since acc was a tensor)
      if (!mlir::isa<mlir::RankedTensorType>(opResult.getType())) {
        auto splatTy = mlir::RankedTensorType::get({blockSize}, opResult.getType());
        opResult = builder.create<mlir::triton::SplatOp>(loc, splatTy, opResult);
      }

      // Broadcast expansion: only needed when downstream fused ops consume the result
      // at input-sized offsets. For standalone reduction (no downstream consumer), the
      // output-indexed result is stored directly and no broadcast is needed.
      int nInputElements = 1;
      for (auto d : inputShape) nInputElements *= static_cast<int>(d);

      bool hasDownstreamConsumer = false;
      for (int si2 = si + 1; si2 <= endSlot; si2++) {
        for (int inp2 = 0; inp2 < slots[si2].wiring.numInputs; inp2++) {
          for (int o = 0; o < slot.wiring.numOutputs; o++) {
            if (slots[si2].wiring.inputSourceIndices[inp2] == slot.wiring.outputSlotIndices[o])
              hasDownstreamConsumer = true;
          }
        }
      }
      if (hasDownstreamConsumer && nInputElements > nOutputElements && nOutputElements > 0) {
        // Re-compute with input-indexed offsets using the same native tree.
        auto nInputConst =
            builder.create<mlir::arith::ConstantIntOp>(loc, nInputElements, 32);
        auto splatNInput = builder.create<mlir::triton::SplatOp>(
            loc, i32TensorType, nInputConst);
        auto inputMask = builder.create<mlir::arith::CmpIOp>(
            loc, mlir::arith::CmpIPredicate::slt, offsets, splatNInput);
        auto splatPtr2 =
            builder.create<mlir::triton::SplatOp>(loc, ptrTensorType, inputPtrArg);

        auto loadBroadcastValueAtK = [&](mlir::Value k) -> mlir::Value {
          mlir::Value inputOff =
              splatConstantI32(builder, loc, i32TensorType, 0);
          for (int inputDim : reductionLayout.nonReductionAxes) {
            auto inputStride = splatConstantI32(
                builder, loc, i32TensorType,
                reductionLayout.inputStrides[inputDim]);
            mlir::Value coord = builder.create<mlir::arith::DivSIOp>(
                loc, offsets, inputStride);
            auto dimSize = splatConstantI32(
                builder, loc, i32TensorType,
                static_cast<int>(inputShape[inputDim]));
            coord = builder.create<mlir::arith::RemSIOp>(loc, coord, dimSize);
            auto contribution = builder.create<mlir::arith::MulIOp>(
                loc, coord, inputStride);
            inputOff = builder.create<mlir::arith::AddIOp>(
                loc, inputOff, contribution);
          }
          inputOff = builder.create<mlir::arith::AddIOp>(
              loc, inputOff,
              reductionLayout.reductionOffset(builder, loc, k, i32TensorType));
          auto ptrs2 = builder.create<mlir::triton::AddPtrOp>(
              loc, ptrTensorType, splatPtr2, inputOff);
          auto loaded2 = builder.create<mlir::triton::LoadOp>(
              loc, ptrs2.getResult(), inputMask.getResult(), mlir::Value(),
              mlir::triton::CacheModifier::NONE,
              mlir::triton::EvictionPolicy::NORMAL, false);
          return castTo(builder, loc, loaded2, f32Type);
        };

        mlir::Value broadcastAcc = emitOrderedReductionValue(
            builder, loc, f32TensorType, i32TensorType, nOutputElements,
            reductionSize, redSpec, loadBroadcastValueAtK);
        opResult = castTo(builder, loc, broadcastAcc, outElemType);
        if (!mlir::isa<mlir::RankedTensorType>(opResult.getType())) {
          auto splatTy = mlir::RankedTensorType::get({blockSize}, opResult.getType());
          opResult = builder.create<mlir::triton::SplatOp>(loc, splatTy, opResult);
        }
      }

      opResult = emulateNativePrecision(opResult, si);
      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        ssaValues[slot.wiring.outputSlotIndices[o]] = opResult;
      }

    } else if (cat == TritonOpCategory::NORMALIZATION) {
      // Normalization: load input with actual shape (not flattened), call emitNormalizationOp
      if (slot.wiring.numInputs < 1) {
        DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: normalization op '%s' at slot %d has no inputs",
                  slot.ident.opName.c_str(), si);
        continue;
      }
      int inputSrc = slot.wiring.inputSourceIndices[0];
      mlir::Value inputValue;
      mlir::RankedTensorType inputTensorType;
      
      // Get actual input shape for proper normalization semantics
      auto inputShape = resolveShapeLocal(inputSrc);
      if (inputShape.empty()) {
        DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: cannot resolve shape for normalization input at slot %d", si);
        continue;
      }
      
      // Compute total elements in the actual tensor
      int64_t actualNumElements = 1;
      std::vector<int64_t> actualShape64;
      for (auto d : inputShape) {
        actualShape64.push_back(static_cast<int64_t>(d));
        actualNumElements *= static_cast<int64_t>(d);
      }
      
      // For normalization, logical row length is the product of normalized axes.
      // normLogicalRowLen is set at grid-computation time and reflects multi-axis
      // layer_norm (e.g. axes {1,2,3} → rowLen = ch*H*W, not just last dim).
      // Fall back to last dimension for single-axis ops like rms_norm/softmax.
      int64_t logicalRowLen = (normLogicalRowLen > 0) ? normLogicalRowLen : actualShape64.back();
      int64_t numRows = (logicalRowLen > 0) ? actualNumElements / logicalRowLen : 1;
      // Pad row length to next power of 2 for Triton make_range requirement
      int64_t paddedRowLen = 1;
      while (paddedRowLen < logicalRowLen) paddedRowLen *= 2;

      // For multi-row normalization: compute row offset = pid * logicalRowLen
      // Each block processes one row; pid selects which row.
      mlir::Value normRowOffset;
      if (normMultiRow) {
        auto rowLenVal = builder.create<mlir::arith::ConstantIntOp>(loc, normLogicalRowLen, 32);
        normRowOffset = builder.create<mlir::arith::MulIOp>(loc, pid, rowLenVal);
      }

      // Helper: add row offset to padded range for multi-row addressing
      // Input data is contiguous: row i starts at ptr + i * logicalRowLen
      auto makeRowOffsetRange = [&](mlir::Value paddedRange) -> mlir::Value {
        if (!normMultiRow) return paddedRange;
        auto splatOffset = builder.create<mlir::triton::SplatOp>(loc,
            paddedRange.getType(), normRowOffset);
        return builder.create<mlir::arith::AddIOp>(loc, paddedRange, splatOffset);
      };

      // For normalization, ALWAYS load external inputs directly from buffer with actual shape
      // (SSA values from preloading are flattened to blockSize, which breaks reduction semantics)
      
      if (inputSrc < 0) {
        // External input - load with ACTUAL shape, not flattened (bypass SSA cache)
        int extIdx = -(inputSrc + 1);
        if (extIdx >= numExternalInputs || !externalInputs[extIdx]) {
          DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: missing external input %d for normalization op '%s' at slot %d",
                    extIdx, slot.ident.opName.c_str(), si);
          continue;
        }
        // Find the arg for this external input
        auto extArgIt = std::find_if(result.args.begin(), result.args.end(),
            [inputSrc](const TritonKernelArg& arg) {
                return arg.slotIndex == inputSrc && !arg.isOutput;
            });
        if (extArgIt == result.args.end()) {
          DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: external input %d not in result.args for normalization op '%s' at slot %d",
                    inputSrc, slot.ident.opName.c_str(), si);
          continue;
        }
        int argIdx = extArgIt - result.args.begin();
        auto bufferArg = getBufferArg(argIdx);
        if (!bufferArg) {
          DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: null bufferArg for external input %d in normalization op '%s' at slot %d",
                    inputSrc, slot.ident.opName.c_str(), si);
          continue;
        }
        // Load with padded tensor shape (power of 2 for Triton make_range)
        auto elemType = getMLIRType(builder, externalInputs[extIdx]->dataType());
        auto ptrType = mlir::cast<mlir::triton::PointerType>(bufferArg.getType());

        // Create offsets for padded row size (power of 2)
        auto paddedRange = builder.create<mlir::triton::MakeRangeOp>(loc,
            mlir::RankedTensorType::get({paddedRowLen}, builder.getI32Type()), 0, paddedRowLen);
        // For multi-row: add row offset so each block reads the correct row
        auto rowOffsetRange = makeRowOffsetRange(paddedRange);
        auto paddedPtrTensorType = mlir::RankedTensorType::get({paddedRowLen}, ptrType);
        auto splatPtr = builder.create<mlir::triton::SplatOp>(loc, paddedPtrTensorType, bufferArg);
        auto ptrs = builder.create<mlir::triton::AddPtrOp>(loc, paddedPtrTensorType, splatPtr, rowOffsetRange);

        // Create mask for actual row length (not padded)
        auto rowLenConst = builder.create<mlir::arith::ConstantIntOp>(loc, logicalRowLen, 32);
        auto splatRowLen = builder.create<mlir::triton::SplatOp>(loc,
            mlir::RankedTensorType::get({paddedRowLen}, builder.getI32Type()), rowLenConst);
        auto fullMask = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, paddedRange, splatRowLen);

        inputValue = builder.create<mlir::triton::LoadOp>(loc, ptrs.getResult(), fullMask,
            builder.create<mlir::triton::SplatOp>(loc,
                mlir::RankedTensorType::get({paddedRowLen}, elemType),
                builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(elemType, 0.0))).getResult(),
            mlir::triton::CacheModifier::NONE,
            mlir::triton::EvictionPolicy::NORMAL, false);
        inputTensorType = mlir::RankedTensorType::get({paddedRowLen}, elemType);

        // Update SSA cache with correctly-shaped value for downstream consumers
        ssaValues[inputSrc] = inputValue;
      } else {
        // Internal cross-section input - load directly from its kernel arg buffer.
        // Preloading is disabled for normalization leaves, so this value may not
        // exist in ssaValues even though it is present as an input arg.
        // Find the buffer arg for this internal input
        auto intArgIt = std::find_if(result.args.begin(), result.args.end(),
            [inputSrc](const TritonKernelArg& arg) {
                return arg.slotIndex == inputSrc && !arg.isOutput;
            });
        if (intArgIt == result.args.end()) {
          DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: missing buffer arg for normalization internal input %d", inputSrc);
          continue;
        }
        int intArgIdx = intArgIt - result.args.begin();
        auto intBufferArg = getBufferArg(intArgIdx);
        if (!intBufferArg) {
          DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder: null bufferArg for normalization internal input %d", inputSrc);
          continue;
        }
        // Load with padded tensor shape (power of 2 for Triton make_range)
        auto ptrType = mlir::cast<mlir::triton::PointerType>(intBufferArg.getType());
        auto elemType = ptrType.getPointeeType();

        // Create offsets for padded row size (power of 2)
        auto paddedRange = builder.create<mlir::triton::MakeRangeOp>(loc,
            mlir::RankedTensorType::get({paddedRowLen}, builder.getI32Type()), 0, paddedRowLen);
        // For multi-row: add row offset so each block reads the correct row
        auto rowOffsetRange = makeRowOffsetRange(paddedRange);
        auto paddedPtrTensorType = mlir::RankedTensorType::get({paddedRowLen}, ptrType);
        auto splatPtr = builder.create<mlir::triton::SplatOp>(loc, paddedPtrTensorType, intBufferArg);
        auto ptrs = builder.create<mlir::triton::AddPtrOp>(loc, paddedPtrTensorType, splatPtr, rowOffsetRange);

        // Create mask for actual row length (not padded)
        auto rowLenConst = builder.create<mlir::arith::ConstantIntOp>(loc, logicalRowLen, 32);
        auto splatRowLen = builder.create<mlir::triton::SplatOp>(loc,
            mlir::RankedTensorType::get({paddedRowLen}, builder.getI32Type()), rowLenConst);
        auto fullMask = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, paddedRange, splatRowLen);

        inputValue = builder.create<mlir::triton::LoadOp>(loc, ptrs.getResult(), fullMask,
            builder.create<mlir::triton::SplatOp>(loc, 
                mlir::RankedTensorType::get({paddedRowLen}, elemType),
                builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(elemType, 0.0))).getResult(),
            mlir::triton::CacheModifier::NONE,
            mlir::triton::EvictionPolicy::NORMAL, false);
        inputTensorType = mlir::RankedTensorType::get({paddedRowLen}, elemType);
        
        // Update SSA cache with correctly-shaped value
        ssaValues[inputSrc] = inputValue;
      }

      // Compute normalization axis (last dimension)
      int axis = inputTensorType.getRank() - 1;
      if (axis < 0) axis = 0;

      auto outSlotIdx = slot.wiring.outputSlotIndices[0];
      mlir::RankedTensorType outputType;
      {
        auto outShape = resolveShapeLocal(outSlotIdx);
        if (!outShape.empty()) {
          auto elemType = getElementType(inputValue);
          std::vector<int64_t> outShape64;
          for (auto d : outShape) outShape64.push_back(static_cast<int64_t>(d));
          outputType = mlir::RankedTensorType::get(outShape64, elemType);
        }
      }
      const std::string normKey = tritonOpKey(slot);
      {
        const bool isSkipRms = normKey == "skip_rms_norm";
        auto operandType = [&](int pos) {
          return pos < slot.wiring.numInputs ? resolveDtypeLocal(slot.wiring.inputSourceIndices[pos])
                                             : DataType::UNKNOWN;
        };
        const std::string rejection = normalizationRejection(
            slot, normKey, static_cast<int>(inputShape.size()), resolveDtypeLocal(inputSrc),
            operandType(isSkipRms ? 2 : 1), operandType(isSkipRms ? 3 : 2));
        if (!rejection.empty()) {
          DSP_DIAG_SLOT(FALLBACK, si,
                        "TritonIRBuilder::buildModule: normalization '%s' at slot %d %s. "
                        "Failing module build so the segment runs natively.",
                        slot.ident.opName.c_str(), si, rejection.c_str());
          result.valid = false;
          return result;
        }
      }

      // For normalization side inputs (gamma, beta), ALWAYS load external inputs directly
      // (SSA values from preloading are flattened to blockSize, which breaks reduction semantics)
      auto getNormInput = [&](int inputPos) -> mlir::Value {
        if (inputPos >= slot.wiring.numInputs) return mlir::Value();
        int src = slot.wiring.inputSourceIndices[inputPos];

        // For external inputs, load directly with padded shape (power of 2)
        if (src < 0) {
          int extIdx = -(src + 1);
          if (extIdx < numExternalInputs && externalInputs && externalInputs[extIdx]) {
            auto extArgIt = std::find_if(result.args.begin(), result.args.end(),
                [src](const TritonKernelArg& arg) {
                    return arg.slotIndex == src;
                });
            if (extArgIt != result.args.end()) {
              int argIdx = extArgIt - result.args.begin();
              auto bufferArg = getBufferArg(argIdx);
              if (!bufferArg) return mlir::Value();

              // Get actual shape for this input
              auto sideShape = resolveShapeLocal(src);
              if (sideShape.empty()) return mlir::Value();

              int64_t sideNumElements = 1;
              std::vector<int64_t> sideShape64;
              for (auto d : sideShape) {
                sideShape64.push_back(static_cast<int64_t>(d));
                sideNumElements *= static_cast<int64_t>(d);
              }
              
              // Pad to power of 2 for Triton make_range
              int64_t sidePaddedLen = 1;
              while (sidePaddedLen < sideNumElements) sidePaddedLen *= 2;

              auto elemType = getMLIRType(builder, externalInputs[extIdx]->dataType());
              auto ptrType = mlir::cast<mlir::triton::PointerType>(bufferArg.getType());

              auto sideRange = builder.create<mlir::triton::MakeRangeOp>(loc,
                  mlir::RankedTensorType::get({sidePaddedLen}, builder.getI32Type()), 0, sidePaddedLen);
              auto sidePtrTensorType = mlir::RankedTensorType::get({sidePaddedLen}, ptrType);
              auto splatPtr = builder.create<mlir::triton::SplatOp>(loc, sidePtrTensorType, bufferArg);
              auto ptrs = builder.create<mlir::triton::AddPtrOp>(loc, sidePtrTensorType, splatPtr, sideRange);

              // Create mask for actual size
              auto sideLenConst = builder.create<mlir::arith::ConstantIntOp>(loc, sideNumElements, 32);
              auto splatSideLen = builder.create<mlir::triton::SplatOp>(loc,
                  mlir::RankedTensorType::get({sidePaddedLen}, builder.getI32Type()), sideLenConst);
              auto sideMask = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, sideRange, splatSideLen);

              auto loaded = builder.create<mlir::triton::LoadOp>(loc, ptrs.getResult(), sideMask,
                  builder.create<mlir::triton::SplatOp>(loc, 
                      mlir::RankedTensorType::get({sidePaddedLen}, elemType),
                      builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(elemType, 0.0))).getResult(),
                  mlir::triton::CacheModifier::NONE,
                  mlir::triton::EvictionPolicy::NORMAL, false);
              // Update SSA cache with correctly-shaped value
              ssaValues[src] = loaded;
              return loaded;
            }
          }
          return mlir::Value();
        }
        
        // Internal SSA input - use cached value
        auto it = ssaValues.find(src);
        if (it != ssaValues.end()) return it->second;
        return mlir::Value();
      };

      mlir::Value scaleVal, biasVal, meanVal, varianceVal;
      mlir::Value hiddenValue;  // pre-norm hidden for skip_rms_norm output[1]
      // batchnorm has no op-table row (no NORMALIZATION emitter), so no slot
      // here needs mean/variance operands.
      if (normKey == "skip_rms_norm") {
        // skip_rms_norm: input[0]=x, input[1]=skip, input[2]=gamma, input[3]=bias(optional)
        // The skip tensor has the SAME shape as x (full row), so it must be loaded
        // with row-wise addressing (paddedRowLen, makeRowOffsetRange), NOT via
        // getNormInput which uses sideNumElements (suitable for gamma/bias vectors).
        {
          int skipSrc = slot.wiring.inputSourceIndices[1];
          mlir::Value skipVal;
          // First check SSA cache (skip may come from a previous op in this kernel)
          auto skipSsaIt = ssaValues.find(skipSrc);
          if (skipSsaIt != ssaValues.end()) {
            skipVal = skipSsaIt->second;
          } else if (skipSrc < 0) {
            // External input — load with row-wise addressing like the primary input
            int skipExtIdx = -(skipSrc + 1);
            if (skipExtIdx < numExternalInputs && externalInputs && externalInputs[skipExtIdx]) {
              auto skipArgIt = std::find_if(result.args.begin(), result.args.end(),
                  [skipSrc](const TritonKernelArg& arg) {
                      return arg.slotIndex == skipSrc && !arg.isOutput;
                  });
              if (skipArgIt != result.args.end()) {
                int skipArgIdx = skipArgIt - result.args.begin();
                auto skipBufArg = getBufferArg(skipArgIdx);
                if (skipBufArg) {
                  auto skipElemType = getMLIRType(builder, externalInputs[skipExtIdx]->dataType());
                  auto skipPtrType = mlir::cast<mlir::triton::PointerType>(skipBufArg.getType());
                  auto skipRange = builder.create<mlir::triton::MakeRangeOp>(loc,
                      mlir::RankedTensorType::get({paddedRowLen}, builder.getI32Type()), 0, paddedRowLen);
                  auto skipRowOffsets = makeRowOffsetRange(skipRange);
                  auto skipPtrTensorType = mlir::RankedTensorType::get({paddedRowLen}, skipPtrType);
                  auto skipSplatPtr = builder.create<mlir::triton::SplatOp>(loc, skipPtrTensorType, skipBufArg);
                  auto skipPtrs = builder.create<mlir::triton::AddPtrOp>(loc, skipPtrTensorType, skipSplatPtr, skipRowOffsets);
                  auto skipRowLenConst = builder.create<mlir::arith::ConstantIntOp>(loc, logicalRowLen, 32);
                  auto skipSplatRowLen = builder.create<mlir::triton::SplatOp>(loc,
                      mlir::RankedTensorType::get({paddedRowLen}, builder.getI32Type()), skipRowLenConst);
                  auto skipMask = builder.create<mlir::arith::CmpIOp>(loc,
                      mlir::arith::CmpIPredicate::slt, skipRange, skipSplatRowLen);
                  skipVal = builder.create<mlir::triton::LoadOp>(loc, skipPtrs.getResult(), skipMask,
                      builder.create<mlir::triton::SplatOp>(loc,
                          mlir::RankedTensorType::get({paddedRowLen}, skipElemType),
                          builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(skipElemType, 0.0))).getResult(),
                      mlir::triton::CacheModifier::NONE,
                      mlir::triton::EvictionPolicy::NORMAL, false);
                  ssaValues[skipSrc] = skipVal;
                }
              }
            }
          } else {
            // Internal input from another section — load from its buffer arg
            auto intArgIt = std::find_if(result.args.begin(), result.args.end(),
                [skipSrc](const TritonKernelArg& arg) {
                    return arg.slotIndex == skipSrc && !arg.isOutput;
                });
            if (intArgIt != result.args.end()) {
              int intArgIdx = intArgIt - result.args.begin();
              auto intBufArg = getBufferArg(intArgIdx);
              if (intBufArg) {
                auto skipPtrType = mlir::cast<mlir::triton::PointerType>(intBufArg.getType());
                auto skipElemType = skipPtrType.getPointeeType();
                auto skipRange = builder.create<mlir::triton::MakeRangeOp>(loc,
                    mlir::RankedTensorType::get({paddedRowLen}, builder.getI32Type()), 0, paddedRowLen);
                auto skipRowOffsets = makeRowOffsetRange(skipRange);
                auto skipPtrTensorType = mlir::RankedTensorType::get({paddedRowLen}, skipPtrType);
                auto skipSplatPtr = builder.create<mlir::triton::SplatOp>(loc, skipPtrTensorType, intBufArg);
                auto skipPtrs = builder.create<mlir::triton::AddPtrOp>(loc, skipPtrTensorType, skipSplatPtr, skipRowOffsets);
                auto skipRowLenConst = builder.create<mlir::arith::ConstantIntOp>(loc, logicalRowLen, 32);
                auto skipSplatRowLen = builder.create<mlir::triton::SplatOp>(loc,
                    mlir::RankedTensorType::get({paddedRowLen}, builder.getI32Type()), skipRowLenConst);
                auto skipMask = builder.create<mlir::arith::CmpIOp>(loc,
                    mlir::arith::CmpIPredicate::slt, skipRange, skipSplatRowLen);
                skipVal = builder.create<mlir::triton::LoadOp>(loc, skipPtrs.getResult(), skipMask,
                    builder.create<mlir::triton::SplatOp>(loc,
                        mlir::RankedTensorType::get({paddedRowLen}, skipElemType),
                        builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(skipElemType, 0.0))).getResult(),
                    mlir::triton::CacheModifier::NONE,
                    mlir::triton::EvictionPolicy::NORMAL, false);
                ssaValues[skipSrc] = skipVal;
              }
            }
          }
          if (!skipVal) {
            DSP_DIAG_SLOT(FALLBACK, si,
                          "TritonIRBuilder::buildModule: skip_rms_norm at slot %d has no loadable skip operand. "
                          "Failing module build so the segment runs natively.", si);
            result.valid = false;
            return result;
          }
          scaleVal = getNormInput(2);
          mlir::Value skipBias = getNormInput(3);
          if (!scaleVal || (slot.wiring.numInputs > 3 && !skipBias)) {
            DSP_DIAG_SLOT(FALLBACK, si,
                          "TritonIRBuilder::buildModule: skip_rms_norm at slot %d has no loadable gamma or bias. "
                          "Failing module build so the segment runs natively.", si);
            result.valid = false;
            return result;
          }
          // inputValue was loaded from its buffer, so its element type is the storage type T.
          inputValue = emitSkipRmsResidual(builder, loc, inputValue, skipVal, skipBias, scaleVal,
                                           getElementType(inputValue), hiddenValue);
        }
      } else {
        scaleVal = getNormInput(1);
        biasVal = getNormInput(2);
        if ((slot.wiring.numInputs > 1 && !scaleVal) || (slot.wiring.numInputs > 2 && !biasVal)) {
          DSP_DIAG_SLOT(FALLBACK, si,
                        "TritonIRBuilder::buildModule: normalization '%s' at slot %d has no loadable gain or bias. "
                        "Failing module build so the segment runs natively.",
                        slot.ident.opName.c_str(), si);
          result.valid = false;
          return result;
        }
      }

      // Read epsilon from tArgs (first float argument), default 1e-5 if not set
      float epsilon = (slot.args.numTArgs > 0 && slot.args.tArgs) ? static_cast<float>(slot.args.tArgs[0]) : 1e-5f;

      // Pass logical row length to emitNormalizationOp for correct reduction
      // (tensor may be padded to power of 2, but we divide by logical width)
      auto opResult = emitNormalizationOp(builder, loc, slot.ident.opName, inputValue, axis, outputType,
                                          scaleVal, biasVal, meanVal, varianceVal, epsilon, logicalRowLen);
      // Safety: if normalization somehow returns a scalar, splat it back to tensor
      if (!mlir::isa<mlir::RankedTensorType>(opResult.getType())) {
        auto splatElemType = opResult.getType();
        auto splatTensorType = mlir::RankedTensorType::get({paddedRowLen}, splatElemType);
        opResult = builder.create<mlir::triton::SplatOp>(loc, splatTensorType, opResult);
      }
      opResult = emulateNativePrecision(opResult, si);

      if (normMultiRow) {
        // Multi-row normalization: store output inline with row-indexed addressing.
        // The generic store uses blockSize-wide tensors with contiguous offsets,
        // which doesn't match the per-row paddedRowLen-wide normalization output
        // when data rows are packed at logicalRowLen intervals (not paddedRowLen).
        for (int o = 0; o < slot.wiring.numOutputs; o++) {
          auto outSlot = slot.wiring.outputSlotIndices[o];
          // skip_rms_norm: output[0]=normed, output[1]=hidden (pre-norm input+skip)
          mlir::Value outVal = (o == 1 && hiddenValue) ? hiddenValue : opResult;
          // Find the output buffer arg
          auto outArgIt = std::find_if(result.args.begin(), result.args.end(),
              [outSlot](const TritonKernelArg& arg) {
                  return arg.slotIndex == outSlot && arg.isOutput;
              });
          if (outArgIt != result.args.end()) {
            int outArgIdx = outArgIt - result.args.begin();
            auto outBufArg = getBufferArg(outArgIdx);
            if (outBufArg) {
              // Store in the buffer's dtype: the normalized value is computed in AccT.
              auto ptrType = mlir::cast<mlir::triton::PointerType>(outBufArg.getType());
              auto ptrTensorType = mlir::RankedTensorType::get({paddedRowLen}, ptrType);
              mlir::Value storeVal = castTo(builder, loc, outVal, ptrType.getPointeeType());

              // Offsets: row offset + range[0..paddedRowLen)
              auto storeRange = builder.create<mlir::triton::MakeRangeOp>(loc,
                  mlir::RankedTensorType::get({paddedRowLen}, builder.getI32Type()), 0, paddedRowLen);
              auto storeOffsets = makeRowOffsetRange(storeRange);
              auto splatOutPtr = builder.create<mlir::triton::SplatOp>(loc, ptrTensorType, outBufArg);
              auto outPtrs = builder.create<mlir::triton::AddPtrOp>(loc, ptrTensorType, splatOutPtr, storeOffsets);

              // Mask: range < logicalRowLen (protect against padding overrun)
              auto storeMaskLenConst = builder.create<mlir::arith::ConstantIntOp>(loc, logicalRowLen, 32);
              auto storeMaskSplat = builder.create<mlir::triton::SplatOp>(loc,
                  mlir::RankedTensorType::get({paddedRowLen}, builder.getI32Type()), storeMaskLenConst);
              auto storeMask = builder.create<mlir::arith::CmpIOp>(loc,
                  mlir::arith::CmpIPredicate::slt, storeRange, storeMaskSplat);

              builder.create<mlir::triton::StoreOp>(loc, outPtrs, storeVal, storeMask,
                  mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL);
              normInlineStoredOutputs.insert(outSlot);
            }
          }
          // Still put in SSA for any downstream consumers in the same kernel
          ssaValues[outSlot] = outVal;
        }
      } else {
        // Single-row normalization: inline store with paddedRowLen-sized tensors.
        // The generic store loop uses blockSize (min 64), but our SSA value is
        // paddedRowLen-wide (e.g., 4). Storing inline avoids the shape mismatch
        // (tensor<4xf32> value vs tensor<64x!tt.ptr<f32>> pointers) that causes
        // Phase 4 (TTGIR→LLVM) compilation failure.
        for (int o = 0; o < slot.wiring.numOutputs; o++) {
          auto outSlot = slot.wiring.outputSlotIndices[o];
          // skip_rms_norm: output[0]=normed, output[1]=hidden (pre-norm input+skip)
          mlir::Value outVal = (o == 1 && hiddenValue) ? hiddenValue : opResult;
          // Find the output buffer arg
          auto outArgIt = std::find_if(result.args.begin(), result.args.end(),
              [outSlot](const TritonKernelArg& arg) {
                  return arg.slotIndex == outSlot && arg.isOutput;
              });
          if (outArgIt != result.args.end()) {
            int outArgIdx = outArgIt - result.args.begin();
            auto outBufArg = getBufferArg(outArgIdx);
            if (outBufArg) {
              // Store in the buffer's dtype: the normalized value is computed in AccT.
              auto ptrType = mlir::cast<mlir::triton::PointerType>(outBufArg.getType());
              auto ptrTensorType = mlir::RankedTensorType::get({paddedRowLen}, ptrType);
              mlir::Value storeVal = castTo(builder, loc, outVal, ptrType.getPointeeType());

              // Offsets: range[0..paddedRowLen)
              auto storeRange = builder.create<mlir::triton::MakeRangeOp>(loc,
                  mlir::RankedTensorType::get({paddedRowLen}, builder.getI32Type()), 0, paddedRowLen);
              auto splatOutPtr = builder.create<mlir::triton::SplatOp>(loc, ptrTensorType, outBufArg);
              auto outPtrs = builder.create<mlir::triton::AddPtrOp>(loc, ptrTensorType, splatOutPtr, storeRange);

              // Mask: range < logicalRowLen (protect against padding overrun)
              auto storeMaskLenConst = builder.create<mlir::arith::ConstantIntOp>(loc, logicalRowLen, 32);
              auto storeMaskSplat = builder.create<mlir::triton::SplatOp>(loc,
                  mlir::RankedTensorType::get({paddedRowLen}, builder.getI32Type()), storeMaskLenConst);
              auto storeMask = builder.create<mlir::arith::CmpIOp>(loc,
                  mlir::arith::CmpIPredicate::slt, storeRange, storeMaskSplat);

              builder.create<mlir::triton::StoreOp>(loc, outPtrs, storeVal, storeMask,
                  mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL);
              normInlineStoredOutputs.insert(outSlot);
            }
          }
          // Still put in SSA for any downstream consumers in the same kernel
          ssaValues[outSlot] = outVal;
        }
      }

    } else if (cat == TritonOpCategory::MATMUL) {
      // ─── MATMUL: per-element scalar K-loop matmul (correct, no tensor cores) ───
      // For standalone matmul ops within a 1D element-wise segment.
      if (slot.wiring.numInputs >= 2 && slot.wiring.numOutputs >= 1) {
        int aSrc = slot.wiring.inputSourceIndices[0];
        int bSrc = slot.wiring.inputSourceIndices[1];
        int cSlot = slot.wiring.outputSlotIndices[0];

        NDArray* aArr = resolveArr(aSrc);
        NDArray* bArr = resolveArr(bSrc);

        int M = 0, N = 0, K = 0;
        if (aArr && aArr->rankOf() >= 2) {
          M = static_cast<int>(aArr->sizeAt(aArr->rankOf() - 2));
          K = static_cast<int>(aArr->sizeAt(aArr->rankOf() - 1));
        }
        if (bArr && bArr->rankOf() >= 2) {
          N = static_cast<int>(bArr->sizeAt(bArr->rankOf() - 1));
          if (K == 0) K = static_cast<int>(bArr->sizeAt(bArr->rankOf() - 2));
        }

        if (M > 0 && N > 0 && K > 0) {
          auto aPtr = getSlotArgPtr(aSrc);
          auto bPtr = getSlotArgPtr(bSrc);
          auto cPtr = getSlotArgPtr(cSlot);

          if (aPtr && bPtr && cPtr) {
            emitPerElementMatmul(builder, loc, pid, blockSize, aPtr, bPtr, cPtr, M, N, K,
                &slot,
                triton_matmul::resolve(aSrc, outputSlots, totalOutputSlots, externalInputs, numExternalInputs),
                triton_matmul::resolve(bSrc, outputSlots, totalOutputSlots, externalInputs, numExternalInputs),
                triton_matmul::resolve(cSlot, outputSlots, totalOutputSlots, externalInputs, numExternalInputs));

            // Load result back for downstream SSA consumers
            DataType outDtype = FLOAT32;
            NDArray* cArr = resolveArr(cSlot);
            if (cArr) outDtype = cArr->dataType();
            auto loaded = loadBackFromBuffer(cSlot, outDtype);
            if (loaded) {
              for (int o = 0; o < slot.wiring.numOutputs; o++) {
                ssaValues[slot.wiring.outputSlotIndices[o]] = loaded;
              }
            }
          } else {
            std::string msg = "TritonIRBuilder: matmul '" + slot.ident.opName + "' at slot " + std::to_string(si) +
                " — missing kernel arg ptrs for A(" + std::to_string(aSrc) + ")/B(" + std::to_string(bSrc) +
                ")/C(" + std::to_string(cSlot) + "). Cannot compile.";
            THROW_EXCEPTION(msg.c_str());
          }
        } else {
          std::string msg = "TritonIRBuilder: matmul '" + slot.ident.opName + "' at slot " + std::to_string(si) +
              " — M=" + std::to_string(M) + " N=" + std::to_string(N) + " K=" + std::to_string(K) +
              " invalid dimensions. Cannot compile.";
          THROW_EXCEPTION(msg.c_str());
        }
      } else {
        std::string msg = "TritonIRBuilder: matmul '" + slot.ident.opName + "' at slot " + std::to_string(si) +
            " — needs >=2 inputs and >=1 output, has " + std::to_string(slot.wiring.numInputs) + "/" +
            std::to_string(slot.wiring.numOutputs) + ". Cannot compile.";
        THROW_EXCEPTION(msg.c_str());
      }

    } else if (cat == TritonOpCategory::FUSED_ATTENTION) {
      // Unreachable: buildModule sends every range holding attention to
      // buildSectionedModule, whose describeAttention decides what the emitters take.
      std::string msg = "TritonIRBuilder::buildModule: attention '" + slot.ident.opName + "' at slot " +
          std::to_string(si) + " reached the non-sectioned path; attention is built by buildSectionedModule";
      THROW_EXCEPTION(msg.c_str());

    } else if (cat == TritonOpCategory::SHAPE_MANIPULATION) {
      // Unreachable: buildModule sends every range holding a shape op to
      // buildSectionedModule, which moves elements through each operand's strides.
      std::string msg = "TritonIRBuilder::buildModule: shape op '" + slot.ident.opName + "' at slot " +
          std::to_string(si) + " reached the non-sectioned path; shape ops are built by buildSectionedModule";
      THROW_EXCEPTION(msg.c_str());

    } else if (cat == TritonOpCategory::ROPE) {
      // ─── ROPE: pair rotation, every operand addressed through its own strides ───
      auto ropeOperand = [&](int src) -> RoPEOperand {
        RoPEOperand operand;
        auto argIt = slotToArgIdx.find(src);
        if (argIt != slotToArgIdx.end()) {
          operand.ptr = getBufferArg(argIt->second);
          // A buffer this kernel writes is not readable across lanes; a frozen
          // output is loaded as an input and never written.
          operand.readable = !internalSlotOutputs.count(src) || frozenSlotOutputs.count(src);
          const auto& arg = result.args[argIt->second];
          if (arg.shapeKnown) {
            operand.known = true;
            operand.shape = arg.shape;
            operand.strides = arg.strides;
            operand.dtype = arg.dtype;
            operand.empty = arg.elementCount() == 0;
          }
        }
        NDArray* arr = resolveArr(src);
        if (!operand.known && arr) {
          operand.known = true;
          for (int d = 0; d < arr->rankOf(); d++) operand.shape.push_back(arr->sizeAt(d));
          operand.dtype = arr->dataType();
        } else if (!operand.known) {
          auto cit = cachedShapeInfoMap.find(src);
          if (cit != cachedShapeInfoMap.end() && cit->second) {
            operand.known = true;
            const LongType rank = shape::rank(cit->second);
            for (int d = 0; d < rank; d++) operand.shape.push_back(shape::shapeOf(cit->second)[d]);
            operand.dtype = ArrayOptions::dataType(cit->second);
          }
        }
        if (arr && arr->isEmpty()) operand.empty = true;
        return operand;
      };
      const RoPEEmission rope = resolveRoPE(slot, si, ropeOperand);
      auto rejectRoPE = [&](const std::string& why) {
        std::string msg = "TritonIRBuilder::buildModule: " + slot.ident.opName + " at slot " +
                          std::to_string(si) + " " + why;
        THROW_EXCEPTION(msg.c_str());
      };
      const LongType total = shapeElements(rope.input.shape);
      if (rope.input.shape != groupOutputShape) rejectRoPE("does not span the kernel's output shape");

      // Lane i of this block holds logical element logical[i] of every operand
      // of the kernel's output shape.
      mlir::Value logical = offsets;
      mlir::Value laneMask = mask;
      int blockStride = blockSize;
      if (normMultiRow) {
        if (normPaddedRowLen != blockSize || normNumRows * normLogicalRowLen != total) {
          rejectRoPE("does not fit the kernel's multi-row normalization layout");
        }
        auto rowLen = builder.create<mlir::arith::ConstantIntOp>(loc, normLogicalRowLen, 32);
        auto rowBase = builder.create<mlir::arith::MulIOp>(loc, pid, rowLen);
        auto rowBaseSplat = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, rowBase);
        logical = builder.create<mlir::arith::AddIOp>(loc, rowBaseSplat, range);
        laneMask = builder.create<mlir::arith::CmpIOp>(
            loc, mlir::arith::CmpIPredicate::slt, range,
            builder.create<mlir::triton::SplatOp>(loc, i32TensorType, rowLen));
        blockStride = static_cast<int>(normLogicalRowLen);
      } else if (!result.useDynamicGrid && static_cast<LongType>(result.gridX) * blockSize < total) {
        rejectRoPE("runs on " + std::to_string(result.gridX) + " blocks of " + std::to_string(blockSize) +
                   " lanes, fewer than its " + std::to_string(total) + " elements");
      }
      auto inBounds = builder.create<mlir::arith::CmpIOp>(
          loc, mlir::arith::CmpIPredicate::slt, logical,
          splatConstantI32(builder, loc, i32TensorType, static_cast<int>(total)));
      laneMask = builder.create<mlir::arith::AndIOp>(loc, laneMask, inBounds);

      const int inputSrc = slot.wiring.inputSourceIndices[0];
      mlir::Value inputSSA;
      auto ssaIt = ssaValues.find(inputSrc);
      if (ssaIt != ssaValues.end()) {
        auto ssaType = mlir::dyn_cast<mlir::RankedTensorType>(ssaIt->second.getType());
        if (ssaType && ssaType.getRank() == 1 && ssaType.getDimSize(0) == blockSize) inputSSA = ssaIt->second;
      }
      // Partners come from the block's SSA tile when every pair lies inside
      // it, otherwise from the input buffer.
      const bool gather = inputSSA && hasBlockLocalRoPEPairs(blockStride, rope.headDim,
                                                             rope.interleaved ? 1 : 0, rope.rotateDims);
      if (!gather && !(rope.input.readable && rope.input.ptr)) {
        rejectRoPE("has pairs that cross its block and an input this kernel produces");
      }
      ssaValues[slot.wiring.outputSlotIndices[0]] =
          emitRoPE(builder, loc, rope, logical, laneMask, inputSSA, gather, blockSize);

    } else if (cat == TritonOpCategory::DATA_MOVEMENT) {
      // Unreachable: buildModule sends every range holding data movement to
      // buildSectionedModule, whose emitters address each operand through its strides.
      std::string msg = "TritonIRBuilder::buildModule: data movement '" + slot.ident.opName + "' at slot " +
          std::to_string(si) + " reached the non-sectioned path; data movement is built by buildSectionedModule";
      THROW_EXCEPTION(msg.c_str());

    } else if (cat == TritonOpCategory::CONSTANT_GENERATION) {
      // Constant generation ops (shape_of, create, set_scalar, ones_as, range):
      // In the 1D kernel, emit appropriate constant splats or ranges.
      // Values come from op args and operand metadata, never from a buffer: by
      // build time a warmup color may have given the output's storage to a later slot.
      DataType outDtype = FLOAT32;
      if (slot.wiring.numOutputs > 0) {
        int outIdx = slot.wiring.outputSlotIndices[0];
        outDtype = resolveDtypeLocal(outIdx);
      }
      auto elemType = getMLIRType(builder, outDtype);
      auto tensorType = mlir::RankedTensorType::get({blockSize}, elemType);

      // Exact declared names; tritonOpKey maps the zeros_like/zeroslike synonyms to zeros_as.
      const std::string opKey = tritonOpKey(slot);

      mlir::Value opResult;
      if (opKey == "ones_as") {
        // Fill with 1.0 / 1
        opResult = splatConstantF32(builder, loc, tensorType, 1.0f);
      } else if (opKey == "create" || opKey == "set_scalar") {
        // create zero-fills its output (or leaves it unset when not initialized),
        // so the fill is 0 unless a tArg supplies it.
        const float fillVal =
            (slot.args.numTArgs > 0 && slot.args.tArgs) ? static_cast<float>(slot.args.tArgs[0]) : 0.0f;
        opResult = splatConstantF32(builder, loc, tensorType, fillVal);
      } else if (opKey == "min_max_datatype") {
        opResult = emitDatatypeLimitSplat(builder, loc, tensorType, slot, outDtype, si);
      } else if (opKey == "range") {
        // range(start, stop, step): produce broadcast-safe values using global offsets.
        // The range output has rangeLen elements; when downstream ops have more elements,
        // we use modular indexing: value[i] = start + step * (offsets % rangeLen).
        const auto [start, step] = rangeStartAndDelta(slot, si);

        // Determine range output length from the output array's shape
        int rangeLen = blockSize;
        if (slot.wiring.numOutputs > 0) {
          int outIdx = slot.wiring.outputSlotIndices[0];
          auto* arr = resolveArr(outIdx);
          if (arr) rangeLen = static_cast<int>(arr->lengthOf());
        }

        auto i32TensorTy = mlir::RankedTensorType::get({blockSize}, builder.getI32Type());
        auto f32TensorTy = mlir::RankedTensorType::get({blockSize}, builder.getF32Type());

        // offsets % rangeLen → position within the range (broadcast-safe)
        auto rangeLenConst = builder.create<mlir::arith::ConstantIntOp>(loc, rangeLen, 32);
        auto splatRangeLen = builder.create<mlir::triton::SplatOp>(loc, i32TensorTy, rangeLenConst);
        auto modOffsets = builder.create<mlir::arith::RemUIOp>(loc, offsets, splatRangeLen);

        // start + step * modOffsets
        auto floatOffsets = builder.create<mlir::arith::SIToFPOp>(loc, f32TensorTy, modOffsets);
        auto startSplat = splatConstantF32(builder, loc, f32TensorTy, start);
        auto stepSplat = splatConstantF32(builder, loc, f32TensorTy, step);
        auto scaled = builder.create<mlir::arith::MulFOp>(loc, floatOffsets, stepSplat);
        opResult = builder.create<mlir::arith::AddFOp>(loc, startSplat, scaled);
        opResult = castTo(builder, loc, opResult, elemType);
      } else if (opKey == "shape_of") {
        // shape_of(x): output = shape dimensions of x as a tensor, taken from x's
        // metadata. Broadcast-safe indexing (offsets % outputLen) since the output is tiny.
        const auto outShape = slot.wiring.numOutputs > 0
            ? resolveShapeLocal(slot.wiring.outputSlotIndices[0]) : std::vector<LongType>{};
        const auto inShape = slot.wiring.numInputs > 0
            ? resolveShapeLocal(slot.wiring.inputSourceIndices[0]) : std::vector<LongType>{};
        if (outShape.size() != 1 || outShape[0] != static_cast<LongType>(inShape.size())) {
          std::string msg = "TritonIRBuilder: shape_of at slot " + std::to_string(si) + " — input rank " +
              std::to_string(inShape.size()) + " does not match output length " +
              (outShape.size() == 1 ? std::to_string(outShape[0]) : std::string("(unresolved)")) +
              ". Cannot compile.";
          THROW_EXCEPTION(msg.c_str());
        }
        const int outLen = static_cast<int>(inShape.size());
        if (outLen == 0) {
          opResult = splatConstantF32(builder, loc, tensorType, 0.0f);
        } else {
          // Emit the shape values as: load from constant index within [0, outLen)
          // Use the same broadcast-safe pattern as range: offsets % outLen
          auto i32TensorTy = mlir::RankedTensorType::get({blockSize}, builder.getI32Type());
          auto outLenConst = builder.create<mlir::arith::ConstantIntOp>(loc, outLen, 32);
          auto splatOutLen = builder.create<mlir::triton::SplatOp>(loc, i32TensorTy, outLenConst);
          auto modOffsets = builder.create<mlir::arith::RemUIOp>(loc, offsets, splatOutLen);

          // Build a lookup table: for each dimension d, shape_val[d]
          // Since outLen is small (typically 2-6), use chained selects
          auto f32TensorTy = mlir::RankedTensorType::get({blockSize}, builder.getF32Type());
          opResult = splatConstantF32(builder, loc, f32TensorTy, 0.0f);
          for (int d = outLen - 1; d >= 0; d--) {
            float dimVal = static_cast<float>(inShape[d]);
            auto dimConst = builder.create<mlir::arith::ConstantIntOp>(loc, d, 32);
            auto splatDim = builder.create<mlir::triton::SplatOp>(loc, i32TensorTy, dimConst);
            auto cmp = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq,
                                                             modOffsets, splatDim);
            auto dimValSplat = splatConstantF32(builder, loc, f32TensorTy, dimVal);
            opResult = builder.create<mlir::arith::SelectOp>(loc, cmp, dimValSplat, opResult);
          }
          opResult = castTo(builder, loc, opResult, elemType);
        }
      } else if (opKey == "zeros_as") {
        opResult = splatConstantF32(builder, loc, tensorType, 0.0f);
      } else {
        // onehot, eye, linspace, fill, size, size_at, rank, sequence_mask: no lowering
        // here, and a zero fill would be silently wrong.
        std::string msg = "TritonIRBuilder: " + slot.ident.opName + " at slot " + std::to_string(si) +
            " has no constant-generation lowering. Cannot compile.";
        THROW_EXCEPTION(msg.c_str());
      }

      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        ssaValues[slot.wiring.outputSlotIndices[o]] = opResult;
      }
    }
  }
  if (pendingLoweredSlot >= 0) {
    const int unsetOut = lowerSlotLeftOutputUnset(pendingLoweredSlot);
    if (unsetOut >= 0) {
      DSP_DIAG_SLOT(FALLBACK, pendingLoweredSlot,
                    "TritonIRBuilder::buildModule: slot %d (%s) produced no value for output slot %d. "
                    "Failing module build so the segment runs natively.",
                    pendingLoweredSlot, slots[pendingLoweredSlot].ident.opName.c_str(), unsetOut);
      result.valid = false;
      return result;
    }
  }

  // 2d: Store outputs — tt.store for each output arg
  // Use per-output masks when outputs have different element counts to prevent
  // buffer overflows. In a fused kernel covering multiple independent chains,
  // different outputs can have different sizes (e.g., main hidden state [1,960]
  // vs RoPE frequencies [1,480]). Without per-output masks, the global n_elements
  // from the largest output would allow writes past smaller buffers.
  bool skippedAnyStore = false;
  int outputArgBase = static_cast<int>(inputArgs.size());
  for (int a = 0; a < static_cast<int>(outputArgs.size()); a++) {
    auto& arg = outputArgs[a];
    auto funcArg = getBufferArg(outputArgBase + a);

    // Skip outputs already stored inline by multi-row normalization
    if (normInlineStoredOutputs.count(arg.slotIndex)) {
      continue;
    }

    auto ssaIt = ssaValues.find(arg.slotIndex);
    if (ssaIt == ssaValues.end()) {
      DSP_DIAG_SLOT(FALLBACK, arg.slotIndex, "TritonIRBuilder: no SSA value for output slot %d — skipping store, invalidating module",
                arg.slotIndex);
      skippedAnyStore = true;
      continue;
    }

    auto elemType = getMLIRType(builder, arg.dtype);
    auto ptrType = mlir::triton::PointerType::get(elemType, 1);
    auto ptrTensorType = mlir::RankedTensorType::get({blockSize}, ptrType);

    LongType outElements = arg.elementCount();
    mlir::Value logicalStoreOffsets = offsets;
    mlir::Value storeMask = mask;
    const bool normRowPackedOutput =
        normMultiRow && normLogicalRowLen > 0 && normNumRows > 1 &&
        outElements == normLogicalRowLen * normNumRows;
    if (normRowPackedOutput) {
      // Normalization uses one padded block per logical row. Downstream fused
      // epilogues retain that padded tensor width in SSA, but their global
      // outputs are packed at logicalRowLen, not blockSize. Using the generic
      // pid*blockSize offsets leaves a padding hole after every row and writes
      // later rows out of place.
      auto rowLen = builder.create<mlir::arith::ConstantIntOp>(
          loc, normLogicalRowLen, 32);
      auto rowBase = builder.create<mlir::arith::MulIOp>(loc, pid, rowLen);
      auto rowBaseSplat = builder.create<mlir::triton::SplatOp>(
          loc, i32TensorType, rowBase);
      logicalStoreOffsets = builder.create<mlir::arith::AddIOp>(
          loc, rowBaseSplat, range);
      auto rowLenSplat = builder.create<mlir::triton::SplatOp>(
          loc, i32TensorType, rowLen);
      storeMask = builder.create<mlir::arith::CmpIOp>(
          loc, mlir::arith::CmpIPredicate::slt, range, rowLenSplat);
      DSP_DIAG(COMPILE,
               "TritonIRBuilder: output slot %d is a multi-row normalization "
               "epilogue; using packed row offsets (rows=%lld logicalRowLen=%lld blockSize=%d)",
               arg.slotIndex, static_cast<long long>(normNumRows),
               static_cast<long long>(normLogicalRowLen), blockSize);
    }

    // Output lanes are indexed in logical C-order, but a view output may have
    // non-contiguous physical strides (for example permute [12,1,4]).  The
    // logical offset remains the mask/bounds coordinate; only the pointer
    // offset must be remapped to the output's physical layout.
    mlir::Value storeOffsets = logicalStoreOffsets;
    if (arg.isNonContiguous() && arg.shapeKnown &&
        arg.strides.size() == arg.shape.size() && !arg.shape.empty()) {
      const int outRank = static_cast<int>(arg.shape.size());
      std::vector<LongType> logicalStrides(outRank, 1);
      for (int d = outRank - 2; d >= 0; d--) {
        logicalStrides[d] = logicalStrides[d + 1] * arg.shape[d + 1];
      }

      mlir::Value physicalOffset =
          splatConstantI32(builder, loc, i32TensorType, 0);
      for (int d = 0; d < outRank; d++) {
        if (arg.shape[d] <= 1 || arg.strides[d] == 0) continue;

        // logicalCoord = (logicalOffset / logicalStride[d]) % shape[d]
        mlir::Value logicalCoord = logicalStoreOffsets;
        if (logicalStrides[d] > 1) {
          auto logicalStrideConst = splatConstantI32(
              builder, loc, i32TensorType,
              static_cast<int>(logicalStrides[d]));
          logicalCoord = builder.create<mlir::arith::DivUIOp>(
              loc, logicalCoord, logicalStrideConst);
        }
        if (arg.shape[d] > 1) {
          auto dimConst = splatConstantI32(
              builder, loc, i32TensorType,
              static_cast<int>(arg.shape[d]));
          logicalCoord = builder.create<mlir::arith::RemUIOp>(
              loc, logicalCoord, dimConst);
        }

        // physicalOffset += logicalCoord * actualStride[d]
        if (arg.strides[d] == 1) {
          physicalOffset = builder.create<mlir::arith::AddIOp>(
              loc, physicalOffset, logicalCoord);
        } else {
          auto physicalStrideConst = splatConstantI32(
              builder, loc, i32TensorType,
              static_cast<int>(arg.strides[d]));
          auto contribution = builder.create<mlir::arith::MulIOp>(
              loc, logicalCoord, physicalStrideConst);
          physicalOffset = builder.create<mlir::arith::AddIOp>(
              loc, physicalOffset, contribution);
        }
      }
      storeOffsets = physicalOffset;
      DSP_DIAG(COMPILE,
               "TritonIRBuilder: output slot %d is NON-CONTIGUOUS; "
               "using logical-to-physical stride mapping",
               arg.slotIndex);
    }

    auto splatPtr = builder.create<mlir::triton::SplatOp>(loc, ptrTensorType, funcArg);
    auto ptrs = builder.create<mlir::triton::AddPtrOp>(
        loc, ptrTensorType, splatPtr, storeOffsets);

    // Cast SSA value to match output element type if needed
    mlir::Value storeVal = castTo(builder, loc, ssaIt->second, elemType);

    // Per-output mask: use the output's actual element count to prevent buffer overflow.
    // Rank-0 scalars have an empty dimension vector but a known element count of one;
    // do not confuse them with unresolved shapes and fall back to the global mask.
    if (!normRowPackedOutput && outElements > 0 &&
        outElements < static_cast<LongType>(maxOutputElements)) {
      // This output is smaller than the largest — use a tighter mask
      auto outN = builder.create<mlir::arith::ConstantIntOp>(
          loc, static_cast<int>(std::min(outElements, static_cast<LongType>(2147483647))), 32);
      auto splatOutN = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, outN);
      storeMask = builder.create<mlir::arith::CmpIOp>(
          loc, mlir::arith::CmpIPredicate::slt, offsets, splatOutN);
    }

    builder.create<mlir::triton::StoreOp>(loc, ptrs, storeVal, storeMask,
                                           mlir::triton::CacheModifier::NONE,
                                           mlir::triton::EvictionPolicy::NORMAL);
  }

  // Return
  builder.create<mlir::triton::ReturnOp>(loc);

  // If any output slot had no SSA value and its store was skipped, the compiled
  // kernel would leave that output buffer with stale data (NaN propagation).
  // Mark the module invalid so the caller falls back to slot-by-slot execution.
  if (skippedAnyStore) {
    DSP_DIAG(FALLBACK, "TritonIRBuilder: module invalid — %d output stores skipped (no SSA values)",
             (int)outputArgs.size());
    result.valid = false;
    return result;
  }
  result.valid = true;
  result.useIndirectArgs = useIndirectArgs;

  // Element-wise kernels MUST use dynamic grid: the grid size depends on n_elements
  // passed at launch time. A fixed grid of 1 block only processes BLOCK_SIZE elements,
  // leaving larger outputs partially computed (stale data from previous step).
  // Reductions/normalizations retain their explicitly configured grid. Standalone
  // reductions tile compact outputs; fused reductions keep the block-local barrier
  // contract. Their grid must not be recomputed from the input element count.
  bool hasReductionOrNorm = false;
  for (auto cat : categories) {
    if (cat == TritonOpCategory::REDUCTION || cat == TritonOpCategory::NORMALIZATION) {
      hasReductionOrNorm = true;
      break;
    }
  }
  result.useDynamicGrid = !hasReductionOrNorm;
  result.requiredGrid = static_cast<int>(
      std::min<LongType>(static_cast<LongType>(result.gridX) * result.gridY,
                         static_cast<LongType>(2147483647)));

  // Estimate shared memory for basic module (elementwise + matmul fusion).
  // This module never uses cooperative launch, but set the estimate for consistency.
  {
    bool hasMatmulCat = false;
    bool hasReductionCat = false;
    bool hasNormCat = false;
    for (auto cat : categories) {
      if (cat == TritonOpCategory::MATMUL) hasMatmulCat = true;
      if (cat == TritonOpCategory::REDUCTION) hasReductionCat = true;
      if (cat == TritonOpCategory::NORMALIZATION) hasNormCat = true;
    }
    if (hasMatmulCat) {
      // Basic matmul fusion: BLOCK_SIZE^2 * elemSize * numStages (simplified)
      result.estimatedSharedMemBytes = blockSize * blockSize * 2 * numStages;
    } else if (hasNormCat) {
      result.estimatedSharedMemBytes = blockSize * 4 * 2;
    } else if (hasReductionCat) {
      result.estimatedSharedMemBytes = blockSize * 4;
    } else {
      result.estimatedSharedMemBytes = 0;
    }
  }

  // Dump TTIR module for diagnostics (before Triton pipeline)
  if (sd::Environment::getInstance().isDebug()) {
    std::string ttirDump;
    llvm::raw_string_ostream os(ttirDump);
    moduleOp.print(os);
    DSP_DIAG(COMPILE, "TritonIRBuilder: built module '%s' with %d ops, %d input args, %d output args, "
              "BLOCK_SIZE=%d",
              result.kernelName.c_str(), (endSlot - startSlot + 1),
              static_cast<int>(inputArgs.size()), static_cast<int>(outputArgs.size()),
              blockSize);
    // Write TTIR to file per sub-kernel range
    {
      char fname[512];
      // Use configurable dump dir (ND4J_TRITON_DUMP_DIR), falling back to the
      // platform temp directory.  Never hardcode /tmp/ — it is not portable and
      // breaks on Windows, Android, and containerised Linux environments.
      std::string dumpDir = sd::Environment::getInstance().tritonDumpDir();
      if (dumpDir.empty()) {
        const char* tmpEnv = std::getenv("TMPDIR");
        if (!tmpEnv) tmpEnv = std::getenv("TMP");
        if (!tmpEnv) tmpEnv = std::getenv("TEMP");
        dumpDir = tmpEnv ? tmpEnv : "/tmp";
      }
      if (!dumpDir.empty() && dumpDir.back() != '/' && dumpDir.back() != '\\') dumpDir += '/';
      snprintf(fname, sizeof(fname), "%striton_ttir_%d_%d.mlir",
               dumpDir.c_str(), startSlot, endSlot);
      FILE* df = fopen(fname, "w");
      if (df) {
        fprintf(df, "%s\n", ttirDump.c_str());
        fflush(df); fclose(df);
      }
    }
  }

  return result;
}

// ─── Sectioned cooperative mega-kernel builder ──────────────────────────────
//
// Breaks a mixed segment into typed sections (elementwise, matmul, attention,
// data movement, etc.) and emits each section with the appropriate emitter.
// Cooperative grid sync barriers are inserted between sections that have
// cross-block data dependencies (i.e., a section reads another section's output).

TritonIRModule TritonIRBuilder::buildSectionedModule(
    NativeSlot* slots, int startSlot, int endSlot,
    int totalSlots,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    int* requestedOutputSlotIndices,
    int numRequestedOutputs) {

  TritonIRModule result;
  if (!triton_matmul::supports(slots, startSlot, endSlot, outputSlots, totalOutputSlots,
                              externalInputs, numExternalInputs)) return result;
  int segSize = endSlot - startSlot + 1;
  result.kernelName = generateKernelName(slots, startSlot, endSlot);

  sd_debug("TritonIRBuilder::buildSectionedModule: segment [%d-%d] (%d ops)\n",
            startSlot, endSlot, segSize);

  // ── Step 1: Identify sections ──
  auto sections = identifySections(slots, startSlot, endSlot,
                                    outputSlots, totalOutputSlots,
                                    externalInputs, numExternalInputs,
                                    totalSlots, requestedOutputSlotIndices, numRequestedOutputs);
  if (sections.empty()) {
    sd_debug("TritonIRBuilder::buildSectionedModule: no sections identified for seg [%d-%d]\n",
              startSlot, endSlot);
    return result;
  }

  sd_debug("TritonIRBuilder::buildSectionedModule: identified %d sections\n",
            static_cast<int>(sections.size()));

  // ── Step 1b: Build cached shape info map ──
  // Maps outputSlotIndex → cached shapeInfo pointer from NativeSlot's shape cache.
  // This survives even when outputSlots[idx] has been released (set to nullptr).
  // Include slots even if shapeCacheValid() is false — cleanup may have reset
  // the state but shapes could still be populated from a prior execution.
  std::unordered_map<int, const LongType*> cachedShapeInfoMap;
  for (int i = 0; i < totalSlots; i++) {
    if (!slots[i].shapeCache.cachedOutputShapes.empty()) {
      for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
        int outIdx = slots[i].wiring.outputSlotIndices[o];
        if (outIdx >= 0 && o < static_cast<int>(slots[i].shapeCache.cachedOutputShapes.size()) &&
            slots[i].shapeCache.cachedOutputShapes[o] != nullptr) {
          cachedShapeInfoMap[outIdx] = slots[i].shapeCache.cachedOutputShapes[o];
        }
      }
    }
  }

  sd_debug("TritonIRBuilder::buildSectionedModule: cached shape info map has %d entries\n",
            static_cast<int>(cachedShapeInfoMap.size()));

  // Helper: resolve shape for a source index.
  // Priority 1: live outputSlots array from warmup execution
  // Priority 2: cached shape info (fallback when the live array was released)
  // Priority 3: external inputs
  auto resolveShape = [&](int srcIdx) -> std::vector<LongType> {
    if (srcIdx < 0) {
      int extIdx = -(srcIdx + 1);
      if (extIdx < numExternalInputs && externalInputs && externalInputs[extIdx]) {
        auto& arr = *externalInputs[extIdx];
        std::vector<LongType> s(arr.rankOf());
        for (int d = 0; d < arr.rankOf(); d++) s[d] = arr.sizeAt(d);
        return s;
      }
      return {};
    }
    // Priority 1: live outputSlots
    if (srcIdx < totalOutputSlots && outputSlots && outputSlots[srcIdx]) {
      auto& arr = *outputSlots[srcIdx];
      std::vector<LongType> s(arr.rankOf());
      for (int d = 0; d < arr.rankOf(); d++) s[d] = arr.sizeAt(d);
      return s;
    }
    // Priority 2: cached shape info
    auto cit = cachedShapeInfoMap.find(srcIdx);
    if (cit != cachedShapeInfoMap.end() && cit->second) {
      LongType rank = shape::rank(cit->second);
      std::vector<LongType> s(rank);
      for (int d = 0; d < rank; d++) s[d] = shape::shapeOf(cit->second)[d];
      return s;
    }
    return {};
  };

  auto resolveStrides = [&](int srcIdx) -> std::vector<LongType> {
    if (srcIdx < 0) {
      int extIdx = -(srcIdx + 1);
      if (extIdx < numExternalInputs && externalInputs && externalInputs[extIdx]) {
        auto& arr = *externalInputs[extIdx];
        std::vector<LongType> strides(arr.rankOf());
        for (int d = 0; d < arr.rankOf(); d++) strides[d] = arr.strideAt(d);
        return strides;
      }
      return {};
    }
    if (srcIdx < totalOutputSlots && outputSlots && outputSlots[srcIdx]) {
      auto& arr = *outputSlots[srcIdx];
      std::vector<LongType> strides(arr.rankOf());
      for (int d = 0; d < arr.rankOf(); d++) strides[d] = arr.strideAt(d);
      return strides;
    }
    auto cit = cachedShapeInfoMap.find(srcIdx);
    if (cit != cachedShapeInfoMap.end() && cit->second) {
      LongType rank = shape::rank(cit->second);
      std::vector<LongType> strides(rank);
      for (int d = 0; d < rank; d++) strides[d] = shape::stride(cit->second)[d];
      return strides;
    }
    return {};
  };

  // Helper: resolve dtype for a source index (same priority as resolveShape)
  auto resolveDtype = [&](int srcIdx) -> DataType {
    if (srcIdx < 0) {
      int extIdx = -(srcIdx + 1);
      if (extIdx < numExternalInputs && externalInputs && externalInputs[extIdx])
        return externalInputs[extIdx]->dataType();
      return FLOAT32;
    }
    if (srcIdx < totalOutputSlots && outputSlots && outputSlots[srcIdx])
      return outputSlots[srcIdx]->dataType();
    auto cit = cachedShapeInfoMap.find(srcIdx);
    if (cit != cachedShapeInfoMap.end() && cit->second)
      return ArrayOptions::dataType(cit->second);
    return FLOAT32;
  };

  // Helper: compute total length from shape
  auto shapeLength = [](const std::vector<LongType>& s) -> LongType {
    if (s.empty()) return 0;
    LongType len = 1;
    for (auto d : s) len *= d;
    return len;
  };

  // Helper: element count for a source index (same priority as resolveShape).
  // 0 for an empty array, 1 for a scalar, -1 when the source cannot be resolved.
  auto resolveLength = [&](int srcIdx) -> LongType {
    NDArray* arr = nullptr;
    if (srcIdx < 0) {
      int extIdx = -(srcIdx + 1);
      if (extIdx < numExternalInputs && externalInputs) arr = externalInputs[extIdx];
      if (!arr) return -1;
    } else if (srcIdx < totalOutputSlots && outputSlots) {
      arr = outputSlots[srcIdx];
    }
    if (arr) return arr->isEmpty() ? 0 : arr->lengthOf();
    auto cit = cachedShapeInfoMap.find(srcIdx);
    if (cit != cachedShapeInfoMap.end() && cit->second) {
      return shape::isEmptyConst(cit->second) ? 0 : shape::length(cit->second);
    }
    return -1;
  };

  // ── Step 2: Collect kernel args ──
  // For sectioned kernels, ALL outputs need kernel args (not just externally visible ones)
  // because cross-section data flows through global memory buffers.
  // Internal intermediates within a single ELEMENTWISE section are still SSA-forwarded.

  // Collect all internal slot outputs
  std::unordered_set<int> internalSlotOutputs;
  for (int i = startSlot; i <= endSlot; i++) {
    for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
      internalSlotOutputs.insert(slots[i].wiring.outputSlotIndices[o]);
    }
  }

  // Only independent casts may store each root immediately. Shared producers,
  // broadcast expressions and trailing permutes retain domain-aware evaluation.
  std::vector<bool> independentCastSections(sections.size(), false);
  for (size_t s = 0; s < sections.size(); ++s) {
    const auto& sec = sections[s];
    bool independent = !sec.hasTrailingPermute &&
        (sec.type == KernelSectionType::ELEMENTWISE || sec.type == KernelSectionType::IDENTITY);
    for (int si = sec.startSlot; si <= sec.endSlot && independent; ++si) {
      const auto& slot = slots[si];
      independent = getOpCategory(slot.ident.opName) == TritonOpCategory::CAST &&
          slot.wiring.numInputs == 1 && slot.wiring.numOutputs == 1 &&
          !slot.aliasesInput() && !slot.isInPlaceFused();
      if (independent) {
        int input = slot.wiring.inputSourceIndices[0];
        int output = slot.wiring.outputSlotIndices[0];
        independent = !internalSlotOutputs.count(input) &&
            resolveShape(input) == resolveShape(output);
      }
    }
    independentCastSections[s] = independent;
  }
  const bool deferCastPointers = !sections.empty() &&
      std::all_of(independentCastSections.begin(), independentCastSections.end(),
                  [](bool independent) { return independent; });

  // Determine which outputs are cross-section intermediates:
  // produced in one section, consumed in a different section
  auto crossSectionIntermediates = dsp::identifyCrossSectionIntermediates(
      slots, startSlot, endSlot, sections);

  sd_debug("TritonIRBuilder::buildSectionedModule: %d cross-section intermediates\n",
            static_cast<int>(crossSectionIntermediates.size()));

  // Pre-compute which section boundaries truly require a grid-wide barrier.
  // Many sections share the same 1D pid mapping and can stream values block-local
  // without cooperative synchronization.
  auto producerSectionByOutput = dsp::buildProducerSectionMap(slots, sections, internalSlotOutputs);

  std::vector<LongType> sectionMaxOutputElements(sections.size(), 0);
  auto computeSectionMaxOutputElements = [&](const KernelSection& sec) -> LongType {
    LongType maxElements = 0;
    for (int si = sec.startSlot; si <= sec.endSlot; si++) {
      for (int o = 0; o < slots[si].wiring.numOutputs; o++) {
        int outIdx = slots[si].wiring.outputSlotIndices[o];
        auto outShape = resolveShape(outIdx);
        LongType elems = shapeLength(outShape);
        if (elems > maxElements) maxElements = elems;
      }
    }
    return maxElements;
  };

  for (size_t secIdx = 0; secIdx < sections.size(); secIdx++) {
    sectionMaxOutputElements[secIdx] = computeSectionMaxOutputElements(sections[secIdx]);
  }

  // The element-count shortcut below assumes each produced element is read back by the
  // same program lane that stored it, which only holds for the LINEAR_1D pointwise
  // domain. A MATMUL section contracts over its operands, so every program reads whole
  // rows/columns written by other programs and must sit behind a grid-wide barrier.
  auto readsCrossSectionInputsPointwise = [](KernelSectionType type) -> bool {
    return type == KernelSectionType::ELEMENTWISE || type == KernelSectionType::IDENTITY;
  };

  std::vector<uint8_t> sectionNeedsBarrier(sections.size(), 0);
  for (size_t secIdx = 1; secIdx < sections.size(); secIdx++) {
    bool needsBarrier = false;
    const auto& consumerSection = sections[secIdx];
    for (int si = consumerSection.startSlot; si <= consumerSection.endSlot && !needsBarrier; si++) {
      for (int inp = 0; inp < slots[si].wiring.numInputs; inp++) {
        int srcIdx = slots[si].wiring.inputSourceIndices[inp];
        if (srcIdx < 0 || !crossSectionIntermediates.count(srcIdx)) continue;

        auto producerIt = producerSectionByOutput.find(srcIdx);
        if (producerIt == producerSectionByOutput.end()) continue;

        int producerSectionIdx = producerIt->second;
        if (producerSectionIdx == static_cast<int>(secIdx)) continue;
        if (producerSectionIdx < 0 || producerSectionIdx >= static_cast<int>(sections.size())) continue;

        const auto& producerSection = sections[producerSectionIdx];
        if (getSectionTypeConfig(producerSection.type).needsGlobalBarrier ||
            getSectionTypeConfig(consumerSection.type).needsGlobalBarrier) {
          needsBarrier = true;
          break;
        }

        // A tiled GEMM stores whole output tiles from whichever program owns the
        // tile, so no consumer lane can rely on having stored its own element.
        if (rangeHasTiledGemmOp(slots, producerSection.startSlot, producerSection.endSlot)) {
          needsBarrier = true;
          break;
        }

        if (!readsCrossSectionInputsPointwise(consumerSection.type)) {
          needsBarrier = true;
          break;
        }

        LongType producedElements = shapeLength(resolveShape(srcIdx));
        LongType consumerElements = sectionMaxOutputElements[secIdx];
        if (producedElements <= 0 || consumerElements <= 0 || producedElements != consumerElements) {
          needsBarrier = true;
          break;
        }
      }
    }

    if (needsBarrier) {
      sectionNeedsBarrier[secIdx] = 1;
    }
  }

  bool needsGridSync = std::any_of(sectionNeedsBarrier.begin(), sectionNeedsBarrier.end(),
                                   [](uint8_t v) { return v != 0; });

  // When cooperative launch is disabled (default) and cross-section barriers
  // are needed, use multi-phase launch: the kernel gets a phase_id argument,
  // and the host launches the kernel once per phase. Each phase is a maximal
  // group of consecutive sections that don't need cross-block sync. The kernel
  // launch itself provides implicit global synchronization between phases.
  // This allows arbitrary grid sizes and each phase uses its optimal grid size.
  auto& envRef = sd::Environment::getInstance();
  bool useMultiPhaseLaunch = false;
  std::vector<TritonIRModule::LaunchPhase> launchPhases;

  if (needsGridSync && !envRef.tritonCooperativeLaunch()) {
    int numBarriers = static_cast<int>(std::count(sectionNeedsBarrier.begin(),
                                                   sectionNeedsBarrier.end(), 1));
    // Build phases: group consecutive sections between barriers
    int phaseStart = 0;
    for (size_t secIdx = 1; secIdx <= sections.size(); secIdx++) {
      if (secIdx == sections.size() || sectionNeedsBarrier[secIdx]) {
        // End current phase at secIdx-1
        TritonIRModule::LaunchPhase phase;
        phase.startSection = phaseStart;
        phase.endSection = static_cast<int>(secIdx) - 1;
        // Grid size for this phase = max grid across contained sections
        int phaseGrid = 1;
        for (int s = phase.startSection; s <= phase.endSection; s++) {
          if (sections[s].gridRequirement > phaseGrid)
            phaseGrid = sections[s].gridRequirement;
        }
        phase.gridX = phaseGrid;
        launchPhases.push_back(phase);
        phaseStart = static_cast<int>(secIdx);
      }
    }
    useMultiPhaseLaunch = true;
    needsGridSync = false;  // No in-kernel barriers needed

    DSP_DIAG(COMPILE, "TritonIRBuilder::buildSectionedModule: cooperative launch disabled; "
              "using multi-phase launch with %d phases (%d barriers) for [%d-%d]",
              static_cast<int>(launchPhases.size()), numBarriers, startSlot, endSlot);
  }

  int requiredBarriers = 0;
  for (auto v : sectionNeedsBarrier) {
    if (v != 0) requiredBarriers++;
  }
  sd_debug("TritonIRBuilder::buildSectionedModule: %d/%d section boundaries require barriers "
            "(gridSync=%d, multiPhase=%d)\n",
            requiredBarriers, std::max(0, static_cast<int>(sections.size()) - 1),
            needsGridSync ? 1 : 0, useMultiPhaseLaunch ? 1 : 0);

  // Input args: external inputs or outputs from slots BEFORE this segment
  std::vector<TritonKernelArg> inputArgs;
  std::unordered_set<int> seenInputs;
  for (int i = startSlot; i <= endSlot; i++) {
    // For broadcast_to: skip input[1] (shape tensor) — metadata only, not data.
    bool isBroadcastToSlot = false;
    if (slots[i].wiring.numInputs == 2) {
      auto cat = getOpCategoryFromName(slots[i].ident.opName);
      if (cat == TritonOpCategory::IDENTITY) {
        isBroadcastToSlot = slots[i].ident.opName == "broadcast_to";
      }
    }
    for (int inp = 0; inp < slots[i].wiring.numInputs; inp++) {
      if (isBroadcastToSlot && inp == 1) continue;
      int srcIdx = slots[i].wiring.inputSourceIndices[inp];
      if (seenInputs.count(srcIdx)) continue;
      seenInputs.insert(srcIdx);

      if (srcIdx < 0) {
        int extIdx = -(srcIdx + 1);
        if (extIdx < numExternalInputs && externalInputs[extIdx]) {
          TritonKernelArg arg;
          arg.slotIndex = srcIdx;
          arg.outputIndex = 0;
          arg.isOutput = false;
          arg.dtype = externalInputs[extIdx]->dataType();
          arg.shapeKnown = true;
          auto& arr = *externalInputs[extIdx];
          for (int d = 0; d < arr.rankOf(); d++) {
            arg.shape.push_back(arr.sizeAt(d));
            arg.strides.push_back(arr.strideAt(d));
          }
          inputArgs.push_back(arg);
        }
      } else if (!internalSlotOutputs.count(srcIdx)) {
        auto shape = resolveShape(srcIdx);
        auto dtype = resolveDtype(srcIdx);
        bool hasLiveArr = (srcIdx < totalOutputSlots && outputSlots && outputSlots[srcIdx]);
        bool hasShape = !shape.empty() || cachedShapeInfoMap.count(srcIdx);
        if (hasLiveArr || hasShape) {
          TritonKernelArg arg;
          arg.slotIndex = srcIdx;
          arg.outputIndex = 0;
          arg.isOutput = false;
          arg.dtype = dtype;
          arg.shapeKnown = true;
          arg.shape = shape;
          // Extract actual strides from live NDArray for non-contiguous view detection
          if (hasLiveArr) {
            auto& arr = *outputSlots[srcIdx];
            for (int d = 0; d < arr.rankOf(); d++) {
              arg.strides.push_back(arr.strideAt(d));
            }
          } else {
            // Live array not available — compute view strides from op parameters
            auto viewStrides = computeViewStridesFromOp(
                slots, srcIdx, totalSlots, outputSlots, totalOutputSlots, cachedShapeInfoMap);
            if (!viewStrides.empty()) {
              arg.strides = viewStrides;
            }
          }
          inputArgs.push_back(arg);
        } else {
          // Cross-segment input has neither live array nor cached shape — fail compilation
          DSP_DIAG(COMPILE, "TritonIRBuilder::buildSectionedModule: MISSING cross-segment input slot %d "
                    "for segment [%d-%d] (hasLiveArr=%d, shape.empty=%d, cachedShapeInfoMap.count=%d)",
                    srcIdx, startSlot, endSlot, hasLiveArr ? 1 : 0, shape.empty() ? 1 : 0,
                    static_cast<int>(cachedShapeInfoMap.count(srcIdx)));
          for (int si2 = 0; si2 < totalSlots; si2++) {
            for (int o2 = 0; o2 < slots[si2].wiring.numOutputs; o2++) {
              if (slots[si2].wiring.outputSlotIndices[o2] == srcIdx) {
                DSP_DIAG(COMPILE, "  -> produced by op[%d] '%s' state=%d shapeCacheValid=%d "
                          "cachedOutputShapes.size=%d",
                          si2, slots[si2].ident.opName.c_str(), slots[si2].slotPhase.toLegacyCode(),
                          slots[si2].shapeCacheValid() ? 1 : 0,
                          static_cast<int>(slots[si2].shapeCache.cachedOutputShapes.size()));
              }
            }
          }
          return result;
        }
      }
    }
  }

  // Output args: externally visible outputs + cross-section intermediates
  auto externalOutputs = computeExternallyVisibleOutputs(
      slots, startSlot, endSlot, totalSlots,
      requestedOutputSlotIndices, numRequestedOutputs);

  // Merge cross-section intermediates into external outputs set
  for (int idx : crossSectionIntermediates) {
    externalOutputs.insert(idx);
  }

  // Matmul output slots MUST be in the arg list even if internal to the segment.
  // emitPerElementMatmul stores results via getSlotArgPtr which requires an arg entry.
  // Without this, matmul outputs in fused sections get cPtr=NULL and compilation fails.
  for (int i = startSlot; i <= endSlot; i++) {
    // tritonOpKey folds the mmul DECLARE_SYN into matmul (legacy slots verbatim).
    const std::string opKey = tritonOpKey(slots[i]);
    if (opKey == "matmul") {
      for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
        int outIdx = slots[i].wiring.outputSlotIndices[o];
        if (outIdx >= 0 && outIdx < totalSlots) {
          externalOutputs.insert(outIdx);
        }
      }
    }
  }

  // Attention kernels write only output 0. describeAttention rejects an attention
  // op whose present-K/V, scores or logits outputs are read, so it runs natively.

  // Build set of input buffer addresses for aliasing detection
  auto inputBufferAddrsSectioned = dsp::buildInputBufferAddressSet(
      inputArgs, outputSlots, totalOutputSlots, externalInputs, numExternalInputs);

  std::vector<TritonKernelArg> outputArgs;
  {
    std::unordered_set<int> seenOutputSlots;
    for (int i = startSlot; i <= endSlot; i++) {
      for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
        int outIdx = slots[i].wiring.outputSlotIndices[o];
        if (outIdx < 0 || outIdx >= totalOutputSlots) continue;
        if (seenOutputSlots.count(outIdx)) continue;
        seenOutputSlots.insert(outIdx);
        if (!externalOutputs.count(outIdx)) continue;

        // Preserve the external store and output extent for in-place elementwise
        // outputs. The argument may carry the same device pointer as an input.
        if (dsp::isOutputAliasedWithInput(outIdx, outputSlots, totalOutputSlots, inputBufferAddrsSectioned)) {
          DSP_DIAG(COMPILE, "TritonIRBuilder::buildSectionedModule: retaining aliased external output slot %d "
                    "in segment [%d-%d]", outIdx, startSlot, endSlot);
        }

        TritonKernelArg arg;
        arg.slotIndex = outIdx;
        arg.outputIndex = o;
        arg.isOutput = true;
        if (outputSlots && outIdx < totalOutputSlots && outputSlots[outIdx]) {
          arg.dtype = outputSlots[outIdx]->dataType();
          arg.shapeKnown = true;
          auto& arr = *outputSlots[outIdx];
          for (int d = 0; d < arr.rankOf(); d++) {
            arg.shape.push_back(arr.sizeAt(d));
            arg.strides.push_back(arr.strideAt(d));
          }
        } else {
          // Fall back to cached shape info when live array is not available
          auto cit = cachedShapeInfoMap.find(outIdx);
          if (cit != cachedShapeInfoMap.end() && cit->second) {
            arg.dtype = ArrayOptions::dataType(cit->second);
            arg.shapeKnown = true;
            LongType rank = shape::rank(cit->second);
            for (int d = 0; d < rank; d++) arg.shape.push_back(shape::shapeOf(cit->second)[d]);
          } else {
            // No live array and no cached shape — resolve from producing op
            auto producerCat = getOpCategory(slots[i].ident.opName);
            if (producerCat == TritonOpCategory::CAST && slots[i].args.numIArgs > 0 && slots[i].args.iArgs) {
              arg.dtype = static_cast<DataType>(slots[i].args.iArgs[0]);
            } else {
              if (slots[i].wiring.numInputs > 0) {
                int inputSrc = slots[i].wiring.inputSourceIndices[0];
                arg.dtype = resolveDtype(inputSrc);
              }
            }
            if (arg.shape.empty() && slots[i].wiring.numInputs > 0) {
              int inputSrc = slots[i].wiring.inputSourceIndices[0];
              auto inputShape = resolveShape(inputSrc);
              if (!inputShape.empty()) {
                arg.shapeKnown = true;
                arg.shape = inputShape;
              }
            }
          }
        }
        outputArgs.push_back(arg);
      }
    }
  }

  // Combine: inputs first, then outputs, then sync counter
  result.args.insert(result.args.end(), inputArgs.begin(), inputArgs.end());
  result.args.insert(result.args.end(), outputArgs.begin(), outputArgs.end());

  int totalBufferArgs = static_cast<int>(result.args.size());
  // Extra scalar args: n_elements (always) + sync_counter_ptr (cooperative) + phase_id (multi-phase)
  int extraScalarArgs = 1;  // n_elements
  if (needsGridSync) extraScalarArgs++;  // sync_counter_ptr
  if (useMultiPhaseLaunch) extraScalarArgs++;  // phase_id
  bool useIndirectArgs = (totalBufferArgs + extraScalarArgs) > TRITON_DIRECT_ARG_LIMIT;
  // Force indirect args when CUDA graph capture is enabled (see buildModule comment for rationale)
  if (!useIndirectArgs && sd::Environment::getInstance().tritonGraphCapture()) {
    useIndirectArgs = true;
    DSP_DIAG(COMPILE, "TritonIRBuilder::buildSectionedModule: forcing INDIRECT arg passing for graph capture "
              "compatibility (%d buffer args)", totalBufferArgs);
  }

  sd_debug("TritonIRBuilder::buildSectionedModule: %d input args, %d output args, %d total buffer args%s\n",
            static_cast<int>(inputArgs.size()), static_cast<int>(outputArgs.size()),
            totalBufferArgs, useIndirectArgs ? " (INDIRECT)" : " (direct)");

  // ── Step 3: Create MLIR module and function ──
  // Use thread-safe factory (loadDialect touches global DialectRegistry)
  auto* mlirContext = createMlirContextWithDialects();
  // The result owns the context and module from here on, so every early return
  // and every exception frees them.
  result.mlirContext = mlirContext;
  ModuleUnwindGuard moduleGuard{result};

  mlir::OpBuilder builder(mlirContext);
  auto loc = builder.getUnknownLoc();
  auto moduleOp = mlir::ModuleOp::create(loc);
  result.mlirModule = new mlir::ModuleOp(moduleOp);
  builder.setInsertionPointToEnd(moduleOp.getBody());

  // Function signature: buffer args + n_elements (i32) + sync_counter_ptr (ptr<i32>)
  std::vector<mlir::Type> funcArgTypes;
  auto i32Type = builder.getI32Type();

  if (!useIndirectArgs) {
    for (auto& arg : result.args) {
      auto elemType = getMLIRType(builder, arg.dtype);
      funcArgTypes.push_back(mlir::triton::PointerType::get(elemType, 1));
    }
  } else {
    auto i64Type = builder.getI64Type();
    funcArgTypes.push_back(mlir::triton::PointerType::get(i64Type, 1));
  }
  funcArgTypes.push_back(i32Type);  // n_elements
  // Sync counter pointer for section boundaries that require grid sync.
  if (needsGridSync) {
    funcArgTypes.push_back(mlir::triton::PointerType::get(i32Type, 1));  // sync_counter_ptr
  }
  // Phase ID for multi-phase launch (controls which sections execute)
  if (useMultiPhaseLaunch) {
    funcArgTypes.push_back(i32Type);  // phase_id
  }

  auto funcType = builder.getFunctionType(funcArgTypes, {});
  auto funcOp = builder.create<mlir::triton::FuncOp>(loc, result.kernelName, funcType);
  funcOp.setPublic();
  auto* entryBlock = funcOp.addEntryBlock();
  builder.setInsertionPointToStart(entryBlock);

  // Independent cast kernels load only the two pointers needed by an active
  // root, inside its uniform guard. Never cache those region-local SSA values.
  // Other kernels keep entry-block unpacking and its existing dominance contract.
  std::vector<mlir::Value> argUnpacked;
  if (useIndirectArgs && !deferCastPointers) {
    auto i64Type = builder.getI64Type();
    auto argArrayPtr = entryBlock->getArgument(0);
    for (int a = 0; a < totalBufferArgs; a++) {
      auto idxConst = builder.create<mlir::arith::ConstantIntOp>(loc, a, 64);
      auto elemPtr = builder.create<mlir::triton::AddPtrOp>(
          loc, argArrayPtr.getType(), argArrayPtr, idxConst);
      auto rawVal = builder.create<mlir::triton::LoadOp>(
          loc, elemPtr, mlir::triton::CacheModifier::NONE,
          mlir::triton::EvictionPolicy::NORMAL, false);
      auto& argDesc = result.args[a];
      auto elemType = getMLIRType(builder, argDesc.dtype);
      auto targetPtrType = mlir::triton::PointerType::get(elemType, 1);
      auto castPtr = builder.create<mlir::triton::IntToPtrOp>(loc, targetPtrType, rawVal);
      argUnpacked.push_back(castPtr);
    }
  }

  auto getBufferArg = [&](int a) -> mlir::Value {
    if (useIndirectArgs && deferCastPointers) {
      auto argArrayPtr = entryBlock->getArgument(0);
      auto index = builder.create<mlir::arith::ConstantIntOp>(loc, a, 64);
      auto address = builder.create<mlir::triton::AddPtrOp>(
          loc, argArrayPtr.getType(), argArrayPtr, index);
      auto raw = builder.create<mlir::triton::LoadOp>(
          loc, address, mlir::triton::CacheModifier::NONE,
          mlir::triton::EvictionPolicy::NORMAL, false);
      auto ptrType = mlir::triton::PointerType::get(getMLIRType(builder, result.args[a].dtype), 1);
      return builder.create<mlir::triton::IntToPtrOp>(loc, ptrType, raw);
    }
    if (useIndirectArgs) return argUnpacked[a];
    return entryBlock->getArgument(a);
  };

  int nElementsArgIdx = useIndirectArgs ? 1 : totalBufferArgs;
  auto nElementsArg = entryBlock->getArgument(nElementsArgIdx);
  int nextArgIdx = nElementsArgIdx + 1;
  mlir::Value syncCounterPtr;
  if (needsGridSync) {
    syncCounterPtr = entryBlock->getArgument(nextArgIdx++);
  }
  mlir::Value phaseIdArg;
  if (useMultiPhaseLaunch) {
    phaseIdArg = entryBlock->getArgument(nextArgIdx++);
  }

  // ── Step 4: Derive tile config and recompute section launch grid ──
  // Derive blockSize/numWarps/numStages from actual op categories and shapes
  // via selectTileConfig() which consults LaunchDims.h
  std::vector<TritonOpCategory> categories;
  std::vector<std::vector<LongType>> shapes;
  for (int i = startSlot; i <= endSlot; i++) {
    categories.push_back(getOpCategory(slots[i].ident.opName));
    if (slots[i].wiring.numOutputs > 0) {
      int outIdx = slots[i].wiring.outputSlotIndices[0];
      shapes.push_back(resolveShape(outIdx));
    } else {
      shapes.push_back({});
    }
  }
  int blockSize, numWarps, numStages;
  selectTileConfig(categories, shapes, blockSize, numWarps, numStages);
  if (sectionedBlockSizeOverride_ > 0) {
    if (blockSize != sectionedBlockSizeOverride_) {
      sd_debug("TritonIRBuilder::buildSectionedModule: overriding block size %d -> %d\n",
               blockSize, sectionedBlockSizeOverride_);
    }
    blockSize = sectionedBlockSizeOverride_;
  }
  const int attentionSharedMemLimitBytes = queryCudaSharedMemLimitBytes();
  // Largest shared-memory estimate of an emitted attention tile, for result.estimatedSharedMemBytes.
  int emittedAttentionSmemBytes = 0;

  auto sectionMaxElements = [&](const KernelSection& sec) -> LongType {
    LongType maxElements = 0;
    for (int si = sec.startSlot; si <= sec.endSlot; si++) {
      for (int o = 0; o < slots[si].wiring.numOutputs; o++) {
        int outIdx = slots[si].wiring.outputSlotIndices[o];
        auto outShape = resolveShape(outIdx);
        LongType elems = shapeLength(outShape);
        if (elems > maxElements) maxElements = elems;
      }
    }
    if (maxElements <= 0) {
      // Fallback for shape-only/meta ops: derive from consumed inputs.
      for (int si = sec.startSlot; si <= sec.endSlot; si++) {
        for (int inp = 0; inp < slots[si].wiring.numInputs; inp++) {
          int srcIdx = slots[si].wiring.inputSourceIndices[inp];
          auto inShape = resolveShape(srcIdx);
          LongType elems = shapeLength(inShape);
          if (elems > maxElements) maxElements = elems;
        }
      }
    }
    return maxElements;
  };

  // Each attention slot's contract, as identifySections also read it.
  std::unordered_map<int, AttentionContract> attentionContracts;
  auto describeAttention = [&](int slotIdx) -> const AttentionContract& {
    auto known = attentionContracts.find(slotIdx);
    if (known == attentionContracts.end()) {
      known = attentionContracts.emplace(slotIdx, describeAttentionContract(
          slots, slotIdx, totalSlots, outputSlots, totalOutputSlots, externalInputs, numExternalInputs,
          requestedOutputSlotIndices, numRequestedOutputs)).first;
    }
    return known->second;
  };

  auto deriveAttentionGrid = [&](const KernelSection& sec) -> std::pair<int, int> {
    int batchSize = std::max(1, sec.batchSize);
    int numHeads = std::max(1, sec.numHeads);
    int seqQ = std::max(1, sec.seqQ);
    int seqK = std::max(1, sec.seqK);
    int headDim = std::max(1, sec.headDim);

    // The emit pass tiles with the contract's dimensions, so the grid uses them
    // too. An unsupported op keeps the section defaults; its emit rejects the range.
    for (int si = sec.startSlot; si <= sec.endSlot; si++) {
      if (getOpCategory(slots[si].ident.opName) != TritonOpCategory::FUSED_ATTENTION) continue;
      const AttentionContract& attn = describeAttention(si);
      if (attn.supported()) {
        batchSize = attn.batch;
        numHeads = attn.qHeads;
        seqQ = attn.seqQ;
        seqK = attn.seqK;
        headDim = attn.headDim;
      }
      break;
    }

    auto attnTile = chooseFusedAttentionTileConfig(
        batchSize, numHeads, seqQ, seqK, headDim, attentionSharedMemLimitBytes);
    int blockMForAttn = std::max(1, attnTile.blockM);

    int gridX = std::max(1, batchSize * numHeads);
    int gridY = std::max(1, (seqQ + blockMForAttn - 1) / blockMForAttn);
    return {gridX, gridY};
  };

  // Geometry of an rms_norm_linear / fused_gemm_swiglu slot as its tiled kernel
  // indexes it: x is a dense [M, K] matrix with M = length(x) / K, W (and W_gate)
  // a dense [K, N] matrix, gamma a dense [K] vector, and the output a dense
  // [M, N] matrix. A slot outside that contract fails the compile, so the range
  // runs natively.
  struct TiledGemmSlot {
    int x, mid, w, out;  // mid is gamma (rms_norm_linear) or W_gate (fused_gemm_swiglu)
    int M, N, K;
    TiledGemmBlocks blocks;
  };
  auto resolveTiledGemm = [&](int si) -> TiledGemmSlot {
    const auto& slot = slots[si];
    auto reject = [&](const std::string& why) {
      std::string msg = "TritonIRBuilder::buildSectionedModule: " + slot.ident.opName + " at slot " +
                        std::to_string(si) + " " + why;
      THROW_EXCEPTION(msg.c_str());
    };
    if (slot.wiring.numInputs != 3 || slot.wiring.numOutputs != 1)
      reject("needs three inputs and one output");
    TiledGemmSlot g{slot.wiring.inputSourceIndices[0], slot.wiring.inputSourceIndices[1],
                    slot.wiring.inputSourceIndices[2], slot.wiring.outputSlotIndices[0], 0, 0, 0, {}};
    for (int operand : {g.x, g.mid, g.w, g.out}) {
      const auto dims = resolveShape(operand);
      const auto strides = resolveStrides(operand);
      const std::string name = "operand " + std::to_string(operand);
      if (dims.empty()) reject("has no resolved shape for " + name);
      const DataType dtype = resolveDtype(operand);
      if (dtype != FLOAT32 && dtype != HALF && dtype != BFLOAT16)
        reject("has " + name + " of dtype " + DataTypeUtils::asString(dtype) + "; the tiled kernel takes FLOAT, HALF or BFLOAT16");
      if (strides.size() != dims.size() || !operandIsRowMajor(dims, strides))
        reject("has " + name + " that is not dense C-order");
      if (shapeLength(dims) > static_cast<LongType>(std::numeric_limits<int>::max()))
        reject("has " + name + " beyond i32 addressing");
    }
    const auto xDims = resolveShape(g.x);
    const auto midDims = resolveShape(g.mid);
    const auto wDims = resolveShape(g.w);
    if (xDims.size() < 2) reject("needs an input of rank >= 2");
    const LongType K = xDims.back();
    const LongType xLength = shapeLength(xDims);
    if (K <= 0 || xLength <= 0) reject("has an empty input");
    if (wDims.size() != 2 || wDims[0] != K || wDims[1] <= 0)
      reject("needs a nonempty [" + std::to_string(K) + ", N] weight");
    const LongType M = xLength / K;
    const LongType N = wDims[1];
    if (slot.ident.opName == "rms_norm_linear") {
      if (midDims.size() != 1 || midDims[0] != K) reject("needs gamma of length " + std::to_string(K));
      if (resolveDtype(g.out) != resolveDtype(g.x)) reject("needs the output dtype to match the input");
    } else {
      if (midDims != wDims) reject("needs W_gate and W_up of the same shape");
      if (resolveDtype(g.mid) != resolveDtype(g.w)) reject("needs W_gate and W_up of the same dtype");
    }
    if (shapeLength(resolveShape(g.out)) != M * N) reject("has an output that is not [M, N]");
    g.M = static_cast<int>(M);
    g.N = static_cast<int>(N);
    g.K = static_cast<int>(K);
    g.blocks = chooseTiledGemmBlocks(M);
    return g;
  };

  auto computeSectionBlocks = [&](const KernelSection& sec) -> int {
    // Every output tile needs an active program: the section guard idles
    // programs at or past the grid requirement.
    if (sec.type == KernelSectionType::MATMUL && rangeHasTiledGemmOp(slots, sec.startSlot, sec.endSlot)) {
      LongType tiles = 1;
      bool laneIndexedMatmul = false;
      for (int si = sec.startSlot; si <= sec.endSlot; si++) {
        if (!isTiledGemmOp(slots[si].ident.opName)) {
          laneIndexedMatmul |= getOpCategory(slots[si].ident.opName) == TritonOpCategory::MATMUL;
          continue;
        }
        const auto g = resolveTiledGemm(si);
        const LongType sectionTiles = static_cast<LongType>((g.M + g.blocks.m - 1) / g.blocks.m) *
                                      ((g.N + g.blocks.n - 1) / g.blocks.n);
        tiles = std::max(tiles, sectionTiles);
      }
      // A lane-indexed matmul sharing the section still needs its element blocks;
      // without one, extra programs would only idle at every phase barrier.
      if (laneIndexedMatmul)
        tiles = std::max(tiles, (sectionMaxElements(sec) + blockSize - 1) / blockSize);
      return static_cast<int>(std::min<LongType>(tiles, std::numeric_limits<int>::max()));
    }

    if (sec.type == KernelSectionType::FUSED_ATTENTION) {
      auto attnGrid = deriveAttentionGrid(sec);
      LongType blocks64 = static_cast<LongType>(attnGrid.first) * attnGrid.second;
      if (blocks64 > static_cast<LongType>(2147483647)) blocks64 = static_cast<LongType>(2147483647);
      return static_cast<int>(std::max<LongType>(1, blocks64));
    }

    if (sec.type == KernelSectionType::NORMALIZATION) {
      LongType numRows = 0;
      for (int si = sec.startSlot; si <= sec.endSlot && numRows <= 0; si++) {
        if (slots[si].wiring.numInputs < 1) continue;
        auto inputShape = resolveShape(slots[si].wiring.inputSourceIndices[0]);
        LongType totalElements = shapeLength(inputShape);
        LongType logicalRowLen = inputShape.empty() ? 0 : inputShape.back();
        if (totalElements > 0 && logicalRowLen > 0) {
          numRows = std::max<LongType>(1, (totalElements + logicalRowLen - 1) / logicalRowLen);
        }
      }
      if (numRows > static_cast<LongType>(2147483647)) {
        numRows = static_cast<LongType>(2147483647);
      }
      if (numRows > 0) {
        return static_cast<int>(numRows);
      }
    }

    LongType maxElements = sectionMaxElements(sec);
    if (maxElements <= 0) {
      return std::max(1, sec.gridRequirement);
    }

    LongType blocks64 = (maxElements + blockSize - 1) / blockSize;
    if (blocks64 > static_cast<LongType>(2147483647)) blocks64 = static_cast<LongType>(2147483647);
    return static_cast<int>(std::max<LongType>(1, blocks64));
  };

  auto recomputeSectionGridRequirements = [&]() -> int {
    int maxGrid = 1;
    for (auto& sec : sections) {
      sec.gridRequirement = computeSectionBlocks(sec);
      if (sec.gridRequirement > maxGrid) maxGrid = sec.gridRequirement;
    }
    return maxGrid;
  };

  int maxSectionGrid = recomputeSectionGridRequirements();
  if (needsGridSync) {
    const int coopTargetBlocks = std::max(1, getSectionedCooperativeTargetBlocks());
    const int initialBlockSize = blockSize;
    while (maxSectionGrid > coopTargetBlocks && blockSize < 16384) {
      blockSize <<= 1;
      maxSectionGrid = recomputeSectionGridRequirements();
    }
    if (blockSize != initialBlockSize) {
      DSP_DIAG(COMPILE, "TritonIRBuilder::buildSectionedModule: tuned cooperative block size %d -> %d "
                "(targetBlocks=%d, resultingGrid=%d)",
                initialBlockSize, blockSize, coopTargetBlocks, maxSectionGrid);
    }
  }

  if (useMultiPhaseLaunch) {
    // Phase launch grids must reflect the final per-section grid requirements
    // after the section grid pass above, not the provisional values seen when
    // the phase list was first constructed.
    for (auto& phase : launchPhases) {
      int phaseGrid = 1;
      for (int s = phase.startSection; s <= phase.endSection; s++) {
        if (sections[s].gridRequirement > phaseGrid) {
          phaseGrid = sections[s].gridRequirement;
        }
      }
      phase.gridX = phaseGrid;
    }
  }

  unsigned int fixedGridX = static_cast<unsigned int>(std::max(1, maxSectionGrid));
  unsigned int fixedGridY = 1;
  unsigned int fixedGridZ = 1;
  // Only a lone attention section gets the 2D (batch * heads, q tile) grid.
  // Every other sectioned kernel launches 1D, sized to its largest section.
  const bool attentionOwnsGrid =
      sections.size() == 1 && sections[0].type == KernelSectionType::FUSED_ATTENTION;
  if (attentionOwnsGrid) {
    auto attnGrid = deriveAttentionGrid(sections[0]);
    fixedGridX = static_cast<unsigned int>(std::max(1, attnGrid.first));
    fixedGridY = static_cast<unsigned int>(std::max(1, attnGrid.second));
    LongType totalBlocks = static_cast<LongType>(fixedGridX) * fixedGridY;
    if (totalBlocks > maxSectionGrid) {
      maxSectionGrid = static_cast<int>(std::min<LongType>(totalBlocks, static_cast<LongType>(2147483647)));
    }
  }

  auto i32TensorType = mlir::RankedTensorType::get({blockSize}, i32Type);

  auto pid = builder.create<mlir::triton::GetProgramIdOp>(
      loc, i32Type, mlir::triton::ProgramIDDim::X);

  // Program coordinates for an attention emitter, which reads (batch * heads,
  // q tile) from program ids (x, y). Under the 1D launch program_id(y) is 0, so
  // both are decoded from the linear pid; without that, every block past the
  // first batchHeads indexes batch = pid / numQHeads out of range. Rejects the
  // build when the launch does not cover every tile the emitter needs.
  auto attentionProgramIds = [&](const KernelSection& sec, int slotIdx, int batchSize,
                                 int numQHeads, int seqQ, int blockM)
      -> std::pair<mlir::Value, mlir::Value> {
    const LongType batchHeads = static_cast<LongType>(batchSize) * numQHeads;
    const LongType qTiles = (static_cast<LongType>(seqQ) + blockM - 1) / blockM;
    const LongType launchedBatchHeads = attentionOwnsGrid ? static_cast<LongType>(fixedGridX)
                                                          : static_cast<LongType>(sec.gridRequirement);
    const LongType launchedQTiles = attentionOwnsGrid ? static_cast<LongType>(fixedGridY) : 1;
    const bool covered = attentionOwnsGrid
        ? (batchHeads == launchedBatchHeads && qTiles <= launchedQTiles)
        : (batchHeads * qTiles <= launchedBatchHeads);
    if (!covered) {
      std::string msg = "TritonIRBuilder::buildSectionedModule: attention at slot " +
                        std::to_string(slotIdx) + " needs " + std::to_string(batchHeads) +
                        " batch-heads x " + std::to_string(qTiles) + " q tiles (BM=" +
                        std::to_string(blockM) + ") but launches " +
                        std::to_string(launchedBatchHeads) + " x " + std::to_string(launchedQTiles);
      THROW_EXCEPTION(msg.c_str());
    }
    if (attentionOwnsGrid) return {mlir::Value(), mlir::Value()};
    auto batchHeadsConst = builder.create<mlir::arith::ConstantIntOp>(
        loc, static_cast<int>(batchHeads), 32);
    mlir::Value batchHeadPid = builder.create<mlir::arith::RemSIOp>(loc, pid, batchHeadsConst);
    mlir::Value qTilePid = builder.create<mlir::arith::DivSIOp>(loc, pid, batchHeadsConst);
    return {batchHeadPid, qTilePid};
  };

  // ── Step 5: SSA value map and arg lookup ──
  std::unordered_map<int, mlir::Value> ssaValues;
  std::unordered_map<int, int> slotToArgIdx;
  std::unordered_set<int> customStoredOutputs;
  for (int a = 0; a < static_cast<int>(result.args.size()); a++) {
    slotToArgIdx[result.args[a].slotIndex] = a;
  }

  auto getSlotArgPtr = [&](int slotIdx) -> mlir::Value {
    auto it = slotToArgIdx.find(slotIdx);
    if (it != slotToArgIdx.end()) return getBufferArg(it->second);
    return mlir::Value();
  };

  // Helper: resolve source index to NDArray*
  auto resolveArr = [&](int srcIdx) -> NDArray* {
    if (srcIdx < 0) {
      int extIdx = -(srcIdx + 1);
      return (extIdx < numExternalInputs && externalInputs) ? externalInputs[extIdx] : nullptr;
    }
    return (srcIdx >= 0 && srcIdx < totalOutputSlots && outputSlots) ? outputSlots[srcIdx] : nullptr;
  };
  // A reduction's axes tensor (input 1) when its values are fixed for every execution.
  auto getSlotAxesArray = [&](const NativeSlot& reductionSlot, std::string& why) -> NDArray* {
    return resolveConstantAxesArray(slots, totalSlots, reductionSlot, resolveArr, why);
  };

  // clip_by_value with the native contract for every section emitter (pointwise,
  // demand-driven domains, normalization and matmul epilogues); see
  // emitNativeClipByValue. Returns null and sets reason when the form cannot be
  // expressed exactly; callers then fail the module build. Unlike resolveDtype this
  // never guesses FLOAT32 for an unknown dtype.
  auto emitSectionClipByValue = [&](int si, mlir::Value x, std::string& reason) -> mlir::Value {
    auto dtypeOf = [&](int src) -> DataType {
      if (auto* arr = resolveArr(src)) return arr->dataType();
      auto cit = cachedShapeInfoMap.find(src);
      if (cit != cachedShapeInfoMap.end() && cit->second) return ArrayOptions::dataType(cit->second);
      auto argIt = slotToArgIdx.find(src);
      return argIt != slotToArgIdx.end() ? result.args[argIt->second].dtype : DataType::UNKNOWN;
    };
    auto lengthOf = [&](int src) -> LongType {
      if (auto* arr = resolveArr(src)) return arr->lengthOf();
      auto cit = cachedShapeInfoMap.find(src);
      if (cit != cachedShapeInfoMap.end() && cit->second)
        return shape::isEmptyConst(cit->second) ? 0 : shape::length(cit->second);
      return 0;
    };
    const DataType xDtype = dtypeOf(slots[si].wiring.inputSourceIndices[0]);
    mlir::Type xStorageType;
    if (xDtype != DataType::UNKNOWN) xStorageType = getMLIRType(builder, xDtype);
    return emitClipByValueSlot(builder, loc, slots, startSlot, endSlot, si, x, xDtype, xStorageType,
                               getSlotArgPtr, dtypeOf, lengthOf, reason);
  };

  // Helper: load a buffer into a 1D block-sized tensor
  auto loadBlock = [&](int slotIdx, DataType /*dtype*/) -> mlir::Value {
    auto argPtr = getSlotArgPtr(slotIdx);
    if (!argPtr) return mlir::Value();
    // Derive pointer type from the actual MLIR arg (NOT from dtype parameter)
    auto ptrType = mlir::cast<mlir::triton::PointerType>(argPtr.getType());
    auto ptrTensorType = mlir::RankedTensorType::get({blockSize}, ptrType);
    auto blockSizeConst = builder.create<mlir::arith::ConstantIntOp>(loc, blockSize, 32);
    auto offsetBase = builder.create<mlir::arith::MulIOp>(loc, pid, blockSizeConst);
    auto range = builder.create<mlir::triton::MakeRangeOp>(loc, i32TensorType, 0, blockSize);
    auto splatBase = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, offsetBase);
    auto offsets = builder.create<mlir::arith::AddIOp>(loc, splatBase, range);

    // Use per-slot element count when available.
    // A global n_elements can be larger than this slot (e.g., concat/split chains),
    // which would allow out-of-bounds loads while populating section SSA values.
    // A rank-0 slot has an empty shape but one element; only an unresolved
    // slot (-1) falls back to the section-wide count.
    mlir::Value slotNValue = nElementsArg;
    auto slotShape = resolveShape(slotIdx);
    LongType slotElements = resolveLength(slotIdx);
    if (slotElements >= 0) {
      if (slotElements > static_cast<LongType>(2147483647)) {
        std::string msg = "TritonIRBuilder::buildSectionedModule: slot " + std::to_string(slotIdx) + " has " +
                          std::to_string(slotElements) + " elements, beyond i32 section addressing";
        THROW_EXCEPTION(msg.c_str());
      }
      slotNValue = builder.create<mlir::arith::ConstantIntOp>(
          loc, static_cast<int>(slotElements), 32);
    }

    auto splatN = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, slotNValue);
    auto mask = builder.create<mlir::arith::CmpIOp>(
        loc, mlir::arith::CmpIPredicate::slt, offsets, splatN);
    auto splatPtr = builder.create<mlir::triton::SplatOp>(loc, ptrTensorType, argPtr);
    // Section emitters store a view output through its own strides; reload
    // each logical lane from the same physical element.
    mlir::Value address = offsets;
    if (!slotShape.empty())
      address = emitOperandOffset(builder, loc, offsets, slotShape, resolveStrides(slotIdx));
    auto ptrs = builder.create<mlir::triton::AddPtrOp>(loc, ptrTensorType, splatPtr, address);
    return builder.create<mlir::triton::LoadOp>(loc, ptrs.getResult(), mask.getResult(),
        mlir::Value(), mlir::triton::CacheModifier::NONE,
        mlir::triton::EvictionPolicy::NORMAL, false);
  };

  // A fused consumer must observe the same low-precision value as an
  // unfused consumer loading the producer's output. Use cached shape dtype
  // as well as live arrays: internal buffers may have been released already.
  auto roundSectionOutput = [&](mlir::Value value, int outIdx) -> mlir::Value {
    if (!value) return value;
    auto computeType = getElementType(value);
    auto dtype = resolveDtype(outIdx);
    if (!mlir::isa<mlir::FloatType>(computeType) ||
        (dtype != DataType::HALF && dtype != DataType::BFLOAT16)) return value;
    auto storageType = getMLIRType(builder, dtype);
    if (computeType == storageType) return value;
    auto stored = castTo(builder, loc, value, storageType);
    return castTo(builder, loc, stored, computeType);
  };

  // Absorbed matmul and normalization epilogues run in their producer's lane
  // space: lane i is element i of `laneShape` in row-major order. An operand
  // loaded from memory is addressed through its own broadcast and strides (a
  // bias or scalar included); an output must span the lane space and is stored
  // through its own strides. A null offset means the operand cannot be
  // addressed that way, and the caller fails the module.
  auto epilogueOffsets = [&](int src, mlir::Value lanes, const std::vector<LongType>& laneShape,
                             bool output) -> mlir::Value {
    if (resolveLength(src) <= 0) return {};
    const auto shape = resolveShape(src);
    const auto strides = resolveStrides(src);
    if (!output) return emitBroadcastOperandOffset(builder, loc, lanes, laneShape, shape, strides);
    if (shapeElements(shape) != shapeElements(laneShape) || !broadcastsTo(shape, laneShape)) return {};
    return emitOperandOffset(builder, loc, lanes, shape, strides);
  };

  // Data-movement and convolution sections bake a slot's geometry into the
  // kernel. A slot the baked kernel cannot reproduce exactly fails the
  // compile, and the range runs natively instead.
  auto rejectSlot = [&](int si, const std::string& why) {
    std::string msg = "TritonIRBuilder::buildSectionedModule: " + slots[si].ident.opName + " at slot " +
                      std::to_string(si) + " " + why;
    THROW_EXCEPTION(msg.c_str());
  };
  // Element count of an operand; section lanes address it with i32.
  auto sectionElements = [&](int si, int srcIdx) -> int {
    const LongType length = resolveLength(srcIdx);
    if (length < 0) rejectSlot(si, "has an unresolved operand " + std::to_string(srcIdx));
    if (length > static_cast<LongType>(std::numeric_limits<int>::max()))
      rejectSlot(si, "has an operand of " + std::to_string(length) + " elements, beyond i32 section addressing");
    return static_cast<int>(length);
  };
  auto boundSlotArg = [&](int si, int srcIdx) -> mlir::Value {
    auto ptr = getSlotArgPtr(srcIdx);
    if (!ptr) rejectSlot(si, "has no kernel argument for operand " + std::to_string(srcIdx));
    return ptr;
  };

  // ── Step 6: Emit sections ──
  const auto& opTable = getOpTable();
  int sectionBarrierCount = 0;

  // Build section-to-phase mapping for multi-phase launch
  std::vector<int> sectionPhase(sections.size(), 0);  // phase index per section
  if (useMultiPhaseLaunch) {
    for (size_t p = 0; p < launchPhases.size(); p++) {
      for (int s = launchPhases[p].startSection; s <= launchPhases[p].endSection; s++) {
        sectionPhase[s] = static_cast<int>(p);
      }
    }
  }

  for (size_t secIdx = 0; secIdx < sections.size(); secIdx++) {
    auto& sec = sections[secIdx];

    sd_debug("TritonIRBuilder::buildSectionedModule: emitting section %d/%d type=%d slots[%d-%d]\n",
              static_cast<int>(secIdx), static_cast<int>(sections.size()),
              static_cast<int>(sec.type), sec.startSlot, sec.endSlot);

    // Before each section (except the first), insert a cooperative grid sync
    // barrier if needed. Multi-phase launch doesn't need in-kernel barriers
    // (kernel launch provides implicit global sync between phases).
    if (secIdx > 0 && needsGridSync && sectionNeedsBarrier[secIdx]) {
      LongType threshold64 =
          static_cast<LongType>(sectionBarrierCount + 1) * static_cast<LongType>(maxSectionGrid);
      if (threshold64 > static_cast<LongType>(2147483647)) {
        threshold64 = static_cast<LongType>(2147483647);
      }
      auto numBlocksVal = builder.create<mlir::arith::ConstantIntOp>(
          loc, static_cast<int>(threshold64), 32);
      emitGridSync(builder, loc, syncCounterPtr, numBlocksVal);
      sectionBarrierCount++;
      sd_debug("TritonIRBuilder::buildSectionedModule: inserted grid sync barrier before section %d\n",
                static_cast<int>(secIdx));
    }

    // For multi-phase launch: guard each section by its phase_id.
    // Sections only execute when the host-supplied phase_id matches their phase.
    mlir::scf::IfOp phaseIf;
    if (useMultiPhaseLaunch) {
      auto phaseConst = builder.create<mlir::arith::ConstantIntOp>(
          loc, sectionPhase[secIdx], 32);
      auto phaseMatch = builder.create<mlir::arith::CmpIOp>(
          loc, mlir::arith::CmpIPredicate::eq, phaseIdArg, phaseConst);
      phaseIf = builder.create<mlir::scf::IfOp>(loc, phaseMatch, /*withElseRegion=*/false);
      builder.setInsertionPointToStart(&phaseIf.getThenRegion().front());
    }

    // Guard each section by its own grid requirement. Blocks outside this
    // section's range must no-op.
    auto secGridConst = builder.create<mlir::arith::ConstantIntOp>(
        loc, std::max(1, sec.gridRequirement), 32);
    auto secActive = builder.create<mlir::arith::CmpIOp>(
        loc, mlir::arith::CmpIPredicate::slt, pid, secGridConst);
    auto secIf = builder.create<mlir::scf::IfOp>(loc, secActive, /*withElseRegion=*/false);
    builder.setInsertionPointToStart(&secIf.getThenRegion().front());

    // Section bodies are emitted in distinct scf.if regions. Values from one
    // section region do not dominate sibling section regions, so keep this map
    // section-local and force cross-section values through explicit buffers.
    ssaValues.clear();

    // ── Comprehensive per-section compile-time diagnostics ──
    // Logs EVERY section with ALL slots, inputs, outputs, shapes, args.
    // Zero cost when DSP_DIAG is disabled.
    if (DSP_DIAG_ENABLED(COMPILE)) {
      auto sectionTypeName = [](KernelSectionType t) -> const char* {
        switch (t) {
          case KernelSectionType::ELEMENTWISE: return "ELEMENTWISE";
          case KernelSectionType::IDENTITY: return "IDENTITY";
          case KernelSectionType::CONSTANT_GENERATION: return "CONSTANT_GENERATION";
          case KernelSectionType::REDUCTION: return "REDUCTION";
          case KernelSectionType::NORMALIZATION: return "NORMALIZATION";
          case KernelSectionType::MATMUL: return "MATMUL";
          case KernelSectionType::FUSED_ATTENTION: return "FUSED_ATTENTION";
          case KernelSectionType::GATHER: return "GATHER";
          case KernelSectionType::GATHER_ND: return "GATHER_ND";
          case KernelSectionType::CONCAT: return "CONCAT";
          case KernelSectionType::SPLIT: return "SPLIT";
          case KernelSectionType::SPLIT_V: return "SPLIT_V";
          case KernelSectionType::STACK: return "STACK";
          case KernelSectionType::TILE: return "TILE";
          case KernelSectionType::STRIDED_SLICE: return "STRIDED_SLICE";
          case KernelSectionType::SCATTER_ND: return "SCATTER_ND";
          case KernelSectionType::SCATTER_ND_UPDATE: return "SCATTER_ND_UPDATE";
          case KernelSectionType::SHAPE_MANIPULATION: return "SHAPE_MANIPULATION";
          case KernelSectionType::CONVOLUTION: return "CONVOLUTION";
          default: return "UNKNOWN";
        }
      };
      auto fmtShapeVec = [](const std::vector<LongType>& s) -> std::string {
        std::string r;
        for (size_t i = 0; i < s.size(); i++) { if (i) r += ","; r += std::to_string(s[i]); }
        return r.empty() ? "empty" : r;
      };

      // Section header
      DSP_DIAG(COMPILE, "SECTION[%d] type=%s slots=[%d-%d] grid=%d phase=%d",
                static_cast<int>(secIdx), sectionTypeName(sec.type),
                sec.startSlot, sec.endSlot, sec.gridRequirement,
                useMultiPhaseLaunch ? sectionPhase[secIdx] : -1);

      // Every slot in this section
      for (int si = sec.startSlot; si <= sec.endSlot; si++) {
        auto& slot = slots[si];
        DSP_DIAG(COMPILE, "  SLOT[%d] op='%s' inputs=%d outputs=%d iArgs=%d tArgs=%d bArgs=%d "
                  "identity=%d view=%d fused=%d zeroOut=%d",
                  si, slot.ident.opName.c_str(), slot.wiring.numInputs, slot.wiring.numOutputs,
                  slot.args.numIArgs, slot.args.numTArgs, slot.args.numBArgs,
                  slot.isIdentityOp() ? 1 : 0, slot.isViewCapableOp() ? 1 : 0,
                  slot.isInPlaceFused() ? 1 : 0, slot.needsZeroedOutput() ? 1 : 0);

        // Every input for this slot
        for (int inp = 0; inp < slot.wiring.numInputs; inp++) {
          int srcIdx = slot.wiring.inputSourceIndices[inp];
          auto srcShape = resolveShape(srcIdx);
          // srcIdx is an output-slot index, not a step index: label it with the producing op.
          const char* srcOp = srcIdx < 0 ? "EXT" : "?";
          const int srcStep = dsp::findProducingStepForOutputSlot(slots, totalSlots, srcIdx);
          if (srcStep >= 0) srcOp = slots[srcStep].ident.opName.c_str();
          bool exists = false;
          LongType len = -1;
          if (srcIdx >= 0 && srcIdx < totalOutputSlots && outputSlots && outputSlots[srcIdx]) {
            exists = true; len = outputSlots[srcIdx]->lengthOf();
          } else if (srcIdx < 0) {
            int ei = -(srcIdx + 1);
            if (ei < numExternalInputs && externalInputs && externalInputs[ei]) {
              exists = true; len = externalInputs[ei]->lengthOf();
            }
          }
          std::string cachedStr = "none";
          auto cit = cachedShapeInfoMap.find(srcIdx);
          if (cit != cachedShapeInfoMap.end() && cit->second) {
            LongType cRank = shape::rank(cit->second);
            cachedStr = "[";
            for (int d = 0; d < cRank; d++) {
              if (d) cachedStr += ",";
              cachedStr += std::to_string(shape::shapeOf(cit->second)[d]);
            }
            cachedStr += "]";
          }
          DSP_DIAG(COMPILE, "    input[%d] src=%d op='%s' shape=[%s] exists=%d len=%lld cached=%s",
                    inp, srcIdx, srcOp, fmtShapeVec(srcShape).c_str(),
                    exists, (long long)len, cachedStr.c_str());
        }

        // Every output for this slot
        for (int outp = 0; outp < slot.wiring.numOutputs; outp++) {
          int outIdx = slot.wiring.outputSlotIndices[outp];
          auto outShape = resolveShape(outIdx);
          bool outExists = (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots && outputSlots[outIdx]);
          LongType outLen = outExists ? outputSlots[outIdx]->lengthOf() : -1;
          DSP_DIAG(COMPILE, "    output[%d] slot=%d shape=[%s] exists=%d len=%lld",
                    outp, outIdx, fmtShapeVec(outShape).c_str(),
                    outExists, (long long)outLen);
        }

        // iArgs
        if (slot.args.numIArgs > 0 && slot.args.iArgs) {
          std::string iStr;
          for (int a = 0; a < slot.args.numIArgs && a < 20; a++) {
            if (a) iStr += ",";
            iStr += std::to_string(slot.args.iArgs[a]);
          }
          if (slot.args.numIArgs > 20) iStr += "...";
          DSP_DIAG(COMPILE, "    iArgs=[%s] (%d total)", iStr.c_str(), slot.args.numIArgs);
        }

        // tArgs
        if (slot.args.numTArgs > 0 && slot.args.tArgs) {
          char tBuf[512] = {0};
          int toff = 0;
          for (int a = 0; a < slot.args.numTArgs && a < 10 && toff < 480; a++) {
            toff += snprintf(tBuf + toff, sizeof(tBuf) - toff, "%s%.6g", a > 0 ? "," : "", slot.args.tArgs[a]);
          }
          if (slot.args.numTArgs > 10) strncat(tBuf, "...", sizeof(tBuf) - strlen(tBuf) - 1);
          DSP_DIAG(COMPILE, "    tArgs=[%s] (%d total)", tBuf, slot.args.numTArgs);
        }

        // bArgs
        if (slot.args.numBArgs > 0 && slot.args.bArgs) {
          std::string bStr;
          for (int a = 0; a < slot.args.numBArgs && a < 10; a++) {
            if (a) bStr += ",";
            bStr += slot.args.bArgs[a] ? "true" : "false";
          }
          DSP_DIAG(COMPILE, "    bArgs=[%s] (%d total)", bStr.c_str(), slot.args.numBArgs);
        }
      }
    }

    // Emit section body based on type
    switch (sec.type) {
      case KernelSectionType::ELEMENTWISE:
      case KernelSectionType::IDENTITY:
      case KernelSectionType::CONSTANT_GENERATION:
      case KernelSectionType::REDUCTION:
      case KernelSectionType::NORMALIZATION: {
        // ── Element-wise section: 1D skeleton for the ops in this section ──
        auto blockSizeConst = builder.create<mlir::arith::ConstantIntOp>(loc, blockSize, 32);
        auto offsetBase = builder.create<mlir::arith::MulIOp>(loc, pid, blockSizeConst);
        auto range = builder.create<mlir::triton::MakeRangeOp>(loc, i32TensorType, 0, blockSize);
        auto splatBase = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, offsetBase);
        auto offsets = builder.create<mlir::arith::AddIOp>(loc, splatBase, range);

        // Load inputs that aren't already in SSA map, with broadcast indexing
        // Compute max output elements and shape for this section (for broadcast detection)
        LongType secMaxOutputElements = 0;
        std::vector<LongType> secMaxOutputShape;
        for (int si = sec.startSlot; si <= sec.endSlot; si++) {
          for (int o = 0; o < slots[si].wiring.numOutputs; o++) {
            int outIdx = slots[si].wiring.outputSlotIndices[o];
            auto outShape = resolveShape(outIdx);
            LongType oElems = 1;
            for (auto d : outShape) oElems *= d;
            if (oElems > secMaxOutputElements) {
              secMaxOutputElements = oElems;
              secMaxOutputShape = outShape;
            }
          }
        }
        // Fallback: if output shapes unavailable, use max input elements
        if (secMaxOutputElements <= 1) {
          for (int si = sec.startSlot; si <= sec.endSlot; si++) {
            for (int inp = 0; inp < slots[si].wiring.numInputs; inp++) {
              int srcIdx = slots[si].wiring.inputSourceIndices[inp];
              auto argIt = slotToArgIdx.find(srcIdx);
              if (argIt == slotToArgIdx.end()) continue;
              auto& argDesc = result.args[argIt->second];
              LongType iElems = 1;
              for (auto d : argDesc.shape) iElems *= d;
              if (iElems > secMaxOutputElements) {
                secMaxOutputElements = iElems;
                secMaxOutputShape = argDesc.shape;
              }
            }
          }
        }

        mlir::Value sectionNValue = nElementsArg;
        if (secMaxOutputElements > 0) {
          if (secMaxOutputElements > static_cast<LongType>(2147483647)) {
            secMaxOutputElements = static_cast<LongType>(2147483647);
          }
          sectionNValue = builder.create<mlir::arith::ConstantIntOp>(
              loc, static_cast<int>(secMaxOutputElements), 32);
        }
        auto splatN = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, sectionNValue);
        auto mask = builder.create<mlir::arith::CmpIOp>(
            loc, mlir::arith::CmpIPredicate::slt, offsets, splatN);

        // Only pure pointwise sections may be recomputed under a consumer's
        // coordinates. Reduction, normalization, generation and assignment
        // sections retain their ordered/specialized emission contracts.
        auto isPointwise = [&](int si) {
          const auto& slot = slots[si];
          auto cat = getOpCategory(slot.ident.opName);
          if (slot.wiring.numOutputs != 1) return false;
          if (cat == TritonOpCategory::IDENTITY) {
            const std::string opKey = tritonOpKey(slot);
            return opKey != "assign" && (slot.wiring.numInputs == 1 ||
                opKey == "broadcast_to");
          }
          return cat == TritonOpCategory::BINARY_ELEMENTWISE ||
                 cat == TritonOpCategory::UNARY_ELEMENTWISE ||
                 cat == TritonOpCategory::COMPARISON ||
                 cat == TritonOpCategory::LOGICAL ||
                 cat == TritonOpCategory::TERNARY || cat == TritonOpCategory::CAST;
        };
        bool domainEvaluation = sec.type == KernelSectionType::ELEMENTWISE ||
                                sec.type == KernelSectionType::IDENTITY;
        for (int si = sec.startSlot; si <= sec.endSlot; ++si)
          domainEvaluation = domainEvaluation && isPointwise(si);

        bool skipGenericPreload = domainEvaluation ||
                                  (sec.type == KernelSectionType::NORMALIZATION);
        if (!skipGenericPreload) {
          for (int si = sec.startSlot; si <= sec.endSlot; si++) {
            // For broadcast_to (IDENTITY with 2 inputs): skip input[1] (shape tensor).
            // The shape tensor is metadata only — it describes the target shape but
            // carries no data needed for the kernel. Loading it would read integer
            // shape values as float, producing garbage.
            auto slotCat = getOpCategoryFromName(slots[si].ident.opName);
            bool isBroadcastTo = false;
            if (slotCat == TritonOpCategory::IDENTITY && slots[si].wiring.numInputs == 2) {
              isBroadcastTo = slots[si].ident.opName == "broadcast_to";
            }
            // clipbyvalue with bound inputs reads ELEMENT 0 of inputs 1 and 2 as scalars
            // (emitClipByValueSlot loads them from their buffers); they are not
            // per-lane broadcast operands, whatever their shapes.
            const bool clipScalarBounds =
                isDeclarableClipByValueSlot(slots[si]) && slots[si].wiring.numInputs >= 3;
            for (int inp = 0; inp < slots[si].wiring.numInputs; inp++) {
              // Skip shape tensor (input[1]) for broadcast_to
              if (isBroadcastTo && inp == 1) continue;
              if (clipScalarBounds && inp >= 1) continue;
              int srcIdx = slots[si].wiring.inputSourceIndices[inp];
              if (ssaValues.count(srcIdx)) continue;
              auto argIt = slotToArgIdx.find(srcIdx);
              if (argIt == slotToArgIdx.end()) continue;
              auto funcArg = getBufferArg(argIt->second);
              auto& argDesc = result.args[argIt->second];
              // Derive pointer type from actual function arg (avoids dtype mismatch)
              auto ptrType = mlir::cast<mlir::triton::PointerType>(funcArg.getType());
              auto elemType = ptrType.getPointeeType();
              auto ptrTensorType = mlir::RankedTensorType::get({blockSize}, ptrType);

              // Broadcast indexing: if input is smaller than max output, remap offsets
              LongType inputElements = 1;
              for (auto d : argDesc.shape) inputElements *= d;
              mlir::Value loadOffsets = offsets;
              mlir::Value effectiveMask = mask.getResult();
              mlir::Value otherValue = mlir::Value();
              // Sectioned kernels use the same logical C-order lane space as
              // ordinary Triton kernels. A view input must therefore remap each
              // logical lane through its actual strides even when its element
              // count and shape match the section output exactly.
              bool inputIsNonContiguous = argDesc.isNonContiguous();
              if ((inputElements > 0 && inputElements < secMaxOutputElements) ||
                  (inputIsNonContiguous && !secMaxOutputShape.empty())) {
                // Check if N-D broadcast indexing is needed.
                // N-D broadcast is required when input and output shapes differ in
                // non-trailing dimensions (e.g., [1,1142,1,1] → [1,1142,9,64]).
                // Flat modular indexing (offset % inputElements) only works for
                // scalar broadcasting or last-dimension-only broadcasting.
                const auto& inShapeRaw = argDesc.shape;
                bool needsNdBroadcast = inputIsNonContiguous;
                // Partial-sequence: a dim is >1 in input but < the corresponding output dim
                // (e.g. [1,1139,576] feeding [1,1142,576]).  These are NOT broadcast dims
                // (inShape[d] != 1) so the N-D guard misses them; the flat modulo wraps
                // them incorrectly.  Track separately so we can use direct+mask instead.
                bool hasTruncatedDim = false;
                if (!secMaxOutputShape.empty() && !inShapeRaw.empty() && secMaxOutputShape.size() >= 1) {
                  // Left-pad input shape with 1s if ranks differ
                  int outRank = static_cast<int>(secMaxOutputShape.size());
                  int inRank = static_cast<int>(inShapeRaw.size());
                  std::vector<LongType> inShape(outRank, 1);
                  for (int d = 0; d < outRank; d++) {
                    int srcDim = d + (inRank - outRank);
                    if (srcDim >= 0 && srcDim < inRank) {
                      inShape[d] = inShapeRaw[srcDim];
                    }
                  }

                  // N-D broadcast needed if any dimension is 1 in input but >1 in output
                  for (int d = 0; d < outRank; d++) {
                    if (inShape[d] != secMaxOutputShape[d] && inShape[d] == 1) {
                      needsNdBroadcast = true;
                      break;
                    }
                  }

                  // Partial-sequence detection (only relevant when not already N-D broadcast)
                  if (!needsNdBroadcast) {
                    for (int d = 0; d < outRank; d++) {
                      if (inShape[d] != secMaxOutputShape[d] && inShape[d] > 1) {
                        hasTruncatedDim = true;
                        break;
                      }
                    }
                  }

                  if (needsNdBroadcast) {
                    // Per-dimension broadcast indexing: unravel output flat offset to N-D coords,
                    // wrap each coord by input dim (coord % inputShape[d]), ravel back to flat input offset.
                    // Same math as emitTileSection but inlined for elementwise fusion.
                    int rank = outRank;

                    // Compute output strides (row-major)
                    std::vector<int> outStrides(rank, 1);
                    for (int d = rank - 2; d >= 0; d--)
                      outStrides[d] = outStrides[d + 1] * static_cast<int>(secMaxOutputShape[d + 1]);

                    // Compute input strides. Prefer the actual NDArray strides
                    // so permute/slice views retain their physical layout;
                    // synthesize C strides only when runtime metadata is absent.
                    std::vector<int> inStrides(rank, 1);
                    bool hasActualStrides =
                        argDesc.strides.size() == inShapeRaw.size();
                    for (int d = 0; d < rank; d++) {
                      int srcDim = d + (inRank - outRank);
                      if (inShape[d] <= 1) {
                        inStrides[d] = 0;
                      } else if (hasActualStrides && srcDim >= 0 && srcDim < inRank) {
                        inStrides[d] = static_cast<int>(argDesc.strides[srcDim]);
                      } else {
                        LongType stride = 1;
                        for (int dd = d + 1; dd < rank; dd++) stride *= inShape[dd];
                        inStrides[d] = static_cast<int>(stride);
                      }
                    }

                    // Unravel output flat offset, mod each coord by inputShape[d], ravel to input offset
                    mlir::Value srcOffset = splatConstantI32(builder, loc, i32TensorType, 0);
                    mlir::Value remaining = offsets;
                    for (int d = 0; d < rank; d++) {
                      auto strideConst = splatConstantI32(builder, loc, i32TensorType, outStrides[d]);
                      auto coord = builder.create<mlir::arith::DivSIOp>(loc, remaining, strideConst);
                      if (d < rank - 1)
                        remaining = builder.create<mlir::arith::RemSIOp>(loc, remaining, strideConst);
                      // Wrap to input dimension (dims where inShape[d]==1 collapse to coord 0)
                      auto inDimConst = splatConstantI32(builder, loc, i32TensorType, static_cast<int>(inShape[d]));
                      auto wrappedCoord = builder.create<mlir::arith::RemSIOp>(loc, coord, inDimConst);
                      auto inStrideConst = splatConstantI32(builder, loc, i32TensorType, inStrides[d]);
                      auto contrib = builder.create<mlir::arith::MulIOp>(loc, wrappedCoord, inStrideConst);
                      srcOffset = builder.create<mlir::arith::AddIOp>(loc, srcOffset, contrib);
                    }
                    loadOffsets = srcOffset;
                    if (inputIsNonContiguous) {
                      DSP_DIAG(COMPILE,
                               "TritonIRBuilder::buildSectionedModule: input slot %d "
                               "is NON-CONTIGUOUS; using logical-to-physical stride mapping",
                               srcIdx);
                    }
                  }
                }

                if (!needsNdBroadcast) {
                  if (hasTruncatedDim) {
                    // Partial-sequence input: the input covers only a prefix of the output
                    // range (e.g. [1,1139,576] → [1,1142,576]).  Use direct offsets (no
                    // modulo) and mask out lanes beyond the input length so they read zero
                    // instead of wrapping to an aliased position.
                    // loadOffsets stays == offsets (already set above)
                    auto inputSizeConst2 = builder.create<mlir::arith::ConstantIntOp>(
                        loc, static_cast<int>(inputElements), 32);
                    auto splatInputSize2 = builder.create<mlir::triton::SplatOp>(
                        loc, i32TensorType, inputSizeConst2);
                    auto inBoundsMask = builder.create<mlir::arith::CmpIOp>(
                        loc, mlir::arith::CmpIPredicate::slt, offsets, splatInputSize2);
                    effectiveMask = builder.create<mlir::arith::AndIOp>(
                        loc, mask.getResult(), inBoundsMask.getResult());
                    // Zero fill for out-of-range lanes (type-correct for f16/f32/int)
                    mlir::Value zeroScalar;
                    if (mlir::isa<mlir::FloatType>(elemType)) {
                      zeroScalar = builder.create<mlir::arith::ConstantOp>(
                          loc, builder.getFloatAttr(elemType, 0.0));
                    } else {
                      zeroScalar = builder.create<mlir::arith::ConstantOp>(
                          loc, builder.getIntegerAttr(elemType, 0));
                    }
                    auto zeroTensorType = mlir::RankedTensorType::get({blockSize}, elemType);
                    otherValue = builder.create<mlir::triton::SplatOp>(
                        loc, zeroTensorType, zeroScalar);
                    DSP_DIAG(COMPILE,
                        "TritonIRBuilder: PARTIAL_SEQ_INPUT srcIdx=%d inElements=%lld outElements=%lld",
                        srcIdx, (long long)inputElements, (long long)secMaxOutputElements);
                  } else {
                    // Flat modular indexing: works for scalar broadcast and last-dim-only broadcast
                    auto inputSizeConst = builder.create<mlir::arith::ConstantIntOp>(
                        loc, static_cast<int>(inputElements), 32);
                    auto splatInputSize = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, inputSizeConst);
                    loadOffsets = builder.create<mlir::arith::RemUIOp>(loc, offsets, splatInputSize);
                  }
                }
              }

              auto splatPtr = builder.create<mlir::triton::SplatOp>(loc, ptrTensorType, funcArg);
              auto ptrs = builder.create<mlir::triton::AddPtrOp>(loc, ptrTensorType, splatPtr, loadOffsets);
              auto loaded = builder.create<mlir::triton::LoadOp>(loc, ptrs.getResult(), effectiveMask,
                  otherValue, mlir::triton::CacheModifier::NONE,
                  mlir::triton::EvictionPolicy::NORMAL, false);
              ssaValues[srcIdx] = loaded;
            }
          }
        }

        // Reuse exactly the same math emitters for ordinary section emission
        // and demand-driven evaluation. Demand-driven calls provide a fresh
        // operand map for ONE requested domain, not section-global values.
        // Set when an op cannot be lowered with its native semantics; every
        // caller then fails the module build.
        bool pointwiseLoweringFailed = false;
        auto emitPointwise = [&](int si, std::unordered_map<int, mlir::Value>& ssaValues) {
          // Values the outputs held before lowering: an output still holding its
          // prior value (or none) afterwards was not computed by this slot.
          std::vector<std::pair<bool, mlir::Value>> priorOutputValues;
          for (int o = 0; o < slots[si].wiring.numOutputs; o++) {
            auto prior = ssaValues.find(slots[si].wiring.outputSlotIndices[o]);
            priorOutputValues.emplace_back(prior != ssaValues.end(),
                                           prior != ssaValues.end() ? prior->second : mlir::Value());
          }
          do {
          auto& slot = slots[si];
          auto cat = getOpCategory(slot.ident.opName);
          auto it = opTable.find(slot.ident.opName);
          if (it == opTable.end()) {
            DSP_DIAG_SLOT(FALLBACK, si,
                          "TritonIRBuilder::buildSectionedModule: op '%s' at slot %d has no Triton "
                          "op-table row. Failing module build so the segment runs natively.",
                          slot.ident.opName.c_str(), si);
            pointwiseLoweringFailed = true;
            continue;
          }
          const auto& mapping = it->second;

          if (cat == TritonOpCategory::BINARY_ELEMENTWISE) {
            if (slot.wiring.numInputs < 2) {
              // The scalar-exponent pow is the separate UNARY "pow" row; a BINARY
              // slot with fewer than two inputs has no exact lowering.
              DSP_DIAG_SLOT(FALLBACK, si,
                            "TritonIRBuilder::buildSectionedModule: binary op '%s' at slot %d has < 2 "
                            "inputs. Failing module build so the segment runs natively.",
                            slot.ident.opName.c_str(), si);
              pointwiseLoweringFailed = true;
              continue;
            }
            auto lhsIt = ssaValues.find(slot.wiring.inputSourceIndices[0]);
            auto rhsIt = ssaValues.find(slot.wiring.inputSourceIndices[1]);
            if (lhsIt == ssaValues.end() || rhsIt == ssaValues.end()) continue;
            auto opResult = emitBinaryElementwise(builder, loc, mapping, slot, lhsIt->second, rhsIt->second,
                                                  resolveDtype(slot.wiring.inputSourceIndices[0]));
            for (int o = 0; o < slot.wiring.numOutputs; o++)
                    ssaValues[slot.wiring.outputSlotIndices[o]] =
                        roundSectionOutput(opResult, slot.wiring.outputSlotIndices[o]);
          } else if (cat == TritonOpCategory::UNARY_ELEMENTWISE) {
            if (slot.wiring.numInputs < 1) continue;
            auto inputIt = ssaValues.find(slot.wiring.inputSourceIndices[0]);
            if (inputIt == ssaValues.end()) continue;
            mlir::Value opResult;
            if (isClipByValueSlot(slot)) {
              // Both calling conventions (or the legacy transform), native bound contract; the bound inputs are
              // read as element 0 from their buffers, not from these per-lane values.
              std::string reason;
              opResult = emitSectionClipByValue(si, inputIt->second, reason);
              if (!opResult) {
                DSP_DIAG_SLOT(FALLBACK, si,
                              "TritonIRBuilder::buildSectionedModule: clip_by_value at slot %d cannot be "
                              "lowered with native semantics (%s). Failing module build.",
                              si, reason.c_str());
                pointwiseLoweringFailed = true;
                continue;
              }
            } else {
              opResult = emitUnaryElementwise(builder, loc, mapping, slot, inputIt->second, blockSize);
            }
            for (int o = 0; o < slot.wiring.numOutputs; o++)
                    ssaValues[slot.wiring.outputSlotIndices[o]] =
                        roundSectionOutput(opResult, slot.wiring.outputSlotIndices[o]);
          } else if (cat == TritonOpCategory::COMPARISON) {
            if (slot.wiring.numInputs < 1) continue;
            auto lhsIt = ssaValues.find(slot.wiring.inputSourceIndices[0]);
            if (lhsIt == ssaValues.end()) continue;
            mlir::Value opResult;
            if (slot.wiring.numInputs >= 2) {
              auto rhsIt = ssaValues.find(slot.wiring.inputSourceIndices[1]);
              if (rhsIt == ssaValues.end()) continue;
              opResult = emitComparisonOp(builder, loc, slot.ident.opName, lhsIt->second, rhsIt->second, blockSize);
            } else if (slot.args.numTArgs > 0 && slot.args.tArgs) {
              auto lhsTensorType = mlir::cast<mlir::RankedTensorType>(lhsIt->second.getType());
              auto lhsElemType = lhsTensorType.getElementType();
              double scalarVal = slot.args.tArgs[0];
              mlir::Value rhsSplat;
              if (mlir::isa<mlir::FloatType>(lhsElemType)) {
                rhsSplat = splatConstantF32(builder, loc, lhsTensorType, static_cast<float>(scalarVal));
              } else {
                rhsSplat = splatConstantI32(builder, loc, lhsTensorType, static_cast<int>(scalarVal));
              }
              opResult = emitComparisonOp(builder, loc, slot.ident.opName, lhsIt->second, rhsSplat, blockSize);
            } else {
              continue;
            }
            for (int o = 0; o < slot.wiring.numOutputs; o++)
                    ssaValues[slot.wiring.outputSlotIndices[o]] =
                        roundSectionOutput(opResult, slot.wiring.outputSlotIndices[o]);
          } else if (cat == TritonOpCategory::LOGICAL) {
            if (slot.wiring.numInputs < 1) continue;
            auto lhsIt = ssaValues.find(slot.wiring.inputSourceIndices[0]);
            if (lhsIt == ssaValues.end()) continue;
            mlir::Value rhsVal = lhsIt->second;
            if (slot.wiring.numInputs >= 2) {
              auto rhsIt = ssaValues.find(slot.wiring.inputSourceIndices[1]);
              if (rhsIt != ssaValues.end()) rhsVal = rhsIt->second;
            }
            auto opResult = emitLogicalOp(builder, loc, slot.ident.opName, lhsIt->second, rhsVal, blockSize);
            for (int o = 0; o < slot.wiring.numOutputs; o++)
                    ssaValues[slot.wiring.outputSlotIndices[o]] =
                        roundSectionOutput(opResult, slot.wiring.outputSlotIndices[o]);
          } else if (cat == TritonOpCategory::TERNARY) {
            if (slot.wiring.numInputs < 3) continue;
            auto condIt = ssaValues.find(slot.wiring.inputSourceIndices[0]);
            auto trueIt = ssaValues.find(slot.wiring.inputSourceIndices[1]);
            auto falseIt = ssaValues.find(slot.wiring.inputSourceIndices[2]);
            if (condIt == ssaValues.end() || trueIt == ssaValues.end() || falseIt == ssaValues.end()) continue;
            auto opResult = emitTernaryOp(builder, loc, condIt->second, trueIt->second, falseIt->second, blockSize);
            for (int o = 0; o < slot.wiring.numOutputs; o++)
                    ssaValues[slot.wiring.outputSlotIndices[o]] =
                        roundSectionOutput(opResult, slot.wiring.outputSlotIndices[o]);
          } else if (cat == TritonOpCategory::IDENTITY) {
            if (slot.wiring.numInputs < 1) continue;
            // assign(target, source): forward input[1]; identity(x): forward input[0]
            // broadcast_to(data, shape): forward input[0] — shape tensor is metadata only
            int identIdx;
            if (slot.ident.opName == "broadcast_to") {
              identIdx = 0;  // forward data tensor, not shape tensor
            } else {
              identIdx = (slot.wiring.numInputs >= 2) ? 1 : 0;
            }
            auto inputIt = ssaValues.find(slot.wiring.inputSourceIndices[identIdx]);
            if (inputIt == ssaValues.end()) continue;
            for (int o = 0; o < slot.wiring.numOutputs; o++) ssaValues[slot.wiring.outputSlotIndices[o]] = inputIt->second;
          } else if (cat == TritonOpCategory::CAST) {
            if (slot.wiring.numInputs < 1) continue;
            auto inputIt = ssaValues.find(slot.wiring.inputSourceIndices[0]);
            if (inputIt == ssaValues.end()) continue;
            // If cast elimination marked this slot as identity, forward the SSA
            // value without computing the cast. This keeps the Triton path
            // consistent with the slot-by-slot identity fast path.
            if (slot.isIdentityOp()) {
              for (int o = 0; o < slot.wiring.numOutputs; o++)
                ssaValues[slot.wiring.outputSlotIndices[o]] = inputIt->second;
            } else {
              DataType targetDtype = FLOAT32;
              if (slot.args.numDArgs > 0 && slot.args.dArgs) {
                targetDtype = slot.args.dArgs[0];
              } else if (slot.args.numIArgs > 0 && slot.args.iArgs) {
                // Cast ops store target dtype in iArgs[0]
                targetDtype = static_cast<DataType>(slot.args.iArgs[0]);
              } else if (slot.wiring.numOutputs > 0) {
                int outIdx = slot.wiring.outputSlotIndices[0];
                targetDtype = resolveDtype(outIdx);
              }
              auto targetElemType = getMLIRType(builder, targetDtype);
              auto opResult = emitDtypeCast(builder, loc, inputIt->second, targetElemType,
                                            resolveDtype(slot.wiring.inputSourceIndices[0]), targetDtype);
              for (int o = 0; o < slot.wiring.numOutputs; o++) ssaValues[slot.wiring.outputSlotIndices[o]] = opResult;
            }
          }
          } while (false);
          if (pointwiseLoweringFailed) return;
          for (int o = 0; o < slots[si].wiring.numOutputs; o++) {
            const int outIdx = slots[si].wiring.outputSlotIndices[o];
            auto now = ssaValues.find(outIdx);
            const bool produced = now != ssaValues.end() &&
                                  !(priorOutputValues[o].first && priorOutputValues[o].second == now->second);
            if (!produced) {
              DSP_DIAG_SLOT(FALLBACK, si,
                            "TritonIRBuilder::buildSectionedModule: %s at slot %d produced no value for "
                            "output slot %d (missing operand value or no lowering for its category). "
                            "Failing module build so the segment runs natively.",
                            slots[si].ident.opName.c_str(), si, outIdx);
              pointwiseLoweringFailed = true;
              return;
            }
          }
        };

        // Mapping identity is an SSA logical-index value, not a shape or a
        // length: equal-sized domains can request entirely different lanes.
        // This cache lives inside the section's scf.if, so every reused value
        // dominates its use. Masks are part of the identity as well.
        using DomainKey = std::tuple<int, uintptr_t, uintptr_t>;
        std::map<DomainKey, mlir::Value> domainValues;
        std::unordered_map<int, int> producers;
        std::unordered_set<int> evaluating;
        if (domainEvaluation) {
          for (int si = sec.startSlot; si <= sec.endSlot; ++si)
            producers.emplace(slots[si].wiring.outputSlotIndices[0], si);
        }
        auto indexType = mlir::RankedTensorType::get({blockSize}, builder.getI64Type());
        auto indexConstant = [&](LongType value) -> mlir::Value {
          auto scalar = builder.create<mlir::arith::ConstantIntOp>(loc, value, 64);
          return builder.create<mlir::triton::SplatOp>(loc, indexType, scalar);
        };
        auto domainError = [&](int src, const char* message) -> mlir::Value {
          DSP_DIAG(COMPILE, "Triton pointwise domain: slot %d: %s", src, message);
          result.valid = false;
          return {};
        };
        auto hasShape = [&](int src) {
          if (src < 0) {
            int ext = -(src + 1);
            return ext < numExternalInputs && externalInputs && externalInputs[ext];
          }
          auto cached = cachedShapeInfoMap.find(src);
          return (src < totalOutputSlots && outputSlots && outputSlots[src]) ||
                 (cached != cachedShapeInfoMap.end() && cached->second);
        };
        // Map logical C-order coordinates to strides. Callers supply logical
        // strides for broadcasting, physical strides only at a buffer load.
        auto mapCoordinates = [&](mlir::Value indices, const std::vector<LongType>& shape,
                                  const std::vector<LongType>& strides) -> mlir::Value {
          mlir::Value mapped = indexConstant(0);
          // Empty domains have no active lanes; do not generate division by
          // zero while constructing coordinates for their masked loads.
          if (std::find(shape.begin(), shape.end(), 0) != shape.end()) return mapped;
          LongType logicalStride = 1;
          for (int d = static_cast<int>(shape.size()) - 1; d >= 0; --d) {
            if (shape[d] > 1 && strides[d] != 0) {
              mlir::Value coord = indices;
              if (logicalStride != 1)
                coord = builder.create<mlir::arith::DivSIOp>(loc, coord, indexConstant(logicalStride));
              coord = builder.create<mlir::arith::RemSIOp>(loc, coord, indexConstant(shape[d]));
              auto term = builder.create<mlir::arith::MulIOp>(loc, coord, indexConstant(strides[d]));
              mapped = builder.create<mlir::arith::AddIOp>(loc, mapped, term);
            }
            logicalStride *= shape[d];
          }
          return mapped;
        };
        if (domainEvaluation && independentCastSections[secIdx]) {
          // Prove physical-linear equivalence from actual strides, ignoring
          // singleton axes only. Equal dense C or equal dense F layouts have
          // the same coordinate at each physical index, including shifted views.
          auto denseLayout = [](const std::vector<LongType>& shape,
                                const std::vector<LongType>& strides, bool fortran) {
            if (shape.size() != strides.size()) return false;
            LongType expected = 1;
            for (size_t axis = 0; axis < shape.size(); ++axis) {
              size_t d = fortran ? axis : shape.size() - 1 - axis;
              if (shape[d] <= 0) return false;
              if (shape[d] > 1 && strides[d] != expected) return false;
              if (expected > std::numeric_limits<LongType>::max() / shape[d]) return false;
              expected *= shape[d];
            }
            return true;
          };
          for (int si = sec.startSlot; si <= sec.endSlot; ++si) {
            const auto& slot = slots[si];
            int input = slot.wiring.inputSourceIndices[0];
            int output = slot.wiring.outputSlotIndices[0];
            if (!externalOutputs.count(output)) continue;
            auto inputArg = slotToArgIdx.find(input);
            auto outputArg = slotToArgIdx.find(output);
            auto shape = resolveShape(output);
            auto inputStrides = resolveStrides(input);
            auto outputStrides = resolveStrides(output);
            if (!hasShape(input) || !hasShape(output) ||
                inputArg == slotToArgIdx.end() || outputArg == slotToArgIdx.end() ||
                inputStrides.size() != shape.size() || outputStrides.size() != shape.size() ||
                opTable.find(slot.ident.opName) == opTable.end()) {
              domainError(output, "missing independent cast metadata");
              return result;
            }
            LongType length = 1;
            for (auto dim : shape) {
              if (dim < 0 || (dim > 0 && length > std::numeric_limits<LongType>::max() / dim)) {
                domainError(output, "invalid independent cast shape");
                return result;
              }
              length *= dim;
            }
            // The section skeleton uses i32 offsets; do not truncate its domain.
            if (length > std::numeric_limits<int>::max()) {
              domainError(output, "independent cast exceeds section index range");
              return result;
            }
            bool physicalLinear =
                (denseLayout(shape, inputStrides, false) && denseLayout(shape, outputStrides, false)) ||
                (denseLayout(shape, inputStrides, true) && denseLayout(shape, outputStrides, true));
            auto end = builder.create<mlir::arith::ConstantIntOp>(loc, length, 32);
            auto active = builder.create<mlir::arith::CmpIOp>(
                loc, mlir::arith::CmpIPredicate::slt, offsetBase, end);
            auto rootIf = builder.create<mlir::scf::IfOp>(loc, active, /*withElseRegion=*/false);
            builder.setInsertionPointToStart(&rootIf.getThenRegion().front());
            auto rootOffsets = builder.create<mlir::arith::ExtSIOp>(loc, indexType, offsets);
            auto rootMask = builder.create<mlir::arith::CmpIOp>(
                loc, mlir::arith::CmpIPredicate::slt, rootOffsets, indexConstant(length));
            auto inputOffsets = physicalLinear ? rootOffsets.getResult() :
                mapCoordinates(rootOffsets, shape, inputStrides);
            auto outputOffsets = physicalLinear ? rootOffsets.getResult() :
                mapCoordinates(rootOffsets, shape, outputStrides);
            auto inputPtr = getBufferArg(inputArg->second);
            auto inputPtrType = mlir::RankedTensorType::get({blockSize}, inputPtr.getType());
            auto inputBase = builder.create<mlir::triton::SplatOp>(loc, inputPtrType, inputPtr);
            auto inputPtrs = builder.create<mlir::triton::AddPtrOp>(
                loc, inputPtrType, inputBase, inputOffsets);
            auto loaded = builder.create<mlir::triton::LoadOp>(
                loc, inputPtrs.getResult(), rootMask, mlir::Value(),
                mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);
            // Neither operands nor pointer loads escape this root's scf.if.
            // Reuse the cast emitter (including eliminated casts and rounding).
            std::unordered_map<int, mlir::Value> operands;
            operands[input] = loaded;
            emitPointwise(si, operands);
            auto value = operands.find(output);
            if (value == operands.end() || !value->second) {
              domainError(output, "independent cast emitter did not produce output");
              return result;
            }
            auto rounded = roundSectionOutput(value->second, output);
            auto outputPtr = getBufferArg(outputArg->second);
            auto outputPtrType = mlir::RankedTensorType::get({blockSize}, outputPtr.getType());
            auto outputBase = builder.create<mlir::triton::SplatOp>(loc, outputPtrType, outputPtr);
            auto outputPtrs = builder.create<mlir::triton::AddPtrOp>(
                loc, outputPtrType, outputBase, outputOffsets);
            auto elemType = mlir::cast<mlir::triton::PointerType>(outputPtr.getType()).getPointeeType();
            builder.create<mlir::triton::StoreOp>(
                loc, outputPtrs, castTo(builder, loc, rounded, elemType), rootMask,
                mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL);
            builder.setInsertionPointAfter(rootIf);
          }
          break;
        }

        std::function<mlir::Value(int, mlir::Value, mlir::Value)> evaluate;
        evaluate = [&](int src, mlir::Value indices, mlir::Value activeMask) -> mlir::Value {
          DomainKey key{src, reinterpret_cast<uintptr_t>(indices.getAsOpaquePointer()),
                       reinterpret_cast<uintptr_t>(activeMask.getAsOpaquePointer())};
          auto cached = domainValues.find(key);
          if (cached != domainValues.end()) return cached->second;
          if (!hasShape(src)) return domainError(src, "missing shape metadata");
          auto srcShape = resolveShape(src);
          auto producer = producers.find(src);
          mlir::Value value;
          if (producer == producers.end()) {
            auto arg = slotToArgIdx.find(src);
            if (arg == slotToArgIdx.end()) return domainError(src, "missing buffer argument");
            auto strides = resolveStrides(src);
            if (strides.size() != srcShape.size())
              return domainError(src, "missing physical strides");
            auto ptr = getBufferArg(arg->second);
            auto ptrType = mlir::cast<mlir::triton::PointerType>(ptr.getType());
            auto ptrTensorType = mlir::RankedTensorType::get({blockSize}, ptrType);
            auto splat = builder.create<mlir::triton::SplatOp>(loc, ptrTensorType, ptr);
            auto physical = mapCoordinates(indices, srcShape, strides);
            auto ptrs = builder.create<mlir::triton::AddPtrOp>(loc, ptrTensorType, splat, physical);
            value = builder.create<mlir::triton::LoadOp>(loc, ptrs.getResult(), activeMask,
                mlir::Value(), mlir::triton::CacheModifier::NONE,
                mlir::triton::EvictionPolicy::NORMAL, false);
          } else {
            if (!evaluating.insert(src).second) return domainError(src, "cyclic producer edge");
            auto& slot = slots[producer->second];
            std::unordered_map<int, mlir::Value> operands;
            int inputCount = slot.wiring.numInputs;
            // broadcast_to's second input describes shape, not tensor data.
            if (getOpCategory(slot.ident.opName) == TritonOpCategory::IDENTITY) inputCount = 1;
            // clip_by_value reads element 0 of its bound buffers itself (native
            // contract); its bounds are not broadcast operands of this domain.
            if (isClipByValueSlot(slot)) inputCount = 1;
            for (int inp = 0; inp < inputCount; ++inp) {
              int input = slot.wiring.inputSourceIndices[inp];
              if (!hasShape(input)) return domainError(input, "missing operand shape metadata");
              auto inputShape = resolveShape(input);
              if (inputShape.size() > srcShape.size())
                return domainError(input, "operand rank exceeds broadcast output rank");
              mlir::Value inputIndices = indices;
              if (inputShape != srcShape) {
                std::vector<LongType> broadcastStrides(srcShape.size(), 0);
                LongType stride = 1;
                int shift = static_cast<int>(srcShape.size() - inputShape.size());
                for (int d = static_cast<int>(inputShape.size()) - 1; d >= 0; --d) {
                  if (inputShape[d] != 1 && inputShape[d] != srcShape[d + shift])
                    return domainError(input, "incompatible broadcast dimensions");
                  if (inputShape[d] != 1) broadcastStrides[d + shift] = stride;
                  stride *= inputShape[d];
                }
                inputIndices = mapCoordinates(indices, srcShape, broadcastStrides);
              }
              auto operand = evaluate(input, inputIndices, activeMask);
              if (!operand) return {};
              operands[input] = operand;
            }
            emitPointwise(producer->second, operands);
            auto output = operands.find(src);
            if (output == operands.end() || !output->second)
              return domainError(src, "pointwise emitter did not produce output");
            value = output->second;
            // Arithmetic emitters already round their outputs. Identity and
            // eliminated casts also need to expose the declared storage value.
            auto category = getOpCategory(slot.ident.opName);
            if (category == TritonOpCategory::IDENTITY || category == TritonOpCategory::CAST)
              value = roundSectionOutput(value, src);
            evaluating.erase(src);
          }
          domainValues.emplace(key, value);
          return value;
        };

        // Emit each materialized value in its OWN domain. An internal producer
        // requested by a broadcast consumer is recursively emitted in that
        // consumer mapping; it is never materialized by taking its prefix.
        mlir::Value logicalOffsets;
        std::map<LongType, mlir::Value> domainMasks;
        std::unordered_map<int, mlir::Value> outputMasks;
        if (domainEvaluation)
          logicalOffsets = builder.create<mlir::arith::ExtSIOp>(loc, indexType, offsets);
        for (int si = sec.startSlot; si <= sec.endSlot; ++si) {
          auto& slot = slots[si];
          auto cat = getOpCategory(slot.ident.opName);
          auto it = opTable.find(slot.ident.opName);
          if (it == opTable.end()) {
            // A mappable op without an op-table row has no lowering in this
            // section; skipping it would ship a kernel that never computes it.
            if (domainEvaluation) {
              domainError(si, "missing pointwise emitter mapping");
              return result;
            }
            DSP_DIAG_SLOT(FALLBACK, si,
                          "TritonIRBuilder::buildSectionedModule: op '%s' at slot %d has no Triton "
                          "op-table row. Failing module build so the segment runs natively.",
                          slot.ident.opName.c_str(), si);
            result.valid = false;
            return result;
          }
          const auto& mapping = it->second;
          if (domainEvaluation) {
            int outIdx = slot.wiring.outputSlotIndices[0];
            if (!externalOutputs.count(outIdx) &&
                !(sec.hasTrailingPermute && sec.trailingPermuteInputSlotIdx == outIdx)) continue;
            LongType length = 1;  // rank-zero tensors have one element
            for (auto dim : resolveShape(outIdx)) length *= dim;
            auto maskIt = domainMasks.find(length);
            if (maskIt == domainMasks.end()) {
              auto ownMask = builder.create<mlir::arith::CmpIOp>(
                  loc, mlir::arith::CmpIPredicate::slt, logicalOffsets, indexConstant(length));
              maskIt = domainMasks.emplace(length, ownMask.getResult()).first;
            }
            auto value = evaluate(outIdx, logicalOffsets, maskIt->second);
            if (!value) { result.valid = false; return result; }
            ssaValues[outIdx] = value;
            outputMasks[outIdx] = maskIt->second;
          } else if (cat == TritonOpCategory::BINARY_ELEMENTWISE ||
                     cat == TritonOpCategory::UNARY_ELEMENTWISE ||
                     cat == TritonOpCategory::COMPARISON || cat == TritonOpCategory::LOGICAL ||
                     cat == TritonOpCategory::TERNARY || cat == TritonOpCategory::IDENTITY ||
                     cat == TritonOpCategory::CAST) {
            emitPointwise(si, ssaValues);
            if (pointwiseLoweringFailed) {
              result.valid = false;
              return result;
            }
          } else if (cat == TritonOpCategory::REDUCTION) {
            // Segmented reduction: same approach as buildModule (lines 4159-4449).
            // Cannot use tt.reduce because sectioned module uses flat 1D
            // tensors — tt.reduce would reduce the entire tensor to a scalar, but we need
            // partial reduction along a specific axis of the original multi-dimensional shape.
            if (slot.wiring.numInputs < 1) {
              DSP_DIAG_SLOT(FALLBACK, si,
                            "TritonIRBuilder::buildSectionedModule: reduction op '%s' at slot %d has no "
                            "inputs. Failing module build.", slot.ident.opName.c_str(), si);
              result.valid = false;
              return result;
            }
            int inputSrc = slot.wiring.inputSourceIndices[0];

            // Resolve original input shape (multi-dimensional)
            auto inputShape = resolveShape(inputSrc);
            int inputRank = static_cast<int>(inputShape.size());
            if (inputRank == 0) {
              DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder::buildSectionedModule: reduction op '%s' at slot %d has no "
                        "input shape. Failing module build.", slot.ident.opName.c_str(), si);
              result.valid = false;
              return result;
            }
            std::vector<int> sectionReductionAxes;
            bool sectionAxesFromInput = false;
            std::string sectionAxesReason;
            if (!resolveReductionAxesInput(slot, inputRank, getSlotAxesArray, sectionReductionAxes,
                                           sectionAxesFromInput, sectionAxesReason)) {
              DSP_DIAG_SLOT(FALLBACK, si,
                            "TritonIRBuilder::buildSectionedModule: reduction op '%s' at slot %d: %s. "
                            "Failing module build.", slot.ident.opName.c_str(), si, sectionAxesReason.c_str());
              result.valid = false;
              return result;
            }
            const OrderedReductionLayout reductionLayout =
                buildOrderedReductionLayout(inputShape, slot,
                                            sectionAxesFromInput ? &sectionReductionAxes : nullptr);
            if (!reductionLayout.valid) {
              DSP_DIAG_SLOT(FALLBACK, si,
                            "TritonIRBuilder::buildSectionedModule: reduction op '%s' "
                            "at slot %d has invalid axes/shape",
                            slot.ident.opName.c_str(), si);
              result.valid = false;
              return result;
            }
            const int reductionSize = reductionLayout.reductionSize;
            const int nOutputElements = reductionLayout.outputLength;
            DSP_DIAG_SLOT(COMPILE, si,
                          "TritonIRBuilder::buildSectionedModule: reduction slot %d uses %d axes, "
                          "reductionSize=%d, outputLength=%d",
                          si, static_cast<int>(reductionLayout.reductionAxes.size()),
                          reductionSize, nOutputElements);

            // Find input buffer arg
            auto inputArgIt = slotToArgIdx.find(inputSrc);
            if (inputArgIt == slotToArgIdx.end()) {
              DSP_DIAG_SLOT(FALLBACK, si, "TritonIRBuilder::buildSectionedModule: reduction input slot %d not in "
                            "kernel args. Failing module build.", inputSrc);
              result.valid = false;
              return result;
            }

            // If input is from SSA (internal intermediate), store it to buffer first
            if (ssaValues.count(inputSrc)) {
              auto ssaVal = ssaValues[inputSrc];
              int midArgIdx = inputArgIt->second;
              auto midFuncArg = getBufferArg(midArgIdx);
              auto midPtrType = mlir::cast<mlir::triton::PointerType>(midFuncArg.getType());
              auto midElemType = midPtrType.getPointeeType();
              auto midPtrTensorType = mlir::RankedTensorType::get({blockSize}, midPtrType);
              auto midSplatPtr = builder.create<mlir::triton::SplatOp>(loc, midPtrTensorType, midFuncArg);
              auto midPtrs = builder.create<mlir::triton::AddPtrOp>(loc, midPtrTensorType, midSplatPtr, offsets);
              mlir::Value midStoreVal = castTo(builder, loc, ssaVal, midElemType);
              builder.create<mlir::triton::StoreOp>(loc, midPtrs, midStoreVal, mask,
                  mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL);
              // Memory fence + block barrier
              {
                auto dummyTensorType = mlir::RankedTensorType::get({blockSize}, builder.getI32Type());
                auto dummyZero = builder.create<mlir::arith::ConstantIntOp>(loc, 0, 32);
                auto dummyTensor = builder.create<mlir::triton::SplatOp>(loc, dummyTensorType, dummyZero);
                builder.create<mlir::triton::ElementwiseInlineAsmOp>(
                    loc, mlir::TypeRange{dummyTensorType},
                    "membar.gl; bar.sync 0; mov.b32 $0, $1;",
                    "=r,r", /*isPure=*/false, /*pack=*/1, mlir::ValueRange{dummyTensor});
              }
            }

            auto inputPtrArg = getBufferArg(inputArgIt->second);
            auto ptrType = mlir::cast<mlir::triton::PointerType>(inputPtrArg.getType());
            auto elemType = ptrType.getPointeeType();
            auto f32Type = builder.getF32Type();
            auto f32TensorType = mlir::RankedTensorType::get({blockSize}, f32Type);
            auto ptrTensorType = mlir::RankedTensorType::get({blockSize}, ptrType);

            // Classify the reduction algorithm. Unsupported kinds must not
            // fall through to a plain sum — invalidate for native fallback.
            const OrderedReductionSpec redSpec = classifyOrderedReduction(slot);
            if (redSpec.kind == OrderedReductionKind::UNSUPPORTED) {
              DSP_DIAG_SLOT(FALLBACK, si,
                        "TritonIRBuilder: reduction op '%s' at slot %d has no ordered-reduction "
                        "algorithm — invalidating module for native fallback",
                        slot.ident.opName.c_str(), si);
              result.valid = false;
              return result;
            }

            auto splatPtr = builder.create<mlir::triton::SplatOp>(
                loc, ptrTensorType, inputPtrArg);
            auto reductionOutputLength = builder.create<mlir::arith::ConstantIntOp>(
                loc, nOutputElements, 32);
            auto reductionOutputLengthSplat = builder.create<mlir::triton::SplatOp>(
                loc, i32TensorType, reductionOutputLength);
            auto reductionOutputMask = builder.create<mlir::arith::CmpIOp>(
                loc, mlir::arith::CmpIPredicate::slt, offsets,
                reductionOutputLengthSplat);
            auto loadValueAtK = [&](mlir::Value k) -> mlir::Value {
              // Compute the input flat offset from compact output coordinates
              // plus the flattened coordinate over all reduced axes.
              mlir::Value inputOffset =
                  splatConstantI32(builder, loc, i32TensorType, 0);
              mlir::Value rem = offsets;
              for (size_t outDim = 0;
                   outDim < reductionLayout.nonReductionAxes.size(); outDim++) {
                const int inputDim = reductionLayout.nonReductionAxes[outDim];
                auto outStride = splatConstantI32(
                    builder, loc, i32TensorType,
                    reductionLayout.outputStrides[outDim]);
                auto coord = builder.create<mlir::arith::DivSIOp>(
                    loc, rem, outStride);
                if (outDim + 1 < reductionLayout.nonReductionAxes.size()) {
                  rem = builder.create<mlir::arith::RemSIOp>(
                      loc, rem, outStride);
                }
                auto inputStride = splatConstantI32(
                    builder, loc, i32TensorType,
                    reductionLayout.inputStrides[inputDim]);
                auto contribution = builder.create<mlir::arith::MulIOp>(
                    loc, coord, inputStride);
                inputOffset = builder.create<mlir::arith::AddIOp>(
                    loc, inputOffset, contribution);
              }
              inputOffset = builder.create<mlir::arith::AddIOp>(
                  loc, inputOffset,
                  reductionLayout.reductionOffset(builder, loc, k, i32TensorType));

              auto ptrs = builder.create<mlir::triton::AddPtrOp>(
                  loc, ptrTensorType, splatPtr, inputOffset);
              auto loaded = builder.create<mlir::triton::LoadOp>(
                  loc, ptrs.getResult(), reductionOutputMask.getResult(), mlir::Value(),
                  mlir::triton::CacheModifier::NONE,
                  mlir::triton::EvictionPolicy::NORMAL, false);
              return castTo(builder, loc, loaded, f32Type);
            };

            mlir::Value acc = emitOrderedReductionValue(
                builder, loc, f32TensorType, i32TensorType, nOutputElements,
                reductionSize, redSpec, loadValueAtK);

            // Cast to output element type
            auto outSlotIdx = slot.wiring.outputSlotIndices[0];
            auto outDtype = resolveDtype(outSlotIdx);
            auto outElemType = getMLIRType(builder, outDtype);
            mlir::Value opResult = castTo(builder, loc, acc, outElemType);
            if (!mlir::isa<mlir::RankedTensorType>(opResult.getType())) {
              auto splatTy = mlir::RankedTensorType::get({blockSize}, opResult.getType());
              opResult = builder.create<mlir::triton::SplatOp>(loc, splatTy, opResult);
            }
            for (int o = 0; o < slot.wiring.numOutputs; o++)
                    ssaValues[slot.wiring.outputSlotIndices[o]] =
                        roundSectionOutput(opResult, slot.wiring.outputSlotIndices[o]);
          } else if (cat == TritonOpCategory::NORMALIZATION) {
            // Normalization uses one program per logical row so RMS/softmax/layer-norm
            // operate over the last dimension instead of flattening the whole tensor.
            // A normalization this section cannot lower fails the module: skipping
            // it would ship a kernel that never computes its output.
            auto rejectNormalization = [&](const char* why) {
              DSP_DIAG_SLOT(FALLBACK, si,
                            "TritonIRBuilder::buildSectionedModule: normalization '%s' at slot %d %s. "
                            "Failing module build so the segment runs natively.",
                            slot.ident.opName.c_str(), si, why);
              result.valid = false;
            };
            if (slot.wiring.numInputs < 1) { rejectNormalization("has no inputs"); return result; }
            int inputSrc = slot.wiring.inputSourceIndices[0];
            auto inputShape = resolveShape(inputSrc);
            if (inputShape.empty()) { rejectNormalization("has no input shape"); return result; }

            int64_t actualNumElements = shapeLength(inputShape);
            // Every admitted normalization runs over the trailing axis
            // (normalizationRejection below fails the module otherwise).
            int64_t logicalRowLen = inputShape.back();
            if (actualNumElements <= 0 || logicalRowLen <= 0) {
              rejectNormalization("has an empty input or row");
              return result;
            }
            {
              const std::string admitKey = tritonOpKey(slot);
              const bool isSkipRms = admitKey == "skip_rms_norm";
              auto operandType = [&](int pos) {
                return pos < slot.wiring.numInputs ? resolveDtype(slot.wiring.inputSourceIndices[pos])
                                                   : DataType::UNKNOWN;
              };
              const std::string rejection = normalizationRejection(
                  slot, admitKey, static_cast<int>(inputShape.size()), resolveDtype(inputSrc),
                  operandType(isSkipRms ? 2 : 1), operandType(isSkipRms ? 3 : 2));
              if (!rejection.empty()) {
                rejectNormalization(rejection.c_str());
                return result;
              }
            }
            // The row kernel addresses its input, skip, gain, bias and outputs as
            // packed row-major buffers, one output element per input element.
            for (int inp = 0; inp < slot.wiring.numInputs; ++inp) {
              const int src = slot.wiring.inputSourceIndices[inp];
              if (!operandIsRowMajor(resolveShape(src), resolveStrides(src))) {
                rejectNormalization("has an input that is not dense C-order");
                return result;
              }
            }
            for (int o = 0; o < slot.wiring.numOutputs; ++o) {
              const int out = slot.wiring.outputSlotIndices[o];
              const LongType outLength = resolveLength(out);
              if ((outLength >= 0 && outLength != actualNumElements) ||
                  !operandIsRowMajor(resolveShape(out), resolveStrides(out))) {
                rejectNormalization("has an output that is not a dense C-order array of its input's size");
                return result;
              }
            }

            int64_t numRows = std::max<int64_t>(1, (actualNumElements + logicalRowLen - 1) / logicalRowLen);
            int64_t paddedRowLen = 1;
            while (paddedRowLen < logicalRowLen) paddedRowLen <<= 1;

            auto rowIdxType = builder.getI32Type();
            auto rowRangeType = mlir::RankedTensorType::get({paddedRowLen}, rowIdxType);
            auto rowMaskType = mlir::RankedTensorType::get({paddedRowLen}, builder.getI1Type());
            auto rowBase = builder.create<mlir::arith::MulIOp>(
                loc, pid, builder.create<mlir::arith::ConstantIntOp>(loc, logicalRowLen, 32));

            auto loadRowFromBuffer = [&](mlir::Value bufferArg,
                                         mlir::Type elemType,
                                         mlir::Value baseOffset,
                                         int64_t logicalLen) -> mlir::Value {
              int64_t paddedLen = 1;
              while (paddedLen < logicalLen) paddedLen <<= 1;

              auto ptrType = mlir::cast<mlir::triton::PointerType>(bufferArg.getType());
              auto idxTensorType = mlir::RankedTensorType::get({paddedLen}, rowIdxType);
              auto ptrTensorType = mlir::RankedTensorType::get({paddedLen}, ptrType);
              auto dataTensorType = mlir::RankedTensorType::get({paddedLen}, elemType);

              auto range = builder.create<mlir::triton::MakeRangeOp>(loc, idxTensorType, 0, paddedLen);
              auto baseSplat = builder.create<mlir::triton::SplatOp>(loc, idxTensorType, baseOffset);
              auto vecOffsets = builder.create<mlir::arith::AddIOp>(loc, baseSplat, range);

              auto lenConst = builder.create<mlir::arith::ConstantIntOp>(loc, logicalLen, 32);
              auto lenSplat = builder.create<mlir::triton::SplatOp>(loc, idxTensorType, lenConst);
              auto localMask = builder.create<mlir::arith::CmpIOp>(
                  loc, mlir::arith::CmpIPredicate::slt, range, lenSplat);

              auto splatPtr = builder.create<mlir::triton::SplatOp>(loc, ptrTensorType, bufferArg);
              auto ptrs = builder.create<mlir::triton::AddPtrOp>(loc, ptrTensorType, splatPtr, vecOffsets);
              auto zero = builder.create<mlir::arith::ConstantOp>(
                  loc, builder.getFloatAttr(elemType, 0.0));
              auto zeroTensor = builder.create<mlir::triton::SplatOp>(loc, dataTensorType, zero);
              return builder.create<mlir::triton::LoadOp>(
                  loc, ptrs.getResult(), localMask.getResult(), zeroTensor.getResult(),
                  mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);
            };

            auto loadNormInput = [&](int src, bool rowWise) -> mlir::Value {
              auto ssaIt = ssaValues.find(src);
              if (ssaIt != ssaValues.end()) {
                return ssaIt->second;
              }

              auto argIt = slotToArgIdx.find(src);
              if (argIt == slotToArgIdx.end()) return mlir::Value();
              auto bufferArg = getBufferArg(argIt->second);
              if (!bufferArg) return mlir::Value();

              DataType dtype = resolveDtype(src);
              auto elemType = getMLIRType(builder, dtype);
              auto sideShape = resolveShape(src);
              if (sideShape.empty()) return mlir::Value();

              int64_t logicalLen = rowWise ? logicalRowLen : shapeLength(sideShape);
              if (logicalLen <= 0) return mlir::Value();

              mlir::Value baseOffset = rowBase;
              if (!rowWise) {
                baseOffset = builder.create<mlir::arith::ConstantIntOp>(loc, 0, 32).getResult();
              }
              return loadRowFromBuffer(bufferArg, elemType, baseOffset, logicalLen);
            };

            auto numRowsConst = builder.create<mlir::arith::ConstantIntOp>(loc, numRows, 32);
            auto rowActive = builder.create<mlir::arith::CmpIOp>(
                loc, mlir::arith::CmpIPredicate::slt, pid, numRowsConst);
            auto rowIf = builder.create<mlir::scf::IfOp>(loc, rowActive, /*withElseRegion=*/false);
            builder.setInsertionPointToStart(&rowIf.getThenRegion().front());

            mlir::Value inputValue = loadNormInput(inputSrc, true);
            if (!inputValue) {
              builder.create<mlir::scf::YieldOp>(loc);
              builder.setInsertionPointAfter(rowIf);
              rejectNormalization("has an input with neither a value nor a buffer argument");
              return result;
            }

            auto inputTensorType = mlir::cast<mlir::RankedTensorType>(inputValue.getType());
            int axis = inputTensorType.getRank() - 1;
            if (axis < 0) axis = 0;
            auto outSlotIdx = slot.wiring.outputSlotIndices[0];

            const std::string normKey = tritonOpKey(slot);

            auto getNormInput = [&](int inputPos) -> mlir::Value {
              if (inputPos >= slot.wiring.numInputs) return mlir::Value();
              int src = slot.wiring.inputSourceIndices[inputPos];
              return loadNormInput(src, false);
            };

            mlir::Value scaleVal, biasVal, meanVal, varianceVal;
            mlir::Value hiddenValue;  // pre-norm hidden for skip_rms_norm output[1]
            // batchnorm has no op-table row (no NORMALIZATION emitter), so no slot
            // here needs mean/variance operands.
            // A declared operand that cannot be loaded would silently change the math.
            auto rejectMissingOperand = [&](const char* why) {
              builder.create<mlir::scf::YieldOp>(loc);
              builder.setInsertionPointAfter(rowIf);
              rejectNormalization(why);
            };
            if (normKey == "skip_rms_norm") {
              // skip_rms_norm: input[0]=x, input[1]=skip, input[2]=gamma, input[3]=bias(optional).
              // The bias joins the residual before normalization (emitSkipRmsResidual).
              if (slot.wiring.numInputs < 3) {
                rejectMissingOperand("has fewer than the x, skip and gamma inputs");
                return result;
              }
              auto skipVal = loadNormInput(slot.wiring.inputSourceIndices[1], /*rowWise=*/true);
              scaleVal = getNormInput(2);
              mlir::Value skipBias = getNormInput(3);
              if (!skipVal || !scaleVal || (slot.wiring.numInputs > 3 && !skipBias)) {
                rejectMissingOperand("has a skip, gamma or bias input that cannot be loaded");
                return result;
              }
              inputValue = emitSkipRmsResidual(builder, loc, inputValue, skipVal, skipBias, scaleVal,
                                               getMLIRType(builder, resolveDtype(inputSrc)), hiddenValue);
            } else {
              scaleVal = getNormInput(1);
              biasVal = getNormInput(2);
              if ((slot.wiring.numInputs > 1 && !scaleVal) || (slot.wiring.numInputs > 2 && !biasVal)) {
                rejectMissingOperand("has a gain or bias input that cannot be loaded");
                return result;
              }
            }

            float epsilon2 = (slot.args.numTArgs > 0 && slot.args.tArgs) ? static_cast<float>(slot.args.tArgs[0]) : 1e-5f;
            auto opResult = emitNormalizationOp(builder, loc, slot.ident.opName, inputValue, axis,
                                                inputTensorType, scaleVal, biasVal,
                                                meanVal, varianceVal, epsilon2, logicalRowLen);
            if (!mlir::isa<mlir::RankedTensorType>(opResult.getType())) {
              auto splatTensorType = mlir::RankedTensorType::get({paddedRowLen}, opResult.getType());
              opResult = builder.create<mlir::triton::SplatOp>(loc, splatTensorType, opResult);
            }

            // Store all outputs: output[0]=normed, output[1]=hidden for skip_rms_norm
            for (int o = 0; o < slot.wiring.numOutputs; o++) {
              auto curOutSlot = slot.wiring.outputSlotIndices[o];
              // skip_rms_norm: output[1] is the pre-norm hidden (input+skip)
              mlir::Value outVal = (o == 1 && hiddenValue) ? hiddenValue : opResult;
              auto outArgIt = slotToArgIdx.find(curOutSlot);
              if (outArgIt != slotToArgIdx.end()) {
                auto outFuncArg = getBufferArg(outArgIt->second);
                auto outPtrType = mlir::cast<mlir::triton::PointerType>(outFuncArg.getType());
                auto outElemType = outPtrType.getPointeeType();
                auto outPtrTensorType = mlir::RankedTensorType::get({paddedRowLen}, outPtrType);
                auto rowRange = builder.create<mlir::triton::MakeRangeOp>(loc, rowRangeType, 0, paddedRowLen);
                auto rowBaseSplat = builder.create<mlir::triton::SplatOp>(loc, rowRangeType, rowBase);
                auto rowOffsets = builder.create<mlir::arith::AddIOp>(loc, rowBaseSplat, rowRange);
                auto rowLenConst = builder.create<mlir::arith::ConstantIntOp>(loc, logicalRowLen, 32);
                auto rowLenSplat = builder.create<mlir::triton::SplatOp>(loc, rowRangeType, rowLenConst);
                auto rowMask = builder.create<mlir::arith::CmpIOp>(
                    loc, mlir::arith::CmpIPredicate::slt, rowRange, rowLenSplat);
                auto splatPtr = builder.create<mlir::triton::SplatOp>(loc, outPtrTensorType, outFuncArg);
                auto ptrs = builder.create<mlir::triton::AddPtrOp>(loc, outPtrTensorType, splatPtr, rowOffsets);
                mlir::Value storeVal = castTo(builder, loc, outVal, outElemType);
                builder.create<mlir::triton::StoreOp>(loc, ptrs, storeVal, rowMask,
                    mlir::triton::CacheModifier::NONE,
                    mlir::triton::EvictionPolicy::NORMAL);
                customStoredOutputs.insert(curOutSlot);
              }
              ssaValues[curOutSlot] = roundSectionOutput(outVal, curOutSlot);
            }

            // ── Normalization epilogue: emit absorbed elementwise ops ──
            // These ops (residual add, dropout, cast, etc.) operate on the
            // normalization output which is now in the SSA value map.
            // They run per-row within the same scf.if block, so data stays
            // in registers (no global memory round-trip for the intermediate).
            if (sec.normEpilogueCount > 0 && sec.normEpilogueStartSlot >= 0) {
              DSP_DIAG(COMPILE, "buildSectionedModule: emitting %d norm epilogue ops [%d-%d]",
                        sec.normEpilogueCount, sec.normEpilogueStartSlot, sec.normEpilogueEndSlot);
              // Epilogue lanes: this program's row of the normalization input's
              // row-major elements.
              auto normLaneRange = builder.create<mlir::triton::MakeRangeOp>(loc, rowRangeType, 0, paddedRowLen);
              auto normLaneBase = builder.create<mlir::triton::SplatOp>(loc, rowRangeType, rowBase);
              mlir::Value normLanes = builder.create<mlir::arith::AddIOp>(loc, normLaneBase, normLaneRange);
              auto normLaneLen = builder.create<mlir::triton::SplatOp>(
                  loc, rowRangeType, builder.create<mlir::arith::ConstantIntOp>(loc, logicalRowLen, 32));
              mlir::Value normLaneMask = builder.create<mlir::arith::CmpIOp>(
                  loc, mlir::arith::CmpIPredicate::slt, normLaneRange, normLaneLen);
              auto rejectNormEpilogueOperand = [&](int epi, int src, const char* why) {
                DSP_DIAG_SLOT(FALLBACK, epi,
                              "buildSectionedModule: norm epilogue op '%s' at slot %d: operand %d %s. "
                              "Failing module build.",
                              slots[epi].ident.opName.c_str(), epi, src, why);
                result.valid = false;
              };
              for (int epi = sec.normEpilogueStartSlot; epi <= sec.normEpilogueEndSlot; epi++) {
                auto& epiSlot = slots[epi];
                auto epiCat = getOpCategory(epiSlot.ident.opName);
                auto epiIt = opTable.find(epiSlot.ident.opName);
                if (epiIt == opTable.end()) {
                  DSP_DIAG_SLOT(FALLBACK, epi,
                                "buildSectionedModule: norm epilogue op '%s' at slot %d has no Triton op-table "
                                "row. Failing module build so the segment runs natively.",
                                epiSlot.ident.opName.c_str(), epi);
                  result.valid = false;
                  return result;
                }
                const auto& epiMapping = epiIt->second;

                // Ensure all inputs are in SSA value map (load per-row from global memory if needed).
                // clipbyvalue bound inputs are element-0 scalars read by emitClipByValueSlot,
                // never per-row operands.
                const bool epiClipScalarBounds =
                    isDeclarableClipByValueSlot(epiSlot) && epiSlot.wiring.numInputs >= 3;
                // broadcast_to's shape tensor is metadata, not lane data.
                const bool epiShapeOperand =
                    epiSlot.ident.opName == "broadcast_to" && epiSlot.wiring.numInputs == 2;
                for (int inp = 0; inp < epiSlot.wiring.numInputs; inp++) {
                  if (epiClipScalarBounds && inp >= 1) continue;
                  if (epiShapeOperand && inp == 1) continue;
                  int srcIdx = epiSlot.wiring.inputSourceIndices[inp];
                  if (ssaValues.count(srcIdx)) {
                    // A value computed in this section holds one lane per element of its own output.
                    if (resolveLength(srcIdx) != actualNumElements) {
                      rejectNormEpilogueOperand(epi, srcIdx, "is a section value that does not span the rows");
                      return result;
                    }
                    continue;
                  }
                  auto argIt = slotToArgIdx.find(srcIdx);
                  if (argIt == slotToArgIdx.end()) continue;
                  auto bufferArg = getBufferArg(argIt->second);
                  if (!bufferArg) continue;
                  mlir::Value address = epilogueOffsets(srcIdx, normLanes, inputShape, false);
                  if (!address) {
                    rejectNormEpilogueOperand(epi, srcIdx, "does not broadcast to the normalized input");
                    return result;
                  }
                  auto ptrType = mlir::cast<mlir::triton::PointerType>(bufferArg.getType());
                  auto ptrTensorType = mlir::RankedTensorType::get({paddedRowLen}, ptrType);
                  auto splatPtr = builder.create<mlir::triton::SplatOp>(loc, ptrTensorType, bufferArg);
                  auto ptrs = builder.create<mlir::triton::AddPtrOp>(loc, ptrTensorType, splatPtr, address);
                  ssaValues[srcIdx] = builder.create<mlir::triton::LoadOp>(loc,
                      ptrs.getResult(), normLaneMask, mlir::Value(),
                      mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);
                }

                mlir::Value epiResult;
                if (epiCat == TritonOpCategory::BINARY_ELEMENTWISE && epiSlot.wiring.numInputs >= 2) {
                  auto lhsIt = ssaValues.find(epiSlot.wiring.inputSourceIndices[0]);
                  auto rhsIt = ssaValues.find(epiSlot.wiring.inputSourceIndices[1]);
                  if (lhsIt != ssaValues.end() && rhsIt != ssaValues.end()) {
                    epiResult = emitBinaryElementwise(builder, loc, epiMapping, epiSlot, lhsIt->second, rhsIt->second,
                                                     resolveDtype(epiSlot.wiring.inputSourceIndices[0]));
                  }
                } else if (epiCat == TritonOpCategory::UNARY_ELEMENTWISE && epiSlot.wiring.numInputs >= 1) {
                  auto inputIt = ssaValues.find(epiSlot.wiring.inputSourceIndices[0]);
                  if (inputIt != ssaValues.end() && isClipByValueSlot(epiSlot)) {
                    std::string reason;
                    epiResult = emitSectionClipByValue(epi, inputIt->second, reason);
                    if (!epiResult) {
                      DSP_DIAG_SLOT(FALLBACK, epi,
                                    "buildSectionedModule: norm epilogue clip_by_value at slot %d cannot be "
                                    "lowered with native semantics (%s). Failing module build.",
                                    epi, reason.c_str());
                      result.valid = false;
                      return result;
                    }
                  } else if (inputIt != ssaValues.end()) {
                    epiResult = emitUnaryElementwise(builder, loc, epiMapping, epiSlot, inputIt->second, static_cast<int>(paddedRowLen));
                  }
                } else if (epiCat == TritonOpCategory::IDENTITY && epiSlot.wiring.numInputs >= 1) {
                  // Same forwarded operand as the pointwise IDENTITY lowering.
                  const int identIdx = epiSlot.ident.opName == "broadcast_to"
                                           ? 0 : (epiSlot.wiring.numInputs >= 2 ? 1 : 0);
                  auto inputIt = ssaValues.find(epiSlot.wiring.inputSourceIndices[identIdx]);
                  if (inputIt != ssaValues.end()) epiResult = inputIt->second;
                } else if (epiCat == TritonOpCategory::CAST && epiSlot.wiring.numInputs >= 1) {
                  // Same conversion as the pointwise CAST lowering (emitDtypeCast),
                  // never a bare forward that leaves the conversion to the store.
                  auto inputIt = ssaValues.find(epiSlot.wiring.inputSourceIndices[0]);
                  if (inputIt != ssaValues.end()) {
                    if (epiSlot.isIdentityOp()) {
                      epiResult = inputIt->second;
                    } else {
                      DataType targetDtype = FLOAT32;
                      if (epiSlot.args.numDArgs > 0 && epiSlot.args.dArgs) {
                        targetDtype = epiSlot.args.dArgs[0];
                      } else if (epiSlot.args.numIArgs > 0 && epiSlot.args.iArgs) {
                        targetDtype = static_cast<DataType>(epiSlot.args.iArgs[0]);
                      } else if (epiSlot.wiring.numOutputs > 0) {
                        targetDtype = resolveDtype(epiSlot.wiring.outputSlotIndices[0]);
                      }
                      epiResult = emitDtypeCast(builder, loc, inputIt->second, getMLIRType(builder, targetDtype),
                                                resolveDtype(epiSlot.wiring.inputSourceIndices[0]), targetDtype);
                    }
                  }
                }

                if (!epiResult) {
                  DSP_DIAG_SLOT(FALLBACK, epi,
                                "buildSectionedModule: norm epilogue op '%s' at slot %d produced no value "
                                "(missing operand or no lowering for its category). Failing module build.",
                                epiSlot.ident.opName.c_str(), epi);
                  result.valid = false;
                  return result;
                }
                for (int o = 0; o < epiSlot.wiring.numOutputs; o++) {
                  if (resolveLength(epiSlot.wiring.outputSlotIndices[o]) != actualNumElements) {
                    rejectNormEpilogueOperand(epi, epiSlot.wiring.outputSlotIndices[o],
                                              "is an output that does not span the rows");
                    return result;
                  }
                }
                {
                  for (int o = 0; o < epiSlot.wiring.numOutputs; o++) {
                    ssaValues[epiSlot.wiring.outputSlotIndices[o]] =
                        roundSectionOutput(epiResult, epiSlot.wiring.outputSlotIndices[o]);
                  }
                  // Store the epilogue result over the same lanes
                  auto epiOutSlotIdx = epiSlot.wiring.outputSlotIndices[0];
                  auto epiOutArgIt = slotToArgIdx.find(epiOutSlotIdx);
                  if (epiOutArgIt != slotToArgIdx.end()) {
                    mlir::Value epiOutAddress = epilogueOffsets(epiOutSlotIdx, normLanes, inputShape, true);
                    if (!epiOutAddress) {
                      rejectNormEpilogueOperand(epi, epiOutSlotIdx, "is an output laid out unlike the normalized input");
                      return result;
                    }
                    auto epiOutFuncArg = getBufferArg(epiOutArgIt->second);
                    auto epiOutPtrType = mlir::cast<mlir::triton::PointerType>(epiOutFuncArg.getType());
                    auto epiOutElemType = epiOutPtrType.getPointeeType();
                    auto epiOutPtrTensorType = mlir::RankedTensorType::get({paddedRowLen}, epiOutPtrType);
                    auto epiSplatPtr = builder.create<mlir::triton::SplatOp>(loc, epiOutPtrTensorType, epiOutFuncArg);
                    auto epiPtrs = builder.create<mlir::triton::AddPtrOp>(loc, epiOutPtrTensorType, epiSplatPtr, epiOutAddress);
                    auto epiStoreVal = castTo(builder, loc, epiResult, epiOutElemType);
                    builder.create<mlir::triton::StoreOp>(loc, epiPtrs, epiStoreVal, normLaneMask,
                        mlir::triton::CacheModifier::NONE,
                        mlir::triton::EvictionPolicy::NORMAL);
                    customStoredOutputs.insert(epiOutSlotIdx);
                  }
                  DSP_DIAG(COMPILE, "  norm epilogue op '%s' at slot %d emitted successfully",
                            epiSlot.ident.opName.c_str(), epi);
                }
              }
            }

            builder.create<mlir::scf::YieldOp>(loc);
            builder.setInsertionPointAfter(rowIf);
          } else if (cat == TritonOpCategory::ROPE) {
            // ─── ROPE: pair rotation, every operand addressed through its own strides ───
            if (sec.type != KernelSectionType::ELEMENTWISE) {
              rejectSlot(si, "is RoPE outside an elementwise section");
            }
            auto ropeOperand = [&](int src) -> RoPEOperand {
              RoPEOperand operand;
              auto argIt = slotToArgIdx.find(src);
              if (argIt != slotToArgIdx.end()) {
                operand.ptr = getBufferArg(argIt->second);
                // Sections share no grid barrier, so only a buffer no section
                // of this kernel writes holds its value for every lane.
                operand.readable = !internalSlotOutputs.count(src);
                const auto& arg = result.args[argIt->second];
                if (arg.shapeKnown) {
                  operand.known = true;
                  operand.shape = arg.shape;
                  operand.strides = arg.strides;
                  operand.dtype = arg.dtype;
                  operand.empty = arg.elementCount() == 0;
                }
              }
              const LongType length = resolveLength(src);
              if (!operand.known && length >= 0) {
                operand.known = true;
                operand.shape = resolveShape(src);
                operand.strides = resolveStrides(src);
                operand.dtype = resolveDtype(src);
              }
              if (length == 0) operand.empty = true;
              return operand;
            };
            const RoPEEmission rope = resolveRoPE(slot, si, ropeOperand);
            if (rope.input.shape != secMaxOutputShape) rejectSlot(si, "does not span its section's output shape");
            const LongType total = shapeElements(rope.input.shape);
            if (static_cast<LongType>(std::max(1, sec.gridRequirement)) * blockSize < total) {
              rejectSlot(si, "runs on " + std::to_string(sec.gridRequirement) + " blocks of " +
                                 std::to_string(blockSize) + " lanes, fewer than its " + std::to_string(total) +
                                 " elements");
            }
            mlir::Value laneMask = builder.create<mlir::arith::AndIOp>(
                loc, mask,
                builder.create<mlir::arith::CmpIOp>(
                    loc, mlir::arith::CmpIPredicate::slt, offsets,
                    splatConstantI32(builder, loc, i32TensorType, static_cast<int>(total))));

            const int inputSrc = slot.wiring.inputSourceIndices[0];
            mlir::Value inputSSA;
            auto ssaIt = ssaValues.find(inputSrc);
            if (ssaIt != ssaValues.end()) {
              auto ssaType = mlir::dyn_cast<mlir::RankedTensorType>(ssaIt->second.getType());
              if (ssaType && ssaType.getRank() == 1 && ssaType.getDimSize(0) == blockSize) inputSSA = ssaIt->second;
            }
            // Partners come from the block's SSA tile when every pair lies
            // inside it, otherwise from the input buffer.
            const bool gather = inputSSA && hasBlockLocalRoPEPairs(blockSize, rope.headDim,
                                                                   rope.interleaved ? 1 : 0, rope.rotateDims);
            if (!gather && !(rope.input.readable && rope.input.ptr)) {
              rejectSlot(si, "has pairs that cross its block and an input this kernel produces");
            }
            ssaValues[slot.wiring.outputSlotIndices[0]] =
                emitRoPE(builder, loc, rope, offsets, laneMask, inputSSA, gather, blockSize);
          } else if (cat == TritonOpCategory::CONSTANT_GENERATION) {
            // Constant generation ops produce values independent of input data.
            // Must emit proper constants — NOT forward input SSA values.
            // Values come from op args and operand metadata, never from a buffer: by
            // build time a warmup color may have given the output's storage to a later slot.
            DataType outDtype = FLOAT32;
            if (slot.wiring.numOutputs > 0) {
              int outIdx = slot.wiring.outputSlotIndices[0];
              outDtype = resolveDtype(outIdx);
            }
            auto cgElemType = getMLIRType(builder, outDtype);
            auto cgTensorType = mlir::RankedTensorType::get({blockSize}, cgElemType);

            // Exact declared names; tritonOpKey maps the zeros_like/zeroslike synonyms to zeros_as.
            const std::string cgKey = tritonOpKey(slot);

            mlir::Value cgResult;
            if (cgKey == "ones_as") {
              cgResult = splatConstantF32(builder, loc, cgTensorType, 1.0f);
            } else if (cgKey == "create" || cgKey == "set_scalar") {
              // create zero-fills its output (or leaves it unset when not initialized),
              // so the fill is 0 unless a tArg supplies it.
              const float fillVal =
                  (slot.args.numTArgs > 0 && slot.args.tArgs) ? static_cast<float>(slot.args.tArgs[0]) : 0.0f;
              cgResult = splatConstantF32(builder, loc, cgTensorType, fillVal);
            } else if (cgKey == "range") {
              const auto [start, step] = rangeStartAndDelta(slot, si);
              int rangeLen = blockSize;
              if (slot.wiring.numOutputs > 0) {
                int outIdx = slot.wiring.outputSlotIndices[0];
                auto outShape = resolveShape(outIdx);
                LongType outLen = shapeLength(outShape);
                if (outLen > 0) rangeLen = static_cast<int>(outLen);
              }
              auto cgI32TensorTy = mlir::RankedTensorType::get({blockSize}, builder.getI32Type());
              auto cgF32TensorTy = mlir::RankedTensorType::get({blockSize}, builder.getF32Type());
              auto rangeLenConst = builder.create<mlir::arith::ConstantIntOp>(loc, rangeLen, 32);
              auto splatRangeLen = builder.create<mlir::triton::SplatOp>(loc, cgI32TensorTy, rangeLenConst);
              auto modOffsets = builder.create<mlir::arith::RemUIOp>(loc, offsets, splatRangeLen);
              auto floatOffsets = builder.create<mlir::arith::SIToFPOp>(loc, cgF32TensorTy, modOffsets);
              auto startSplat = splatConstantF32(builder, loc, cgF32TensorTy, start);
              auto stepSplat = splatConstantF32(builder, loc, cgF32TensorTy, step);
              auto scaled = builder.create<mlir::arith::MulFOp>(loc, floatOffsets, stepSplat);
              cgResult = builder.create<mlir::arith::AddFOp>(loc, startSplat, scaled);
              cgResult = castTo(builder, loc, cgResult, cgElemType);
            } else if (cgKey == "shape_of") {
              // shape_of(x) is x's shape, taken from x's metadata.
              const auto outShape = slot.wiring.numOutputs > 0
                  ? resolveShape(slot.wiring.outputSlotIndices[0]) : std::vector<LongType>{};
              const auto inShape = slot.wiring.numInputs > 0
                  ? resolveShape(slot.wiring.inputSourceIndices[0]) : std::vector<LongType>{};
              if (outShape.size() != 1 || outShape[0] != static_cast<LongType>(inShape.size())) {
                rejectSlot(si, "has input rank " + std::to_string(inShape.size()) +
                                   " but output length " +
                                   (outShape.size() == 1 ? std::to_string(outShape[0]) : std::string("(unresolved)")));
              }
              const int outLen = static_cast<int>(inShape.size());
              if (outLen == 0) {
                cgResult = splatConstantF32(builder, loc, cgTensorType, 0.0f);
              } else {
                auto cgI32TensorTy = mlir::RankedTensorType::get({blockSize}, builder.getI32Type());
                auto cgF32TensorTy = mlir::RankedTensorType::get({blockSize}, builder.getF32Type());
                auto outLenConst = builder.create<mlir::arith::ConstantIntOp>(loc, outLen, 32);
                auto splatOutLen = builder.create<mlir::triton::SplatOp>(loc, cgI32TensorTy, outLenConst);
                auto modOffs = builder.create<mlir::arith::RemUIOp>(loc, offsets, splatOutLen);
                cgResult = splatConstantF32(builder, loc, cgF32TensorTy, 0.0f);
                for (int d = outLen - 1; d >= 0; d--) {
                  float dimVal = static_cast<float>(inShape[d]);
                  auto dimConst = builder.create<mlir::arith::ConstantIntOp>(loc, d, 32);
                  auto splatDim = builder.create<mlir::triton::SplatOp>(loc, cgI32TensorTy, dimConst);
                  auto cmp = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq,
                                                                   modOffs, splatDim);
                  auto dimValSplat = splatConstantF32(builder, loc, cgF32TensorTy, dimVal);
                  cgResult = builder.create<mlir::arith::SelectOp>(loc, cmp, dimValSplat, cgResult);
                }
                cgResult = castTo(builder, loc, cgResult, cgElemType);
              }
            } else if (cgKey == "min_max_datatype") {
              cgResult = emitDatatypeLimitSplat(builder, loc, cgTensorType, slot, outDtype, si);
            } else if (cgKey == "zeros_as") {
              cgResult = splatConstantF32(builder, loc, cgTensorType, 0.0f);
            } else {
              // onehot, eye, linspace, fill, size, size_at, rank, sequence_mask: no lowering
              // here, and a zero fill would be silently wrong.
              rejectSlot(si, "has no constant-generation lowering");
            }

            if (cgResult) {
              for (int o = 0; o < slot.wiring.numOutputs; o++) ssaValues[slot.wiring.outputSlotIndices[o]] = cgResult;
            }
          } else if (cat == TritonOpCategory::SHAPE_MANIPULATION) {
            // Shape ops (reshape, squeeze, expand_dims, permute, transpose) are
            // now isolated into their own SHAPE_MANIPULATION sections by
            // identifySections() and always run via native fallback.  This SSA
            // forwarding code should never be reached, but is kept as defensive
            // fallback.  It is correct only for non-permute ops (identity view).
            const bool isTrailingPermute =
                sec.hasTrailingPermute && slot.wiring.numOutputs > 0 &&
                slot.wiring.outputSlotIndices[0] == sec.trailingPermuteOutputSlotIdx;
            if (isTrailingPermute) {
              // Written only by the transposed store after this loop; a forwarded
              // value would also be stored in input order to the same buffer.
              continue;
            }
            const std::string shapeKey = tritonOpKey(slot);
            const bool logicalOrderView = shapeKey == "reshape" || shapeKey == "squeeze" ||
                                          shapeKey == "expand_dims" || shapeKey == "flatten";
            if (!logicalOrderView) {
              rejectSlot(si, "is a reordering shape op inside a fused section (only its own native section "
                             "or the trailing-permute store can express it)");
            }
            auto inputIt = slot.wiring.numInputs >= 1 ? ssaValues.find(slot.wiring.inputSourceIndices[0])
                                                      : ssaValues.end();
            if (inputIt == ssaValues.end()) {
              rejectSlot(si, "has no operand value to forward");
            }
            for (int o = 0; o < slot.wiring.numOutputs; o++) ssaValues[slot.wiring.outputSlotIndices[o]] = inputIt->second;
          }
        }

        // Store cross-section intermediate outputs to global memory
        for (int si = sec.startSlot; si <= sec.endSlot; si++) {
          for (int o = 0; o < slots[si].wiring.numOutputs; o++) {
            int outIdx = slots[si].wiring.outputSlotIndices[o];
            if (!externalOutputs.count(outIdx)) continue;
            if (customStoredOutputs.count(outIdx)) continue;
            if (sec.hasTrailingPermute && outIdx == sec.trailingPermuteOutputSlotIdx) continue;
            auto ssaIt = ssaValues.find(outIdx);
            auto argIt = slotToArgIdx.find(outIdx);
            if (ssaIt == ssaValues.end() && slots[si].frozenConstantSlot()) continue;  // buffer already holds it
            if (ssaIt == ssaValues.end() || argIt == slotToArgIdx.end()) {
              // An output read outside this section that the section neither
              // computed nor stored would leave its buffer stale.
              DSP_DIAG_SLOT(FALLBACK, si,
                            "TritonIRBuilder::buildSectionedModule: %s at slot %d left externally visible "
                            "output slot %d without a %s. Failing module build.",
                            slots[si].ident.opName.c_str(), si, outIdx,
                            ssaIt == ssaValues.end() ? "value" : "buffer argument");
              result.valid = false;
              return result;
            }

            auto funcArg = getBufferArg(argIt->second);
            // Derive pointer type from actual function arg (avoids dtype mismatch)
            auto ptrType = mlir::cast<mlir::triton::PointerType>(funcArg.getType());
            auto elemType = ptrType.getPointeeType();
            auto ptrTensorType = mlir::RankedTensorType::get({blockSize}, ptrType);
            auto splatPtr = builder.create<mlir::triton::SplatOp>(loc, ptrTensorType, funcArg);
            auto& outArgDesc = result.args[argIt->second];
            mlir::Value storeOffsets = offsets;
            if (outArgDesc.isNonContiguous() && outArgDesc.shapeKnown &&
                outArgDesc.strides.size() == outArgDesc.shape.size() &&
                !outArgDesc.shape.empty()) {
              int rank = static_cast<int>(outArgDesc.shape.size());
              std::vector<LongType> logicalStrides(rank, 1);
              for (int d = rank - 2; d >= 0; d--) {
                logicalStrides[d] = logicalStrides[d + 1] * outArgDesc.shape[d + 1];
              }
              mlir::Value physicalOffset =
                  splatConstantI32(builder, loc, i32TensorType, 0);
              for (int d = 0; d < rank; d++) {
                if (outArgDesc.shape[d] <= 1 || outArgDesc.strides[d] == 0) continue;
                mlir::Value coord = offsets;
                if (logicalStrides[d] > 1) {
                  auto logicalStride = splatConstantI32(
                      builder, loc, i32TensorType,
                      static_cast<int>(logicalStrides[d]));
                  coord = builder.create<mlir::arith::DivUIOp>(
                      loc, coord, logicalStride);
                }
                auto dim = splatConstantI32(
                    builder, loc, i32TensorType,
                    static_cast<int>(outArgDesc.shape[d]));
                coord = builder.create<mlir::arith::RemUIOp>(loc, coord, dim);
                if (outArgDesc.strides[d] == 1) {
                  physicalOffset = builder.create<mlir::arith::AddIOp>(
                      loc, physicalOffset, coord);
                } else {
                  auto physicalStride = splatConstantI32(
                      builder, loc, i32TensorType,
                      static_cast<int>(outArgDesc.strides[d]));
                  auto contribution = builder.create<mlir::arith::MulIOp>(
                      loc, coord, physicalStride);
                  physicalOffset = builder.create<mlir::arith::AddIOp>(
                      loc, physicalOffset, contribution);
                }
              }
              storeOffsets = physicalOffset;
              DSP_DIAG(COMPILE,
                       "TritonIRBuilder::buildSectionedModule: output slot %d "
                       "is NON-CONTIGUOUS; using logical-to-physical stride mapping",
                       outIdx);
            }
            auto ptrs = builder.create<mlir::triton::AddPtrOp>(
                loc, ptrTensorType, splatPtr, storeOffsets);
            mlir::Value storeVal = castTo(builder, loc, ssaIt->second, elemType);
            mlir::Value outMask = mask;
            auto outShape = resolveShape(outIdx);
            LongType outElements = shapeLength(outShape);
            if (outElements > 0) {
              if (outElements > static_cast<LongType>(2147483647)) {
                outElements = static_cast<LongType>(2147483647);
              }
              auto outN = builder.create<mlir::arith::ConstantIntOp>(
                  loc, static_cast<int>(outElements), 32);
              auto splatOutN = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, outN);
              outMask = builder.create<mlir::arith::CmpIOp>(
                  loc, mlir::arith::CmpIPredicate::slt, offsets, splatOutN);
            }
            // Keep empty/scalar domains and evaluation/store predicates identical.
            if (domainEvaluation) outMask = outputMasks.at(outIdx);
            builder.create<mlir::triton::StoreOp>(loc, ptrs, storeVal, outMask,
                                                   mlir::triton::CacheModifier::NONE,
                                                   mlir::triton::EvictionPolicy::NORMAL);
          }
        }

        // ── Trailing permute fusion: transposed store ──
        // If this section absorbed a trailing permute, store the permute's input SSA
        // value to the permute's OUTPUT buffer using permuted offsets.
        if (sec.hasTrailingPermute && sec.trailingPermuteInputSlotIdx >= 0) {
          auto ssaIt = ssaValues.find(sec.trailingPermuteInputSlotIdx);
          auto outArgIt = slotToArgIdx.find(sec.trailingPermuteOutputSlotIdx);
          if (ssaIt == ssaValues.end() || outArgIt == slotToArgIdx.end()) {
            DSP_DIAG(FALLBACK,
                     "TritonIRBuilder::buildSectionedModule: trailing permute (input slot %d -> output slot %d) "
                     "has no %s. Failing module build so the segment runs natively.",
                     sec.trailingPermuteInputSlotIdx, sec.trailingPermuteOutputSlotIdx,
                     ssaIt == ssaValues.end() ? "input value" : "output buffer argument");
            result.valid = false;
            return result;
          }
          {
            auto& perm = sec.trailingPermutation;
            auto& inShape = sec.trailingPermuteInputShape;
            auto& outShape = sec.trailingPermuteOutputShape;
            int rank = static_cast<int>(inShape.size());
            int nElements = 1;
            for (auto d : outShape) nElements *= static_cast<int>(d);

            // Compute output strides (row-major)
            std::vector<int> outStrides(rank, 1);
            for (int d = rank - 2; d >= 0; d--)
              outStrides[d] = outStrides[d + 1] * static_cast<int>(outShape[d + 1]);

            // Compute input strides (row-major)
            std::vector<int> inStrides(rank, 1);
            for (int d = rank - 2; d >= 0; d--)
              inStrides[d] = inStrides[d + 1] * static_cast<int>(inShape[d + 1]);

            // Compute permuted store offsets: for each input flat index (offsets),
            // unravel to input coords, apply forward permutation, ravel with output strides.
            // input[d0,d1,...] → output[d_perm_inv[0], d_perm_inv[1], ...] = input[d0,d1,...]
            // We're scattering: for input flat index, compute output flat index.
            mlir::Value dstOffsets = splatConstantI32(builder, loc, i32TensorType, 0);
            mlir::Value remaining = offsets;
            for (int d = 0; d < rank; d++) {
              auto strideConst = splatConstantI32(builder, loc, i32TensorType, inStrides[d]);
              auto coord = builder.create<mlir::arith::DivSIOp>(loc, remaining, strideConst);
              if (d < rank - 1) {
                remaining = builder.create<mlir::arith::RemSIOp>(loc, remaining, strideConst);
              }
              // coord is the d-th coordinate in input space
              // In output space, this coord appears at position perm[d]
              auto outStrideConst = splatConstantI32(builder, loc, i32TensorType, outStrides[perm[d]]);
              auto contrib = builder.create<mlir::arith::MulIOp>(loc, coord, outStrideConst);
              dstOffsets = builder.create<mlir::arith::AddIOp>(loc, dstOffsets, contrib);
            }

            // Store to the permute's output buffer using permuted offsets
            auto outFuncArg = getBufferArg(outArgIt->second);
            DataType dt = resolveDtype(sec.trailingPermuteOutputSlotIdx);
            auto elemType = getMLIRType(builder, dt);
            auto ptrType = mlir::triton::PointerType::get(elemType, 1);
            auto ptrTensorType = mlir::RankedTensorType::get({blockSize}, ptrType);
            auto splatPtr = builder.create<mlir::triton::SplatOp>(loc, ptrTensorType, outFuncArg);
            auto ptrs = builder.create<mlir::triton::AddPtrOp>(loc, ptrTensorType, splatPtr, dstOffsets);
            mlir::Value storeVal = castTo(builder, loc, ssaIt->second, elemType);

            // Mask: only store for valid input indices
            auto nElemConst = builder.create<mlir::arith::ConstantIntOp>(loc, nElements, 32);
            auto splatN2 = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, nElemConst);
            auto permMask = builder.create<mlir::arith::CmpIOp>(
                loc, mlir::arith::CmpIPredicate::slt, offsets, splatN2);
            builder.create<mlir::triton::StoreOp>(loc, ptrs, storeVal, permMask,
                                                   mlir::triton::CacheModifier::NONE,
                                                   mlir::triton::EvictionPolicy::NORMAL);
            sd_debug("TritonIRBuilder::buildSectionedModule: emitted transposed store for "
                      "trailing permute (input slot %d -> output slot %d, nElements=%d)\n",
                      sec.trailingPermuteInputSlotIdx, sec.trailingPermuteOutputSlotIdx, nElements);
          }
        }
        break;
      }

      case KernelSectionType::MATMUL: {
        // ── Matmul section: per-element scalar K-loop + optional epilogue ──
        // For each matmul op in this section, emit scalar matmul and store/load back.
        // If the section has absorbed epilogue ops (bias add, activation), those are
        // processed as elementwise ops after the matmul, reading the matmul output
        // from the SSA value map.
        int matmulEndSlot = (sec.matmulEpilogueStartSlot >= 0)
                              ? sec.matmulEpilogueStartSlot - 1
                              : sec.endSlot;
        // Output of the last per-element matmul: its lanes are the epilogue's lanes.
        int matmulLaneSlot = -1;
        for (int si = sec.startSlot; si <= matmulEndSlot; si++) {
          auto& slot = slots[si];
          if (getOpCategory(slot.ident.opName) != TritonOpCategory::MATMUL) continue;
          if (slot.wiring.numInputs < 2 || slot.wiring.numOutputs < 1) continue;

          // ── fused_gemm_swiglu / rms_norm_linear: dedicated tiled kernels ──
          // The output is stored by whichever program owns each tile, so it is not
          // reloaded into this lane's SSA map: consumers sit behind a barrier and
          // read the stored tensor.
          if (isTiledGemmOp(slot.ident.opName)) {
            const auto g = resolveTiledGemm(si);
            if (slot.ident.opName == "fused_gemm_swiglu") {
              emitGatedMLPKernel(builder, loc, boundSlotArg(si, g.x), boundSlotArg(si, g.mid),
                                 boundSlotArg(si, g.w), boundSlotArg(si, g.out),
                                 g.M, g.N, g.K, g.blocks.m, g.blocks.n, g.blocks.k);
            } else {
              const float eps = (slot.args.numTArgs > 0 && slot.args.tArgs)
                                    ? static_cast<float>(slot.args.tArgs[0]) : 1e-6f;
              emitRmsNormLinearKernel(builder, loc, boundSlotArg(si, g.x), boundSlotArg(si, g.mid),
                                      boundSlotArg(si, g.w), boundSlotArg(si, g.out),
                                      g.M, g.N, g.K, eps, g.blocks.m, g.blocks.n, g.blocks.k);
            }
            customStoredOutputs.insert(g.out);
            continue;
          }

          int aSrc = slot.wiring.inputSourceIndices[0];
          int bSrc = slot.wiring.inputSourceIndices[1];
          int cSlot = slot.wiring.outputSlotIndices[0];

          auto aShape = resolveShape(aSrc);
          auto bShape = resolveShape(bSrc);
          int M = 0, N = 0, K = 0;
          if (aShape.size() >= 2) {
            M = static_cast<int>(aShape[aShape.size() - 2]);
            K = static_cast<int>(aShape[aShape.size() - 1]);
          }
          if (bShape.size() >= 2) {
            N = static_cast<int>(bShape[bShape.size() - 1]);
            if (K == 0) K = static_cast<int>(bShape[bShape.size() - 2]);
          }

          auto aPtr = getSlotArgPtr(aSrc);
          auto bPtr = getSlotArgPtr(bSrc);
          auto cPtr = getSlotArgPtr(cSlot);

          if (M > 0 && N > 0 && K > 0 && aPtr && bPtr && cPtr) {
            NDArray* aArr = triton_matmul::resolve(aSrc, outputSlots, totalOutputSlots, externalInputs, numExternalInputs);
            NDArray* bArr = triton_matmul::resolve(bSrc, outputSlots, totalOutputSlots, externalInputs, numExternalInputs);
            NDArray* cArr = triton_matmul::resolve(cSlot, outputSlots, totalOutputSlots, externalInputs, numExternalInputs);
            // An operand with no live array is known only by its cached shape info;
            // the K-loop can then read it only as a dense C-order [rows, cols] matrix.
            auto cachedDense = [&](NDArray* live, int src, LongType rows, LongType cols) {
              if (live) return true;
              const auto shape = resolveShape(src);
              const auto strides = resolveStrides(src);
              return shape.size() == 2 && strides.size() == 2 && shape[0] == rows && shape[1] == cols &&
                  (rows == 1 || strides[0] == cols) && (cols == 1 || strides[1] == 1);
            };
            if (!cachedDense(aArr, aSrc, M, K) || !cachedDense(bArr, bSrc, K, N) || !cachedDense(cArr, cSlot, M, N)) {
              const std::string msg = "TritonIRBuilder::buildSectionedModule: matmul at slot " + std::to_string(si) +
                  " has an operand without a live array that is not a dense C-order matrix";
              THROW_EXCEPTION(msg.c_str());
            }
            emitPerElementMatmul(builder, loc, pid, blockSize, aPtr, bPtr, cPtr, M, N, K,
                &slot, aArr, bArr, cArr);
            matmulLaneSlot = cSlot;
            DataType outDtype = resolveDtype(cSlot);
            auto loaded = loadBlock(cSlot, outDtype);
            if (loaded) {
              for (int o = 0; o < slot.wiring.numOutputs; o++) ssaValues[slot.wiring.outputSlotIndices[o]] = loaded;
            }
          } else {
            std::string msg = "TritonIRBuilder::buildSectionedModule: matmul at slot " + std::to_string(si) +
                " op='" + slot.ident.opName + "'"
                " aSrc=" + std::to_string(aSrc) + " bSrc=" + std::to_string(bSrc) + " cSlot=" + std::to_string(cSlot) +
                " aShape=[";
            for (size_t d = 0; d < aShape.size(); d++) { if (d) msg += ","; msg += std::to_string(aShape[d]); }
            msg += "] bShape=[";
            for (size_t d = 0; d < bShape.size(); d++) { if (d) msg += ","; msg += std::to_string(bShape[d]); }
            msg += "] M=" + std::to_string(M) + " N=" + std::to_string(N) + " K=" + std::to_string(K) +
                " aPtr=" + (aPtr ? "OK" : "NULL") + " bPtr=" + (bPtr ? "OK" : "NULL") + " cPtr=" + (cPtr ? "OK" : "NULL") +
                " — invalid dimensions or missing args. Cannot compile.";
            THROW_EXCEPTION(msg.c_str());
          }
        }

        // ── Matmul epilogue: emit absorbed elementwise ops ──
        // These ops (bias add, activation, cast) operate on the matmul output
        // which is already in the SSA value map from the store/load above.
        // Uses the same emitter functions as the main elementwise section.
        if (sec.matmulEpilogueCount > 0 && sec.matmulEpilogueStartSlot >= 0) {
          DSP_DIAG(COMPILE, "buildSectionedModule: emitting %d matmul epilogue ops [%d-%d]",
                    sec.matmulEpilogueCount, sec.matmulEpilogueStartSlot, sec.matmulEpilogueEndSlot);

          // Create 1D offsets and mask for epilogue loads/stores: the per-element
          // matmul gives program pid the same block of linearized output elements.
          auto epiI32Type = builder.getI32Type();
          auto epiI1Type = builder.getI1Type();
          auto epiI32BsType = mlir::RankedTensorType::get({blockSize}, epiI32Type);
          auto epiI1BsType = mlir::RankedTensorType::get({blockSize}, epiI1Type);
          auto epiPidScalar = builder.create<mlir::triton::GetProgramIdOp>(
              loc, epiI32Type, mlir::triton::ProgramIDDim::X);
          auto epiBlockSizeConst = builder.create<mlir::arith::ConstantIntOp>(loc, blockSize, 32);
          auto epiBlockOffset = builder.create<mlir::arith::MulIOp>(loc, epiPidScalar, epiBlockSizeConst);
          auto epiRange = builder.create<mlir::triton::MakeRangeOp>(loc, epiI32BsType, 0, blockSize);
          auto epiBlockOffsetSplat = builder.create<mlir::triton::SplatOp>(loc, epiI32BsType, epiBlockOffset);
          auto epiOffsets = builder.create<mlir::arith::AddIOp>(loc, epiBlockOffsetSplat, epiRange);

          // The epilogue's lanes are the matmul output's row-major elements, the
          // lanes the matmul stored and reloaded above.
          const LongType epiNElements = matmulLaneSlot >= 0 ? resolveLength(matmulLaneSlot) : -1;
          const auto epiLaneShape = matmulLaneSlot >= 0 ? resolveShape(matmulLaneSlot) : std::vector<LongType>{};
          if (epiNElements <= 0 || epiNElements > static_cast<LongType>(std::numeric_limits<int>::max())) {
            DSP_DIAG_SLOT(FALLBACK, sec.matmulEpilogueStartSlot,
                          "buildSectionedModule: matmul epilogue [%d-%d] has no resolved matmul output "
                          "to run over. Failing module build.",
                          sec.matmulEpilogueStartSlot, sec.matmulEpilogueEndSlot);
            result.valid = false;
            return result;
          }
          auto rejectEpilogueOperand = [&](int si, int src, const char* why) {
            DSP_DIAG_SLOT(FALLBACK, si,
                          "buildSectionedModule: matmul epilogue op '%s' at slot %d: operand %d %s. "
                          "Failing module build.",
                          slots[si].ident.opName.c_str(), si, src, why);
            result.valid = false;
          };
          auto epiNElemConst = builder.create<mlir::arith::ConstantIntOp>(loc, static_cast<int>(epiNElements), 32);
          auto epiNElemSplat = builder.create<mlir::triton::SplatOp>(loc, epiI32BsType, epiNElemConst);
          auto epiMask = builder.create<mlir::arith::CmpIOp>(
              loc, mlir::arith::CmpIPredicate::slt, epiOffsets, epiNElemSplat);

          for (int si = sec.matmulEpilogueStartSlot; si <= sec.matmulEpilogueEndSlot; si++) {
            auto& epiSlot = slots[si];
            auto epiCat = getOpCategory(epiSlot.ident.opName);
            auto epiIt = opTable.find(epiSlot.ident.opName);
            if (epiIt == opTable.end()) {
              DSP_DIAG_SLOT(FALLBACK, si,
                            "buildSectionedModule: matmul epilogue op '%s' at slot %d has no Triton op-table "
                            "row. Failing module build so the segment runs natively.",
                            epiSlot.ident.opName.c_str(), si);
              result.valid = false;
              return result;
            }
            const auto& epiMapping = epiIt->second;

            // Ensure all inputs are in SSA value map (load from global memory if needed).
            // clipbyvalue bound inputs are element-0 scalars read by emitClipByValueSlot;
            // loading them per lane over the epilogue mask would read past a short bound.
            const bool epiClipScalarBounds =
                isDeclarableClipByValueSlot(epiSlot) && epiSlot.wiring.numInputs >= 3;
            // broadcast_to's shape tensor is metadata, not lane data.
            const bool epiShapeOperand = epiSlot.ident.opName == "broadcast_to" && epiSlot.wiring.numInputs == 2;
            for (int inp = 0; inp < epiSlot.wiring.numInputs; inp++) {
              if (epiClipScalarBounds && inp >= 1) continue;
              if (epiShapeOperand && inp == 1) continue;
              int srcIdx = epiSlot.wiring.inputSourceIndices[inp];
              if (ssaValues.count(srcIdx)) {
                // A value computed in this section holds one lane per element of its own output.
                if (resolveLength(srcIdx) != epiNElements) {
                  rejectEpilogueOperand(si, srcIdx, "is a section value that does not span the matmul output");
                  return result;
                }
                continue;
              }
              auto argIt = slotToArgIdx.find(srcIdx);
              if (argIt == slotToArgIdx.end()) continue;
              auto bufferArg = getBufferArg(argIt->second);
              if (!bufferArg) continue;
              mlir::Value address = epilogueOffsets(srcIdx, epiOffsets, epiLaneShape, false);
              if (!address) {
                rejectEpilogueOperand(si, srcIdx, "does not broadcast to the matmul output");
                return result;
              }
              auto ptrType = mlir::cast<mlir::triton::PointerType>(bufferArg.getType());
              auto ptrTensorType = mlir::RankedTensorType::get({blockSize}, ptrType);
              auto splatPtr = builder.create<mlir::triton::SplatOp>(loc, ptrTensorType, bufferArg);
              auto ptrs = builder.create<mlir::triton::AddPtrOp>(loc, ptrTensorType, splatPtr, address);
              ssaValues[srcIdx] = builder.create<mlir::triton::LoadOp>(loc,
                  ptrs.getResult(), epiMask.getResult(), mlir::Value(),
                  mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);
            }

            mlir::Value epiResult;
            if (epiCat == TritonOpCategory::BINARY_ELEMENTWISE && epiSlot.wiring.numInputs >= 2) {
              auto lhsIt = ssaValues.find(epiSlot.wiring.inputSourceIndices[0]);
              auto rhsIt = ssaValues.find(epiSlot.wiring.inputSourceIndices[1]);
              if (lhsIt != ssaValues.end() && rhsIt != ssaValues.end()) {
                epiResult = emitBinaryElementwise(builder, loc, epiMapping, epiSlot, lhsIt->second, rhsIt->second,
                                                     resolveDtype(epiSlot.wiring.inputSourceIndices[0]));
              }
            } else if (epiCat == TritonOpCategory::UNARY_ELEMENTWISE && epiSlot.wiring.numInputs >= 1) {
              auto inputIt = ssaValues.find(epiSlot.wiring.inputSourceIndices[0]);
              if (inputIt != ssaValues.end() && isClipByValueSlot(epiSlot)) {
                std::string reason;
                epiResult = emitSectionClipByValue(si, inputIt->second, reason);
                if (!epiResult) {
                  DSP_DIAG_SLOT(FALLBACK, si,
                                "buildSectionedModule: matmul epilogue clip_by_value at slot %d cannot be "
                                "lowered with native semantics (%s). Failing module build.",
                                si, reason.c_str());
                  result.valid = false;
                  return result;
                }
              } else if (inputIt != ssaValues.end()) {
                epiResult = emitUnaryElementwise(builder, loc, epiMapping, epiSlot, inputIt->second, blockSize);
              }
            } else if (epiCat == TritonOpCategory::COMPARISON && epiSlot.wiring.numInputs >= 1) {
              auto lhsIt = ssaValues.find(epiSlot.wiring.inputSourceIndices[0]);
              if (lhsIt != ssaValues.end()) {
                if (epiSlot.wiring.numInputs >= 2) {
                  auto rhsIt = ssaValues.find(epiSlot.wiring.inputSourceIndices[1]);
                  if (rhsIt != ssaValues.end()) {
                    epiResult = emitComparisonOp(builder, loc, epiSlot.ident.opName, lhsIt->second, rhsIt->second, blockSize);
                  }
                } else if (epiSlot.args.numTArgs > 0 && epiSlot.args.tArgs) {
                  auto lhsTensorType = mlir::cast<mlir::RankedTensorType>(lhsIt->second.getType());
                  auto lhsElemType = lhsTensorType.getElementType();
                  double scalarVal = epiSlot.args.tArgs[0];
                  mlir::Value rhsSplat;
                  if (mlir::isa<mlir::FloatType>(lhsElemType)) {
                    rhsSplat = splatConstantF32(builder, loc, lhsTensorType, static_cast<float>(scalarVal));
                  } else {
                    rhsSplat = splatConstantI32(builder, loc, lhsTensorType, static_cast<int>(scalarVal));
                  }
                  epiResult = emitComparisonOp(builder, loc, epiSlot.ident.opName, lhsIt->second, rhsSplat, blockSize);
                }
              }
            } else if (epiCat == TritonOpCategory::IDENTITY && epiSlot.wiring.numInputs >= 1) {
              // Same forwarded operand as the pointwise IDENTITY lowering.
              const int identIdx = epiSlot.ident.opName == "broadcast_to"
                                       ? 0 : (epiSlot.wiring.numInputs >= 2 ? 1 : 0);
              auto inputIt = ssaValues.find(epiSlot.wiring.inputSourceIndices[identIdx]);
              if (inputIt != ssaValues.end()) epiResult = inputIt->second;
            } else if (epiCat == TritonOpCategory::CAST && epiSlot.wiring.numInputs >= 1) {
              // Same conversion as the pointwise CAST lowering (emitDtypeCast).
              auto inputIt = ssaValues.find(epiSlot.wiring.inputSourceIndices[0]);
              if (inputIt != ssaValues.end()) {
                if (epiSlot.isIdentityOp()) {
                  epiResult = inputIt->second;
                } else {
                  DataType targetDtype = FLOAT32;
                  if (epiSlot.args.numDArgs > 0 && epiSlot.args.dArgs) {
                    targetDtype = epiSlot.args.dArgs[0];
                  } else if (epiSlot.args.numIArgs > 0 && epiSlot.args.iArgs) {
                    targetDtype = static_cast<DataType>(epiSlot.args.iArgs[0]);
                  } else if (epiSlot.wiring.numOutputs > 0) {
                    targetDtype = resolveDtype(epiSlot.wiring.outputSlotIndices[0]);
                  }
                  epiResult = emitDtypeCast(builder, loc, inputIt->second, getMLIRType(builder, targetDtype),
                                            resolveDtype(epiSlot.wiring.inputSourceIndices[0]), targetDtype);
                }
              }
            }

            if (!epiResult) {
              DSP_DIAG_SLOT(FALLBACK, si,
                            "buildSectionedModule: matmul epilogue op '%s' at slot %d produced no value "
                            "(missing operand or no lowering for its category). Failing module build.",
                            epiSlot.ident.opName.c_str(), si);
              result.valid = false;
              return result;
            }
            for (int o = 0; o < epiSlot.wiring.numOutputs; o++) {
              if (resolveLength(epiSlot.wiring.outputSlotIndices[o]) != epiNElements) {
                rejectEpilogueOperand(si, epiSlot.wiring.outputSlotIndices[o],
                                      "is an output that does not span the matmul output");
                return result;
              }
            }
            {
              for (int o = 0; o < epiSlot.wiring.numOutputs; o++) {
                ssaValues[epiSlot.wiring.outputSlotIndices[o]] =
                        roundSectionOutput(epiResult, epiSlot.wiring.outputSlotIndices[o]);
              }
              // Store epilogue result to output buffer
              auto outSlotIdx = epiSlot.wiring.outputSlotIndices[0];
              auto outArgIt = slotToArgIdx.find(outSlotIdx);
              if (outArgIt != slotToArgIdx.end()) {
                mlir::Value outAddress = epilogueOffsets(outSlotIdx, epiOffsets, epiLaneShape, true);
                if (!outAddress) {
                  rejectEpilogueOperand(si, outSlotIdx, "is an output laid out unlike the matmul output");
                  return result;
                }
                auto outFuncArg = getBufferArg(outArgIt->second);
                auto outPtrType = mlir::cast<mlir::triton::PointerType>(outFuncArg.getType());
                auto outElemType = outPtrType.getPointeeType();
                auto outPtrTensorType = mlir::RankedTensorType::get({blockSize}, outPtrType);
                auto splatOutPtr = builder.create<mlir::triton::SplatOp>(loc, outPtrTensorType, outFuncArg);
                auto outPtrs = builder.create<mlir::triton::AddPtrOp>(loc, outPtrTensorType, splatOutPtr, outAddress);
                mlir::Value storeVal = castTo(builder, loc, epiResult, outElemType);
                builder.create<mlir::triton::StoreOp>(loc, outPtrs, storeVal, epiMask,
                    mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL);
                customStoredOutputs.insert(outSlotIdx);
              }
              DSP_DIAG(COMPILE, "  matmul epilogue op '%s' at slot %d emitted successfully",
                        epiSlot.ident.opName.c_str(), si);
            }
          }
        }
        break;
      }

      case KernelSectionType::FUSED_ATTENTION: {
        // ── Attention section: one forward attention op that the fused or GGUF
        // emitter reproduces exactly (describeAttention). Anything else fails the
        // range, so the op runs natively.
        bool loggedAttnTileAdjust = false;
        for (int si = sec.startSlot; si <= sec.endSlot; si++) {
          auto& slot = slots[si];
          if (getOpCategory(slot.ident.opName) != TritonOpCategory::FUSED_ATTENTION) {
            std::string msg = "TritonIRBuilder::buildSectionedModule: attention section [" +
                std::to_string(sec.startSlot) + "-" + std::to_string(sec.endSlot) +
                "] holds non-attention op '" + slot.ident.opName + "' at slot " + std::to_string(si);
            THROW_EXCEPTION(msg.c_str());
          }
          const AttentionContract& attn = describeAttention(si);

          if (DSP_DIAG_ENABLED(COMPILE)) {
            auto fmtShape = [](const std::vector<LongType>& s) -> std::string {
              std::string r;
              for (size_t i = 0; i < s.size(); i++) {
                if (i) r += ",";
                r += std::to_string(s[i]);
              }
              return r.empty() ? "empty" : r;
            };
            DSP_DIAG(COMPILE, "ATTN slot=%d op='%s' batch=%d heads=%d/%d seqQ=%d seqK=%d headDim=%d "
                     "scale=%.6g causal=%d qBSHD=%d kBSHD=%d dualBuffer=%d pastSeq=%d gguf=%d "
                     "cacheMaxSeq=%d bias=%d biasShape=[%s] numInputs=%d numOutputs=%d",
                     si, slot.ident.opName.c_str(), attn.batch, attn.qHeads, attn.kvHeads,
                     attn.seqQ, attn.seqK, attn.headDim, attn.scale, attn.causal ? 1 : 0,
                     attn.qIsBSHD ? 1 : 0, attn.kIsBSHD ? 1 : 0, attn.dualBuffer ? 1 : 0,
                     attn.pastSeq, attn.gguf ? 1 : 0, attn.cacheMaxSeq, attn.hasBias ? 1 : 0,
                     fmtShape(attn.biasShape).c_str(), slot.wiring.numInputs, slot.wiring.numOutputs);
            for (int inp = 0; inp < slot.wiring.numInputs; inp++) {
              const int srcIdx = slot.wiring.inputSourceIndices[inp];
              // srcIdx is an output-slot index, not an op index: find the producing op.
              std::string producer = srcIdx < 0 ? "EXT" : "?";
              for (int p = 0; srcIdx >= 0 && producer == "?" && p < totalSlots; p++) {
                for (int o = 0; o < slots[p].wiring.numOutputs; o++) {
                  if (slots[p].wiring.outputSlotIndices[o] == srcIdx) {
                    producer = slots[p].ident.opName;
                    break;
                  }
                }
              }
              std::string cached = "none";
              auto cit = cachedShapeInfoMap.find(srcIdx);
              if (cit != cachedShapeInfoMap.end() && cit->second) {
                const LongType* dims = shape::shapeOf(cit->second);
                cached = fmtShape(std::vector<LongType>(dims, dims + shape::rank(cit->second)));
              }
              DSP_DIAG(COMPILE, "ATTN slot=%d   input[%d] src=%d producer='%s' shape=[%s] len=%lld "
                       "dtype=%s cached=[%s]",
                       si, inp, srcIdx, producer.c_str(), fmtShape(resolveShape(srcIdx)).c_str(),
                       static_cast<long long>(resolveLength(srcIdx)),
                       DataTypeUtils::asString(resolveDtype(srcIdx)).c_str(), cached.c_str());
            }
            for (int outp = 0; outp < slot.wiring.numOutputs; outp++) {
              const int outIdx = slot.wiring.outputSlotIndices[outp];
              DSP_DIAG(COMPILE, "ATTN slot=%d   output[%d] slot=%d shape=[%s]",
                       si, outp, outIdx, fmtShape(resolveShape(outIdx)).c_str());
            }
            std::string argStr;
            for (int a = 0; a < slot.args.numIArgs && a < 16; a++) {
              argStr += (a ? "," : "") + std::to_string(slot.args.iArgs[a]);
            }
            argStr += "] tArgs=[";
            for (int a = 0; a < slot.args.numTArgs && a < 8; a++) {
              char tBuf[32];
              snprintf(tBuf, sizeof(tBuf), "%s%.6g", a ? "," : "", slot.args.tArgs[a]);
              argStr += tBuf;
            }
            argStr += "] bArgs=[";
            for (int a = 0; a < slot.args.numBArgs; a++) {
              argStr += std::string(a ? "," : "") + (slot.args.bArgs[a] ? "1" : "0");
            }
            DSP_DIAG(COMPILE, "ATTN slot=%d   iArgs=[%s]", si, argStr.c_str());
          }

          if (!attn.supported()) {
            DSP_DIAG(COMPILE, "ATTN slot=%d op='%s' runs natively: %s",
                     si, slot.ident.opName.c_str(), attn.reason.c_str());
            result.valid = false;
            return result;
          }

          // deriveAttentionGrid sized the launch with these same arguments.
          auto attnTile = chooseFusedAttentionTileConfig(attn.batch, attn.qHeads, attn.seqQ, attn.seqK,
                                                         attn.headDim, attentionSharedMemLimitBytes);
          if (!attnTile.fitsSharedMem) {
            std::string msg = "TritonIRBuilder::buildSectionedModule: attention at slot " +
                              std::to_string(si) + " cannot fit shared memory (headDim=" +
                              std::to_string(attn.headDim) + ", BM=" + std::to_string(attnTile.blockM) +
                              ", BN=" + std::to_string(attnTile.blockN) + ", estimated=" +
                              std::to_string(attnTile.estimatedSharedMemBytes) + ", limit=" +
                              std::to_string(attnTile.sharedMemLimitBytes) + ")";
            THROW_EXCEPTION(msg.c_str());
          }
          emittedAttentionSmemBytes = std::max(emittedAttentionSmemBytes, attnTile.estimatedSharedMemBytes);
          if (attnTile.adjustedForSharedMem && !loggedAttnTileAdjust) {
            DSP_DIAG(COMPILE, "TritonIRBuilder::buildSectionedModule: adjusted attention tiles for section [%d-%d] "
                      "to BM=%d BN=%d (headDim=%d, seqQ=%d, seqK=%d, estimatedSmem=%d, limit=%d) "
                      "(numQHeads=%d, numKvHeads=%d, dualBuffer=%d, gguf=%d)",
                      sec.startSlot, sec.endSlot, attnTile.blockM, attnTile.blockN, attn.headDim,
                      attn.seqQ, attn.seqK, attnTile.estimatedSharedMemBytes, attnTile.sharedMemLimitBytes,
                      attn.qHeads, attn.kvHeads, attn.dualBuffer ? 1 : 0, attn.gguf ? 1 : 0);
            loggedAttnTileAdjust = true;
          }
          const auto attnPids = attentionProgramIds(sec, si, attn.batch, attn.qHeads, attn.seqQ,
                                                    attnTile.blockM);

          // Fused: K/V are the full key range, or in dual-buffer mode the ONNX past
          // (keys [0, pastSeq)) with the current K/V as the second buffer.
          // GGUF: current K/V window plus the KV cache it writes in place.
          auto qPtr = getSlotArgPtr(attn.qSrc);
          auto outPtr = getSlotArgPtr(attn.outSlot);
          mlir::Value kPtr, vPtr, curKPtr, curVPtr, kCachePtr, vCachePtr, cachePosPtr, biasPtr;
          if (attn.dualBuffer) {
            kPtr = getSlotArgPtr(attn.pastKSrc);
            vPtr = getSlotArgPtr(attn.pastVSrc);
          } else if (!attn.gguf) {
            kPtr = getSlotArgPtr(attn.kSrc);
            vPtr = getSlotArgPtr(attn.vSrc);
          }
          if (attn.dualBuffer || attn.gguf) {
            curKPtr = getSlotArgPtr(attn.kSrc);
            curVPtr = getSlotArgPtr(attn.vSrc);
          }
          if (attn.gguf) {
            kCachePtr = getSlotArgPtr(attn.keyCacheSrc);
            vCachePtr = getSlotArgPtr(attn.valueCacheSrc);
            cachePosPtr = getSlotArgPtr(attn.cachePosSrc);
          }
          if (attn.hasBias) biasPtr = getSlotArgPtr(attn.biasSrc);

          const bool bound = qPtr && outPtr && (!attn.hasBias || biasPtr) &&
              (attn.gguf ? (curKPtr && curVPtr && kCachePtr && vCachePtr && cachePosPtr)
                         : (kPtr && vPtr && (!attn.dualBuffer || (curKPtr && curVPtr))));
          if (!bound) {
            auto ok = [](const mlir::Value& v) { return v ? "OK" : "NULL"; };
            std::string msg = "TritonIRBuilder::buildSectionedModule: attention at slot " + std::to_string(si) +
                " — missing args. qSrc=" + std::to_string(attn.qSrc) + "(" + ok(qPtr) + ")" +
                " kSrc=" + std::to_string(attn.kSrc) + " vSrc=" + std::to_string(attn.vSrc) +
                " outSlot=" + std::to_string(attn.outSlot) + "(" + ok(outPtr) + ")" +
                " k=" + ok(kPtr) + " v=" + ok(vPtr) + " curK=" + ok(curKPtr) + " curV=" + ok(curVPtr) +
                " kCache=" + ok(kCachePtr) + " vCache=" + ok(vCachePtr) + " cachePos=" + ok(cachePosPtr) +
                " bias=" + (attn.hasBias ? ok(biasPtr) : "none") +
                " dualBuffer=" + std::to_string(attn.dualBuffer) + " gguf=" + std::to_string(attn.gguf) +
                " numArgs=" + std::to_string(result.args.size()) + ". Cannot compile.";
            THROW_EXCEPTION(msg.c_str());
          }

          if (attn.gguf) {
            emitGgufDecodeAttentionKernel(builder, loc, qPtr, curKPtr, curVPtr, kCachePtr, vCachePtr,
                                          cachePosPtr, outPtr, attn.batch, attn.qHeads, attn.kvHeads,
                                          attn.seqQ, attn.cacheMaxSeq, attn.headDim, attn.scale,
                                          attnTile.blockM, attnTile.blockN, biasPtr, attn.biasShape,
                                          attnPids.first, attnPids.second);
          } else {
            emitFusedAttentionKernel(builder, loc, qPtr, kPtr, vPtr, outPtr, attn.batch, attn.qHeads,
                                     attn.kvHeads, attn.seqQ, attn.seqK, attn.headDim, attn.scale,
                                     attnTile.blockM, attnTile.blockN, attn.qIsBSHD, attn.kIsBSHD,
                                     attn.causal, biasPtr, attn.biasShape, curKPtr, curVPtr,
                                     attn.pastSeq, attn.dualBuffer ? attn.curSeq : 0,
                                     attnPids.first, attnPids.second);
          }
        }
        break;
      }

      case KernelSectionType::GATHER:
      case KernelSectionType::GATHER_ND: {
        // generic/transforms/gather{,Nd}.cpp. The kernel reads indices from a
        // buffer and bakes the axis in, so the iArg-indices and tensor-axis forms
        // stay native, as does gather_nd index checking (an op failure a kernel
        // cannot report). Native writes nothing when the output or indices are empty.
        const bool gatherNd = (sec.type == KernelSectionType::GATHER_ND);
        for (int si = sec.startSlot; si <= sec.endSlot; si++) {
          auto& slot = slots[si];
          if (tritonOpKey(slot) != (gatherNd ? "gather_nd" : "gather"))
            rejectSlot(si, gatherNd ? "is not a gather_nd" : "is not a gather");
          if (slot.wiring.numInputs != 2 || slot.wiring.numOutputs != 1)
            rejectSlot(si, "needs exactly a data and an indices input and one output");
          if (gatherNd && slot.args.numBArgs > 0 && slot.args.bArgs && slot.args.bArgs[0])
            rejectSlot(si, "requests index checking");
          const int dataSrc = slot.wiring.inputSourceIndices[0];
          const int idxSrc = slot.wiring.inputSourceIndices[1];
          const int outSlot = slot.wiring.outputSlotIndices[0];
          if (isUnsignedIndexType(resolveDtype(idxSrc))) rejectSlot(si, "has unsigned indices");
          const int nElements = sectionElements(si, outSlot);
          if (nElements == 0 || sectionElements(si, idxSrc) == 0) continue;
          if (sectionElements(si, dataSrc) == 0) rejectSlot(si, "gathers from an empty input");
          const int axis = (slot.args.numIArgs > 0 && slot.args.iArgs) ? static_cast<int>(slot.args.iArgs[0]) : 0;
          emitGatherSection(builder, loc, pid, blockSize, boundSlotArg(si, dataSrc), boundSlotArg(si, idxSrc),
                            boundSlotArg(si, outSlot), axis, resolveShape(dataSrc), resolveStrides(dataSrc),
                            resolveShape(idxSrc), resolveStrides(idxSrc), resolveShape(outSlot),
                            resolveStrides(outSlot), nElements, gatherNd);
        }
        break;
      }

      case KernelSectionType::CONCAT: {
        // generic/transforms/concat.cpp: the axis is INT_ARG(0), or the last
        // input when B_ARG(0) is set, a value the kernel would freeze. Native
        // drops empty inputs and concatenates a rank-0 input as a length-1
        // vector; the emitter does the same.
        for (int si = sec.startSlot; si <= sec.endSlot; si++) {
          auto& slot = slots[si];
          if (tritonOpKey(slot) != "concat") rejectSlot(si, "is not a concat");
          if (slot.args.numBArgs > 0 && slot.args.bArgs && slot.args.bArgs[0])
            rejectSlot(si, "takes its axis from a tensor input");
          if (slot.args.numIArgs < 1 || !slot.args.iArgs) rejectSlot(si, "has no axis iArg");
          if (slot.wiring.numInputs < 1 || slot.wiring.numOutputs != 1)
            rejectSlot(si, "needs at least one input and exactly one output");
          const int outSlot = slot.wiring.outputSlotIndices[0];
          const int nElements = sectionElements(si, outSlot);
          if (nElements == 0) continue;
          std::vector<mlir::Value> inPtrs;
          std::vector<std::vector<LongType>> inShapes, inStrides;
          for (int inp = 0; inp < slot.wiring.numInputs; inp++) {
            const int src = slot.wiring.inputSourceIndices[inp];
            if (sectionElements(si, src) == 0) {
              // Filtered out by the emitter; an empty operand need not have a kernel argument.
              inPtrs.push_back(mlir::Value());
              inShapes.push_back(std::vector<LongType>(1, 0));
              inStrides.push_back(std::vector<LongType>(1, 1));
              continue;
            }
            inPtrs.push_back(boundSlotArg(si, src));
            inShapes.push_back(resolveShape(src));
            inStrides.push_back(resolveStrides(src));
          }
          emitConcatSection(builder, loc, pid, blockSize, inPtrs, boundSlotArg(si, outSlot),
                            static_cast<int>(slot.args.iArgs[0]), inShapes, inStrides,
                            resolveShape(outSlot), resolveStrides(outSlot), nElements);
        }
        break;
      }

      case KernelSectionType::SPLIT: {
        // generic/transforms/split.cpp: INT_ARG(0) chunks of equal extent along
        // INT_ARG(1) when there are exactly two iArgs, else along axis 0. A
        // second input carries the axis as a tensor, which stays native.
        for (int si = sec.startSlot; si <= sec.endSlot; si++) {
          auto& slot = slots[si];
          if (tritonOpKey(slot) != "split") rejectSlot(si, "is not a split");
          if (slot.wiring.numInputs != 1) rejectSlot(si, "takes its axis from a tensor input");
          if (slot.args.numIArgs < 1 || !slot.args.iArgs) rejectSlot(si, "has no split-count iArg");
          const LongType numSplits = slot.args.iArgs[0];
          if (numSplits < 1 || numSplits != slot.wiring.numOutputs)
            rejectSlot(si, "splits into " + std::to_string(numSplits) + " chunks for " +
                               std::to_string(slot.wiring.numOutputs) + " outputs");
          const int dataSrc = slot.wiring.inputSourceIndices[0];
          const int nElements = sectionElements(si, dataSrc);
          if (nElements == 0) continue;
          std::vector<mlir::Value> outPtrs;
          std::vector<std::vector<LongType>> outShapes, outStrides;
          for (int o = 0; o < slot.wiring.numOutputs; o++) {
            const int oSlot = slot.wiring.outputSlotIndices[o];
            outPtrs.push_back(boundSlotArg(si, oSlot));
            outShapes.push_back(resolveShape(oSlot));
            outStrides.push_back(resolveStrides(oSlot));
          }
          const int axis = slot.args.numIArgs == 2 ? static_cast<int>(slot.args.iArgs[1]) : 0;
          emitSplitSection(builder, loc, pid, blockSize, boundSlotArg(si, dataSrc), outPtrs, axis,
                           static_cast<int>(numSplits), resolveShape(dataSrc), resolveStrides(dataSrc),
                           outShapes, outStrides, nElements);
        }
        break;
      }

      case KernelSectionType::SPLIT_V: {
        // generic/transforms/split_v.cpp: input 1 holds the chunk sizes and the
        // axis is INT_ARG(0), else input 2, else 0. The chunk extents are taken
        // from the output shapes, which the shape function derived from the
        // sizes, so the kernel bakes the geometry of this execution; a tensor
        // axis stays native.
        for (int si = sec.startSlot; si <= sec.endSlot; si++) {
          auto& slot = slots[si];
          if (tritonOpKey(slot) != "split_v") rejectSlot(si, "is not a split_v");
          if (slot.wiring.numInputs < 2) rejectSlot(si, "has no sizes input");
          const bool axisFromArgs = slot.args.numIArgs > 0 && slot.args.iArgs;
          if (!axisFromArgs && slot.wiring.numInputs > 2) rejectSlot(si, "takes its axis from a tensor input");
          if (slot.wiring.numOutputs < 1) rejectSlot(si, "has no outputs");
          const int dataSrc = slot.wiring.inputSourceIndices[0];
          const int sizesSrc = slot.wiring.inputSourceIndices[1];
          if (resolveLength(sizesSrc) != slot.wiring.numOutputs)
            rejectSlot(si, "has " + std::to_string(resolveLength(sizesSrc)) + " chunk sizes for " +
                               std::to_string(slot.wiring.numOutputs) + " outputs");
          if (sectionElements(si, dataSrc) == 0) continue;
          const auto inShape = resolveShape(dataSrc);
          const auto inStrides = resolveStrides(dataSrc);
          const int rank = static_cast<int>(inShape.size());
          int axis = axisFromArgs ? static_cast<int>(slot.args.iArgs[0]) : 0;
          if (axis < 0) axis += rank;
          if (axis < 0 || axis >= rank) rejectSlot(si, "has an axis outside input rank " + std::to_string(rank));
          LongType covered = 0;
          for (int o = 0; o < slot.wiring.numOutputs; o++) {
            const auto outShape = resolveShape(slot.wiring.outputSlotIndices[o]);
            if (static_cast<int>(outShape.size()) != rank) rejectSlot(si, "has an output of another rank");
            for (int d = 0; d < rank; d++) {
              if (d != axis && outShape[d] != inShape[d])
                rejectSlot(si, "has an output that differs from its input off the split axis");
            }
            covered += outShape[axis];
          }
          if (covered != inShape[axis]) rejectSlot(si, "has chunks that do not cover the split axis");
          int pos = 0;
          for (int o = 0; o < slot.wiring.numOutputs; o++) {
            const int oSlot = slot.wiring.outputSlotIndices[o];
            const auto outShape = resolveShape(oSlot);
            const int chunk = static_cast<int>(outShape[axis]);
            const int chunkElements = sectionElements(si, oSlot);
            if (chunkElements > 0) {
              std::vector<int> begins(rank, 0), strides(rank, 1);
              std::vector<int> ends(inShape.begin(), inShape.end());
              begins[axis] = pos;
              ends[axis] = pos + chunk;
              emitSliceSection(builder, loc, pid, blockSize, boundSlotArg(si, dataSrc), boundSlotArg(si, oSlot),
                               begins, ends, strides, inShape, inStrides, outShape, resolveStrides(oSlot),
                               chunkElements);
            }
            pos += chunk;
          }
        }
        break;
      }

      case KernelSectionType::TILE: {
        // generic/transforms/tile.cpp: output[d] = input[d] * reps[d] at equal
        // rank. The repeats are recovered from the shapes, which the shape
        // function derived from the reps argument or tensor.
        for (int si = sec.startSlot; si <= sec.endSlot; si++) {
          auto& slot = slots[si];
          if (tritonOpKey(slot) != "tile") rejectSlot(si, "is not a tile");
          if (slot.wiring.numInputs < 1 || slot.wiring.numOutputs != 1)
            rejectSlot(si, "needs an input and exactly one output");
          const int dataSrc = slot.wiring.inputSourceIndices[0];
          const int outSlot = slot.wiring.outputSlotIndices[0];
          const int nElements = sectionElements(si, outSlot);
          if (nElements == 0) continue;
          const auto inShape = resolveShape(dataSrc);
          const auto outShape = resolveShape(outSlot);
          if (inShape.size() != outShape.size()) rejectSlot(si, "changes rank");
          std::vector<int> repeats(inShape.size());
          for (size_t d = 0; d < inShape.size(); d++) {
            if (inShape[d] < 1 || outShape[d] % inShape[d] != 0)
              rejectSlot(si, "has an output extent that is not a multiple of the input extent on axis " +
                                 std::to_string(d));
            repeats[d] = static_cast<int>(outShape[d] / inShape[d]);
          }
          emitTileSection(builder, loc, pid, blockSize, boundSlotArg(si, dataSrc), boundSlotArg(si, outSlot),
                          inShape, resolveStrides(dataSrc), repeats, outShape, resolveStrides(outSlot), nElements);
        }
        break;
      }

      case KernelSectionType::STRIDED_SLICE: {
        // resolveStridedSliceParams admits the static slice and strided_slice
        // forms and rejects, with the reason, every form the rank-preserving
        // slice kernel cannot bake.
        for (int si = sec.startSlot; si <= sec.endSlot; si++) {
          auto& slot = slots[si];
          const std::string op = tritonOpKey(slot);
          if (op != "slice" && op != "strided_slice") rejectSlot(si, "is not a slice");
          if (slot.wiring.numInputs < 1 || slot.wiring.numOutputs != 1)
            rejectSlot(si, "needs an input and exactly one output");
          const int dataSrc = slot.wiring.inputSourceIndices[0];
          const int outSlot = slot.wiring.outputSlotIndices[0];
          const auto inShape = resolveShape(dataSrc);
          std::vector<int> begins, ends, strides;
          std::string why;
          if (!resolveStridedSliceParams(slot, inShape, begins, ends, strides, why)) rejectSlot(si, why);
          const int nElements = sectionElements(si, outSlot);
          if (nElements == 0) continue;
          emitSliceSection(builder, loc, pid, blockSize, boundSlotArg(si, dataSrc), boundSlotArg(si, outSlot),
                           begins, ends, strides, inShape, resolveStrides(dataSrc), resolveShape(outSlot),
                           resolveStrides(outSlot), nElements);
        }
        break;
      }

      case KernelSectionType::SCATTER_ND:
      case KernelSectionType::SCATTER_ND_UPDATE: {
        // generic/transforms/scatter_nd{,_update}.cpp. scatterNdOperandsForSlot
        // gives the operand positions and keeps index validation native.
        for (int si = sec.startSlot; si <= sec.endSlot; si++) {
          auto& slot = slots[si];
          ScatterNdOperands operands;
          if (!scatterNdOperandsForSlot(slot, operands) ||
              operands.accumulate != (sec.type == KernelSectionType::SCATTER_ND))
            rejectSlot(si, "is not a scatter the section emitter supports");
          if (slot.wiring.numOutputs != 1) rejectSlot(si, "needs exactly one output");
          const int idxSrc = slot.wiring.inputSourceIndices[operands.indicesInput];
          const int updSrc = slot.wiring.inputSourceIndices[operands.updatesInput];
          const int outSlot = slot.wiring.outputSlotIndices[0];
          if (isUnsignedIndexType(resolveDtype(idxSrc))) rejectSlot(si, "has unsigned indices");
          const int nElements = sectionElements(si, outSlot);
          if (nElements == 0) continue;
          mlir::Value dataPtr;
          std::vector<LongType> dataShape, dataStrides;
          if (operands.dataInput >= 0) {
            const int dataSrc = slot.wiring.inputSourceIndices[operands.dataInput];
            dataPtr = boundSlotArg(si, dataSrc);
            dataShape = resolveShape(dataSrc);
            dataStrides = resolveStrides(dataSrc);
          }
          emitScatterNdSection(builder, loc, pid, blockSize, dataPtr, boundSlotArg(si, idxSrc),
                               boundSlotArg(si, updSrc), boundSlotArg(si, outSlot), dataShape, dataStrides,
                               resolveShape(idxSrc), resolveStrides(idxSrc), resolveShape(updSrc),
                               resolveStrides(updSrc), resolveShape(outSlot), resolveStrides(outSlot),
                               operands.accumulate, nElements);
        }
        break;
      }

      case KernelSectionType::SHAPE_MANIPULATION: {
        // Reached only through an includedTypes opt-in. permute/transpose move
        // elements by a static permutation; the ops shapeCopyIsRowMajor admits
        // copy logical element i to logical element i. Everything else stays native.
        for (int si = sec.startSlot; si <= sec.endSlot; si++) {
          auto& slot = slots[si];
          if (slot.wiring.numInputs < 1 || slot.wiring.numOutputs != 1)
            rejectSlot(si, "needs an input and exactly one output");
          const int inputSrc = slot.wiring.inputSourceIndices[0];
          const int outSlot = slot.wiring.outputSlotIndices[0];
          const auto inputShape = resolveShape(inputSrc);
          const std::string op = tritonOpKey(slot);
          std::vector<int> permutation;
          if (op == "permute" || op == "transpose") {
            if (!staticPermutationForSlot(slot, inputShape, permutation))
              rejectSlot(si, "has no static permutation");
          } else {
            std::string why;
            if (!shapeCopyIsRowMajor(slot, resolveArr(inputSrc), why)) rejectSlot(si, why);
          }
          const int nElements = sectionElements(si, outSlot);
          if (nElements == 0) continue;
          emitShapeManipulationSection(builder, loc, pid, blockSize, boundSlotArg(si, inputSrc),
                                       boundSlotArg(si, outSlot), op, inputShape, resolveStrides(inputSrc),
                                       resolveShape(outSlot), resolveStrides(outSlot), permutation, nElements);
        }
        break;
      }

      case KernelSectionType::CONVOLUTION: {
        // conv2d (generic/nn/convo/conv2d.cpp) and im2col, col2im, im2col_bp
        // (generic/nn/convo/{im2col,col2im}.cpp). Every other op filed under
        // convolution has no emitter and stays native.
        for (int si = sec.startSlot; si <= sec.endSlot; si++) {
          auto& slot = slots[si];
          const std::string op = tritonOpKey(slot);
          const bool isConv2d = op == "conv2d";
          const bool isIm2col = op == "im2col";
          const bool isCol2im = op == "col2im";
          const bool isIm2colBp = op == "im2col_bp";
          if (!isConv2d && !isIm2col && !isCol2im && !isIm2colBp)
            rejectSlot(si, "has no Triton convolution emitter");
          const int numInputs = slot.wiring.numInputs;
          const bool arityOk = isConv2d ? (numInputs == 2 || numInputs == 3) : (numInputs == (isIm2colBp ? 2 : 1));
          if (!arityOk || slot.wiring.numOutputs != 1)
            rejectSlot(si, "has " + std::to_string(numInputs) + " inputs and " +
                               std::to_string(slot.wiring.numOutputs) + " outputs");
          const int numIArgs = slot.args.iArgs ? slot.args.numIArgs : 0;
          if (numIArgs < 9) rejectSlot(si, "has " + std::to_string(numIArgs) + " iArgs, needs at least 9");
          auto iArg = [&](int i) -> int {
            const LongType v = slot.args.iArgs[i];
            if (v < static_cast<LongType>(std::numeric_limits<int>::min()) ||
                v > static_cast<LongType>(std::numeric_limits<int>::max()))
              rejectSlot(si, "has iArg " + std::to_string(i) + " outside the 32-bit range");
            return static_cast<int>(v);
          };
          // conv2d, im2col, im2col_bp: [kH, kW, sH, sW, pH, pW, dH, dW, mode, ...];
          // col2im: [sH, sW, pH, pW, imgH, imgW, dH, dW, mode]. im2col and
          // col2im execute with the explicit pads whatever the mode.
          const int geo = isCol2im ? 0 : 2;
          const int sH = iArg(geo), sW = iArg(geo + 1), pH = iArg(geo + 2), pW = iArg(geo + 3);
          const int dH = iArg(6), dW = iArg(7);
          if (sH < 1 || sW < 1 || dH < 1 || dW < 1) rejectSlot(si, "has a stride or dilation below 1");
          const int outSlot = slot.wiring.outputSlotIndices[0];
          const auto outShape = resolveShape(outSlot);
          const auto outStrides = resolveStrides(outSlot);
          const int nElements = sectionElements(si, outSlot);

          if (isConv2d) {
            // [.., paddingMode, dataFormat (0 = NCHW, the default), wFormat (default 0)]
            const int paddingMode = iArg(8);
            if (paddingMode < 0 || paddingMode > 2) rejectSlot(si, "has padding mode " + std::to_string(paddingMode));
            const bool nchw = numIArgs > 9 ? slot.args.iArgs[9] == 0 : true;
            const int wFormat = numIArgs > 10 ? iArg(10) : 0;
            if (wFormat < 0 || wFormat > 2) rejectSlot(si, "has weights format " + std::to_string(wFormat));
            if (nElements == 0) continue;
            const int inputSrc = slot.wiring.inputSourceIndices[0];
            const int weightsSrc = slot.wiring.inputSourceIndices[1];
            const auto inShape = resolveShape(inputSrc);
            const auto wShape = resolveShape(weightsSrc);
            if (inShape.size() != 4 || wShape.size() != 4 || outShape.size() != 4)
              rejectSlot(si, "needs a 4D input, weights and output");
            // Kernel axes of the weights per wFormat: [kH,kW,iC,oC], [oC,iC,kH,kW], [oC,kH,kW,iC].
            static constexpr int kKernelAxes[3][2] = {{0, 1}, {2, 3}, {1, 2}};
            const LongType kH = wShape[kKernelAxes[wFormat][0]];
            const LongType kW = wShape[kKernelAxes[wFormat][1]];
            if ((iArg(0) > 0 && iArg(0) != kH) || (iArg(1) > 0 && iArg(1) != kW))
              rejectSlot(si, "has kernel iArgs that differ from its weights");
            const int hAxis = nchw ? 2 : 1;
            const int wAxis = nchw ? 3 : 2;
            // ConvolutionUtils::calcOutDimConv, and the leading pad generic
            // conv2d_ applies: explicit for VALID, centred for SAME, (k-1)d for CAUSAL.
            auto convGeometry = [&](LongType in, LongType k, int s, int p, int d, LongType out) -> int {
              const LongType dilated = k + (k - 1) * (d - 1);
              const LongType length = paddingMode == 0 ? in + 2 * static_cast<LongType>(p) - dilated + 1 : in;
              const LongType num = length + s - 1;
              LongType expected = num / s;
              if (num < 0 && num % s != 0) expected--;
              if (expected != out)
                rejectSlot(si, "has an output extent " + std::to_string(out) + " where the geometry gives " +
                                   std::to_string(expected));
              if (paddingMode == 0) return p;
              if (paddingMode == 1) return static_cast<int>(std::max<LongType>(0, (out - 1) * s + dilated - in) / 2);
              return static_cast<int>((k - 1) * d);
            };
            const int padH = convGeometry(inShape[hAxis], kH, sH, pH, dH, outShape[hAxis]);
            const int padW = convGeometry(inShape[wAxis], kW, sW, pW, dW, outShape[wAxis]);
            mlir::Value biasPtr;
            std::vector<LongType> biasShape, biasStrides;
            if (numInputs == 3) {
              const int biasSrc = slot.wiring.inputSourceIndices[2];
              biasPtr = boundSlotArg(si, biasSrc);
              biasShape = resolveShape(biasSrc);
              biasStrides = resolveStrides(biasSrc);
            }
            emitConvolutionSection(builder, loc, pid, blockSize, boundSlotArg(si, inputSrc),
                                   boundSlotArg(si, weightsSrc), biasPtr, boundSlotArg(si, outSlot), inShape,
                                   resolveStrides(inputSrc), wShape, resolveStrides(weightsSrc), biasShape,
                                   biasStrides, outShape, outStrides, nchw, wFormat, sH, sW, padH, padW, dH, dW,
                                   nElements);
            continue;
          }

          if (isIm2col) {
            const double padValue = (slot.args.numTArgs > 0 && slot.args.tArgs) ? slot.args.tArgs[0] : 0.0;
            if (nElements == 0) continue;
            if (outShape.size() != 6 || iArg(0) != outShape[2] || iArg(1) != outShape[3])
              rejectSlot(si, "has kernel iArgs that differ from its 6D column output");
            const int inputSrc = slot.wiring.inputSourceIndices[0];
            emitIm2colSection(builder, loc, pid, blockSize, boundSlotArg(si, inputSrc), boundSlotArg(si, outSlot),
                              resolveShape(inputSrc), resolveStrides(inputSrc), outShape, outStrides, sH, sW, pH,
                              pW, dH, dW, padValue, nElements);
            continue;
          }

          if (nElements == 0) continue;
          int colSrc;
          if (isCol2im) {
            if (outShape.size() != 4 || iArg(4) != outShape[2] || iArg(5) != outShape[3])
              rejectSlot(si, "has image iArgs that differ from its 4D output");
            colSrc = slot.wiring.inputSourceIndices[0];
          } else {
            // im2col_bp: col2im of the column gradient (input 1) into the
            // spatial extents of the image (input 0).
            colSrc = slot.wiring.inputSourceIndices[1];
            const auto colShape = resolveShape(colSrc);
            const auto imageShape = resolveShape(slot.wiring.inputSourceIndices[0]);
            if (colShape.size() != 6 || iArg(0) != colShape[2] || iArg(1) != colShape[3])
              rejectSlot(si, "has kernel iArgs that differ from its 6D column gradient");
            if (imageShape.size() != 4 || outShape.size() != 4 || outShape[2] != imageShape[2] ||
                outShape[3] != imageShape[3])
              rejectSlot(si, "has an output whose spatial extents differ from the image");
          }
          emitCol2imSection(builder, loc, pid, blockSize, boundSlotArg(si, colSrc), boundSlotArg(si, outSlot),
                            resolveShape(colSrc), resolveStrides(colSrc), outShape, outStrides, sH, sW, pH, pW,
                            dH, dW, nElements);
        }
        break;
      }

      case KernelSectionType::STACK: {
        // generic/transforms/stack.cpp: the output is input 0's shape with the
        // input count inserted at INT_ARG(0) (default 0; negative counts from
        // rank + 1), and scalar and length-1 inputs are interchangeable. Each
        // input is concatenated as a size-1 slab of the output.
        for (int si = sec.startSlot; si <= sec.endSlot; si++) {
          auto& slot = slots[si];
          if (tritonOpKey(slot) != "stack") rejectSlot(si, "is not a stack");
          if (slot.wiring.numInputs < 1 || slot.wiring.numOutputs != 1)
            rejectSlot(si, "needs at least one input and exactly one output");
          const int outSlot = slot.wiring.outputSlotIndices[0];
          const auto outShape = resolveShape(outSlot);
          const int outRank = static_cast<int>(outShape.size());
          int axis = (slot.args.numIArgs > 0 && slot.args.iArgs) ? static_cast<int>(slot.args.iArgs[0]) : 0;
          if (axis < 0) axis += outRank;
          if (axis < 0 || axis >= outRank || outShape[axis] != slot.wiring.numInputs)
            rejectSlot(si, "does not stack its inputs along an axis of its output");
          const int nElements = sectionElements(si, outSlot);
          if (nElements == 0) continue;
          std::vector<LongType> unitShape(outShape);
          unitShape[axis] = 1;
          std::vector<mlir::Value> inPtrs;
          std::vector<std::vector<LongType>> inShapes, inStrides;
          for (int inp = 0; inp < slot.wiring.numInputs; inp++) {
            const int src = slot.wiring.inputSourceIndices[inp];
            auto shape = resolveShape(src);
            auto strides = resolveStrides(src);
            if (static_cast<int>(shape.size()) + 1 == outRank) {
              shape.insert(shape.begin() + axis, 1);
              if (!strides.empty()) strides.insert(strides.begin() + axis, 0);
            } else if (shapeElements(unitShape) == 1 && sectionElements(si, src) == 1) {
              shape = unitShape;
              strides.assign(outRank, 0);
            }
            if (shape != unitShape) rejectSlot(si, "has an input that is not a slab of its output");
            inPtrs.push_back(boundSlotArg(si, src));
            inShapes.push_back(shape);
            inStrides.push_back(strides);
          }
          emitConcatSection(builder, loc, pid, blockSize, inPtrs, boundSlotArg(si, outSlot), axis, inShapes,
                            inStrides, outShape, resolveStrides(outSlot), nElements);
        }
        break;
      }

      default: {
        std::string msg = "TritonIRBuilder::buildSectionedModule: section type " +
                          std::to_string(static_cast<int>(sec.type)) + " has no sectioned emitter";
        THROW_EXCEPTION(msg.c_str());
      }
    }

    // Continue emitting after the section guard.
    builder.setInsertionPointAfter(secIf);
    // Close multi-phase guard if present
    if (useMultiPhaseLaunch) {
      builder.setInsertionPointAfter(phaseIf);
    }
  }

  // Return
  builder.create<mlir::triton::ReturnOp>(loc);

  // ── Grid and launch configuration ──
  result.gridX = fixedGridX;
  result.gridY = fixedGridY;
  result.gridZ = fixedGridZ;
  result.blockX = blockSize;
  result.blockY = 1;
  result.blockZ = 1;
  result.numWarps = numWarps;
  result.numStages = numStages;
  result.useIndirectArgs = useIndirectArgs;
  result.useCooperativeLaunch = needsGridSync;
  result.useDynamicGrid = false;
  result.requiredGrid = maxSectionGrid;
  result.sections = sections;
  result.useMultiPhaseLaunch = useMultiPhaseLaunch;
  result.launchPhases = launchPhases;

  // Estimate shared memory from section types and tile sizes.
  // This is used for early cooperative launch capacity rejection BEFORE the
  // expensive TTIR→PTX compilation. The actual value (set by AllocateSharedMemoryPass
  // during TTGIR lowering) may differ, but this estimate is conservative enough
  // to catch clearly impossible cooperative launch configurations.
  //
  // Section type shared memory breakdown:
  //   MATMUL:           A+B tiles in shared memory, multi-buffered by numStages
  //   FUSED_ATTENTION:  Q+K+V tiles, uses estimateFusedAttentionSharedMemBytes()
  //   REDUCTION:        Tree reduction scratch: BLOCK_SIZE * sizeof(float)
  //   NORMALIZATION:    Multi-pass reduction (max + exp-sum + norm): 2x reduction
  //   CONVOLUTION:      Scalar 1D loop (no tiled tt.dot), no shared memory
  //   ELEMENTWISE:      Pure register ops, no shared memory
  //   GATHER/SCATTER:   1D indexed load/store, no shared memory
  //   CONCAT/SPLIT:     1D cascading select/partition, no shared memory
  //   STACK:            1D like concat, no shared memory
  //   TILE:             1D modular indexing, no shared memory
  //   STRIDED_SLICE:    1D strided load, no shared memory
  //   SHAPE_MANIPULATION: Stride recomputation, no shared memory
  //   CONSTANT_GENERATION: Immediate stores, no shared memory
  //   IDENTITY:         SSA forwarding, no IR ops
  {
    int maxSmem = 0;
    for (const auto& sec : sections) {
      int secSmem = 0;
      switch (sec.type) {
        case KernelSectionType::MATMUL: {
          // Serial per-element recurrence uses registers, not shared dot tiles.
          if (dsp::hasNonLegacyMatmulArithmetic(slots, sec.startSlot, sec.endSlot)) break;
          // Tiled matmul with K-loop: tiles A[BM,BK] and B[BK,BN] in shared mem,
          // double/triple-buffered by numStages. fp16/bf16 → 2 bytes per element.
          int bm = std::max(1, sec.blockM);
          int bn = std::max(1, sec.blockN);
          int bk = std::max(1, sec.blockK);
          secSmem = (bm * bk + bk * bn) * 2 * numStages;
          break;
        }
        case KernelSectionType::FUSED_ATTENTION:
          // The tile the attention case emitted, from the op's own contract.
          secSmem = emittedAttentionSmemBytes;
          break;
        case KernelSectionType::REDUCTION: {
          // Triton tt.reduce: tree reduction using shared memory shuffle.
          // AllocateSharedMemoryPass allocates BLOCK_SIZE * elemSize for the
          // reduction scratch. We assume fp32 (4 bytes) as worst case.
          secSmem = blockSize * 4;
          break;
        }
        case KernelSectionType::NORMALIZATION: {
          // Softmax/LayerNorm/RMSNorm: multiple reduction passes
          // (e.g., max → exp-sum → divide for softmax). Each pass needs
          // BLOCK_SIZE * 4 bytes. Two concurrent reduction buffers worst case.
          secSmem = blockSize * 4 * 2;
          break;
        }
        case KernelSectionType::CONVOLUTION: {
          // Conv2d uses scalar element-wise loops (no tiled tt.dot in the
          // current backend), so no shared memory beyond what Triton
          // allocates for cross-warp communication.
          // Conservative estimate: blockSize * 4 for potential internal shuffles.
          secSmem = blockSize * 4;
          break;
        }
        // All remaining section types are 1D element-wise patterns that
        // operate purely on registers and global memory:
        case KernelSectionType::ELEMENTWISE:
        case KernelSectionType::IDENTITY:
        case KernelSectionType::CONSTANT_GENERATION:
        case KernelSectionType::SHAPE_MANIPULATION:
        case KernelSectionType::GATHER:
        case KernelSectionType::GATHER_ND:
        case KernelSectionType::CONCAT:
        case KernelSectionType::SPLIT:
        case KernelSectionType::SPLIT_V:
        case KernelSectionType::STACK:
        case KernelSectionType::STRIDED_SLICE:
        case KernelSectionType::TILE:
        case KernelSectionType::SCATTER_ND:
        case KernelSectionType::SCATTER_ND_UPDATE:
          // No shared memory needed. Triton may allocate a small amount
          // for internal communication but it's negligible (<256 bytes).
          secSmem = 0;
          break;
      }
      maxSmem = std::max(maxSmem, secSmem);
    }
    // Cooperative kernels need additional shared memory for grid sync barriers.
    // The Triton cooperative launch protocol uses a shared counter + flags.
    // 16KB is a safe lower bound for the barrier infrastructure.
    if (needsGridSync) {
      maxSmem = std::max(maxSmem, 16384);
    }
    result.estimatedSharedMemBytes = maxSmem;
  }

  dumpSectionBreakdown(sections, startSlot, endSlot, maxSectionGrid, needsGridSync);

  result.valid = true;

  // Dump TTIR module for diagnostics
  if (sd::Environment::getInstance().isDebug()) {
    std::string ttirDump;
    llvm::raw_string_ostream os(ttirDump);
    moduleOp.print(os);
    DSP_DIAG(COMPILE, "TritonIRBuilder: built sectioned module '%s' with %d sections, %d ops, "
              "%d input args, %d output args, maxGrid=%d, cooperative=%s, multiPhase=%s(%d phases)\nTTIR:\n%s\n",
              result.kernelName.c_str(), static_cast<int>(sections.size()),
              segSize, static_cast<int>(inputArgs.size()),
              static_cast<int>(outputArgs.size()), maxSectionGrid,
              needsGridSync ? "YES" : "NO",
              useMultiPhaseLaunch ? "YES" : "NO",
              static_cast<int>(launchPhases.size()), ttirDump.c_str());
    // Write TTIR to file for indirect-args kernels
    if (useIndirectArgs) {
      std::string dumpDir = sd::Environment::getInstance().tritonDumpDir();
      if (dumpDir.empty()) {
        const char* tmpEnv = std::getenv("TMPDIR");
        if (!tmpEnv) tmpEnv = std::getenv("TMP");
        if (!tmpEnv) tmpEnv = std::getenv("TEMP");
        dumpDir = tmpEnv ? tmpEnv : "/tmp";
      }
      if (!dumpDir.empty() && dumpDir.back() != '/' && dumpDir.back() != '\\') dumpDir += '/';
      std::string indirectPath = dumpDir + "triton_ttir_indirect.mlir";
      FILE* df = fopen(indirectPath.c_str(), "w");
      if (df) {
        fprintf(df, "// Sectioned module: %s\n// Sections: %d, Ops: %d, Args: %d (indirect)\n%s\n",
                result.kernelName.c_str(), static_cast<int>(sections.size()),
                segSize, totalBufferArgs, ttirDump.c_str());
        fflush(df); fclose(df);
      }
    }
  }

  return result;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
