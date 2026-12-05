/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#ifdef SD_TPU

#include <array/DataTypeUtils.h>
#include <execution/KernelStatusRecord.h>
#include <graph/kernelspec/ConversionCompositions.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/EmissionProbe.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelExprMath.h>
#include <graph/kernelspec/KernelTemplates.h>
#include <graph/kernelspec/MapTemplates.h>
#include <graph/kernelspec/MonotoneKey.h>
#include <graph/kernelspec/OrderRegionMapping.h>
#include <graph/kernelspec/PositionWordComposition.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/SoftFloat64.h>
#include <graph/kernelspec/SoftFloat64Math.h>
#include <graph/kernelspec/SpecialValueBits.h>
#include <graph/kernelspec/TensorizedCarriedRegion.h>
#include <graph/tpu/StableHloGraphLowering.h>
#include <graph/tpu/StableHloKernelExprEmitter.h>
#include <system/common.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iomanip>
#include <limits>
#include <numeric>
#include <optional>
#include <unordered_map>
#include <utility>

namespace sd {
namespace graph {

// ADR-0184: what this lane carries a value of `type` as (declared in the header). The device has no f64 execution
// unit (applyStableHloCapabilities: fp64 = false) and no FP8 type that reproduces types/float8.h on every target, so
// the lane's lowering carries them: DOUBLE as its IEEE bit pattern, a UINT64 word that kernelspec/SoftFloat64.h
// computes on exactly, and an FP8 value as its UINT8 code, the two legalizations stableHloKernelLane registers for
// this engine (ensureStableHloLaneTables). Every other type is its own carrier.
DataType stableHloCarrierType(DataType type) {
  switch (type) {
    case DOUBLE: return UINT64;
    case FLOAT8:
    case FLOAT8_E5M2: return UINT8;
    default: return type;
  }
}

// The central element spelling (kernelspec/ElementTypeTable.h, ADR-0154) of the type's carrier:
// i1 for BOOL, uiN for an unsigned integer (an FP8 value's code is ui8, a DOUBLE's pattern ui64); empty for a type
// with no element kind.
std::string stableHloElementType(DataType type) {
  return kernelspec::stableHloElementSpelling(stableHloCarrierType(type));
}

std::string stableHloTensorType(const std::vector<LongType>& shape, DataType type) {
  const std::string element = stableHloElementType(type);
  if (element.empty()) return "";
  std::ostringstream text;
  text << "tensor<";
  for (LongType dim : shape) text << dim << "x";
  text << element << ">";
  return text.str();
}

namespace {

using kernelspec::ExprGraph;
using kernelspec::ExprOp;
using kernelspec::KernelExprInvocation;
using kernelspec::KernelExprMapInput;
using kernelspec::KernelExprMapPlan;
using kernelspec::KernelLane;
using kernelspec::TensorLaneTable;
using kernelspec::TensorOp;
using kernelspec::TensorTokenArgs;

std::string dimsText(const std::vector<LongType>& dims) {
  std::ostringstream text;
  text << "[";
  for (size_t d = 0; d < dims.size(); ++d) text << (d > 0 ? ", " : "") << dims[d];
  text << "]";
  return text.str();
}

std::string floatLiteral(double value, DataType type) {
  // A DOUBLE value is its 64-bit IEEE pattern in a ui64 tensor (stableHloCarrierType): its literal is that pattern as
  // an unsigned decimal, the value exactly as the host holds it (a NaN is the one canonical quiet NaN,
  // SpecialValueBits.h) -- never a float spelling, which a ui64 tensor would not parse, and never rounded.
  if (type == DOUBLE) {
    uint64_t bits;
    if (std::isnan(value)) {
      bits = kernelspec::specialValueBits(DOUBLE, kernelspec::SpecialValueKind::QUIET_NAN);
    } else {
      std::memcpy(&bits, &value, sizeof(bits));
    }
    return std::to_string(bits);
  }
  // An FP8 value is its UINT8 code in this lane's modules (TypeLegalization::FP8_WIDEN_NARROW, stableHloCarrierType),
  // never a float literal: arithmetic on FP8 storage runs in FLOAT32 and a cast binds the UINT8 carrier, so no
  // literal is asked for in an FP8 type. Spelling one as a float in a ui8 tensor would be a module that does not
  // parse, so the emission refuses it here, where the probe reports it as the row's decline.
  if (type == FLOAT8 || type == FLOAT8_E5M2)
    THROW_EXCEPTION("StableHloKernelExprEmitter: an FP8 literal is its UINT8 code, never a float literal");
  // Cast in the expression compute type before formatting: a finite double
  // can become infinity in f32/f16, which requires MLIR's hex spelling.
  // roundToStorage holds the FLOAT32 / HALF / BFLOAT16 conversions and
  // leaves a DOUBLE value as it is.
  if (kernelspec::elementTypeInfo(type).isFloat()) value = kernelspec::roundToStorage(value, type);
  // MLIR takes a non-finite float as its bit pattern, which carries the sign.
  if (!std::isfinite(value)) {
    const bool negative = std::signbit(value);
    const bool nan = std::isnan(value);
    // kernelspec::SpecialValueBits.h is the one source for these bits (NaN
    // in a format narrower than FLOAT32 is pinned to this framework's own
    // narrowing-conversion NaN -- ElementTypeInfo::canonicalNanBits, HALF
    // 0x7FFF / BFLOAT16 0x7FC0 -- never the textbook
    // minimal-payload NaN a hardcoded literal here used to spell for HALF,
    // which disagreed bit-for-bit with what native execution of the same
    // constant produces).
    const kernelspec::SpecialValueKind kind = nan ? kernelspec::SpecialValueKind::QUIET_NAN
                                            : (negative ? kernelspec::SpecialValueKind::NEGATIVE_INFINITY
                                                        : kernelspec::SpecialValueKind::POSITIVE_INFINITY);
    std::ostringstream hex;
    hex << "0x" << std::uppercase << std::hex;
    switch (type) {
      case HALF:
      case BFLOAT16:
        hex << std::setw(4) << std::setfill('0') << kernelspec::specialValueBits(type, kind);
        break;
      case FLOAT32: {
        const float f = static_cast<float>(value);
        uint32_t bits;
        std::memcpy(&bits, &f, sizeof(bits));
        hex << std::setw(8) << std::setfill('0') << bits;
        break;
      }
      default: {
        uint64_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        hex << std::setw(16) << std::setfill('0') << bits;
        break;
      }
    }
    return hex.str();
  }
  // A float literal needs its '.': scientific notation always has one.
  std::ostringstream stream;
  stream << std::scientific << std::setprecision(17) << value;
  return stream.str();
}

const char* unaryOpcode(ExprOp op) {
  switch (op) {
    case ExprOp::NEG: return "negate";
    case ExprOp::ABS: return "abs";
    case ExprOp::EXP: return "exponential";
    case ExprOp::LOG: return "log";
    // The dedicated accurate primitives, never exponential - 1 / log(1 + x).
    case ExprOp::EXPM1: return "exponential_minus_one";
    case ExprOp::LOG1P: return "log_plus_one";
    case ExprOp::SQRT: return "sqrt";
    case ExprOp::TANH: return "tanh";
    case ExprOp::SIN: return "sine";
    case ExprOp::COS: return "cosine";
    case ExprOp::TAN: return "tan";
    case ExprOp::FLOOR: return "floor";
    case ExprOp::CEIL: return "ceil";
    case ExprOp::ROUND: return "round_nearest_afz";
    // roundToIntegralTiesToEven: an exact IEEE-754 bit operation, so it
    // reproduces native rintf/rint (default-rounding-mode nearbyint) exactly.
    case ExprOp::RINT: return "round_nearest_even";
    case ExprOp::NOT:
    case ExprOp::BIT_NOT: return "not";
    default: return nullptr;
  }
}

const char* binaryOpcode(ExprOp op) {
  switch (op) {
    case ExprOp::ADD: return "add";
    case ExprOp::SUB: return "subtract";
    case ExprOp::MUL: return "multiply";
    case ExprOp::DIV: return "divide";
    case ExprOp::POW: return "power";
    case ExprOp::AND:
    case ExprOp::BIT_AND: return "and";
    case ExprOp::OR:
    case ExprOp::BIT_OR: return "or";
    case ExprOp::BIT_XOR: return "xor";
    case ExprOp::SHL: return "shift_left";
    // atan2 and power are stablehlo's own elementary functions, evaluated by
    // XLA's library like the exponential, log, tangent and trigonometric
    // primitives in unaryOpcode: the lane's transcendental evaluator is
    // XLA_TPU, and how far each may differ from native, per output dtype, is
    // the bound TranscendentalUlpBounds.h declares for it
    // (declaredTranscendentalUlp), the one declaration the parity
    // comparisons and the census read.
    case ExprOp::ATAN2: return "atan2";
    default: return nullptr;
  }
}

const char* compareDirection(ExprOp op) {
  switch (op) {
    case ExprOp::CMP_LT: return "LT";
    case ExprOp::CMP_LE: return "LE";
    case ExprOp::CMP_GT: return "GT";
    case ExprOp::CMP_GE: return "GE";
    case ExprOp::CMP_EQ: return "EQ";
    case ExprOp::CMP_NE: return "NE";
    default: return nullptr;
  }
}

// Values are whole SSA tensors, each with its own shape and storage type.
// The central programs may carry different tensor shapes simultaneously;
// valueInfo retains those ABIs and bind() selects the next expression walk's
// space. No statement infers an ND4J operation from a value or its shape.
// What StableHloConversionLane (below) expresses: stablehlo.bitcast_convert,
// every integer and float width, and the FP8 formats as their UINT8 code
// (ConversionPrimitiveSupport::fp8): convertShaped routes every conversion from or to
// FLOAT8 / FLOAT8_E5M2 through the central byte-held FP8 compositions (ADR-0184,
// TypeLegalization::FP8_WIDEN_NARROW) -- the module's own f8 element types would not reproduce
// types/float8.h. DOUBLE is its 64-bit pattern in a ui64 tensor (stableHloCarrierType) and every conversion
// primitive on it is the exact soft binary64 of kernelspec/SoftFloat64.h (stableHloSoftConvert, the
// ConversionLane's DOUBLE arms), so float64 is true: a pair judged over a DOUBLE is expressible and
// every one of them is the central rule, never a narrowing through FLOAT32.
constexpr kernelspec::ConversionPrimitiveSupport kStableHloConversionSupport{true, true, true, true, true, true};

bool isFp8Format(DataType type) { return type == FLOAT8 || type == FLOAT8_E5M2; }

struct StableHloLane;

// A numeric conversion `value` (of `shape`, held as `from`) into `to`, either of which is DOUBLE: the soft binary64
// conversions of kernelspec/SoftFloat64.h over this lane's ui64 pattern (extend / narrow / fromInteger / toInteger).
// Defined after the lane, with the word primitives it computes with.
std::string stableHloSoftConvert(StableHloLane& lane, const std::string& value, const std::vector<LongType>& shape,
                                 DataType from, DataType to);

struct StableHloLane {
  static constexpr bool wholeSpace = true;
  // KernelTemplates.h's LaneFoldsChunksInProgram: this lane's Index is a
  // compile-time LongType (see below) and its CHUNK/LOOP tokens already
  // resolve TensorTokenArgs::at's affine (offset + Σ scales[i]·rounds[i])
  // into LITERAL stablehlo.slice start_indices/limit_indices -- the same
  // static addressing contiguousChunkedPass's foldBody needs for
  // Affine<Value>::at(from) (`from` is itself a compile-time LongType from
  // samediff::ThreadsHelper::threadRange, never a runtime SSA value here).
  // Every foldBody call runs inside this lane's one whole-tensor invocation,
  // with the lead/parameter axes already carried as tensor dimensions on
  // every emitted op -- so a sequence of `chunks` folds plus the LINEAR
  // merge stays vectorized over every parameter exactly as the unchunked
  // streamedPass fold already is, matching native's own per-parameter sums
  // bit-for-bit.
  static constexpr bool kFoldsChunksInProgram = true;
  using Value = std::string;
  // The loop of this lane is a stablehlo.while (stableHloLoop): a trace holds its body once whatever the trip count, so
  // a loop of any number of rounds is one stage (TensorizedCarriedRegion.h, the trace extent).
  struct TensorizedCarriedRegionProvider {
    static constexpr LongType kTraceRounds = kernelspec::kTensorizedUnboundedRounds;
  };
  using Values = std::vector<Value>;
  using LoopBody = std::function<Values(const Values&, const Value&)>;
  // Coordinates are compile-time indices on this whole-tensor lane. Tensor
  // READ/TAKE carry run-time positions as SSA tensor operands instead.
  using Index = LongType;

  struct ValueInfo {
    std::vector<LongType> shape;
    DataType type = UNKNOWN;
  };

  // Owned, not referenced: a single lane spans the whole dispatched range
  // (RowDispatch.h's admitDispatchRange / emitDispatchRange pass one Lane by
  // reference across every member slot), so nextValueId/body persist across
  // that whole lifetime exactly as lower()'s locals do today instead of
  // aliasing a per-call caller variable. Default-constructible: Lane lane{}
  // (admission, erasedAdmit<Lane>) holds no builder/module -- body stays
  // null and is never dereferenced on that path.
  int nextValueId = 0;
  std::ostringstream* body = nullptr;
  std::vector<LongType> space;
  DataType compute = UNKNOWN;
  // The central span rule (Emitter::requirePositionSpan) holds an expanded
  // OFFSET's IOTA positions exact in this type. The table declares no
  // per-monoid REDUCE coverage, so this never gates a fold.
  DataType accumulatorType() const { return compute; }
  DataType storage = UNKNOWN;
  std::string computeType;
  std::string booleanType;
  std::vector<double> scalars;
  // Rescoped only through bindExprGraph (ExprGraphScope, KernelExprEmitter.h)
  // during an emitExpr/checkExprLane walk: a composed body or a BOUNDED_LOOP
  // body is a different ExprGraph than the one bind() first saw, so a lane
  // member set once in bind() and never touched again would diverge from
  // whichever body the walk is actually on. mutable: ExprGraphScope binds
  // through a const Lane&.
  mutable const ExprGraph* graph = nullptr;
  // ExprOp::REDUCE_POSITION (KernelExpr.h): bound by KernelTemplates.h's foldStep for the duration of one
  // REDUCE pass's step .map() call (REDUCE is lane.expand(TensorOp::REDUCE) below, not a native
  // primitive emission, despite this lane's own wholeSpace=true for ordinary MAP leaves), to the SAME
  // position Value e.positions() already builds for the index-pair fold's own position slot (this
  // lane's own loop index text, in KernelExpr.h's wording).
  std::optional<Value> reduceFoldPosition;
  // KernelTemplates.h's emittedPass also instantiates over this lane: a plain REDUCE row
  // reduces through foldStep/reduceFoldPosition above, but emitConvolutionGemmSchedule's
  // GEMM-scheduled CONVOLUTION/MATMUL rows reduce their accumulation through
  // emitStreamedContract, which reaches emittedPass the same way the other whole-space
  // lanes' (Acl/Nnapi/OpenVino/Mlx/reference/JitSimtLane/CpuExprLane/VulkanExprLane) REDUCE
  // emit does. Needed only so emittedPass<StableHloLane> type-checks for that path; this
  // lane's own REDUCE_POSITION rows never populate it, since indexreduce always folds
  // position-wise here.
  std::vector<LongType> reduceFoldShape;
  std::vector<int> reduceFoldAxes;
  bool reduceFoldBound = false;
  std::vector<std::string> inputs;
  bool noContraction = false;

  std::string separate(const std::string& value, bool booleanValue = false,
                       const std::string* explicitType = nullptr) {
    if (!noContraction || booleanValue) return value;
    const std::string result = fresh();
    (*body) << "    " << result << " = stablehlo.optimization_barrier " << value
            << " : " << (explicitType ? *explicitType : computeType) << "\n";
    const auto info = valueInfo.find(value);
    if (info != valueInfo.end()) remember(result, info->second.shape, info->second.type);
    return result;
  }

  // Positions are the signed 64-bit indices promised by the shared fold ABI,
  // independently of the expression's computation and output storage types.
  DataType positionType = INT64;
  std::unordered_map<std::string, ValueInfo> valueInfo;
  std::unordered_map<LongType, Value> values;
  kernelspec::DispatchKernel kernel;
  std::unordered_map<int, std::function<Value(Index, char)>> loaders;
  std::vector<std::vector<Value>> scratchValues;
  Index currentRow = 0;

  // Set by bindTypes (ADR-0184): the device lacks native f64 and this engine's lowering computes DOUBLE as the exact
  // soft binary64 (DeviceProfile::legalizes(FP64_SOFT_EXACT)). A DOUBLE-scoped node (a computeType scope reaching a
  // walk bound to another type) reads it through admitStableHloNodePolicy, where the lane has no LaneTypes in hand.
  bool doubleLegalized = false;

  std::string bindTypes(const kernelspec::LaneTypes& types) {
    // This lane realizes DOUBLE only as TypeLegalization::FP64_SOFT_EXACT: the 64-bit IEEE pattern in a ui64 tensor on
    // a device with no native f64 whose engine declared the legalization. A device that claims native fp64 (or names
    // no device) would need the f64 tensors this lane never emits, so the binding says so instead of rounding.
    doubleLegalized = types.device.legalizes(kernelspec::TypeLegalization::FP64_SOFT_EXACT);
    if ((types.compute == DOUBLE || types.storage == DOUBLE) && !doubleLegalized)
      return "StableHLO computes DOUBLE only as its exact soft binary64 legalization (FP64_SOFT_EXACT) on a device "
             "without native fp64; this device claims native fp64 or names no device";
    if (stableHloElementType(types.compute).empty() || stableHloElementType(types.storage).empty())
      return "StableHLO has no element type for the dispatched compute/storage binding";
    // WIDEN (storage -> compute) and NARROW (compute -> storage) follow the
    // central conversion rules (convertShaped): refuse here, at admission, a
    // pair with no portable native semantics (FP8 -> integer).
    if (types.storage != UNKNOWN && types.storage != types.compute) {
      for (const auto& pair : {std::make_pair(types.storage, types.compute), std::make_pair(types.compute, types.storage)}) {
        const std::string reason =
            kernelspec::conversionRejection(pair.first, pair.second, kStableHloConversionSupport, "StableHLO");
        if (!reason.empty()) return reason;
      }
    }
    compute = types.compute;
    storage = types.storage;
    scalars = types.scalars;
    computeType = stableHloTensorType(space, compute);
    booleanType = stableHloTensorType(space, BOOL);
    return "";
  }

  std::string beginKernel(const kernelspec::DispatchKernel& next, const kernelspec::KernelStage& stage,
                          const std::vector<kernelspec::KernelScratch>& scratch) {
    kernel = next;
    loaders.clear();
    currentRow = 0;  // one whole-tensor invocation, not one invocation per element
    space = kernelspec::stageOutputShape(kernel, stage);
    computeType = stableHloTensorType(space, compute);
    booleanType = stableHloTensorType(space, BOOL);
    for (const auto& input : kernel.inputs) {
      const auto found = values.find(input.id);
      if (found == values.end()) return "the StableHLO kernel has an unresolved SSA operand";
      // A storage-view operand (type = INTn, liveType = the array's dtype) reads
      // its value as the view type, and storeTensor holds a view output as that
      // type. The module's boundary already carries that type: the lowering
      // spells every parameter and result with the type its operands name
      // (StableHloGraphLowering.cpp boundaryElementType, with the element type
      // handed to PJRT explicitly), so an operand finds its value held at its own
      // type and nothing is retyped here. No legitimate retype reaches this
      // point either: central range planning (planDispatchRange, sameOperand)
      // refuses every in-range edge or shared argument whose producer and
      // consumer differ in type or liveType before emission starts. An SSA value
      // held as a different type is therefore a broken invariant between the
      // plan and the lowering, and remember() would only relabel the text, not
      // the value -- so it is refused instead of producing a module whose uses
      // disagree with its def.
      const auto held = valueInfo.find(found->second);
      if (held != valueInfo.end() && held->second.type != input.type)
        return "the StableHLO kernel reads an SSA value held as " + DataTypeUtils::asString(held->second.type) +
               " as an operand of type " + DataTypeUtils::asString(input.type) +
               (input.liveType != UNKNOWN ? " (a storage view of " + DataTypeUtils::asString(input.liveType) + ")" : "");
      remember(found->second, input.shape, input.type);
    }
    if (scratchValues.size() != scratch.size()) scratchValues.resize(scratch.size());
    for (size_t i = 0; i < scratch.size(); ++i)
      scratchValues[i].resize(static_cast<size_t>(scratch[i].elements));
    return "";
  }
  void endKernel() {}
  void bindSlot(const kernelspec::DispatchKernel& next) { kernel = next; }
  void bindStream(int stream, std::function<Value(Index, char)> loader) { loaders[stream] = std::move(loader); }
  Value streamValue(int stream) {
    const auto found = loaders.find(stream);
    if (found == loaders.end()) THROW_EXCEPTION("StableHLO has no bound stream loader");
    return found->second(0, 'c');
  }

  Value loadTensor(int input, const std::vector<Index>& coords) {
    const auto& operand = kernel.inputs.at(static_cast<size_t>(input));
    const Value value = values.at(operand.id);
    if (coords.empty()) return value;
    return extract(value, operand.shape, operand.type, coords);
  }
  void storeTensor(int output, const std::vector<Index>& coords, const Value& value) {
    const auto& operand = kernel.outputs.at(static_cast<size_t>(output));
    if (!coords.empty()) THROW_EXCEPTION("whole-tensor StableHLO stores require whole-tensor coordinates");
    if (shapeOf(value) != operand.shape || typeOfValue(value) != operand.type)
      THROW_EXCEPTION("StableHLO output differs from the dispatched tensor ABI");
    values[operand.id] = value;
  }
  // The in-place write of an input argument and the read-back it pairs with (kernelspec::LaneInputWrite:
  // HasInputWrite + HasOutputRead; DispatchIO::writeInput / readOutput). A whole-tensor lane writes an input ONCE, as
  // the whole updated tensor: the operand's SSA value is replaced, so a later load of that input in this module reads
  // the write (the in-place semantic native has on one buffer), and the lowering returns every boundary input whose
  // value changed as an extra module result (StableHloLoweringResult::writtenInputSources), downloaded into the
  // input's own array. The value is the operand's own shape and storage type, as storeTensor demands of an output.
  void storeInputTensor(int input, const std::vector<Index>& coords, const Value& value) {
    const auto& operand = kernel.inputs.at(static_cast<size_t>(input));
    if (!coords.empty()) THROW_EXCEPTION("whole-tensor StableHLO stores require whole-tensor coordinates");
    if (shapeOf(value) != operand.shape || typeOfValue(value) != operand.type)
      THROW_EXCEPTION("StableHLO input write differs from the dispatched tensor ABI");
    values[operand.id] = value;
  }
  // The output as the module holds it: the value an earlier stage of this module stored. The module's parameters are
  // the plan's inputs only, so an output nothing has written has no prior content here; reading one THROWs (the probe
  // then declines a row that reads an output before writing it), never an assumed zero.
  Value loadOutputTensor(int output, const std::vector<Index>& coords) {
    const auto& operand = kernel.outputs.at(static_cast<size_t>(output));
    const auto held = values.find(operand.id);
    if (held == values.end())
      THROW_EXCEPTION("StableHLO has no prior content for an output the module reads before writing it");
    if (coords.empty()) return held->second;
    return extract(held->second, operand.shape, operand.type, coords);
  }
  Value extract(const Value& value, const std::vector<LongType>& shape, DataType type,
                const std::vector<Index>& coords) {
    if (shape.size() != coords.size()) THROW_EXCEPTION("StableHLO slice coordinate rank mismatch");
    std::vector<LongType> limit, strides(shape.size(), 1), unit(shape.size(), 1);
    for (size_t i = 0; i < coords.size(); ++i) {
      if (coords[i] < 0 || coords[i] >= shape[i]) THROW_EXCEPTION("StableHLO slice coordinate out of bounds");
      limit.push_back(coords[i] + 1);
    }
    const Value result = fresh();
    (*body) << "    " << result << " = \"stablehlo.slice\"(" << value
            << ") <{start_indices = array<i64: " << joinIndices(coords)
            << ">, limit_indices = array<i64: " << joinIndices(limit)
            << ">, strides = array<i64: " << joinIndices(strides) << ">}> : ("
            << stableHloTensorType(shape, type) << ") -> " << stableHloTensorType(unit, type) << "\n";
    return reshape(result, unit, {}, type);
  }
  static std::string joinIndices(const std::vector<LongType>& indices) {
    std::ostringstream text;
    for (size_t i = 0; i < indices.size(); ++i) text << (i ? ", " : "") << indices[i];
    return text.str();
  }
  Index row() const { return currentRow; }
  Index constant(LongType value) const { return value; }
  Index add(Index a, Index b) const { return a + b; }
  Index subtract(Index a, Index b) const { return a - b; }
  Index multiply(Index a, Index b) const { return a * b; }
  Index divide(Index a, Index b) const { return a / b; }
  Index remainder(Index a, Index b) const { return a % b; }
  Index less(Index a, Index b) const { return a < b; }
  Index select(Index condition, Index a, Index b) const { return condition ? a : b; }
  void positions(LongType extent, const std::function<void(Index)>& visit) {
    for (Index i = 0; i < extent; ++i) visit(i);
  }
  void leader(const std::function<void()>& visit) { visit(); }
  Value loadScratch(int scratch, Index element) {
    const Value& value = scratchValues.at(static_cast<size_t>(scratch)).at(static_cast<size_t>(element));
    if (value.empty()) THROW_EXCEPTION("StableHLO scratch read before write");
    return value;
  }
  void storeScratch(int scratch, Index element, const Value& value) {
    scratchValues.at(static_cast<size_t>(scratch)).at(static_cast<size_t>(element)) = value;
  }
  // ADR-0141 storage views across scratch (HasScratchRetype; DispatchIO::retypeScratchEdge): a scratch value is the SSA
  // tensor stored into it, held at its own carrier (stableHloCarrierType: an FP8 code is ui8, a DOUBLE its ui64
  // pattern), reinterpreted at `to`, a type of its storage width. Every float / integer pair is
  // stablehlo.bitcast_convert; one carrier spelling is the identity stablehlo.convert, so the result is a value of its
  // own recorded at `to` (emitBitcast's rule); a BOOL (pred) and its storage byte cross by stablehlo.convert, which
  // bitcast_convert does not take and which is exact for a 0 / 1 byte (StableHloGraphLowering.cpp's boundary rule).
  // A width change is never a retype (stagedScratchRetypeRejection refuses it).
  Value retypeScratch(const Value& value, DataType to) {
    const DataType held = typeOfValue(value);
    if (held == to) return value;
    if (kernelspec::elementTypeInfo(held).storageBits != kernelspec::elementTypeInfo(to).storageBits)
      THROW_EXCEPTION("StableHloLane: a scratch storage retype changes the element width");
    const std::vector<LongType> shape = shapeOf(value);
    const bool convert = held == BOOL || to == BOOL || stableHloElementType(held) == stableHloElementType(to);
    const Value output = fresh();
    (*body) << "    " << output << (convert ? " = stablehlo.convert " : " = stablehlo.bitcast_convert ") << value
            << " : (" << stableHloTensorType(shape, held) << ") -> " << stableHloTensorType(shape, to) << "\n";
    remember(output, shape, to);
    return output;
  }

  void tensorizedCheckValue(const Value& value, const std::vector<LongType>& shape, DataType type) const {
    if (shapeOf(value) != shape || typeOfValue(value) != type)
      THROW_EXCEPTION("StableHLO tensorized carried value differs from its shape/type contract");
  }
  void tensorizedCheckIndex(const Value& index, const std::vector<LongType>& shape) const {
    if (shapeOf(index) != shape || typeOfValue(index) != positionType)
      THROW_EXCEPTION("StableHLO tensorized index differs from its shape/type contract");
  }
  std::vector<LongType> tensorizedIndexShape(const Value& index) const { return shapeOf(index); }

  // Tensorized carried-region provider primitives. Unlike Index, all runtime
  // coordinates are whole SSA tensors in INT64, and all state changes return
  // new SSA values so a shared loop can carry recurrence state and scratch in
  // its tuple. These primitives are not an admission declaration: the
  // central family hook must consume/probe the complete contract first.
  Value tensorizedIndexConstant(const std::vector<LongType>& shape, LongType value) {
    const Value result = fresh();
    (*body) << "    " << result << " = stablehlo.constant dense<" << value << "> : "
            << stableHloTensorType(shape, positionType) << "\n";
    remember(result, shape, positionType);
    return result;
  }
  Value tensorizedIndexBroadcast(const Value& scalar, const std::vector<LongType>& shape) {
    if (shapeOf(scalar).size() != 0 || typeOfValue(scalar) != positionType)
      THROW_EXCEPTION("StableHLO tensorized index broadcast requires an INT64 scalar");
    const Value result = fresh();
    (*body) << "    " << result << " = stablehlo.broadcast_in_dim " << scalar
            << ", dims = [] : (" << stableHloTensorType({}, positionType) << ") -> "
            << stableHloTensorType(shape, positionType) << "\n";
    remember(result, shape, positionType);
    return result;
  }
  Value tensorizedIndexScale(const Value& value, LongType scale) {
    const auto& shape = shapeOf(value);
    if (typeOfValue(value) != positionType)
      THROW_EXCEPTION("StableHLO tensorized index scaling requires INT64 coordinates");
    if (scale == 1) return value;
    const Value factor = tensorizedIndexConstant(shape, scale);
    const Value result = fresh();
    (*body) << "    " << result << " = stablehlo.multiply " << value << ", " << factor << " : "
            << stableHloTensorType(shape, positionType) << "\n";
    remember(result, shape, positionType);
    return result;
  }
  Value tensorizedIndexAdd(const Value& left, const Value& right) {
    const auto& shape = shapeOf(left);
    if (shape != shapeOf(right) || typeOfValue(left) != positionType || typeOfValue(right) != positionType)
      THROW_EXCEPTION("StableHLO tensorized index addition requires same-shaped INT64 coordinates");
    const Value result = fresh();
    (*body) << "    " << result << " = stablehlo.add " << left << ", " << right << " : "
            << stableHloTensorType(shape, positionType) << "\n";
    remember(result, shape, positionType);
    return result;
  }
  Value tensorizedCoordinate(const std::vector<LongType>& shape, size_t axis) {
    if (axis >= shape.size()) THROW_EXCEPTION("StableHLO tensorized coordinate axis is out of range");
    const Value result = fresh();
    (*body) << "    " << result << " = stablehlo.iota dim = " << axis << " : "
            << stableHloTensorType(shape, positionType) << "\n";
    remember(result, shape, positionType);
    return result;
  }
  Value tensorizedEmptyValue(const std::vector<LongType>& shape, DataType type) {
    const Value result = fresh();
    (*body) << "    " << result << " = stablehlo.constant dense<> : " << stableHloTensorType(shape, type) << "\n";
    remember(result, shape, type);
    return result;
  }
  Value tensorizedGather(const Value& source, const std::vector<LongType>& sourceShape, DataType type,
                         const Value& offsets, const std::vector<LongType>& iterationShape, LongType sourceElements,
                         LongType iterationElements) {
    if (shapeOf(source) != sourceShape || typeOfValue(source) != type || shapeOf(offsets) != iterationShape ||
        typeOfValue(offsets) != positionType)
      THROW_EXCEPTION("StableHLO tensorized gather operands differ from their shape/type contract");
    const std::vector<LongType> flatSourceShape{sourceElements}, flatIndexShape{iterationElements};
    const Value flatSource = reshape(source, sourceShape, flatSourceShape, type);
    const Value flatOffsets = reshape(offsets, iterationShape, flatIndexShape, positionType);
    const Value gathered = fresh();
    (*body) << "    " << gathered << " = \"stablehlo.gather\"(" << flatSource << ", " << flatOffsets
            << ") <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], "
               "index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : ("
            << stableHloTensorType(flatSourceShape, type) << ", " << stableHloTensorType(flatIndexShape, positionType)
            << ") -> " << stableHloTensorType(flatIndexShape, type) << "\n";
    remember(gathered, flatIndexShape, type);
    return reshape(gathered, flatIndexShape, iterationShape, type);
  }
  Value tensorizedScatterUnique(const Value& source, const std::vector<LongType>& sourceShape, DataType type,
                                const Value& offsets, const std::vector<LongType>& iterationShape,
                                const Value& updates, LongType sourceElements, LongType iterationElements) {
    if (shapeOf(source) != sourceShape || typeOfValue(source) != type || shapeOf(offsets) != iterationShape ||
        typeOfValue(offsets) != positionType || shapeOf(updates) != iterationShape || typeOfValue(updates) != type)
      THROW_EXCEPTION("StableHLO tensorized scatter operands differ from their shape/type contract");
    const Value flatSource = reshape(source, sourceShape, {sourceElements}, type);
    const Value flatOffsets = reshape(offsets, iterationShape, {iterationElements}, positionType);
    const Value indices = reshape(flatOffsets, {iterationElements}, {iterationElements, 1}, positionType);
    const Value flatUpdates = reshape(updates, iterationShape, {iterationElements}, type);
    const Value scattered = fresh();
    const std::string scalarType = stableHloTensorType({}, type);
    (*body) << "    " << scattered << " = \"stablehlo.scatter\"(" << flatSource << ", " << indices << ", "
            << flatUpdates << ") ({\n      ^bb0(%current: " << scalarType << ", %update: " << scalarType
            << "):\n        \"stablehlo.return\"(%update) : (" << scalarType << ") -> ()\n"
            << "    }) <{indices_are_sorted = false, scatter_dimension_numbers = "
               "#stablehlo.scatter<update_window_dims = [], inserted_window_dims = [0], "
               "scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = true}> : ("
            << stableHloTensorType({sourceElements}, type) << ", "
            << stableHloTensorType({iterationElements, 1}, positionType) << ", "
            << stableHloTensorType({iterationElements}, type) << ") -> "
            << stableHloTensorType({sourceElements}, type) << "\n";
    remember(scattered, {sourceElements}, type);
    return reshape(scattered, {sourceElements}, sourceShape, type);
  }
  Values tensorizedLoop(LongType rounds, Values carried, const LoopBody& body);

  // (l) LaneKernelStatus (KernelLaneTables.h): claims the kernel status record bound at kernel.statusRecordInput, a
  // value of the module (StableHloGraphLowering::lower seeds it cleared and returns it as the module's last result).
  // Defined after stableHloAnyAlongLast, with the slice primitive it reduces with.
  void recordKernelStatus(const Value& refuse, int32_t code, const Value& position, const Value& limit);
  // The stablehlo.while / stablehlo.if regions whose body is being emitted (StableHloRegionScope). A record claim
  // replaces the record's module value, which a value defined inside a region cannot be, so none is made there.
  int regionDepth = 0;

  // Section 5(c)'s ONE graph binding (RowDispatch.h): the walk rebinds
  // `graph` itself through this hook, never through bind() below, so a
  // composed body or a BOUNDED_LOOP's own body is reflected correctly.
  const ExprGraph* bindExprGraph(const ExprGraph* next) const {
    const ExprGraph* previous = graph;
    graph = next;
    return previous;
  }

  void bind(const ExprGraph&, std::vector<std::string> values) {
    inputs = std::move(values);
    if (!inputs.empty()) {
      const auto found = valueInfo.find(inputs[0]);
      if (found != valueInfo.end()) {
        space = found->second.shape;
        computeType = stableHloTensorType(space, compute);
        booleanType = stableHloTensorType(space, BOOL);
      }
    }
  }
  int inputCount() const { return static_cast<int>(inputs.size()); }
  int scalarCount() const { return static_cast<int>(scalars.size()); }
  // This lane does not compose MUL_HI (no integral-only ExprOp reaches this
  // lane's compose list), so this is cheap/unused today; computed honestly
  // anyway via the one ElementTypeTable (ADR-0154) rather than a stub. Must
  // gate on isInteger() like every other lane -- 0 for a FLOAT compute type,
  // per the walk's contract (KernelExprEmitter.h) -- since storageBits alone
  // is nonzero for float types too.
  int integerWidth() const {
    const kernelspec::ElementTypeInfo& info = kernelspec::elementTypeInfo(compute);
    return info.isInteger() ? info.storageBits : 0;
  }
  // The walk's lane contract (KernelExprEmitter.h): the compute type
  // bindTypes bound, verbatim -- same field integerWidth() above already
  // reads -- and a SCALAR_PARAM ordinal's bound value.
  DataType boundCompute() const { return compute; }
  double scalarValue(int ordinal) const { return scalars.at(static_cast<size_t>(ordinal)); }

  std::string fresh() { return "%v" + std::to_string(nextValueId++); }

  // Every statement that produces an SSA value records its shape and the type
  // it holds here, so a later statement that only receives that value's bare
  // name (WIDEN, NARROW, BROADCAST, RESHAPE, HALVES, PRECEDES, the tensor-level
  // SELECT merge, an expression statement reading its operand) recovers its
  // shape/dtype, and exprValueType answers the type the value holds.
  void remember(const std::string& value, const std::vector<LongType>& shape, DataType type) {
    valueInfo[value] = ValueInfo{shape, type};
  }
  const std::vector<LongType>& shapeOf(const std::string& value) const {
    const auto found = valueInfo.find(value);
    if (found == valueInfo.end()) {
      const std::string message = "StableHloLane: no recorded shape for " + value;
      THROW_EXCEPTION(message.c_str());
    }
    return found->second.shape;
  }
  DataType typeOfValue(const std::string& value) const {
    const auto found = valueInfo.find(value);
    if (found == valueInfo.end()) {
      const std::string message = "StableHloLane: no recorded type for " + value;
      THROW_EXCEPTION(message.c_str());
    }
    return found->second.type;
  }

  // The lane concept of the typed plan's cross-check (KernelExprEmitter.h's LaneHeldValueTypes): the type `value`
  // holds, as the statement that emitted it recorded it (remember). The recorded type is the type the plan reads the
  // value as, never the carrier the module spells it with (stableHloCarrierType, ADR-0184): a DOUBLE value is
  // recorded DOUBLE although its tensor is its ui64 pattern, an FP8 value FLOAT8 / FLOAT8_E5M2 although its tensor is
  // its ui8 code. Two such types of one carrier are two values (a conversion between them -- convertShaped's, or the
  // identity stablehlo.convert of a BITCAST -- is a value of its own). UNKNOWN for a value no statement recorded.
  DataType exprValueType(const Value& value) const {
    const auto found = valueInfo.find(value);
    return found == valueInfo.end() ? UNKNOWN : found->second.type;
  }

  std::string rawConvert(const std::string& value, const std::vector<LongType>& shape, DataType from, DataType to) {
    // A DOUBLE is its pattern, never a float tensor this module could hand to stablehlo.convert: the value
    // conversion into or out of one is the soft binary64's (stableHloSoftConvert).
    if (from == DOUBLE || to == DOUBLE) return stableHloSoftConvert(*this, value, shape, from, to);
    const std::string converted = fresh();
    (*body) << "    " << converted << " = stablehlo.convert " << value << " : (" << stableHloTensorType(shape, from)
            << ") -> " << stableHloTensorType(shape, to) << "\n";
    remember(converted, shape, to);
    return converted;
  }

  // MLIR's dense<> literal grammar wants a plain unsigned decimal for an
  // unsigned-typed element (e.g. ui64); round-tripping UINT64_MAX through
  // int64_t -- as the APInt-based C++ builders (CpuIRBuilder, VulkanOpLowerings)
  // get away with via bit-pattern equivalence -- is not safe to assume for the
  // text parser, so format the two signednesses separately instead.
  template <typename IntZ>
  static std::string intLiteralText(IntZ value) {
    if constexpr (std::is_unsigned<IntZ>::value) {
      return std::to_string(static_cast<uint64_t>(value));
    } else {
      return std::to_string(static_cast<int64_t>(value));
    }
  }

  // The REDUCE-lane counterpart of convert(), over an explicit shape rather
  // than the (for REDUCE, meaningless) ambient MAP space. convert() below is
  // just this with shape == space, so both WIDEN/NARROW's MAP-space calls and
  // any REDUCE-lane shaped call share the one conversion rule set. Defined
  // after StableHloConversionLane: every rule that is more than a plain
  // stablehlo.convert is the central composition (ADR-0154).
  std::string convertShaped(const std::string& value, const std::vector<LongType>& shape, DataType from,
                            DataType to);

  std::string convert(const std::string& value, DataType from, DataType to) {
    const auto info = valueInfo.find(value);
    return convertShaped(value, info == valueInfo.end() ? space : info->second.shape, from, to);
  }

  std::string reshape(const std::string& value, const std::vector<LongType>& from, const std::vector<LongType>& to,
                      DataType type) {
    if (from == to) return value;
    const std::string reshaped = fresh();
    (*body) << "    " << reshaped << " = stablehlo.reshape " << value << " : (" << stableHloTensorType(from, type) << ") -> "
            << stableHloTensorType(to, type) << "\n";
    remember(reshaped, to, type);
    return reshaped;
  }

  // `value` of `shape` with result dim j taken from dim permutation[j].
  std::string transpose(const std::string& value, std::vector<LongType>& shape,
                        const std::vector<LongType>& permutation, DataType type) {
    std::vector<LongType> identity(permutation.size());
    std::iota(identity.begin(), identity.end(), 0);
    if (permutation == identity) return value;
    std::vector<LongType> result;
    for (LongType from : permutation) result.push_back(shape[static_cast<size_t>(from)]);
    const std::string transposed = fresh();
    (*body) << "    " << transposed << " = stablehlo.transpose " << value << ", dims = " << dimsText(permutation)
            << " : (" << stableHloTensorType(shape, type) << ") -> " << stableHloTensorType(result, type) << "\n";
    shape = result;
    remember(transposed, shape, type);
    return transposed;
  }

  // Pads `axis` of `value` (shape `shape`, type `type`) with `low` elements
  // of the scalar `padValue` (itself of `type`) at the front and `high` at
  // the back; StableHLO's own pad lets either be negative to crop instead of
  // insert, so the result's `axis` extent is always `shape[axis] + low +
  // high`. Every other axis is unpadded (0/0/0). The tensorized SCAN
  // lowering's Hillis-Steele shift (ScanStageHooks.h's
  // scan_stage::tensorized) is this primitive's only caller: round k shifts
  // by `low = high = 2**k` (negated on the high side) to read the position
  // `2**k` behind the current one, the identity standing in once the shift
  // reads before the axis start.
  std::string padAxis(const std::string& value, const std::vector<LongType>& shape, DataType type, size_t axis,
                      LongType low, LongType high, const std::string& padValue) {
    std::vector<LongType> result = shape;
    result[axis] = shape[axis] + low + high;
    std::vector<LongType> lowVec(shape.size(), 0), highVec(shape.size(), 0), interior(shape.size(), 0);
    lowVec[axis] = low;
    highVec[axis] = high;
    const std::string padded = fresh();
    (*body) << "    " << padded << " = \"stablehlo.pad\"(" << value << ", " << padValue
            << ") <{edge_padding_low = array<i64: " << joinIndices(lowVec)
            << ">, edge_padding_high = array<i64: " << joinIndices(highVec)
            << ">, interior_padding = array<i64: " << joinIndices(interior) << ">}> : ("
            << stableHloTensorType(shape, type) << ", " << stableHloTensorType({}, type) << ") -> "
            << stableHloTensorType(result, type) << "\n";
    remember(padded, result, type);
    return padded;
  }

  // Reverses `axis` of `value` (shape `shape`, type `type`); shape-preserving.
  // The tensorized SCAN lowering reverses before and after its forward
  // Hillis-Steele fold to serve a `reverse` row, the same
  // reverse-fold-reverse identity the native CUDA/CPU prefix scan applies.
  std::string reverseAxis(const std::string& value, const std::vector<LongType>& shape, DataType type, size_t axis) {
    const std::string reversed = fresh();
    (*body) << "    " << reversed << " = \"stablehlo.reverse\"(" << value << ") <{dimensions = array<i64: " << axis
            << ">}> : (" << stableHloTensorType(shape, type) << ") -> " << stableHloTensorType(shape, type) << "\n";
    remember(reversed, shape, type);
    return reversed;
  }

  // ScanStageHooks.h's serial-scan provider (scan_stage::tensorized::HasSequentialScanAxis and
  // HasSequentialAffineScanAxis): a floating line folds ONE ELEMENT AT A TIME in native prefix.cpp's order, as a
  // stablehlo.while over the scanned axis with one position per trip. A Hillis-Steele round sequence regroups the line
  // and stablehlo.reduce_window is a tree, so neither is that fold; the loop is exact and O(n) on every device PJRT
  // targets, hence the lane always answers true. `sequentialScanAxis` is native's identity-seeded ADD / MUL prefix
  // (exclusive: the value before the position's own element; reverse: from the last position down); the AFFINE
  // recurrence S[0] = b[0], S[k] = a[k] * S[k-1] + b[k] runs forward over operands the hook has already lagged and, for a
  // reverse row, flipped. Defined out of line after stableHloLoop.
  bool scansSequentially() const { return true; }
  std::string sequentialScanAxis(const std::string& value, const std::vector<LongType>& shape, DataType type,
                                 size_t axis, kernelspec::ScanMonoid monoid, bool reverse, bool exclusive);
  std::string sequentialAffineScanAxis(const std::string& a, const std::string& b, const std::vector<LongType>& shape,
                                       DataType type, size_t axis);
  // TokenTensorPrograms.h's ordered sorts (token_tensor::HasTokenSorts): sortAxis orders every line of `axis` ascending,
  // or largest first when `descending`, NaN the greatest value; sortPairsAxis permutes `payload` by one stable ascending
  // sort of `keys`, a tied key keeping its input order. Both are emitStableHloOrderSort's one stable stablehlo.sort (each
  // operand in its own recorded type). Defined out of line after it.
  std::string sortAxis(const std::string& value, const std::vector<LongType>& shape, DataType type, size_t axis,
                       bool descending);
  std::pair<std::string, std::string> sortPairsAxis(const std::string& keys, const std::string& payload,
                                                    const std::vector<LongType>& shape, DataType keyType,
                                                    DataType payloadType, size_t axis);

  // offset + Σ scales[i]·rounds[i] (TensorTokenArgs::at's affine), as a fresh
  // tensor<i32> scalar SSA value. Shared by CHUNK, POSITIONS and BELOW.
  std::string affinePosition(const std::vector<std::string>& rounds, const std::vector<LongType>& scales,
                             LongType offset) {
    const std::string scalarType = stableHloTensorType({}, positionType);
    const std::string offsetConst = fresh();
    (*body) << "    " << offsetConst << " = stablehlo.constant dense<" << offset << "> : " << scalarType << "\n";
    std::string result = offsetConst;
    for (size_t i = 0; i < rounds.size(); ++i) {
      const LongType scale = i < scales.size() ? scales[i] : 0;
      if (scale == 0) continue;
      std::string term = rounds[i];
      if (scale != 1) {
        const std::string scaleConst = fresh();
        (*body) << "    " << scaleConst << " = stablehlo.constant dense<" << scale << "> : " << scalarType << "\n";
        const std::string product = fresh();
        (*body) << "    " << product << " = stablehlo.multiply " << term << ", " << scaleConst << " : " << scalarType
                << "\n";
        term = product;
      }
      const std::string sum = fresh();
      (*body) << "    " << sum << " = stablehlo.add " << result << ", " << term << " : " << scalarType << "\n";
      result = sum;
    }
    return result;
  }

  // ADR-0141 (EmissionProbe.h): runs kernelspec::emitDispatch -- the
  // SAME generic entry emitDispatches() reaches for one member, never a
  // parallel hand-written imitation of it -- for one already-admitted row,
  // into a disposable local StableHloLane and a disposable
  // std::ostringstream body it never hands to a PJRT client or a device.
  // This lane never builds MLIR IR and has no verifier of its own (it emits
  // textual stablehlo.* assembly fragments, consumed whole by the external
  // PJRT compiler, never parsed back in-process): the probe's only check is
  // that the real statement bodies run to completion without throwing --
  // the same "run the generator alone, no compilation" contract
  // EmissionProbe.h documents for NVRTC/PTX source generation. Out of line,
  // after this struct and every statement definition, next to
  // emitDispatches.
  kernelspec::ProbeResult probeEmission(const kernelspec::KernelLane<StableHloLane>& tables,
                                        const kernelspec::RowDispatch& dispatch);

  // Track B (whole-lane per-position design, §3.2): the generic mapped-call hook every
  // HasMappedProgramCall<Lane> lane supplies (KernelTemplates.h). stableHloKernelLane() registers
  // only TRANSLATE-route ORDER/1 mappings (stableHloOrderApiMappings below), so this lane never
  // receives a DELEGATE call. Out of line, next to stableHloOrderApiMappings, after this struct.
  std::vector<Value> emitMappedCall(const kernelspec::ResolvedProgramCall& call, const std::vector<Value>& operands);
};

using Args = kernelspec::ExprStatementArgs<std::string>;
using TensorArgs = TensorTokenArgs<std::string>;

// The typed-plan cross-check (KernelExprEmitter.h's requireHeldValueType) judges this lane's value of every node
// against the plan's held type, and a lane without exprValueType is neither checked nor asked: the cross-check being
// live for this lane is a build-time fact.
static_assert(kernelspec::detail::LaneHeldValueTypes<StableHloLane>::value,
              "StableHloLane must answer exprValueType: the typed-plan cross-check reads it after every node");

// ── expression nodes ────────────────────────────────────────────────────────

// The element type a statement gives the value of `args`' node: BOOL for a truth value, otherwise the type the typed
// plan holds the node in (ExprStatementArgs::held, ADR-0161), which is the lane's bound compute type where the plan
// states none. Operands reach a statement in the types the plan reads them in (emitStableHloNodePolicy), so the
// statement emits and records this one type for its result.
DataType resultTypeOf(const StableHloLane& lane, const Args& args) {
  if (args.booleanResult) return BOOL;
  return args.held != UNKNOWN ? args.held : lane.compute;
}

// The type operand `slot` of `args`' node holds when the statement reads it: the plan's, the lane's compute type
// where the plan states none.
DataType operandTypeOf(const StableHloLane& lane, const Args& args, int slot) {
  return args.operandTypeOf(slot) != UNKNOWN ? args.operandTypeOf(slot) : lane.compute;
}

// An input is the value its caller bound, in the type that value holds. A scoped input (computeType) is held in its
// scope's precision, which is the type the plan holds it in; a raw predicate and a truth value keep the type they
// were bound in. A bound value no statement recorded is recorded in the type the plan holds it in: the declared one,
// else the compute type the walk assumes of an input nothing declares.
std::string emitInput(StableHloLane& lane, const Args& args) {
  const std::string bound = lane.inputs[static_cast<size_t>(args.node.index)];
  const auto found = lane.valueInfo.find(bound);
  if (found == lane.valueInfo.end()) {
    lane.remember(bound, lane.space, resultTypeOf(lane, args));
    return bound;
  }
  if (args.node.computeType == UNKNOWN || args.rawTruthiness != UNKNOWN || args.booleanResult) return bound;
  const std::vector<LongType> shape = found->second.shape;
  const DataType from = found->second.type;
  return lane.convertShaped(bound, shape, from, args.held);
}

// SIGNED/UNSIGNED/FLOAT: StableHLO's own compare_type categories. BOOL (i1)
// has no sign-bit semantics to distinguish; this lane classes it alongside
// the other unsigned-bit-width integers, matching their "no sign" treatment.
const char* stableHloComparisonType(DataType type) {
  // The signed/unsigned/float class is ElementTypeTable's (ADR-0154), not a
  // locally re-derived case list: comparesUnsigned() already states BOOL's
  // "no sign" treatment alongside the unsigned integers.
  const kernelspec::ElementTypeInfo& info = kernelspec::elementTypeInfo(type);
  if (info.isInteger() && !info.isUnsignedInteger()) return "SIGNED";
  if (info.comparesUnsigned()) return "UNSIGNED";
  return "FLOAT";
}

// `value` formatted for a `dense<>` literal of element type `type`: exact
// for BOOL/integers (every literal rebuilt this way is truthy()'s authored
// zero, KernelSpecOpTable.cpp, or an admitted SCALAR_PARAM/CONST_F -- never
// a value needing a fractional part in an integer target), floatLiteral's
// existing float-category formatting otherwise.
std::string literalText(double value, DataType type) {
  if (type == BOOL) return value != 0.0 ? "true" : "false";
  // Integer-or-float and signedness are ElementTypeTable's (ADR-0154), not a
  // locally re-derived case list.
  const kernelspec::ElementTypeInfo& info = kernelspec::elementTypeInfo(type);
  if (info.isInteger()) {
    return info.isUnsignedInteger() ? StableHloLane::intLiteralText<uint64_t>(static_cast<uint64_t>(value))
                                     : StableHloLane::intLiteralText<int64_t>(static_cast<int64_t>(value));
  }
  return floatLiteral(value, type);
}

// Same rendering as literalText, but the integer branch derives its bit
// pattern through ReduceContract.h's integralConstantBits rather than a
// direct static_cast<intN_t>(value): that cast is UB once value is a
// reduction sentinel outside the target width's range (e.g. +-inf), the
// same hazard already fixed centrally for the walk's own literal.bits.
// Used only by the CONST_F/SCALAR_PARAM statement and the FILL token below,
// which the resolved ExprLiteral feeds through literal.value -- never by
// StableHloConversionLane's constant()/bitsConstant(), whose own callers
// pass an explicit type outside any ExprStatementArgs.
std::string literalTextSafe(double value, DataType type) {
  if (type == BOOL) return value != 0.0 ? "true" : "false";
  const kernelspec::ElementTypeInfo& info = kernelspec::elementTypeInfo(type);
  if (!info.isInteger()) return floatLiteral(value, type);
  const uint64_t bits = kernelspec::integralConstantBits(value, type);
  return info.isUnsignedInteger() ? StableHloLane::intLiteralText<uint64_t>(bits)
                                   : StableHloLane::intLiteralText<int64_t>(static_cast<int64_t>(bits));
}

// The word machine of the DOUBLE legalization (TypeLegalization::FP64_SOFT_EXACT, ADR-0184): the Prims of
// kernelspec/SoftFloat64.h over this lane's text. A word is a ui64 tensor of `shape`, a boolean an i1 tensor of it, each
// named by its SSA value (the lane's valueInfo records which); every primitive is one stablehlo integer, bitwise,
// compare or select op over the whole tensor, so a soft binary64 operation is a straight run of them over the row's
// whole space and no float instruction executes for a DOUBLE value. The loops are fixed-trip and carry words only: one
// of at most 64 rounds (63 division rounds, 56 square-root rounds) is unrolled, a longer one (the 191 and 234 rounds of
// the fmod and remainder reductions of SoftFloat64Math.h) is this lane's stablehlo.while over the carried tensors
// (StableHloLane::tensorizedLoop), so the module holds its body once. Every shift amount the algorithms pass is in
// [0, 63], and every RemU divisor is nonzero.
class StableHloWordPrims {
 public:
  using Value = std::string;

  StableHloWordPrims(StableHloLane& lane, std::vector<LongType> shape) : lane_(&lane), shape_(std::move(shape)) {}

  Value c(uint64_t bits) const { return emitConstant(std::to_string(bits), UINT64); }
  Value bConst(bool value) const { return emitConstant(value ? "true" : "false", BOOL); }

  Value Add(const Value& a, const Value& b) const { return emitWord("add", a, b); }
  Value Sub(const Value& a, const Value& b) const { return emitWord("subtract", a, b); }
  Value Mul(const Value& a, const Value& b) const { return emitWord("multiply", a, b); }
  Value RemU(const Value& a, const Value& b) const { return emitWord("remainder", a, b); }
  Value And(const Value& a, const Value& b) const { return emitWord("and", a, b); }
  Value Or(const Value& a, const Value& b) const { return emitWord("or", a, b); }
  Value Xor(const Value& a, const Value& b) const { return emitWord("xor", a, b); }
  Value Shl(const Value& a, const Value& amount) const { return emitWord("shift_left", a, amount); }
  Value Shru(const Value& a, const Value& amount) const { return emitWord("shift_right_logical", a, amount); }
  // The arithmetic shift from logical ones: the sign word (all ones for a negative a) fills exactly the `amount` high
  // bits a logical shift leaves clear, so the ui64 tensor needs no signed shift op.
  Value Shrs(const Value& a, const Value& amount) const {
    const Value all = c(~uint64_t{0});
    const Value negative = Sub(c(0), Shru(a, c(63)));
    return Or(Shru(a, amount), And(negative, Xor(Shru(all, amount), all)));
  }

  Value Eq(const Value& a, const Value& b) const { return emitCompare("EQ", a, b); }
  Value Ne(const Value& a, const Value& b) const { return emitCompare("NE", a, b); }
  Value Ult(const Value& a, const Value& b) const { return emitCompare("LT", a, b); }
  Value Ugt(const Value& a, const Value& b) const { return emitCompare("GT", a, b); }
  Value Uge(const Value& a, const Value& b) const { return emitCompare("GE", a, b); }
  // A signed compare is the unsigned one over the operands with the sign bit flipped.
  Value Slt(const Value& a, const Value& b) const { return emitSignedCompare("LT", a, b); }
  Value Sle(const Value& a, const Value& b) const { return emitSignedCompare("LE", a, b); }
  Value Sgt(const Value& a, const Value& b) const { return emitSignedCompare("GT", a, b); }
  Value Sge(const Value& a, const Value& b) const { return emitSignedCompare("GE", a, b); }

  Value Sel(const Value& condition, const Value& whenTrue, const Value& whenFalse) const {
    const DataType type = lane_->typeOfValue(whenTrue) == BOOL ? BOOL : UINT64;
    return emitOp("stablehlo.select " + condition + ", " + whenTrue + ", " + whenFalse + " : " +
                      stableHloTensorType(shape_, BOOL) + ", " + stableHloTensorType(shape_, type),
                  type);
  }
  Value bAnd(const Value& a, const Value& b) const {
    return emitOp("stablehlo.and " + a + ", " + b + " : " + stableHloTensorType(shape_, BOOL), BOOL);
  }
  Value bOr(const Value& a, const Value& b) const {
    return emitOp("stablehlo.or " + a + ", " + b + " : " + stableHloTensorType(shape_, BOOL), BOOL);
  }
  Value bNot(const Value& a) const { return emitOp("stablehlo.not " + a + " : " + stableHloTensorType(shape_, BOOL), BOOL); }

  // The most rounds a loop is unrolled to: the division and square-root loops; the reductions of fmod and remainder run
  // as a stablehlo.while
  static constexpr int64_t kUnrolledRounds = 64;

  std::vector<Value> loop(int64_t trips, const std::vector<Value>& inits,
                          const std::function<std::vector<Value>(const std::vector<Value>&)>& body) const {
    if (trips <= kUnrolledRounds) return kernelspec::unrolledLoop<Value>(trips, inits, body);
    return lane_->tensorizedLoop(trips, inits, [&body](const std::vector<Value>& carried, const Value&) {
      return body(carried);
    });
  }

 private:
  Value emitOp(const std::string& text, DataType type) const {
    const Value output = lane_->fresh();
    (*lane_->body) << "    " << output << " = " << text << "\n";
    lane_->remember(output, shape_, type);
    return output;
  }
  Value emitConstant(const std::string& literal, DataType type) const {
    return emitOp("stablehlo.constant dense<" + literal + "> : " + stableHloTensorType(shape_, type), type);
  }
  Value emitWord(const char* opcode, const Value& a, const Value& b) const {
    return emitOp(std::string("stablehlo.") + opcode + " " + a + ", " + b + " : " + stableHloTensorType(shape_, UINT64),
                  UINT64);
  }
  Value emitCompare(const char* direction, const Value& a, const Value& b) const {
    const std::string word = stableHloTensorType(shape_, UINT64);
    return emitOp("\"stablehlo.compare\"(" + a + ", " + b + ") <{compare_type = #stablehlo<comparison_type UNSIGNED>, "
                  "comparison_direction = #stablehlo<comparison_direction " + direction + ">}> : (" + word + ", " + word +
                      ") -> " + stableHloTensorType(shape_, BOOL),
                  BOOL);
  }
  Value emitSignedCompare(const char* direction, const Value& a, const Value& b) const {
    const Value bias = c(uint64_t{1} << 63);
    return emitCompare(direction, Xor(a, bias), Xor(b, bias));
  }

  StableHloLane* lane_;
  std::vector<LongType> shape_;
};

using StableHloSoft = kernelspec::SoftFloat64<StableHloWordPrims>;
using StableHloSoftMath = kernelspec::SoftFloat64Math<StableHloWordPrims>;

// The binary format whose bit pattern a float type is (the soft binary64's extend / narrow take it) and the unsigned
// type that holds that pattern.
kernelspec::SoftFloatFormat softFormatOf(DataType type) {
  switch (type) {
    case FLOAT32: return kernelspec::kSoftF32;
    case HALF: return kernelspec::kSoftF16;
    case BFLOAT16: return kernelspec::kSoftBF16;
    default: break;
  }
  const std::string message = "StableHloKernelExprEmitter: " + DataTypeUtils::asString(type) +
                              " has no binary format the soft binary64 converts to or from";
  THROW_EXCEPTION(message.c_str());
  return kernelspec::kSoftF32;
}

DataType patternTypeOf(DataType type) { return type == FLOAT32 ? UINT32 : UINT16; }

// The soft predicate of a comparison ExprOp: the ordered ones false on NaN, NE true on NaN (stablehlo.compare's FLOAT
// NE, IEEE compareQuietNotEqual), exactly the predicate the native comparison of two doubles answers.
kernelspec::SoftFloatPredicate softPredicateOf(ExprOp op) {
  switch (op) {
    case ExprOp::CMP_LT: return kernelspec::SoftFloatPredicate::OLT;
    case ExprOp::CMP_LE: return kernelspec::SoftFloatPredicate::OLE;
    case ExprOp::CMP_GT: return kernelspec::SoftFloatPredicate::OGT;
    case ExprOp::CMP_GE: return kernelspec::SoftFloatPredicate::OGE;
    case ExprOp::CMP_EQ: return kernelspec::SoftFloatPredicate::OEQ;
    case ExprOp::CMP_NE: return kernelspec::SoftFloatPredicate::UNE;
    default: break;
  }
  THROW_EXCEPTION("StableHloKernelExprEmitter: a DOUBLE comparison needs a comparison op");
  return kernelspec::SoftFloatPredicate::UNE;
}

// A DOUBLE arithmetic or rounding statement: `a` (and `b` for the binary ones) are DOUBLE patterns, the result is the
// soft binary64 operation's pattern, recorded as the DOUBLE the plan reads. IEEE addition, subtraction, multiplication,
// division, square root and the roundings are correctly rounded, so the result is the one a native double computes
// without contraction, bit for bit; fmod is exact too (SoftFloat64Math.h), the remainder x - trunc(x / y) * y with no
// rounding. An op with no soft evaluation here declines through the emission probe.
std::string stableHloSoftArithmetic(StableHloLane& lane, ExprOp op, const std::string& a, const std::string* b) {
  const std::vector<LongType> shape = lane.shapeOf(a);
  StableHloSoftMath soft(lane, shape);
  using Rounding = kernelspec::SoftFloatRounding;
  std::string result;
  switch (op) {
    case ExprOp::ADD: result = soft.add(a, *b); break;
    case ExprOp::SUB: result = soft.sub(a, *b); break;
    case ExprOp::MUL: result = soft.mul(a, *b); break;
    case ExprOp::DIV: result = soft.div(a, *b); break;
    case ExprOp::FMOD: result = soft.fmod(a, *b); break;
    case ExprOp::NEG: result = soft.negf(a); break;
    case ExprOp::ABS: result = soft.absf(a); break;
    case ExprOp::SQRT: result = soft.sqrt(a); break;
    case ExprOp::FLOOR: result = soft.roundIntegral(a, Rounding::FLOOR); break;
    case ExprOp::CEIL: result = soft.roundIntegral(a, Rounding::CEIL); break;
    case ExprOp::ROUND: result = soft.roundIntegral(a, Rounding::ROUND_AWAY); break;
    case ExprOp::RINT: result = soft.roundIntegral(a, Rounding::ROUND_EVEN); break;
    case ExprOp::TRUNC: result = soft.roundIntegral(a, Rounding::TRUNC); break;
    default: {
      const std::string message = std::string("StableHloKernelExprEmitter: ") + kernelspec::exprOpName(op) +
                                  " of a DOUBLE has no exact soft binary64 evaluation in this lane";
      THROW_EXCEPTION(message.c_str());
    }
  }
  lane.remember(result, shape, DOUBLE);
  return result;
}

// A DOUBLE comparison: the boolean the native comparison of the two doubles answers, from their patterns.
std::string stableHloSoftCompare(StableHloLane& lane, ExprOp op, const std::string& a, const std::string& b) {
  const std::vector<LongType> shape = lane.shapeOf(a);
  StableHloSoft soft(lane, shape);
  const std::string result = soft.compare(softPredicateOf(op), a, b);
  lane.remember(result, shape, BOOL);
  return result;
}

// The ops whose DOUBLE value has no exact soft binary64 evaluation in this lane: the elementary functions its modules
// evaluate with the library behind PJRT (TranscendentalEvaluator::XLA_TPU, FLOAT32 / HALF / BFLOAT16 only -- there is
// no declared bound for a DOUBLE output, so none is spent on one). A row reaching one at DOUBLE declines at admission
// (admitStableHloNodePolicy), so the planner runs it native; no FLOAT32 stand-in ever computes it. FMOD is not among
// them: its exact soft reduction is SoftFloat64Math::fmod, and REMAINDER composes over it.
bool stableHloDoubleLacksEvaluation(ExprOp op) {
  switch (op) {
    case ExprOp::EXP:
    case ExprOp::LOG:
    case ExprOp::EXPM1:
    case ExprOp::LOG1P:
    case ExprOp::TANH:
    case ExprOp::SIN:
    case ExprOp::COS:
    case ExprOp::TAN:
    case ExprOp::POW:
    case ExprOp::ATAN2: return true;
    default: return false;
  }
}

// The ConversionLane (kernelspec/ConversionCompositions.h) of this lane: the
// nine primitives as StableHLO ops over tensors of `shape`, so conversions and
// the INTEGRAL DIV / SHL / SHR run the central compositions (ADR-0154).
// stablehlo.compare's FLOAT NE is IEEE compareQuietNotEqual (true on NaN), the
// ordered ones false on NaN, exactly the primitive contract.
struct StableHloConversionLane {
  StableHloLane& lane;
  std::vector<LongType> shape;

  std::string emitConstant(const std::string& literal, DataType type) const {
    const std::string output = lane.fresh();
    (*lane.body) << "    " << output << " = stablehlo.constant dense<" << literal << "> : " << stableHloTensorType(shape, type)
                 << "\n";
    lane.remember(output, shape, type);
    return output;
  }
  std::string emitOp(const std::string& text, DataType type) const {
    const std::string output = lane.fresh();
    (*lane.body) << "    " << output << " = " << text << "\n";
    lane.remember(output, shape, type);
    return output;
  }

  std::string constant(double value, DataType type) const { return emitConstant(literalText(value, type), type); }

  std::string bitsConstant(uint64_t bits, DataType type) const {
    const kernelspec::ElementTypeInfo& info = kernelspec::elementTypeInfo(type);
    const int width = info.storageBits;
    const uint64_t masked = width >= 64 ? bits : (bits & ((uint64_t{1} << width) - 1));
    std::ostringstream literal;
    if (info.isFloat()) {
      literal << "0x" << std::uppercase << std::hex << std::setw(width / 4) << std::setfill('0') << masked;
    } else if (info.isUnsignedInteger() || info.isBool()) {
      literal << masked;
    } else {
      // Sign-extend the width's bits: an iN literal is a signed decimal.
      const uint64_t sign = width >= 64 ? 0 : (uint64_t{1} << (width - 1));
      const int64_t extended = width >= 64 ? static_cast<int64_t>(masked)
                                           : static_cast<int64_t>((masked ^ sign)) - static_cast<int64_t>(sign);
      literal << extended;
    }
    return emitConstant(literal.str(), type);
  }

  std::string convert(const std::string& x, DataType from, DataType to) const {
    // A DOUBLE spells like a UINT64 but is a float: its conversions are numeric (the soft binary64's), never the
    // same bytes under another name.
    if (from != DOUBLE && to != DOUBLE && stableHloElementType(from) == stableHloElementType(to)) return x;
    return lane.rawConvert(x, shape, from, to);
  }

  std::string bitcast(const std::string& x, DataType from, DataType to) const {
    if (stableHloElementType(from) == stableHloElementType(to)) return x;
    return emitOp("stablehlo.bitcast_convert " + x + " : (" + stableHloTensorType(shape, from) + ") -> " +
                      stableHloTensorType(shape, to),
                  to);
  }

  std::string unary(ExprOp op, const std::string& x, DataType type) const {
    if (type == DOUBLE) return stableHloSoftArithmetic(lane, op, x, nullptr);
    // An unsigned integer is its own magnitude, and stablehlo.abs takes no unsigned element type.
    if (op == ExprOp::ABS && kernelspec::elementTypeInfo(type).isUnsignedInteger()) return x;
    const char* opcode = op == ExprOp::NEG ? "negate" : op == ExprOp::ABS ? "abs" : op == ExprOp::FLOOR ? "floor" : nullptr;
    if (opcode == nullptr) kernelspec::conversion_detail::throwConversion("StableHloConversionLane: unsupported unary");
    return emitOp(std::string("stablehlo.") + opcode + " " + x + " : " + stableHloTensorType(shape, type), type);
  }

  std::string binary(ExprOp op, const std::string& a, const std::string& b, DataType type) const {
    if (type == DOUBLE) return stableHloSoftArithmetic(lane, op, a, &b);
    const kernelspec::ElementTypeInfo& info = kernelspec::elementTypeInfo(type);
    const char* opcode = nullptr;
    switch (op) {
      case ExprOp::ADD: opcode = "add"; break;
      case ExprOp::SUB: opcode = "subtract"; break;
      case ExprOp::MUL: opcode = "multiply"; break;
      case ExprOp::DIV: opcode = "divide"; break;
      case ExprOp::BIT_AND: opcode = "and"; break;
      case ExprOp::BIT_OR: opcode = "or"; break;
      case ExprOp::SHL: opcode = "shift_left"; break;
      case ExprOp::SHR: opcode = info.isSigned() ? "shift_right_arithmetic" : "shift_right_logical"; break;
      default: kernelspec::conversion_detail::throwConversion("StableHloConversionLane: unsupported binary"); break;
    }
    return emitOp(std::string("stablehlo.") + opcode + " " + a + ", " + b + " : " + stableHloTensorType(shape, type), type);
  }

  std::string compare(ExprOp op, const std::string& a, const std::string& b, DataType type) const {
    if (type == DOUBLE) return stableHloSoftCompare(lane, op, a, b);
    const std::string typeText = stableHloTensorType(shape, type);
    return emitOp("\"stablehlo.compare\"(" + a + ", " + b + ") <{compare_type = #stablehlo<comparison_type " +
                      stableHloComparisonType(type) +
                      ">, comparison_direction = #stablehlo<comparison_direction " + compareDirection(op) + ">}> : (" +
                      typeText + ", " + typeText + ") -> " + stableHloTensorType(shape, BOOL),
                  BOOL);
  }

  std::string select(const std::string& p, const std::string& a, const std::string& b, DataType type) const {
    return emitOp("stablehlo.select " + p + ", " + a + ", " + b + " : " + stableHloTensorType(shape, BOOL) + ", " +
                      stableHloTensorType(shape, type),
                  type);
  }

  std::string logical(ExprOp op, const std::string& a, const std::string& b) const {
    if (op != ExprOp::AND && op != ExprOp::OR)
      kernelspec::conversion_detail::throwConversion("StableHloConversionLane: logical supports AND / OR only");
    return emitOp(std::string("stablehlo.") + (op == ExprOp::AND ? "and" : "or") + " " + a + ", " + b + " : " +
                      stableHloTensorType(shape, BOOL),
                  BOOL);
  }
};

// The soft binary64 conversions (ADR-0184, kernelspec/SoftFloat64.h): `value` of `shape`, held as `from`, as `to`,
// either of which is DOUBLE. Into a DOUBLE: a float's pattern is widened to a word and extended exactly; an integer
// is taken as a 64-bit word (sign- or zero-extended by its own signedness) and converted round-to-nearest-even; a BOOL
// is 0.0 or 1.0. Out of a DOUBLE: a float is the pattern rounded once to its format (the central compositions add the
// canonical NaN and the round-to-odd stage where native narrows through FLOAT32); an integer is the truncated value,
// NaN 0 and out-of-range saturating, whose low bits are the narrower type; a BOOL is `value != 0` (NaN true). The
// result is recorded as `to`.
std::string stableHloSoftConvert(StableHloLane& lane, const std::string& value, const std::vector<LongType>& shape,
                                 DataType from, DataType to) {
  if (from == to) return value;
  StableHloConversionLane m{lane, shape};
  StableHloSoft soft(lane, shape);
  const kernelspec::ElementTypeInfo& source = kernelspec::elementTypeInfo(from);
  const kernelspec::ElementTypeInfo& target = kernelspec::elementTypeInfo(to);
  std::string result;
  if (to == DOUBLE) {
    if (from == BOOL) {
      result = soft.Sel(value, soft.c(StableHloSoft::kOneBits), soft.c(0));
    } else if (source.isFloat()) {
      const kernelspec::SoftFloatFormat format = softFormatOf(from);
      const DataType pattern = patternTypeOf(from);
      result = soft.extend(lane.rawConvert(m.bitcast(value, from, pattern), shape, pattern, UINT64), format);
    } else if (source.isInteger()) {
      std::string word = value;
      if (source.isSigned()) {
        word = m.bitcast(from == INT64 ? value : lane.rawConvert(value, shape, from, INT64), INT64, UINT64);
      } else if (from != UINT64) {
        word = lane.rawConvert(value, shape, from, UINT64);
      }
      result = soft.fromInteger(word, source.isSigned());
    } else {
      const std::string message = "StableHloKernelExprEmitter: no soft binary64 conversion from " +
                                  DataTypeUtils::asString(from) + " to DOUBLE";
      THROW_EXCEPTION(message.c_str());
    }
  } else if (to == BOOL) {
    result = soft.compare(kernelspec::SoftFloatPredicate::UNE, value, soft.c(0));
  } else if (target.isFloat()) {
    const DataType pattern = patternTypeOf(to);
    result = m.bitcast(lane.rawConvert(soft.narrow(value, softFormatOf(to)), shape, UINT64, pattern), pattern, to);
  } else if (target.isInteger()) {
    const std::string word = soft.toInteger(value, target.storageBits, target.isSigned());
    result = to == UINT64 ? word : to == INT64 ? m.bitcast(word, UINT64, INT64) : lane.rawConvert(word, shape, UINT64, to);
  } else {
    const std::string message = "StableHloKernelExprEmitter: no soft binary64 conversion from DOUBLE to " +
                                DataTypeUtils::asString(to);
    THROW_EXCEPTION(message.c_str());
  }
  lane.remember(result, shape, to);
  return result;
}

std::string StableHloLane::convertShaped(const std::string& value, const std::vector<LongType>& shape, DataType from,
                                         DataType to) {
  if (from == to) return value;
  std::string converted;
  StableHloConversionLane m{*this, shape};
  if (isFp8Format(from) || isFp8Format(to)) {
    // An FP8 value is its UINT8 code (TypeLegalization::FP8_WIDEN_NARROW), so every conversion from or to one --
    // BOOL's truth included -- is the central byte-held FP8 composition (ConversionCompositions.h: round to nearest
    // even, E4M3FN saturating, canonical NaN), never stablehlo.convert and never the spelling shortcut below (a code
    // and a UINT8 share the ui8 spelling).
    if (to == BOOL) {
      converted = kernelspec::composeFp8Truth(m, value);
    } else if (from == BOOL) {
      converted = kernelspec::composeBoolToFp8Bits(m, value, to);
    } else if (isFp8Format(to)) {
      converted = kernelspec::composeToFp8Bits(m, value, from, to);
    } else {
      converted = kernelspec::composeFromFp8Bits(m, value, from, to);
    }
  } else if (from != DOUBLE && to != DOUBLE && stableHloElementType(from) == stableHloElementType(to)) {
    // The same spelling is the same bytes, except a DOUBLE (a float in a ui64 tensor): its conversions are values.
    return value;
  } else {
    switch (kernelspec::conversionRuleOf(from, to)) {
      // Plain stablehlo.convert leaves float -> int overflow implementation-
      // defined, so the saturating rule is the composition.
      case kernelspec::ConversionRule::SATURATING_FLOAT_TO_INT:
        converted = kernelspec::composeSaturatingFloatToInt(m, value, from, to);
        break;
      // The one central float conversion (composeFloatConversion, ADR-0154): a
      // narrowing rounds once with every NaN the target's canonical bits;
      // stablehlo.convert leaves a widened NaN's payload to the device, and a
      // HALF NaN widens to its one canonical NaN.
      case kernelspec::ConversionRule::FLOAT_NARROW:
      case kernelspec::ConversionRule::FLOAT_WIDEN:
        converted = kernelspec::composeFloatConversion(m, value, from, to);
        break;
      // A 32/64-bit integer into BFLOAT16 rounds to odd in FLOAT32 first.
      case kernelspec::ConversionRule::INTEGER_TO_FLOAT:
        converted = kernelspec::composeIntegerToFloat(m, value, from, to);
        break;
      case kernelspec::ConversionRule::UNDEFINED:
      case kernelspec::ConversionRule::FP8_NARROW: {
        const std::string reason = kernelspec::conversionRejection(from, to, kStableHloConversionSupport, "StableHLO");
        THROW_EXCEPTION(reason.c_str());
        return {};
      }
      // IDENTITY, TO_BOOL (x != 0, NaN true), FROM_BOOL and INTEGER_WRAP are
      // stablehlo.convert's own semantics.
      default: converted = rawConvert(value, shape, from, to); break;
    }
  }
  // The conversion's result is a value of its own (never the operand), recorded as the type the plan reads it as.
  remember(converted, shape, to);
  return converted;
}

// A literal is materialized in the type the walk resolved for it (ExprLiteral::type): INT64 for a position carrier,
// whatever the row computes in, and otherwise the lane's compute type, which a scoped node's policy has rescoped.
std::string emitConstant(StableHloLane& lane, const Args& args) {
  const kernelspec::ExprLiteral& literal = args.resolvedLiteral();
  const DataType type = literal.positionCarrier ? literal.type : lane.compute;
  const std::string output = lane.fresh();
  (*lane.body) << "    " << output << " = stablehlo.constant dense<" << literalTextSafe(literal.value, type)
               << "> : " << stableHloTensorType(lane.space, type) << "\n";
  lane.remember(output, lane.space, type);
  return output;
}

// OUTPUT_COORD (ADR-0134): this lane is wholeSpace (every ExprGraph value already has the row's full output
// shape, `lane.computeType`), so the destination element's own coordinate along output axis `args.node.index`
// is exactly `stablehlo.iota dim = <axis> : computeType` -- the same instruction stableHloPositions/stableHloBelow/
// stableHloChunk already use at the TensorLaneTable level, with no broadcast/add afterward because OUTPUT_COORD
// wants the raw per-axis count, not an affine combination across axes. iota's result element type is whatever
// computeType's is, so this is an integer count under an integral row and already the float-converted coordinate
// under a float row -- no separate conversion step, matching the leaf's documented dual integral/float meaning.
// A negative index counts from the end (kernelspec::exprOutputCoordAxis against lane.space), so the iota's
// `dim` is always the resolved absolute axis and outputCoord(-1) reads the last axis at any rank.
// The type a count leaf (OUTPUT_COORD, OUTPUT_EXTENT) is held in: the integer the typed plan holds the node in
// (args.held; INT64 for a position under an integral row, typeExprWalk's position pass), so the count is never held in
// a narrower integer compute (an INT8 row's coordinate 300 is 300, as native's INT64 is); else the compute type (a
// float row's converted coordinate). Each consumer reads it in the plan's operand type (operandTypeOf).
DataType stableHloCountLeafType(const StableHloLane& lane, const Args& args) {
  if (args.held != UNKNOWN && kernelspec::elementTypeInfo(args.held).isInteger()) return args.held;
  return lane.compute;
}

std::string emitOutputCoord(StableHloLane& lane, const Args& args) {
  const int axis = kernelspec::exprOutputCoordAxis(args.node.index, lane.space.size());
  if (axis < 0) THROW_EXCEPTION("StableHloKernelExprEmitter: OUTPUT_COORD axis is outside the output's own rank");
  const DataType target = stableHloCountLeafType(lane, args);
  // A DOUBLE coordinate is the exact count converted: the iota counts in INT64 and the soft binary64 converts it
  // (a ui64 iota would be the count's bits, not the double it names).
  const DataType counted = target == DOUBLE ? lane.positionType : target;
  const std::string output = lane.fresh();
  (*lane.body) << "    " << output << " = stablehlo.iota dim = " << axis << " : "
               << stableHloTensorType(lane.space, counted) << "\n";
  lane.remember(output, lane.space, counted);
  return counted == target ? output : lane.convertShaped(output, lane.space, counted, target);
}

// OUTPUT_EXTENT: the extent of output axis `args.node.index` -- the bound the iota emitOutputCoord just above counts
// below, the same value for every element. This lane is wholeSpace and every shape is static in the module, so it is
// the constant of the call: one stablehlo.constant over the row's full output shape, in the compute type, spelled
// exactly as emitConstant spells a literal (literalTextSafe, so a DOUBLE is its ui64 pattern, which
// stableHloTensorType's carrier already types). A negative index counts from the end (kernelspec::exprOutputCoordAxis
// against lane.space, the shape OUTPUT_COORD resolves against), so outputExtent(-1) reads the last axis at any rank.
std::string emitOutputExtent(StableHloLane& lane, const Args& args) {
  const int axis = kernelspec::exprOutputCoordAxis(args.node.index, lane.space.size());
  if (axis < 0) THROW_EXCEPTION("StableHloKernelExprEmitter: OUTPUT_EXTENT axis is outside the output's own rank");
  const DataType target = stableHloCountLeafType(lane, args);
  const std::string output = lane.fresh();
  (*lane.body) << "    " << output << " = stablehlo.constant dense<"
               << literalTextSafe(static_cast<double>(lane.space[static_cast<size_t>(axis)]), target) << "> : "
               << stableHloTensorType(lane.space, target) << "\n";
  lane.remember(output, lane.space, target);
  return output;
}

// ExprOp::REDUCE_POSITION (ReduceContract.h's matchPositionProgram): KernelTemplates.h's foldStep binds
// lane.reduceFoldPosition for the duration of this pass's step .map() call, to the same e.positions()
// Value indexKeep's own index-pair fold already consumes for ARGMAX/ARGMIN on this lane (REDUCE is
// lane.expand(TensorOp::REDUCE) below, so this leaf is reached per-chunk exactly like CPU/Triton's own
// EXPAND-mode kexprReduceOrdinal, not built directly from stablehlo.iota the way OUTPUT_COORD above is)
// -- already a ready-to-use stablehlo SSA value, needing no further conversion here.
std::string emitReduceOrdinal(StableHloLane& lane, const Args&) {
  if (!lane.reduceFoldPosition.has_value())
    THROW_EXCEPTION("StableHloKernelExprEmitter: REDUCE_POSITION reached outside a REDUCE pass's own step");
  return *lane.reduceFoldPosition;
}

// ExprOp::INPUT_GATHER (ADR-0134/ADR-0141): args.gatherCoords gives one already-emitted runtime Value per axis
// of input `args.gatherInput`, lane.space-shaped, each in the type its own node holds (a computed coordinate in the
// compute type, a position in INT64). The row-major offset fold (and rank-0's "flat index 0" case) is KernelSpec's
// own TensorizedCarriedRegion::gather; this lane supplies only the flatten/gather primitives (tensorizedGather
// above) and the index-domain conversion below. Returns the gathered value in the input's own stored
// `operand.type`, recorded as such: emitExpr converts it to what the walk computes on (ExprGatherSources) and
// cross-checks the converted value against the plan.
std::string emitInputGather(StableHloLane& lane, const Args& args) {
  if (args.gatherCoords == nullptr)
    THROW_EXCEPTION("StableHloKernelExprEmitter: INPUT_GATHER reached with no gather coordinates bound");
  const auto& operand = lane.kernel.inputs.at(static_cast<size_t>(args.gatherInput));
  if (operand.shape.size() != args.gatherCoords->size())
    THROW_EXCEPTION("StableHloKernelExprEmitter: INPUT_GATHER coordinate count does not match input rank");
  const std::string& raw = lane.values.at(operand.id);
  std::vector<std::string> coordinates(args.gatherCoords->size());
  for (size_t axis = 0; axis < args.gatherCoords->size(); ++axis) {
    // A coordinate is an emitted node's value, which its statement recorded: its type is read, never assumed.
    const std::string& coordinate = (*args.gatherCoords)[axis];
    coordinates[axis] = lane.convertShaped(coordinate, lane.space, lane.typeOfValue(coordinate), lane.positionType);
  }
  const std::string result =
      kernelspec::TensorizedCarriedRegion<StableHloLane>(lane).gather(raw, operand.shape, operand.type, coordinates, lane.space);
  lane.remember(result, lane.space, operand.type);
  return result;
}

// A unary statement emits and records the type the plan holds the node in (resultTypeOf). A rounding of a value that
// holds no fraction is the value itself, and so is the magnitude of an unsigned integer.
std::string emitUnary(StableHloLane& lane, const Args& args) {
  const DataType type = resultTypeOf(lane, args);
  // A DOUBLE is computed exactly in integer arithmetic (StableHloSoft), never by a float op of this module.
  if (type == DOUBLE) return stableHloSoftArithmetic(lane, args.node.op, *args.a, nullptr);
  if (stableHloComparisonType(type) != std::string("FLOAT")) {
    switch (args.node.op) {
      case ExprOp::FLOOR:
      case ExprOp::CEIL:
      case ExprOp::ROUND:
      case ExprOp::RINT:
      case ExprOp::TRUNC: return *args.a;
      // stablehlo.abs takes no unsigned element type: an unsigned integer is its own magnitude.
      case ExprOp::ABS:
        if (kernelspec::elementTypeInfo(type).isUnsignedInteger()) return *args.a;
        break;
      default: break;
    }
  }
  const std::string output = lane.fresh();
  (*lane.body) << "    " << output << " = stablehlo." << unaryOpcode(args.node.op) << " " << *args.a << " : "
               << stableHloTensorType(lane.space, type) << "\n";
  lane.remember(output, lane.space, type);
  return lane.separate(output, args.booleanResult);
}

// A binary statement emits and records the type the plan holds the node in (resultTypeOf), which is the type both
// operands arrive in.
std::string emitBinary(StableHloLane& lane, const Args& args) {
  const DataType type = resultTypeOf(lane, args);
  // A DOUBLE is computed exactly in integer arithmetic (StableHloSoft): the correctly rounded sum, difference, product
  // and quotient of the two patterns, which no contraction can alter.
  if (type == DOUBLE) return stableHloSoftArithmetic(lane, args.node.op, *args.a, args.b);
  // The INTEGRAL contract (KernelExpr.h): x / 0 = 0 and MIN / -1 = MIN, where
  // stablehlo.divide leaves both implementation-defined; a shift count read
  // unsigned, a count of bits(T) or more giving 0 or the sign fill. Both are
  // the central compositions (ADR-0154).
  if (kernelspec::elementTypeInfo(type).isInteger() &&
      (args.node.op == ExprOp::DIV || args.node.op == ExprOp::SHL || args.node.op == ExprOp::SHR)) {
    StableHloConversionLane m{lane, lane.space};
    const std::string result =
        args.node.op == ExprOp::DIV
            ? kernelspec::composeIntegerQuotient(m, *args.a, *args.b, type)
            : kernelspec::composeIntegerShift(m, *args.a, *args.b, type, args.node.op == ExprOp::SHL);
    return lane.separate(result, args.booleanResult);
  }
  const std::string output = lane.fresh();
  const char* opcode = args.node.op == ExprOp::SHR
      ? (stableHloComparisonType(type) == std::string("SIGNED") ? "shift_right_arithmetic" : "shift_right_logical")
      : binaryOpcode(args.node.op);
  (*lane.body) << "    " << output << " = stablehlo." << opcode << " " << *args.a << ", "
               << *args.b << " : " << stableHloTensorType(lane.space, type) << "\n";
  lane.remember(output, lane.space, type);
  return lane.separate(output, args.booleanResult);
}

// Builds an authored literal in an arbitrary element `type` rather than
// `lane.computeType` -- used by emitTruth (below) to build the zero of
// truthy()'s compare in the type of the value it tests, parameterized by type.
std::string emitLiteralInType(StableHloLane& lane, double value, DataType type) {
  const std::string output = lane.fresh();
  (*lane.body) << "    " << output << " = stablehlo.constant dense<" << literalText(value, type) << "> : "
               << stableHloTensorType(lane.space, type) << "\n";
  lane.remember(output, lane.space, type);
  return output;
}

// Ordered IEEE comparisons: false on NaN except NE (stablehlo.compare's
// FLOAT NE is IEEE compareQuietNotEqual). Both operands arrive in the type the
// plan reads them in (operandTypeOf): a position operand is INT64 and compares
// signed, a value of a float walk compares as its float type, and an INTEGRAL
// row's value as its integer type with that type's own signedness
// (stableHloComparisonType, the element table's class). A raw (unwidened)
// selection predicate (KernelExprMapInput::rawTruthiness) only ever reaches
// ExprOp::TRUTH (emitTruth below): KernelSpec.cpp's validateSignature enforces
// that a predicateInputs operand is consumed by TRUTH and nothing else.
std::string emitCompare(StableHloLane& lane, const Args& args) {
  const std::string& a = *args.a;
  const std::string& b = *args.b;
  const DataType type = operandTypeOf(lane, args, 0);
  // A DOUBLE is compared exactly in integer arithmetic (StableHloSoft): the ordered IEEE relation over the two
  // ui64 patterns, the arm emitTruth already has. A raw stablehlo.compare here would carry a FLOAT compare_type
  // over the ui64 carrier (stableHloComparisonType has no DOUBLE class), wrong for negatives, +-0 and NaN.
  if (type == DOUBLE) return stableHloSoftCompare(lane, args.node.op, a, b);
  const std::string typeText = stableHloTensorType(lane.space, type);
  const std::string output = lane.fresh();
  (*lane.body) << "    " << output << " = \"stablehlo.compare\"(" << a << ", " << b
               << ") <{compare_type = #stablehlo<comparison_type " << stableHloComparisonType(type) << ">, "
                  "comparison_direction = #stablehlo<comparison_direction "
               << compareDirection(args.node.op) << ">}> : (" << typeText << ", " << typeText << ") -> "
               << lane.booleanType << "\n";
  lane.remember(output, lane.space, BOOL);
  return output;
}

// ExprOp::TRUTH (truthy(), KernelSpecOpTable.cpp): native truthiness of `a`,
// read in the type the plan holds it in (operandTypeOf): a raw (unwidened)
// selection predicate in its own storage type, any other value in its own
// type. KernelSpec.cpp's validateSignature permits exactly one consumer for a
// raw predicate: this statement.
// Mapped directly, never composed: a composed TRUTH would rebuild
// ne(a, 0.0) as a real CMP_NE node over the raw operand, which
// validateSignature rejects. stablehlo.compare requires both
// operands to share one declared type, so the zero is built in that type.
std::string emitTruth(StableHloLane& lane, const Args& args) {
  const std::string& a = *args.a;
  const DataType type = operandTypeOf(lane, args, 0);
  const std::string zero = emitLiteralInType(lane, 0.0, type);
  // A DOUBLE is truthy when it is not +-0.0 (NaN is): the soft NE against the pattern of zero.
  if (type == DOUBLE) return stableHloSoftCompare(lane, ExprOp::CMP_NE, a, zero);
  const std::string typeText = stableHloTensorType(lane.space, type);
  const std::string output = lane.fresh();
  (*lane.body) << "    " << output << " = \"stablehlo.compare\"(" << a << ", " << zero
               << ") <{compare_type = #stablehlo<comparison_type " << stableHloComparisonType(type) << ">, "
                  "comparison_direction = #stablehlo<comparison_direction "
               << compareDirection(ExprOp::CMP_NE) << ">}> : (" << typeText << ", " << typeText << ") -> "
               << lane.booleanType << "\n";
  lane.remember(output, lane.space, BOOL);
  return output;
}

// ExprOp::BITCAST: same-width bit reinterpretation (KernelExpr.h) --
// stablehlo.bitcast_convert, the same StableHLO primitive
// StableHloConversionLane::bitcast (above) uses for the ConversionLane
// compositions, reached here through the DSL. The operand arrives in the type
// the plan reads it in (operandTypeOf) and the result is the same-width value
// of the opposite kind of that type: the type the plan holds the node in
// (kspecBitcastResultType, ExprStatementArgs::held), recorded as such.
std::string emitBitcast(StableHloLane& lane, const Args& args) {
  const std::string& a = *args.a;
  const DataType from = operandTypeOf(lane, args, 0);
  const DataType to = args.held;
  if (to == UNKNOWN)
    THROW_EXCEPTION("StableHloKernelExprEmitter: BITCAST of a value with no same-width pattern of the opposite kind");
  // A DOUBLE is its 64-bit IEEE pattern (ADR-0184, stableHloCarrierType), so the reinterpretation to or from a 64-bit
  // integer is the bits it names: stablehlo.bitcast_convert over the ui64 word, and to or from UINT64 -- the same
  // spelling, the same bits -- an identity stablehlo.convert, so the result is a value of its own that the typed-plan
  // cross-check reads as the type the plan holds (one name cannot be recorded as both).
  const bool sameSpelling = stableHloElementType(from) == stableHloElementType(to);
  const std::string output = lane.fresh();
  (*lane.body) << "    " << output << (sameSpelling ? " = stablehlo.convert " : " = stablehlo.bitcast_convert ") << a
               << " : (" << stableHloTensorType(lane.space, from) << ") -> " << stableHloTensorType(lane.space, to)
               << "\n";
  lane.remember(output, lane.space, to);
  return lane.separate(output, args.booleanResult);
}

// ExprOp::CONVERT (ADR-0165 Decision 1, step 2): StableHloLane::convertShaped
// above -- the same conversionRuleOf-driven dispatch this lane's own
// explicit-cast path already runs (SATURATING_FLOAT_TO_INT / FLOAT_NARROW /
// INTEGER_TO_FLOAT through the shared compositions, everything else through
// stablehlo.convert) -- never a second conversion path of its own. `a`'s own
// type/shape are read from lane.valueInfo, where its statement recorded them.
std::string emitConvert(StableHloLane& lane, const Args& args) {
  const std::string& a = *args.a;
  const DataType to = kernelspec::exprConvertTarget(args.node);
  return lane.convertShaped(a, lane.shapeOf(a), lane.typeOfValue(a), to);
}

// select's types are its condition's, then its result's: the type the plan holds
// the node in (resultTypeOf), which both arms arrive in.
std::string emitSelect(StableHloLane& lane, const Args& args) {
  const DataType type = resultTypeOf(lane, args);
  const std::string output = lane.fresh();
  (*lane.body) << "    " << output << " = stablehlo.select " << *args.a << ", " << *args.b << ", " << *args.c
               << " : " << lane.booleanType << ", " << stableHloTensorType(lane.space, type) << "\n";
  lane.remember(output, lane.space, type);
  return output;
}

// STORAGE_ROUND (KernelExpr.h: round to the op's storage dtype, then return to compute dtype): the operand in the
// type the plan reads it in (operandTypeOf: its own held type, which a computeType scope or a gathered storage
// value makes other than the node's compute type), rounded once into the lane's storage and returned in the type
// the plan holds the node in (resultTypeOf): the node's own scope, else the walk's compute type. The round is the
// central composition over this lane's ConversionLane, whose DOUBLE arms are the soft binary64's (ADR-0184), so a
// DOUBLE operand, storage or scope rounds exactly as native does (an operand returned as it is, when the round
// changes nothing, keeps its own record unless the plan reads it as another type, which an identity conversion then
// carries).
std::string emitStorageRound(StableHloLane& lane, const Args& args) {
  const std::vector<LongType> shape = lane.shapeOf(*args.a);
  StableHloConversionLane m{lane, shape};
  const DataType resultType = resultTypeOf(lane, args);
  const std::string rounded =
      kernelspec::composeStorageRoundFrom(m, *args.a, operandTypeOf(lane, args, 0), lane.storage, resultType);
  if (rounded == *args.a) return lane.convertShaped(rounded, shape, lane.typeOfValue(rounded), resultType);
  lane.remember(rounded, shape, resultType);
  return rounded;
}

// This lane's FMA/contraction policy (LaneTableTraits::fmaPolicy), declared
// once here for both the registered trait (stableHloKernelLane) and the ADD/SUB
// admission below. The lane emits every ExprOp as its own stablehlo op and never
// pairs an fma itself, but the compiler behind PJRT (XLA's fusion and backend
// code generation) decides floating-point contraction of a multiply into an add
// on its own; the lane only pins a noContraction node, through
// stablehlo.optimization_barrier (StableHloLane::separate). Which product, if
// any, the target fuses into an unannotated sum is not the lane's to state.
constexpr kernelspec::NativeFmaPolicy kStableHloNativeFmaPolicy = kernelspec::NativeFmaPolicy::VENDOR_DECIDES;

// math/LogarithmCompositions.h's lane primitives as this lane's statements (ADR-0196), at binary32 (FLOAT32 tensors
// and ui32 words) or binary64 (the soft binary64's DOUBLE patterns, ADR-0184, and ui64 words). A value's kind is the
// type its statement recorded (StableHloLane::remember): bits / fromBits bitcast a FLOAT32 to its ui32 word and back,
// and are the identity at binary64, where a DOUBLE already is its ui64 pattern.
// No contraction: at binary32 every float add / sub / mul / div result passes through its own
// stablehlo.optimization_barrier, unconditionally (StableHloLane::separate barriers only under noContraction), so the
// compiler behind PJRT cannot fuse a product into a sum; at binary64 every float primitive is the soft binary64's
// integer arithmetic (stableHloSoftArithmetic), correctly rounded with nothing to contract.
struct StableHloLogarithmLane {
  using Value = std::string;
  StableHloConversionLane conv;
  int width;

  DataType real() const { return width == 64 ? DOUBLE : FLOAT32; }
  DataType word() const { return width == 64 ? UINT64 : UINT32; }
  DataType signedWord() const { return width == 64 ? INT64 : INT32; }
  DataType held(const std::string& x) const { return conv.lane.typeOfValue(x); }

  std::string c(double value) const {
    // The binary64 value is the DOUBLE's ui64 pattern; a binary32 constant is rounded once, as ScalarCompositionLane's.
    return width == 64 ? conv.bitsConstant(math::kernel::bitsOfDouble(value), UINT64)
                       : conv.bitsConstant(math::kernel::bitsOfFloat(static_cast<float>(value)), FLOAT32);
  }
  std::string cu(unsigned long long bits) const { return conv.bitsConstant(bits, word()); }
  std::string ci(long long value) const { return conv.bitsConstant(static_cast<uint64_t>(value), word()); }
  std::string bits(const std::string& x) const { return held(x) == real() ? conv.bitcast(x, real(), word()) : x; }
  std::string fromBits(const std::string& x) const { return held(x) == real() ? x : conv.bitcast(x, word(), real()); }
  std::string asSigned(const std::string& x) const { return conv.bitcast(x, word(), signedWord()); }

  std::string iand(const std::string& x, const std::string& y) const { return conv.binary(ExprOp::BIT_AND, x, y, word()); }
  std::string iadd(const std::string& x, const std::string& y) const { return conv.binary(ExprOp::ADD, x, y, word()); }
  std::string isub(const std::string& x, const std::string& y) const { return conv.binary(ExprOp::SUB, x, y, word()); }
  // An unsigned word shifts logically (shift_right_logical), a signed one arithmetically (StableHloConversionLane).
  std::string ishru(const std::string& x, const std::string& n) const { return conv.binary(ExprOp::SHR, x, n, word()); }
  std::string ishr(const std::string& x, const std::string& n) const {
    return conv.bitcast(conv.binary(ExprOp::SHR, asSigned(x), asSigned(n), signedWord()), signedWord(), word());
  }
  std::string iult(const std::string& x, const std::string& y) const { return conv.compare(ExprOp::CMP_LT, x, y, word()); }
  std::string islt(const std::string& x, const std::string& y) const {
    return conv.compare(ExprOp::CMP_LT, asSigned(x), asSigned(y), signedWord());
  }
  std::string ieq(const std::string& x, const std::string& y) const { return conv.compare(ExprOp::CMP_EQ, x, y, word()); }
  std::string both(const std::string& p, const std::string& q) const { return conv.logical(ExprOp::AND, p, q); }
  std::string either(const std::string& p, const std::string& q) const { return conv.logical(ExprOp::OR, p, q); }
  std::string select(const std::string& p, const std::string& x, const std::string& y) const {
    return conv.select(p, x, y, held(x));
  }

  std::string barrier(const std::string& value) const {
    if (width == 64) return value;
    return conv.emitOp("stablehlo.optimization_barrier " + value + " : " + stableHloTensorType(conv.shape, FLOAT32),
                       FLOAT32);
  }
  std::string add(const std::string& x, const std::string& y) const { return barrier(conv.binary(ExprOp::ADD, x, y, real())); }
  std::string sub(const std::string& x, const std::string& y) const { return barrier(conv.binary(ExprOp::SUB, x, y, real())); }
  std::string mul(const std::string& x, const std::string& y) const { return barrier(conv.binary(ExprOp::MUL, x, y, real())); }
  std::string div(const std::string& x, const std::string& y) const { return barrier(conv.binary(ExprOp::DIV, x, y, real())); }
  std::string neg(const std::string& x) const { return conv.unary(ExprOp::NEG, x, real()); }
  // Exact: the compositions convert only exponents and subnormal significands, all below 2^24.
  std::string toFloat(const std::string& x) const { return conv.convert(asSigned(x), signedWord(), real()); }
  std::string toUnsignedFloat(const std::string& x) const { return conv.convert(x, word(), real()); }
};

// LOG10 / LOG2: the project's one log10 / log2 (ADR-0196), composeLogarithmInBase<Width> over the primitives above, so
// a PJRT device returns native's bits (faithful at binary32, ADR-0196 decision 5) rather than the library's log times
// 1 / ln b. A HALF / BFLOAT16 / FP8 operand widens exactly to FLOAT32 first, and the result narrows to the type the
// plan holds it in. A DOUBLE composes over the exact soft binary64 (FP64_SOFT_EXACT; admitStableHloNodePolicy admits a
// DOUBLE scope only under that legalization).
std::string emitLogBase(StableHloLane& lane, const Args& args) {
  const DataType from = operandTypeOf(lane, args, 0);
  const DataType to = resultTypeOf(lane, args);
  const int width = from == DOUBLE ? 64 : 32;
  const DataType real = width == 64 ? DOUBLE : FLOAT32;
  const std::vector<LongType> shape = lane.shapeOf(*args.a);
  const std::string x = from == real ? *args.a : lane.convertShaped(*args.a, shape, from, real);
  const kernelspec::LogarithmBase base =
      args.node.op == ExprOp::LOG10 ? kernelspec::LogarithmBase::TEN : kernelspec::LogarithmBase::TWO;
  StableHloLogarithmLane m{StableHloConversionLane{lane, shape}, width};
  const std::string result = width == 64 ? kernelspec::composeLogarithmInBase<64>(m, x, base)
                                         : kernelspec::composeLogarithmInBase<32>(m, x, base);
  return to == real ? result : lane.convertShaped(result, shape, real, to);
}

kernelspec::RouteVerdict admitStableHloNodePolicy(
    const StableHloLane& lane, const kernelspec::ExprNode& node,
    kernelspec::ExprLaneTable<StableHloLane>::Admission admission) {
  // A DOUBLE scope is the exact soft binary64 legalization (stableHloCarrierType, FP64_SOFT_EXACT) -- admitted exactly
  // when the binding took that legalization (StableHloLane::bindTypes: the device has no native f64 and this engine
  // declared it), declined with that reason otherwise.
  if (node.computeType == DOUBLE && !lane.doubleLegalized)
    return "a DOUBLE compute scope needs the FP64_SOFT_EXACT legalization of a device without native f64, which this "
           "binding did not take";
  if (node.computeType != UNKNOWN && !kernelspec::elementTypeInfo(node.computeType).isFloat())
    return std::string("the TPU lane's node policy scopes float compute only, not ") +
           kernelspec::elementTypeInfo(node.computeType).name;
  StableHloLane scoped = lane;
  if (node.computeType != UNKNOWN) {
    scoped.compute = node.computeType;
    scoped.computeType = stableHloTensorType(scoped.space, node.computeType);
  }
  // A DOUBLE node is the soft binary64 (integer arithmetic): the elementary functions have no exact soft evaluation
  // in this lane and decline here, never computed by a stand-in; nothing else is contractible, so the contraction
  // admission below does not apply to it.
  if (scoped.compute == DOUBLE) {
    if (stableHloDoubleLacksEvaluation(node.op))
      return std::string("StableHLO computes a DOUBLE ") + kernelspec::exprOpName(node.op) +
             " exactly only where the lane evaluates it as soft binary64 arithmetic; its elementary-function library "
             "is not that, so the row runs native";
    return admission ? admission(scoped, node) : kernelspec::RouteVerdict();
  }
  // A float sum with any product operand (one or two) is the target's to
  // contract (kStableHloNativeFmaPolicy): the shared walk admits it only under
  // the approximate-numerics permission; a noContraction sum stays admitted.
  if ((node.op == ExprOp::ADD || node.op == ExprOp::SUB) && scoped.compute != UNKNOWN &&
      kernelspec::elementTypeInfo(scoped.compute).isFloat()) {
    const DataType computeType = scoped.compute;
    // The widths of the values the module holds (stableHloCarrierType): admission reads the same storage round the
    // build emits.
    const int bits = kernelspec::elementTypeInfo(stableHloCarrierType(computeType)).storageBits;
    const int storageBits =
        scoped.storage == UNKNOWN ? 0 : kernelspec::elementTypeInfo(stableHloCarrierType(scoped.storage)).storageBits;
    const std::string contraction = kernelspec::admitFmaSum(
        lane.graph, node,
        kernelspec::contractionWalkPolicy(
            kStableHloNativeFmaPolicy, computeType, [computeType]() { return computeType; },
            [bits, storageBits]() { return kernelspec::storageRoundIsIdentity(bits, storageBits); }, nullptr));
    if (!contraction.empty()) return contraction;
  }
  return admission ? admission(scoped, node) : kernelspec::RouteVerdict();
}

// The node policy (ExprLaneTable::nodePolicy, every node): this lane's realization of the typed plan (ADR-0161),
// by the rule NodePolicyTemplates.h's ScopedComputeNodePolicy states. A node annotated with computeType or
// noContraction runs its statement on a copy of the lane rescoped to that precision. Operand k reaches the
// statement in the type the plan reads it in (ExprStatementArgs::operandTypeOf), converted exactly where its child
// holds another type (heldTypeOf): never a raw predicate, and an operand the plan states no type for is left as it
// is. Every statement records the type of the value it returns (StableHloLane::remember), which is what
// exprValueType answers and what emitExpr cross-checks against the plan after the node: nothing converts a
// result here. The policy holds only what is this lane's own: the rescoped copy, the one optimization barrier of a
// noContraction node, and the state the copy advanced (the SSA counter and the result's record).
std::string emitStableHloNodePolicy(
    StableHloLane& lane, const Args& args,
    kernelspec::ExprLaneTable<StableHloLane>::Statement statement) {
  StableHloLane scoped = lane;
  if (args.node.computeType != UNKNOWN) {
    scoped.compute = args.node.computeType;
    scoped.computeType = stableHloTensorType(scoped.space, args.node.computeType);
  }
  // Use one barrier for the primitive result, including same-type
  // STORAGE_ROUND, rather than relying on a cast surviving optimization.
  const bool separate = lane.noContraction || args.node.noContraction;
  scoped.noContraction = false;
  auto convert = [&](const std::string* value, int slot, int32_t child) {
    if (!value) return std::string();
    if (args.rawTruthinessOf(child) != UNKNOWN) return *value;
    const DataType planned = args.heldTypeOf(child);
    const DataType wanted = args.operandTypeOf(slot);
    if (planned == UNKNOWN || wanted == UNKNOWN || planned == wanted) return *value;
    // The source is the type the value holds as its statement recorded it.
    const auto found = lane.valueInfo.find(*value);
    if (found == lane.valueInfo.end()) return scoped.convertShaped(*value, lane.space, planned, wanted);
    const std::vector<LongType> shape = found->second.shape;
    const DataType held = found->second.type;
    return scoped.convertShaped(*value, shape, held, wanted);
  };
  const std::string a = convert(args.a, 0, args.node.a), b = convert(args.b, 1, args.node.b),
                    c = convert(args.c, 2, args.node.c);
  // The args copied whole (raw truthiness, the held-type plan, the loop fields), only a / b / c replaced
  // (ADR-0154).
  Args converted = args;
  converted.a = args.a ? &a : nullptr;
  converted.b = args.b ? &b : nullptr;
  converted.c = args.c ? &c : nullptr;
  std::string result = statement(scoped, converted);
  scoped.noContraction = separate;
  // The barrier takes the type and shape its value was recorded with.
  const auto produced = scoped.valueInfo.find(result);
  const std::string explicitType = produced != scoped.valueInfo.end()
                                       ? stableHloTensorType(produced->second.shape, produced->second.type)
                                       : std::string();
  result = scoped.separate(result, args.booleanResult, explicitType.empty() ? nullptr : &explicitType);
  lane.nextValueId = scoped.nextValueId;
  const auto recorded = scoped.valueInfo.find(result);
  if (recorded != scoped.valueInfo.end()) lane.valueInfo[result] = recorded->second;
  return result;
}

// ExprOp::POSITION_WORD: this element's own flat row-major position (a 1-D
// stablehlo.iota over the output's total element count, reshaped to
// lane.space -- the wholeSpace equivalent of NvrtcExprLane::mapPosition()/
// MlxExprLane's own arange, since every lane binds this leaf to its own
// position representation, KernelExpr.h). The word split itself is the one
// shared composition every lane uses (PositionWordComposition.h's
// composePositionWord over StableHloConversionLane -- the same definition
// CPU-MLIR/Triton/Vulkan/MLX/NVRTC/PTX call, just over this lane's own
// ConversionLane instead of theirs). INTEGRAL-only, like MUL_HI: reached
// only while lane.compute is already an integer type (ADR-0141 RNG
// contract; the walk never reaches this leaf while compute is float).
std::string emitPositionWord(StableHloLane& lane, const Args& args) {
  if (!kernelspec::elementTypeInfo(lane.compute).isInteger())
    THROW_EXCEPTION(
        "StableHloKernelExprEmitter: POSITION_WORD has no FLOAT-compute mapping (INTEGRAL-only leaf)");
  LongType total = 1;
  for (LongType dim : lane.space) total *= dim;
  const std::string flat = lane.fresh();
  (*lane.body) << "    " << flat << " = stablehlo.iota dim = 0 : " << stableHloTensorType({total}, lane.positionType)
               << "\n";
  lane.remember(flat, {total}, lane.positionType);
  const std::string position = lane.reshape(flat, {total}, lane.space, lane.positionType);
  const StableHloConversionLane conv{lane, lane.space};
  const std::string asUnsigned = conv.bitcast(position, lane.positionType, UINT64);
  const std::string word =
      kernelspec::composePositionWord(conv, asUnsigned, UINT64, args.node.index, lane.compute);
  return lane.separate(word, args.booleanResult);
}

// Exact binary32 FMOD (ExprOp::FMOD), reduced through integer
// significand bits -- StableHLO's own `remainder` truncates via a plain
// float divide/multiply/subtract, like every other array-framework
// remainder, so it is not provably bit-exact to native sd_fmod's glibc-
// exact algorithm. binary32 is the one float width this port spells: a DOUBLE node is the soft binary64's fmod
// (SoftFloat64Math::fmod, the same chunked reduction over ui64 significands), routed to it at the top of this
// function, and no other type is ever reduced as another type's value. This
// realizes the same bit-exact reduction every MLIR lane shares as
// kernelspec::composeFmodExact (KernelExprIeeeMlir.h, Vulkan/Triton/
// CPU-MLIR), ported from mlir::arith/scf ops to their StableHLO text
// equivalents: unsigned shift/and/or/remainder/select/compare over the raw
// IEEE bits, reinterpreted through stablehlo.bitcast_convert. Every value
// this function ever shifts, masks, or compares as "unsigned" is a magnitude
// already cleared of its sign bit (ax/ay/significands/the running
// remainder), so a plain SIGNED stablehlo.compare over the signed iN type
// gives the identical result an unsigned one would -- the one structural
// simplification this port takes, safe because the top bit of every such
// value is always zero. The other structural change this whole-tensor lane
// needs: composeFmodExact's scf.while reduces one scalar pair per call and
// loops only while its own gap is positive; this lane processes the entire
// tensor in one pass, so the reduction instead runs a fixed, width-derived
// number of rounds (every finite exponent gap this width can ever produce,
// divided by the chunk size, rounded up, plus one round of margin) and
// clamps `step` to zero once an element's own gap is already closed -- an
// idempotent no-op round (x % modulus == x once x < modulus; x << 0 == x),
// so running extra rounds for an element that finished early reproduces the
// exact value composeFmodExact's own early exit would have returned for it,
// never a different one.
std::string emitFmodExact(StableHloLane& lane, const Args& args) {
  const DataType compute = lane.compute;
  if (compute == DOUBLE) return stableHloSoftArithmetic(lane, ExprOp::FMOD, *args.a, args.b);
  if (compute != FLOAT32)
    THROW_EXCEPTION("StableHloKernelExprEmitter: FMOD is spelled for a binary32 compute type");
  const DataType intType = INT32;
  const int fraction = 23;
  const int bias = 127;
  const int64_t signMask = int64_t(0x80000000);
  const int64_t magnitudeMask = int64_t(0x7fffffff);
  const int64_t fractionMask = (int64_t(1) << fraction) - 1;
  const int64_t infinityBits = int64_t(0x7f800000);
  const int64_t nanBits = int64_t(0x7fc00000);
  // Worst-case finite exponent gap this width can ever produce (max normal
  // exponent minus min subnormal exponent), divided by the per-round chunk,
  // rounded up, plus one round of margin.
  const int chunk = 8;
  const int maxRawExponent = 254;
  const int maxExponent = maxRawExponent - bias - fraction;
  const int minExponent = 1 - bias - fraction;
  const int rounds = (maxExponent - minExponent + chunk - 1) / chunk + 1;

  const std::string floatType = stableHloTensorType(lane.space, compute);
  const std::string intTypeText = stableHloTensorType(lane.space, intType);
  const std::string& boolType = lane.booleanType;

  auto ci = [&](int64_t value) {
    const std::string out = lane.fresh();
    (*lane.body) << "    " << out << " = stablehlo.constant dense<" << value << "> : " << intTypeText << "\n";
    lane.remember(out, lane.space, intType);
    return out;
  };
  auto op2 = [&](const char* name, const std::string& a, const std::string& b) {
    const std::string out = lane.fresh();
    (*lane.body) << "    " << out << " = stablehlo." << name << " " << a << ", " << b << " : " << intTypeText << "\n";
    lane.remember(out, lane.space, intType);
    return out;
  };
  auto andOp = [&](const std::string& a, const std::string& b) { return op2("and", a, b); };
  auto orOp = [&](const std::string& a, const std::string& b) { return op2("or", a, b); };
  auto subOp = [&](const std::string& a, const std::string& b) { return op2("subtract", a, b); };
  auto addOp = [&](const std::string& a, const std::string& b) { return op2("add", a, b); };
  auto shlOp = [&](const std::string& a, const std::string& b) { return op2("shift_left", a, b); };
  auto shrOp = [&](const std::string& a, const std::string& b) { return op2("shift_right_logical", a, b); };
  auto remOp = [&](const std::string& a, const std::string& b) { return op2("remainder", a, b); };
  auto minOp = [&](const std::string& a, const std::string& b) { return op2("minimum", a, b); };
  auto maxOp = [&](const std::string& a, const std::string& b) { return op2("maximum", a, b); };
  auto selI = [&](const std::string& p, const std::string& a, const std::string& b) {
    const std::string out = lane.fresh();
    (*lane.body) << "    " << out << " = stablehlo.select " << p << ", " << a << ", " << b << " : " << boolType
                 << ", " << intTypeText << "\n";
    lane.remember(out, lane.space, intType);
    return out;
  };
  auto orBool = [&](const std::string& a, const std::string& b) {
    const std::string out = lane.fresh();
    (*lane.body) << "    " << out << " = stablehlo.or " << a << ", " << b << " : " << boolType << "\n";
    lane.remember(out, lane.space, BOOL);
    return out;
  };
  auto cmp = [&](const char* direction, const std::string& a, const std::string& b) {
    const std::string out = lane.fresh();
    (*lane.body) << "    " << out << " = \"stablehlo.compare\"(" << a << ", " << b
                 << ") <{compare_type = #stablehlo<comparison_type SIGNED>, comparison_direction = "
                    "#stablehlo<comparison_direction "
                 << direction << ">}> : (" << intTypeText << ", " << intTypeText << ") -> " << boolType << "\n";
    lane.remember(out, lane.space, BOOL);
    return out;
  };
  auto bitsOf = [&](const std::string& value) {
    const std::string out = lane.fresh();
    (*lane.body) << "    " << out << " = stablehlo.bitcast_convert " << value << " : (" << floatType << ") -> "
                 << intTypeText << "\n";
    lane.remember(out, lane.space, intType);
    return out;
  };
  auto fromBits = [&](const std::string& value) {
    const std::string out = lane.fresh();
    (*lane.body) << "    " << out << " = stablehlo.bitcast_convert " << value << " : (" << intTypeText << ") -> "
                 << floatType << "\n";
    lane.remember(out, lane.space, compute);
    return out;
  };

  const std::string bx = bitsOf(*args.a), by = bitsOf(*args.b);
  const std::string zero = ci(0), one = ci(1);
  const std::string signMaskC = ci(signMask), magnitudeMaskC = ci(magnitudeMask);
  const std::string fractionMaskC = ci(fractionMask), fractionC = ci(fraction);
  const std::string biasC = ci(bias), infinityBitsC = ci(infinityBits), nanBitsC = ci(nanBits);
  const std::string chunkC = ci(chunk);

  const std::string ax = andOp(bx, magnitudeMaskC), ay = andOp(by, magnitudeMaskC);

  auto unpack = [&](const std::string& magnitude, std::string& significand, std::string& exponent) {
    const std::string raw = shrOp(magnitude, fractionC);
    const std::string field = andOp(magnitude, fractionMaskC);
    const std::string subnormal = cmp("EQ", raw, zero);
    const std::string implicit = orOp(field, ci(int64_t(1) << fraction));
    significand = selI(subnormal, field, implicit);
    const std::string normalExponent = subOp(raw, ci(bias + fraction));
    const std::string subnormalExponent = ci(1 - bias - fraction);
    exponent = selI(subnormal, subnormalExponent, normalExponent);
  };
  std::string sx, ex, sy, ey;
  unpack(ax, sx, ex);
  unpack(ay, sy, ey);

  const std::string ayIsZero = cmp("EQ", ay, zero);
  const std::string modulus = selI(ayIsZero, one, sy);
  std::string x = remOp(sx, modulus);
  std::string gap = subOp(ex, ey);
  for (int round = 0; round < rounds; ++round) {
    const std::string step = minOp(maxOp(gap, zero), chunkC);
    const std::string shifted = shlOp(x, step);
    x = remOp(shifted, modulus);
    gap = subOp(gap, step);
  }
  const std::string remainder = x;

  std::string normalized = remainder, highest = zero;
  for (int shift : {16, 8, 4, 2, 1}) {
    const std::string large = cmp("GE", normalized, ci(int64_t(1) << shift));
    const std::string shiftedDown = shrOp(normalized, ci(shift));
    normalized = selI(large, shiftedDown, normalized);
    highest = selI(large, addOp(highest, ci(shift)), highest);
  }
  const std::string exponent = addOp(ey, highest);
  const std::string biased = addOp(exponent, biasC);
  const std::string left = subOp(fractionC, highest);
  const std::string mantissa = andOp(shlOp(remainder, left), fractionMaskC);
  const std::string normalBits = orOp(mantissa, shlOp(biased, fractionC));
  const std::string subnormalShift = minOp(fractionC, subOp(ey, ci(1 - bias - fraction)));
  const std::string subnormalBits = shlOp(remainder, subnormalShift);
  std::string magnitude = selI(cmp("LT", exponent, ci(1 - bias)), subnormalBits, normalBits);
  magnitude = selI(cmp("EQ", remainder, zero), zero, magnitude);
  const std::string sign = andOp(bx, signMaskC);
  std::string result = orOp(magnitude, sign);
  result = selI(cmp("LT", ax, ay), bx, result);
  result = selI(cmp("EQ", ax, zero), bx, result);
  result = selI(cmp("EQ", ay, infinityBitsC), bx, result);
  const std::string invalidX = cmp("GE", ax, infinityBitsC);
  const std::string invalidY = orBool(cmp("GT", ay, infinityBitsC), ayIsZero);
  result = selI(orBool(invalidX, invalidY), nanBitsC, result);
  return lane.separate(fromBits(result), args.booleanResult);
}

// BOUNDED_LOOP's stablehlo.while -- defined below, after the TensorOp::LOOP
// helpers (stableHloCheckCarried/stableHloValueTypes/stableHloValueNames/
// stableHloReturn/stableHloRegionResults) it shares, but mapped from this
// table, which runs first in this file.
std::string stableHloBoundedLoop(StableHloLane& lane, const Args& args);

const kernelspec::ExprLaneTable<StableHloLane>& stableHloExprTable() {
  static const kernelspec::ExprLaneTable<StableHloLane> table = [] {
    kernelspec::ExprLaneTable<StableHloLane> lane;
    // ADR-0141 single-source fix: hostsNativeRegions is left at
    // its default false -- this lane realizes nothing as a native slot
    // region; a composite op either composes cleanly from primitives this
    // lane maps, or it is genuinely unreachable (no admission path exists
    // for it at all) and must REJECT. seal()'s composite-outcome derivation
    // (KernelExprEmitter.h's ensureCompositeOutcome) now walks ASIN/ACOS/
    // ATAN/MUL_HI/REMAINDER/IGAMMA/IGAMMAC's own shared compositions
    // (ExprLaneTable::laneReachOf) instead of this table hand-
    // stating the outcome: ASIN/ACOS/ATAN (composeAtanGraph's own AtanGraphLane
    // adapter -- abs/neg/add/sub/mul/div/fma/lt/eq/isNan/select, every one
    // mapped below) and MUL_HI (BIT_AND/SHR/MUL/ADD, also every one mapped)
    // have no wall at all, so derivation answers COMPOSE for both. REMAINDER
    // (two FMOD evaluations) and IGAMMA/IGAMMAC (BOUNDED_LOOP) used to hit a
    // genuine wall at FMOD's/BOUNDED_LOOP's own reject(); now that both are
    // mapped below (emitFmodExact / stableHloBoundedLoop), derivation
    // reaches COMPOSE for these too -- every one of the six a genuine
    // behaviour change from the old hand-declared REJECT, verified safe
    // against every other lane that already composes them the same way
    // (NVRTC/PTX/OpenVinoKernelExprLane.cpp for MUL_HI; Vulkan/Triton/
    // CPU-MLIR for REMAINDER/IGAMMA/IGAMMAC): identical mapped-primitive
    // reach, identical composition, so an identical COMPOSE is correct here.
    lane.nodePolicy(emitStableHloNodePolicy, admitStableHloNodePolicy, true);
    lane.map(ExprOp::INPUT, emitInput)
        .map(ExprOp::SCALAR_PARAM, emitConstant)
        .map(ExprOp::CONST_F, emitConstant)
        .map(ExprOp::OUTPUT_COORD, emitOutputCoord)
        .map(ExprOp::OUTPUT_EXTENT, emitOutputExtent)
        .map(ExprOp::REDUCE_POSITION, emitReduceOrdinal)
        .map(ExprOp::INPUT_GATHER, emitInputGather)
        .map(ExprOp::SELECT, emitSelect)
        .map(ExprOp::STORAGE_ROUND, emitStorageRound);
    // EXP, LOG, EXPM1, LOG1P, SQRT, TANH, SIN, COS and TAN here, and POW and
    // ATAN2 in the binary loop below, map straight to stablehlo's elementary
    // functions: XLA's library evaluates them, not native's libm, so their
    // results are not bit-exact against native. Each may differ from native by
    // the ULP declared for (XLA_TPU, op, output dtype) in
    // TranscendentalUlpBounds.h. The lane declares that evaluator once, in
    // stableHloKernelLane()'s traits; every other op keeps the bit-exact rule.
    for (ExprOp op : {ExprOp::NEG, ExprOp::ABS, ExprOp::EXP, ExprOp::LOG, ExprOp::EXPM1, ExprOp::LOG1P,
                      ExprOp::SQRT, ExprOp::TANH, ExprOp::SIN, ExprOp::COS, ExprOp::TAN, ExprOp::FLOOR,
                      ExprOp::CEIL, ExprOp::ROUND, ExprOp::RINT, ExprOp::NOT, ExprOp::BIT_NOT})
      lane.map(op, emitUnary);
    // U4 unit 2: at binary64 compute, XLA's elementary functions are not
    // bit-exact with native's libm, so these six expand through the shared
    // bit-exact-with-native compositions instead (ExprLaneTable::
    // composeAtCompute; the node's own compute type decides, so a wide
    // reflection embedded in a narrow row still composes as binary64). At
    // FLOAT32/HALF/BF16 the emitUnary statement above stays (the XLA_TPU
    // evaluator's declared ULP in TranscendentalUlpBounds.h). LOG/POW/SIN
    // have no shared composition yet and keep the vendor op at every compute
    // (U4 unit 3's SoftFloat64Lane adapter). ATAN/ASIN/ACOS/SINH/COSH/ERF
    // already compose at every compute through seal()'s derivation, so they
    // need no keyed declaration.
    lane.composeAtCompute(ExprOp::EXP, DataType::DOUBLE)
        .composeAtCompute(ExprOp::COS, DataType::DOUBLE)
        .composeAtCompute(ExprOp::TAN, DataType::DOUBLE)
        .composeAtCompute(ExprOp::TANH, DataType::DOUBLE)
        .composeAtCompute(ExprOp::EXPM1, DataType::DOUBLE)
        .composeAtCompute(ExprOp::ATAN2, DataType::DOUBLE);
    // LOG10 / LOG2: the project's composition (emitLogBase, ADR-0196), native's bits at every compute type.
    lane.map(ExprOp::LOG10, emitLogBase).map(ExprOp::LOG2, emitLogBase);
    for (ExprOp op : {ExprOp::ADD, ExprOp::SUB, ExprOp::MUL, ExprOp::DIV, ExprOp::POW,
                      ExprOp::AND, ExprOp::OR, ExprOp::ATAN2, ExprOp::BIT_AND, ExprOp::BIT_OR,
                      ExprOp::BIT_XOR, ExprOp::SHL, ExprOp::SHR})
      lane.map(op, emitBinary);
    for (ExprOp op : {ExprOp::CMP_LT, ExprOp::CMP_LE, ExprOp::CMP_GT, ExprOp::CMP_GE, ExprOp::CMP_EQ,
                      ExprOp::CMP_NE})
      lane.map(op, emitCompare);
    // TRUTH (truthy(), KernelSpecOpTable.cpp): mapped directly to emitTruth,
    // never composed -- KernelSpec.cpp's validateSignature now enforces that
    // a raw predicate operand is consumed by TRUTH only, and composing would
    // rebuild the CMP_NE(raw, 0) shape that rule exists to forbid.
    lane.map(ExprOp::TRUTH, emitTruth);
    // BITCAST: stablehlo.bitcast_convert (emitBitcast), the same primitive
    // StableHloConversionLane::bitcast already uses for the ConversionLane
    // compositions, now reachable from the DSL too.
    lane.map(ExprOp::BITCAST, emitBitcast);
    // CONVERT (ADR-0165 Decision 1, step 2): emitConvert, over
    // StableHloLane::convertShaped -- the same dispatch this lane's own
    // explicit-cast path already runs.
    lane.map(ExprOp::CONVERT, emitConvert);
    // MIN/MAX are native's sd_min/sd_max ternaries (composeMinTernary/
    // composeMaxTernary) over emitCompare and emitSelect, never
    // stablehlo.minimum/maximum and their NaN-propagating rule.
    lane.compose(ExprOp::MIN).compose(ExprOp::MAX);
    // fdlibm-derived compositions (KernelExprMath.cpp), already the
    // established pattern for these exact three inverse-hyperbolics plus
    // TRUNC: every primitive they expand to (abs, log, log1p, sqrt, select,
    // comparisons, arithmetic, ceil, floor) is mapped above, so seal() below
    // throws if that were ever not the case.
    lane.compose(ExprOp::ASINH).compose(ExprOp::ACOSH).compose(ExprOp::ATANH).compose(ExprOp::TRUNC);
    // These bodies are authored once in KernelExprMath, not TPU libm recipes.
    lane.compose(ExprOp::ERF).compose(ExprOp::ERFC).compose(ExprOp::SINH).compose(ExprOp::COSH);
    // EXP_SCALED: SINH/COSH's narrow-width branch (composeSinhScalar/
    // composeCoshScalar, KernelExprMath.cpp) reaches this token directly.
    // composeExpScaled expands through expCore, which reaches RINT, FLOOR,
    // SELECT, CMP_LT and ADD/SUB/MUL/DIV/NEG -- every one mapped above
    // (emitUnary/emitCompare/emitSelect/emitBinary), never supplied or
    // rejected, so this composes cleanly the same way SINH/COSH themselves do.
    lane.compose(ExprOp::EXP_SCALED);
    // StableHLO's own `remainder` is not native's exact fmod: its
    // specification truncates through a plain float divide/multiply/
    // subtract, like every other array-framework remainder, not glibc's
    // exact-significand algorithm -- not provably bit-exact, so this lane
    // never emits it. FMOD instead maps to emitFmodExact: the identical
    // integer-significand reduction every MLIR lane shares as
    // kernelspec::composeFmodExact (KernelExprIeeeMlir.h), ported to this
    // lane's own stablehlo.{bitcast_convert,and,or,shift_*,remainder,
    // minimum,maximum,select,compare} text rather than mlir::arith/scf (see
    // emitFmodExact's own doc comment for the one structural change this
    // whole-tensor lane needs).
    lane.map(ExprOp::FMOD, emitFmodExact);
    // REMAINDER: derived COMPOSE (hostsNativeRegions left false above).
    // REMAINDER's own float composition (composeRemainderFloat,
    // KernelExprMath.cpp) is built from two FMOD evaluations plus the
    // fmod(x,y) vs fmod(x,2y) parity trick -- every primitive that reaches,
    // including FMOD itself, is mapped above, so derivation now resolves
    // this to COMPOSE, a behaviour change from the old hand-declared
    // REJECT (the same shape as ASIN/ACOS/ATAN/MUL_HI's own change, this
    // table's opening comment) -- no declaration needed any more.
    lane.map(ExprOp::POSITION_WORD, emitPositionWord);
    // ExprOp::FMA (contractFmaSumGraph's SERIAL_FMA K-step): no declaration
    // needed -- seal()'s composed-reach derivation (KernelExprEmitter.h's
    // ensureCompositeOutcome) now derives this the same way it derives
    // ASIN/ACOS/ATAN/MUL_HI above, once FMA's own shared exact composition
    // (KernelExprMath.cpp) exists to reach.
    // OUTPUT_COORD (ADR-0134): mapped above (emitOutputCoord) via a per-axis stablehlo.iota over
    // computeType, distinct from POSITION_WORD immediately above (a flat, whole-tensor row-major iota,
    // reshaped, then split into Philox counter words) -- the two read different coordinate systems off
    // the same wholeSpace shape.
    // TPU hardware has no f64 execution unit at all, for any op -- not just
    // matmul's SERIAL_FMA accumulation (which would otherwise need an exact
    // double-double/Dekker-Veltkamp product this lane does not implement).
    // DOUBLE is therefore never emitted as f64 and never narrowed: it is the
    // FP64_SOFT_EXACT legalization (ADR-0184) -- the 64-bit IEEE pattern in a
    // ui64 tensor (stableHloCarrierType), every operation on it the one
    // central soft binary64 algorithm (kernelspec/SoftFloat64.h) over
    // stablehlo integer ops (StableHloWordPrims), so ADD / SUB / MUL / DIV /
    // SQRT / the roundings / comparisons / conversions are bit-exact with the
    // DOUBLE native at zero tolerance, and the host's 8 bytes cross the PJRT
    // boundary unchanged (PjrtClientManager.cpp). Registered for this engine
    // in declareStableHloTypeLegalizations below. FMOD at DOUBLE is the soft
    // binary64's exact fmod (SoftFloat64Math.h, emitFmodExact's DOUBLE
    // arm) and REMAINDER composes over it; the elementary functions at
    // DOUBLE have no soft evaluation here and decline at admission
    // (admitStableHloNodePolicy). A device that claims native f64
    // (or names no device) takes the StableHloLane::bindTypes decline
    // instead.
    // LGAMMA/DIGAMMA/POLYGAMMA:
    // every primitive their compositions reach -- LOG, SIN, COS, TAN,
    // FLOOR, RINT, POW, AND/OR/NOT and every CMP_* comparison
    // (KernelExprMath.cpp's composeLgamma/composeDigamma/composeZeta) -- is
    // mapped directly above (emitUnary/emitBinary/emitCompare), never
    // supplied or rejected, on this lane. None of the three forces 64-bit
    // compute the way IGAMMA/IGAMMAC do (no setNodePolicy call in their
    // composition), so the DOUBLE legalization just above is not what they
    // rest on. All three compose cleanly, the same way the five GPU/CPU-MLIR
    // lanes already do.
    lane.compose(ExprOp::LGAMMA).compose(ExprOp::DIGAMMA).compose(ExprOp::POLYGAMMA);
    // BOUNDED_LOOP: stableHloBoundedLoop, a stablehlo.while over (round
    // counter, per-element "still open" mask, carried values...), the same
    // shape TensorOp::LOOP's own stablehlo.while (stableHloLoop) already
    // uses below. ExprGraph's BOUNDED_LOOP is a per-element masked loop
    // (KernelExpr.h's own doc comment): each round every element computes
    // its own next carried values and continue flag, and an element whose
    // flag has already gone false is select-frozen at its last value every
    // round after -- the same SELECT-based freeze every other lane realizes
    // this op with, "identical bits to native's break" per that same doc
    // comment, so running the loop a fixed number of rounds (rather than
    // this whole-tensor lane trying to read a per-element early exit back
    // out to a single scalar condition) reproduces the exact value the
    // per-element early exit would have. IGAMMA/IGAMMAC: derived COMPOSE
    // (hostsNativeRegions left false above) -- both compose only through
    // this BOUNDED_LOOP, now mapped, so derivation resolves them to
    // COMPOSE, the same behaviour change ASIN/ACOS/ATAN/MUL_HI/REMAINDER
    // get above.
    lane.map(ExprOp::BOUNDED_LOOP, stableHloBoundedLoop);
    // INPUT_GATHER (ADR-0134): mapped above (emitInputGather) via a flat stablehlo.gather, the same
    // idiom stableHloChunk/stableHloTake already use for a computed position -- loadTensor's host-LongType
    // Index was never the only coordinate path this lane has; args.gatherCoords gives real runtime Values.
    // INPUT_SHIFTED carries no statement here: it is framework-handled
    // (ExprLaneTable::frameworkHandled). The central dispatcher rewrites every
    // INPUT_SHIFTED(i, offset) leaf into an INPUT of an extra tensor whose
    // loader it binds through bindStream before any lane walks the body, so
    // no lane ever maps, composes, supplies or rejects it.
    lane.seal(kernelspec::kEngineStableHlo);
    return lane;
  }();
  return table;
}

// See StableHloKernelExprEmitter.h: StableHloLane stays private to this file,
// so StableHloGraphLowering.cpp (which has no access to it, or to
// ExprLaneTable<StableHloLane>) goes through this instead of calling
// kernelspec::slotSuppliedOp directly.
// ── MAP tensor tokens ───────────────────────────────────────────────────────

// READ, OFFSET's coordinates and the index read's positions are the central
// expansions (TensorLaneTable::expandRead, Emitter::offset) over these
// structural primitives; the lane never places a read itself.
// PERMUTE: stablehlo.transpose of operands[0], or of bound input `stream`
// whole in its storage `type` when there is none.
std::vector<std::string> stableHloPermute(StableHloLane& lane, const TensorArgs& args) {
  const bool whole = args.operands.empty();
  const std::string value = whole ? lane.streamValue(args.stream) : args.operands[0];
  const DataType type = whole ? args.type : lane.typeOfValue(value);
  std::vector<LongType> shape = lane.shapeOf(value);
  std::vector<LongType> permutation(args.axes.begin(), args.axes.end());
  if (permutation.empty()) {
    permutation.resize(shape.size());
    if (args.order == 'f')
      std::iota(permutation.rbegin(), permutation.rend(), 0);
    else
      std::iota(permutation.begin(), permutation.end(), 0);
  }
  if (permutation.size() != shape.size()) THROW_EXCEPTION("StableHLO PERMUTE axes differ from the operand rank");
  return {lane.transpose(value, shape, permutation, type)};
}

// PREFIX: the operand flattened in C order (stablehlo.reshape), then its
// first `bound` elements (stablehlo.slice) when that is a strict prefix.
std::vector<std::string> stableHloPrefix(StableHloLane& lane, const TensorArgs& args) {
  const std::string& value = args.operands.at(0);
  const DataType type = lane.typeOfValue(value);
  LongType length = 1;
  for (LongType dim : lane.shapeOf(value)) length *= dim;
  if (args.bound > length) THROW_EXCEPTION("StableHLO PREFIX takes more elements than its operand holds");
  const std::string flat = lane.reshape(value, lane.shapeOf(value), {length}, type);
  if (args.bound < 0 || args.bound == length) return {flat};
  const std::string sliced = lane.fresh();
  (*lane.body) << "    " << sliced << " = \"stablehlo.slice\"(" << flat
               << ") <{start_indices = array<i64: 0>, limit_indices = array<i64: " << args.bound
               << ">, strides = array<i64: 1>}> : (" << stableHloTensorType({length}, type) << ") -> "
               << stableHloTensorType({args.bound}, type) << "\n";
  lane.remember(sliced, {args.bound}, type);
  return {sliced};
}

// IOTA: stablehlo.iota along axes[0] of `shape`, in the compute type.
std::vector<std::string> stableHloIota(StableHloLane& lane, const TensorArgs& args) {
  const LongType axis = args.axes.at(0);
  if (axis < 0 || static_cast<size_t>(axis) >= args.shape.size()) THROW_EXCEPTION("StableHLO IOTA axis out of range");
  // A DOUBLE iota counts in INT64 and the soft binary64 converts the count (a ui64 iota would be the count's bits).
  const DataType counted = lane.compute == DOUBLE ? lane.positionType : lane.compute;
  const std::string result = lane.fresh();
  (*lane.body) << "    " << result << " = stablehlo.iota dim = " << axis << " : "
               << stableHloTensorType(args.shape, counted) << "\n";
  lane.remember(result, args.shape, counted);
  return {counted == lane.compute ? result : lane.convertShaped(result, args.shape, counted, lane.compute)};
}

// `type` is the storage the value is held in.
std::vector<std::string> stableHloWiden(StableHloLane& lane, const TensorArgs& args) {
  return {lane.convert(args.operands[0], args.type, lane.compute)};
}

// Into storage `type`, from storage `from` or (UNKNOWN) the compute type.
std::vector<std::string> stableHloNarrow(StableHloLane& lane, const TensorArgs& args) {
  return {lane.convert(args.operands[0], args.from == UNKNOWN ? lane.compute : args.from, args.type)};
}

std::vector<std::string> stableHloFill(StableHloLane& lane, const TensorArgs& args) {
  // Same lane.compute-is-the-only-carrier reasoning as emitConstant above.
  const std::string output = lane.fresh();
  (*lane.body) << "    " << output << " = stablehlo.constant dense<"
               << literalTextSafe(args.resolvedLiteral().value, lane.compute) << "> : "
               << stableHloTensorType(args.shape, lane.compute) << "\n";
  lane.remember(output, args.shape, lane.compute);
  return {output};
}

std::vector<std::string> stableHloBroadcast(StableHloLane& lane, const TensorArgs& args) {
  const std::string& value = args.operands.at(0);
  const auto& shape = lane.shapeOf(value);
  if (shape == args.shape) return {value};
  if (shape.size() > args.shape.size()) THROW_EXCEPTION("StableHLO broadcast decreases rank");
  std::vector<LongType> dims;
  for (size_t i = 0; i < shape.size(); ++i) {
    const size_t d = args.shape.size() - shape.size() + i;
    if (shape[i] != 1 && shape[i] != args.shape[d]) THROW_EXCEPTION("incompatible StableHLO broadcast dimension");
    dims.push_back(static_cast<LongType>(d));
  }
  const DataType type = lane.typeOfValue(value);
  const std::string result = lane.fresh();
  (*lane.body) << "    " << result << " = stablehlo.broadcast_in_dim " << value << ", dims = " << dimsText(dims)
               << " : (" << stableHloTensorType(shape, type) << ") -> " << stableHloTensorType(args.shape, type) << "\n";
  lane.remember(result, args.shape, type);
  return {result};
}

// PAD (TensorOp::PAD): operands[0] extended along its last axis with the resolved constant up to the last extent
// of args.shape (stablehlo.pad, the high side only, no interior padding: the operand's positions keep their
// place). The expanded REDUCE masks the added positions to the pass identity, so the constant is never observed;
// this is the statement that lets that fold present an extent that is not a power of two (a key extent such as
// 5 or 24) at the next power of two, exactly as the MLX lane's mx::pad does.
std::vector<std::string> stableHloPad(StableHloLane& lane, const TensorArgs& args) {
  const std::string& value = args.operands.at(0);
  const std::vector<LongType> shape = lane.shapeOf(value);
  if (shape.empty() || args.shape.size() != shape.size())
    THROW_EXCEPTION("StableHLO PAD presented a shape of another rank than its operand");
  const size_t axis = shape.size() - 1;
  for (size_t d = 0; d < axis; ++d)
    if (args.shape[d] != shape[d]) THROW_EXCEPTION("StableHLO PAD presented a leading extent that differs from its operand's");
  const LongType held = shape[axis];
  const LongType extent = args.shape.back();
  if (extent < held) THROW_EXCEPTION("StableHLO PAD presented a width narrower than its operand");
  if (extent == held) return {value};
  const DataType type = lane.typeOfValue(value);
  const std::string constant = lane.fresh();
  (*lane.body) << "    " << constant << " = stablehlo.constant dense<" << literalTextSafe(args.resolvedLiteral().value, type)
               << "> : " << stableHloTensorType({}, type) << "\n";
  lane.remember(constant, {}, type);
  return {lane.padAxis(value, shape, type, axis, 0, extent - held, constant)};
}

std::vector<std::string> stableHloReshape(StableHloLane& lane, const TensorArgs& args) {
  const std::string& value = args.operands.at(0);
  return {lane.reshape(value, lane.shapeOf(value), args.shape, lane.typeOfValue(value))};
}

// WINDOW (TensorOp::WINDOW; U26 unit 2): the clipped, zero-filled per-position window of operands[0] along
// args.axes[0] -- out[..., p, w] = x[..., clip(p - before + w)] with 0 outside the axis, `before` in args.bound
// and `after` in args.scales[0], the window appended as the last axis (shape[..., extent, before + after + 1]).
// The lowering is explicit slice/pad/select work, never stablehlo.reduce_window: reduce_window's fold tree is
// the compiler's, and this lane never lets the compiler choose an association (the REDUCE comment below).
// Tap w of position p reads axis position w - before + p, so one pad of the operand by (before, after) zeros
// puts every tap in range for every position; the clip and the zero fill are that single pad.
std::string stableHloSliceAxis(StableHloLane& lane, const std::string& value, const std::vector<LongType>& shape,
                               DataType type, size_t axis, LongType from, LongType to);
std::vector<std::string> stableHloWindow(StableHloLane& lane, const TensorArgs& args) {
  const std::string& value = args.operands.at(0);
  const std::vector<LongType> shape = lane.shapeOf(value);
  if (shape.empty() || args.axes.empty() || args.axes[0] < 0 || static_cast<size_t>(args.axes[0]) >= shape.size())
    THROW_EXCEPTION("StableHLO WINDOW presented no axis of its operand");
  const size_t axis = static_cast<size_t>(args.axes[0]);
  if (args.shape.size() != shape.size() + 1)
    THROW_EXCEPTION("StableHLO WINDOW presented a shape of another rank than its operand plus one");
  for (size_t d = 0; d < shape.size(); ++d) {
    const size_t held = d < axis ? d : d + 1;  // args.shape holds the window axis at `axis`, one past the operand's
    if (args.shape[held] != shape[d])
      THROW_EXCEPTION("StableHLO WINDOW presented an extent that differs from its operand's outside the window axis");
  }
  const LongType before = args.bound;
  const LongType after = args.scales.empty() ? 0 : args.scales[0];
  const LongType tapCount = before + after + 1;
  if (args.shape[axis] != shape[axis] || args.shape.back() != tapCount)
    THROW_EXCEPTION("StableHLO WINDOW presented extents that are not its operand's axis and the tap count");
  const DataType type = lane.typeOfValue(value);
  const std::string zero = lane.fresh();
  (*lane.body) << "    " << zero << " = stablehlo.constant dense<" << literalTextSafe(0.0, type)
               << "> : " << stableHloTensorType({}, type) << "\n";
  lane.remember(zero, {}, type);
  const std::string padded = lane.padAxis(value, shape, type, axis, before, after, zero);
  // Tap w is the slice of the padded operand at axis position [w, w + extent): position p's tap w reads
  // w + p, exactly the clipped index. The taps concatenate along a new last axis.
  std::vector<LongType> tapShape = shape;
  // Each tap holds `tapShape` + [1]: the window axis extent 1, placed last, so the concatenate along
  // that last axis builds [..., extent, taps] -- args.shape itself.
  std::vector<LongType> permuted = tapShape;
  permuted.push_back(1);
  const std::vector<LongType> windowedShape = args.shape;
  std::vector<std::string> taps;
  for (LongType w = 0; w < tapCount; ++w) {
    const std::string tap = stableHloSliceAxis(lane, padded, [&] {
      std::vector<LongType> paddedShape = shape;
      paddedShape[axis] = shape[axis] + before + after;
      return paddedShape;
    }(), type, axis, w, w + shape[axis]);
    // Move the tap's window axis to the last position so the concatenation builds [..., extent, taps].
    const std::string moved = lane.fresh();
    std::vector<LongType> permutation(tapShape.size() + 1);
    for (size_t d = 0; d < axis; ++d) permutation[d] = d;
    permutation[axis] = tapShape.size();
    for (size_t d = axis + 1; d <= tapShape.size(); ++d) permutation[d] = d - 1;
    (*lane.body) << "    " << moved << " = stablehlo.transpose " << tap << ", dims = " << StableHloLane::joinIndices(permutation)
                 << " : (" << stableHloTensorType(tapShape, type) << ") -> " << stableHloTensorType(permuted, type) << "\n";
    lane.remember(moved, permuted, type);
    taps.push_back(moved);
  }
  const std::string windowed = lane.fresh();
  // Each tap holds shape + [1] (its window axis extent 1, placed last); the concatenate along that
  // last axis builds [..., extent, taps] -- args.shape itself.
  (*lane.body) << "    " << windowed << " = \"stablehlo.concatenate\"(";
  for (size_t t = 0; t < taps.size(); ++t) {
    if (t) (*lane.body) << ", ";
    (*lane.body) << taps[t];
  }
  (*lane.body) << ") <{dimension = " << (shape.size()) << "}> : (";
  for (size_t t = 0; t < taps.size(); ++t) {
    if (t) (*lane.body) << ", ";
    (*lane.body) << stableHloTensorType(permuted, type);
  }
  (*lane.body) << ") -> " << stableHloTensorType(windowedShape, type) << "\n";
  lane.remember(windowed, windowedShape, type);
  return {windowed};
}

// TREE_FOLD (TensorOp::TREE_FOLD; U26 unit 2): the LAST axis of the input folded through the tree
// args.scales = {lanes, group} declares, accumulating in args.type. This lane serves the serial tree
// only (lanes == 1, group == 0: the windowed NORM families' declared per-position order,
// nativeNormOrder's ReduceOrder{1, 1, 1}): a stablehlo.while trip per element, ascending, folding
// `running op element` with one rounding per step -- sequentialScanAxis's own loop, DOUBLE through the
// soft binary64 exactly as that scan's DOUBLE path already is. A lanes > 1 tree is NOT served:
// reduce_window/reduce tree associations are the compiler's (the REDUCE comment below), and this lane
// never lets the compiler choose an association, so the block tree the row-statistics families declare
// stays declined by token here (the reference lane's whole-space realization serves those rows).
std::vector<std::string> stableHloTreeFold(StableHloLane& lane, const TensorArgs& args) {
  const std::string& value = args.operands.at(0);
  const std::vector<LongType> shape = lane.shapeOf(value);
  const LongType lanes = args.scales.empty() ? 1 : args.scales.at(0);
  const LongType group = args.scales.size() < 2 ? 0 : args.scales.at(1);
  if (lanes != 1 || group != 0)
    THROW_EXCEPTION(("StableHLO TREE_FOLD serves the declared serial tree {1, 0} only, not lanes " +
                     std::to_string(lanes) + " group " + std::to_string(group) +
                     ": the compiler-chosen tree of stablehlo.reduce is never an association this lane states")
                        .c_str());
  if (args.monoid != kernelspec::ReduceMonoid::SUM && args.monoid != kernelspec::ReduceMonoid::PROD)
    THROW_EXCEPTION("StableHLO TREE_FOLD folds SUM or PROD only");
  if (shape.empty()) THROW_EXCEPTION("StableHLO TREE_FOLD presented no axis to fold");
  const DataType acc = args.type == DataType::UNKNOWN ? lane.typeOfValue(value) : args.type;
  const size_t axis = shape.size() - 1;
  // The fold accumulates in `acc` while the operand may be narrower: widen first (exact), scan, and
  // narrow once at the end -- the same contract the streamed CHUNK fold on this lane keeps.
  const DataType held = lane.typeOfValue(value);
  const std::string widened = held == acc ? value : lane.convertShaped(value, shape, held, acc);
  // ReduceMonoid::SUM/PROD are ScanMonoid::ADD/MUL -- sequentialScanAxis's own monoid, the
  // `running op element` fold its loop performs trip by trip.
  const kernelspec::ScanMonoid scanMonoid = args.monoid == kernelspec::ReduceMonoid::PROD
                                                ? kernelspec::ScanMonoid::MUL
                                                : kernelspec::ScanMonoid::ADD;
  const std::string scanned = lane.sequentialScanAxis(widened, shape, acc, axis, scanMonoid, /*reverse=*/false,
                                                      /*exclusive=*/false);
  std::vector<LongType> kept = shape;
  kept[axis] = 1;
  const std::string slice = stableHloSliceAxis(lane, scanned, shape, acc, axis, shape[axis] - 1, shape[axis]);
  // Drop the folded axis: the token's result is the shape minus that axis.
  std::vector<LongType> outShape = shape;
  outShape.pop_back();
  const std::string reshaped = lane.reshape(slice, kept, outShape, acc);
  if (acc == held) return {reshaped};
  return {lane.convertShaped(reshaped, outShape, acc, held)};
}

// Stream `args.stream`'s element at each in-range C-order position of the
// operand, in its storage `args.type`: the logical tensor flattened, then one
// rank-1 slice per position (stablehlo.gather, the position its own index
// vector).
std::vector<std::string> stableHloTake(StableHloLane& lane, const TensorArgs& args) {
  const std::string value = lane.streamValue(args.stream);
  const std::vector<LongType> shape = lane.shapeOf(value);
  LongType length = 1;
  for (LongType dim : shape) length *= dim;
  const std::string flat = lane.reshape(value, shape, {length}, args.type);
  const std::string result = lane.fresh();
  (*lane.body) << "    " << result << " = \"stablehlo.gather\"(" << flat << ", " << args.operands[0]
               << ") <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], "
                  "index_vector_dim = "
               << args.shape.size() << ">, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : ("
               << stableHloTensorType({length}, args.type) << ", " << stableHloTensorType(args.shape, lane.typeOfValue(args.operands[0]))
               << ") -> " << stableHloTensorType(args.shape, args.type) << "\n";
  lane.remember(result, args.shape, args.type);
  return {result};
}

// The value of `operands[1]` where `operands[0]` holds, else `operands[2]`'s,
// in the type the chosen values are held in.
std::vector<std::string> stableHloSelect(StableHloLane& lane, const TensorArgs& args) {
  const auto held = lane.valueInfo.find(args.operands[1]);
  const DataType type = held != lane.valueInfo.end() ? held->second.type : lane.typeOfValue(args.operands[2]);
  const std::vector<LongType>& shape = lane.shapeOf(args.operands[0]);
  const std::string result = lane.fresh();
  (*lane.body) << "    " << result << " = stablehlo.select " << args.operands[0] << ", " << args.operands[1] << ", "
               << args.operands[2] << " : " << stableHloTensorType(shape, BOOL) << ", " << stableHloTensorType(shape, type) << "\n";
  lane.remember(result, shape, type);
  return {result};
}

// Generic slicing, index tensors and structured regions. These statements
// translate TensorOp arguments only; the shared programs choose all folds,
// iteration counts, masks, state tuples and arithmetic associations.
std::vector<std::string> stableHloHalves(StableHloLane& lane, const TensorArgs& args) {
  const std::string value = args.operands.at(0);
  const auto shape = lane.shapeOf(value);
  const DataType type = lane.typeOfValue(value);
  const int axis = args.axes.at(0);
  if (axis < 0 || static_cast<size_t>(axis) >= shape.size() || shape[axis] % 2 != 0)
    THROW_EXCEPTION("StableHLO HALVES requires an even axis of the operand");
  auto half = shape;
  half[axis] /= 2;
  std::vector<std::string> results;
  for (int part = 0; part < 2; ++part) {
    std::vector<LongType> start(shape.size(), 0), limit = shape, strides(shape.size(), 1);
    start[axis] = part * half[axis];
    limit[axis] = start[axis] + half[axis];
    const auto result = lane.fresh();
    (*lane.body) << "    " << result << " = \"stablehlo.slice\"(" << value
        << ") <{start_indices = array<i64: " << StableHloLane::joinIndices(start)
        << ">, limit_indices = array<i64: " << StableHloLane::joinIndices(limit)
        << ">, strides = array<i64: " << StableHloLane::joinIndices(strides) << ">}> : ("
        << stableHloTensorType(shape, type) << ") -> " << stableHloTensorType(half, type) << "\n";
    lane.remember(result, half, type);
    results.push_back(result);
  }
  return results;
}

std::string stableHloIndexBroadcast(StableHloLane& lane, const std::string& scalar,
                                    const std::vector<LongType>& shape) {
  const auto result = lane.fresh();
  (*lane.body) << "    " << result << " = stablehlo.broadcast_in_dim " << scalar
      << ", dims = [] : (" << stableHloTensorType({}, lane.positionType) << ") -> "
      << stableHloTensorType(shape, lane.positionType) << "\n";
  lane.remember(result, shape, lane.positionType);
  return result;
}

std::vector<std::string> stableHloPositions(StableHloLane& lane, const TensorArgs& args) {
  if (args.shape.empty()) THROW_EXCEPTION("StableHLO POSITIONS requires a last axis");
  const auto start = lane.affinePosition(args.operands, args.scales, args.bound);
  kernelspec::TensorizedCarriedRegion<StableHloLane> region(lane);
  const auto spread = region.broadcastIndex(start, args.shape);
  const auto coordinate = region.coordinate(args.shape, args.shape.size() - 1);
  return {lane.tensorizedIndexAdd(coordinate, spread)};
}

std::vector<std::string> stableHloBelow(StableHloLane& lane, const TensorArgs& args) {
  if (args.shape.empty()) THROW_EXCEPTION("StableHLO BELOW requires a last axis");
  const auto bound = lane.affinePosition(args.operands, args.scales, args.bound);
  const auto spread = stableHloIndexBroadcast(lane, bound, args.shape);
  const auto coordinate = lane.fresh(), result = lane.fresh();
  const auto type = stableHloTensorType(args.shape, lane.positionType);
  (*lane.body) << "    " << coordinate << " = stablehlo.iota dim = " << args.shape.size() - 1
      << " : " << type << "\n    " << result << " = \"stablehlo.compare\"(" << coordinate << ", " << spread
      << ") <{compare_type = #stablehlo<comparison_type SIGNED>, "
         "comparison_direction = #stablehlo<comparison_direction LT>}> : (" << type << ", " << type
      << ") -> " << stableHloTensorType(args.shape, BOOL) << "\n";
  lane.remember(result, args.shape, BOOL);
  return {result};
}

std::vector<std::string> stableHloPrecedes(StableHloLane& lane, const TensorArgs& args) {
  const auto shape = lane.shapeOf(args.operands.at(0));
  const DataType type = lane.typeOfValue(args.operands[0]);
  if (shape != lane.shapeOf(args.operands.at(1)) || type != lane.typeOfValue(args.operands[1]))
    THROW_EXCEPTION("StableHLO PRECEDES operands differ in shape or index type");
  const auto result = lane.fresh(), text = stableHloTensorType(shape, type);
  (*lane.body) << "    " << result << " = \"stablehlo.compare\"(" << args.operands[0] << ", " << args.operands[1]
      << ") <{compare_type = #stablehlo<comparison_type SIGNED>, "
         "comparison_direction = #stablehlo<comparison_direction LT>}> : (" << text << ", " << text
      << ") -> " << stableHloTensorType(shape, BOOL) << "\n";
  lane.remember(result, shape, BOOL);
  return {result};
}

const TensorLaneTable<StableHloLane>& stableHloTensorTable();

// CHUNK is an address translation: preserve the leading slice coordinates,
// then gather start+j along its last axis. Out-of-range positions may hold any
// value by the token contract; gather's clamp does not shift valid positions
// as a dynamic_slice of a partial final chunk would.
std::vector<std::string> stableHloChunk(StableHloLane& lane, const TensorArgs& args) {
  if (args.shape.empty()) THROW_EXCEPTION("StableHLO CHUNK requires a last axis");
  std::string source = lane.streamValue(args.stream);
  const DataType type = lane.typeOfValue(source);
  if (args.read.present()) {
    TensorArgs read;
    read.stream = args.stream;
    read.shape = args.read.space;
    read.scales = args.read.scales;
    read.order = args.read.order;
    read.type = type;
    read.op = TensorOp::READ;
    read.source = lane.shapeOf(source);
    read.hasSource = true;
    source = stableHloTensorTable().apply(lane, read).at(0);
  }
  LongType length = 1, slices = 1;
  for (LongType dim : lane.shapeOf(source)) length *= dim;
  for (size_t d = 0; d + 1 < args.shape.size(); ++d) slices *= args.shape[d];
  if (slices <= 0 || length % slices != 0)
    THROW_EXCEPTION("StableHLO CHUNK source does not hold the presented slices");
  const LongType extent = length / slices;
  const auto sourceShape = lane.shapeOf(source);
  const auto flat = lane.reshape(source, sourceShape, {length}, type);
  kernelspec::TensorizedCarriedRegion<StableHloLane> region(lane);
  std::string position = stableHloPositions(lane, args).at(0);
  LongType stride = extent;
  for (size_t d = args.shape.size() - 1; d-- > 0;) {
    const auto coordinate = region.coordinate(args.shape, d);
    const auto term = lane.tensorizedIndexScale(coordinate, stride);
    position = lane.tensorizedIndexAdd(position, term);
    stride *= args.shape[d];
  }
  return {region.gather(flat, {length}, type, {position}, args.shape)};
}

std::string stableHloValueTypes(const StableHloLane& lane, const std::vector<std::string>& values) {
  std::ostringstream text;
  for (size_t i = 0; i < values.size(); ++i)
    text << (i ? ", " : "") << stableHloTensorType(lane.shapeOf(values[i]), lane.typeOfValue(values[i]));
  return text.str();
}

std::string stableHloValueNames(const std::vector<std::string>& values) {
  std::ostringstream text;
  for (size_t i = 0; i < values.size(); ++i) text << (i ? ", " : "") << values[i];
  return text.str();
}

void stableHloReturn(StableHloLane& lane, const std::vector<std::string>& values) {
  (*lane.body) << "      \"stablehlo.return\"(" << stableHloValueNames(values) << ") : ("
      << stableHloValueTypes(lane, values) << ") -> ()\n";
}

std::vector<std::string> stableHloRegionResults(StableHloLane& lane, const std::string& tuple,
                                               const std::vector<std::string>& initial, size_t first = 0) {
  std::vector<std::string> results;
  for (size_t i = first; i < initial.size(); ++i) {
    const auto result = tuple + "#" + std::to_string(i);
    lane.remember(result, lane.shapeOf(initial[i]), lane.typeOfValue(initial[i]));
    results.push_back(result);
  }
  return results;
}

// The LOOP/WHEN carry-type rule (KernelTemplates.h's TensorLaneTable::apply/
// carryTypedBody) already converts a round/branch result up to its slot's
// declared type -- through this same table's WIDEN statement -- before a
// LOOP/WHILE or WHEN/IF region's body ever returns here; a mismatch
// reaching this check is therefore always a template bug (the carry type
// was declared too narrow), never a legitimate widen to authorize.
std::vector<std::string> stableHloCheckCarried(StableHloLane& lane, const std::vector<std::string>& initial,
                                               const std::vector<std::string>& next) {
  if (initial.size() != next.size())
    THROW_EXCEPTION("StableHLO region changed its carried value count");
  for (size_t i = 0; i < initial.size(); ++i) {
    if (lane.shapeOf(initial[i]) != lane.shapeOf(next[i]))
      THROW_EXCEPTION("StableHLO region changed a carried value's shape");
    if (lane.typeOfValue(next[i]) != lane.typeOfValue(initial[i]))
      THROW_EXCEPTION("StableHLO region changed a carried value's type");
  }
  return next;
}

// One stablehlo.while / stablehlo.if body's emission (StableHloLane::regionDepth).
struct StableHloRegionScope {
  explicit StableHloRegionScope(StableHloLane& owner) : lane(owner) { ++lane.regionDepth; }
  ~StableHloRegionScope() { --lane.regionDepth; }
  StableHloRegionScope(const StableHloRegionScope&) = delete;
  StableHloRegionScope& operator=(const StableHloRegionScope&) = delete;
  StableHloLane& lane;
};

std::vector<std::string> stableHloLoop(StableHloLane& lane, const TensorArgs& args) {
  if (!args.body) THROW_EXCEPTION("StableHLO LOOP requires a body");
  const auto scalarType = stableHloTensorType({}, lane.positionType);
  const auto zero = lane.fresh(), one = lane.fresh();
  (*lane.body) << "    " << zero << " = stablehlo.constant dense<0> : " << scalarType
      << "\n    " << one << " = stablehlo.constant dense<1> : " << scalarType << "\n";
  lane.remember(zero, {}, lane.positionType);
  std::string limit;
  if (args.rounds.empty()) {
    if (args.bound < 0) THROW_EXCEPTION("StableHLO LOOP requires nonnegative rounds and a body");
    limit = lane.fresh();
    (*lane.body) << "    " << limit << " = stablehlo.constant dense<" << args.bound << "> : " << scalarType << "\n";
    lane.remember(limit, {}, lane.positionType);
  } else {
    if (args.rounds.size() != 1) THROW_EXCEPTION("StableHLO LOOP takes at most one dynamic round count");
    const std::string& rounds = args.rounds.front();
    const DataType roundsType = lane.typeOfValue(rounds);
    if (!DataTypeUtils::isZ(roundsType))
      THROW_EXCEPTION("StableHLO LOOP: a run-time trip count must be integral");
    const std::vector<LongType> roundsShape = lane.shapeOf(rounds);
    LongType total = 1;
    for (LongType dim : roundsShape) total *= dim;
    if (total != 1) THROW_EXCEPTION("StableHLO LOOP: a run-time trip count must hold one element");
    const std::string scalar = roundsShape.empty() ? rounds : lane.reshape(rounds, roundsShape, {}, roundsType);
    limit = roundsType == lane.positionType ? scalar : lane.rawConvert(scalar, {}, roundsType, lane.positionType);
  }
  std::vector<std::string> initial{zero};
  initial.insert(initial.end(), args.operands.begin(), args.operands.end());
  const auto types = stableHloValueTypes(lane, initial), tuple = lane.fresh();
  (*lane.body) << "    " << tuple << ":" << initial.size() << " = \"stablehlo.while\"("
      << stableHloValueNames(initial) << ") ({\n";
  auto block = [&]() {
    std::vector<std::string> parameters;
    (*lane.body) << "    ^bb0(";
    for (size_t i = 0; i < initial.size(); ++i) {
      const auto name = lane.fresh();
      const auto shape = lane.shapeOf(initial[i]);
      const DataType type = lane.typeOfValue(initial[i]);
      lane.remember(name, shape, type);
      (*lane.body) << (i ? ", " : "") << name << ": " << stableHloTensorType(shape, type);
      parameters.push_back(name);
    }
    (*lane.body) << "):\n";
    return parameters;
  };
  const auto conditionArgs = block();
  const auto condition = lane.fresh();
  (*lane.body) << "      " << condition << " = \"stablehlo.compare\"(" << conditionArgs[0] << ", " << limit
      << ") <{compare_type = #stablehlo<comparison_type SIGNED>, "
         "comparison_direction = #stablehlo<comparison_direction LT>}> : (" << scalarType << ", " << scalarType
      << ") -> tensor<i1>\n";
  lane.remember(condition, {}, BOOL);
  stableHloReturn(lane, {condition});
  (*lane.body) << "    }, {\n";
  const auto bodyArgs = block();
  const std::vector<std::string> carried(bodyArgs.begin() + 1, bodyArgs.end());
  const auto rawUpdated = [&]() {
    const StableHloRegionScope region(lane);
    return args.body(carried, bodyArgs[0]);
  }();
  const auto updated = stableHloCheckCarried(lane, args.operands, rawUpdated);
  const auto increment = lane.fresh();
  (*lane.body) << "      " << increment << " = stablehlo.add " << bodyArgs[0] << ", " << one << " : " << scalarType << "\n";
  lane.remember(increment, {}, lane.positionType);
  std::vector<std::string> next{increment};
  next.insert(next.end(), updated.begin(), updated.end());
  stableHloReturn(lane, next);
  (*lane.body) << "    }) : (" << types << ") -> (" << types << ")\n";
  return stableHloRegionResults(lane, tuple, initial, 1);
}

StableHloLane::Values StableHloLane::tensorizedLoop(LongType rounds, StableHloLane::Values carried,
                                                    const StableHloLane::LoopBody& body) {
  TensorArgs args;
  args.op = TensorOp::LOOP;
  args.bound = rounds;
  args.operands = std::move(carried);
  args.body = body;
  return stableHloLoop(*this, args);
}

// ExprOp::BOUNDED_LOOP: a stablehlo.while carrying (round counter, the
// per-element "still open" mask, the caller's own carried values...), the
// same shape stableHloLoop (TensorOp::LOOP) above already uses for its
// counter/carried tuple, plus the mask BOUNDED_LOOP's early-stop semantics
// need. Every round every element computes args.loopStep's next carried
// values and its own continue flag unconditionally (this lane presents the
// whole tensor at once, never one element at a time); an element whose mask
// has already gone false is select-frozen at its entering value instead of
// taking the step's output, "identical bits to native's break" per
// KernelExpr.h's own doc comment on this op, and the mask only ANDs toward
// false, never back toward true, so once frozen an element stays frozen for
// every remaining round. The outer trip count is the data-independent
// `args.loopCap` itself (there is no early global exit the way
// stableHloLoop's TensorOp::LOOP has none either): a frozen element's
// repeated no-op rounds cost extra text, never a different final value.
std::string stableHloBoundedLoop(StableHloLane& lane, const Args& args) {
  if (!args.loopInitial || !args.loopOutputs || !args.loopStep || args.loopCap < 0)
    THROW_EXCEPTION("StableHLO BOUNDED_LOOP requires its cap, carried values and body");
  if (args.loopCap == 0) {
    *args.loopOutputs = *args.loopInitial;
    return {};
  }
  const auto scalarType = stableHloTensorType({}, lane.positionType);
  const auto zero = lane.fresh(), limit = lane.fresh(), one = lane.fresh(), activeInit = lane.fresh();
  (*lane.body) << "    " << zero << " = stablehlo.constant dense<0> : " << scalarType << "\n    " << limit
               << " = stablehlo.constant dense<" << args.loopCap << "> : " << scalarType << "\n    " << one
               << " = stablehlo.constant dense<1> : " << scalarType << "\n    " << activeInit
               << " = stablehlo.constant dense<true> : " << lane.booleanType << "\n";
  lane.remember(zero, {}, lane.positionType);
  lane.remember(activeInit, lane.space, BOOL);
  std::vector<std::string> initial{zero, activeInit};
  initial.insert(initial.end(), args.loopInitial->begin(), args.loopInitial->end());
  const auto types = stableHloValueTypes(lane, initial), tuple = lane.fresh();
  (*lane.body) << "    " << tuple << ":" << initial.size() << " = \"stablehlo.while\"(" << stableHloValueNames(initial)
               << ") ({\n";
  auto block = [&]() {
    std::vector<std::string> parameters;
    (*lane.body) << "    ^bb0(";
    for (size_t i = 0; i < initial.size(); ++i) {
      const auto name = lane.fresh();
      const auto shape = lane.shapeOf(initial[i]);
      const DataType type = lane.typeOfValue(initial[i]);
      lane.remember(name, shape, type);
      (*lane.body) << (i ? ", " : "") << name << ": " << stableHloTensorType(shape, type);
      parameters.push_back(name);
    }
    (*lane.body) << "):\n";
    return parameters;
  };
  const auto conditionArgs = block();
  const auto condition = lane.fresh();
  (*lane.body) << "      " << condition << " = \"stablehlo.compare\"(" << conditionArgs[0] << ", " << limit
               << ") <{compare_type = #stablehlo<comparison_type SIGNED>, "
                  "comparison_direction = #stablehlo<comparison_direction LT>}> : (" << scalarType << ", "
               << scalarType << ") -> tensor<i1>\n";
  lane.remember(condition, {}, BOOL);
  stableHloReturn(lane, {condition});
  (*lane.body) << "    }, {\n";
  const auto bodyArgs = block();
  const std::string& active = bodyArgs[1];
  const std::vector<std::string> carried(bodyArgs.begin() + 2, bodyArgs.end());
  const auto rawNext = args.loopStep(carried);
  if (rawNext.size() != carried.size() + 1)
    THROW_EXCEPTION("StableHLO BOUNDED_LOOP body must return every carried value plus one boolean continue flag");
  const std::vector<std::string> nextCarried(rawNext.begin(), rawNext.end() - 1);
  const std::string& stillOpen = rawNext.back();
  if (lane.typeOfValue(stillOpen) != BOOL)
    THROW_EXCEPTION("StableHLO BOUNDED_LOOP body's trailing continue flag must be BOOL");
  const auto checkedNext = stableHloCheckCarried(lane, *args.loopInitial, nextCarried);
  std::vector<std::string> frozen(checkedNext.size());
  for (size_t i = 0; i < checkedNext.size(); ++i) {
    const auto out = lane.fresh();
    const DataType type = lane.typeOfValue(carried[i]);
    const auto shape = lane.shapeOf(carried[i]);
    (*lane.body) << "      " << out << " = stablehlo.select " << active << ", " << checkedNext[i] << ", "
                 << carried[i] << " : " << lane.booleanType << ", " << stableHloTensorType(shape, type) << "\n";
    lane.remember(out, shape, type);
    frozen[i] = out;
  }
  const auto nextActive = lane.fresh();
  (*lane.body) << "      " << nextActive << " = stablehlo.and " << active << ", " << stillOpen << " : "
               << lane.booleanType << "\n";
  lane.remember(nextActive, lane.space, BOOL);
  const auto increment = lane.fresh();
  (*lane.body) << "      " << increment << " = stablehlo.add " << bodyArgs[0] << ", " << one << " : " << scalarType
               << "\n";
  lane.remember(increment, {}, lane.positionType);
  std::vector<std::string> next{increment, nextActive};
  next.insert(next.end(), frozen.begin(), frozen.end());
  stableHloReturn(lane, next);
  (*lane.body) << "    }) : (" << types << ") -> (" << types << ")\n";
  *args.loopOutputs = stableHloRegionResults(lane, tuple, initial, 2);
  return {};
}

std::vector<std::string> stableHloWhen(StableHloLane& lane, const TensorArgs& args) {
  if (args.operands.empty() || !args.body) THROW_EXCEPTION("StableHLO WHEN requires a condition and a body");
  const auto condition = args.operands[0];
  if (lane.typeOfValue(condition) != BOOL || kernelspec::kernel_templates::elementsOf(lane.shapeOf(condition)) != 1)
    THROW_EXCEPTION("StableHLO WHEN condition must be one boolean");
  const auto predicate = lane.reshape(condition, lane.shapeOf(condition), {}, BOOL);
  const std::vector<std::string> initial(args.operands.begin() + 1, args.operands.end());
  const auto types = stableHloValueTypes(lane, initial), tuple = lane.fresh();
  (*lane.body) << "    ";
  if (!initial.empty()) (*lane.body) << tuple << ":" << initial.size() << " = ";
  (*lane.body) << "\"stablehlo.if\"(" << predicate << ") ({\n";
  const auto rawUpdated = [&]() {
    const StableHloRegionScope region(lane);
    return args.body(initial, condition);
  }();
  const auto updated = stableHloCheckCarried(lane, initial, rawUpdated);
  stableHloReturn(lane, updated);
  (*lane.body) << "    }, {\n";
  stableHloReturn(lane, initial);
  (*lane.body) << "    }) : (tensor<i1>) -> (" << types << ")\n";
  return stableHloRegionResults(lane, tuple, initial);
}

// A MATMUL row's K-contraction (ContractTemplates.h's MatmulProgram, folded
// in generically through kernelspec::admitContract/emitContract -- the same
// machinery ACL's AclKernelExprLane already drives), emitted as
// stablehlo.dot_general: Emitter<Lane>::contract (KernelTemplates.h) builds
// `args.operands = {left, right}`, `args.axes = {-1, rightK}` -- the left
// operand's own contracting axis is always its last one (so any caller whose
// left operand's K axis is not already trailing must transpose it first, the
// same contract ACL's Emitter::contract documents), the right operand's from
// `rightK` (default -2: [..., K, N]). Accumulation follows lane.compute,
// independently of
// TensorTokenArgs::type (the right operand's storage). The right operand is
// widened to that compute type here because the shared template widens only
// the left operand. `args.shape` is the contraction's result shape.
std::vector<std::string> stableHloContract(StableHloLane& lane, const TensorArgs& args) {
  if (args.operands.size() != 2) {
    const std::string message =
        "StableHloLane: CONTRACT needs exactly 2 operands, got " + std::to_string(args.operands.size());
    THROW_EXCEPTION(message.c_str());
    return {};
  }
  if (args.axes.size() != 2) {
    const std::string message =
        "StableHloLane: CONTRACT needs exactly 2 contracting axes, got " + std::to_string(args.axes.size());
    THROW_EXCEPTION(message.c_str());
    return {};
  }
  // TensorTokenArgs::type describes the right operand's storage, not the
  // accumulator. KernelSpec's type binding alone chooses accumulation.
  const DataType resultType = lane.compute;
  const std::vector<LongType> leftShape = lane.shapeOf(args.operands[0]);
  const std::vector<LongType> rightShape = lane.shapeOf(args.operands[1]);
  const int leftRank = static_cast<int>(leftShape.size());
  const int rightRank = static_cast<int>(rightShape.size());
  const int leftAxis = args.axes[0] < 0 ? leftRank + args.axes[0] : args.axes[0];
  const int rightAxis = args.axes[1] < 0 ? rightRank + args.axes[1] : args.axes[1];
  if (leftAxis < 0 || leftAxis >= leftRank || rightAxis < 0 || rightAxis >= rightRank ||
      leftShape[static_cast<size_t>(leftAxis)] != rightShape[static_cast<size_t>(rightAxis)])
    THROW_EXCEPTION("StableHLO CONTRACT has incompatible contracting dimensions");
  // A presented CONTRACT has shared leading batch coordinates, then the
  // independent left/right coordinates. The central result rank determines
  // how many leading coordinates are shared; validate the entire result
  // shape, never guess a framework op or silently duplicate batch axes.
  const int batchRank = leftRank + rightRank - 2 - static_cast<int>(args.shape.size());
  if (batchRank < 0 || batchRank > leftAxis || batchRank > rightAxis)
    THROW_EXCEPTION("StableHLO CONTRACT has an incompatible result rank");
  std::vector<LongType> batches, expected;
  for (int d = 0; d < batchRank; ++d) {
    if (leftShape[static_cast<size_t>(d)] != rightShape[static_cast<size_t>(d)])
      THROW_EXCEPTION("StableHLO CONTRACT batch dimensions differ");
    batches.push_back(d);
    expected.push_back(leftShape[static_cast<size_t>(d)]);
  }
  for (int d = batchRank; d < leftRank; ++d)
    if (d != leftAxis) expected.push_back(leftShape[static_cast<size_t>(d)]);
  for (int d = batchRank; d < rightRank; ++d)
    if (d != rightAxis) expected.push_back(rightShape[static_cast<size_t>(d)]);
  if (expected != args.shape) THROW_EXCEPTION("StableHLO CONTRACT result shape differs from its presentation");
  // Each operand converts from the type its statement recorded (shapeOf above
  // already requires the record), not one assumed to be resultType, so a
  // right/weight operand the caller has not separately widened converts too.
  const std::string leftValue =
      lane.convertShaped(args.operands[0], leftShape, lane.typeOfValue(args.operands[0]), resultType);
  const std::string rightValue =
      lane.convertShaped(args.operands[1], rightShape, lane.typeOfValue(args.operands[1]), resultType);
  const std::string result = lane.fresh();
  // Request full f32 product precision, rather than the target's reduced-
  // precision dot default. This is not a SERIAL_FMA association guarantee;
  // the central program must choose that order before reaching CONTRACT.
  (*lane.body) << "    " << result << " = stablehlo.dot_general " << leftValue << ", " << rightValue
               << ", batching_dims = " << dimsText(batches) << " x " << dimsText(batches)
               << ", contracting_dims = [" << leftAxis << "] x [" << rightAxis << "]"
               << ", precision = [HIGHEST, HIGHEST] : (" << stableHloTensorType(leftShape, resultType) << ", "
               << stableHloTensorType(rightShape, resultType) << ") -> " << stableHloTensorType(args.shape, resultType) << "\n";
  lane.remember(result, args.shape, resultType);
  return {result};
}

const TensorLaneTable<StableHloLane>& stableHloTensorTable() {
  static const TensorLaneTable<StableHloLane> table = [] {
    TensorLaneTable<StableHloLane> lane;
    // READ and OFFSET are the central structural expansions over PERMUTE /
    // PREFIX / RESHAPE / IOTA / BROADCAST / FILL; stablehlo elementwise ops
    // take equal shapes, so an expanded READ is presented broadcast. BELOW
    // stays a statement: this lane streams folds through CHUNK, whose
    // bounds move at run time (affinePosition).
    lane.expand(TensorOp::READ)
        .presentsBroadcast()
        .expand(TensorOp::OFFSET)
        .emit(TensorOp::PERMUTE, stableHloPermute)
        .emit(TensorOp::PREFIX, stableHloPrefix)
        .emit(TensorOp::IOTA, stableHloIota)
        .emit(TensorOp::WIDEN, stableHloWiden)
        .emit(TensorOp::NARROW, stableHloNarrow)
        .emit(TensorOp::FILL, stableHloFill)
        .emit(TensorOp::BROADCAST, stableHloBroadcast)
        .emit(TensorOp::PAD, stableHloPad)
        .emit(TensorOp::WINDOW, stableHloWindow)
        .emit(TensorOp::TREE_FOLD, stableHloTreeFold)
        .emit(TensorOp::CONTRACT, stableHloContract)
        .emit(TensorOp::TAKE, stableHloTake)
        .emit(TensorOp::SELECT, stableHloSelect)
        .emit(TensorOp::RESHAPE, stableHloReshape)
        .emit(TensorOp::HALVES, stableHloHalves)
        .emit(TensorOp::BELOW, stableHloBelow)
        .emit(TensorOp::CHUNK, stableHloChunk)
        .emit(TensorOp::POSITIONS, stableHloPositions)
        .emit(TensorOp::PRECEDES, stableHloPrecedes)
        .emit(TensorOp::LOOP, stableHloLoop)
        // ADR-0194: stableHloLoop lowers a run-time integral trip count
        // (args.rounds) directly into stablehlo.while's loop limit.
        .runtimeLoopRounds()
        .emit(TensorOp::WHEN, stableHloWhen)
        // U26 unit 2 step 3: WINDOW and the serial TREE_FOLD are lowered (above), so
        // wholeSpaceNormReady() is declared: the WINDOWED families (lrn, lrn_bp -- the serial
        // {1, 0} tree nativeNormOrder states for them) are admitted through their two tokens.
        // GATHER_ROW and CLASS_POSITION are deliberately NOT mapped: the row-statistics NORM
        // families need them with the block tree this lane never states, so those rows stay
        // declined by presentation (the typed token rejection names the missing primitive),
        // exactly as before this step.
        .wholeSpaceNormReady();
    // Association is the central ReduceOrder expansion, never a compiler-
    // chosen stablehlo.reduce tree. Geometry and dtype admission remain central.
    lane.expand(TensorOp::REDUCE);
    // CONTRACT's stableHloContract statement emits a stablehlo.dot_general
    // tile product; PJRT lowers that to the TPU's MXU for these operand
    // types. A CONTRACT whose type this does not cover, or whose device
    // profile lacks MATRIX_UNIT, is EXPANDed (ContractOrder::expand) by the
    // central dispatcher instead -- table data the dispatcher reads, never a
    // lane-side device check.
    lane.covers(TensorOp::CONTRACT, {HALF, BFLOAT16, FLOAT32})
        .require(TensorOp::CONTRACT, kernelspec::DeviceCapability::MATRIX_UNIT);
    // stableHloContract converts each operand from its recorded storage to
    // lane.compute and emits dot_general in that type, so its result is its
    // accumulator: every covered storage pair into a covered compute type.
    lane.contracts(kernelspec::denseContractSignatures({HALF, BFLOAT16, FLOAT32}, {HALF, BFLOAT16, FLOAT32},
                                                       {HALF, BFLOAT16, FLOAT32}));
    // coversMonoid(MOMENTS, ...) is admission documentation, not an admission gate here: REDUCE is
    // lane.expand(TensorOp::REDUCE) above, and TensorLaneTable::monoidTypeRejection (KernelTemplates.h)
    // answers "" unconditionally unless mode(REDUCE) == EMIT, so this declaration changes no admitted
    // reduce's meaning -- VARIANCE/STANDARD_DEVIATION's MOMENTS pass (ReduceContract.h) already admits
    // on this lane purely through admitPasses's EXPAND branch.
    lane.coversMonoid(kernelspec::ReduceMonoid::MOMENTS, {DataType::FLOAT32, DataType::DOUBLE});
    lane.declareValueType(
        +[](const StableHloLane& l, const std::string& value) -> DataType { return l.typeOfValue(value); });
    lane.seal(kernelspec::kEngineStableHlo);
    return lane;
  }();
  return table;
}

// Track B (whole-lane per-position design §3.2, ADR-0159): TRANSLATE-route ORDER/1 registrations
// for the non-paired sort family StableHLO implements natively via a region-bearing stablehlo.sort
// (emitStableHloSort below). One row per storage type applyStableHloCapabilities declares this
// engine actually holds, so this list stays the single source of truth instead of a second,
// independently-maintained dtype list. The paired sorts (a key carrying a companion operand), top_k and
// in_top_k register too: they are ONE variadic stablehlo.sort over (key, companion) -- for top_k the companion is
// the position iota, so the values and the indices of a call are permuted by the same stable sort and cannot
// disagree on a tie -- followed by a static slice of the first k positions (emitStableHloOrderSort below).
// ADR-0184: the type legalizations this lowering applies, declared from the lane's own registration (a legalization
// is a claim only where a lowering applies it): DOUBLE as its 64-bit pattern in a ui64 tensor computed by the exact
// soft binary64 (FP64_SOFT_EXACT) and an FP8 value as its UINT8 code (stableHloCarrierType), with the central FP8
// compositions (ConversionCompositions.h) as the FP8 widen / narrow and the PJRT boundary (PjrtClientManager.cpp) a
// plain byte copy for both. Idempotent and additive per engine, so every path that
// reads what the engine holds (the tables' registration, the ordering mappings below) declares it first.
void declareStableHloTypeLegalizations() {
  kernelspec::registerEngineTypeLegalizations(
      kernelspec::kEngineStableHlo,
      kernelspec::typeLegalizationBit(kernelspec::TypeLegalization::FP64_SOFT_EXACT) |
          kernelspec::typeLegalizationBit(kernelspec::TypeLegalization::FP8_WIDEN_NARROW));
}

std::vector<kernelspec::ProgramApiMapping> stableHloOrderApiMappings() {
  std::vector<kernelspec::ProgramApiMapping> mappings;
  declareStableHloTypeLegalizations();
  kernelspec::DeviceProfile capabilities;
  capabilities.engine = kernelspec::kEngineStableHlo;
  capabilities.deviceId = "tpu";
  kernelspec::applyStableHloCapabilities(capabilities);
  // The storage types the engine holds: the ones the device holds natively, and the DOUBLE and FP8 arrays its
  // lowering carries (stableHloCarrierType) -- the ordering emission ranks a DOUBLE key by its monotone ui64 key and
  // an FP8 key by its widened FLOAT32 value, the stored key riding along (emitStableHloOrderSort).
  std::vector<DataType> held = capabilities.storageTypes;
  for (DataType legalized : {DataType::DOUBLE, DataType::FLOAT8, DataType::FLOAT8_E5M2})
    if (capabilities.holdsStorage(legalized)) held.push_back(legalized);
  for (DataType type : held) {
    for (bool paired : {false, true})
      for (bool tad : {false, true})
        mappings.push_back(kernelspec::sortRegionMapping("stablehlo", paired ? (tad ? "sort_pair_tad" : "sort_pair")
                                                                              : (tad ? "sort_tad" : "sort"),
                                                          1, type, paired, tad, kernelspec::ProgramRoute::TRANSLATE));
    for (DataType indexType : {DataType::INT32, DataType::INT64})
      mappings.push_back(kernelspec::topkRegionMapping("stablehlo", "top_k", 1, type, indexType,
                                                        kernelspec::ProgramRoute::TRANSLATE));
    mappings.push_back(kernelspec::inTopKRegionMapping("stablehlo", "in_top_k", 1, type,
                                                        kernelspec::ProgramRoute::TRANSLATE));
  }
  return mappings;
}

// Appends one stable, region-bearing stablehlo.sort (ADR-0159/Track B) to lane.body over `operands`, all of `shape`
// and each its own recorded type: operand 0 is the KEY, the others ride along with it. The comparator reads the key
// only (its block arguments are lhs_0, rhs_0, lhs_1, rhs_1, ...) and answers "lhs ranks strictly before rhs".
// is_stable keeps a pair the comparator calls equal in INPUT order, which is ascending original index in BOTH
// directions -- helpers/top_k.h legacySortComesBefore's tie rule -- so a descending sort is a descending
// comparator, never an ascending sort followed by a reverse (that would reverse ties). NaN ranks as the greatest
// value, last ascending and first descending, and the comparator tests it explicitly: every ordered comparison with
// a NaN is false, so a bare LT/GT would call a NaN "equal" to every key, an inconsistent order a sort leaves
// undefined.
//   float key    ascending : (lhs is a number and rhs is NaN) or lhs < rhs
//                descending: (lhs is NaN and rhs is a number) or lhs > rhs
//   other keys   ascending : lhs < rhs          descending : lhs > rhs   (signed / unsigned / bool compare type)
// Returns the sorted operands' SSA names, each already lane.remember()'d at `shape` and its own type.
std::vector<std::string> emitStableHloOrderSort(StableHloLane& lane, const std::vector<std::string>& operands,
                                                const std::vector<LongType>& shape, LongType axis, bool descending) {
  if (operands.empty()) THROW_EXCEPTION("StableHloKernelExprEmitter: stablehlo.sort needs a key operand");
  // An FP8 key is its UINT8 code (stableHloCarrierType, TypeLegalization::FP8_WIDEN_NARROW), which orders as a float
  // only once widened: the sort ranks the FLOAT32 value (the central widening, exact for every FP8 value) and the
  // stored key rides along as one more operand, so the result is the FP8 key in the permutation the float key gave,
  // a tie (+0 against -0, equal values) keeping its input order.
  if (isFp8Format(lane.typeOfValue(operands[0]))) {
    std::vector<std::string> keyed{lane.convertShaped(operands[0], shape, lane.typeOfValue(operands[0]), FLOAT32)};
    keyed.insert(keyed.end(), operands.begin(), operands.end());
    std::vector<std::string> sorted = emitStableHloOrderSort(lane, keyed, shape, axis, descending);
    sorted.erase(sorted.begin());
    return sorted;
  }
  // A DOUBLE key is its 64-bit pattern, which orders as a float only through its monotone key (MonotoneKey.h: the
  // unsigned order of the keys is the numeric order, every NaN the greatest, +0 and -0 one key): the sort ranks that
  // ui64 key and the stored key rides along as one more operand, so the result is the DOUBLE key in the permutation
  // the numeric order gave, a tie (+0 against -0, equal values, NaNs) keeping its input order.
  if (lane.typeOfValue(operands[0]) == DOUBLE) {
    StableHloSoft soft(lane, shape);
    const std::string key = kernelspec::monotoneKey(soft, operands[0], kernelspec::kSoftF64, /*nanLeast=*/false);
    lane.remember(key, shape, UINT64);
    std::vector<std::string> keyed{key};
    keyed.insert(keyed.end(), operands.begin(), operands.end());
    std::vector<std::string> sorted = emitStableHloOrderSort(lane, keyed, shape, axis, descending);
    sorted.erase(sorted.begin());
    return sorted;
  }
  std::vector<DataType> types;
  std::vector<std::string> scalarTypes;
  std::ostringstream names, tensorTypes;
  for (size_t i = 0; i < operands.size(); ++i) {
    types.push_back(lane.typeOfValue(operands[i]));
    scalarTypes.push_back(stableHloTensorType({}, types.back()));
    names << (i ? ", " : "") << operands[i];
    tensorTypes << (i ? ", " : "") << stableHloTensorType(shape, types.back());
  }
  const bool single = operands.size() == 1;
  const std::string boolScalarType = stableHloTensorType({}, BOOL);
  const std::string tuple = lane.fresh();
  (*lane.body) << "    " << tuple;
  if (!single) (*lane.body) << ":" << operands.size();
  (*lane.body) << " = \"stablehlo.sort\"(" << names.str() << ") ({\n    ^bb0(";
  std::vector<std::string> lhs, rhs;
  for (size_t i = 0; i < operands.size(); ++i) {
    lhs.push_back(lane.fresh());
    rhs.push_back(lane.fresh());
    (*lane.body) << (i ? ", " : "") << lhs[i] << ": " << scalarTypes[i] << ", " << rhs[i] << ": " << scalarTypes[i];
  }
  (*lane.body) << "):\n";
  const std::string comparison = stableHloComparisonType(types[0]);
  const auto compare = [&](const std::string& a, const std::string& b, const char* type, const char* direction) {
    const std::string result = lane.fresh();
    (*lane.body) << "      " << result << " = \"stablehlo.compare\"(" << a << ", " << b
                 << ") <{compare_type = #stablehlo<comparison_type " << type
                 << ">, comparison_direction = #stablehlo<comparison_direction " << direction << ">}> : ("
                 << scalarTypes[0] << ", " << scalarTypes[0] << ") -> " << boolScalarType << "\n";
    return result;
  };
  const auto combine = [&](const char* op, const std::string& a, const std::string& b) {
    const std::string result = lane.fresh();
    (*lane.body) << "      " << result << " = stablehlo." << op << " " << a << ", " << b << " : " << boolScalarType
                 << "\n";
    return result;
  };
  std::string before = compare(lhs[0], rhs[0], comparison.c_str(), descending ? "GT" : "LT");
  if (kernelspec::elementTypeInfo(types[0]).isFloat()) {
    // The ordered FLOAT comparisons are false for a NaN: lhs != lhs holds exactly for a NaN, lhs == lhs for a number.
    const std::string leftFlag = compare(lhs[0], lhs[0], comparison.c_str(), descending ? "NE" : "EQ");
    const std::string rightFlag = compare(rhs[0], rhs[0], comparison.c_str(), descending ? "EQ" : "NE");
    const std::string lead = combine("and", leftFlag, rightFlag);
    before = combine("or", lead, before);
  }
  (*lane.body) << "      \"stablehlo.return\"(" << before << ") : (" << boolScalarType << ") -> ()\n"
               << "    }) {dimension = " << axis << " : i64, is_stable = true} : (" << tensorTypes.str() << ") -> "
               << (single ? tensorTypes.str() : "(" + tensorTypes.str() + ")") << "\n";
  std::vector<std::string> results;
  for (size_t i = 0; i < operands.size(); ++i) {
    const std::string result = single ? tuple : tuple + "#" + std::to_string(i);
    lane.remember(result, shape, types[i]);
    results.push_back(result);
  }
  return results;
}

// TokenTensorPrograms.h's ordered sorts: emitStableHloOrderSort's one stable stablehlo.sort over the key (and, for a pair,
// its payload, which rides along and is permuted by the same stable sort of the key).
std::string StableHloLane::sortAxis(const std::string& value, const std::vector<LongType>& shape, DataType /*type*/,
                                    size_t axis, bool descending) {
  if (axis >= shape.size()) THROW_EXCEPTION("StableHLO sortAxis axis is out of range");
  return emitStableHloOrderSort(*this, {value}, shape, static_cast<LongType>(axis), descending).at(0);
}
std::pair<std::string, std::string> StableHloLane::sortPairsAxis(const std::string& keys, const std::string& payload,
                                                                 const std::vector<LongType>& shape,
                                                                 DataType /*keyType*/, DataType /*payloadType*/,
                                                                 size_t axis) {
  if (axis >= shape.size()) THROW_EXCEPTION("StableHLO sortPairsAxis axis is out of range");
  const std::vector<std::string> sorted =
      emitStableHloOrderSort(*this, {keys, payload}, shape, static_cast<LongType>(axis), false);
  return {sorted.at(0), sorted.at(1)};
}

// `value` (shape `shape`, type `type`) restricted to the positions [from, to) of `axis`: one stablehlo.slice in the
// text form extract() establishes. Returns the SSA name, remember()'d at the sliced shape.
std::string stableHloSliceAxis(StableHloLane& lane, const std::string& value, const std::vector<LongType>& shape,
                               DataType type, size_t axis, LongType from, LongType to) {
  std::vector<LongType> start(shape.size(), 0), limit = shape, strides(shape.size(), 1), result = shape;
  start[axis] = from;
  limit[axis] = to;
  result[axis] = to - from;
  const std::string sliced = lane.fresh();
  (*lane.body) << "    " << sliced << " = \"stablehlo.slice\"(" << value << ") <{start_indices = array<i64: "
               << StableHloLane::joinIndices(start) << ">, limit_indices = array<i64: "
               << StableHloLane::joinIndices(limit) << ">, strides = array<i64: " << StableHloLane::joinIndices(strides)
               << ">}> : (" << stableHloTensorType(shape, type) << ") -> " << stableHloTensorType(result, type) << "\n";
  lane.remember(sliced, result, type);
  return sliced;
}

// The OR of `flags` (BOOL, shape `shape`) along its last axis as a tensor without that axis: halve the axis until one
// column remains (slice both halves, pad the shorter with false, OR them). OR is exact and associative, so the
// grouping is free; nothing here is a floating-point fold.
std::string stableHloAnyAlongLast(StableHloLane& lane, std::string flags, std::vector<LongType> shape) {
  const size_t axis = shape.size() - 1;
  const std::string no = lane.fresh();
  (*lane.body) << "    " << no << " = stablehlo.constant dense<false> : " << stableHloTensorType({}, BOOL) << "\n";
  lane.remember(no, {}, BOOL);
  while (shape[axis] > 1) {
    const LongType width = shape[axis], half = (width + 1) / 2;
    const std::string left = stableHloSliceAxis(lane, flags, shape, BOOL, axis, 0, half);
    std::string right = stableHloSliceAxis(lane, flags, shape, BOOL, axis, half, width);
    std::vector<LongType> halfShape = shape;
    halfShape[axis] = half;
    if (width - half < half) {
      std::vector<LongType> rightShape = shape;
      rightShape[axis] = width - half;
      right = lane.padAxis(right, rightShape, BOOL, axis, 0, half - (width - half), no);
    }
    const std::string merged = lane.fresh();
    (*lane.body) << "    " << merged << " = stablehlo.or " << left << ", " << right << " : "
                 << stableHloTensorType(halfShape, BOOL) << "\n";
    lane.remember(merged, halfShape, BOOL);
    flags = merged;
    shape = halfShape;
  }
  const std::vector<LongType> reduced(shape.begin(), shape.end() - 1);
  return lane.reshape(flags, shape, reduced, BOOL);
}

// (l) LaneKernelStatus (KernelLaneTables.h) on this whole-tensor lane. The record is a value of the module: the INT32
// [KERNEL_STATUS_WORDS] words StableHloGraphLowering::lower seeds cleared and returns as the module's last result
// (StableHloLoweringResult::statusRecordResult). A claim is a reduction, no atomic: the first presented element (C
// order) whose `refuse` holds names the position and limit, and the words take `code` with them only while word 0 is
// still KERNEL_STATUS_OK, so the module's first claim stays (the first-claim rule of execution/KernelStatusRecord.h).
// `position` and `limit` are integral values of the refusal's shape or of one element. The executor reads the words
// after the module's output readback (TpuGraphBackend::executeSegment, TpuEagerExecutor) and fails the call with
// describeKernelStatus() of a claim. A claim inside a stablehlo.while / stablehlo.if body would name values the record
// after the region cannot reach, so it is refused (regionDepth); every claim site records after its loop.
void StableHloLane::recordKernelStatus(const Value& refuse, int32_t code, const Value& position, const Value& limit) {
  if (code <= KERNEL_STATUS_OK) THROW_EXCEPTION("StableHloLane: recordKernelStatus records a positive status code only");
  if (regionDepth != 0)
    THROW_EXCEPTION("StableHloLane: recordKernelStatus inside a stablehlo.while / stablehlo.if body");
  if (kernel.statusRecordInput < 0 || static_cast<size_t>(kernel.statusRecordInput) >= kernel.inputs.size())
    THROW_EXCEPTION("StableHloLane: recordKernelStatus in a kernel that binds no status record");
  const kernelspec::SlotOperand& record = kernel.inputs[static_cast<size_t>(kernel.statusRecordInput)];
  const std::vector<LongType> words{static_cast<LongType>(KERNEL_STATUS_WORDS)};
  if (record.role != kernelspec::OperandRole::STATUS_RECORD || record.type != INT32 || record.shape != words)
    THROW_EXCEPTION("StableHloLane: the kernel's status record input is not an INT32 [KERNEL_STATUS_WORDS] record");
  const auto held = values.find(record.id);
  if (held == values.end()) THROW_EXCEPTION("StableHloLane: the kernel status record has no SSA value");
  const std::vector<LongType> refuseShape = shapeOf(refuse);
  const LongType n = kernelspec::kernel_templates::elementsOf(refuseShape);
  // No presented element, so none refuses.
  if (n == 0) return;
  const std::vector<LongType> flat{n}, one{1}, scalar{};
  const auto constant = [&](const std::vector<LongType>& shape, DataType type, const std::string& literal) {
    const std::string result = fresh();
    (*body) << "    " << result << " = stablehlo.constant dense<" << literal << "> : " << stableHloTensorType(shape, type)
            << "\n";
    remember(result, shape, type);
    return result;
  };
  const auto binary = [&](const char* opcode, const std::string& a, const std::string& b,
                          const std::vector<LongType>& shape, DataType type) {
    const std::string result = fresh();
    (*body) << "    " << result << " = stablehlo." << opcode << " " << a << ", " << b << " : "
            << stableHloTensorType(shape, type) << "\n";
    remember(result, shape, type);
    return result;
  };
  const auto compare = [&](const char* direction, const std::string& a, const std::string& b,
                           const std::vector<LongType>& shape, DataType type) {
    const std::string result = fresh(), text = stableHloTensorType(shape, type);
    (*body) << "    " << result << " = \"stablehlo.compare\"(" << a << ", " << b
            << ") <{compare_type = #stablehlo<comparison_type SIGNED>, comparison_direction = "
               "#stablehlo<comparison_direction "
            << direction << ">}> : (" << text << ", " << text << ") -> " << stableHloTensorType(shape, BOOL) << "\n";
    remember(result, shape, BOOL);
    return result;
  };
  const auto select = [&](const std::string& predicate, const std::string& a, const std::string& b,
                          const std::vector<LongType>& shape, DataType type) {
    const std::string result = fresh();
    (*body) << "    " << result << " = stablehlo.select " << predicate << ", " << a << ", " << b << " : "
            << stableHloTensorType(shape, BOOL) << ", " << stableHloTensorType(shape, type) << "\n";
    remember(result, shape, type);
    return result;
  };
  // A one-element [1] value spread over `to`.
  const auto spread = [&](const std::string& value, const std::vector<LongType>& to, DataType type) {
    const std::string result = fresh();
    (*body) << "    " << result << " = stablehlo.broadcast_in_dim " << value << ", dims = [0] : ("
            << stableHloTensorType(one, type) << ") -> " << stableHloTensorType(to, type) << "\n";
    remember(result, to, type);
    return result;
  };
  // An integral operand of the refusal's shape, or of one element (spread over it), as INT64 [n]: widened into the
  // position type through the lane's conversion rules, never narrowed.
  const auto flatWord = [&](const Value& value, const char* what) {
    const std::vector<LongType> shape = shapeOf(value);
    const LongType count = kernelspec::kernel_templates::elementsOf(shape);
    if (count != 1 && shape != refuseShape) {
      const std::string message =
          std::string("StableHloLane: recordKernelStatus ") + what + " is neither the refusal's shape nor one element";
      THROW_EXCEPTION(message.c_str());
    }
    const DataType type = typeOfValue(value);
    const std::string wide = type == positionType ? value : convertShaped(value, shape, type, positionType);
    if (count == n) return reshape(wide, shape, flat, positionType);
    return spread(reshape(wide, shape, one, positionType), flat, positionType);
  };
  // The raw boolean refusal over the flat elements; an integral one is its nonzero test.
  const std::string refused =
      typeOfValue(refuse) == BOOL
          ? reshape(refuse, refuseShape, flat, BOOL)
          : compare("NE", flatWord(refuse, "refusal"), constant(flat, positionType, "0"), flat, positionType);
  // The first refusing element: the minimum over select(refused, element, n), halved until one remains (slice both
  // halves, pad the shorter with n). An integer minimum is exact and associative, so the grouping is free.
  const std::string element = fresh();
  (*body) << "    " << element << " = stablehlo.iota dim = 0 : " << stableHloTensorType(flat, positionType) << "\n";
  remember(element, flat, positionType);
  const std::string none = std::to_string(n);
  std::string first = select(refused, element, constant(flat, positionType, none), flat, positionType);
  std::vector<LongType> width = flat;
  const std::string pad = constant(scalar, positionType, none);
  while (width[0] > 1) {
    const LongType extent = width[0], half = (extent + 1) / 2;
    const std::string left = stableHloSliceAxis(*this, first, width, positionType, 0, 0, half);
    std::string right = stableHloSliceAxis(*this, first, width, positionType, 0, half, extent);
    if (extent - half < half) right = padAxis(right, {extent - half}, positionType, 0, 0, half - (extent - half), pad);
    first = binary("minimum", left, right, {half}, positionType);
    width = {half};
  }
  const std::string any = compare("LT", first, constant(one, positionType, none), one, positionType);
  // An operand's word at the first refusing element. dynamic_slice clamps its start, so `n` (nothing refuses) reads a
  // word the record's select below discards.
  const std::string start = reshape(first, one, scalar, positionType);
  const auto pick = [&](const std::string& wide) {
    if (n == 1) return wide;
    const std::string result = fresh();
    (*body) << "    " << result << " = \"stablehlo.dynamic_slice\"(" << wide << ", " << start
            << ") <{slice_sizes = array<i64: 1>}> : (" << stableHloTensorType(flat, positionType) << ", "
            << stableHloTensorType(scalar, positionType) << ") -> " << stableHloTensorType(one, positionType) << "\n";
    remember(result, one, positionType);
    return result;
  };
  // Words 1-4 of a 64-bit value, decodeKernelStatus's order: its low 32 bits (masked, converted to UINT32, which holds
  // them exactly, and reinterpreted as INT32) and its high 32 bits (the arithmetic shift, which INT32 holds exactly).
  const auto lowWord = [&](const std::string& value) {
    const std::string masked = binary("and", value, constant(one, positionType, "4294967295"), one, positionType);
    const std::string bits = rawConvert(masked, one, positionType, UINT32);
    const std::string result = fresh();
    (*body) << "    " << result << " = stablehlo.bitcast_convert " << bits << " : (" << stableHloTensorType(one, UINT32)
            << ") -> " << stableHloTensorType(one, INT32) << "\n";
    remember(result, one, INT32);
    return result;
  };
  const auto highWord = [&](const std::string& value) {
    const std::string shifted = binary("shift_right_arithmetic", value, constant(one, positionType, "32"), one,
                                       positionType);
    return rawConvert(shifted, one, positionType, INT32);
  };
  const std::string at = pick(flatWord(position, "position"));
  const std::string bound = pick(flatWord(limit, "limit"));
  const std::vector<std::string> parts{constant(one, INT32, std::to_string(code)), lowWord(at), highWord(at),
                                       lowWord(bound), highWord(bound)};
  const std::string claimed = fresh();
  (*body) << "    " << claimed << " = \"stablehlo.concatenate\"(";
  for (size_t i = 0; i < parts.size(); ++i) (*body) << (i ? ", " : "") << parts[i];
  (*body) << ") <{dimension = 0}> : (";
  for (size_t i = 0; i < parts.size(); ++i) (*body) << (i ? ", " : "") << stableHloTensorType(one, INT32);
  (*body) << ") -> " << stableHloTensorType(words, INT32) << "\n";
  remember(claimed, words, INT32);
  // The claim takes the record only while its word 0 is KERNEL_STATUS_OK: an earlier claim of the module stays.
  const std::string current = held->second;
  const std::string head = stableHloSliceAxis(*this, current, words, INT32, 0, 0, 1);
  const std::string open = compare("EQ", head, constant(one, INT32, std::to_string(KERNEL_STATUS_OK)), one, INT32);
  const std::string takes = spread(binary("and", any, open, one, BOOL), words, BOOL);
  values[record.id] = select(takes, claimed, current, words, INT32);
}

// One trip of a serial scan: the slices of the operands at the trip's position (the scanned axis kept at extent 1), the
// running state (the same shape) and the lane in, {the value stored at the position, the next running state} out.
using StableHloScanStep =
    std::function<std::vector<std::string>(StableHloLane&, const std::vector<std::string>&, const std::string&)>;

// A scan along `axis` of `shape` as one stablehlo.while of `trips` trips. The loop carries the output buffer (it starts as
// `output`; a position no trip visits keeps its value there), the running state (it starts as `state`) and every operand
// unchanged. Trip i visits position first + i, or first - i when `reverse`: it reads each operand's slice with
// stablehlo.dynamic_slice, hands the slices to `step`, and writes the stored value back with
// stablehlo.dynamic_update_slice. The trace holds the body once whatever the extent (stableHloLoop).
std::string stableHloSerialScan(StableHloLane& lane, const std::vector<std::string>& operands,
                                const std::string& output, const std::string& state,
                                const std::vector<LongType>& shape, DataType type, size_t axis, LongType trips,
                                LongType first, bool reverse, const StableHloScanStep& step) {
  std::vector<LongType> kept = shape;
  kept[axis] = 1;
  StableHloLane::Values initial{output, state};
  initial.insert(initial.end(), operands.begin(), operands.end());
  const std::string scalarType = stableHloTensorType({}, lane.positionType);
  const std::string fullType = stableHloTensorType(shape, type), keptType = stableHloTensorType(kept, type);
  const StableHloLane::Values results = lane.tensorizedLoop(
      trips, initial, [&](const StableHloLane::Values& carried, const std::string& counter) {
        const auto scalarConstant = [&](LongType value) {
          const std::string constant = lane.fresh();
          (*lane.body) << "      " << constant << " = stablehlo.constant dense<" << value << "> : " << scalarType << "\n";
          lane.remember(constant, {}, lane.positionType);
          return constant;
        };
        std::string position = counter;
        if (reverse || first != 0) {
          const std::string start = scalarConstant(first);
          position = lane.fresh();
          (*lane.body) << "      " << position << (reverse ? " = stablehlo.subtract " : " = stablehlo.add ") << start
                       << ", " << counter << " : " << scalarType << "\n";
          lane.remember(position, {}, lane.positionType);
        }
        const std::string zero = scalarConstant(0);
        std::string indices, indexTypes;
        for (size_t d = 0; d < shape.size(); ++d) {
          indices += ", " + (d == axis ? position : zero);
          indexTypes += ", " + scalarType;
        }
        std::vector<std::string> slices;
        for (size_t j = 0; j < operands.size(); ++j) {
          const std::string slice = lane.fresh();
          (*lane.body) << "      " << slice << " = \"stablehlo.dynamic_slice\"(" << carried.at(2 + j) << indices
                       << ") <{slice_sizes = array<i64: " << StableHloLane::joinIndices(kept) << ">}> : (" << fullType
                       << indexTypes << ") -> " << keptType << "\n";
          lane.remember(slice, kept, type);
          slices.push_back(slice);
        }
        const std::vector<std::string> folded = step(lane, slices, carried.at(1));
        const std::string written = lane.fresh();
        (*lane.body) << "      " << written << " = \"stablehlo.dynamic_update_slice\"(" << carried.at(0) << ", "
                     << folded.at(0) << indices << ") : (" << fullType << ", " << keptType << indexTypes << ") -> "
                     << fullType << "\n";
        lane.remember(written, shape, type);
        StableHloLane::Values next{written, folded.at(1)};
        next.insert(next.end(), carried.begin() + 2, carried.end());
        return next;
      });
  return results.at(0);
}

// native prefix.cpp's ADD / MUL prefix: the running value starts at the monoid identity and folds the elements in scan
// order, `running op element`; exclusive stores the running value before the position's own element, inclusive after.
std::string StableHloLane::sequentialScanAxis(const std::string& value, const std::vector<LongType>& shape,
                                              DataType type, size_t axis, kernelspec::ScanMonoid monoid, bool reverse,
                                              bool exclusive) {
  if (axis >= shape.size()) THROW_EXCEPTION("StableHloKernelExprEmitter: sequential scan axis is out of range");
  if (monoid != kernelspec::ScanMonoid::ADD && monoid != kernelspec::ScanMonoid::MUL)
    THROW_EXCEPTION("StableHloKernelExprEmitter: the serial scan folds ADD or MUL only");
  const LongType count = shape[axis];
  if (count == 0) return value;
  std::vector<LongType> kept = shape;
  kept[axis] = 1;
  const std::string keptType = stableHloTensorType(kept, type);
  const std::string seed = fresh();
  (*body) << "    " << seed << " = stablehlo.constant dense<"
          << literalText(kernelspec::scanMonoidIdentity(monoid), type) << "> : " << keptType << "\n";
  remember(seed, kept, type);
  const char* opcode = monoid == kernelspec::ScanMonoid::ADD ? "add" : "multiply";
  return stableHloSerialScan(
      *this, {value}, value, seed, shape, type, axis, count, reverse ? count - 1 : 0, reverse,
      [&](StableHloLane& lane, const std::vector<std::string>& slices, const std::string& running) {
        if (type == DOUBLE) {
          // The running value folds the element in the soft binary64: `running op element`, one rounding per step.
          const std::string folded = stableHloSoftArithmetic(
              lane, monoid == kernelspec::ScanMonoid::ADD ? ExprOp::ADD : ExprOp::MUL, running, &slices.at(0));
          return std::vector<std::string>{exclusive ? running : folded, folded};
        }
        const std::string next = lane.fresh();
        (*lane.body) << "      " << next << " = stablehlo." << opcode << " " << running << ", " << slices.at(0)
                     << " : " << keptType << "\n";
        lane.remember(next, kept, type);
        return std::vector<std::string>{exclusive ? running : next, next};
      });
}

// cumprodBpScan's recurrence over operands the hook has lagged (and flipped for a reverse row): S[0] = b[0] (no
// operation, as combineBWhere's `select(hasBehind > 0, a * S + b, b)` yields b at the first position, so a -0.0 or an
// inf * 0 never reaches it) and S[k] = a[k] * S[k-1] + b[k], the multiply rounded before the add (scanProgramOfAffine's
// combineB, `separate` keeping a contracting device from fusing them). The output buffer starts as b, so position 0 is
// already S[0]; the loop visits positions 1 .. count - 1.
std::string StableHloLane::sequentialAffineScanAxis(const std::string& a, const std::string& b,
                                                    const std::vector<LongType>& shape, DataType type, size_t axis) {
  if (axis >= shape.size()) THROW_EXCEPTION("StableHloKernelExprEmitter: sequential scan axis is out of range");
  const LongType count = shape[axis];
  if (count <= 1) return b;
  std::vector<LongType> kept = shape;
  kept[axis] = 1;
  const std::string keptType = stableHloTensorType(kept, type);
  const std::string seed = stableHloSliceAxis(*this, b, shape, type, axis, 0, 1);
  return stableHloSerialScan(
      *this, {a, b}, b, seed, shape, type, axis, count - 1, 1, false,
      [&](StableHloLane& lane, const std::vector<std::string>& slices, const std::string& running) {
        if (type == DOUBLE) {
          // a[k] * S[k-1] rounds, then + b[k] rounds: two soft roundings, which no contraction can fuse.
          const std::string product = stableHloSoftArithmetic(lane, ExprOp::MUL, slices.at(0), &running);
          const std::string folded = stableHloSoftArithmetic(lane, ExprOp::ADD, product, &slices.at(1));
          return std::vector<std::string>{folded, folded};
        }
        const std::string product = lane.fresh();
        (*lane.body) << "      " << product << " = stablehlo.multiply " << slices.at(0) << ", " << running << " : "
                     << keptType << "\n";
        lane.remember(product, kept, type);
        const std::string next = lane.fresh();
        (*lane.body) << "      " << next << " = stablehlo.add " << lane.separate(product, false, &keptType) << ", "
                     << slices.at(1) << " : " << keptType << "\n";
        lane.remember(next, kept, type);
        return std::vector<std::string>{next, next};
      });
}

// top_k (values, indices) and in_top_k (membership), helpers/top_k.h's contract: the k highest-ranked elements of each
// row along the LAST axis -- value descending, NaN above every value, a tie to the LOWER index. ONE descending
// variadic sort of (key, position iota) ranks the row; the first k positions are a static slice, so the values and
// the indices of a call come from the same permutation. sorted = false re-emits the SAME selected set in ascending
// index order (a second stable sort keyed by the INT64 index, whose keys are unique). in_top_k is true iff the target
// is among those k indices: an out-of-range or negative target equals none of them, and k <= 0 keeps none.
std::vector<std::string> emitStableHloTopK(StableHloLane& lane, const kernelspec::ResolvedProgramCall& call,
                                           const kernelspec::OrderRegion& region,
                                           const std::vector<std::string>& operands) {
  const kernelspec::ProgramTensorDescriptor& predictions = call.operands.at(static_cast<size_t>(region.dataInput));
  const std::vector<LongType>& shape = predictions.shape;
  const bool membership = region.kind == kernelspec::OrderKind::IN_TOP_K;
  if (shape.empty()) THROW_EXCEPTION("StableHloKernelExprEmitter: ORDER/1 top_k input must have rank >= 1");
  if (membership && shape.size() != 2)
    THROW_EXCEPTION("StableHloKernelExprEmitter: ORDER/1 in_top_k predictions must have rank 2");
  const size_t axis = shape.size() - 1;
  const LongType width = shape[axis];
  if (!membership && (region.k < 1 || region.k > width))
    THROW_EXCEPTION("StableHloKernelExprEmitter: ORDER/1 top_k k must be in [1, input.sizeAt(-1)]");
  const LongType kept = membership ? std::min<LongType>(std::max<LongType>(region.k, 0), width) : region.k;
  if (membership && kept == 0) {
    const std::vector<LongType> rows{shape[0]};
    const std::string none = lane.fresh();
    (*lane.body) << "    " << none << " = stablehlo.constant dense<false> : " << stableHloTensorType(rows, BOOL) << "\n";
    lane.remember(none, rows, BOOL);
    return {none};
  }
  const std::string positions = lane.tensorizedCoordinate(shape, axis);
  const std::vector<std::string> ranked = emitStableHloOrderSort(
      lane, {operands.at(static_cast<size_t>(region.dataInput)), positions}, shape, static_cast<LongType>(axis), true);
  std::vector<LongType> topShape = shape;
  topShape[axis] = kept;
  std::string indices = stableHloSliceAxis(lane, ranked[1], shape, lane.positionType, axis, 0, kept);
  if (!membership) {
    std::string values = stableHloSliceAxis(lane, ranked[0], shape, predictions.type, axis, 0, kept);
    if (!region.sorted) {
      const std::vector<std::string> byIndex =
          emitStableHloOrderSort(lane, {indices, values}, topShape, static_cast<LongType>(axis), false);
      indices = byIndex[0];
      values = byIndex[1];
    }
    const DataType indexType = call.results.at(1).type;
    if (indexType != lane.positionType) indices = lane.rawConvert(indices, topShape, lane.positionType, indexType);
    return {values, indices};
  }
  const kernelspec::ProgramTensorDescriptor& targetOperand = call.operands.at(static_cast<size_t>(region.targetInput));
  std::string target = operands.at(static_cast<size_t>(region.targetInput));
  if (targetOperand.type != lane.positionType)
    target = lane.rawConvert(target, targetOperand.shape, targetOperand.type, lane.positionType);
  const std::string wanted = lane.fresh();
  (*lane.body) << "    " << wanted << " = stablehlo.broadcast_in_dim " << target << ", dims = [0] : ("
               << stableHloTensorType({shape[0]}, lane.positionType) << ") -> "
               << stableHloTensorType(topShape, lane.positionType) << "\n";
  lane.remember(wanted, topShape, lane.positionType);
  const std::string hit = lane.fresh();
  (*lane.body) << "    " << hit << " = \"stablehlo.compare\"(" << indices << ", " << wanted
               << ") <{compare_type = #stablehlo<comparison_type SIGNED>, comparison_direction = "
                  "#stablehlo<comparison_direction EQ>}> : ("
               << stableHloTensorType(topShape, lane.positionType) << ", "
               << stableHloTensorType(topShape, lane.positionType) << ") -> " << stableHloTensorType(topShape, BOOL)
               << "\n";
  lane.remember(hit, topShape, BOOL);
  return {stableHloAnyAlongLast(lane, hit, topShape)};
}

std::vector<StableHloLane::Value> StableHloLane::emitMappedCall(const kernelspec::ResolvedProgramCall& call,
                                                                 const std::vector<Value>& operands) {
  if (call.route != kernelspec::ProgramRoute::TRANSLATE)
    THROW_EXCEPTION(
        "StableHloKernelExprEmitter: mapped call reached a route this lane never registers (TRANSLATE only)");
  // ResolvedProgramCall carries no region-name field (unlike ProgramApiMapping::semantic): every
  // registration this lane carries is api="stablehlo" ORDER/1 (stableHloOrderApiMappings above), so
  // `api` is the one defensive check available, same as OpenVinoKernelExprLane.cpp's emitMappedCall
  // checks call.api == "openvino.opset" before trusting a DELEGATE call's shape.
  if (call.api != "stablehlo")
    THROW_EXCEPTION(("StableHloKernelExprEmitter: no TRANSLATE handler registered for API " + call.api).c_str());
  const kernelspec::OrderRegion region = kernelspec::decodeOrderRegion(call);
  if (!region.ok()) THROW_EXCEPTION(("StableHloKernelExprEmitter: ORDER/1 TRANSLATE: " + region.reason).c_str());
  using OK = kernelspec::OrderKind;
  if (region.kind == OK::TOP_K || region.kind == OK::IN_TOP_K) return emitStableHloTopK(*this, call, region, operands);
  // The sort family: one stable variadic stablehlo.sort over (key[, companion]). "The whole flattened line"
  // (OrderRegionMapping.h) of FULL_SORT / PAIR_SORT is the C-order flatten (stablehlo.reshape is row-major) sorted on
  // axis 0 and reshaped back; TAD_SORT / PAIR_TAD_SORT sort along the one axis the row names.
  const bool wholeLine = region.kind == OK::FULL_SORT || region.kind == OK::PAIR_SORT;
  const bool paired = region.kind == OK::PAIR_SORT || region.kind == OK::PAIR_TAD_SORT;
  const kernelspec::ProgramTensorDescriptor& keyOperand = call.operands.at(static_cast<size_t>(region.dataInput));
  std::vector<std::string> sortOperands{operands.at(static_cast<size_t>(region.dataInput))};
  std::vector<std::vector<LongType>> originalShapes{keyOperand.shape};
  std::vector<DataType> originalTypes{keyOperand.type};
  if (paired) {
    const kernelspec::ProgramTensorDescriptor& companion = call.operands.at(static_cast<size_t>(region.pairInput));
    if (companion.shape != keyOperand.shape)
      THROW_EXCEPTION("StableHloKernelExprEmitter: ORDER/1 paired sort needs the key and its companion in one shape");
    sortOperands.push_back(operands.at(static_cast<size_t>(region.pairInput)));
    originalShapes.push_back(companion.shape);
    originalTypes.push_back(companion.type);
  }
  std::vector<LongType> shape = keyOperand.shape;
  LongType axis = 0;
  if (wholeLine) {
    LongType total = 1;
    for (LongType extent : shape) total *= extent;
    shape = {total};
    for (size_t i = 0; i < sortOperands.size(); ++i)
      sortOperands[i] = reshape(sortOperands[i], originalShapes[i], shape, originalTypes[i]);
  } else {
    if (region.axes.size() != 1)
      THROW_EXCEPTION(
          "StableHloKernelExprEmitter: ORDER/1 TAD_SORT TRANSLATE handles exactly one sort axis; this row names "
          "more");
    axis = region.axes[0];
    if (axis < 0 || static_cast<size_t>(axis) >= shape.size())
      THROW_EXCEPTION("StableHloKernelExprEmitter: ORDER/1 TAD_SORT sort axis is outside the operand's rank");
  }
  std::vector<std::string> sorted = emitStableHloOrderSort(*this, sortOperands, shape, axis, region.descending);
  if (wholeLine)
    for (size_t i = 0; i < sorted.size(); ++i) sorted[i] = reshape(sorted[i], shape, originalShapes[i], originalTypes[i]);
  return sorted;
}

const KernelLane<StableHloLane>& stableHloKernelLane() {
  static const KernelLane<StableHloLane> lane{stableHloExprTable(), stableHloTensorTable(),
      kernelspec::LaneTableTraits{/*wholeSpace=*/true}
          .declared(kernelspec::LaneKind::LOWERING)
          // StableHloGraphLowering orders the module results by kernelspec::wholeSpacePublishOrder and
          // TpuReplayHandle downloads them in that order: every written input lands before any output (ADR-0141).
          .publishingWrittenInputsBeforeOutputs()
          .withFmaPolicy(kStableHloNativeFmaPolicy)
          // PJRT/XLA's library evaluates the transcendentals this lane maps
          // (stableHloExprTable's emitUnary / emitBinary loops);
          // TranscendentalUlpBounds.h declares how far each may differ from
          // native, per op and output dtype.
          .withTranscendentalEvaluator(kernelspec::TranscendentalEvaluator::XLA_TPU)
          // The position region an expanded OFFSET enters: bindTypes binds every
          // integer element type over any storage it holds.
          .withIndexRegionTypes({DataType::INT32, DataType::INT64}),
      // Track B: TRANSLATE-route ORDER/1 (stableHloOrderApiMappings above). KernelLane's own
      // constructor (KernelTemplates.h) would reject a DELEGATE entry here -- this lane is
      // LaneKind::LOWERING, declared above -- so every entry this vector carries is TRANSLATE.
      stableHloOrderApiMappings()};
  return lane;
}

// ── driver ──────────────────────────────────────────────────────────────────

// A stage whose output has zero elements writes nothing: RowDispatchTemplates.h
// emitStage returns before its io.write. On this whole-space lane that output
// therefore has no SSA value after emitDispatch(Range), so the probe passes
// while StableHloGraphLowering later fails with "boundary output has no SSA
// value". This binds each such member output to a typed empty constant
// (tensorizedEmptyValue, the declared storage type). ADR-0141 keeps empty
// outputs as device no-ops; this is how this lane holds one. Only outputs whose
// static extents are all known, with a zero among them, are bound. Any other
// output without a value still fails downstream. Both emitDispatches and
// probeEmission call it after emission, so admission and build agree.
void bindEmptyOutputs(StableHloLane& lane, const kernelspec::RowDispatch& member) {
  for (const auto& output : member.slot.outputs) {
    if (lane.values.find(output.id) != lane.values.end()) continue;
    bool known = true, empty = false;
    for (LongType extent : output.shape) {
      if (extent < 0) known = false;
      if (extent == 0) empty = true;
    }
    if (known && empty) lane.values[output.id] = lane.tensorizedEmptyValue(output.shape, output.type);
  }
}

}  // namespace

// Lazy, idempotent registration (declared in the header, StableHloKernelExprEmitter.h):
// see its doc comment for why this is a function a caller invokes rather than a bare
// file-scope static initializer.
void ensureStableHloLaneTables() {
  static const bool registered = [] {
    // Declared before the tables register, so the admission their registration runs already sees the legalizations.
    declareStableHloTypeLegalizations();
    return kernelspec::registerLaneTables(kernelspec::kEngineStableHlo, stableHloKernelLane);
  }();
  (void)registered;
}

std::string StableHloKernelExprEmitter::emitDispatches(
    const std::vector<kernelspec::RowDispatch>& members, const std::vector<LongType>& outputs,
    std::unordered_map<LongType, std::string>& values, int& nextValueId, std::ostringstream& body) {
  StableHloLane lane;
  lane.nextValueId = nextValueId;
  lane.body = &body;
  lane.values = values;
  try {
    // The central range program owns forwarding, stage order and all member
    // templates. Re-check live typed admission before writing any IR; native
    // supply is not emission.
    const std::string why = kernelspec::admitDispatchRange(lane, stableHloKernelLane(), members, outputs).text();
    if (!why.empty()) return why;
    kernelspec::emitDispatchRange(lane, stableHloKernelLane(), members, outputs);
    for (const auto& member : members) bindEmptyOutputs(lane, member);
  } catch (const std::exception& error) {
    return error.what();
  }
  nextValueId = lane.nextValueId;
  values = std::move(lane.values);
  return "";
}

kernelspec::ProbeResult StableHloLane::probeEmission(const kernelspec::KernelLane<StableHloLane>& tables,
                                                      const kernelspec::RowDispatch& dispatch) {
  kernelspec::ProbeResult result;
  result.available = true;
  // A RUNTIME_STATE operand is a module parameter after the boundary inputs
  // (StableHloGraphLowering::lower), staged each execution through
  // RuntimeStateStaging (StableHloRuntimeInputs) with the generator advance
  // committed only after the replay succeeded. The probe below emits it like
  // any kernel input; a word the lane cannot lower (a SHAPE_TABLE word read as
  // an Index, which this lane holds as a compile-time LongType) throws there
  // and declines with that reason.
  try {
    // A copy whose operand ids this probe assigns itself, exactly like
    // CpuKernelExprLane.cpp's own probe: a standalone probe of one row never
    // runs as part of a fused multi-member range, so these only need to
    // agree with the scratch `values` map built right below from the SAME
    // ids, never with any real segment's wiring.
    kernelspec::RowDispatch probe = dispatch;
    LongType next = 0;
    for (auto& input : probe.slot.inputs) input.id = next++;
    for (auto& state : probe.runtimeState) state.id = next++;
    for (auto& output : probe.slot.outputs) output.id = next++;

    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(probe, tables);

    std::ostringstream body;
    StableHloLane lane;
    lane.body = &body;
    // One throwaway SSA placeholder per kernel input (tensor inputs, then
    // RUNTIME_STATE operands): beginKernel's own remember() records each
    // one's shape/type from the dispatched operand the moment it finds this
    // entry, exactly as it would for a real segment's producer-bound value.
    // One operand id names one SSA value; a repeat throws (caught below as a
    // rejection), never rebinding an earlier input's value.
    for (const auto& input : kernel.inputs)
      if (!lane.values.emplace(input.id, lane.fresh()).second)
        THROW_EXCEPTION("StableHLO probe: two kernel inputs share an operand id");

    // The SAME generic entry emitDispatches() reaches for one member
    // (kernelspec::emitDispatchRange with one member resolves to this,
    // RowDispatchTemplates.h) -- never a parallel hand-written imitation of
    // it. Every statement this row's admitted graph reaches runs exactly as
    // it would for a real compiled row, writing textual stablehlo.*
    // assembly into the disposable `body` above, never handed to a PJRT
    // client.
    kernelspec::emitDispatch(lane, tables, probe);
    bindEmptyOutputs(lane, probe);
  } catch (const std::exception& e) {
    result.rejection = std::string("real emission threw: ") + e.what();
  } catch (...) {
    result.rejection = "real emission threw an unknown exception";
  }
  return result;
}

// Registration is typed above; central coverage reports admission separately
// from actual compiler/device evidence. This lane supplies no native regions
// and registers no per-row admission, emission or coverage callbacks.

}  // namespace graph
}  // namespace sd

#endif  // SD_TPU
