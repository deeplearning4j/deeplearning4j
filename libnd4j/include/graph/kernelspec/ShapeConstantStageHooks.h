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

// The family hooks (FamilyStageDispatch.h) for the six shape/constant
// program kinds: ROTATION, POSITION_BIAS, ONE_HOT, SEQUENCE_MASK,
// BROADCAST_SHAPE, REDUCTION_SHAPE. Every one of them is a position-indexed
// generator: one element of output per destination coordinate, computed from
// the flat linear position (kernel_templates::Emitter::offset) through small
// ExprGraph programs admitted/emitted exactly like the shared position-program
// model (RowDispatchTemplates.h's admitPosition / emitPosition), plus the
// row's own central ExprGraph fields for ROTATION / POSITION_BIAS
// (KernelSpec::rotationElement / rotationAngle / positionBias) and the
// ConstantGenerationContract-resolved operand metadata for ONE_HOT /
// SEQUENCE_MASK / BROADCAST_SHAPE / REDUCTION_SHAPE. REDUCTION_SHAPE reuses
// BROADCAST_SHAPE's own table-graph builder (broadcastShapeTableGraph): both
// contracts resolve their output's values on the host once (ok() guarantees
// it) and present them as one std::vector<LongType> keyed by linear
// position, so the lane-facing lookup table is identical regardless of which
// contract produced the values.
//
// This header must NOT include RowDispatch.h: it is included from
// FamilyStageHooks.h, itself included from FamilyStageDispatch.h after every
// RowDispatch.h type and the row_dispatch helpers (coordinatesOf,
// admissionDevice, storeMemberRegion, ...) are already visible at namespace
// scope. admitFamilyStage / emitFamilyStage are templates and stay defined
// here (lanes are anonymous-namespace types); familyStages / familyLaneTypes
// are plain functions declared here and defined in
// impl/ShapeConstantStageHooks.cpp.

#ifndef LIBND4J_KERNELSPEC_SHAPECONSTANTSTAGEHOOKS_H
#define LIBND4J_KERNELSPEC_SHAPECONSTANTSTAGEHOOKS_H

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/ConstantGenerationContract.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/RotationContract.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

// ── stage planning (impl/ShapeConstantStageHooks.cpp) ──────────────────────

KernelStages familyStages(FamilyTag<RowProgramKind::ROTATION>, const RowDispatch& dispatch,
                          const LaneTableTraits& traits);
KernelStages familyStages(FamilyTag<RowProgramKind::POSITION_BIAS>, const RowDispatch& dispatch,
                          const LaneTableTraits& traits);
KernelStages familyStages(FamilyTag<RowProgramKind::ONE_HOT>, const RowDispatch& dispatch,
                          const LaneTableTraits& traits);
KernelStages familyStages(FamilyTag<RowProgramKind::SEQUENCE_MASK>, const RowDispatch& dispatch,
                          const LaneTableTraits& traits);
KernelStages familyStages(FamilyTag<RowProgramKind::BROADCAST_SHAPE>, const RowDispatch& dispatch,
                          const LaneTableTraits& traits);
KernelStages familyStages(FamilyTag<RowProgramKind::REDUCTION_SHAPE>, const RowDispatch& dispatch,
                          const LaneTableTraits& traits);

void familyLaneTypes(FamilyTag<RowProgramKind::ROTATION>, const RowDispatch& dispatch, const KernelStage& stage,
                     LaneTypes& types);
void familyLaneTypes(FamilyTag<RowProgramKind::POSITION_BIAS>, const RowDispatch& dispatch, const KernelStage& stage,
                     LaneTypes& types);
void familyLaneTypes(FamilyTag<RowProgramKind::ONE_HOT>, const RowDispatch& dispatch, const KernelStage& stage,
                     LaneTypes& types);
void familyLaneTypes(FamilyTag<RowProgramKind::SEQUENCE_MASK>, const RowDispatch& dispatch, const KernelStage& stage,
                     LaneTypes& types);
void familyLaneTypes(FamilyTag<RowProgramKind::BROADCAST_SHAPE>, const RowDispatch& dispatch, const KernelStage& stage,
                     LaneTypes& types);
void familyLaneTypes(FamilyTag<RowProgramKind::REDUCTION_SHAPE>, const RowDispatch& dispatch, const KernelStage& stage,
                     LaneTypes& types);

namespace shape_constant_hooks {

// ── shared plumbing ──────────────────────────────────────────────────────

// A LaneTypes rebind that nulls the row (these kinds never read LaneTypes.row
// through the generic chain; every one of them reads its own ExprGraph(s)
// directly) and sets the stage's one output storage, exactly like
// RowDispatchTemplates.h's own positionTypes() helper for the shared
// position-program kinds.
inline LaneTypes rebind(const RowDispatch& d, const KernelStage& stage, DataType compute,
                        std::vector<double> scalars = {}) {
  LaneTypes types = dispatchLaneTypes(d, stage);
  types.row = nullptr;
  types.compute = compute;
  types.storageOnly = false;
  types.storage = d.slot.outputs.at(static_cast<size_t>(stage.part < 0 ? 0 : stage.part)).type;
  types.scalars = std::move(scalars);
  return types;
}

template <typename Lane>
void bindTypesOrThrow(Lane& lane, const LaneTypes& types) {
  const RouteVerdict why = bindLaneTypes(lane, types);
  if (!why.empty()) THROW_EXCEPTION(why.c_str());
}

// Binds every slot input as a stream (bindStream), reading it per-position
// through coordinatesOf for a per-element lane or whole for a whole-tensor
// lane -- the exact loop RowDispatchTemplates.h's emitPosition runs over
// d.slot.inputs before admitting/emitting a position program, factored out
// for reuse by every kind here that reads an operand through TAKE.
template <typename Lane>
void bindInputStreams(Lane& lane, DispatchIO<Lane>& io, const RowDispatch& d) {
  using Value = typename Lane::Value;
  using Index = typename Lane::Index;
  DispatchIO<Lane>* pio = &io;
  for (size_t input = 0; input < d.slot.inputs.size(); ++input) {
    const std::vector<LongType> shape = d.slot.inputs[input].shape;
    lane.bindStream(static_cast<int>(input), [pio, input, shape](Index at, char order) -> Value {
      if constexpr (LaneWholeSpace<Lane>::value) return pio->read(static_cast<int>(input), {});
      else return pio->read(static_cast<int>(input), row_dispatch::coordinatesOf(shape, at, order, *pio));
    });
  }
}

// The destination's flat C-order linear position as one Value, over `shape`
// -- kernel_templates::Emitter::offset already handles a whole-tensor lane
// (an entire index tensor) and a per-position lane (one scalar) through the
// same TensorOp::OFFSET statement; this just supplies the row-major scales
// emitPosition / emitColumns already compute the same way.
template <typename Lane>
typename Lane::Value flatOffset(const kernel_templates::Emitter<Lane>& e, const std::vector<LongType>& shape) {
  return e.offset(shape, kernelspec::denseOffsetScales(shape), 0);
}

// Exact integer interval of flatOffset(e, shape): [0, max(1, numel(shape)) - 1].
// Passing this bound to index-decomposition ExprGraphs lets exprIntegerBounds
// prove integer DIV/MOD operands fit in a lane's quotient carrier (e.g. 2^24 on
// OpenVINO) instead of expanding every DIV into 32-bit shift-subtract circuits.
inline std::vector<ExprBound> flatOffsetBounds(const std::vector<LongType>& shape) {
  LongType total = 1;
  for (LongType d : shape) {
    if (d <= 0) {
      total = 0;
      break;
    }
    if (total > std::numeric_limits<LongType>::max() / d) {
      total = std::numeric_limits<LongType>::max();
      break;
    }
    total *= d;
  }
  return {ExprBound{0.0, static_cast<double>(total > 0 ? total - 1 : 0)}};
}

// flatOffset's central admission (kernel_templates::admitOffset), with the
// lane bound to the address type the emission binds before flatOffset: every
// admit* below calls it, so Emitter::offset's span check is unreachable.
template <typename Lane>
RouteVerdict admitFlatOffset(Lane& lane, const KernelLane<Lane>& tables, const std::vector<LongType>& shape,
                            DataType compute) {
  return kernel_templates::admitOffset(lane, tables, shape, kernelspec::denseOffsetScales(shape), 0, compute);
}

// Default C-order compact strides of `shape`, for constantGenerationNeeds64BitIndex.
inline std::vector<int64_t> defaultCStrides(const std::vector<LongType>& shape) {
  std::vector<int64_t> strides(shape.size(), 1);
  for (int a = static_cast<int>(shape.size()) - 2; a >= 0; --a)
    strides[static_cast<size_t>(a)] =
        strides[static_cast<size_t>(a + 1)] * static_cast<int64_t>(std::max<LongType>(1, shape[static_cast<size_t>(a + 1)]));
  return strides;
}

// The exact addressing-width proof (ConstantGenerationContract.h), applied to
// one dense output: INT32 unless a position/address derived from this shape
// cannot be represented in 32 bits.
inline DataType shapeAddressIndexType(const std::vector<LongType>& shape) {
  const std::vector<int64_t> dims(shape.begin(), shape.end());
  return constantGenerationNeeds64BitIndex(dims, defaultCStrides(shape), 0) ? DataType::INT64 : DataType::INT32;
}

// ── ONE_HOT ──────────────────────────────────────────────────────────────
//
// value = onValue if the destination's axis coordinate equals the index read
// from the indices input at every other coordinate, else offValue
// (ConstantGenerationContract.h's OneHotContract; native truncates the
// indices value to LongType before comparing). The digit graph derives the
// axis coordinate and the indices operand's own flat index from the output's
// flat linear position; the body graph is the comparison/select.

inline ExprGraph oneHotDigitsGraph(LongType suffixSize, LongType axisExtent) {
  ExprGraph g;
  const Expr linear = g.input(0);
  const Expr suffix = g.c(static_cast<double>(suffixSize));
  const Expr axis = g.c(static_cast<double>(axisExtent));
  const Expr axisCoord = g.binary(ExprOp::FMOD, linear / suffix, axis);
  const Expr indicesIdx = (linear / suffix / axis) * suffix + g.binary(ExprOp::FMOD, linear, suffix);
  g.setRoot(axisCoord);
  g.addOutput(indicesIdx);
  return g;
}

inline ExprGraph oneHotMatchGraph() {
  ExprGraph g;
  const Expr axisCoord = g.input(0);
  const Expr indicesValue = g.input(1);
  g.setRoot(eq(axisCoord, indicesValue));
  return g;
}

inline DataType oneHotValueComputeTypeOf(DataType outputType) {
  return DataTypeUtils::isR(outputType)
             ? floatAccumulatorOf(outputType, FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32)
             : outputType;
}

// The one place ONE_HOT's derived parameters are computed: admitOneHot,
// emitOneHot and (by name) conditionsOfOneHot in impl/ProgramPrimitives.cpp
// all call these, so a declared table cannot restate them.
//
// oneHotSuffixSizeOf is the product of the output extents after the one-hot
// axis (the `suffixSize` oneHotDigitsGraph divides by). `axis` is the
// contract's normalized OneHotContract::axis, valid only while c.ok().
inline LongType oneHotSuffixSizeOf(int axis, const std::vector<LongType>& outputShape) {
  LongType suffixSize = 1;
  for (size_t a = static_cast<size_t>(axis) + 1; a < outputShape.size(); ++a) suffixSize *= outputShape[a];
  return suffixSize;
}

// The type oneHotBodyGraph compares in: INT32 only when the addressing is
// INT32 and the indices operand is a narrow (<= 4 byte) non-floating type,
// else INT64. `addrType` is shapeAddressIndexType(outputShape);
// `indicesType` is OneHotContract::indicesType.
inline DataType oneHotCompareTypeOf(DataType addrType, DataType indicesType) {
  const bool narrowIndices = !DataTypeUtils::isR(indicesType) && DataTypeUtils::sizeOf(indicesType) <= 4;
  return (addrType == DataType::INT32 && narrowIndices) ? DataType::INT32 : DataType::INT64;
}

template <typename Lane>
RouteVerdict admitOneHot(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStage& stage) {
  const OneHotContract& c = d.oneHot;
  if (!c.ok()) return c.reason;
  const std::vector<LongType>& outputShape = d.slot.outputs.at(0).shape;
  const LongType suffixSize = oneHotSuffixSizeOf(c.axis, outputShape);
  if (suffixSize <= 0) return "onehot has an empty suffix dimension";
  // The program-primitive table states this kind's tokens (ADR-0151 §7 STAGE 1; ProgramPrimitives.cpp ONE_HOT entries):
  // coverage, the device checks and the graph walks below stay this hook's.
  const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
  if (answer.state != ProgramAnswerState::DECLARED)
    THROW_EXCEPTION("onehot admission: the program-primitive table states no answer for this dispatch");
  RouteVerdict why;
  for (TensorOp op : answer.tokens) {
    why = kernel_templates::requireTokens(tables.tensors, {op});
    if (!why.empty()) return why;
  }
  // INT64 is asked through hasOrLegalizes (DeviceProfile.h's TypeLegalization): a device with no 64-bit integer
  // arithmetic whose engine's lowering runs INT64 on exact 32-bit word pairs (INT64_WORD_PAIR) is not declined.
  const DeviceProfile& device = row_dispatch::admissionDevice(d);
  const DataType addrType = shapeAddressIndexType(outputShape);
  if ((addrType == DataType::INT64 && !device.hasOrLegalizes(DeviceCapability::INT64)) || !device.computesIn(addrType))
    return "onehot addressing needs exact " + DataTypeUtils::asString(addrType) + " indices";
  const DataType cmpType = oneHotCompareTypeOf(addrType, c.indicesType);
  if (cmpType == DataType::INT64 && !device.hasOrLegalizes(DeviceCapability::INT64))
    return "onehot comparison needs INT64 that " + device.deviceId + " lacks";
  if (!device.computesIn(cmpType)) return "device does not compute in " + DataTypeUtils::asString(cmpType);
  // The typed binding and comparison graph below are the capability test;
  // a native-region supply declaration does not establish arithmetic support.
  if (!tables.tensors.coversType(TensorOp::TAKE, c.indicesType, d.slot.inputs.at(0).quantFormat))
    return "onehot cannot TAKE its indices storage";

  why = bindLaneTypes(lane, rebind(d, stage, addrType));
  if (why.empty()) why = admitFlatOffset(lane, tables, outputShape, addrType);
  if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, oneHotDigitsGraph(suffixSize, c.depth), 1);
  if (why.empty()) why = bindLaneTypes(lane, rebind(d, stage, cmpType));
  if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, oneHotMatchGraph(), 2, /*predicate=*/true);
  const DataType outputType = d.slot.outputs.at(0).type;
  const DataType valueCompute = oneHotValueComputeTypeOf(outputType);
  if (why.empty()) why = bindLaneTypes(lane, rebind(d, stage, valueCompute));
  if (why.empty() && valueCompute != outputType)
    why = tables.tensors.conversionRejection(TensorOp::NARROW, valueCompute, outputType);
  const RouteVerdict restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  return !why.empty() ? why : restore;
}

template <typename Lane>
void emitOneHot(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStage& stage,
                DispatchIO<Lane>& io, const std::function<void()>& epilogue) {
  using Value = typename Lane::Value;
  const OneHotContract& c = d.oneHot;
  const std::vector<LongType>& outputShape = d.slot.outputs.at(0).shape;
  const DataType outputType = d.slot.outputs.at(0).type;
  const LongType suffixSize = oneHotSuffixSizeOf(c.axis, outputShape);
  const DataType addrType = shapeAddressIndexType(outputShape);
  const DataType cmpType = oneHotCompareTypeOf(addrType, c.indicesType);
  const DataType valueCompute = oneHotValueComputeTypeOf(outputType);
  const kernel_templates::Emitter<Lane> e{lane, tables};

  bindInputStreams(lane, io, d);
  bindTypesOrThrow(lane, rebind(d, stage, addrType));
  const Value linear = flatOffset(e, outputShape);
  std::vector<uint8_t> boolOut;
  const auto digits = e.mapAll(oneHotDigitsGraph(suffixSize, c.depth), {linear}, outputShape, boolOut);
  const Value indicesRaw = e.take(0, digits.at(1), outputShape, c.indicesType);

  bindTypesOrThrow(lane, rebind(d, stage, cmpType));
  const Value axisCoordCmp = e.narrow(digits.at(0), cmpType, addrType);
  const Value indicesCmp = e.narrow(indicesRaw, cmpType, c.indicesType);
  const Value match = e.map(oneHotMatchGraph(), {axisCoordCmp, indicesCmp}, outputShape);
  bindTypesOrThrow(lane, rebind(d, stage, valueCompute));
  const std::vector<LongType> fillShape = LaneWholeSpace<Lane>::value ? outputShape : std::vector<LongType>{};
  const Value onVal = e.fill(fillShape, c.onValue);
  const Value offVal = e.fill(fillShape, c.offValue);
  const Value selected = e.select(match, onVal, offVal);
  const Value result = valueCompute != outputType ? e.narrow(selected, outputType, valueCompute) : selected;
  bindTypesOrThrow(lane, dispatchLaneTypes(d, stage));

  const auto store = [&]() {
    if constexpr (LaneWholeSpace<Lane>::value) io.write(0, {}, result);
    else io.write(0, row_dispatch::coordinatesOf(outputShape, io.row(), 'c', io), result);
  };
  row_dispatch::storeMemberRegion(stage, io, store, epilogue);
}

// ── SEQUENCE_MASK ────────────────────────────────────────────────────────
//
// value = (destination's last-axis coordinate) < (length read at every other
// coordinate), compared signed or unsigned per the lengths operand's own
// signedness (ConstantGenerationContract.h's SequenceMaskContract /
// helpers/cpu/sequence_mask.cpp). lengthsNeedsWideCarrier gates whether the
// lane must compute the comparison in INT64/UINT64, with the
// lengthsIsConstant && lengthsFitsInt32 exception the contract documents.

inline ExprGraph sequenceMaskDigitsGraph(LongType width) {
  ExprGraph g;
  const Expr linear = g.input(0);
  const Expr widthC = g.c(static_cast<double>(width));
  const Expr column = g.binary(ExprOp::FMOD, linear, widthC);
  const Expr lengthsIdx = linear / widthC;
  g.setRoot(column);
  g.addOutput(lengthsIdx);
  return g;
}

inline ExprGraph sequenceMaskBodyGraph() {
  ExprGraph g;
  const Expr column = g.input(0);
  const Expr length = g.input(1);
  g.setRoot(select(column < length, g.c(1.0), g.c(0.0)));
  return g;
}

// The type sequenceMaskBodyGraph compares in; admitSequenceMask and
// emitSequenceMask both call it. The wide carrier (INT64/UINT64) is needed
// when the lengths operand is wide, except for the documented
// lengthsIsConstant && lengthsFitsInt32 exception; signedness follows
// lengthsSigned.
inline DataType sequenceMaskCompareTypeOf(const SequenceMaskContract& c) {
  const bool wide = c.lengthsNeedsWideCarrier;
  const bool safeNarrow = wide && c.lengthsIsConstant && c.lengthsFitsInt32;
  return (wide && !safeNarrow) ? (c.lengthsSigned ? DataType::INT64 : DataType::UINT64)
                               : (c.lengthsSigned ? DataType::INT32 : DataType::UINT32);
}

template <typename Lane>
RouteVerdict admitSequenceMask(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                              const KernelStage& stage) {
  const SequenceMaskContract& c = d.sequenceMask;
  if (!c.ok()) return c.reason;
  if (c.width <= 0) return "sequence_mask has an empty width";
  // The program-primitive table states this kind's tokens (ADR-0151 §7 STAGE 1; ProgramPrimitives.cpp SEQUENCE_MASK
  // entries): the comparison type, TAKE coverage and the graph walks below stay this hook's.
  const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
  if (answer.state != ProgramAnswerState::DECLARED)
    THROW_EXCEPTION("sequence_mask admission: the program-primitive table states no answer for this dispatch");
  RouteVerdict why;
  for (TensorOp op : answer.tokens) {
    why = kernel_templates::requireTokens(tables.tensors, {op});
    if (!why.empty()) return why;
  }
  const std::vector<LongType>& outputShape = d.slot.outputs.at(0).shape;
  const DeviceProfile& device = row_dispatch::admissionDevice(d);
  const DataType addrType = shapeAddressIndexType(outputShape);
  if ((addrType == DataType::INT64 && !device.hasOrLegalizes(DeviceCapability::INT64)) || !device.computesIn(addrType))
    return "sequence_mask addressing needs exact " + DataTypeUtils::asString(addrType) + " indices";
  const DataType cmpType = sequenceMaskCompareTypeOf(c);
  if ((cmpType == DataType::INT64 || cmpType == DataType::UINT64) && !device.hasOrLegalizes(DeviceCapability::INT64))
    return "sequence_mask comparison needs 64-bit lengths that " + device.deviceId + " lacks";
  if (!device.computesIn(cmpType)) return "device does not compute in " + DataTypeUtils::asString(cmpType);
  // Admit the actual comparison graph under cmpType, just as emission binds
  // it. Lane-wide native-region supply declarations are not compute capability.
  if (!tables.tensors.coversType(TensorOp::TAKE, c.lengthsType, d.slot.inputs.at(0).quantFormat))
    return "sequence_mask cannot TAKE its lengths storage";

  why = bindLaneTypes(lane, rebind(d, stage, addrType));
  if (why.empty()) why = admitFlatOffset(lane, tables, outputShape, addrType);
  if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, sequenceMaskDigitsGraph(c.width), 1);
  if (why.empty()) why = bindLaneTypes(lane, rebind(d, stage, cmpType));
  if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, sequenceMaskBodyGraph(), 2);
  const RouteVerdict restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  return !why.empty() ? why : restore;
}

template <typename Lane>
void emitSequenceMask(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStage& stage,
                      DispatchIO<Lane>& io, const std::function<void()>& epilogue) {
  using Value = typename Lane::Value;
  const SequenceMaskContract& c = d.sequenceMask;
  const std::vector<LongType>& outputShape = d.slot.outputs.at(0).shape;
  const DataType outputType = d.slot.outputs.at(0).type;
  const DataType addrType = shapeAddressIndexType(outputShape);
  const DataType cmpType = sequenceMaskCompareTypeOf(c);
  const kernel_templates::Emitter<Lane> e{lane, tables};

  bindInputStreams(lane, io, d);
  bindTypesOrThrow(lane, rebind(d, stage, addrType));
  const Value linear = flatOffset(e, outputShape);
  std::vector<uint8_t> boolOut;
  const auto digits = e.mapAll(sequenceMaskDigitsGraph(c.width), {linear}, outputShape, boolOut);
  const Value lengthsRaw = e.take(0, digits.at(1), outputShape, c.lengthsType);

  bindTypesOrThrow(lane, rebind(d, stage, cmpType));
  const Value columnCmp = e.narrow(digits.at(0), cmpType, addrType);
  const Value lengthsCmp = e.narrow(lengthsRaw, cmpType, c.lengthsType);
  const Value mapped = e.map(sequenceMaskBodyGraph(), {columnCmp, lengthsCmp}, outputShape);
  const Value result = e.narrow(mapped, outputType, cmpType);
  bindTypesOrThrow(lane, dispatchLaneTypes(d, stage));

  const auto store = [&]() {
    if constexpr (LaneWholeSpace<Lane>::value) io.write(0, {}, result);
    else io.write(0, row_dispatch::coordinatesOf(outputShape, io.row(), 'c', io), result);
  };
  row_dispatch::storeMemberRegion(stage, io, store, epilogue);
}

// ── BROADCAST_SHAPE ──────────────────────────────────────────────────────
//
// BroadcastShapeContract already resolves `values` (every output element)
// on the host from the two admitted plan-constant shape vectors
// (ConstantGenerationContract.h's broadcastShapeExtent, HOST_READBACK): the
// lane therefore needs no tensor read at all, only a build-time constant
// table keyed by the output's single coordinate.

inline ExprGraph broadcastShapeTableGraph(const std::vector<LongType>& values) {
  ExprGraph g;
  const Expr position = g.input(0);
  Expr result = g.c(values.empty() ? 0.0 : static_cast<double>(values.back()));
  for (int k = static_cast<int>(values.size()) - 2; k >= 0; --k)
    result = select(eq(position, g.c(static_cast<double>(k))),
                    g.c(static_cast<double>(values[static_cast<size_t>(k)])), result);
  g.setRoot(result);
  return g;
}

// The compute type broadcastShapeTableGraph is bound to, for BOTH
// BROADCAST_SHAPE and REDUCTION_SHAPE (admitBroadcastShape,
// admitReductionShape and their emitters call it). The two contracts carry
// the same three fields, so it takes them by value rather than a contract:
// the wide carrier (the output's own INT64/UINT64 shapeType) is used only
// when needsWideCarrier and the resolved values do not fit INT32; otherwise
// INT32, or UINT32 for an unsigned shapeType.
inline DataType shapeTableComputeTypeOf(bool needsWideCarrier, bool valuesFitInt32, DataType shapeType) {
  const bool wide = needsWideCarrier && !valuesFitInt32;
  return wide ? shapeType : (DataTypeUtils::isU(shapeType) ? DataType::UINT32 : DataType::INT32);
}

template <typename Lane>
RouteVerdict admitBroadcastShape(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                                const KernelStage& stage) {
  const BroadcastShapeContract& c = d.broadcastShape;
  if (!c.ok()) return c.reason;
  // The program-primitive table states this kind's tokens (ADR-0151 §7 STAGE 1; ProgramPrimitives.cpp BROADCAST_SHAPE
  // entries): the output is a host-resolved constant table, so no TAKE. The device checks and the graph walk below
  // stay this hook's.
  const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
  if (answer.state != ProgramAnswerState::DECLARED)
    THROW_EXCEPTION("broadcast_dynamic_shape admission: the program-primitive table states no answer for this dispatch");
  RouteVerdict why;
  for (TensorOp op : answer.tokens) {
    why = kernel_templates::requireTokens(tables.tensors, {op});
    if (!why.empty()) return why;
  }
  const DeviceProfile& device = row_dispatch::admissionDevice(d);
  const DataType compute = shapeTableComputeTypeOf(c.needsWideCarrier, c.valuesFitInt32, c.shapeType);
  if ((compute == DataType::INT64 || compute == DataType::UINT64) && !device.hasOrLegalizes(DeviceCapability::INT64))
    return "broadcast_dynamic_shape needs 64-bit extents that " + device.deviceId + " lacks";
  if (!device.computesIn(compute)) return "device does not compute in " + DataTypeUtils::asString(compute);
  // No tables.exprs.suppliesType(compute) gate here: supplyType/suppliesType
  // (KernelExprEmitter.h) declares which types a lane can ONLY reach through
  // a native-region fallback for its own per-op statements -- it says
  // nothing about whether the shared broadcastShapeTableGraph lookup below
  // can bind and admit in `compute`. That is exactly what bindLaneTypes +
  // admitGraph already verify a few lines down (and is how onednn_graph's
  // real FLOAT32-only restriction still declines a non-float compute here,
  // via its own bindTypes). Gating on suppliesType first only forced every
  // lane that never calls supplyType() for ordinary integer compute -- i.e.
  // every lane except onednn_graph -- to decline broadcast_dynamic_shape
  // even when valuesFitInt32 already proved INT32 is exact.

  why = bindLaneTypes(lane, rebind(d, stage, compute));
  if (why.empty()) why = admitFlatOffset(lane, tables, d.slot.outputs.at(0).shape, compute);
  if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, broadcastShapeTableGraph(c.values), 1);
  const RouteVerdict restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  return !why.empty() ? why : restore;
}

template <typename Lane>
void emitBroadcastShape(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStage& stage,
                        DispatchIO<Lane>& io, const std::function<void()>& epilogue) {
  using Value = typename Lane::Value;
  const BroadcastShapeContract& c = d.broadcastShape;
  const std::vector<LongType>& outputShape = d.slot.outputs.at(0).shape;
  const DataType compute = shapeTableComputeTypeOf(c.needsWideCarrier, c.valuesFitInt32, c.shapeType);
  const kernel_templates::Emitter<Lane> e{lane, tables};

  bindTypesOrThrow(lane, rebind(d, stage, compute));
  const Value position = flatOffset(e, outputShape);
  const Value mapped = e.map(broadcastShapeTableGraph(c.values), {position}, outputShape);
  const Value result = e.narrow(mapped, c.shapeType, compute);
  bindTypesOrThrow(lane, dispatchLaneTypes(d, stage));

  const auto store = [&]() {
    if constexpr (LaneWholeSpace<Lane>::value) io.write(0, {}, result);
    else io.write(0, row_dispatch::coordinatesOf(outputShape, io.row(), 'c', io), result);
  };
  row_dispatch::storeMemberRegion(stage, io, store, epilogue);
}

// ── REDUCTION_SHAPE ───────────────────────────────────────────────────────
//
// ReductionShapeContract already resolves `values` (every output element) on
// the host once, by calling the same ShapeUtils::evalReduceShapeInfo the
// op's own IMPL calls. The lane needs no tensor read and no reduce-shape
// algorithm at all -- the resolved vector is a lookup table keyed by the
// output's single coordinate, the identical shape broadcastShapeTableGraph
// already builds for BROADCAST_SHAPE, so this reuses that function directly
// rather than defining a second, structurally identical table builder.

template <typename Lane>
RouteVerdict admitReductionShape(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                                const KernelStage& stage) {
  const ReductionShapeContract& c = d.reductionShape;
  if (!c.ok()) return c.reason;
  // The program-primitive table states this kind's tokens (ADR-0151 §7 STAGE 1; ProgramPrimitives.cpp REDUCTION_SHAPE
  // entries). The device checks and the graph walk below stay this hook's.
  const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
  if (answer.state != ProgramAnswerState::DECLARED)
    THROW_EXCEPTION("evaluate_reduction_shape admission: the program-primitive table states no answer for this dispatch");
  RouteVerdict why;
  for (TensorOp op : answer.tokens) {
    why = kernel_templates::requireTokens(tables.tensors, {op});
    if (!why.empty()) return why;
  }
  const DeviceProfile& device = row_dispatch::admissionDevice(d);
  const DataType compute = shapeTableComputeTypeOf(c.needsWideCarrier, c.valuesFitInt32, c.shapeType);
  if ((compute == DataType::INT64 || compute == DataType::UINT64) && !device.hasOrLegalizes(DeviceCapability::INT64))
    return "evaluate_reduction_shape needs 64-bit extents that " + device.deviceId + " lacks";
  if (!device.computesIn(compute)) return "device does not compute in " + DataTypeUtils::asString(compute);
  // No tables.exprs.suppliesType(compute) gate here -- see admitBroadcastShape
  // above (same shared broadcastShapeTableGraph lookup, same bindLaneTypes +
  // admitGraph admission below, same reason suppliesType does not apply).

  why = bindLaneTypes(lane, rebind(d, stage, compute));
  if (why.empty()) why = admitFlatOffset(lane, tables, d.slot.outputs.at(0).shape, compute);
  if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, broadcastShapeTableGraph(c.values), 1);
  const RouteVerdict restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  return !why.empty() ? why : restore;
}

template <typename Lane>
void emitReductionShape(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStage& stage,
                        DispatchIO<Lane>& io, const std::function<void()>& epilogue) {
  using Value = typename Lane::Value;
  const ReductionShapeContract& c = d.reductionShape;
  const std::vector<LongType>& outputShape = d.slot.outputs.at(0).shape;
  const DataType compute = shapeTableComputeTypeOf(c.needsWideCarrier, c.valuesFitInt32, c.shapeType);
  const kernel_templates::Emitter<Lane> e{lane, tables};

  bindTypesOrThrow(lane, rebind(d, stage, compute));
  const Value position = flatOffset(e, outputShape);
  const Value mapped = e.map(broadcastShapeTableGraph(c.values), {position}, outputShape);
  const Value result = e.narrow(mapped, c.shapeType, compute);
  bindTypesOrThrow(lane, dispatchLaneTypes(d, stage));

  const auto store = [&]() {
    if constexpr (LaneWholeSpace<Lane>::value) io.write(0, {}, result);
    else io.write(0, row_dispatch::coordinatesOf(outputShape, io.row(), 'c', io), result);
  };
  row_dispatch::storeMemberRegion(stage, io, store, epilogue);
}

// ── ROTATION ─────────────────────────────────────────────────────────────
//
// Reuses the row's own central programs (RotationContract.h): rotationAngle
// for the per-pair frequency/angle, rotationTrigProgram for cos/sin, and
// rotationElement for the pair rotation itself -- this hook only derives the
// per-element addressing (pair/mate/section coordinates) RotationContract
// resolves into scalars/flags but does not itself express as a graph, and
// composes the three central graphs through TAKE/map exactly like
// RowDispatchTemplates.h's own position-program model.

// headIndex (root), mateLinear, isSecond (bool), pairIndex, posFlat
// (batch*seq collapsed, ignoring heads), seqCoord, batchCoord, tailFlag
// (bool: headIndex < rotaryDims). Sectioned rows (rotaryDims == headDim)
// always take the tailFlag branch; cached and sectioned rows both use the
// "halves" pair rule (fused_mrope.cpp: idx1 = base + d, idx2 = base + d +
// halfDim), matching the non-sectioned non-interleaved rule exactly.
inline ExprGraph rotationIndexGraph(const RotationContract& c, const std::vector<LongType>& shape) {
  ExprGraph g;
  const Expr linear = g.input(0);
  const LongType headDim = shape.back();
  const Expr headDimC = g.c(static_cast<double>(headDim));
  const Expr halfDimsC = g.c(static_cast<double>(c.halfDims));
  const Expr outer = linear / headDimC;
  const Expr headIndex = g.binary(ExprOp::FMOD, linear, headDimC);
  Expr mateHeadIndex, isSecond, pairIndex;
  if (c.interleaved) {
    const Expr parity = g.binary(ExprOp::FMOD, headIndex, g.c(2.0));
    isSecond = eq(parity, g.c(1.0));
    mateHeadIndex = select(isSecond, headIndex - 1.0, headIndex + 1.0);
    pairIndex = headIndex / 2.0;
  } else {
    isSecond = headIndex >= halfDimsC;
    mateHeadIndex = select(isSecond, headIndex - halfDimsC, headIndex + halfDimsC);
    pairIndex = select(isSecond, headIndex - halfDimsC, headIndex);
  }
  const Expr mateLinear = linear - headIndex + mateHeadIndex;
  const LongType headsExtent = shape.size() >= 4 ? shape[2] : 1;
  const Expr posFlat = outer / g.c(static_cast<double>(headsExtent));
  const LongType seqExtent = shape.size() >= 2 ? shape[1] : 1;
  const Expr seqCoord = g.binary(ExprOp::FMOD, posFlat, g.c(static_cast<double>(seqExtent)));
  const Expr batchCoord = posFlat / g.c(static_cast<double>(seqExtent));
  const Expr tailFlag = headIndex < g.c(static_cast<double>(c.rotaryDims));

  g.setRoot(headIndex);
  g.addOutput(mateLinear);
  g.addOutput(isSecond);
  g.addOutput(pairIndex);
  g.addOutput(posFlat);
  g.addOutput(seqCoord);
  g.addOutput(batchCoord);
  g.addOutput(tailFlag);
  return g;
}

// position = seq coordinate + the static iArg offset (fused_llm_ops.cpp:
// posF = positionOffset + s).
inline ExprGraph rotationStaticPositionGraph(LongType positionOffset) {
  ExprGraph g;
  g.setRoot(g.input(0) + static_cast<double>(positionOffset));
  return g;
}

// position = the dynamic rank-0 position input + the seq coordinate.
inline ExprGraph rotationPositionAddGraph() {
  ExprGraph g;
  g.setRoot(g.input(0) + g.input(1));
  return g;
}

// A cached cos/sin table's own flat row-major address from (batch, seq,
// pair) -- table rank 2 broadcasts batch, rank 3/4 read it (table[0] <= 1
// also broadcasts): helpers/cpu/fused_llm_ops.cpp's tableStrides /
// cached-table read, expressed as one flat index instead of per-axis strides
// because every TAKE here already addresses through the lane's own bound
// stream (bindInputStreams), which decodes a flat index via the table's real
// shape/strides.
inline ExprGraph rotationTableAddressGraph(int rank, LongType seqExtent, LongType pairExtent, bool broadcastBatch) {
  ExprGraph g;
  if (rank <= 2) {
    const Expr seq = g.input(0), pair = g.input(1);
    g.setRoot(seq * static_cast<double>(pairExtent) + pair);
    return g;
  }
  const Expr batch = g.input(0), seq = g.input(1), pair = g.input(2);
  const Expr batchComponent = broadcastBatch ? g.c(0.0) : batch;
  g.setRoot((batchComponent * static_cast<double>(seqExtent) + seq) * static_cast<double>(pairExtent) + pair);
  return g;
}

// The one index type a rotation addresses with. It covers the output's
// positions and, for a cached call, the cos/sin tables' own addresses: a table
// is a separate operand with its own extents and may hold more positions than
// the call reads.
inline DataType rotationAddressIndexType(const RowDispatch& d) {
  const RotationContract& c = d.rotation;
  DataType type = shapeAddressIndexType(d.slot.outputs.at(0).shape);
  if (!c.cached) return type;
  for (const int input : {c.cosineInput, c.sineInput}) {
    if (shapeAddressIndexType(d.slot.inputs.at(static_cast<size_t>(input)).shape) == DataType::INT64)
      type = DataType::INT64;
  }
  return type;
}

template <typename Lane>
RouteVerdict admitRotation(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStage& stage) {
  const RotationContract& c = d.rotation;
  if (!c.supported()) return c.reason;
  if (d.row == nullptr || d.row->rotationElement.empty() || d.row->rotationAngle.empty())
    return "rotation row has no central element/angle program";
  // The program-primitive table states this kind's tokens (ADR-0151 §7 STAGE 1; ProgramPrimitives.cpp ROTATION
  // entries), the same on both presentations: the cached / sectioned / position-input branches below choose which
  // graphs and coverages are admitted, never a token.
  const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
  if (answer.state != ProgramAnswerState::DECLARED)
    THROW_EXCEPTION("rotation admission: the program-primitive table states no answer for this dispatch");
  RouteVerdict why;
  for (TensorOp op : answer.tokens) {
    why = kernel_templates::requireTokens(tables.tensors, {op});
    if (!why.empty()) return why;
  }

  const DeviceProfile& device = row_dispatch::admissionDevice(d);
  const SlotOperand& dataOperand = d.slot.inputs.at(static_cast<size_t>(c.dataInput));
  const std::vector<LongType>& outputShape = d.slot.outputs.at(0).shape;
  const DataType addrType = rotationAddressIndexType(d);
  if ((addrType == DataType::INT64 && !device.hasOrLegalizes(DeviceCapability::INT64)) || !device.computesIn(addrType))
    return "rotation addressing needs exact " + DataTypeUtils::asString(addrType) + " indices";
  // The contract's computation type (RotationContract.h): native's aggregate
  // type of the data, so DOUBLE data rotates in DOUBLE.
  const DataType compute = c.computationType;
  if (!device.computesIn(compute))
    return "rotation needs " + DataTypeUtils::asString(compute) + " compute that " + device.deviceId + " lacks";
  // No tables.exprs.suppliesType(...) gate here -- see admitBroadcastShape
  // above for why: suppliesType(FLOAT32) is unconditionally false for every
  // lane (only onednn_graph ever calls supplyType(), and never for FLOAT32 --
  // its absence means the lane computes FLOAT32 natively, not that it
  // cannot). Gating on it here declined rotation on every lane
  // unconditionally. The real admission is bindLaneTypes + admitGraph below.
  if (!tables.tensors.coversType(TensorOp::TAKE, dataOperand.type, dataOperand.quantFormat))
    return "rotation cannot TAKE its data storage";
  // An output of another float type receives the staged T value converted
  // (emitRotation's final NARROW, RotationContract.h).
  const DataType outputType = d.slot.outputs.at(0).type;
  if (outputType != dataOperand.type) {
    why = tables.tensors.conversionRejection(TensorOp::NARROW, dataOperand.type, outputType);
    if (!why.empty()) return why;
  }

  why = bindLaneTypes(lane, rebind(d, stage, addrType));
  if (why.empty()) why = admitFlatOffset(lane, tables, outputShape, addrType);
  const std::vector<ExprBound> linearBounds = flatOffsetBounds(outputShape);
  if (why.empty())
    why = kernel_templates::admitGraph(lane, tables.exprs, rotationIndexGraph(c, dataOperand.shape), 1, false,
                                       &linearBounds);
  // A cached table's address is an index like the positions above, so its
  // program is admitted, and emitted, under the index type. Measured on MLX
  // with it under the computation type instead: "[gather] Got indices with
  // invalid dtype" -- the TAKE was handed a FLOAT32 address.
  if (why.empty() && c.cached) {
    const SlotOperand& cosOperand = d.slot.inputs.at(static_cast<size_t>(c.cosineInput));
    const SlotOperand& sinOperand = d.slot.inputs.at(static_cast<size_t>(c.sineInput));
    if (!tables.tensors.coversType(TensorOp::TAKE, cosOperand.type, cosOperand.quantFormat) ||
        !tables.tensors.coversType(TensorOp::TAKE, sinOperand.type, sinOperand.quantFormat))
      why = "rotation cannot TAKE its cosine/sine table storage";
    if (why.empty()) {
      const int rank = static_cast<int>(cosOperand.shape.size());
      const bool broadcastBatch = rank > 2 && cosOperand.shape.at(0) <= 1;
      why = kernel_templates::admitGraph(
          lane, tables.exprs, rotationTableAddressGraph(rank, 0, 0, broadcastBatch), rank <= 2 ? 2 : 3);
    }
  }
  if (!why.empty()) {
    bindLaneTypes(lane, dispatchLaneTypes(d, stage));
    return why;
  }

  why = bindLaneTypes(lane, rebind(d, stage, compute, c.scalars));
  if (why.empty()) {
    if (!c.cached) {
      if (c.sectioned) {
        for (int k = 0; k < 3 && why.empty(); ++k) {
          const SlotOperand& posOperand = d.slot.inputs.at(static_cast<size_t>(c.positionInput + k));
          if (!tables.tensors.coversType(TensorOp::TAKE, posOperand.type, posOperand.quantFormat))
            why = "rotation cannot TAKE its section position storage";
        }
        if (why.empty())
          why = kernel_templates::admitGraph(
              lane, tables.exprs,
              rotationProgramIn(
                  sectionedRotationAssignmentProgram(c.sectionsInterleaved, c.sectionT, c.sectionH, c.sectionW),
                  compute),
              4);
      } else if (c.positionInput >= 0) {
        const SlotOperand& positionOperand = d.slot.inputs.at(static_cast<size_t>(c.positionInput));
        if (!tables.tensors.coversType(TensorOp::TAKE, positionOperand.type, positionOperand.quantFormat))
          why = "rotation cannot TAKE its position storage";
        if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, rotationPositionAddGraph(), 2);
      } else {
        why = kernel_templates::admitGraph(lane, tables.exprs, rotationStaticPositionGraph(c.positionOffset), 1);
      }
      if (why.empty())
        why = kernel_templates::admitGraph(lane, tables.exprs, rotationProgramIn(d.row->rotationAngle, compute), 2);
      if (why.empty())
        why = kernel_templates::admitGraph(lane, tables.exprs, rotationProgramIn(rotationTrigProgram(false), compute),
                                           1);
      if (why.empty())
        why = kernel_templates::admitGraph(lane, tables.exprs, rotationProgramIn(rotationTrigProgram(true), compute),
                                           1);
    }
  }
  if (why.empty())
    why = kernel_templates::admitGraph(lane, tables.exprs, rotationProgramIn(d.row->rotationElement, compute), 5);
  const RouteVerdict restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  return !why.empty() ? why : restore;
}

template <typename Lane>
void emitRotation(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStage& stage,
                  DispatchIO<Lane>& io, const std::function<void()>& epilogue) {
  using Value = typename Lane::Value;
  const RotationContract& c = d.rotation;
  const SlotOperand& dataOperand = d.slot.inputs.at(static_cast<size_t>(c.dataInput));
  const std::vector<LongType>& dataShape = dataOperand.shape;
  const std::vector<LongType>& outputShape = d.slot.outputs.at(0).shape;
  const DataType dataType = dataOperand.type;
  const DataType addrType = rotationAddressIndexType(d);
  const kernel_templates::Emitter<Lane> e{lane, tables};

  bindInputStreams(lane, io, d);
  bindTypesOrThrow(lane, rebind(d, stage, addrType));
  const Value linear = flatOffset(e, outputShape);
  std::vector<uint8_t> boolOut;
  const std::vector<ExprBound> linearBounds = flatOffsetBounds(outputShape);
  const auto idx = e.mapAll(rotationIndexGraph(c, dataShape), {linear}, outputShape, boolOut, &linearBounds);
  // idx: 0 headIndex, 1 mateLinear, 2 isSecond, 3 pairIndex, 4 posFlat,
  //      5 seqCoord, 6 batchCoord, 7 tailFlag.

  const Value selfValue = e.take(c.dataInput, linear, outputShape, dataType);
  const Value mateValue = e.take(c.dataInput, idx.at(1), outputShape, dataType);
  // A cached table is addressed, and read in its own storage, while the index
  // type is still bound (admitRotation); only the stored values move on to the
  // computation type.
  Value cosStored, sinStored;
  if (c.cached) {
    const SlotOperand& cosOperand = d.slot.inputs.at(static_cast<size_t>(c.cosineInput));
    const SlotOperand& sinOperand = d.slot.inputs.at(static_cast<size_t>(c.sineInput));
    const int rank = static_cast<int>(cosOperand.shape.size());
    const LongType pairExtent = cosOperand.shape.back();
    const LongType seqExtent = rank > 2 ? cosOperand.shape.at(1) : cosOperand.shape.at(0);
    const bool broadcastBatch = rank > 2 && cosOperand.shape.at(0) <= 1;
    const ExprGraph tableAddr = rotationTableAddressGraph(rank, seqExtent, pairExtent, broadcastBatch);
    const Value tableAddress = rank <= 2 ? e.map(tableAddr, {idx.at(5), idx.at(3)}, outputShape)
                                          : e.map(tableAddr, {idx.at(6), idx.at(5), idx.at(3)}, outputShape);
    cosStored = e.take(c.cosineInput, tableAddress, outputShape, cosOperand.type);
    sinStored = e.take(c.sineInput, tableAddress, outputShape, sinOperand.type);
  }

  // Everything below runs in the contract's computation type (admitRotation).
  const DataType compute = c.computationType;
  bindTypesOrThrow(lane, rebind(d, stage, compute, c.scalars));
  Value cosValue, sinValue;
  if (c.cached) {
    const DataType cosType = d.slot.inputs.at(static_cast<size_t>(c.cosineInput)).type;
    const DataType sinType = d.slot.inputs.at(static_cast<size_t>(c.sineInput)).type;
    cosValue = e.narrow(cosStored, compute, cosType);
    sinValue = e.narrow(sinStored, compute, sinType);
  } else {
    const Value pairFloat = e.narrow(idx.at(3), compute, addrType);
    const Value seqFloat = e.narrow(idx.at(5), compute, addrType);
    Value positionValue;
    if (c.sectioned) {
      const DataType posType0 = d.slot.inputs.at(static_cast<size_t>(c.positionInput)).type;
      const DataType posType1 = d.slot.inputs.at(static_cast<size_t>(c.positionInput + 1)).type;
      const DataType posType2 = d.slot.inputs.at(static_cast<size_t>(c.positionInput + 2)).type;
      const Value posT = e.narrow(e.take(c.positionInput, idx.at(4), outputShape, posType0), compute, posType0);
      const Value posH = e.narrow(e.take(c.positionInput + 1, idx.at(4), outputShape, posType1), compute, posType1);
      const Value posW = e.narrow(e.take(c.positionInput + 2, idx.at(4), outputShape, posType2), compute, posType2);
      // Restated at the contract's computation type like the angle and trig
      // programs: the selected position must stay the exact compute-typed value.
      positionValue = e.map(
          rotationProgramIn(
              sectionedRotationAssignmentProgram(c.sectionsInterleaved, c.sectionT, c.sectionH, c.sectionW), compute),
          {pairFloat, posT, posH, posW}, outputShape);
    } else if (c.positionInput >= 0) {
      const DataType posType = d.slot.inputs.at(static_cast<size_t>(c.positionInput)).type;
      const Value positionBase = e.narrow(e.take(c.positionInput, idx.at(4), outputShape, posType), compute, posType);
      positionValue = e.map(rotationPositionAddGraph(), {positionBase, seqFloat}, outputShape);
    } else {
      positionValue = e.map(rotationStaticPositionGraph(c.positionOffset), {seqFloat}, outputShape);
    }
    // Every layout rotates pair p by angle(position, p) over the rotary width (scalars).
    const Value theta = e.map(rotationProgramIn(d.row->rotationAngle, compute), {positionValue, pairFloat}, outputShape);
    cosValue = e.map(rotationProgramIn(rotationTrigProgram(false), compute), {theta}, outputShape);
    sinValue = e.map(rotationProgramIn(rotationTrigProgram(true), compute), {theta}, outputShape);
  }

  const Value selfFloat = e.narrow(selfValue, compute, dataType);
  const Value mateFloat = e.narrow(mateValue, compute, dataType);
  // idx.at(2) (isSecond) is the raw BOOL rotationIndexGraph produced (its own
  // CMP_GE/CMP_EQ output), read unwidened by rotationElement's truthy(INPUT(4))
  // -- same convention as AttentionStageHooks.h's selectRaw/maskedRaw. Without
  // this, a non-raw-bound INPUT(4) hands a lane's TRUTH statement an i1 value
  // it blindly treats as the graph's FLOAT32 compute type (kexprTruth falls
  // back to lane.compute/the node's declared type, never args.a's actual
  // type), and composeTruth's float branch bitcasts that i1 as if it were
  // 32-bit, which fails underlying MLIR lanes (Triton/cpu_mlir) verification.
  static const ExprRawInputs kRotationElementRaw{DataType::UNKNOWN, DataType::UNKNOWN, DataType::UNKNOWN,
                                                  DataType::UNKNOWN, DataType::BOOL};
  const Value rotated = e.map(rotationProgramIn(d.row->rotationElement, compute),
                              {selfFloat, mateFloat, cosValue, sinValue, idx.at(2)}, outputShape, &kRotationElementRaw);
  const Value rotatedStorage = e.narrow(rotated, dataType, compute);
  const Value staged = e.select(idx.at(7), rotatedStorage, selfValue);
  // The helpers stage the data's type T and assign it into the caller's output
  // (RotationContract.h): an output of another float type receives Z(T(...)),
  // the rotated pairs and the pass-through tail alike.
  const DataType outputType = d.slot.outputs.at(0).type;
  const Value result = outputType == dataType ? staged : e.narrow(staged, outputType, dataType);
  bindTypesOrThrow(lane, dispatchLaneTypes(d, stage));

  const auto store = [&]() {
    if constexpr (LaneWholeSpace<Lane>::value) io.write(0, {}, result);
    else io.write(0, row_dispatch::coordinatesOf(outputShape, io.row(), 'c', io), result);
  };
  row_dispatch::storeMemberRegion(stage, io, store, epilogue);
}

// ── POSITION_BIAS (ALiBi) ────────────────────────────────────────────────
//
// relative_position_bias.h's apply_alibi: row r = flat/(seq*kv) takes head
// r % numHeads while r < batch * numHeads, storing
// T(double(score) + double(-slope[r % numHeads]) * |sq - sk|); rows at or
// past batch * numHeads keep the score unchanged. positionBiasProgram()
// (RotationContract.h) is the row's own central graph for the biased value;
// this hook only derives (head, |sq - sk|, applies) from the flat position.

// distance (root, = |sq - sk|), headForBias (= r % numHeads), applies
// (bool, = r < appliesThreshold).
inline ExprGraph positionBiasDigitsGraph(LongType seq, LongType kv, LongType headsForBias,
                                         LongType appliesThreshold) {
  ExprGraph g;
  const Expr linear = g.input(0);
  const Expr kvC = g.c(static_cast<double>(kv));
  const Expr trailing = g.c(static_cast<double>(seq * kv));
  const Expr r = linear / trailing;
  const Expr within = g.binary(ExprOp::FMOD, linear, trailing);
  const Expr sk = g.binary(ExprOp::FMOD, within, kvC);
  const Expr sq = within / kvC;
  const Expr headForBias = g.binary(ExprOp::FMOD, r, g.c(static_cast<double>(headsForBias)));
  const Expr distance = abs(sq - sk);
  const Expr applies = r < g.c(static_cast<double>(appliesThreshold));
  g.setRoot(distance);
  g.addOutput(headForBias);
  g.addOutput(applies);
  return g;
}

template <typename Lane>
RouteVerdict admitPositionBias(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                              const KernelStage& stage) {
  const PositionBiasContract& c = d.positionBias;
  if (!c.supported()) return c.reason;
  if (d.row == nullptr || d.row->positionBias.empty()) return "position-bias row has no central program";
  // The program-primitive table states this kind's tokens (ADR-0151 §7 STAGE 1; ProgramPrimitives.cpp POSITION_BIAS
  // entries): coverage, the device checks and the graph walks below stay this hook's.
  const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
  if (answer.state != ProgramAnswerState::DECLARED)
    THROW_EXCEPTION("position-bias admission: the program-primitive table states no answer for this dispatch");
  RouteVerdict why;
  for (TensorOp op : answer.tokens) {
    why = kernel_templates::requireTokens(tables.tensors, {op});
    if (!why.empty()) return why;
  }

  const DeviceProfile& device = row_dispatch::admissionDevice(d);
  const std::vector<LongType>& outputShape = d.slot.outputs.at(0).shape;
  const DataType addrType = shapeAddressIndexType(outputShape);
  if ((addrType == DataType::INT64 && !device.hasOrLegalizes(DeviceCapability::INT64)) || !device.computesIn(addrType))
    return "position-bias addressing needs exact " + DataTypeUtils::asString(addrType) + " indices";
  if (!device.computesIn(DataType::FLOAT32))
    return "position-bias needs FLOAT32 compute that " + device.deviceId + " lacks";
  // No tables.exprs.suppliesType(...) gate here -- see admitRotation/
  // admitBroadcastShape above for why: suppliesType(FLOAT32) is
  // unconditionally false for every lane, so gating on it declined
  // position-bias on every lane unconditionally. The real admission is
  // bindLaneTypes + admitGraph below.
  const SlotOperand& scoreOperand = d.slot.inputs.at(0);
  if (!tables.tensors.coversType(TensorOp::TAKE, scoreOperand.type, scoreOperand.quantFormat))
    return "position-bias cannot TAKE its score storage";

  why = bindLaneTypes(lane, rebind(d, stage, addrType));
  if (why.empty()) why = admitFlatOffset(lane, tables, outputShape, addrType);
  if (why.empty())
    why = kernel_templates::admitGraph(
        lane, tables.exprs,
        positionBiasDigitsGraph(scoreOperand.shape.at(2), scoreOperand.shape.at(3), c.heads,
                               scoreOperand.shape.at(0) * c.heads),
        1);
  if (why.empty()) why = bindLaneTypes(lane, rebind(d, stage, DataType::FLOAT32, c.scalars));
  if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, d.row->positionBias, 3);
  if (why.empty() && !tables.tensors.coversType(TensorOp::NARROW, DataType::DOUBLE))
    why = "position-bias conversion does not hold its DOUBLE operands";
  const RouteVerdict restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  return !why.empty() ? why : restore;
}

template <typename Lane>
void emitPositionBias(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStage& stage,
                      DispatchIO<Lane>& io, const std::function<void()>& epilogue) {
  using Value = typename Lane::Value;
  const PositionBiasContract& c = d.positionBias;
  const SlotOperand& scoreOperand = d.slot.inputs.at(0);
  const std::vector<LongType>& outputShape = d.slot.outputs.at(0).shape;
  const DataType outputType = d.slot.outputs.at(0).type;
  const DataType addrType = shapeAddressIndexType(outputShape);
  const kernel_templates::Emitter<Lane> e{lane, tables};

  bindInputStreams(lane, io, d);
  bindTypesOrThrow(lane, rebind(d, stage, addrType));
  const Value linear = flatOffset(e, outputShape);
  std::vector<uint8_t> boolOut;
  const auto idx = e.mapAll(
      positionBiasDigitsGraph(scoreOperand.shape.at(2), scoreOperand.shape.at(3), c.heads,
                             scoreOperand.shape.at(0) * c.heads),
      {linear}, outputShape, boolOut);
  // idx: 0 distance, 1 headForBias, 2 applies.
  const Value scoreValue = e.take(0, linear, outputShape, scoreOperand.type);

  bindTypesOrThrow(lane, rebind(d, stage, DataType::FLOAT32, c.scalars));
  const Value scoreDouble = e.narrow(scoreValue, DataType::DOUBLE, scoreOperand.type);
  const Value headDouble = e.narrow(idx.at(1), DataType::DOUBLE, addrType);
  const Value distanceDouble = e.narrow(idx.at(0), DataType::DOUBLE, addrType);
  const Value biased = e.map(d.row->positionBias, {scoreDouble, headDouble, distanceDouble}, outputShape);
  const Value biasedStorage = e.narrow(biased, outputType, DataType::DOUBLE);
  const Value result = e.select(idx.at(2), biasedStorage, scoreValue);
  bindTypesOrThrow(lane, dispatchLaneTypes(d, stage));

  const auto store = [&]() {
    if constexpr (LaneWholeSpace<Lane>::value) io.write(0, {}, result);
    else io.write(0, row_dispatch::coordinatesOf(outputShape, io.row(), 'c', io), result);
  };
  row_dispatch::storeMemberRegion(stage, io, store, epilogue);
}

}  // namespace shape_constant_hooks

// ── hook entry points ───────────────────────────────────────────────────

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::ROTATION>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  return shape_constant_hooks::admitRotation(lane, tables, d, stages.stages.at(s));
}
template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::ROTATION>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  shape_constant_hooks::emitRotation(lane, tables, d, stages.stages.at(s), io, epilogue);
}

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::POSITION_BIAS>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  return shape_constant_hooks::admitPositionBias(lane, tables, d, stages.stages.at(s));
}
template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::POSITION_BIAS>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  shape_constant_hooks::emitPositionBias(lane, tables, d, stages.stages.at(s), io, epilogue);
}

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::ONE_HOT>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  return shape_constant_hooks::admitOneHot(lane, tables, d, stages.stages.at(s));
}
template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::ONE_HOT>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  shape_constant_hooks::emitOneHot(lane, tables, d, stages.stages.at(s), io, epilogue);
}

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::SEQUENCE_MASK>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  return shape_constant_hooks::admitSequenceMask(lane, tables, d, stages.stages.at(s));
}
template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::SEQUENCE_MASK>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  shape_constant_hooks::emitSequenceMask(lane, tables, d, stages.stages.at(s), io, epilogue);
}

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::BROADCAST_SHAPE>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  return shape_constant_hooks::admitBroadcastShape(lane, tables, d, stages.stages.at(s));
}
template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::BROADCAST_SHAPE>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  shape_constant_hooks::emitBroadcastShape(lane, tables, d, stages.stages.at(s), io, epilogue);
}

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::REDUCTION_SHAPE>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  return shape_constant_hooks::admitReductionShape(lane, tables, d, stages.stages.at(s));
}
template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::REDUCTION_SHAPE>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  shape_constant_hooks::emitReductionShape(lane, tables, d, stages.stages.at(s), io, epilogue);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SHAPECONSTANTSTAGEHOOKS_H
