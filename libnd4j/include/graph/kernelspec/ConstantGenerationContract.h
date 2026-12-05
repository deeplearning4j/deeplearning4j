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

#ifndef LIBND4J_KERNELSPEC_CONSTANTGENERATIONCONTRACT_H
#define LIBND4J_KERNELSPEC_CONSTANTGENERATIONCONTRACT_H

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <system/common.h>

#include <cstdint>
#include <string>
#include <vector>

// The shared contracts for every CONSTANT_GENERATION row whose
// constantGenIotaKind is ONE_HOT, EYE, SEQUENCE_MASK, LINSPACE_LERP (the
// modern lin_space CUSTOM_OP; see KernelSpec.h's tag comment for how this
// differs from the legacy RandomOp consumer the tag was first written for),
// RANK_OF, SIZE_OF, SIZE_AT_OF, BROADCAST_SHAPE (broadcast_dynamic_shape), or
// DTYPE_LIMIT (min_max_datatype) -- each
// decoded once per slot from whichever native argument form
// (iArgs/tArgs/D_ARG/tensor inputs) the op actually used, so every compiled
// lane (OpenVINO today; Triton/Vulkan/MLX/CPU-MLIR as they are wired onto
// this contract later) reads the identical resolved operands instead of
// re-deriving its own per-op parsing, and a lane that cannot represent an
// operand exactly declines instead of guessing.
//
// This mirrors ArithmeticSequenceContract.h's split for the ARITHMETIC_SEQUENCE
// row: "what a slot reads" is resolved here, once; the per-element value a
// lane computes from those operands is still each lane's own emission (every
// one of these ops is simple enough -- a comparison or an affine map of the
// destination coordinate, or a pure scalar -- that no shared ExprGraph body
// is needed yet, matching ArithmeticSequenceContract's own rationale).
// BROADCAST_SHAPE is the exception: its alignment and broadcast rule are
// lane-generic templates below (broadcastShapeExtent / broadcastShapeVector),
// so a lane only supplies primitives.
namespace sd {
namespace kernelspec {

// ---------------------------------------------------------------------------
// onehot
// ---------------------------------------------------------------------------
// value = onValue if the destination's `axis` coordinate equals the index
// read from the indices input at the same position (every other coordinate
// held fixed), else offValue. ops/declarable/generic/parity_ops/onehot.cpp +
// helpers/one_hot.cpp: axis is resolved relative to the OUTPUT's rank
// (inputRank + 1) and is always >= 0 here; depth is validated > 0; on/off
// default to 1.0/0.0 and are read from iArgs/tArgs/tensor inputs in the
// native op's own priority order (tensor inputs 2/3 win over tArgs 0/1 when
// both are wired). The indices input (operand 0) keeps its own native dtype
// (ANY is allowed) -- native truncates it to LongType
// (`static_cast<LongType>(xBuffer[xOffset])`); a lane that cannot represent
// that cast exactly for the resolved indicesType must decline.
struct OneHotContract {
  std::string reason;
  bool ok() const { return reason.empty(); }

  int axis = -1;           // already normalized into [0, outputRank)
  LongType depth = 0;      // > 0 when ok()
  double onValue = 1.0;
  double offValue = 0.0;

  DataType indicesType = DataType::UNKNOWN;  // operand 0's resolved dtype
  DataType outputType = DataType::UNKNOWN;   // D_ARG(0) if present, else FLOAT32
  int outputRank = 0;
};

OneHotContract describeOneHotContract(const SlotDescriptor& slot);

std::string oneHotRowAdmissionReason(const SlotDescriptor& slot);

// ---------------------------------------------------------------------------
// eye
// ---------------------------------------------------------------------------
// value = 1 if the destination's last two coordinates (row, col) are equal,
// else 0, broadcast identically across any leading batch coordinates.
// ops/declarable/generic/linalg/eye.cpp's DECLARE_SHAPE_FN: params[0] is an
// order flag (-99 'c', -102 'f', defaulted to -99 when absent); size==2 is
// square (rows=cols=params[1]); size==3 is rectangular (rows=params[1],
// cols=params[2]); size>3 additionally carries batch dims, which land FIRST
// in the final shape (shapeVec = [batch..., rows, cols]). Output storage
// admits the same set native's own DECLARE_TYPES advertises for eye --
// {ALL_FLOATS, ALL_INTS, BOOL}, not just the float family; any dtype outside
// that set must decline here, not downstream.
struct EyeContract {
  std::string reason;
  bool ok() const { return reason.empty(); }

  LongType rows = 0;
  LongType cols = 0;
  std::vector<LongType> batchDims;  // empty when eye is plain 2D; leading dims, outermost first
  char order = 'c';                 // informational only -- every lane that reads this contract
                                     // (OV, Vulkan, and Triton once wired) ignores memory order;
                                     // the framework fixes output layout at buffer-binding time
  DataType outputType = DataType::UNKNOWN;
};

EyeContract describeEyeContract(const SlotDescriptor& slot);

std::string eyeRowAdmissionReason(const SlotDescriptor& slot);

// ---------------------------------------------------------------------------
// sequence_mask
// ---------------------------------------------------------------------------
// value = (destination's last-axis coordinate `column`) < (the length read
// at every other coordinate), compared signed or unsigned per the lengths
// operand's own signedness -- never promoted to a shared wider type.
// helpers/cpu/sequence_mask.cpp: no on/off scalars, output is a plain 0/1
// cast to the resolved output storage type. `width` is the output's own
// resolved last dimension (the op's maxlen, already baked into the shape by
// the shape fn -- this contract reads the result, never re-derives it).
//
// lengthsNeedsWideCarrier is true for INT64/UINT64 lengths: OpenVINO's CPU
// plugin computes 64-bit arithmetic and comparisons in 32 bits (ADR-0141;
// this contract's resolution reuses that fact without depending on any OV
// type), so a *runtime* INT64/UINT64 length cannot be
// compared exactly. The one admitted exception, lengthsFitsInt32 (valid only
// when lengthsIsConstant), mirrors that value bound: every actual length value
// in the resolved constant fits in int32, so narrowing it to the island's
// 32-bit carrier loses nothing. The contract itself never declines on this:
// a lane whose compare is 32-bit (OpenVINO) must decline whenever
// lengthsNeedsWideCarrier is true and that exception does not hold, while a
// lane that compares in full 64 bits (CPU MLIR) admits every lengths dtype.
struct SequenceMaskContract {
  std::string reason;
  bool ok() const { return reason.empty(); }

  LongType width = 0;  // resolved output's last dim (maxlen)
  DataType lengthsType = DataType::UNKNOWN;
  bool lengthsSigned = true;
  bool lengthsNeedsWideCarrier = false;  // INT64 / UINT64
  bool lengthsIsConstant = false;
  bool lengthsFitsInt32 = false;  // valid only when lengthsIsConstant
  DataType outputType = DataType::UNKNOWN;
};

SequenceMaskContract describeSequenceMaskContract(const SlotDescriptor& slot);

std::string sequenceMaskRowAdmissionReason(const SlotDescriptor& slot);

// ---------------------------------------------------------------------------
// lin_space (ConstantGenIotaKind::LINSPACE_LERP)
// ---------------------------------------------------------------------------
// Modern lin_space: value = start + step * e, e the linear coordinate, computed
// exactly as NDArray::linspace(start, step) does: start/step/the multiply/
// the add all in double, static_cast<T> to storage type once at the end (a
// TRUNCATING cast for integer T, never std::llround -- ops/declarable/
// generic/tensor/lin_space.cpp has no rounding step of its own). This
// contract already performs the "endSpecified" -> step conversion
// (stepOrEndNum = (stepOrEndNum - start) / (numElements - 1.0)) native's op
// body does before calling linspace, so a lane only ever needs start/step/
// numElements/outputType -- never endSpecified. For numElements == 1,
// native performs assign(start) without arithmetic: consumers must preserve
// that branch (start + step*0 loses negative zero and mishandles NaN/inf
// steps). This contract never divides by zero while resolving step.
struct LinspaceContract {
  std::string reason;
  bool ok() const { return reason.empty(); }

  // Legacy storage-arithmetic form: INPUT(0) is the destination index.
  // Modern lin_space leaves this empty and uses double start/step below.
  ExprGraph positionBody;
  DataType computeType = DataType::DOUBLE;

  double start = 0.0;
  double step = 1.0;
  LongType numElements = 0;
  DataType outputType = DataType::UNKNOWN;
  bool integerValued = false;  // output dtype is an integer family (isZ)

  // The tensor form (3 inputs): start (input 0) and stop/step (input 1) are
  // read at element 0 by the program itself on every execution, exactly as
  // lin_space.cpp reads INPUT_VARIABLE(i)->e<double>(0) -- never baked into
  // the program, since a placeholder or an in-plan producer changes them
  // between executions. start/step above are then unused; numElements is the
  // output's own length (the shape pre-pass resolved input 2 into it) and
  // endSpecified decides whether input 1 is the stop or the step.
  bool tensorEndpoints = false;
  bool endSpecified = false;
};

LinspaceContract describeLinspaceContract(const SlotDescriptor& slot);

std::string linspaceRowAdmissionReason(const SlotDescriptor& slot);

// ---------------------------------------------------------------------------
// rank / size / size_at / shape_of (RANK_OF / SIZE_OF / SIZE_AT_OF / SHAPE_OF)
// ---------------------------------------------------------------------------
// rank/size/size_at are pure shape metadata -- a single scalar, not indexed
// by any destination coordinate. generic/shape/{rank,size,size_at}.cpp:
// output dtype is D_ARG(0) when present, else INT64 (never hardcoded i64 in
// the graph the way the current OpenVINO lowering does today). size_at's
// `dim` is resolved here with native's own negative-dim adjustment already
// applied (dim += rank when dim < 0) -- a lane reads a single non-negative
// dim.
//
// shape_of (generic/shape/shape.cpp) is the one member of this family whose
// value is a VECTOR, not a scalar: output length == the source tensor's
// rank, output dtype is INT_ARG(0)'s decoded dtype when block.numI() > 0,
// else INT64 (DECLARE_SHAPE_FN's own default -- never hardcoded i64 at the
// lane level either, even though INT64 happens to be the common case).
// helpers/{cpu,cuda}/shapeOpsHelper.cpp's shapeOfHelper writes
// shape::shapeOf(x->shapeInfo())[0..rank) verbatim (INT64/INT32 take a
// dedicated memcpy/cast loop; every other allowed integer output dtype goes
// through NDArray::p(), but the VALUES are identical either way) -- this
// contract resolves that same per-dimension extent vector once, from the
// SOURCE tensor's recorded shape (SlotDescriptor inputs[0].shape), so every
// lane reads the identical literal vector instead of re-deriving it from the
// wiring.
struct ShapeMetadataContract {
  std::string reason;
  bool ok() const { return reason.empty(); }

  ConstantGenIotaKind kind = ConstantGenIotaKind::UNRESOLVED;  // RANK_OF / SIZE_OF / SIZE_AT_OF / SHAPE_OF
  int dim = 0;                                                 // meaningful only for SIZE_AT_OF
  // meaningful only for SHAPE_OF; size() == source rank. No emitter consumes
  // this field yet -- OpenVINO's shape_of lowers through a ShapeOf primitive
  // directly instead; the Triton/Vulkan lane is this field's first
  // consumer, so its presence here without a caller is intentional, not dead.
  std::vector<LongType> shapeValues;
  LongType scalarValue = 0;  // RANK_OF / SIZE_OF / SIZE_AT_OF, resolved from the source shape
  DataType outputType = DataType::UNKNOWN;
};

ShapeMetadataContract describeShapeMetadataContract(const SlotDescriptor& slot);

std::string shapeMetadataRowAdmissionReason(const SlotDescriptor& slot);

// ---------------------------------------------------------------------------
// broadcast_dynamic_shape (BROADCAST_SHAPE)
// ---------------------------------------------------------------------------
// value[i] = select(xe == 1, ye, xe), xe/ye being x and y right-aligned to the
// output with every missing leading extent read as 1. parity_ops/
// broadcast_dynamic_shape.cpp builds a synthetic shape of rank |x| from x's
// values (likewise y) and takes ShapeUtils::evalBroadcastShapeInfo's result;
// for every pair that function admits, that is this select: equal extents
// pass through, a 1 takes the other extent, and its zero rules (0,1) -> 0,
// (1,0) -> 0, (0,0) -> 0 are the same select. A length-0 operand is a rank-0
// (scalar) shape, so every one of its extents reads as 1.
//
// Native THROWS for an aligned pair that is neither equal nor contains a 1,
// and sends a negative extent through branches the select does not
// reproduce. This contract therefore reads both operands' host values once
// and declines either case, which requires both to hold their values (the
// op is HOST_READBACK: a live control runs per step on the host anyway). The
// device then computes from the values it reads, never from a host result.
// x, y and the output share one integer storage type (native REQUIREs x and
// y to match; the shape fn gives the output x's type), and the output length
// is at most SD_MAX_RANK, the longest shape native can represent.
// needsWideCarrier/valuesFitInt32 follow SequenceMaskContract's split: a lane
// whose integer compare is 32-bit narrows a wide operand only when every
// value fits. `values` is broadcastShapeExtent (below) evaluated once over the
// admitted host values, for a lane whose constant generation bakes its values
// at build time the way SHAPE_OF's does (Triton); lanes that read the operands
// on device (OpenVINO, Vulkan) lower the template itself instead.
struct BroadcastShapeContract {
  std::string reason;
  bool ok() const { return reason.empty(); }

  LongType xLength = 0;
  LongType yLength = 0;
  LongType outputLength = 0;  // max(xLength, yLength): the resolved output's own length
  DataType shapeType = DataType::UNKNOWN;
  bool needsWideCarrier = false;  // INT64 / UINT64
  bool valuesFitInt32 = false;
  std::vector<LongType> values;  // outputLength broadcast extents
};

BroadcastShapeContract describeBroadcastShapeContract(const SlotDescriptor& slot);

std::string broadcastShapeRowAdmissionReason(const SlotDescriptor& slot);

inline LongType broadcastShapeOperandLength(const BroadcastShapeContract& c, int operand) {
  return operand == 0 ? c.xLength : c.yLength;
}

// Leading output coordinates that precede operand `operand` (0 = x, 1 = y)
// once it is right-aligned; each reads that operand's extent as 1.
inline LongType broadcastShapePadding(const BroadcastShapeContract& c, int operand) {
  return c.outputLength - broadcastShapeOperandLength(c, operand);
}

// The broadcast rule over two aligned extents (or extent vectors).
template <typename ExtentLane, typename Extent>
Extent broadcastShapeCombine(ExtentLane& extent, Extent x, Extent y) {
  return extent.select(extent.equal(x, extent.constant(1)), y, x);
}

// Per-element lanes: the result extent at output coordinate `coordinate`.
// `index` supplies constant/less/subtract/select over coordinates, `extent`
// supplies constant/equal/select in the shape storage type, and
// load(operand, coordinate) reads one extent of operand 0 (x) or 1 (y). A
// length-0 operand is never loaded.
template <typename IndexLane, typename ExtentLane, typename Index, typename Load>
auto broadcastShapeExtent(const BroadcastShapeContract& c, Index coordinate, IndexLane& index, ExtentLane& extent,
                          Load&& load) -> decltype(extent.constant(1)) {
  using Extent = decltype(extent.constant(1));
  auto aligned = [&](int operand) -> Extent {
    if (broadcastShapeOperandLength(c, operand) == 0) return extent.constant(1);
    const LongType padding = broadcastShapePadding(c, operand);
    if (padding == 0) return load(operand, coordinate);
    auto absent = index.less(coordinate, index.constant(padding));
    auto source = index.select(absent, index.constant(0), index.subtract(coordinate, index.constant(padding)));
    return extent.select(absent, extent.constant(1), load(operand, source));
  };
  return broadcastShapeCombine(extent, aligned(0), aligned(1));
}

// Whole-vector lanes: the result vector. `lane` supplies constant/equal/select
// (broadcasting a scalar constant), ones(n) (an n-extent vector of 1s) and
// concat(a, b); operand(k) is operand k's full vector. A length-0 operand is
// never read.
template <typename VectorLane, typename Operand>
auto broadcastShapeVector(const BroadcastShapeContract& c, VectorLane& lane, Operand&& operand)
    -> decltype(operand(0)) {
  using Vector = decltype(operand(0));
  auto aligned = [&](int k) -> Vector {
    if (broadcastShapeOperandLength(c, k) == 0) return lane.ones(c.outputLength);
    const LongType padding = broadcastShapePadding(c, k);
    return padding == 0 ? operand(k) : lane.concat(lane.ones(padding), operand(k));
  };
  return broadcastShapeCombine(lane, aligned(0), aligned(1));
}

// ---------------------------------------------------------------------------
// evaluate_reduction_shape (REDUCTION_SHAPE)
// ---------------------------------------------------------------------------
// value = the resolved reduce-shape vector: generic/shape/evaluate_reduction_
// shape.cpp's own IMPL builds a synthetic 'c'-ordered shapeInfo of rank
// |input 0| from input 0's values (a shape read as data, like
// BROADCAST_SHAPE's two operands -- NOT the source tensor's own shape the
// way SHAPE_OF reads it), then calls ShapeUtils::evalReduceShapeInfo with
// input 1's values as the dims-to-exclude axis vector and the op's own
// keepDims/oldFormat bArgs, and copies every resolved extent
// (shapeInfo[e + 1] for e in [0, rank)) into the output. This contract
// resolves that identical call once, on the host, from the same two
// value-level operands -- never a reimplementation of
// evalReduceShapeInfo's negative-dim resolution, dedup/sort or
// keepDims/oldFormat clamp at the lane level. Both operands must hold their
// values (the op is HOST_READBACK/DATA_DEPENDENT, exactly like
// BROADCAST_SHAPE), so admission proves the identical host values every
// lane then bakes or reads as a resolved constant.
struct ReductionShapeContract {
  std::string reason;
  bool ok() const { return reason.empty(); }

  DataType shapeType = DataType::UNKNOWN;  // the output's integer storage type
  bool keepDims = false;
  bool oldFormat = false;
  LongType outputLength = 0;      // the resolved output vector's length
  bool needsWideCarrier = false;  // INT64 / UINT64, same split BROADCAST_SHAPE uses
  bool valuesFitInt32 = false;
  std::vector<LongType> values;   // outputLength resolved reduce-shape extents
};

ReductionShapeContract describeReductionShapeContract(const SlotDescriptor& slot);

std::string reductionShapeRowAdmissionReason(const SlotDescriptor& slot);

// ---------------------------------------------------------------------------
// min_max_datatype (DTYPE_LIMIT)
// ---------------------------------------------------------------------------
// value = the declared dtype's exact numeric min or max. generic/datatypes/
// min_max_datatype.cpp reads iArgs[0] (the target dtype, DataTypeUtils::
// fromInt) and iArgs[1] (0 == min, nonzero == max) -- NOT a tArg; a prior
// OpenVINO lowering that read tArgs[0] for this op always saw 0.0, since
// min_max_datatype declares zero tArgs. This contract computes the exact
// limit by calling the SAME DataTypeUtils::min<T>()/max<T>() specializations
// the native op body calls (ConstantGenerationContract.cpp's
// writeDtypeLimit()), guarded by the identical HAS_* selective-build macros,
// so the value is bit-for-bit the native one rather than a second literal
// table that could drift from it.
//
// valueKind tells a lane which field to trust bit-exactly:
//   SIGNED_INTEGER -- integerValue (LongType) is exact; every signed/bool/
//                     narrow-unsigned type, UINT32, and INT64 fit in it.
//   UNSIGNED64     -- unsignedValue (uint64_t) is exact; UINT64's max does
//                     not fit in a signed LongType, nor exactly in a double.
//   FLOATING       -- doubleValue is exact for FLOAT32/HALF/BFLOAT16/DOUBLE.
struct DtypeLimitContract {
  std::string reason;
  bool ok() const { return reason.empty(); }

  enum class ValueKind : uint8_t { SIGNED_INTEGER, UNSIGNED64, FLOATING };

  DataType targetType = DataType::UNKNOWN;  // iArgs[0], decoded
  bool wantMax = false;                     // iArgs[1] != 0

  ValueKind valueKind = ValueKind::SIGNED_INTEGER;
  LongType integerValue = 0;
  uint64_t unsignedValue = 0;
  double doubleValue = 0.0;

  DataType outputType = DataType::UNKNOWN;  // resolved; always == targetType per native's shape fn
};

DtypeLimitContract describeDtypeLimitContract(const SlotDescriptor& slot);

std::string dtypeLimitRowAdmissionReason(const SlotDescriptor& slot);

// ---------------------------------------------------------------------------
// fill (create / ones_as / zeros_as -- ConstantGenExpansion::FILL, not IOTA)
// ---------------------------------------------------------------------------
// Every destination coordinate gets the identical scalar value -- no
// per-coordinate math, unlike every IOTA kind above. Two disjoint row shapes
// share this one expansion (KernelSpecOpTable.cpp, MetaOpTable.h):
//
//   - A row with a fixed CONST_F body (ones_as = 1.0, zeros_as and its
//     DECLARE_SYNs zeros_like/zeroslike = 0.0 -- fillAsRow) resolves its
//     value from metaConstantGenFillValue(), independent of this slot's own
//     operands.
//   - create (ops/declarable/generic/tensor/create.cpp) is the one body-less
//     FILL row left after that check: its own IMPL reads bArg(0) ("init",
//     default true when block.numB() == 0) and calls
//     OUTPUT_VARIABLE(0)->nullify() -- an explicit zero-fill -- only when
//     init is true. init == false leaves the output's content genuinely
//     undefined (whatever the allocator handed back), which no lane --
//     including two independent native runs of the same graph -- can
//     promise to reproduce. create declares and reads zero tArgs; this
//     contract resolves create's value from its own bArg(0), never from a
//     tArg, so a caller is never misled into trusting a tArg-0 convention
//     create's own IMPL does not implement.
//
// hasDefinedValue is false exactly for create(init == false); ok() still
// reports true in that case (the row and its output shape resolved fine, the
// same two-tier signal SequenceMaskContract's lengthsNeedsWideCarrier already
// uses) -- every caller MUST decline on !hasDefinedValue rather than invent a
// value no native run promises. fill_as (no body, no init convention) fails
// fillRowAdmissionReason below and never reaches this far.
struct FillContract {
  std::string reason;
  bool ok() const { return reason.empty(); }

  double fillValue = 0.0;        // valid only when hasDefinedValue
  bool hasDefinedValue = false;  // false only for create(init == false)
  DataType outputType = DataType::UNKNOWN;
};

FillContract describeFillContract(const SlotDescriptor& slot);

std::string fillRowAdmissionReason(const SlotDescriptor& slot);

// Native fill/fill_as value-source precedence. Unlike fixed FILL rows, these
// may assign a live tensor, or an exact integer literal (which must never pass
// through double). tensorValueInput is -1 for argument values; an undefined
// value means native performs no assignment, not a fabricated zero fill.
struct ScalarFillContract {
  std::string reason;
  bool ok() const { return reason.empty(); }
  bool hasDefinedValue = false;
  int tensorValueInput = -1;
  bool integerValued = false;
  LongType integerValue = 0;
  double value = 0.0;
  DataType outputType = DataType::UNKNOWN;
};

ScalarFillContract describeScalarFillContract(const SlotDescriptor& slot);

// Exact addressing-width proof for resolved layouts, including offset views.
// A target using signed 32-bit index types needs 64-bit indices when this is true.
bool constantGenerationNeeds64BitIndex(const std::vector<int64_t>& dimensions,
                                       const std::vector<int64_t>& strides, int64_t offset);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_CONSTANTGENERATIONCONTRACT_H
