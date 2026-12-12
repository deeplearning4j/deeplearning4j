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

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/ConstantGenerationContract.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/IndexWidth.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/ShapeUtils.h>
#include <helpers/shape.h>

#include <limits>
#include <string>

namespace sd {
namespace kernelspec {

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

// The reason operand `inputIdx` cannot supply the values a describer reads
// from it, or "" when it can. Values are read only from an operand that holds
// them: a graph constant or a keyed shape control, whose values cannot change
// without a recompile. An empty operand owns no values; a reader of element 0
// rejects it here.
static std::string constantValuesReason(const SlotDescriptor& slot, int inputIdx) {
  const SlotOperand& op = slot.inputs[static_cast<size_t>(inputIdx)];
  if (!op.holdsValues()) return "input " + std::to_string(inputIdx) + " is a runtime value; its values are not held";
  if (op.empty()) return "input " + std::to_string(inputIdx) + " has no host values";
  return "";
}

// True exactly when every value held by an INT64/UINT64 constant operand fits
// in int32 -- the same numeric fact value-bounded operand storage
// (boundedOperandRejection, RowDispatch.cpp) checks for other keyed operands,
// re-derived here so this contract stays lane-neutral while still only
// answering this question once per resolved operand. The values are the
// operand's held doubles. Rounding to double is monotone and 2^31 is exact, so
// a value outside the int32 range never rounds into it. A UINT64 value is
// non-negative and is compared against the int32 maximum only.
static bool constantFitsInt32(const SlotOperand& operand) {
  if (operand.empty()) return true;
  const DataType type = operandLiveType(operand);
  const ElementTypeInfo& info = elementTypeInfo(type);
  // Only the two 64-bit integer storages (ElementTypeTable.h) need this
  // narrowing check; every other storage is already <=32 bits.
  if (!(info.isInteger() && info.valueBits == 64)) return false;
  const double low = info.isUnsignedInteger() ? 0.0 : static_cast<double>(std::numeric_limits<int32_t>::min());
  const double high = static_cast<double>(std::numeric_limits<int32_t>::max());
  for (double value : operand.values) {
    if (value < low || value > high) return false;
  }
  return true;
}

static bool isConstantGenRow(const KernelSpec* row, ConstantGenIotaKind kind) {
  return row != nullptr && row->category == KernelCategory::CONSTANT_GENERATION &&
         row->constantGenExpansion == ConstantGenExpansion::IOTA && row->constantGenIotaKind == kind;
}

// ---------------------------------------------------------------------------
// onehot
// ---------------------------------------------------------------------------

std::string oneHotRowAdmissionReason(const SlotDescriptor& slot) {
  const KernelSpec* row = slotRow(slot);
  if (!isConstantGenRow(row, ConstantGenIotaKind::ONE_HOT)) return "the op has no ONE_HOT row";
  if (slot.outputs.size() != 1) return "onehot has exactly one output";
  if (slot.inputs.empty()) return "onehot has no indices input";
  // Mirrors describeOneHotContract's own reads exactly: depth reads tensor
  // input 1 only when iArgs[1] is absent, and a depth that is not held is the
  // output's extent on the axis, so it needs no values. On/off read tensor
  // inputs 2/3 whenever they are wired (they win over tArgs) and must hold
  // their values. Indices (input 0) is the op's data operand and is never read.
  const int n = static_cast<int>(slot.inputs.size());
  const int numIArgs = static_cast<int>(slot.iArgs.size());
  if (numIArgs <= 1) {
    if (n <= 1) return "onehot has no depth source (no iArgs[1], no tensor input 1)";
    if (slot.inputs[1].holdsValues()) {
      const std::string why = constantValuesReason(slot, 1);
      if (!why.empty()) return why;
    }
  }
  for (int i = 2; i < n && i <= 3; i++) {
    const std::string why = constantValuesReason(slot, i);
    if (!why.empty()) return why;
  }
  return "";
}

OneHotContract describeOneHotContract(const SlotDescriptor& slot) {
  OneHotContract c;
  auto reject = [&c](std::string why) {
    c.reason = std::move(why);
    return c;
  };

  const std::string rowReason = oneHotRowAdmissionReason(slot);
  if (!rowReason.empty()) return reject(rowReason);

  const int n = static_cast<int>(slot.inputs.size());
  const int numIArgs = static_cast<int>(slot.iArgs.size());
  const int numTArgs = static_cast<int>(slot.tArgs.size());

  const SlotOperand& out = slot.outputs[0];
  c.outputType = operandLiveType(out);
  c.outputRank = static_cast<int>(out.shape.size());
  c.indicesType = operandLiveType(slot.inputs[0]);

  // axis: iArgs[0] (default -1), normalized relative to the OUTPUT's rank,
  // exactly as onehot.cpp's IMPL does (axis = output->rankOf() + axis).
  int axis = -1;
  if (numIArgs > 0) axis = static_cast<int>(slot.iArgs[0]);
  if (axis < 0) axis += c.outputRank;
  if (axis < 0 || axis >= c.outputRank) return reject("onehot axis is out of range after normalization");
  c.axis = axis;

  // depth: iArgs[1] wins when present (matches native's own numI()>1 check
  // before the tensor-input fallback); otherwise tensor input 1's held value.
  // A depth that is not held is the output's extent on the axis, which the
  // recorded output shape fixes.
  LongType depth = 0;
  if (numIArgs > 1) {
    depth = slot.iArgs[1];
  } else if (n > 1) {
    if (slot.inputs[1].holdsValues()) {
      const std::string why = constantValuesReason(slot, 1);
      if (!why.empty()) return reject(why);
      depth = static_cast<LongType>(slot.inputs[1].values[0]);
    } else {
      depth = out.shape[static_cast<size_t>(axis)];
    }
  } else {
    return reject("onehot has no depth source (no iArgs[1], no tensor input 1)");
  }
  if (depth <= 0) return reject("onehot depth must be positive");
  c.depth = depth;

  // on/off: tensor inputs 2/3 win over tArgs 0/1, exactly matching native's
  // own priority (block.width()>2 branch checked before block.numT()>0).
  double onValue = 1.0, offValue = 0.0;
  if (n > 2) {
    const std::string onWhy = constantValuesReason(slot, 2);
    if (!onWhy.empty()) return reject(onWhy);
    onValue = slot.inputs[2].values[0];
    if (n > 3) {
      const std::string offWhy = constantValuesReason(slot, 3);
      if (!offWhy.empty()) return reject(offWhy);
      offValue = slot.inputs[3].values[0];
    }
  } else if (numTArgs > 0) {
    onValue = slot.tArgs[0];
    if (numTArgs > 1) offValue = slot.tArgs[1];
  }
  c.onValue = onValue;
  c.offValue = offValue;

  return c;
}

// ---------------------------------------------------------------------------
// eye
// ---------------------------------------------------------------------------

std::string eyeRowAdmissionReason(const SlotDescriptor& slot) {
  const KernelSpec* row = slotRow(slot);
  if (!isConstantGenRow(row, ConstantGenIotaKind::EYE)) return "the op has no EYE row";
  if (slot.outputs.size() != 1) return "eye has exactly one output";
  // Mirrors describeEyeContract's own choice exactly. When every tensor input
  // holds its values, each must be non-empty; otherwise the sizes come from the
  // recorded output shape, which needs at least rows and cols (rank 2).
  const int n = static_cast<int>(slot.inputs.size());
  bool allHeld = true;
  for (int i = 0; i < n; i++) allHeld = allHeld && slot.inputs[i].holdsValues();
  if (!allHeld) {
    if (slot.outputs[0].shape.size() < 2) return "eye's output must be at least 2-D to read rows and cols from its shape";
    return "";
  }
  for (int i = 0; i < n; i++) {
    const std::string why = constantValuesReason(slot, i);
    if (!why.empty()) return why;
  }
  return "";
}

EyeContract describeEyeContract(const SlotDescriptor& slot) {
  EyeContract c;
  auto reject = [&c](std::string why) {
    c.reason = std::move(why);
    return c;
  };

  const std::string rowReason = eyeRowAdmissionReason(slot);
  if (!rowReason.empty()) return reject(rowReason);

  const int n = static_cast<int>(slot.inputs.size());
  const int numIArgs = static_cast<int>(slot.iArgs.size());

  const SlotOperand& out = slot.outputs[0];
  c.outputType = operandLiveType(out);
  if (!DataTypeUtils::isR(c.outputType) && !DataTypeUtils::isZ(c.outputType) && !DataTypeUtils::isB(c.outputType))
    return reject("eye's output dtype " + DataTypeUtils::asString(c.outputType) +
                  " is outside native eye's ALL_FLOATS|ALL_INTS|BOOL");

  bool allHeld = true;
  for (int i = 0; i < n; i++) allHeld = allHeld && slot.inputs[i].holdsValues();
  if (n > 0 && !allHeld) {
    // The sizes are runtime values, so rows, cols and the batch dims are the
    // recorded output's trailing and leading extents (admission requires rank
    // 2 or more). The order flag is a runtime value too and cannot be recovered
    // from the shape, so c.order keeps its default 'c'; no lane reads it.
    const int outRank = static_cast<int>(out.shape.size());
    c.rows = out.shape[static_cast<size_t>(outRank - 2)];
    c.cols = out.shape[static_cast<size_t>(outRank - 1)];
    for (int i = 0; i < outRank - 2; i++) c.batchDims.push_back(out.shape[static_cast<size_t>(i)]);
    if (c.rows < 0 || c.cols < 0) return reject("eye rows/cols must be non-negative");
    return c;
  }

  // Matches eye.cpp's DECLARE_SHAPE_FN exactly: block.width()==0 reads iArgs
  // directly as params; otherwise every tensor input's values (each input must
  // be 1D) are concatenated into params, in wiring order.
  std::vector<LongType> params;
  if (n == 0) {
    if (numIArgs == 0) return reject("eye has neither iArgs nor tensor inputs to read size from");
    params = slot.iArgs;
  } else {
    for (int i = 0; i < n; i++) {
      const std::string why = constantValuesReason(slot, i);
      if (!why.empty()) return reject(why);
      const SlotOperand& op = slot.inputs[static_cast<size_t>(i)];
      if (op.shape.size() > 1) return reject("eye tensor input " + std::to_string(i) + " must be scalar or 1D");
      for (double v : op.values) params.push_back(static_cast<LongType>(v));
    }
  }
  if (params.empty()) return reject("eye size is not provided");

  const bool ordered = (params[0] == -99 || params[0] == -102);
  if (!ordered) params.insert(params.begin(), -99);
  if (params.size() <= 1) return reject("eye size is not provided");

  c.order = static_cast<char>(-params[0]);
  const int size = static_cast<int>(params.size());
  if (size == 2) {
    c.rows = params[1];
    c.cols = params[1];
  } else if (size == 3) {
    c.rows = params[1];
    c.cols = params[2];
  } else {
    c.rows = params[1];
    c.cols = params[2];
    for (int i = 3; i < size; i++) c.batchDims.push_back(params[i]);
  }
  if (c.rows < 0 || c.cols < 0) return reject("eye rows/cols must be non-negative");

  return c;
}

// ---------------------------------------------------------------------------
// sequence_mask
// ---------------------------------------------------------------------------

std::string sequenceMaskRowAdmissionReason(const SlotDescriptor& slot) {
  const KernelSpec* row = slotRow(slot);
  if (!isConstantGenRow(row, ConstantGenIotaKind::SEQUENCE_MASK)) return "the op has no SEQUENCE_MASK row";
  if (slot.outputs.size() != 1) return "sequence_mask has exactly one output";
  if (slot.inputs.empty()) return "sequence_mask has no lengths input";
  return "";
}

SequenceMaskContract describeSequenceMaskContract(const SlotDescriptor& slot) {
  SequenceMaskContract c;
  auto reject = [&c](std::string why) {
    c.reason = std::move(why);
    return c;
  };

  const std::string rowReason = sequenceMaskRowAdmissionReason(slot);
  if (!rowReason.empty()) return reject(rowReason);

  // maxlen is the output's last extent: the shape fn bakes the op's maxlen
  // into the recorded output shape.
  const SlotOperand& out = slot.outputs[0];
  c.outputType = operandLiveType(out);
  const int outRank = static_cast<int>(out.shape.size());
  if (outRank < 1) return reject("sequence_mask output has no last dimension");
  c.width = out.shape[static_cast<size_t>(outRank - 1)];

  const SlotOperand& lengths = slot.inputs[0];
  c.lengthsType = operandLiveType(lengths);
  if (!DataTypeUtils::isZ(c.lengthsType) || DataTypeUtils::isB(c.lengthsType))
    return reject("sequence_mask lengths must use native integer storage");
  c.lengthsSigned = !DataTypeUtils::isU(c.lengthsType);
  // The two 64-bit integer storages (ElementTypeTable.h); c.lengthsType is
  // already confirmed integer above.
  c.lengthsNeedsWideCarrier = elementTypeInfo(c.lengthsType).valueBits == 64;

  // A runtime lengths tensor is legal for the op itself, so the contract only
  // records whether a wide lengths operand is a plan constant that fits in
  // int32; whether a 64-bit compare is exact is the lane's own capability
  // (OpenVINO's CPU plugin declines, CPU MLIR compares in full 64 bits).
  if (c.lengthsNeedsWideCarrier && lengths.holdsValues() && !lengths.empty()) {
    c.lengthsIsConstant = true;
    c.lengthsFitsInt32 = constantFitsInt32(lengths);
  }

  return c;
}

// ---------------------------------------------------------------------------
// lin_space (LINSPACE_LERP)
// ---------------------------------------------------------------------------

std::string linspaceRowAdmissionReason(const SlotDescriptor& slot) {
  const KernelSpec* row = slotRow(slot);
  if (!isConstantGenRow(row, ConstantGenIotaKind::LINSPACE_LERP)) return "the op has no LINSPACE_LERP row";
  if (slot.outputs.size() != 1) return "lin_space has exactly one output";
  const int n = static_cast<int>(slot.inputs.size());
  const int numIArgs = static_cast<int>(slot.iArgs.size());
  const int numTArgs = static_cast<int>(slot.tArgs.size());
  if (row->identity == KernelIdentityKind::LEGACY) {
    if (n != 0 || numTArgs != 3)
      return "legacy linspace needs no inputs and three tArgs (from, to, step)";
    return "";
  }
  const bool tensorForm = (n == 3);
  const bool argForm = (n == 0 && numTArgs == 2 && numIArgs >= 1);
  if (!tensorForm && !argForm)
    return "lin_space needs exactly 3 tensor inputs (start, stop/step, numElements), or 0 inputs with 2 tArgs "
           "and iArgs[0]";
  // The tensor form needs no constant source: the program reads start and
  // stop/step from inputs 0 and 1 at execution (LinspaceContract::
  // tensorEndpoints), and the count (input 2) only sizes the output, whose
  // resolved shape already carries it. A live placeholder or in-plan producer
  // on any of the three is admitted exactly like a constant.
  return "";
}

LinspaceContract describeLinspaceContract(const SlotDescriptor& slot) {
  LinspaceContract c;
  auto reject = [&c](std::string why) {
    c.reason = std::move(why);
    return c;
  };

  const std::string rowReason = linspaceRowAdmissionReason(slot);
  if (!rowReason.empty()) return reject(rowReason);

  const KernelSpec* row = slotRow(slot);
  const int n = static_cast<int>(slot.inputs.size());
  const bool hasBArgs = !slot.bArgs.empty();

  const SlotOperand& out = slot.outputs[0];
  c.outputType = operandLiveType(out);
  c.integerValued = DataTypeUtils::isZ(c.outputType);

  if (row->identity == KernelIdentityKind::LEGACY) {
    if (!DataTypeUtils::isR(c.outputType)) return reject("legacy linspace writes floating storage");
    c.numElements = out.elements();
    c.start = roundToStorage(slot.tArgs[0], c.outputType);
    const double end = roundToStorage(slot.tArgs[1], c.outputType);
    c.step = roundToStorage(slot.tArgs[2], c.outputType);
    // The NATIVE_FLOAT held-as type (ElementTypeTable.h): outputType is
    // already confirmed floating (DataTypeUtils::isR) above.
    c.computeType = elementTypeInfo(c.outputType).heldAs;
    ExprGraph& g = c.positionBody;
    const Expr position = g.input(0);
    const Expr from = g.c(c.start);
    if (c.step == 0.0) {
      const Expr denominator = storageRound(storageRound(g.c(static_cast<double>(c.numElements))) - g.c(1.0));
      // Interpolation casts the index to T; an explicit step instead uses
      // the mixed LongType/T multiply (float compute for HALF/BFLOAT16).
      const Expr fraction = storageRound(storageRound(position) / denominator);
      const Expr left = storageRound(from * storageRound(g.c(1.0) - fraction));
      const Expr right = storageRound(fraction * g.c(end));
      g.setRoot(storageRound(left + right));
    } else {
      g.setRoot(storageRound(from + storageRound(position * g.c(c.step))));
    }
    return c;
  }

  double start = 0.0, stepOrEnd = 1.0;
  LongType numElements = 0;
  bool endSpecified = false;

  if (n == 3) {
    // start and stop/step are read by the program at execution (see
    // LinspaceContract::tensorEndpoints), whatever their source. Each must
    // hold an element 0 for lin_space.cpp's e<double>(0) to read, and be a
    // numeric type the op's descriptor admits (ALL_FLOATS / ALL_INTS).
    for (int i = 0; i < 2; ++i) {
      const SlotOperand& endpoint = slot.inputs[static_cast<size_t>(i)];
      if (endpoint.empty()) return reject("input " + std::to_string(i) + " has no element 0 to read");
      const DataType type = operandLiveType(endpoint);
      if (!DataTypeUtils::isR(type) && !DataTypeUtils::isZ(type))
        return reject("input " + std::to_string(i) + " is neither a floating nor an integer type");
    }
    // The count only sizes the output: the shape pre-pass resolved input 2
    // into the output's own length (lin_space's DECLARE_SHAPE_FN).
    numElements = out.elements();
    // nInputs(=3) >= 2, so native's own `nInputs >= 2` default is true.
    c.endSpecified = hasBArgs ? slot.bArgs[0] != 0 : true;
    c.tensorEndpoints = true;
    c.numElements = numElements;
    return c;
  } else {
    start = slot.tArgs[0];
    stepOrEnd = slot.tArgs[1];
    numElements = slot.iArgs[0];
    // nInputs(=0) >= 2 is false, so native's own default here is false.
    endSpecified = hasBArgs ? slot.bArgs[0] != 0 : false;
  }

  if (numElements < 0) return reject("lin_space numElements must be non-negative");

  // Native's singleton branch assigns start without arithmetic. Retain its
  // unused step verbatim, never divide by zero; consumers must use
  // numElements == 1 to omit the multiply/add (including for -0/NaN/inf).
  double step = stepOrEnd;
  if (numElements != 1 && endSpecified) {
    step = (stepOrEnd - start) / (static_cast<double>(numElements) - 1.0);
  }

  c.start = start;
  c.step = step;
  c.numElements = numElements;
  return c;
}

// ---------------------------------------------------------------------------
// rank / size / size_at / shape_of
// ---------------------------------------------------------------------------

// Which kinds fall into this family is answered once, by
// kernelspec::isConstantGenIotaShapeMetadata (MetaOpTable.h/.cpp) -- no lane
// or contract re-derives that set independently (ADR-0141 M5).
std::string shapeMetadataRowAdmissionReason(const SlotDescriptor& slot) {
  const KernelSpec* row = slotRow(slot);
  if (row == nullptr || row->category != KernelCategory::CONSTANT_GENERATION ||
      row->constantGenExpansion != ConstantGenExpansion::IOTA ||
      !isConstantGenIotaShapeMetadata(row->constantGenIotaKind))
    return "the op has no RANK_OF/SIZE_OF/SIZE_AT_OF/SHAPE_OF row";
  if (slot.outputs.size() != 1) return "shape metadata has exactly one output";
  if (slot.inputs.empty()) return "shape metadata has no source tensor input";
  if (row->constantGenIotaKind == ConstantGenIotaKind::SIZE_AT_OF && slot.iArgs.empty())
    return "size_at has no iArgs[0] (dim) to read";
  return "";
}

ShapeMetadataContract describeShapeMetadataContract(const SlotDescriptor& slot) {
  ShapeMetadataContract c;
  auto reject = [&c](std::string why) {
    c.reason = std::move(why);
    return c;
  };

  const std::string rowReason = shapeMetadataRowAdmissionReason(slot);
  if (!rowReason.empty()) return reject(rowReason);

  const KernelSpec* row = slotRow(slot);
  c.kind = row->constantGenIotaKind;
  c.outputType = operandLiveType(slot.outputs[0]);

  // The source's recorded shape is the value every metadata kind reads.
  const SlotOperand& source = slot.inputs[0];
  const int rank = static_cast<int>(source.shape.size());
  if (c.kind == ConstantGenIotaKind::RANK_OF) c.scalarValue = rank;
  if (c.kind == ConstantGenIotaKind::SIZE_OF) c.scalarValue = source.elements();

  if (c.kind == ConstantGenIotaKind::SIZE_AT_OF) {
    int dim = static_cast<int>(slot.iArgs[0]);
    if (dim < 0) dim += rank;
    if (dim < 0 || dim >= rank) return reject("size_at dim is out of range after normalization");
    c.dim = dim;
    c.scalarValue = source.shape[static_cast<size_t>(dim)];
  }

  if (c.kind == ConstantGenIotaKind::SHAPE_OF) {
    // shapeOfHelper (cpu/cuda) writes shape::shapeOf(x->shapeInfo())[0..rank)
    // verbatim, in order -- this mirrors that exactly rather than deriving it
    // from the resolved output's own length (which is the same value, rank,
    // but reading it from the source keeps this contract's two REQUIRE_TRUE-
    // enforced quantities -- source rank and output length -- from silently
    // diverging whenever a caller wires a differently sized output buffer).
    c.shapeValues = source.shape;
  }

  return c;
}

// ---------------------------------------------------------------------------
// broadcast_dynamic_shape (BROADCAST_SHAPE)
// ---------------------------------------------------------------------------

// The op declares no iArgs/tArgs/bArgs and its body reads none, so none is
// checked here. Both shape vectors must hold their values (a graph constant or
// a keyed shape control): the contract proves native's broadcast check over
// their values.
std::string broadcastShapeRowAdmissionReason(const SlotDescriptor& slot) {
  const KernelSpec* row = slotRow(slot);
  if (!isConstantGenRow(row, ConstantGenIotaKind::BROADCAST_SHAPE)) return "the op has no BROADCAST_SHAPE row";
  if (slot.outputs.size() != 1) return "broadcast_dynamic_shape has exactly one output";
  if (slot.inputs.size() != 2) return "broadcast_dynamic_shape reads exactly two shape vectors";
  for (int input = 0; input < 2; input++) {
    if (!slot.inputs[static_cast<size_t>(input)].holdsValues())
      return "input " + std::to_string(input) + " is a runtime value; its values are not held";
  }
  return "";
}

BroadcastShapeContract describeBroadcastShapeContract(const SlotDescriptor& slot) {
  BroadcastShapeContract c;
  auto reject = [&c](std::string why) {
    c.reason = std::move(why);
    return c;
  };

  const std::string rowReason = broadcastShapeRowAdmissionReason(slot);
  if (!rowReason.empty()) return reject(rowReason);

  const SlotOperand& output = slot.outputs[0];
  if (output.shape.size() != 1) return reject("broadcast_dynamic_shape output must be a vector");
  c.outputLength = output.elements();

  std::vector<LongType> extents[2];
  for (int input = 0; input < 2; input++) {
    // An empty shape vector is legal (a scalar's shape) and holds no values.
    const SlotOperand& op = slot.inputs[static_cast<size_t>(input)];
    if (op.shape.size() != 1) return reject("input " + std::to_string(input) + " must be a rank-1 shape vector");
    const DataType type = operandLiveType(op);
    if (!DataTypeUtils::isZ(type) || DataTypeUtils::isB(type))
      return reject("input " + std::to_string(input) + " must use native integer storage");
    if (input == 0) {
      c.shapeType = type;
    } else if (type != c.shapeType) {
      return reject("both shape vectors must share one integer type");
    }
    for (double value : op.values) extents[input].push_back(static_cast<LongType>(value));
  }
  c.xLength = static_cast<LongType>(extents[0].size());
  c.yLength = static_cast<LongType>(extents[1].size());

  if (operandLiveType(output) != c.shapeType)
    return reject("the output must use the shape vectors' integer type");
  if (c.outputLength != (c.xLength > c.yLength ? c.xLength : c.yLength))
    return reject("the output length must be the longer shape vector's length");
  if (c.outputLength > SD_MAX_RANK) return reject("a broadcast shape longer than SD_MAX_RANK has no native shape");

  // The two 64-bit integer storages (ElementTypeTable.h); shape vectors are
  // always an integer dtype.
  c.needsWideCarrier = elementTypeInfo(c.shapeType).valueBits == 64;
  c.valuesFitInt32 = true;
  for (LongType i = 0; i < c.outputLength; i++) {
    const LongType x = i < c.xLength ? extents[0][static_cast<size_t>(c.xLength - 1 - i)] : 1;
    const LongType y = i < c.yLength ? extents[1][static_cast<size_t>(c.yLength - 1 - i)] : 1;
    if (x < 0 || y < 0) return reject("a negative extent has no broadcast result the select reproduces");
    if (x != y && x != 1 && y != 1) return reject("the shape vectors do not broadcast; native refuses the pair");
    if (x > std::numeric_limits<int32_t>::max() || y > std::numeric_limits<int32_t>::max())
      c.valuesFitInt32 = false;
  }

  // The same broadcastShapeExtent every device lane lowers, over host scalars.
  struct HostLane {
    LongType constant(LongType v) { return v; }
    bool equal(LongType a, LongType b) { return a == b; }
    bool less(LongType a, LongType b) { return a < b; }
    LongType subtract(LongType a, LongType b) { return a - b; }
    LongType select(bool p, LongType a, LongType b) { return p ? a : b; }
  } lane;
  auto load = [&](int operand, LongType i) -> LongType {
    return extents[operand][static_cast<size_t>(i)];
  };
  c.values.reserve(static_cast<size_t>(c.outputLength));
  for (LongType i = 0; i < c.outputLength; i++)
    c.values.push_back(broadcastShapeExtent(c, i, lane, lane, load));
  return c;
}

// ---------------------------------------------------------------------------
// evaluate_reduction_shape (REDUCTION_SHAPE)
// ---------------------------------------------------------------------------

// The op declares no iArgs/tArgs; keepDims/oldFormat come from bArgs(0)/(1)
// (default false, matching the op's own IMPL). Both the source shape vector
// and the axis vector must hold their values: the contract runs native's
// own evalReduceShapeInfo over them.
std::string reductionShapeRowAdmissionReason(const SlotDescriptor& slot) {
  const KernelSpec* row = slotRow(slot);
  if (!isConstantGenRow(row, ConstantGenIotaKind::REDUCTION_SHAPE)) return "the op has no REDUCTION_SHAPE row";
  if (slot.outputs.size() != 1) return "evaluate_reduction_shape has exactly one output";
  if (slot.inputs.size() != 2) return "evaluate_reduction_shape reads exactly a shape vector and an axis vector";
  for (int input = 0; input < 2; input++) {
    if (!slot.inputs[static_cast<size_t>(input)].holdsValues())
      return "input " + std::to_string(input) + " is a runtime value; its values are not held";
  }
  return "";
}

ReductionShapeContract describeReductionShapeContract(const SlotDescriptor& slot) {
  ReductionShapeContract c;
  auto reject = [&c](std::string why) {
    c.reason = std::move(why);
    return c;
  };

  const std::string rowReason = reductionShapeRowAdmissionReason(slot);
  if (!rowReason.empty()) return reject(rowReason);

  const SlotOperand& output = slot.outputs[0];
  if (output.shape.size() != 1) return reject("evaluate_reduction_shape output must be a vector");
  c.outputLength = output.elements();
  c.shapeType = operandLiveType(output);

  const SlotOperand& shapeOp = slot.inputs[0];
  if (shapeOp.shape.size() != 1) return reject("input 0 must be a rank-1 shape vector");
  if (!DataTypeUtils::isZ(operandLiveType(shapeOp))) return reject("input 0 must use native integer storage");

  const SlotOperand& axisOp = slot.inputs[1];
  if (axisOp.shape.size() > 1) return reject("input 1 (axis) must be a scalar or rank-1 vector");
  if (!DataTypeUtils::isZ(operandLiveType(axisOp))) return reject("input 1 (axis) must use native integer storage");

  c.keepDims = !slot.bArgs.empty() && slot.bArgs[0] != 0;
  c.oldFormat = slot.bArgs.size() > 1 && slot.bArgs[1] != 0;

  std::vector<LongType> shapeValues;
  shapeValues.reserve(shapeOp.values.size());
  for (double value : shapeOp.values) shapeValues.push_back(static_cast<LongType>(value));

  std::vector<LongType> axis;
  axis.reserve(axisOp.values.size());
  for (double value : axisOp.values) axis.push_back(static_cast<LongType>(value));

  // Identical to evaluate_reduction_shape's own IMPL: build a synthetic
  // 'c'-ordered shapeInfo of rank shapeLength from the shape vector's
  // values, then run the native reduce-shape algorithm once on the host.
  auto* tempShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(DataType::INT64, 'c', shapeValues);
  auto* reducedShapeInfo =
      ShapeUtils::evalReduceShapeInfo('c', &axis, tempShapeInfo, c.keepDims, c.oldFormat, nullptr);
  if (reducedShapeInfo == nullptr) return reject("evalReduceShapeInfo could not resolve a reduce shape");
  const LongType resolvedRank = shape::rank(reducedShapeInfo);
  if (resolvedRank != c.outputLength)
    return reject("evalReduceShapeInfo's resolved rank does not match the output length");

  c.values.reserve(static_cast<size_t>(resolvedRank));
  for (LongType e = 0; e < resolvedRank; e++) c.values.push_back(reducedShapeInfo[e + 1]);

  // Same wide-carrier/fits-int32 split BROADCAST_SHAPE uses: a lane whose
  // integer compute is 32-bit narrows a 64-bit-typed output only when every
  // resolved extent actually fits.
  // The two 64-bit integer storages (ElementTypeTable.h); shape vectors are
  // always an integer dtype.
  c.needsWideCarrier = elementTypeInfo(c.shapeType).valueBits == 64;
  c.valuesFitInt32 = true;
  for (LongType v : c.values) {
    if (v > std::numeric_limits<int32_t>::max() || v < std::numeric_limits<int32_t>::min()) {
      c.valuesFitInt32 = false;
      break;
    }
  }
  return c;
}

// ---------------------------------------------------------------------------
// min_max_datatype (DTYPE_LIMIT)
// ---------------------------------------------------------------------------

// Writes the exact native min/max limit for `type` into `c`, calling the
// SAME DataTypeUtils::min<T>()/max<T>() specializations
// ops/declarable/generic/datatypes/min_max_datatype.cpp's own op body calls,
// guarded by the identical HAS_* macros -- never a second, independently
// transcribed literal table that could silently drift from native's.
static bool writeDtypeLimit(DtypeLimitContract& c, DataType type, bool wantMax) {
  if (!wantMax) {
    switch (type) {
#ifdef HAS_UINT8
      case DataType::UINT8:
        c.valueKind = DtypeLimitContract::ValueKind::SIGNED_INTEGER;
        c.integerValue = DataTypeUtils::min<uint8_t>();
        return true;
#endif
#ifdef HAS_INT8
      case DataType::INT8:
        c.valueKind = DtypeLimitContract::ValueKind::SIGNED_INTEGER;
        c.integerValue = DataTypeUtils::min<int8_t>();
        return true;
#endif
#ifdef HAS_BOOL
      case DataType::BOOL:
        c.valueKind = DtypeLimitContract::ValueKind::SIGNED_INTEGER;
        c.integerValue = DataTypeUtils::min<bool>();
        return true;
#endif
#ifdef HAS_BFLOAT16
      case DataType::BFLOAT16:
        c.valueKind = DtypeLimitContract::ValueKind::FLOATING;
        c.doubleValue = static_cast<double>(DataTypeUtils::min<bfloat16>());
        return true;
#endif
#ifdef HAS_FLOAT16
      case DataType::HALF:
        c.valueKind = DtypeLimitContract::ValueKind::FLOATING;
        c.doubleValue = static_cast<double>(DataTypeUtils::min<float16>());
        return true;
#endif
#ifdef HAS_INT16
      case DataType::INT16:
        c.valueKind = DtypeLimitContract::ValueKind::SIGNED_INTEGER;
        c.integerValue = DataTypeUtils::min<int16_t>();
        return true;
#endif
#ifdef HAS_UINT16
      case DataType::UINT16:
        c.valueKind = DtypeLimitContract::ValueKind::SIGNED_INTEGER;
        c.integerValue = DataTypeUtils::min<uint16_t>();
        return true;
#endif
#ifdef HAS_INT32
      case DataType::INT32:
        c.valueKind = DtypeLimitContract::ValueKind::SIGNED_INTEGER;
        c.integerValue = DataTypeUtils::min<int>();
        return true;
#endif
#ifdef HAS_UINT32
      case DataType::UINT32:
        c.valueKind = DtypeLimitContract::ValueKind::SIGNED_INTEGER;
        c.integerValue = DataTypeUtils::min<uint32_t>();
        return true;
#endif
#ifdef HAS_FLOAT32
      case DataType::FLOAT32:
        c.valueKind = DtypeLimitContract::ValueKind::FLOATING;
        c.doubleValue = static_cast<double>(DataTypeUtils::min<float>());
        return true;
#endif
#ifdef HAS_UNSIGNEDLONG
      case DataType::UINT64:
        c.valueKind = DtypeLimitContract::ValueKind::UNSIGNED64;
        c.unsignedValue = static_cast<uint64_t>(DataTypeUtils::min<sd::UnsignedLong>());
        return true;
#endif
#ifdef HAS_LONG
      case DataType::INT64:
        c.valueKind = DtypeLimitContract::ValueKind::SIGNED_INTEGER;
        c.integerValue = DataTypeUtils::min<LongType>();
        return true;
#endif
#ifdef HAS_DOUBLE
      case DataType::DOUBLE:
        c.valueKind = DtypeLimitContract::ValueKind::FLOATING;
        c.doubleValue = DataTypeUtils::min<double>();
        return true;
#endif
      default:
        return false;
    }
  } else {
    switch (type) {
#ifdef HAS_UINT8
      case DataType::UINT8:
        c.valueKind = DtypeLimitContract::ValueKind::SIGNED_INTEGER;
        c.integerValue = DataTypeUtils::max<uint8_t>();
        return true;
#endif
#ifdef HAS_INT8
      case DataType::INT8:
        c.valueKind = DtypeLimitContract::ValueKind::SIGNED_INTEGER;
        c.integerValue = DataTypeUtils::max<int8_t>();
        return true;
#endif
#ifdef HAS_BOOL
      case DataType::BOOL:
        c.valueKind = DtypeLimitContract::ValueKind::SIGNED_INTEGER;
        c.integerValue = DataTypeUtils::max<bool>();
        return true;
#endif
#ifdef HAS_BFLOAT16
      case DataType::BFLOAT16:
        c.valueKind = DtypeLimitContract::ValueKind::FLOATING;
        c.doubleValue = static_cast<double>(DataTypeUtils::max<bfloat16>());
        return true;
#endif
#ifdef HAS_FLOAT16
      case DataType::HALF:
        c.valueKind = DtypeLimitContract::ValueKind::FLOATING;
        c.doubleValue = static_cast<double>(DataTypeUtils::max<float16>());
        return true;
#endif
#ifdef HAS_INT16
      case DataType::INT16:
        c.valueKind = DtypeLimitContract::ValueKind::SIGNED_INTEGER;
        c.integerValue = DataTypeUtils::max<int16_t>();
        return true;
#endif
#ifdef HAS_UINT16
      case DataType::UINT16:
        c.valueKind = DtypeLimitContract::ValueKind::SIGNED_INTEGER;
        c.integerValue = DataTypeUtils::max<uint16_t>();
        return true;
#endif
#ifdef HAS_INT32
      case DataType::INT32:
        c.valueKind = DtypeLimitContract::ValueKind::SIGNED_INTEGER;
        c.integerValue = DataTypeUtils::max<int>();
        return true;
#endif
#ifdef HAS_UINT32
      case DataType::UINT32:
        c.valueKind = DtypeLimitContract::ValueKind::SIGNED_INTEGER;
        c.integerValue = DataTypeUtils::max<uint32_t>();
        return true;
#endif
#ifdef HAS_FLOAT32
      case DataType::FLOAT32:
        c.valueKind = DtypeLimitContract::ValueKind::FLOATING;
        c.doubleValue = static_cast<double>(DataTypeUtils::max<float>());
        return true;
#endif
#ifdef HAS_UNSIGNEDLONG
      case DataType::UINT64:
        c.valueKind = DtypeLimitContract::ValueKind::UNSIGNED64;
        c.unsignedValue = static_cast<uint64_t>(DataTypeUtils::max<sd::UnsignedLong>());
        return true;
#endif
#ifdef HAS_LONG
      case DataType::INT64:
        c.valueKind = DtypeLimitContract::ValueKind::SIGNED_INTEGER;
        c.integerValue = DataTypeUtils::max<LongType>();
        return true;
#endif
#ifdef HAS_DOUBLE
      case DataType::DOUBLE:
        c.valueKind = DtypeLimitContract::ValueKind::FLOATING;
        c.doubleValue = DataTypeUtils::max<double>();
        return true;
#endif
      default:
        return false;
    }
  }
}

std::string dtypeLimitRowAdmissionReason(const SlotDescriptor& slot) {
  const KernelSpec* row = slotRow(slot);
  if (!isConstantGenRow(row, ConstantGenIotaKind::DTYPE_LIMIT)) return "the op has no DTYPE_LIMIT row";
  if (slot.outputs.size() != 1) return "min_max_datatype has exactly one output";
  if (slot.iArgs.size() < 2) return "min_max_datatype needs iArgs[0] (dtype) and iArgs[1] (min/max)";
  return "";
}

DtypeLimitContract describeDtypeLimitContract(const SlotDescriptor& slot) {
  DtypeLimitContract c;
  auto reject = [&c](std::string why) {
    c.reason = std::move(why);
    return c;
  };

  const std::string rowReason = dtypeLimitRowAdmissionReason(slot);
  if (!rowReason.empty()) return reject(rowReason);

  // min_max_datatype's own shape fn always sets the output's dtype to
  // DataTypeUtils::fromInt(iArgs[0]) -- the resolved output IS the target
  // type, read once instead of re-decoding iArgs[0] a second way.
  c.outputType = operandLiveType(slot.outputs[0]);
  c.targetType = c.outputType;
  c.wantMax = slot.iArgs[1] != 0;

  if (!writeDtypeLimit(c, c.targetType, c.wantMax))
    return reject("min_max_datatype: " + DataTypeUtils::asString(c.targetType) +
                  " has no DataTypeUtils::min/max in this build");

  return c;
}

std::string fillRowAdmissionReason(const SlotDescriptor& slot) {
  const KernelSpec* row = slotRow(slot);
  if (row == nullptr || row->category != KernelCategory::CONSTANT_GENERATION ||
      row->constantGenExpansion != ConstantGenExpansion::FILL)
    return "the op has no FILL row";
  if (slot.outputs.size() != 1) return "a FILL row has exactly one output";
  double unusedFillValue = 0.0;
  if (!metaConstantGenFillValue(row, &unusedFillValue) && !metaConstantGenReadsInitBArg0(row))
    return "the FILL row has no fixed body or create's own init convention (e.g. fill_as)";
  return "";
}

FillContract describeFillContract(const SlotDescriptor& slot) {
  FillContract c;
  auto reject = [&c](std::string why) {
    c.reason = std::move(why);
    return c;
  };

  const std::string rowReason = fillRowAdmissionReason(slot);
  if (!rowReason.empty()) return reject(rowReason);

  const KernelSpec* row = slotRow(slot);

  c.outputType = operandLiveType(slot.outputs[0]);

  double value = 0.0;
  if (metaConstantGenFillValue(row, &value)) {
    // ones_as / zeros_as (and their DECLARE_SYNs): a fixed row-level CONST_F
    // body, independent of this slot's own operands.
    c.fillValue = value;
    c.hasDefinedValue = true;
    return c;
  }

  // create: the one body-less FILL row left after fillRowAdmissionReason's
  // check. Resolve the value from create's OWN bArg(0) ("init") convention
  // -- see this file's header comment and ops/declarable/generic/tensor/
  // create.cpp -- never from a tArg, which create's own IMPL does not read.
  if (slot.inputs.size() != 1) return reject("create has exactly one shape input");
  const DataType shapeType = operandLiveType(slot.inputs[0]);
  if (!DataTypeUtils::isZ(shapeType) && !DataTypeUtils::isB(shapeType))
    return reject("create shape input must have native integer or BOOL storage");
  const bool init = slot.bArgs.empty() || slot.bArgs[0] != 0;
  if (!init) {
    // Undefined native content -- ok() stays true (the row and output shape
    // resolved fine), but hasDefinedValue stays false so every caller must
    // decline rather than invent a value no native run promises.
    return c;
  }
  c.fillValue = 0.0;
  c.hasDefinedValue = true;
  return c;
}

ScalarFillContract describeScalarFillContract(const SlotDescriptor& slot) {
  ScalarFillContract c;
  const KernelSpec* row = slotRow(slot);
  // Decode the existing canonical KernelSpec rows, never a backend recipe.
  const bool fill = row && row->category == KernelCategory::DATA_MOVEMENT &&
                    row->layoutExpansion == LayoutExpansion::BROADCAST;
  // FILL without a fixed expression or an initialization policy takes a
  // runtime value, rather than a second operation-identity discriminator.
  const bool fillAs = row && row->category == KernelCategory::CONSTANT_GENERATION &&
                      row->constantGenExpansion == ConstantGenExpansion::FILL &&
                      !row->hasBody && !row->constantGenReadsInitBArg0;
  if ((!fill && !fillAs) || slot.inputs.empty() || slot.outputs.size() != 1) {
    c.reason = "the op has no scalar/tensor fill value-source contract";
    return c;
  }
  c.outputType = operandLiveType(slot.outputs[0]);
  if (fill) {
    if (!DataTypeUtils::isZ(operandLiveType(slot.inputs[0]))) {
      c.reason = "fill shape input must have native integer storage";
      return c;
    }
  }
  if (slot.inputs.size() > 1) {
    // fill.cpp assigns input 1; CONFIGURABLE fill_as.cpp assigns its donor
    // input 0 in the multi-input form (not input 1).
    c.tensorValueInput = fill ? 1 : 0;
  } else if (!slot.tArgs.empty()) {
    double v = slot.tArgs[0];
    // Native fill.cpp assigns T_ARG(0) via NDArray::assign(double) -> templatedSet -> sd::sd_cast<double, T>,
    // which converts non-zero/NaN/inf to true for BOOL and saturates floating values into integer output ranges
    // (e.g. -3.5 -> 0 for UINT8) rather than wrapping.
    if (DataTypeUtils::isB(c.outputType)) {
      v = (v != 0.0) ? 1.0 : 0.0;
    } else if (DataTypeUtils::isZ(c.outputType)) {
      const ElementTypeInfo& info = elementTypeInfo(c.outputType);
      if (std::isnan(v)) {
        v = 0.0;
      } else if (info.isUnsignedInteger()) {
        if (v <= 0.0) {
          v = 0.0;
        } else {
          const double hi = info.valueBits >= 64 ? 18446744073709551616.0 : std::ldexp(1.0, info.valueBits) - 1.0;
          if (v >= hi) v = hi;
        }
      } else if (info.isSigned()) {
        const double lo = -std::ldexp(1.0, info.valueBits - 1);
        const double hi = info.valueBits >= 64 ? 9223372036854775808.0 : std::ldexp(1.0, info.valueBits - 1) - 1.0;
        if (v <= lo) v = lo;
        else if (v >= hi) v = hi;
      }
    }
    c.value = v;
  } else if (!slot.iArgs.empty()) {
    const LongType raw = slot.iArgs[0];
    if (DataTypeUtils::isB(c.outputType)) {
      c.integerValued = true;
      c.integerValue = raw != 0 ? 1 : 0;
    } else if (DataTypeUtils::isR(c.outputType)) {
      c.integerValued = false;
      c.value = static_cast<double>(raw);
    } else {
      c.integerValued = true;
      switch (c.outputType) {
        case DataType::INT8: c.integerValue = static_cast<LongType>(static_cast<int8_t>(raw)); break;
        case DataType::UINT8: c.integerValue = static_cast<LongType>(static_cast<uint8_t>(raw)); break;
        case DataType::INT16: c.integerValue = static_cast<LongType>(static_cast<int16_t>(raw)); break;
        case DataType::UINT16: c.integerValue = static_cast<LongType>(static_cast<uint16_t>(raw)); break;
        case DataType::INT32: c.integerValue = static_cast<LongType>(static_cast<int32_t>(raw)); break;
        case DataType::UINT32: c.integerValue = static_cast<LongType>(static_cast<uint32_t>(raw)); break;
        default: c.integerValue = raw; break;
      }
    }
  } else if (fill && !slot.bArgs.empty()) {
    c.integerValued = true;
    c.integerValue = slot.bArgs[0] != 0 ? 1 : 0;
  } else {
    return c;
  }
  c.hasDefinedValue = true;
  return c;
}

// The kernelspec index-width rule (IndexWidth.h), applied to a resolved layout.
bool constantGenerationNeeds64BitIndex(const std::vector<int64_t>& dimensions,
                                       const std::vector<int64_t>& strides, int64_t offset) {
  return stridedLayoutNeeds64BitIndex(std::vector<LongType>(dimensions.begin(), dimensions.end()),
                                      std::vector<LongType>(strides.begin(), strides.end()),
                                      static_cast<LongType>(offset));
}

}  // namespace kernelspec
}  // namespace sd
