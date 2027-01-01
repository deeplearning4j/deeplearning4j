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

// dispatchSlot (RowDispatch.h section 2): THE one place a row's category and
// expansion fields are read to pick its program. Every family's contract
// describer reads the SlotDescriptor itself (operand shapes, dtypes, strides,
// held values, arguments), so a descriptor built from a live plan, an eager
// call or a row sample is answered by the same code. Operand sources are
// dispatch-local: input i is source i, output k is source inputs.size() + k.

#include <execution/KernelStatusRecord.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/kernelspec/RowGraph.h>
#include <graph/kernelspec/RowGraphDispatch.h>
#include <graph/kernelspec/RowGraphWalk.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/EmissionIdentity.h>
#include <graph/kernelspec/TransientElementwiseRow.h>
#include <graph/kernelspec/GgmlBlockDecodeTemplates.h>
#include <graph/kernelspec/IArgVariants.h>
#include <graph/kernelspec/MovementContracts.h>
#include <graph/kernelspec/ExprNodeCopy.h>
#include <graph/kernelspec/Fp8LegalizedCall.h>
#include <graph/kernelspec/IndexReadInputs.h>
#include <graph/kernelspec/IntegralFloatBodySignature.h>
#include <graph/kernelspec/IntegralPromotedComputeType.h>
#include <graph/kernelspec/KernelExprMath.h>
#include <graph/kernelspec/KernelSpecFusedMembers.h>
#include <graph/kernelspec/MatmulGemmFlags.h>
#include <graph/kernelspec/PermutationTemplates.h>
#include <graph/kernelspec/PromotedValueOutputSignature.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/RowProgramSelector.h>
#include <graph/kernelspec/RowTyping.h>
#include <graph/kernelspec/RuntimeOracles.h>
#include <graph/kernelspec/StagedFloatOutputSignature.h>
#include <graph/kernelspec/WidenedScalarSignature.h>
#include <graph/reference/ReferenceLaneHarness.h>
#include <helpers/ShapeBuilders.h>
#include <helpers/shape.h>
#include <ops/declarable/OpDescriptor.h>
#include <ops/declarable/OpTraitArity.h>
#include <ops/declarable/helpers/token_sample_semantics.h>

#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <unordered_map>

namespace sd {
namespace kernelspec {

namespace {

std::vector<DataType> inputTypesOf(const SlotDescriptor& s) {
  std::vector<DataType> types;
  for (const SlotOperand& operand : s.inputs) types.push_back(operand.type);
  return types;
}

DataType outputTypeOf(const SlotDescriptor& s) {
  return s.outputs.empty() ? DataType::UNKNOWN : s.outputs.front().type;
}

std::vector<LongType> outputShapeOf(const SlotDescriptor& s) {
  return s.outputs.empty() ? std::vector<LongType>{} : s.outputs.front().shape;
}

// The registered row's MAP program for this call (kernelExprMapRowOf), read
// from the descriptor's own wiring counts and arguments.
const KernelSpec* mapRowOf(const SlotDescriptor& s) {
  bool* bArgs = new bool[s.bArgs.empty() ? 1 : s.bArgs.size()];
  for (size_t i = 0; i < s.bArgs.size(); ++i) bArgs[i] = s.bArgs[i] != 0;
  const KernelSpec* row = kernelExprMapRowOf(
      metaOpRow(s.opHash, s.legacyFamily, s.legacyOpNum), static_cast<int>(s.inputs.size()),
      static_cast<int>(s.outputs.size()), s.iArgs.data(), static_cast<int>(s.iArgs.size()), s.tArgs.data(),
      static_cast<int>(s.tArgs.size()), bArgs, static_cast<int>(s.bArgs.size()));
  delete[] bArgs;
  return row;
}

void decline(RowDispatch& d, const std::string& reason) {
  d.nativeReason = reason.empty() ? std::string("the row's describer declined the slot") : reason;
}

// The one compute-type rule every describer's binding passes through: a
// program never computes in HALF or BFLOAT16. Arithmetic over narrow float
// storage runs in FLOAT32 (floatAccumulatorOf's WIDEN_HALF_BF16), and the
// templates WIDEN on load / NARROW on store because d.compute now differs from
// the storage type. Integer, BOOL, FLOAT32 and DOUBLE compute are unchanged. A
// storage-only transport (RowDispatch::storageOnly) carries values without
// arithmetic and keeps its bound type.
void bindTypes(RowDispatch& d, DataType compute, DataType storage) {
  const DataType bound = compute == DataType::UNKNOWN || compute == DataType::INHERIT ? storage : compute;
  const DataType widened =
      isFp8StorageType(bound) ? DataType::FLOAT32 : floatAccumulatorOf(bound, FloatAccumulatorPolicy::WIDEN_HALF_BF16);
  d.compute = d.storageOnly() ? bound : widened;
  d.storage = storage;
}

// ── INPUT_SHIFTED (cross's stencil): resolved here, never by a lane. Every
// INPUT_SHIFTED(i, offset) leaf becomes INPUT(firstExtra + j), j the pair's
// position in collectInputShiftedUses; the extra input reads tensor input i
// with its last-axis coordinate shifted (RowDispatch::shiftedReads).
std::string resolveInputShifted(const ExprGraph& body, int32_t firstExtra, ExprGraph& out) {
  const auto uses = collectInputShiftedUses(body);
  std::vector<Expr> mapped;
  mapped.reserve(body.nodes().size());
  for (const ExprNode& node : body.nodes()) {
    Expr e;
    switch (node.op) {
      case ExprOp::INPUT_SHIFTED: {
        int32_t j = 0;
        while (static_cast<size_t>(j) < uses.size() &&
               (uses[static_cast<size_t>(j)].first != node.index ||
                uses[static_cast<size_t>(j)].second != static_cast<int64_t>(node.f)))
          ++j;
        e = out.input(firstExtra + j);
        break;
      }
      case ExprOp::BOUNDED_LOOP:
      case ExprOp::LOOP_RESULT:
      case ExprOp::LOOP_CARRIED:
        return "an INPUT_SHIFTED body with a bounded loop has no extra-input resolution";
      // Every other node, payload included, is the shared structural copy;
      // only INPUT_SHIFTED's extra reads are renumbered here.
      default:
        e = copyExprNode(out, body, static_cast<int32_t>(mapped.size()),
                         [&mapped](int32_t k) { return mapped.at(static_cast<size_t>(k)); }, copyLoopBodyVerbatim);
    }
    if (node.computeType != DataType::UNKNOWN || node.noContraction)
      out.setNodePolicy(e, node.computeType, node.noContraction);
    mapped.push_back(e);
  }
  if (body.outputCount() == 0) return "the INPUT_SHIFTED body has no root";
  out.setRoot(mapped.at(static_cast<size_t>(body.outputIndex(0))));
  for (int32_t k = 1; k < body.outputCount(); ++k) out.addOutput(mapped.at(static_cast<size_t>(body.outputIndex(k))));
  return out.validate();
}

// KernelSpec::lastAxisHalves reads exactly INPUT(0)/INPUT(1) (its own doc comment). describeLastAxisHalves
// keeps the real operand at ordinal 0 (matching d.slot.inputs, so bindMapStreams' tensors==d.slot.inputs.size()
// boundary still marks ordinals past it as shifted) and synthesizes the two halves at ordinals 1/2, so every
// INPUT node in the graph shifts by one. Otherwise a plain structural clone, same shape as resolveInputShifted's.
std::string shiftLastAxisHalvesInputs(const ExprGraph& body, ExprGraph& out) {
  if (body.outputCount() == 0) return "the last-axis-halves body has no root";
  out = renumberExprInputs(body, [](int32_t k) { return k + 1; });
  return out.validate();
}

// ── GATHERED_FLAT (KernelOperandAlignment): a stream position resolved to the operand's own coordinates ─────────────
//
// A GATHERED_FLAT operand is read by INPUT_GATHER leaves that each name ONE coordinate, the element's position in the
// operand's own C-order stream, so one body serves every rank. A lane addresses an INPUT_GATHER through the operand's
// real shape and strides (stridedElementOffset takes one coordinate per axis of the operand's own rank, and a compiled
// operand keeps the live array's rank, never a reshaped one's), so the body is restated here over the operand's own
// axes before any lane sees it: every such leaf becomes the leaf over the C-order coordinates of its position.
// alignKernelExprOperands has already shown that the stream native reads for the operand is its C-order stream
// (KernelSpec::operandReads: its own buffer, dense in C order, or its logical stream), so the element native reads at
// stream position p is the one at the C-order coordinates of p over the operand's axes -- the element the stream form
// names. The lane reaches it through the operand's REAL strides: at buffer offset p for an operand whose own buffer
// native reads (dense C by that proof), wherever its strides put the logical element for one native reads as its
// logical stream (a stepped, offset, permuted or F-order view).
//
// Axis a of `shape` is (position / stride_a) % extent_a, stride_a the product of the extents after it. The outermost
// axis takes no modulus, so a position past the stream stays past it (its coordinate leaves the axis, as the one-axis
// leaf's position leaves the stream) and never wraps onto another element. Every divisor and modulus is a positive
// constant: a power of two is a shift and a mask, any other divisor the INT64 truncating DIV, and a % b is
// a - (a / b) * b -- the arithmetic BlockDecodeCompositions.cpp's block offsets already use. Each node is its own
// INT64 scope, as the position it unravels must be (a body names a stream position in INT64, the width that holds
// every element index).
class Int64Index {
 public:
  explicit Int64Index(ExprGraph& graph) : graph_(graph) {}

  Expr constant(int64_t value) {
    const auto found = constants_.find(value);
    if (found != constants_.end()) return found->second;
    const Expr node = scoped(graph_.c(static_cast<double>(value)));
    constants_[value] = node;
    return node;
  }

  // position / divisor, the divisor a positive constant.
  Expr quotient(Expr position, int64_t divisor) {
    if (divisor == 1) return position;
    const int exponent = powerOfTwoExponent(divisor);
    return exponent >= 0 ? scoped(graph_.binary(ExprOp::SHR, position, constant(exponent)))
                         : scoped(graph_.binary(ExprOp::DIV, position, constant(divisor)));
  }

  // value % modulus, the modulus a positive constant above one.
  Expr remainder(Expr value, int64_t modulus) {
    if (powerOfTwoExponent(modulus) >= 0)
      return scoped(graph_.binary(ExprOp::BIT_AND, value, constant(modulus - 1)));
    const Expr whole = scoped(graph_.binary(ExprOp::MUL, quotient(value, modulus), constant(modulus)));
    return scoped(graph_.binary(ExprOp::SUB, value, whole));
  }

 private:
  Expr scoped(Expr node) {
    graph_.setNodePolicy(node, DataType::INT64, false);
    return node;
  }

  // log2(value) for a positive power of two, else -1.
  static int powerOfTwoExponent(int64_t value) {
    if (value <= 0 || (value & (value - 1)) != 0) return -1;
    int exponent = 0;
    while ((int64_t{1} << exponent) < value) ++exponent;
    return exponent;
  }

  ExprGraph& graph_;
  std::map<int64_t, Expr> constants_;
};

// `body` with every INPUT_GATHER of a `flat` operand whose rank is not one restated over that operand's own axes
// (shapes[i] is operand i's shape); every other node is the shared structural copy. Empty on success, else why a leaf
// cannot be restated (declined, never read at the stream's arity).
std::string resolveFlatGathers(const ExprGraph& body, const std::vector<std::vector<LongType>>& shapes,
                               const std::vector<bool>& flat, ExprGraph& out) {
  if (body.outputCount() == 0) return "the GATHERED_FLAT body has no root";
  Int64Index index(out);
  std::vector<Expr> mapped;
  mapped.reserve(body.nodes().size());
  for (size_t n = 0; n < body.nodes().size(); ++n) {
    const ExprNode& node = body.nodes()[n];
    // A loop body that reads an operand would still name the stream form.
    if (node.op == ExprOp::BOUNDED_LOOP && exprGraphReadsOperands(body.loopBody(static_cast<int32_t>(n)).body))
      return "a bounded loop reads an operand, which a GATHERED_FLAT resolution does not rewrite";
    const ExprGather* gather = node.op == ExprOp::INPUT_GATHER ? &body.gatherInfo(static_cast<int32_t>(n)) : nullptr;
    const bool restated = gather != nullptr && gather->inputOrdinal >= 0 &&
                          static_cast<size_t>(gather->inputOrdinal) < flat.size() &&
                          flat[static_cast<size_t>(gather->inputOrdinal)] &&
                          shapes.at(static_cast<size_t>(gather->inputOrdinal)).size() != 1;
    Expr e;
    if (restated) {
      const std::vector<LongType>& shape = shapes.at(static_cast<size_t>(gather->inputOrdinal));
      if (gather->axisValues.size() != 1)
        return "node " + std::to_string(n) + " reads input " + std::to_string(gather->inputOrdinal) +
               " through INPUT_GATHER at " + std::to_string(gather->axisValues.size()) +
               " coordinates, a GATHERED_FLAT leaf names one";
      if (shape.empty()) {
        e = out.inputGather(gather->inputOrdinal, {});
      } else {
        bool unravels = true;
        for (LongType extent : shape) unravels = unravels && extent >= 1;
        if (!unravels)
          return "input " + std::to_string(gather->inputOrdinal) + " has no axis or no element to unravel a position against";
        const size_t positionIndex = static_cast<size_t>(gather->axisValues[0]);
        const ExprNode& positionNode = body.nodes()[positionIndex];
        if (positionNode.computeType != DataType::INT64 &&
            !(positionNode.op == ExprOp::CONVERT && exprConvertTarget(positionNode) == DataType::INT64))
          return "node " + std::to_string(n) + " names its stream position in a node that is not an INT64 value";
        const Expr position = mapped.at(positionIndex);
        std::vector<Expr> coordinates(shape.size());
        LongType stride = 1;
        for (size_t axis = shape.size(); axis-- > 0;) {
          if (shape[axis] == 1) {
            coordinates[axis] = index.constant(0);
          } else {
            const Expr quotient = index.quotient(position, stride);
            coordinates[axis] = axis == 0 ? quotient : index.remainder(quotient, shape[axis]);
          }
          stride *= shape[axis];
        }
        e = out.inputGather(gather->inputOrdinal, coordinates);
      }
    } else {
      e = copyExprNode(out, body, static_cast<int32_t>(n),
                       [&mapped](int32_t k) { return mapped.at(static_cast<size_t>(k)); }, copyLoopBodyVerbatim);
    }
    if (node.computeType != DataType::UNKNOWN || node.noContraction)
      out.setNodePolicy(e, node.computeType, node.noContraction);
    mapped.push_back(e);
  }
  out.setRoot(mapped.at(static_cast<size_t>(body.outputIndex(0))));
  for (int32_t k = 1; k < body.outputCount(); ++k) out.addOutput(mapped.at(static_cast<size_t>(body.outputIndex(k))));
  return out.validate();
}

// ── INPUT_LAST_AXIS_AT: a computed last-axis read resolved to the operand's own coordinates ─────────────────────────
//
// INPUT_LAST_AXIS_AT(i, f) reads input i at the output element's own coordinate on every axis but the last and at f on
// the last (KernelExpr.h). No lane walks it: it becomes the INPUT_GATHER every lane already implements, over the
// operand's own axes -- OUTPUT_COORD(axis) for each axis before the last, f for the last -- so the lane reaches the
// operand through its real shape and strides. The output rank is the one body's only variable: OUTPUT_EXTENT stays a
// lane-bound leaf, so the resolved body is the same for every extent of that rank.

// True when `body` or a loop body under it holds an INPUT_LAST_AXIS_AT node.
bool exprGraphHasLastAxisRead(const ExprGraph& body) {
  for (size_t n = 0; n < body.nodes().size(); ++n) {
    const ExprNode& node = body.nodes()[n];
    if (node.op == ExprOp::INPUT_LAST_AXIS_AT) return true;
    if (node.op == ExprOp::BOUNDED_LOOP && exprGraphHasLastAxisRead(body.loopBody(static_cast<int32_t>(n)).body))
      return true;
  }
  return false;
}

// `body` with every INPUT_LAST_AXIS_AT restated as an INPUT_GATHER over its operand's own axes (shapes[i] is operand
// i's shape, outputShape the output's); every other node is the shared structural copy. Empty on success, else why a
// node cannot be restated: the operand's rank p must be at least 1 and at most the output's, its extents must equal
// the output's on its own leading p - 1 axes (the gather reads OUTPUT_COORD there; a lower-rank operand indexes none
// of the output axes p - 1 .. r - 2), and the last-axis coordinate must be an INT64 value. Declined at planning, never
// read at a coordinate the operand does not have.
std::string resolveLastAxisReads(const ExprGraph& body, const std::vector<std::vector<LongType>>& shapes,
                                 const std::vector<LongType>& outputShape, ExprGraph& out) {
  if (body.outputCount() == 0) return "the INPUT_LAST_AXIS_AT body has no root";
  if (outputShape.empty()) return "INPUT_LAST_AXIS_AT needs an output of rank 1 or more";
  std::vector<Expr> mapped;
  mapped.reserve(body.nodes().size());
  for (size_t n = 0; n < body.nodes().size(); ++n) {
    const ExprNode& node = body.nodes()[n];
    // A loop body that reads through the node would still name the unresolved form.
    if (node.op == ExprOp::BOUNDED_LOOP && exprGraphHasLastAxisRead(body.loopBody(static_cast<int32_t>(n)).body))
      return "a bounded loop holds an INPUT_LAST_AXIS_AT, which the central resolution does not rewrite";
    Expr e;
    if (node.op == ExprOp::INPUT_LAST_AXIS_AT) {
      if (node.index < 0 || static_cast<size_t>(node.index) >= shapes.size())
        return "node " + std::to_string(n) + " reads input " + std::to_string(node.index) +
               ", which the call does not bind";
      const std::vector<LongType>& shape = shapes[static_cast<size_t>(node.index)];
      if (shape.empty())
        return "node " + std::to_string(n) + " reads input " + std::to_string(node.index) +
               " of rank 0, which has no last axis to read at the computed coordinate";
      if (shape.size() > outputShape.size())
        return "node " + std::to_string(n) + " reads input " + std::to_string(node.index) + " of rank " +
               std::to_string(shape.size()) + " above the output's rank " + std::to_string(outputShape.size());
      for (size_t axis = 0; axis + 1 < shape.size(); ++axis)
        if (shape[axis] != outputShape[axis])
          return "node " + std::to_string(n) + " reads input " + std::to_string(node.index) + " whose extent " +
                 std::to_string(shape[axis]) + " on axis " + std::to_string(axis) + " is not the output's " +
                 std::to_string(outputShape[axis]);
      const ExprNode& coordinate = body.nodes()[static_cast<size_t>(node.a)];
      if (coordinate.computeType != DataType::INT64 &&
          !(coordinate.op == ExprOp::CONVERT && exprConvertTarget(coordinate) == DataType::INT64))
        return "node " + std::to_string(n) + " names its last-axis coordinate in a node that is not an INT64 value";
      std::vector<Expr> coordinates;
      coordinates.reserve(shape.size());
      for (size_t axis = 0; axis + 1 < shape.size(); ++axis) coordinates.push_back(out.outputCoord(static_cast<int32_t>(axis)));
      coordinates.push_back(mapped.at(static_cast<size_t>(node.a)));
      e = out.inputGather(node.index, coordinates);
    } else {
      e = copyExprNode(out, body, static_cast<int32_t>(n),
                       [&mapped](int32_t k) { return mapped.at(static_cast<size_t>(k)); }, copyLoopBodyVerbatim);
    }
    if (node.computeType != DataType::UNKNOWN || node.noContraction)
      out.setNodePolicy(e, node.computeType, node.noContraction);
    mapped.push_back(e);
  }
  out.setRoot(mapped.at(static_cast<size_t>(body.outputIndex(0))));
  for (int32_t k = 1; k < body.outputCount(); ++k) out.addOutput(mapped.at(static_cast<size_t>(body.outputIndex(k))));
  return out.validate();
}

// ── INPUT_EXTENT / ARG_PARAM: values of the call restated as runtime integral scalars ───────────────────────────────
//
// INPUT_EXTENT(i, selector) and ARG_PARAM(source, k) are values of the CALL (KernelExpr.h): an operand's extent,
// element count or rank, and an iArg or bArg. No lane walks either. Each becomes SCALAR_INTEGRAL(j), one slot per
// distinct (leaf, ordinal, selector) in order of first appearance, and the call's exact INT64 value for slot j rides
// beside the double scalars (KernelExprInvocation::integralScalars), never rounded into storage. The restated body is
// a function of the row's body alone and names slots, never values, so its interned program serves every extent and
// argument: extents are kernel-interface values outside artifact and cache identity (ruling 9d592b03,
// INC-f0fdb2a808ad).

// True when `body` or a loop body under it holds an INPUT_EXTENT or ARG_PARAM node.
bool exprGraphHasCallScalar(const ExprGraph& body) {
  for (size_t n = 0; n < body.nodes().size(); ++n) {
    const ExprNode& node = body.nodes()[n];
    if (node.op == ExprOp::INPUT_EXTENT || node.op == ExprOp::ARG_PARAM) return true;
    if (node.op == ExprOp::BOUNDED_LOOP && exprGraphHasCallScalar(body.loopBody(static_cast<int32_t>(n)).body))
      return true;
  }
  return false;
}

// The recipe of one INPUT_EXTENT / ARG_PARAM leaf: which value of the call it reads, with the row's declared native
// default for an iArg (KernelSpec::iArgDefaults; no row declares a bArg default). Its value for an execution is
// integralScalarSourceValue's (RowDispatchRuntimeState.cpp), the one function this description and every SHAPE_TABLE
// refresh read, so the value the plan describes and the value a replay binds are computed alike.
RowDispatch::IntegralScalarSource callScalarSource(const KernelSpec& row, const ExprNode& node) {
  RowDispatch::IntegralScalarSource source;
  source.op = node.op;
  source.ordinal = node.index;
  source.selector = node.op == ExprOp::INPUT_EXTENT ? exprInputExtentSelector(node)
                                                    : static_cast<int32_t>(exprArgSource(node));
  if (node.op == ExprOp::ARG_PARAM && exprArgSource(node) == ExprArgSource::IARG) {
    for (const IArgParamSpec& declared : row.iArgDefaults) {
      if (declared.iArgIndex != node.index) continue;
      source.hasDefault = true;
      source.defaultValue = static_cast<LongType>(declared.defaultValue);
      break;
    }
  }
  return source;
}

// Ruling 4551550c condition 1: an iArg leaves artifact identity only when the program reads it as a value and nothing
// else that describes the call reads it. Fail-closed, so a reader this list does not name keeps the iArg in identity:
// every ARG_PARAM iArg of `authored` (the row the MAP description started from) stays structural when the row's
// program is chosen by its iArgs (an iArg variant family on `registered` or `authored`, a resolved program other than
// the registered row, a fused chain's member codes) or a row-level reader takes the whole iArg list (an index read,
// an operand-extent rule, an AXIS_TAD / SHARED_AXES / REDUCED_AXES placement); iArg k alone stays structural when the
// row requires a value of it (requiredIArgs), names it a layout argument or an output-type code (iArgDefaults), its
// seed (randomSeedArgument) or its resize method.
void markValueOnlyIArgs(const KernelSpec* registered, const KernelSpec& authored,
                        std::vector<RowDispatch::IntegralScalarSource>& sources) {
  if (registered != nullptr && &authored != registered) return;
  if (iArgVariantsDeclared(registered) || iArgVariantsDeclared(&authored)) return;
  if (isFusedElementwiseChainRow(&authored) || kernelExprReadsByIndex(&authored) || authored.operandExtent != nullptr)
    return;
  for (const KernelOperandAlignment rule : authored.alignments)
    if (rule == KernelOperandAlignment::AXIS_TAD || rule == KernelOperandAlignment::SHARED_AXES ||
        rule == KernelOperandAlignment::REDUCED_AXES)
      return;
  for (RowDispatch::IntegralScalarSource& source : sources) {
    if (source.op != ExprOp::ARG_PARAM || static_cast<ExprArgSource>(source.selector) != ExprArgSource::IARG) continue;
    const int k = source.ordinal;
    bool structural = k == authored.randomSeedArgument || k == authored.resizeMethodIArgIndex;
    for (const auto& required : authored.requiredIArgs) structural = structural || required.first == k;
    for (const IArgParamSpec& declared : authored.iArgDefaults)
      structural = structural || (declared.iArgIndex == k && (declared.isLayoutArg || declared.typeOfCode != nullptr ||
                                                             declared.codeOfType != nullptr));
    source.valueOnly = !structural;
  }
}

// `row`'s body with every INPUT_EXTENT / ARG_PARAM restated as SCALAR_INTEGRAL(j), `sources[j]` the recipe of slot j
// and `values[j]` the call's exact value of it; every other node is the shared structural copy. Empty on success, else
// why the body cannot be restated for this call (integralScalarSourceValue's reasons, a bounded loop body that holds
// either leaf, or a SCALAR_INTEGRAL a row authored itself). Declined at planning, never read with a value the call
// does not have.
std::string resolveCallScalars(const KernelSpec& row, const SlotDescriptor& s, ExprGraph& out,
                               std::vector<RowDispatch::IntegralScalarSource>& sources,
                               std::vector<LongType>& values) {
  const ExprGraph& body = row.body;
  if (body.outputCount() == 0) return "the INPUT_EXTENT / ARG_PARAM body has no root";
  std::vector<Expr> mapped;
  mapped.reserve(body.nodes().size());
  for (size_t n = 0; n < body.nodes().size(); ++n) {
    const ExprNode& node = body.nodes()[n];
    // A loop body that reads the call through either leaf would still name the unresolved form.
    if (node.op == ExprOp::BOUNDED_LOOP && exprGraphHasCallScalar(body.loopBody(static_cast<int32_t>(n)).body))
      return "a bounded loop holds an INPUT_EXTENT or ARG_PARAM, which the central restatement does not rewrite";
    if (node.op == ExprOp::SCALAR_INTEGRAL)
      return "node " + std::to_string(n) + " is a SCALAR_INTEGRAL, which only this restatement authors";
    Expr e;
    if (node.op == ExprOp::INPUT_EXTENT || node.op == ExprOp::ARG_PARAM) {
      const RowDispatch::IntegralScalarSource source = callScalarSource(row, node);
      LongType value = 0;
      const std::string why = integralScalarSourceValue(source, s, s.iArgs, value);
      if (!why.empty()) return "node " + std::to_string(n) + " (" + exprOpName(node.op) + ") " + why;
      size_t slot = 0;
      while (slot < sources.size() && !(sources[slot].op == source.op && sources[slot].ordinal == source.ordinal &&
                                        sources[slot].selector == source.selector))
        ++slot;
      if (slot == sources.size()) {
        sources.push_back(source);
        values.push_back(value);
      }
      e = out.scalarIntegral(static_cast<int32_t>(slot));
    } else {
      e = copyExprNode(out, body, static_cast<int32_t>(n),
                       [&mapped](int32_t k) { return mapped.at(static_cast<size_t>(k)); }, copyLoopBodyVerbatim);
    }
    if (node.computeType != DataType::UNKNOWN || node.noContraction)
      out.setNodePolicy(e, node.computeType, node.noContraction);
    mapped.push_back(e);
  }
  out.setRoot(mapped.at(static_cast<size_t>(body.outputIndex(0))));
  for (int32_t k = 1; k < body.outputCount(); ++k) out.addOutput(mapped.at(static_cast<size_t>(body.outputIndex(k))));
  return out.validate();
}

// `src` with every STORAGE_ROUND replaced by its operand (loop bodies alike).
ExprGraph withoutStorageRounds(const ExprGraph& src) {
  ExprGraph out;
  const auto& nodes = src.nodes();
  std::vector<Expr> mapped(nodes.size());
  const auto operand = [&mapped](int32_t k) { return mapped[static_cast<size_t>(k)]; };
  const auto loopBody = [](const ExprGraph& body) { return withoutStorageRounds(body); };
  for (size_t i = 0; i < nodes.size(); ++i) {
    const ExprNode& node = nodes[i];
    if (node.op == ExprOp::STORAGE_ROUND) {
      mapped[i] = mapped[static_cast<size_t>(node.a)];
      continue;
    }
    mapped[i] = copyExprNode(out, src, static_cast<int32_t>(i), operand, loopBody);
    out.setNodePolicy(mapped[i], node.computeType, node.noContraction);
  }
  if (src.outputCount() == 0) return out;
  out.setRoot(mapped[static_cast<size_t>(src.rootIndex())]);
  for (int32_t k = 1; k < src.outputCount(); ++k) out.addOutput(mapped[static_cast<size_t>(src.outputIndex(k))]);
  return out;
}

bool exprGraphHasStorageRound(const ExprGraph& graph) {
  const auto& nodes = graph.nodes();
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (nodes[i].op == ExprOp::STORAGE_ROUND) return true;
    if (nodes[i].op == ExprOp::BOUNDED_LOOP &&
        exprGraphHasStorageRound(graph.loopBody(static_cast<int32_t>(i)).body))
      return true;
  }
  return false;
}

// The device numeric resolution step (ADR 0178 Phase 2; ADR 0177): the body
// rewrites a MAP program needs on the device it is being admitted on, resolved
// in this order by describeMap and never by a lane. Each entry reads the
// invocation as the previous entry's re-plan left it. Its spell-key suffix
// names the types it keyed on; the gate reads only device facts, never a device
// identity, so a device that fails a gate never reaches the intern and every
// device that passes it shares one program.
struct DeviceNumericRewrite {
  bool (*gate)(const DeviceProfile& device, const KernelExprInvocation& invocation);
  ExprGraph (*rewrite)(const ExprGraph& body, const KernelExprInvocation& invocation, const DeviceProfile& device);
  std::string (*spellSuffix)(const KernelExprInvocation& invocation);
};

// Determinate underflow on a flushing device (KernelExprMath.h's
// widenDeterminateUnderflowGraph, ADR 0177). Native keeps the subnormal
// sigmoid / clamped exponential; a device that flushes FLOAT32 arithmetic but
// has DOUBLE and exact FLOAT32 <-> DOUBLE conversions evaluates those nodes
// and their consumers in DOUBLE, rounded per node as native rounds them.
// "Has DOUBLE" is hasOrLegalizes(FP64): hardware binary64, or the engine's
// FP64_SOFT_EXACT legalization whose soft binary64 is exact (a Vulkan device
// without shaderFloat64 computes the widened nodes exactly by
// VulkanSoftFloat64Pass) -- the raw fp64 fact alone would say no to exactly
// the devices whose lane legalizes the width.
bool determinateUnderflowGate(const DeviceProfile& device, const KernelExprInvocation& invocation) {
  return device.hasOrLegalizes(DeviceCapability::FP64) &&
         !device.floatEnvironment.arithmeticPreservesSubnormals &&
         device.floatEnvironment.conversionsPreserveSubnormals &&
         (invocation.compute == DataType::FLOAT32 || invocation.compute == DataType::DOUBLE);
}

ExprGraph determinateUnderflowRewrite(const ExprGraph& body, const KernelExprInvocation& invocation,
                                      const DeviceProfile&) {
  return widenDeterminateUnderflowGraph(body, invocation.compute, invocation.valueStorage);
}

std::string determinateUnderflowSuffix(const KernelExprInvocation& invocation) {
  return "determinateUnderflow:" + std::to_string(static_cast<int>(invocation.compute));
}

constexpr DeviceNumericRewrite kDeviceNumericRewrites[] = {
    {determinateUnderflowGate, determinateUnderflowRewrite, determinateUnderflowSuffix},
};

// The intern key of `row`'s restatement `what` (internProgramSpec), which is also the restated program's identity
// name: `row`'s own identity name (programIdentityName, EmissionIdentity.h), never its address, then the restatement.
// Unique because every parent name is (registerProgramIdentity) and a parent and a suffix determine the restatement.
std::string spellKey(const KernelSpec* row, const std::string& what) {
  return programIdentityName(row) + '|' + what;
}

// ── slice gradients: the window scatter (KernelSpec::sliceWindowScatter) ─────────────────────────────────────────────
//
// slice_bp and strided_slice_bp zero an x-shaped output and place dL/dz into the window the forward selected
// (slice.cpp slice_bp, strided_slice.cpp strided_slice_bp). This restates them as a MAP over the output, i.e. x's index
// space.
// - Axis a of the window starts at begin_a, steps by stride_a (signed, never 0) and holds count_a elements.
// - An output coordinate c_a lies in the window exactly when q_a = (c_a - begin_a) / stride_a is exact and
//   0 <= q_a < count_a. Exact means q_a * stride_a == c_a - begin_a; that test, and q_a itself whenever it passes, are
//   the same under truncating and flooring division.
// - A hit reads dL/dz at window position q. Each dL/dz axis walks the x axis the call's axis map names; a new unit axis
//   reads at 0, and a one-element dL/dz is read at element 0. A miss is the zero the native op wrote first.
// - begin, stride and count are ARG_PARAM(SLICE_WINDOW_*) leaves. resolveCallScalars restates them as SCALAR_INTEGRAL
//   slots, and every execution recomputes their values from its own iArgs through the native resolution
//   (resolveSliceWindowCall, RowDispatchRuntimeState.cpp).
// - So the program holds no control value. Its identity is the rank, the axis map (or the broadcast form), the control
//   form and the empty flag (ADR-0194 section 6g). A call whose dL/dz has no element reads nothing: its program is
//   the zero.
static std::string restateSliceWindow(const KernelSpec& row, const SlotDescriptor& s, KernelSpec& resolved,
                                      std::string& identity) {
  if (s.outputs.size() != 1 || s.inputs.empty() || s.outputs[0].shape != s.inputs[0].shape)
    return "the gradient is one output shaped like x (input 0)";
  const bool masked = row.layoutSliceArgs == LayoutSliceArgs::MASKED_BEGIN_END_STRIDE;
  const int dataIdx = (!masked && s.inputs.size() == 4) ? 3 : 1;
  const size_t rank = s.inputs[0].shape.size();
  const bool deviceSliceCtrl =
      !masked && s.inputs.size() == 4 && (!s.inputs[1].valuesKnown || !s.inputs[2].valuesKnown);
  SliceWindowCall call;
  bool deviceCtrlBroadcast = false;
  bool deviceCtrlEmpty = false;
  ExprGraph g;
  const auto index = [&g](Expr node) {
    g.setNodePolicy(node, DataType::INT64, false);
    return node;
  };
  Expr root;
  if (deviceSliceCtrl) {
    const SlotOperand& beginOp = s.inputs[1];
    const SlotOperand& sizeOp = s.inputs[2];
    const SlotOperand& dataOp = s.inputs[3];
    if (!DataTypeUtils::isZ(beginOp.type) || !DataTypeUtils::isZ(sizeOp.type))
      return row.name + ": runtime begin/size controls must have integer dtype";
    auto validCtrlShape = [rank](const SlotOperand& ctrl) {
      if (rank == 0) return ctrl.empty() || (ctrl.shape.size() == 1 && ctrl.shape[0] == 0);
      return (ctrl.shape.size() == 1 && ctrl.shape[0] == static_cast<LongType>(rank)) ||
             (ctrl.shape.empty() && rank == 1);
    };
    if (!validCtrlShape(beginOp) || !validCtrlShape(sizeOp))
      return row.name + ": runtime begin/size controls must have length " + std::to_string(rank);
    LongType dataElements = 1;
    for (const LongType extent : dataOp.shape) dataElements *= extent;
    if (dataElements == 0) {
      deviceCtrlEmpty = true;
      root = g.c(0.0);
    } else {
      deviceCtrlBroadcast = dataOp.shape.empty() && dataElements == 1;
      if (!deviceCtrlBroadcast && dataOp.shape.size() != rank)
        return row.name + ": runtime dL/dz rank does not match x rank";
      const Expr zero = index(g.c(0.0));
      const Expr negOne = index(g.c(-1.0));
      std::vector<Expr> position(rank);
      Expr hit;
      for (size_t a = 0; a < rank; ++a) {
        const int32_t axis = static_cast<int32_t>(a);
        const Expr coordinate = index(g.outputCoord(axis));
        const Expr axisLit = index(g.c(static_cast<double>(a)));
        const Expr beginVal = beginOp.shape.empty() ? index(g.input(1)) : index(g.inputGather(1, {axisLit}));
        const Expr sizeVal = sizeOp.shape.empty() ? index(g.input(2)) : index(g.inputGather(2, {axisLit}));
        const Expr xExtent = index(g.inputExtent(0, axis));
        const Expr count = index(
            select(g.binary(ExprOp::CMP_EQ, sizeVal, negOne), index(g.binary(ExprOp::SUB, xExtent, beginVal)), sizeVal));
        const Expr offset = index(g.binary(ExprOp::SUB, coordinate, beginVal));
        Expr axisHit = g.binary(ExprOp::AND, g.binary(ExprOp::CMP_GE, offset, zero),
                                g.binary(ExprOp::CMP_LT, offset, count));
        if (!deviceCtrlBroadcast) {
          axisHit = g.binary(ExprOp::AND, axisHit,
                             g.binary(ExprOp::CMP_LT, offset, index(g.inputExtent(3, axis))));
        }
        hit = a == 0 ? axisHit : g.binary(ExprOp::AND, hit, axisHit);
        position[a] = offset;
      }
      Expr value;
      if (deviceCtrlBroadcast) {
        value = g.input(3);
      } else {
        std::vector<Expr> coordinates;
        coordinates.reserve(rank);
        for (size_t a = 0; a < rank; ++a) coordinates.push_back(index(select(hit, position[a], zero)));
        value = g.inputGather(3, coordinates);
      }
      root = rank == 0 ? value : select(hit, value, g.c(0.0));
    }
  } else {
    const std::string why = resolveSliceWindowCall(row, s, s.iArgs, call);
    if (!why.empty()) return why;
    if (call.empty) {
      root = g.c(0.0);
    } else {
      const Expr zero = index(g.c(0.0));
      std::vector<Expr> position(rank);
      Expr hit;
      for (size_t a = 0; a < rank; ++a) {
        const int32_t axis = static_cast<int32_t>(a);
        const Expr coordinate = index(g.outputCoord(axis));
        const Expr begin = index(g.argParam(ExprArgSource::SLICE_WINDOW_BEGIN, axis));
        const Expr stride = index(g.argParam(ExprArgSource::SLICE_WINDOW_STRIDE, axis));
        const Expr count = index(g.argParam(ExprArgSource::SLICE_WINDOW_COUNT, axis));
        const Expr offset = index(g.binary(ExprOp::SUB, coordinate, begin));
        const Expr q = index(g.binary(ExprOp::DIV, offset, stride));
        const Expr exact = g.binary(ExprOp::CMP_EQ, index(g.binary(ExprOp::MUL, q, stride)), offset);
        const Expr inside =
            g.binary(ExprOp::AND, g.binary(ExprOp::CMP_GE, q, zero), g.binary(ExprOp::CMP_LT, q, count));
        const Expr axisHit = g.binary(ExprOp::AND, exact, inside);
        hit = a == 0 ? axisHit : g.binary(ExprOp::AND, hit, axisHit);
        position[a] = q;
      }
      Expr value;
      if (call.broadcast) {
        value = g.input(dataIdx);
      } else {
        // A miss reads position 0 of every axis, which a non-empty dL/dz holds; the select below discards it.
        std::vector<Expr> coordinates;
        for (const int xAxis : call.dataAxisOf)
          coordinates.push_back(xAxis < 0 ? zero : index(select(hit, position[static_cast<size_t>(xAxis)], zero)));
        value = g.inputGather(dataIdx, coordinates);
      }
      root = rank == 0 ? value : select(hit, value, g.c(0.0));
    }
  }
  g.setRoot(root);
  const std::string invalid = g.validate();
  if (!invalid.empty()) return "the window program is malformed: " + invalid;
  // One float-output signature (x of any type, dL/dz of any type, rounded once into the floating output) and one
  // integral one (integer or boolean x and dL/dz, whose output is their join: operand_gradient_type.h). The output
  // type is the slot's own (the op's shape function), never x's: widen only.
  KernelTypeSignature floating;
  floating.inputs.assign(s.inputs.size(), KDT_COMMON_TYPES);
  floating.sameInputTypes = false;
  floating.output = KDT_FLOAT_TYPES;
  floating.outputRule = KernelOutputRule::ANY_IN_MASK;
  floating.bodyDescribes = true;
  KernelTypeSignature integral;
  integral.inputs.assign(s.inputs.size(), KDT_COMMON_TYPES);
  integral.inputs[0] = KDT_INTEGER_TYPES | KDT_BOOL;
  integral.inputs[static_cast<size_t>(dataIdx)] = KDT_INTEGER_TYPES | KDT_BOOL;
  integral.sameInputTypes = false;
  integral.output = KDT_INTEGER_TYPES | KDT_BOOL;
  integral.outputRule = KernelOutputRule::ANY_IN_MASK;
  integral.compute = KernelComputeType::INTEGRAL;
  integral.bodyDescribes = true;
  resolved.signatures = {floating, integral};
  resolved.numInputs = static_cast<int>(s.inputs.size());
  resolved.body = std::move(g);
  resolved.hasBody = true;
  resolved.category = KernelCategory::SHAPE_MAPPED_ELEMENTWISE;
  resolved.layoutExpansion = LayoutExpansion::NONE;
  resolved.sliceWindowScatter = false;
  // x is never read (its shape is the index space); dL/dz is read through the gather, or as its one element;
  // tensor window control inputs are unread unless deviceSliceCtrl gathers them on device.
  resolved.alignments.assign(s.inputs.size(), KernelOperandAlignment::GATHERED);
  resolved.alignments[0] = KernelOperandAlignment::SAME_SHAPE;
  if (deviceSliceCtrl) {
    resolved.alignments[1] =
        s.inputs[1].shape.empty() ? KernelOperandAlignment::FIRST_ELEMENT : KernelOperandAlignment::GATHERED;
    resolved.alignments[2] =
        s.inputs[2].shape.empty() ? KernelOperandAlignment::FIRST_ELEMENT : KernelOperandAlignment::GATHERED;
    resolved.alignments[3] =
        deviceCtrlBroadcast ? KernelOperandAlignment::FIRST_ELEMENT : KernelOperandAlignment::GATHERED;
  } else {
    resolved.alignments[static_cast<size_t>(dataIdx)] =
        call.broadcast ? KernelOperandAlignment::FIRST_ELEMENT : KernelOperandAlignment::GATHERED;
  }
  resolved.operandReads.clear();
  std::ostringstream what;
  what << "sliceWindow:r" << rank << ":n" << s.inputs.size() << ":d" << dataIdx << ":m";
  if (deviceSliceCtrl) {
    what << "dev:b" << s.inputs[1].shape.size() << ":s" << s.inputs[2].shape.size();
    if (deviceCtrlBroadcast) what << ":b";
    if (deviceCtrlEmpty) what << ":empty";
  } else {
    if (call.broadcast) {
      what << 'b';
    } else {
      for (size_t j = 0; j < call.dataAxisOf.size(); ++j) what << (j ? "," : "") << call.dataAxisOf[j];
    }
    what << ':' << (row.layoutSliceArgs == LayoutSliceArgs::MASKED_BEGIN_END_STRIDE ? "maskedBeginEndStride" : "beginSize");
    if (call.empty) what << ":empty";
  }
  identity = what.str();
  return "";
}

// `operand` read as the signed integer of its storage width: viewAsStorageInteger
// for a float or BOOL, and an unsigned integer viewed as its signed twin (its
// live dtype kept in liveType), so both sides of a same-width forward carry one
// type. false, unchanged, when no signed integer has that width.
static bool viewAsSignedStorageInteger(SlotOperand& operand) {
  SlotOperand viewed = operand;
  if (!viewAsStorageInteger(viewed)) return false;
  const DataType signedView = integerDataType(elementTypeInfo(viewed.type).storageBits, /*isSigned=*/true);
  if (signedView == DataType::UNKNOWN) return false;
  if (viewed.type != signedView) {
    viewed.liveType = operandLiveType(viewed);
    viewed.type = signedView;
  }
  operand = viewed;
  return true;
}

// ── per-family describers ──────────────────────────────────────────────────

void describeMap(RowDispatch& d, const KernelSpec* row) {
  const SlotDescriptor& s = d.slot;
  const KernelSpec* spec = mapRowOf(s);
  if (spec == nullptr) spec = row;
  // The row the description starts from, before any restatement interns a program of its own (markValueOnlyIArgs).
  const KernelSpec* const authored = spec;
  std::vector<DataType> types = inputTypesOf(s);
  std::vector<std::vector<LongType>> shapes;
  std::vector<std::vector<LongType>> strides;
  std::vector<char> orders;
  for (const SlotOperand& operand : s.inputs) {
    shapes.push_back(operand.shape);
    strides.push_back(operand.strides);
    orders.push_back(operand.order);
  }
  std::vector<DataType> outputTypes;
  std::vector<std::vector<LongType>> outputShapes;
  for (const SlotOperand& operand : s.outputs) {
    outputTypes.push_back(operand.type);
    outputShapes.push_back(operand.shape);
  }
  std::vector<double> tArgs = s.tArgs;
  if (isFusedElementwiseChainRow(spec)) {
    if (s.inputs.empty()) return decline(d, "fused-chain input 0 is required");
    if (s.iArgs.empty() || s.iArgs.size() > static_cast<size_t>(graph::MAX_FUSED_CHAIN))
      return decline(d, "fused-chain member count exceeds its native ABI");
    bool constantSecondary[graph::MAX_FUSED_CHAIN] = {};
    for (size_t m = 0; m < s.iArgs.size(); ++m)
      constantSecondary[m] = s.fusedChain.fusedChainSecondaryPolicy[m] == graph::FUSED_SECONDARY_CONSTANT;
    const FusedElementwiseChainProgram composed = describeFusedElementwiseChain(
        spec, s.iArgs.data(), static_cast<int>(s.iArgs.size()), s.tArgs.data(), static_cast<int>(s.tArgs.size()),
        static_cast<int>(s.inputs.size()), types[0], constantSecondary, s.fusedChain.fusedChainSecondaryConstant);
    if (!composed.supported()) return decline(d, composed.reason);
    std::ostringstream what;
    what << "fused:" << static_cast<int>(types[0]) << ':' << s.inputs.size();
    for (LongType code : s.iArgs) what << ',' << code;
    for (double v : s.tArgs) what << ';' << v;
    for (size_t m = 0; m < s.iArgs.size(); ++m)
      what << '/' << constantSecondary[m] << '=' << s.fusedChain.fusedChainSecondaryConstant[m];
    spec = internProgramSpec(spellKey(spec, what.str()), composed.spec);
    tArgs = composed.scalars;
  }
  // A slice gradient's window program (restateSliceWindow), built per call rank and axis map before the call-scalar
  // restatement below turns its window leaves into SCALAR_INTEGRAL slots.
  if (spec->sliceWindowScatter) {
    KernelSpec resolved = *spec;
    std::string identity;
    const std::string why = restateSliceWindow(*spec, s, resolved, identity);
    if (!why.empty()) return decline(d, spec->name + ": " + why);
    spec = internProgramSpec(spellKey(spec, identity), resolved);
  }
  if ((spec->name == "scalar/LogX" || spec->name == "pairwise/LogX") &&
      types.size() >= 2 && types[0] == types[1] &&
      (types[0] == DataType::BOOL || DataTypeUtils::isZ(types[0]))) {
    KernelSpec resolved = *spec;
    resolved.body = ExprGraph();
    ExprGraph& g = resolved.body;
    if (types[0] == DataType::BOOL) {
      g.setRoot(g.c(0.0));
    } else {
      auto safeIntLog = [&](Expr v) {
        const Expr isZero = eq(v, g.c(0.0));
        const Expr safeV = select(isZero, g.c(1.0), v);
        return select(isZero, g.c(-11.0), g.unary(ExprOp::LOG, safeV));
      };
      const Expr la = safeIntLog(g.input(0));
      const Expr lb = safeIntLog(g.input(1));
      g.setRoot(select(eq(lb, g.c(0.0)), g.c(0.0), la / lb));
    }
    resolved.hasBody = true;
    spec = internProgramSpec(spellKey(spec, types[0] == DataType::BOOL ? "logx:bool" : "logx:int"), resolved);
  }
  if ((spec->name == "scalar/Xlogy" || spec->name == "pairwise/Xlogy" ||
       spec->name == "scalar/Xlog1py" || spec->name == "pairwise/Xlog1py") &&
      types.size() >= 2 && types[0] == types[1] && DataTypeUtils::isZ(types[0])) {
    const bool is1p = (spec->name == "scalar/Xlog1py" || spec->name == "pairwise/Xlog1py");
    KernelSpec resolved = *spec;
    resolved.body = ExprGraph();
    ExprGraph& g = resolved.body;
    const Expr yArg = is1p ? (g.input(1) + g.c(1.0)) : g.input(1);
    const Expr isZero = eq(yArg, g.c(0.0));
    const Expr safeY = select(isZero, g.c(1.0), yArg);
    const Expr logY = select(isZero, g.c(-11.0), g.unary(ExprOp::LOG, safeY));
    g.setRoot(select(eq(g.input(0), g.c(0.0)), g.c(0.0), g.input(0) * logY));
    resolved.hasBody = true;
    spec = internProgramSpec(spellKey(spec, is1p ? "xlog1py:int" : "xlogy:int"), resolved);
  }
  if ((spec->name == "pairwise_bool/Epsilon" || spec->name == "broadcast_bool/Epsilon" ||
       spec->name == "scalar_bool/Epsilon") &&
      types.size() >= 2 && DataTypeUtils::isZ(types[0]) && (tArgs.empty() || tArgs[0] < 1.0)) {
    KernelSpec resolved = *spec;
    resolved.scalars.clear();
    resolved.body = ExprGraph();
    ExprGraph& g = resolved.body;
    g.setRoot(eq(g.input(0), g.input(1)));
    resolved.hasBody = true;
    for (KernelTypeSignature& sig : resolved.signatures) {
      if (sig.compute == KernelComputeType::INTEGRAL) sig.bodyDescribes = true;
    }
    tArgs.clear();
    spec = internProgramSpec(spellKey(spec, "eps:int_eq"), resolved);
  }
  if (spec->name == "apply_sgd" && s.inputs.size() == 2 && s.outputs.size() == 1 && tArgs.size() == 1) {
    KernelSpec resolved = *spec;
    resolved.numInputs = 2;
    resolved.alignments = {KernelOperandAlignment::SAME_SHAPE, KernelOperandAlignment::SAME_SHAPE};
    resolved.scalars = {ScalarParamSpec{"lr", 0, 0.0, false}};
    for (KernelTypeSignature& sig : resolved.signatures) {
      if (sig.inputs.size() >= 2) sig.inputs.resize(2);
    }
    resolved.body = ExprGraph();
    ExprGraph& g = resolved.body;
    g.setRoot(g.input(0) - g.scalarParam(0) * g.input(1));
    resolved.hasBody = true;
    spec = internProgramSpec(spellKey(spec, "apply_sgd:targ"), resolved);
  }
  if ((spec->name == "mergeadd_bp" || spec->name == "mergeavg_bp" || spec->name == "mergemax_bp") &&
      s.inputs.size() > 3 && s.inputs.size() == s.outputs.size() + 1) {
    const int n = static_cast<int>(s.outputs.size());
    KernelSpec resolved = *spec;
    resolved.numInputs = n + 1;
    resolved.indexSpaceInput = n;
    for (KernelTypeSignature& sig : resolved.signatures) {
      if (!sig.inputs.empty()) sig.inputs.assign(static_cast<size_t>(n + 1), sig.inputs[0]);
    }
    resolved.body = ExprGraph();
    ExprGraph& g = resolved.body;
    std::vector<Expr> roots;
    roots.reserve(static_cast<size_t>(n));
    if (spec->name == "mergeadd_bp") {
      for (int i = 0; i < n; ++i) roots.push_back(g.input(n));
    } else if (spec->name == "mergeavg_bp") {
      const Expr share = g.input(n) / g.c(static_cast<double>(n));
      for (int i = 0; i < n; ++i) roots.push_back(share);
    } else {
      const Expr grad = g.input(n);
      Expr curMax = g.input(0);
      std::vector<Expr> win(static_cast<size_t>(n));
      win[0] = eq(g.c(0.0), g.c(0.0));
      for (int i = 1; i < n; ++i) {
        const Expr xi = g.input(i);
        const Expr wins = logicalAnd(logicalNot(ne(curMax, curMax)), logicalOr(ne(xi, xi), xi > curMax));
        const Expr notWins = logicalNot(wins);
        curMax = select(wins, xi, curMax);
        for (int j = 0; j < i; ++j) win[static_cast<size_t>(j)] = logicalAnd(win[static_cast<size_t>(j)], notWins);
        win[static_cast<size_t>(i)] = wins;
      }
      for (int i = 0; i < n; ++i) roots.push_back(select(win[static_cast<size_t>(i)], grad, g.c(0.0)));
    }
    g.setRoot(roots[0]);
    for (size_t k = 1; k < roots.size(); ++k) g.addOutput(roots[k]);
    resolved.hasBody = true;
    resolved.outputs.clear();
    for (int i = 0; i < n; ++i) resolved.outputs.push_back(KernelOutputSpec{i, false});
    spec = internProgramSpec(spellKey(spec, "merge:" + std::to_string(n)), resolved);
  }
  if (spec->usesOffsetRead) {
    const auto uses = collectInputShiftedUses(spec->body);
    const int32_t first = static_cast<int32_t>(spec->numInputs);
    if (kernelExprTArgInputCount(spec, static_cast<int>(s.inputs.size()), static_cast<int>(tArgs.size())) > 0)
      return decline(d, spec->name + ": an INPUT_SHIFTED body that binds tArg inputs has no extra-input order");
    KernelSpec resolved = *spec;
    ExprGraph body;
    const std::string why = resolveInputShifted(spec->body, first, body);
    if (!why.empty()) return decline(d, spec->name + ": " + why);
    resolved.body = std::move(body);
    resolved.usesOffsetRead = false;
    resolved.numInputs = first + static_cast<int>(uses.size());
    for (const auto& use : uses) {
      if (use.first < 0 || static_cast<size_t>(use.first) >= s.inputs.size())
        return decline(d, spec->name + ": INPUT_SHIFTED reads input " + std::to_string(use.first) +
                              ", which the slot does not bind");
      if (!resolved.alignments.empty())
        resolved.alignments.push_back(resolved.alignments.at(static_cast<size_t>(use.first)));
      for (KernelTypeSignature& signature : resolved.signatures)
        if (!signature.inputs.empty())
          signature.inputs.push_back(signature.inputs.at(static_cast<size_t>(use.first)));
      types.push_back(types.at(static_cast<size_t>(use.first)));
      shapes.push_back(shapes.at(static_cast<size_t>(use.first)));
      strides.push_back(strides.at(static_cast<size_t>(use.first)));
      orders.push_back(orders.at(static_cast<size_t>(use.first)));
      d.shiftedReads.emplace_back(use.first, static_cast<LongType>(use.second));
    }
    std::ostringstream what;
    what << "shifted:" << first;
    spec = internProgramSpec(spellKey(spec, what.str()), resolved);
  }
  // INPUT_LAST_AXIS_AT (a computed last-axis read) is restated as the INPUT_GATHER over its operand's own axes before
  // anything plans or walks the body: no lane maps it (resolveLastAxisReads). An operand of rank 0 or above the
  // output's, or one whose leading extents differ from the output's, is declined here.
  if (exprGraphHasLastAxisRead(spec->body)) {
    if (outputShapes.empty()) return decline(d, spec->name + ": an INPUT_LAST_AXIS_AT body has no output to read against");
    KernelSpec resolved = *spec;
    ExprGraph body;
    const std::string why = resolveLastAxisReads(spec->body, shapes, outputShapes.front(), body);
    if (!why.empty()) return decline(d, spec->name + ": " + why);
    resolved.body = std::move(body);
    std::ostringstream what;
    what << "lastAxisRead:" << outputShapes.front().size();
    // An operand of lower rank than the output restates to a gather over fewer output coordinates, so its rank is part
    // of the program: each such operand appends its ordinal and rank once. An operand of the output's own rank appends
    // nothing, so a same-rank row (crelu, crelu_bp) keeps exactly the identity it had before lower ranks were read.
    std::vector<bool> rankNamed(shapes.size(), false);
    for (const ExprNode& node : spec->body.nodes()) {
      if (node.op != ExprOp::INPUT_LAST_AXIS_AT || node.index < 0 || static_cast<size_t>(node.index) >= shapes.size())
        continue;
      const size_t operand = static_cast<size_t>(node.index);
      if (rankNamed[operand] || shapes[operand].size() >= outputShapes.front().size()) continue;
      rankNamed[operand] = true;
      what << ":in" << operand << 'r' << shapes[operand].size();
    }
    spec = internProgramSpec(spellKey(spec, what.str()), resolved);
  }
  // INPUT_EXTENT / ARG_PARAM (values of the call) are restated as SCALAR_INTEGRAL slots before anything plans or walks
  // the body (resolveCallScalars); the call's exact INT64 values ride beside the program, never inside its identity,
  // so the interned program is keyed by the body alone. A call that cannot supply a value is declined here.
  std::vector<LongType> integralScalars;
  std::vector<RowDispatch::IntegralScalarSource> integralScalarSources;
  if (exprGraphHasCallScalar(spec->body)) {
    KernelSpec resolved = *spec;
    ExprGraph body;
    const std::string why = resolveCallScalars(*spec, s, body, integralScalarSources, integralScalars);
    if (!why.empty()) return decline(d, spec->name + ": " + why);
    markValueOnlyIArgs(row, *authored, integralScalarSources);
    resolved.body = std::move(body);
    spec = internProgramSpec(spellKey(spec, "callScalars"), resolved);
  }
  // Reduction gradient MAPs (reduce_sum_bp, reduce_mean_bp, ...) accept an optional
  // trailing CONTROL axes tensor (input 2) overriding iArgs, matching reduce_sum.cpp:222
  // (helpers::adjustAxis truncates numeric axes toward zero and validates [-rank, rank)).
  std::vector<LongType> effectiveIArgs = s.iArgs;
  if (isGradientMap(*spec) && static_cast<int>(types.size()) == spec->numInputs + 1) {
    bool hasReducedAxes = false;
    for (KernelOperandAlignment alignment : spec->alignments) {
      if (alignment == KernelOperandAlignment::REDUCED_AXES) {
        hasReducedAxes = true;
        break;
      }
    }
    if (hasReducedAxes) {
      const SlotOperand& axesOp = s.inputs.at(static_cast<size_t>(spec->numInputs));
      if (!axesOp.holdsValues())
        return decline(d, spec->name + ": the axes input is not a constant or keyed shape control");
      effectiveIArgs.clear();
      if (!axesOp.empty()) {
        const LongType rank = !shapes.empty() ? static_cast<LongType>(shapes[0].size()) : 0;
        std::vector<bool> seen(static_cast<size_t>(std::max<LongType>(rank, 0)), false);
        for (double v : axesOp.values) {
          if (!std::isfinite(v)) return decline(d, spec->name + ": non-finite reduced axis");
          const double truncV = std::trunc(v);
          if (truncV < static_cast<double>(-rank) || truncV >= static_cast<double>(rank))
            return decline(d, spec->name + ": reduced axis " + std::to_string(static_cast<long long>(truncV)) +
                                  " is outside rank " + std::to_string(rank));
          const LongType ax = static_cast<LongType>(truncV);
          const LongType norm = ax < 0 ? ax + rank : ax;
          if (!seen[static_cast<size_t>(norm)]) {
            seen[static_cast<size_t>(norm)] = true;
            effectiveIArgs.push_back(norm);
          }
        }
      }
      types.pop_back();
      shapes.pop_back();
      strides.pop_back();
      orders.pop_back();
    }
  }
  // Legacy pairwise/pairwise_bool ops pair elements in logical C-order whenever every operand has the output's
  // element count, even if shapes differ (e.g. [10] vs [1, 10] in Nd4jTestsC#testEps2).
  if ((spec->legacyFamily == graph::LEGACY_PAIRWISE_BOOL || spec->legacyFamily == graph::LEGACY_PAIRWISE_TRANSFORM) &&
      s.outputs.size() == 1 && !s.inputs.empty()) {
    const LongType outLen = s.outputs[0].elements();
    auto isSameShapeRule = [](KernelOperandAlignment a) {
      return a == KernelOperandAlignment::SAME_SHAPE || a == KernelOperandAlignment::SCALAR_OR_SAME_SHAPE;
    };
    bool needsLenAlign = false;
    for (size_t i = 0; i < shapes.size(); ++i) {
      const KernelOperandAlignment cur =
          i < spec->alignments.size() ? spec->alignments[i] : KernelOperandAlignment::SAME_SHAPE;
      if (isSameShapeRule(cur) && shapes[i] != outputShapes[0] && s.inputs[i].elements() == outLen) {
        needsLenAlign = true;
        break;
      }
    }
    if (needsLenAlign) {
      KernelSpec resolved = *spec;
      if (resolved.alignments.size() < shapes.size())
        resolved.alignments.resize(shapes.size(), KernelOperandAlignment::SAME_SHAPE);
      for (size_t i = 0; i < shapes.size(); ++i) {
        if (isSameShapeRule(resolved.alignments[i]) && shapes[i] != outputShapes[0] &&
            s.inputs[i].elements() == outLen) {
          resolved.alignments[i] = KernelOperandAlignment::SCALAR_OR_LENGTH;
        }
      }
      spec = internProgramSpec(spellKey(spec, "legacyLenAlign"), resolved);
    }
  }
  bool* bArgs = new bool[s.bArgs.empty() ? 1 : s.bArgs.size()];
  for (size_t i = 0; i < s.bArgs.size(); ++i) bArgs[i] = s.bArgs[i] != 0;
  const std::optional<LongType> shapeAxis = indexReadShapeAxis(s);
  // The mode native's FP8 legalization takes for the slot's own call, asked once for every program planned from it.
  const uint8_t fp8CallMode = slotFp8CallMode(s);
  const auto planMap = [&](const KernelSpec* program) {
    return planKernelExprMap(program, types, shapes, orders, outputTypes, outputShapes, tArgs.data(),
                             static_cast<int>(tArgs.size()), effectiveIArgs.data(),
                             static_cast<int>(effectiveIArgs.size()), bArgs,
                             static_cast<int>(s.bArgs.size()), fp8CallMode, shapeAxis, &strides, &integralScalars);
  };
  d.map = planMap(spec);
  // A GATHERED_FLAT operand (KernelOperandAlignment) names its elements by position in its own C-order stream, which
  // alignKernelExprOperands has just shown to be the stream native reads (KernelSpec::operandReads); a lane addresses
  // a gather through the operand's own axes, so every such leaf is restated over them here (resolveFlatGathers) and
  // the program planned again with the operand now read GATHERED at its own rank. A rank-one operand's stream already
  // is its axis: nothing to restate. It comes first, so every later rewrite sees the body a row authored for that
  // rank would have.
  if (d.map.admitted()) {
    std::vector<bool> flat(shapes.size(), false);
    bool restated = false;
    for (size_t i = 0; i < shapes.size() && i < spec->alignments.size(); ++i) {
      if (spec->alignments[i] != KernelOperandAlignment::GATHERED_FLAT) continue;
      flat[i] = true;
      restated = restated || shapes[i].size() != 1;
    }
    if (restated) {
      KernelSpec resolved = *spec;
      // A fresh graph, as every other rewrite here builds: resolveFlatGathers appends the restated nodes, so building
      // into the copied body would keep the authored flat leaves as dead nodes, which the placement then reads at the
      // operand's own rank.
      ExprGraph body;
      const std::string why = resolveFlatGathers(spec->body, shapes, flat, body);
      if (!why.empty()) {
        d.map.rejection = spec->name + ": " + why;
      } else {
        resolved.body = std::move(body);
        std::ostringstream what;
        what << "flatGather";
        for (size_t i = 0; i < flat.size(); ++i) {
          if (!flat[i] || shapes[i].size() == 1) continue;
          resolved.alignments[i] = KernelOperandAlignment::GATHERED;
          // Read GATHERED at its own rank now: the flat read the placement above held it to no longer applies.
          if (i < resolved.operandReads.size()) resolved.operandReads[i] = KernelOperandRead();
          what << ':' << i << '=';
          for (LongType extent : shapes[i]) what << extent << 'x';
        }
        spec = internProgramSpec(spellKey(spec, what.str()), resolved);
        d.map = planMap(spec);
      }
    }
  }
  // A program whose shared value type is INT8 / UINT8 / INT16 / UINT16 /
  // BOOL computes at the promoted INT32 C++ integral promotion gives it
  // (IntegralPromotedComputeType.h's integralPromotedComputeType): hand every lane the
  // body already rewritten for that promotion (composeIntegralPromotionGraph)
  // -- resolved here, never by a lane. valueStorage, not invocation.storage
  // (the output's own type): a predicate, a selection's BOOL-value row, or an
  // index-producing fold pins its output independently of the value type the
  // body actually computes on, and it is the latter this rewrite must key on.
  // UINT32 / UINT64 need no C++ promotion rewrite (compute == storage for
  // both, KernelSpec.h's INTEGRAL doc comment), but composeIntegralPromotionGraph
  // still has real, narrower work for them: folding away a SELECT arm this
  // storage's own unsigned range decides dead (unsigned-aware integral
  // bodies) -- the same rewrite resolveComputedIntegralDescription /
  // KernelSpec::validate() already apply when deciding a described
  // signature covers this bit, so a lane must walk the identically folded
  // body rather than the raw one (one authority for admission and emission).
  //
  // First, at every integer/bool value storage of an INTEGRAL invocation, a
  // storage-typed constant (STORAGE_ROUND(CONST_F c), native's
  // static_cast<T>(c)) becomes the constant of its cast value
  // (foldStorageCastConstants) -- the value KernelSpec::validate() admitted
  // the signature on, and before the promotion rewrite below, whose narrow
  // is defined on integers only.
  if (d.map.admitted() && d.map.invocation.signature != nullptr &&
      (d.map.invocation.signature->compute == KernelComputeType::INTEGRAL ||
       d.map.invocation.signature->compute == KernelComputeType::INTEGRAL_AGGREGATE) &&
      hasStorageCastConstant(spec->body, d.map.invocation.valueStorage)) {
    const DataType valueStorage = d.map.invocation.valueStorage;
    KernelSpec resolved = *spec;
    resolved.body = foldStorageCastConstants(spec->body, valueStorage);
    spec = internProgramSpec(spellKey(spec, "storageCast:" + std::to_string(static_cast<int>(valueStorage))), resolved);
    d.map = planMap(spec);
  }
  // Likewise a compute-typed constant (ExprNode::computeCastConst, native's
  // static_cast<ComputeT>(c)) becomes its value in the integral compute type:
  // the promoted integer (integralPromotedComputeType), except that an
  // INTEGRAL_AGGREGATE row's native compute (AggregateType) keeps BOOL as bool.
  // KernelSpec admission checked the same cast (storageCastConstants).
  if (d.map.admitted() && d.map.invocation.signature != nullptr &&
      (d.map.invocation.signature->compute == KernelComputeType::INTEGRAL ||
       d.map.invocation.signature->compute == KernelComputeType::INTEGRAL_AGGREGATE) &&
      hasComputeCastConstant(spec->body)) {
    const DataType valueStorage = d.map.invocation.valueStorage;
    const bool aggregate = d.map.invocation.signature->compute == KernelComputeType::INTEGRAL_AGGREGATE;
    const DataType compute =
        aggregate && valueStorage == DataType::BOOL ? DataType::BOOL : integralPromotedComputeType(valueStorage);
    KernelSpec resolved = *spec;
    resolved.body = foldComputeCastConstants(spec->body, compute);
    spec = internProgramSpec(spellKey(spec, "computeCast:" + std::to_string(static_cast<int>(compute))), resolved);
    d.map = planMap(spec);
  }
  // A legacy scalar op's widened (bool/integer x, DOUBLE scalar) tuple runs
  // the functor at T = DOUBLE (LegacyScalarOp.cpp execScalarInType), where
  // the body's rounding to T is the identity: every lane walks the body with
  // each STORAGE_ROUND elided (elideStorageRounds), as resolveWidenedScalarDescription
  // described the signature on.
  if (d.map.admitted() && d.map.invocation.signature != nullptr &&
      isWidenedScalarSignature(*spec, *d.map.invocation.signature)) {
    KernelSpec resolved = *spec;
    resolved.body = elideStorageRounds(spec->body);
    if (resolved.body.nodes().size() != spec->body.nodes().size()) {
      spec = internProgramSpec(spellKey(spec, "widenedScalar"), resolved);
      d.map = planMap(spec);
    }
  }
  // Rounds in a carried equation use the type selected for the native body,
  // not the actual output buffer. The per-output staging is applied at stores.
  if (d.map.admitted() && fp8CarriedOutput(d.map.invocation) && exprGraphHasStorageRound(spec->body)) {
    const auto value = d.map.invocation.valueStorage;
    const auto compute = d.map.invocation.compute;
    KernelSpec resolved = *spec;
    resolved.body = bindStorageRounds(spec->body, value, compute);
    spec = internProgramSpec(spellKey(spec, "fp8Carried:" + std::to_string(static_cast<int>(value)) +
                                          ":" + std::to_string(static_cast<int>(compute))), resolved);
    d.map = planMap(spec);
  }
  if (d.map.admitted()) {
    const DataType valueStorage = d.map.invocation.valueStorage;
    if (valueStorage == DataType::BOOL || valueStorage == DataType::INT8 || valueStorage == DataType::UINT8 ||
        valueStorage == DataType::INT16 || valueStorage == DataType::UINT16 || valueStorage == DataType::UINT32 ||
        valueStorage == DataType::UINT64) {
      // INTEGRAL_AGGREGATE shares every bit of this rewrite except which
      // table composes a function-boundary op (EXP/LOG/POW/ATAN2/...):
      // composeIntegralAggregatePromotionGraph for a row whose native
      // formula is ops.h's BinaryComputeType<X,Y,Z> =
      // AggregateType<promote_type3<X,Y,Z>>::type (Axpy, LogPoissonLoss,
      // LogPoissonLossFull), composeIntegralPromotionGraph (native C++'s
      // own raw-operator integral promotion) for every other INTEGRAL row.
      // Both resolve `compute` identically (KernelSpec.h's own doc comment
      // on INTEGRAL_AGGREGATE) and the UINT32/UINT64 arm never reaches a
      // function-boundary node, so the two only ever diverge for the
      // BOOL/INT8/UINT8/INT16/UINT16 promotion rewrite. The spellKey
      // suffix still distinguishes the two: a row's own signature.compute
      // never changes between calls for the same `spec`, but a distinct
      // suffix costs nothing and removes any doubt about cache identity.
      const bool aggregate = d.map.invocation.signature != nullptr &&
                              d.map.invocation.signature->compute == KernelComputeType::INTEGRAL_AGGREGATE;
      KernelSpec resolved = *spec;
      resolved.body = aggregate ? composeIntegralAggregatePromotionGraph(spec->body, valueStorage)
                                 : composeIntegralPromotionGraph(spec->body, valueStorage);
      spec = internProgramSpec(spellKey(spec, "integral:" + std::to_string(static_cast<int>(valueStorage)) +
                                                   (aggregate ? ":agg" : "")),
                                resolved);
      d.map = planMap(spec);
    }
  }
  // The float twin of the promotion rewrite above: a NATIVE_FLOAT invocation
  // over float value storage whose body reaches a bitwise op native defines on
  // floats (exprOpHasFloatBitwiseMeaning -- the legacy LogicalAnd / LogicalOr /
  // LogicalXor functors' bitwiseOperand) hands every lane the body with that
  // meaning composed (composeFloatBitwiseOperandGraph), resolved here and never
  // by a lane, as KernelSpec::validate() admitted the signature on. A legacy
  // scalar op's widened (bool/integer x, DOUBLE scalar) tuple holds its values
  // in DOUBLE (valueStorage), where native's bitwiseOperand saturates both
  // doubles to int the same way.
  if (d.map.admitted() && d.map.invocation.signature != nullptr &&
      (d.map.invocation.signature->compute == KernelComputeType::NATIVE_FLOAT ||
       isWidenedScalarSignature(*spec, *d.map.invocation.signature))) {
    const DataType valueStorage = d.map.invocation.valueStorage;
    bool floatBitwise = false;
    for (const ExprNode& node : spec->body.nodes()) floatBitwise = floatBitwise || exprOpHasFloatBitwiseMeaning(node.op);
    if (floatBitwise && (valueStorage == DataType::HALF || valueStorage == DataType::BFLOAT16 ||
                         valueStorage == DataType::FLOAT32 || valueStorage == DataType::DOUBLE)) {
      KernelSpec resolved = *spec;
      resolved.body = composeFloatBitwiseOperandGraph(spec->body, valueStorage);
      spec = internProgramSpec(spellKey(spec, "floatBitwise:" + std::to_string(static_cast<int>(valueStorage))),
                               resolved);
      d.map = planMap(spec);
    }
  }
  // A condition op over BOOL storage (CompareAndSet / CompareAndReplace /
  // CompareAndSetTransform) holds its compare, eps and x - compare in FLOAT32:
  // native's T intermediate there is ops.h ConditionParamT<bool>, and
  // admitKernelExpr already moved the body's value storage onto it
  // (graph::legacyParamStorage). The body's STORAGE_ROUND states that T round;
  // bound to the BOOL output storage it would narrow the difference and the
  // comparand to 0 / 1. Rounding FLOAT32 compute into FLOAT32 is the identity,
  // so the body drops it; the store still narrows the selected 0 / 1 into BOOL.
  if (d.map.admitted() && d.map.invocation.storage == DataType::BOOL &&
      d.map.invocation.valueStorage != DataType::BOOL &&
      graph::legacyParamStorage(spec->legacyFamily, spec->legacyOpNum, DataType::BOOL) ==
          d.map.invocation.valueStorage &&
      exprGraphHasStorageRound(spec->body)) {
    KernelSpec resolved = *spec;
    resolved.body = withoutStorageRounds(spec->body);
    spec = internProgramSpec(spellKey(spec, "conditionParamStorage"), resolved);
    d.map = planMap(spec);
  }
  // Native FP8 WIDEN_COMPUTE legalization (DeclarableOp.cpp Fp8LegalizationGuard) widens FP8 inputs to FLOAT32,
  // executes the entire op in FLOAT32 storage (so intermediate STORAGE_ROUND nodes are FLOAT32->FLOAT32 identity),
  // and rounds the final output to FP8 once at the store.
  if (d.map.admitted() && isFp8StorageType(d.map.invocation.storage) &&
      slotFp8CallMode(d.slot) == kFp8ModeWidenCompute && exprGraphHasStorageRound(spec->body)) {
    KernelSpec resolved = *spec;
    resolved.body = withoutStorageRounds(spec->body);
    spec = internProgramSpec(spellKey(spec, "fp8WidenCompute"), resolved);
    d.map = planMap(spec);
  }
  // A staged float output (StagedFloatOutputSignature.h): native computes in
  // AggregateType<T>, stages T densely and assigns it into the caller's output
  // of another float type Z, so z = Z(T(acc)). admitKernelExpr already put the
  // values in T (valueStorage) and the compute in T's NATIVE_FLOAT type; the
  // store converts compute -> Z. Where T is narrower than compute (HALF /
  // BFLOAT16) every lane walks the body with that T round composed
  // (stagedFloatOutputGraph) -- the STORAGE_ROUNDs rounding to T, not to Z, and
  // the result staged in T -- resolved here, never by a lane.
  if (d.map.admitted() && d.map.invocation.signature != nullptr &&
      isStagedFloatOutputSignature(*d.map.invocation.signature) &&
      stagedFloatOutputNeedsValueRound(d.map.invocation.valueStorage, d.map.invocation.storage,
                                       d.map.invocation.compute)) {
    const DataType valueStorage = d.map.invocation.valueStorage;
    const DataType compute = d.map.invocation.compute;
    KernelSpec resolved = *spec;
    resolved.body = stagedFloatOutputGraph(spec->body, valueStorage, compute);
    spec = internProgramSpec(spellKey(spec, "stagedFloatOutput:" + std::to_string(static_cast<int>(valueStorage)) +
                                                ":" + std::to_string(static_cast<int>(compute))),
                             resolved);
    d.map = planMap(spec);
  }
  // A PROMOTED value output (PromotedValueOutputSignature.h): the body's
  // STORAGE_ROUND is native's static_cast<X> to the VALUE operand's type X
  // (input 0), and the operation under it evaluates in X's own accumulation
  // type, while admitKernelExpr resolved the walk's compute type over every
  // operand and the output (AccP) and the invocation's storage is the output's
  // Z. Where either differs from the STORAGE_ROUND every lane already maps
  // (Z != X, or X's accumulation type narrower than the compute type, a DOUBLE
  // Y or Z beside a narrower X) every lane walks the body with that round
  // composed (promotedValueRoundGraph): a round to X, the operation scoped to
  // X's accumulation type (ExprNode::computeType), the root left to the store's
  // one narrowing -- resolved here, never by a lane.
  if (d.map.admitted() && d.map.invocation.signature != nullptr &&
      isPromotedValueOutputSignature(*d.map.invocation.signature) && exprGraphHasStorageRound(spec->body) &&
      promotedValueOutputNeedsRound(d.map.invocation.valueStorage, d.map.invocation.storage,
                                    d.map.invocation.compute)) {
    const DataType valueStorage = d.map.invocation.valueStorage;
    const DataType compute = d.map.invocation.compute;
    KernelSpec resolved = *spec;
    resolved.body = promotedValueRoundGraph(spec->body, valueStorage, compute);
    spec = internProgramSpec(spellKey(spec, "promotedValueRound:" + std::to_string(static_cast<int>(valueStorage)) +
                                                ":" + std::to_string(static_cast<int>(compute))),
                             resolved);
    d.map = planMap(spec);
  }
  // The device numeric resolution step (kDeviceNumericRewrites above),
  // resolved here against the device the program is being admitted on, never
  // by a lane. The device resolves as row_dispatch::admissionDevice does: the
  // active AdmissionDeviceScope, else the slot's own device. Every describe
  // path (dispatchSlot via admitEager / admittedProbeType) runs before its
  // caller opens the scope, so the thread-local alone is null here.
  if (d.map.admitted()) {
    const DeviceProfile* active = activeAdmissionDevice();
    const DeviceProfile* device = active != nullptr ? active : &d.slot.device;
    if (device != nullptr) {
      for (const DeviceNumericRewrite& entry : kDeviceNumericRewrites) {
        if (!d.map.admitted() || !entry.gate(*device, d.map.invocation)) continue;
        KernelSpec resolved = *spec;
        resolved.body = entry.rewrite(spec->body, d.map.invocation, *device);
        if (resolved.body.nodes().size() == spec->body.nodes().size()) continue;
        spec = internProgramSpec(spellKey(spec, entry.spellSuffix(d.map.invocation)), resolved);
        d.map = planMap(spec);
      }
    }
  }
  delete[] bArgs;
  d.programSpec = spec;
  d.kind = RowProgramKind::MAP;
  if (!d.map.admitted()) return decline(d, d.map.rejection.empty() ? d.map.invocation.rejection : d.map.rejection);
  bindTypes(d, d.map.invocation.compute, d.map.invocation.storage);
  d.scalars = d.map.invocation.scalars;
  d.integralScalars = d.map.invocation.integralScalars;
  // The recipes the dispatch's SHAPE_TABLE refreshes the values from (describeRuntimeState appends the table).
  d.integralScalarSources = std::move(integralScalarSources);
  // A checked index read on a lane binding device memory claims the kernel status record. On a host-memory lane
  // every id is host-actual when the segment runs, and the plan's host guard refuses a bad one first (ADR-0145),
  // so the request goes and the kernel records nothing.
  if (d.map.indexRead.statusCode != 0) {
    if (dispatchRecordsKernelStatus(d.slot.device))
      appendKernelStatusRecord(d, d.map.indexRead.statusCode);
    else
      d.map.indexRead.statusCode = 0;
  }
}

// A FUSED_LLM row whose program is KernelSpec::lastAxisHalves (swiglu/geglu/reglu,
// llm_composed_ops.cpp gluImpl): the row reads its one real tensor input as two halves of its own
// last axis -- INPUT(0) of the graph is the first half (the output's own coordinate), INPUT(1) the
// second half (that same coordinate with the last axis shifted by the halved extent), per
// lastAxisHalves' own doc comment in KernelSpec.h. Resolved into a MAP the same shape
// describeMap's usesOffsetRead block gives an INPUT_SHIFTED body (two extra operands cloned from the
// real one, addressed via d.shiftedReads/bindMapStreams), except the shift amount is the real
// input's own runtime half-extent, known only now (not a registration-time INPUT_SHIFTED constant
// collectInputShiftedUses could extract) -- the reason this is its own small program rather than a
// reuse of that rewrite.
void describeLastAxisHalves(RowDispatch& d, const KernelSpec* row) {
  const SlotDescriptor& s = d.slot;
  if (s.inputs.size() != 1) return decline(d, row->name + ": a last-axis-halves row reads exactly one tensor input");
  const std::vector<LongType>& real = s.inputs[0].shape;
  if (real.empty() || real.back() % 2 != 0)
    return decline(d, row->name + ": GLU: last dimension must be even, got " +
                          std::to_string(real.empty() ? 0LL : static_cast<long long>(real.back())));
  const LongType half = real.back() / 2;
  std::vector<LongType> expected = real;
  expected.back() = half;
  if (outputShapeOf(s) != expected)
    return decline(d, row->name + ": the output is not the input's last axis halved");
  ExprGraph shifted;
  const std::string shiftWhy = shiftLastAxisHalvesInputs(row->lastAxisHalves, shifted);
  if (!shiftWhy.empty()) return decline(d, row->name + ": " + shiftWhy);
  // Native FP8 WIDEN_COMPUTE legalization (DeclarableOp.cpp Fp8LegalizationGuard) widens FP8 inputs to FLOAT32,
  // executes the entire op in FLOAT32 storage (so intermediate STORAGE_ROUND nodes are FLOAT32->FLOAT32 identity),
  // and rounds the final output to FP8 once at the store (matching describeMap / describeMatmul).
  const bool elideFp8Round = !s.inputs.empty() && isFp8StorageType(s.inputs[0].type) &&
                             slotFp8CallMode(s) == kFp8ModeWidenCompute && exprGraphHasStorageRound(shifted);
  if (elideFp8Round) shifted = withoutStorageRounds(shifted);
  KernelSpec resolved = *row;
  resolved.body = std::move(shifted);
  resolved.hasBody = true;
  resolved.lastAxisHalves = ExprGraph();
  resolved.numInputs = 3;
  // The row's own 1-input signature (signatureCovers requires signature.inputs.size() ==
  // inputTypes.size()) grows the same way describeMap's usesOffsetRead block grows one for cross: two
  // more entries cloned from the first, since every one of this row's operands shares one float mask.
  for (KernelTypeSignature& signature : resolved.signatures)
    if (!signature.inputs.empty()) {
      signature.inputs.push_back(signature.inputs.at(0));
      signature.inputs.push_back(signature.inputs.at(0));
    }
  std::ostringstream what;
  what << "halves:" << half;
  if (elideFp8Round) what << ":fp8WidenCompute";
  const KernelSpec* spec = internProgramSpec(spellKey(row, what.str()), resolved);
  // Ordinal 0 mirrors d.slot.inputs[0] (unreferenced by the shifted body -- it exists only so
  // bindMapStreams' tensors==d.slot.inputs.size() boundary places ordinals 1/2 past it); ordinals 1/2
  // are the two halves, both declared with the output's own shape so alignment is a trivial identity
  // and d.shiftedReads supplies the real per-half addressing (offsets 0 and half of real input 0).
  const std::vector<DataType> types = {s.inputs[0].type, s.inputs[0].type, s.inputs[0].type};
  const std::vector<std::vector<LongType>> shapes = {expected, expected, expected};
  const std::vector<char> orders = {s.inputs[0].order, s.inputs[0].order, s.inputs[0].order};
  std::vector<DataType> outputTypes;
  std::vector<std::vector<LongType>> outputShapes;
  for (const SlotOperand& operand : s.outputs) {
    outputTypes.push_back(operand.type);
    outputShapes.push_back(operand.shape);
  }
  bool* bArgs = new bool[s.bArgs.empty() ? 1 : s.bArgs.size()];
  for (size_t i = 0; i < s.bArgs.size(); ++i) bArgs[i] = s.bArgs[i] != 0;
  d.map = planKernelExprMap(spec, types, shapes, orders, outputTypes, outputShapes, s.tArgs.data(),
                            static_cast<int>(s.tArgs.size()), s.iArgs.data(), static_cast<int>(s.iArgs.size()), bArgs,
                            static_cast<int>(s.bArgs.size()), slotFp8CallMode(s), std::nullopt);
  delete[] bArgs;
  d.programSpec = spec;
  d.kind = RowProgramKind::MAP;
  d.shiftedReads = {{0, 0}, {0, half}};
  if (!d.map.admitted()) return decline(d, d.map.rejection.empty() ? d.map.invocation.rejection : d.map.rejection);
  bindTypes(d, d.map.invocation.compute, d.map.invocation.storage);
  d.scalars = d.map.invocation.scalars;
}

// a - floor(a/b)*b: KernelExpr has no native MOD primitive (KernelExpr.h's
// own arithmetic sugar list), so every mixed-radix decomposition below
// composes it from FLOOR/MUL/SUB, the one spelling used throughout.
Expr floorModExpr(Expr a, Expr b) { return a - b * floor(a / b); }

// ---------------------------------------------------------------------------
// Block rearrangement (batch_to_space[_nd], space_to_batch[_nd],
// depth_to_space, space_to_depth): a dynamic per-call ExprGraph MAP, built
// fresh for each distinct (row, resolved block shape / layout / crop-or-pad)
// combination and interned the same way describeLastAxisHalves above does.
// blockSize/isNHWC decode shares EagerMovementContracts.h::
// describeBlockRearrangeContract so eager and compiled calls read one ABI;
// block_shape/crop/padding tensors are VALUE_DEPENDENT_SHAPE (the row's own
// shape fn already reads their values, so a plan cannot exist without them
// known) and are baked as graph constants, the same "fresh ExprGraph per
// call" idiom SpatialTransformStageHooks.h's affineGridGraph/gridSampleGraph
// use for their own resolved shape/arg constants. Because they are baked,
// not read, they are never declared to planKernelExprMap: this row's
// resolved copy states numInputs=1 (data only), independent of
// d.slot.inputs.size() -- bindMapStreams (RowDispatchTemplates.h) only binds
// the streams d.map.inputs actually records, one per INPUT_GATHER ordinal
// the body references, so an undeclared, unreferenced control tensor is
// simply never asked for a stream.
// ---------------------------------------------------------------------------

// batch_to_space[_nd]: output coordinate (b, spatial_1..spatial_M,
// trailing...) -> input coordinate, via s_t_b.cpp's batchToSpace/
// batchToSpaceND wrapper (reshape blockShape*bS, permute, reshape-merge
// spatial*blockShape) composed with batchToSpace_/batchToSpaceND_'s own
// crop. No bounds check: the op's own REQUIRE_TRUE already guarantees every
// tile index is in range.
std::vector<Expr> batchToSpaceAxisCoords(ExprGraph& g, int rank, int numSpatialDims,
                                         const std::vector<LongType>& blockShape,
                                         const std::vector<LongType>& cropOrPad, LongType smallBatch) {
  std::vector<Expr> axisCoords(static_cast<size_t>(rank));
  Expr acc;
  for (int j = 1; j <= numSpatialDims; ++j) {
    Expr radix = g.c(static_cast<double>(blockShape[static_cast<size_t>(j - 1)]));
    Expr shifted = g.outputCoord(j) + g.c(static_cast<double>(cropOrPad[static_cast<size_t>(2 * (j - 1))]));
    Expr tile = floor(shifted / radix);
    Expr blockIdx = shifted - radix * tile;
    axisCoords[static_cast<size_t>(j)] = tile;
    acc = (j == 1) ? blockIdx : (acc * radix + blockIdx);
  }
  axisCoords[0] = acc * g.c(static_cast<double>(smallBatch)) + g.outputCoord(0);
  for (int axis = numSpatialDims + 1; axis < rank; ++axis) axisCoords[static_cast<size_t>(axis)] = g.outputCoord(axis);
  return axisCoords;
}

// space_to_batch[_nd]: output coordinate (n, spatial_1..spatial_M,
// trailing...) -> select(within bounds, input coordinate, 0), via
// s_t_b.cpp's spaceToBatch/spaceToBatchND wrapper composed with
// spaceToBatch_/spaceToBatchND_'s own "within" zero-fill gate. The inverse
// of batchToSpaceAxisCoords's mixed-radix combine: n peels (innermost first)
// into (b, blockIdx_M, ..., blockIdx_1).
Expr spaceToBatchResult(ExprGraph& g, int rank, int numSpatialDims, const std::vector<LongType>& blockShape,
                        const std::vector<LongType>& cropOrPad, const std::vector<LongType>& inputShape,
                        LongType smallBatch) {
  std::vector<Expr> axisCoords(static_cast<size_t>(rank));
  Expr rem = g.outputCoord(0);
  Expr bSmallC = g.c(static_cast<double>(smallBatch));
  axisCoords[0] = floorModExpr(rem, bSmallC);
  rem = floor(rem / bSmallC);
  std::vector<Expr> blockIdx(static_cast<size_t>(numSpatialDims) + 1);
  for (int j = numSpatialDims; j >= 2; --j) {
    Expr radix = g.c(static_cast<double>(blockShape[static_cast<size_t>(j - 1)]));
    blockIdx[static_cast<size_t>(j)] = floorModExpr(rem, radix);
    rem = floor(rem / radix);
  }
  if (numSpatialDims >= 1) blockIdx[1] = rem;
  Expr within;
  bool first = true;
  for (int j = 1; j <= numSpatialDims; ++j) {
    Expr radix = g.c(static_cast<double>(blockShape[static_cast<size_t>(j - 1)]));
    Expr padded = g.outputCoord(j) * radix + blockIdx[static_cast<size_t>(j)];
    const double begin = static_cast<double>(cropOrPad[static_cast<size_t>(2 * (j - 1))]);
    const double limit = static_cast<double>(inputShape[static_cast<size_t>(j)]);
    // The bounds are compared in the padded frame, where every value is a
    // non-negative count: the body's compute type may be unsigned
    // (admitKernelExpr's gather-only rule), and padded - begin is negative on
    // the leading border.
    Expr withinJ = logicalAnd(padded >= begin, padded < begin + limit);
    within = first ? withinJ : logicalAnd(within, withinJ);
    first = false;
    // INPUT_GATHER's own contract: out-of-range coordinates are the
    // caller's responsibility. select() evaluates both branches (a data
    // select, not control flow), so the gather below must stay in-bounds
    // even on the branch "within" discards -- clamp the coordinate actually
    // gathered, in the padded frame too, before moving it into the input's.
    axisCoords[static_cast<size_t>(j)] = max(g.c(begin), min(g.c(begin + limit - 1.0), padded)) - g.c(begin);
  }
  for (int axis = numSpatialDims + 1; axis < rank; ++axis) axisCoords[static_cast<size_t>(axis)] = g.outputCoord(axis);
  Expr gathered = g.inputGather(0, axisCoords);
  return first ? gathered : select(within, gathered, g.c(0.0));
}

void describeBlockRearrange(RowDispatch& d, const KernelSpec* row) {
  const SlotDescriptor& s = d.slot;
  const BlockRearrangeExpansion kind = row->blockRearrangeExpansion;
  if (s.inputs.empty()) return decline(d, row->name + ": a block-rearrange row reads at least one tensor input");
  const std::vector<LongType>& inputShape = s.inputs[0].shape;
  const std::vector<LongType> outShape = outputShapeOf(s);
  const int rank = static_cast<int>(inputShape.size());
  if (rank == 0 || rank != static_cast<int>(outShape.size()))
    return decline(d, row->name + ": input and output ranks must match and be nonzero");

  ExprGraph g;
  Expr root;
  std::ostringstream key;
  key << blockRearrangeExpansionName(kind);

  if (kind == BlockRearrangeExpansion::DEPTH_TO_SPACE || kind == BlockRearrangeExpansion::SPACE_TO_DEPTH) {
    if (rank != 4) return decline(d, row->name + ": depth/space rearrangement needs a rank-4 input");
    const BlockRearrangeContract contract = describeBlockRearrangeContract(s);
    if (!contract.supported()) return decline(d, contract.reason);
    const bool isNHWC = contract.channelsLast;
    const int cAxis = isNHWC ? 3 : 1;
    const int hAxis = isNHWC ? 1 : 2;
    const int wAxis = isNHWC ? 2 : 3;
    Expr blockSizeC = g.c(static_cast<double>(contract.blockSize));
    std::vector<Expr> axisCoords(4);
    axisCoords[0] = g.outputCoord(0);
    if (kind == BlockRearrangeExpansion::DEPTH_TO_SPACE) {
      const LongType outputDepth = outShape[static_cast<size_t>(cAxis)];
      Expr h = g.outputCoord(hAxis);
      Expr w = g.outputCoord(wAxis);
      Expr dCoord = g.outputCoord(cAxis);
      Expr inH = floor(h / blockSizeC);
      Expr offsetH = h - blockSizeC * inH;
      Expr inW = floor(w / blockSizeC);
      Expr offsetW = w - blockSizeC * inW;
      axisCoords[static_cast<size_t>(hAxis)] = inH;
      axisCoords[static_cast<size_t>(wAxis)] = inW;
      axisCoords[static_cast<size_t>(cAxis)] =
          dCoord + (offsetH * blockSizeC + offsetW) * g.c(static_cast<double>(outputDepth));
      key << ":block=" << contract.blockSize << ":nhwc=" << (isNHWC ? 1 : 0) << ":od=" << outputDepth;
    } else {
      const LongType inputDepth = inputShape[static_cast<size_t>(cAxis)];
      Expr inputDepthC = g.c(static_cast<double>(inputDepth));
      Expr outH = g.outputCoord(hAxis);
      Expr outW = g.outputCoord(wAxis);
      Expr outD = g.outputCoord(cAxis);
      Expr dCoord = floorModExpr(outD, inputDepthC);
      Expr blockCombined = floor(outD / inputDepthC);
      Expr offsetH = floor(blockCombined / blockSizeC);
      Expr offsetW = blockCombined - blockSizeC * offsetH;
      axisCoords[static_cast<size_t>(hAxis)] = outH * blockSizeC + offsetH;
      axisCoords[static_cast<size_t>(wAxis)] = outW * blockSizeC + offsetW;
      axisCoords[static_cast<size_t>(cAxis)] = dCoord;
      key << ":block=" << contract.blockSize << ":nhwc=" << (isNHWC ? 1 : 0) << ":id=" << inputDepth;
    }
    root = g.inputGather(0, axisCoords);
  } else {
    // BATCH_TO_SPACE covers both batch_to_space (2 inputs: data, crop) and
    // batch_to_space_nd (3: data, block_shape, crop); SPACE_TO_BATCH the
    // same for space_to_batch/space_to_batch_nd -- the tensor input count
    // alone (not a fifth enum value) tells the two apart.
    const bool isND = s.inputs.size() >= 3;
    int numSpatialDims;
    std::vector<LongType> blockShape;
    int cropOrdinal;
    if (isND) {
      const int blockShapeOrdinal = 1;
      cropOrdinal = 2;
      if (!s.inputs[static_cast<size_t>(blockShapeOrdinal)].valuesKnown)
        return decline(d, row->name + ": block_shape must be a describe-time-known tensor");
      const std::vector<double>& bsValues = s.inputs[static_cast<size_t>(blockShapeOrdinal)].values;
      numSpatialDims = static_cast<int>(bsValues.size());
      blockShape.resize(static_cast<size_t>(numSpatialDims));
      for (int i = 0; i < numSpatialDims; ++i)
        blockShape[static_cast<size_t>(i)] = static_cast<LongType>(bsValues[static_cast<size_t>(i)]);
    } else {
      cropOrdinal = 1;
      if (s.inputs.size() <= static_cast<size_t>(cropOrdinal))
        return decline(d, row->name + ": needs a crop/padding tensor input");
      const BlockRearrangeContract contract = describeBlockRearrangeContract(s);
      if (!contract.supported()) return decline(d, contract.reason);
      numSpatialDims = 2;
      blockShape = {contract.blockSize, contract.blockSize};
    }
    if (s.inputs.size() <= static_cast<size_t>(cropOrdinal) || !s.inputs[static_cast<size_t>(cropOrdinal)].valuesKnown)
      return decline(d, row->name + ": crop/padding must be a describe-time-known tensor");
    const std::vector<double>& cropValues = s.inputs[static_cast<size_t>(cropOrdinal)].values;
    if (static_cast<int>(cropValues.size()) != 2 * numSpatialDims)
      return decline(d, row->name + ": crop/padding tensor must hold exactly 2 values per spatial dim");
    std::vector<LongType> cropOrPad(cropValues.size());
    for (size_t i = 0; i < cropValues.size(); ++i) cropOrPad[i] = static_cast<LongType>(cropValues[i]);
    if (rank < numSpatialDims + 1)
      return decline(d, row->name + ": rank must hold at least the batch axis and every spatial axis");

    const bool toSpace = kind == BlockRearrangeExpansion::BATCH_TO_SPACE;
    const LongType smallBatch = toSpace ? outShape[0] : inputShape[0];
    if (toSpace) {
      std::vector<Expr> axisCoords = batchToSpaceAxisCoords(g, rank, numSpatialDims, blockShape, cropOrPad, smallBatch);
      root = g.inputGather(0, axisCoords);
    } else {
      root = spaceToBatchResult(g, rank, numSpatialDims, blockShape, cropOrPad, inputShape, smallBatch);
    }
    key << ":r=" << rank << ":M=" << numSpatialDims << ":sb=" << smallBatch;
    for (LongType b : blockShape) key << ":bs=" << b;
    for (LongType c : cropOrPad) key << ":c=" << c;
    if (!toSpace) {
      for (int j = 1; j <= numSpatialDims; ++j) key << ":in=" << inputShape[static_cast<size_t>(j)];
    }
  }

  g.setRoot(root);
  const std::string invalid = g.validate();
  if (!invalid.empty()) return decline(d, row->name + ": " + invalid);

  KernelSpec resolved = *row;
  resolved.body = std::move(g);
  resolved.hasBody = true;
  resolved.blockRearrangeExpansion = BlockRearrangeExpansion::NONE;
  // Baked constants only: the graph never references any ordinal but 0 (see
  // this function's header comment), so the resolved copy's own declared
  // arity -- what admitKernelExpr checks against the invocation -- is 1,
  // independent of the real call's d.slot.inputs.size().
  resolved.numInputs = 1;
  // Input 0 is read only through the body's INPUT_GATHER leaves at
  // output-coordinate-derived coordinates, so its placement is the gather
  // arithmetic itself (KernelOperandAlignment::GATHERED): the shared
  // alignment must not demand it broadcast over the index space.
  resolved.alignments = {KernelOperandAlignment::GATHERED};
  const KernelSpec* spec = internProgramSpec(spellKey(row, key.str()), resolved);

  const std::vector<DataType> types = {s.inputs[0].type};
  const std::vector<std::vector<LongType>> shapes = {s.inputs[0].shape};
  const std::vector<char> orders = {s.inputs[0].order};
  std::vector<DataType> outputTypes;
  std::vector<std::vector<LongType>> outputShapes;
  for (const SlotOperand& operand : s.outputs) {
    outputTypes.push_back(operand.type);
    outputShapes.push_back(operand.shape);
  }
  bool* bArgs = new bool[s.bArgs.empty() ? 1 : s.bArgs.size()];
  for (size_t i = 0; i < s.bArgs.size(); ++i) bArgs[i] = s.bArgs[i] != 0;
  d.map = planKernelExprMap(spec, types, shapes, orders, outputTypes, outputShapes, s.tArgs.data(),
                            static_cast<int>(s.tArgs.size()), s.iArgs.data(), static_cast<int>(s.iArgs.size()), bArgs,
                            static_cast<int>(s.bArgs.size()), slotFp8CallMode(s), std::nullopt);
  delete[] bArgs;
  d.programSpec = spec;
  d.kind = RowProgramKind::MAP;
  if (!d.map.admitted()) return decline(d, d.map.rejection.empty() ? d.map.invocation.rejection : d.map.rejection);
  bindTypes(d, d.map.invocation.compute, d.map.invocation.storage);
  d.scalars = d.map.invocation.scalars;
}

// ---------------------------------------------------------------------------
// Color-space conversion (rgb_to_yuv, yuv_to_rgb, rgb_to_yiq, yiq_to_rgb,
// rgb_to_grs, rgb_to_hsv, hsv_to_rgb, adjust_hue, adjust_saturation): the
// same dynamic per-call ExprGraph MAP idiom as describeBlockRearrange above.
// Every one of these rows shares one dimC convention (imagesHelpers.cpp /
// adjust_hue.cpp / adjust_saturation.cpp / rgbToYuv.cpp etc.: iArg 0 if
// bound, wrapped negative, else rank-1) and one body shape: gather the
// INPUT's 3 channels at this pixel via INPUT_GATHER (independent of the
// output's own dimC coordinate), compute the transformed triple, then select
// the one component this output position's own dimC coordinate names.
// rgb_to_grs is the one single-channel-output exception (no select needed).
// ---------------------------------------------------------------------------

std::vector<Expr> gatherChannelTriple(ExprGraph& g, int rank, int dimC) {
  std::vector<Expr> channel(3);
  for (int c = 0; c < 3; ++c) {
    std::vector<Expr> axisCoords(static_cast<size_t>(rank));
    for (int axis = 0; axis < rank; ++axis)
      axisCoords[static_cast<size_t>(axis)] = axis == dimC ? g.c(static_cast<double>(c)) : g.outputCoord(axis);
    channel[static_cast<size_t>(c)] = g.inputGather(0, axisCoords);
  }
  return channel;
}

Expr selectByChannel(ExprGraph& g, int dimC, Expr c0, Expr c1, Expr c2) {
  Expr outC = g.outputCoord(dimC);
  return select(eq(outC, g.c(0.0)), c0, select(eq(outC, g.c(1.0)), c1, c2));
}

// How a color-space kernel rounds one arithmetic step. A floating image computes in its own type T,
// so each T-valued step rounds to storage. An integer or bool image the kernel computes in float
// (colorSpaceFloatKernelTypes below) has no such round: in the float compute type every step's round
// is the identity, and the body holds no STORAGE_ROUND (IntegralFloatBodySignature.h).
using ColorRound = Expr (*)(Expr);
Expr colorStorageRound(Expr value) { return storageRound(value); }
Expr colorNoRound(Expr value) { return value; }

// The image storage types `kind`'s native kernel computes in float instead of in the image's own
// type. adjust_hue and adjust_saturation: ComputeT is float for an integral T, the image and the
// delta are read as float and each channel is stored through sd::sd_cast (helpers/{cpu,cuda}/
// adjust_hue, adjust_saturation). rgb_to_grs: an integer image times the float coefficients, the
// float sum stored to the image type (imagesHelpers: 0.2989f * x0 + 0.5870f * x1 + 0.1140f * x2);
// the coefficients are positive and sum below one, so the sum lies inside the image type's range,
// where that store and sd::sd_cast agree. Its type list has no bool.
uint32_t colorSpaceFloatKernelTypes(ColorSpaceExpansion kind) {
  switch (kind) {
    case ColorSpaceExpansion::ADJUST_HUE:
    case ColorSpaceExpansion::ADJUST_SATURATION:
      return KDT_INTEGER_TYPES | KDT_BOOL;
    case ColorSpaceExpansion::RGB_TO_GRS:
      return KDT_INTEGER_TYPES;
    default:
      return 0;
  }
}

// rgbToHsv<T> (adjust_hue.h): h in [0,1) via the max-channel branch; s=0 when
// max==0; v=max. maxC is bit-identical to one of r/gC/b (math::sd_max picks
// the actual value), so eq(maxC, r) reproduces native's "max == r" branch
// test exactly, not an approximation.
std::vector<Expr> rgbToHsvExpr(ExprGraph& g, Expr r, Expr gC, Expr b, ColorRound stepRound) {
  Expr maxC = max(r, max(gC, b));
  Expr minC = min(r, min(gC, b));
  // T-valued operators in the native helper round at each arithmetic step,
  // including the reciprocal constant, before a wider lane can consume them.
  Expr c = stepRound(maxC - minC);
  Expr p6 = stepRound(g.c(1.0 / 6.0));
  Expr hWhenR = stepRound(stepRound(p6 * stepRound(stepRound(gC - b) / c)) + select(gC >= b, g.c(0.0), g.c(1.0)));
  Expr hWhenG = stepRound(stepRound(stepRound(stepRound(b - r) / c) + 2.0) * p6);
  Expr hWhenB = stepRound(stepRound(stepRound(stepRound(r - gC) / c) + 4.0) * p6);
  Expr h = select(eq(c, g.c(0.0)), g.c(0.0), select(eq(maxC, r), hWhenR, select(eq(maxC, gC), hWhenG, hWhenB)));
  Expr s = select(eq(maxC, g.c(0.0)), g.c(0.0), stepRound(c / maxC));
  return {h, s, maxC};
}

// Sector arithmetic uses AggregateType<T>, and c = v * s is a T-by-T product, so it rounds
// to T. `v - c * distance` mixes T with the AggregateType distance: float16/bfloat16's
// mixed operators (types/float16.h, types/bfloat16.h) compute `c * distance` and then
// `v - (that)` in the promoted type (promote_type<half, float> = float) and return it
// unrounded, so the whole expression rounds to T exactly once, at the store. Both bounds
// of each native sector test matter: negative and non-finite hues reach the final branch.
std::vector<Expr> hsvToRgbExpr(ExprGraph& g, Expr h, Expr s, Expr v, ColorRound stepRound) {
  Expr sector = h * 6.0;
  Expr c = stepRound(v * s);
  Expr low = stepRound(v - c);
  auto subtractProduct = [&](Expr distance) { return stepRound(v - c * distance); };
  std::vector<Expr> rs = {v, subtractProduct(sector - 1.0), low, low, subtractProduct(5.0 - sector), v};
  std::vector<Expr> gs = {subtractProduct(1.0 - sector), v, v, subtractProduct(sector - 3.0), low, low};
  std::vector<Expr> bs = {low, low, subtractProduct(3.0 - sector), v, v, subtractProduct(sector - 5.0)};
  auto component = [&](const std::vector<Expr>& values) {
    Expr result = values[5];
    for (int i = 4; i >= 0; --i)
      result = select(logicalAnd(sector >= static_cast<double>(i), sector < static_cast<double>(i + 1)),
                      values[static_cast<size_t>(i)], result);
    return result;
  };
  return {component(rs), component(gs), component(bs)};
}

// The native channel matrix holds coefficients in T and associates each
// product and partial sum in T, not in the lane's promoted working type.
Expr colorChannelMix(ExprGraph& g, const std::vector<Expr>& channels, double a, double b, double c) {
  Expr x = storageRound(channels[0] * storageRound(g.c(a)));
  Expr y = storageRound(channels[1] * storageRound(g.c(b)));
  Expr z = storageRound(channels[2] * storageRound(g.c(c)));
  return storageRound(storageRound(x + y) + z);
}

void describeColorSpace(RowDispatch& d, const KernelSpec* row) {
  const SlotDescriptor& s = d.slot;
  const ColorSpaceExpansion kind = row->colorSpaceExpansion;
  if (s.inputs.empty()) return decline(d, row->name + ": a color-space row reads at least one tensor input");
  const int rank = static_cast<int>(s.inputs[0].shape.size());
  if (rank < 1) return decline(d, row->name + ": needs a ranked input");
  // dimC convention shared by every color-space op file (imagesHelpers.cpp /
  // adjust_hue.cpp / adjust_saturation.cpp / rgbToYuv.cpp etc.): iArg 0 if
  // bound, wrapped negative, else rank-1.
  const int dimC = !s.iArgs.empty() ? static_cast<int>(s.iArgs[0] >= 0 ? s.iArgs[0] : s.iArgs[0] + rank) : rank - 1;
  if (dimC < 0 || dimC >= rank) return decline(d, row->name + ": channel axis out of range");
  if (s.inputs[0].shape[static_cast<size_t>(dimC)] != 3)
    return decline(d, row->name + ": the input channel axis must have extent three");
  if ((kind == ColorSpaceExpansion::ADJUST_HUE || kind == ColorSpaceExpansion::ADJUST_SATURATION) && rank < 3)
    return decline(d, row->name + ": an image adjustment needs rank at least three");

  // An image type the row's native kernel computes in float is one fused program of that float kernel
  // (IntegralFloatBodySignature.h): the gathered channels convert to FLOAT32 at the read, the body
  // below runs there with no storage round of its own, and the root converts to the image type once.
  const uint32_t floatKernelTypes = colorSpaceFloatKernelTypes(kind);
  const bool floatKernel = (kernelDTypeBit(outputTypeOf(s)) & floatKernelTypes) != 0;
  const ColorRound stepRound = floatKernel ? colorNoRound : colorStorageRound;

  ExprGraph g;
  Expr root;
  int numRealInputs = 1;
  std::ostringstream key;
  key << colorSpaceExpansionName(kind) << ":rank=" << rank << ":dimC=" << dimC;
  if (floatKernel) key << ":floatKernel";

  switch (kind) {
    case ColorSpaceExpansion::RGB_TO_YUV: {
      std::vector<Expr> rgb = gatherChannelTriple(g, rank, dimC);
      Expr y = colorChannelMix(g, rgb, 0.299, 0.587, 0.114);
      Expr u = colorChannelMix(g, rgb, -0.14714119, -0.2888691, 0.43601035);
      Expr v = colorChannelMix(g, rgb, 0.61497538, -0.51496512, -0.10001026);
      root = selectByChannel(g, dimC, y, u, v);
      break;
    }
    case ColorSpaceExpansion::YUV_TO_RGB: {
      std::vector<Expr> yuv = gatherChannelTriple(g, rank, dimC);
      Expr r = storageRound(yuv[0] + storageRound(yuv[2] * storageRound(g.c(1.13988303))));
      Expr gC = storageRound(storageRound(yuv[0] - storageRound(yuv[1] * storageRound(g.c(0.394642334)))) -
                              storageRound(yuv[2] * storageRound(g.c(0.58062185))));
      Expr b = storageRound(yuv[0] + storageRound(yuv[1] * storageRound(g.c(2.03206185))));
      root = selectByChannel(g, dimC, r, gC, b);
      break;
    }
    case ColorSpaceExpansion::RGB_TO_YIQ: {
      std::vector<Expr> rgb = gatherChannelTriple(g, rank, dimC);
      Expr y = colorChannelMix(g, rgb, 0.299, 0.587, 0.114);
      Expr i = colorChannelMix(g, rgb, 0.59590059, -0.27455667, -0.32134392);
      Expr q = colorChannelMix(g, rgb, 0.2115, -0.52273617, 0.31119955);
      root = selectByChannel(g, dimC, y, i, q);
      break;
    }
    case ColorSpaceExpansion::YIQ_TO_RGB: {
      std::vector<Expr> yiq = gatherChannelTriple(g, rank, dimC);
      Expr r = colorChannelMix(g, yiq, 1.0, 0.95598634, 0.6208248);
      Expr gC = colorChannelMix(g, yiq, 1.0, -0.27201283, -0.64720424);
      Expr b = colorChannelMix(g, yiq, 1.0, -1.10674021, 1.70423049);
      root = selectByChannel(g, dimC, r, gC, b);
      break;
    }
    case ColorSpaceExpansion::RGB_TO_GRS: {
      std::vector<Expr> rgb = gatherChannelTriple(g, rank, dimC);
      // imagesHelpers.cpp:61,83 writes the coefficients as float literals
      // (0.2989f * x0 + 0.5870f * x1 + 0.1140f * x2): a DOUBLE image multiplies by the
      // float-rounded coefficient widened to double, not by the double literal.
      root = rgb[0] * static_cast<double>(0.2989f) + rgb[1] * static_cast<double>(0.5870f) +
             rgb[2] * static_cast<double>(0.1140f);
      break;
    }
    case ColorSpaceExpansion::RGB_TO_HSV: {
      std::vector<Expr> rgb = gatherChannelTriple(g, rank, dimC);
      std::vector<Expr> hsv = rgbToHsvExpr(g, rgb[0], rgb[1], rgb[2], stepRound);
      root = selectByChannel(g, dimC, hsv[0], hsv[1], hsv[2]);
      break;
    }
    case ColorSpaceExpansion::HSV_TO_RGB: {
      std::vector<Expr> hsv = gatherChannelTriple(g, rank, dimC);
      std::vector<Expr> rgb = hsvToRgbExpr(g, hsv[0], hsv[1], hsv[2], stepRound);
      root = selectByChannel(g, dimC, rgb[0], rgb[1], rgb[2]);
      break;
    }
    case ColorSpaceExpansion::ADJUST_HUE:
    case ColorSpaceExpansion::ADJUST_SATURATION: {
      std::vector<Expr> rgb = gatherChannelTriple(g, rank, dimC);
      std::vector<Expr> hsv = rgbToHsvExpr(g, rgb[0], rgb[1], rgb[2], stepRound);
      const bool deltaIsTensor = s.inputs.size() > 1;
      numRealInputs = deltaIsTensor ? 2 : 1;
      // Native reads element zero, then converts it to the type the kernel
      // computes in: the image storage type, or float for an image the kernel
      // computes in float. A computed-coordinate gather expresses that read
      // independently of the control tensor's rank and of the image's
      // broadcast axes.
      Expr delta = stepRound(deltaIsTensor
          ? g.inputGather(1, std::vector<Expr>(s.inputs[1].shape.size(), g.c(0.0))) : g.scalarParam(0));
      Expr h = hsv[0], sat = hsv[1], v = hsv[2];
      if (kind == ColorSpaceExpansion::ADJUST_HUE) {
        Expr hNew = stepRound(h + delta);
        h = select(hNew > 1.0, stepRound(hNew - 1.0), select(hNew < 0.0, stepRound(hNew + 1.0), hNew));
      } else {
        Expr scaled = stepRound(sat * delta);
        sat = select(scaled > 1.0, g.c(1.0), select(scaled < 0.0, g.c(0.0), scaled));
      }
      std::vector<Expr> rgbOut = hsvToRgbExpr(g, h, sat, v, stepRound);
      root = selectByChannel(g, dimC, rgbOut[0], rgbOut[1], rgbOut[2]);
      key << ":tensorDelta=" << (deltaIsTensor ? 1 : 0);
      if (deltaIsTensor) key << ":deltaRank=" << s.inputs[1].shape.size();
      break;
    }
    default:
      return decline(d, row->name + ": unknown color-space expansion");
  }

  g.setRoot(root);
  const std::string invalid = g.validate();
  if (!invalid.empty()) return decline(d, row->name + ": " + invalid);

  KernelSpec resolved = *row;
  resolved.body = std::move(g);
  resolved.hasBody = true;
  resolved.colorSpaceExpansion = ColorSpaceExpansion::NONE;
  resolved.numInputs = numRealInputs;
  // Every tensor read is an INPUT_GATHER: three image channels and, when
  // wired, element zero of the control tensor. Neither operand is placed by
  // positional broadcasting into the output's index space.
  resolved.alignments.assign(static_cast<size_t>(numRealInputs), KernelOperandAlignment::GATHERED);
  if ((kind == ColorSpaceExpansion::ADJUST_HUE || kind == ColorSpaceExpansion::ADJUST_SATURATION) &&
      numRealInputs == 1)
    resolved.scalars = {ScalarParamSpec{"factor", 0, 0.0, true}};
  if (floatKernel) {
    resolved.signatures = {integralFloatBodySignature(floatKernelTypes, static_cast<size_t>(numRealInputs))};
  } else {
    KernelTypeSignature floatSignature;
    floatSignature.inputs.assign(static_cast<size_t>(numRealInputs), KDT_FLOAT_TYPES);
    floatSignature.sameInputTypes = true;
    floatSignature.output = KDT_FLOAT_TYPES;
    floatSignature.outputRule = KernelOutputRule::SAME_AS_INPUT0;
    floatSignature.compute = KernelComputeType::NATIVE_FLOAT;
    floatSignature.bodyDescribes = true;
    resolved.signatures = {std::move(floatSignature)};
  }
  const KernelSpec* spec = internProgramSpec(spellKey(row, key.str()), resolved);

  std::vector<DataType> types;
  std::vector<std::vector<LongType>> shapes;
  std::vector<char> orders;
  for (int i = 0; i < numRealInputs; ++i) {
    types.push_back(s.inputs[static_cast<size_t>(i)].type);
    shapes.push_back(s.inputs[static_cast<size_t>(i)].shape);
    orders.push_back(s.inputs[static_cast<size_t>(i)].order);
  }
  std::vector<DataType> outputTypes;
  std::vector<std::vector<LongType>> outputShapes;
  for (const SlotOperand& operand : s.outputs) {
    outputTypes.push_back(operand.type);
    outputShapes.push_back(operand.shape);
  }
  bool* bArgs = new bool[s.bArgs.empty() ? 1 : s.bArgs.size()];
  for (size_t i = 0; i < s.bArgs.size(); ++i) bArgs[i] = s.bArgs[i] != 0;
  d.map = planKernelExprMap(spec, types, shapes, orders, outputTypes, outputShapes, s.tArgs.data(),
                            static_cast<int>(s.tArgs.size()), s.iArgs.data(), static_cast<int>(s.iArgs.size()), bArgs,
                            static_cast<int>(s.bArgs.size()), slotFp8CallMode(s), std::nullopt);
  if (d.map.admitted() && fp8CarriedOutput(d.map.invocation) && exprGraphHasStorageRound(spec->body)) {
    const DataType value = d.map.invocation.valueStorage;
    const DataType compute = d.map.invocation.compute;
    KernelSpec resolvedCarried = *spec;
    resolvedCarried.body = bindStorageRounds(spec->body, value, compute);
    spec = internProgramSpec(spellKey(spec, "fp8Carried:" + std::to_string(static_cast<int>(value)) + ":" +
                                                std::to_string(static_cast<int>(compute))),
                             resolvedCarried);
    d.map = planKernelExprMap(spec, types, shapes, orders, outputTypes, outputShapes, s.tArgs.data(),
                              static_cast<int>(s.tArgs.size()), s.iArgs.data(), static_cast<int>(s.iArgs.size()),
                              bArgs, static_cast<int>(s.bArgs.size()), slotFp8CallMode(s), std::nullopt);
  }
  delete[] bArgs;
  d.programSpec = spec;
  d.kind = RowProgramKind::MAP;
  if (!d.map.admitted()) return decline(d, d.map.rejection.empty() ? d.map.invocation.rejection : d.map.rejection);
  bindTypes(d, d.map.invocation.compute, d.map.invocation.storage);
  d.scalars = d.map.invocation.scalars;
}

// crop_and_resize: a dynamic per-call ExprGraph MAP (the same idiom as
// describeBlockRearrange/describeColorSpace above), but unlike every row
// those cover, its box/box-index operands are genuine per-call DATA (never
// baked): read through INPUT_GATHER at the output's own box-row coordinate,
// exactly like crop_and_resize.cpp's own per-box, per-position read. Only
// the crop size (ordinal 3, VALUE_DEPENDENT_SHAPE, baked the same way
// block_shape/crop are for the block-rearrange family) is a describe-time
// constant; it is never declared to planKernelExprMap, matching
// describeBlockRearrange's numInputs-shrink.
void describeCropAndResize(RowDispatch& d, const KernelSpec* row) {
  const SlotDescriptor& s = d.slot;
  if (s.inputs.size() < 4)
    return decline(d, row->name + ": needs an image, boxes, box indices and a crop-size tensor");
  const std::vector<LongType>& imageShape = s.inputs[0].shape;
  const std::vector<LongType> outShape = outputShapeOf(s);
  if (imageShape.size() != 4 || outShape.size() != 4)
    return decline(d, row->name + ": the image and output must be rank 4");
  if (outputTypeOf(s) != s.inputs[0].type) return decline(d, row->name + ": output must share the image's dtype");
  const LongType batchSize = imageShape[0], imageHeight = imageShape[1], imageWidth = imageShape[2];
  const LongType cropHeight = outShape[1], cropWidth = outShape[2];
  if (cropHeight < 1 || cropWidth < 1) return decline(d, row->name + ": crop height/width must be positive");
  const LongType method = s.iArgs.empty() ? 0 : s.iArgs[0];
  if (method != 0 && method != 1) return decline(d, row->name + ": method must be 0 (bilinear) or 1 (nearest)");
  const bool bilinear = method == 0;

  // Every tensor input WIDENs from its own storage to invocation.compute
  // (MapTemplates.h step 1) and the root NARROWs back to invocation.storage
  // (step 4) generically -- this body names no explicit cast. PROMOTED's own
  // compute resolution (admitKernelExpr: DOUBLE iff any declared float input
  // is DOUBLE, else FLOAT32) reproduces cropAndResizeFunctor_'s PosT exactly
  // (double iff image or boxes is double) because the index input (boxIndices,
  // ordinal 2, KernelTypeSignature::indexInputs) never contributes a DOUBLE
  // bit -- it is always an integer mask.
  ExprGraph g;
  const Expr boxIdx = g.outputCoord(0);
  const Expr by1 = g.inputGather(1, {boxIdx, g.c(0.0)});
  const Expr bx1 = g.inputGather(1, {boxIdx, g.c(1.0)});
  const Expr by2 = g.inputGather(1, {boxIdx, g.c(2.0)});
  const Expr bx2 = g.inputGather(1, {boxIdx, g.c(3.0)});
  // bIn is read and compared unclamped (inBatch, matching native's `bIn >= 0
  // && bIn < batchSize`); the clamped copy is only for the discarded branch's
  // gather coordinate (INPUT_GATHER's own contract -- see the clamp comment
  // below).
  const Expr bInRaw = g.inputGather(2, {boxIdx});
  const Expr inBatch = logicalAnd(bInRaw >= 0.0, bInRaw < static_cast<double>(batchSize));
  const Expr bIn = max(g.c(0.0), min(g.c(static_cast<double>(batchSize - 1)), bInRaw));

  // cropResizeScale/cropResizeCoordinate (image_resize.h), same operation
  // order the ADR-0134 contract requires for every ported scalar formula (no
  // multiply-add contraction): scale = ((end - start) * extent) / (cropSize -
  // 1); coordinate = (start * extent) + (position * scale), or (cropSize <=
  // 1) ((0.5 * (start + end)) * extent).
  auto axisPosition = [&](const Expr& start, const Expr& end, LongType imageSize, LongType cropSize,
                          const Expr& position) -> Expr {
    const Expr extent = g.c(static_cast<double>(imageSize - 1));
    if (cropSize > 1) {
      const Expr scale = (end - start) * extent / g.c(static_cast<double>(cropSize - 1));
      return start * extent + position * scale;
    }
    return g.c(0.5) * (start + end) * extent;
  };
  const Expr inY = axisPosition(by1, by2, imageHeight, cropHeight, g.outputCoord(1));
  const Expr inX = axisPosition(bx1, bx2, imageWidth, cropWidth, g.outputCoord(2));
  const Expr validY = logicalAnd(inY >= 0.0, inY <= static_cast<double>(imageHeight - 1));
  const Expr validX = logicalAnd(inX >= 0.0, inX <= static_cast<double>(imageWidth - 1));
  const Expr within = logicalAnd(logicalAnd(inBatch, validY), validX);
  auto clampY = [&](const Expr& y) { return max(g.c(0.0), min(g.c(static_cast<double>(imageHeight - 1)), y)); };
  auto clampX = [&](const Expr& x) { return max(g.c(0.0), min(g.c(static_cast<double>(imageWidth - 1)), x)); };
  const Expr channel = g.outputCoord(3);

  Expr result;
  if (bilinear) {
    const Expr topY = floor(inY), bottomY = ceil(inY);
    const Expr yLerp = inY - topY;
    const Expr leftX = floor(inX), rightX = ceil(inX);
    const Expr xLerp = inX - leftX;
    // INPUT_GATHER's own contract: out-of-range coordinates are the
    // caller's responsibility. select() below evaluates both branches, so
    // every gathered coordinate must stay in-bounds even when "within" (the
    // unclamped compares above) discards this branch. Native never clamps
    // here because its early continue/skip already confines inY/inX to
    // [0, imageHeight/Width - 1] before topYIndex/bottomYIndex exist.
    const Expr tl = g.inputGather(0, {bIn, clampY(topY), clampX(leftX), channel});
    const Expr tr = g.inputGather(0, {bIn, clampY(topY), clampX(rightX), channel});
    const Expr bl = g.inputGather(0, {bIn, clampY(bottomY), clampX(leftX), channel});
    const Expr br = g.inputGather(0, {bIn, clampY(bottomY), clampX(rightX), channel});
    // imageResizeLerp(left, right, weight) = left + (right - left) * weight,
    // applied X first (top/bottom) then Y (result) -- cpu/crop_and_resize.hpp.
    const Expr top = tl + (tr - tl) * xLerp;
    const Expr bottom = bl + (br - bl) * xLerp;
    result = top + (bottom - top) * yLerp;
  } else {
    const Expr closestY = clampY(round(inY));
    const Expr closestX = clampX(round(inX));
    result = g.inputGather(0, {bIn, closestY, closestX, channel});
  }
  // extrapolationVal is always a plain tArg-precision scalar narrowed
  // straight to the image's own storage type (cpu/crop_and_resize.hpp's
  // `crops->p(..., extrapolationVal)`), never held at PosT/compute -- the
  // default (non-exactCompare) scalar policy already rounds it to
  // invocation.storage once, matching that single narrow exactly.
  g.setRoot(select(within, result, g.scalarParam(0)));
  const std::string invalid = g.validate();
  if (!invalid.empty()) return decline(d, row->name + ": " + invalid);

  KernelSpec resolved = *row;
  resolved.body = std::move(g);
  resolved.hasBody = true;
  resolved.cropAndResize = false;
  resolved.numInputs = 3;
  // All three tensor inputs are read only through the body's INPUT_GATHER
  // leaves (the image at bilinear/nearest taps, the boxes at the output's own
  // box-row coordinate, the box indices at that same coordinate), so the
  // gather arithmetic is each one's placement (KernelOperandAlignment::
  // GATHERED); none of them broadcasts over the crop's index space.
  resolved.alignments = {KernelOperandAlignment::GATHERED, KernelOperandAlignment::GATHERED,
                         KernelOperandAlignment::GATHERED};
  KernelTypeSignature signature;
  signature.inputs = {KDT_FLOAT_TYPES | KDT_INTEGER_TYPES, KDT_FLOAT_TYPES | KDT_INTEGER_TYPES | KDT_BOOL,
                      KDT_INTEGER_TYPES};
  signature.sameInputTypes = false;
  signature.output = KDT_FLOAT_TYPES | KDT_INTEGER_TYPES;
  signature.outputRule = KernelOutputRule::SAME_AS_INPUT0;
  signature.compute = KernelComputeType::PROMOTED;
  signature.indexInputs = 1u << 2;
  signature.bodyDescribes = true;
  signature.note = "crop_and_resize: bilinear/nearest crop; boxIndices (input 2) is an index, excluded from PosT";
  resolved.signatures = {signature};
  resolved.scalars = {ScalarParamSpec{"extrapolation", 0, 0.0, false}};

  std::ostringstream key;
  key << "cropAndResize:" << method << ":h=" << imageHeight << ":w=" << imageWidth << ":ch=" << cropHeight
      << ":cw=" << cropWidth << ":bs=" << batchSize;
  const KernelSpec* spec = internProgramSpec(spellKey(row, key.str()), resolved);

  std::vector<DataType> types;
  std::vector<std::vector<LongType>> shapes;
  std::vector<char> orders;
  for (int i = 0; i < 3; ++i) {
    types.push_back(s.inputs[static_cast<size_t>(i)].type);
    shapes.push_back(s.inputs[static_cast<size_t>(i)].shape);
    orders.push_back(s.inputs[static_cast<size_t>(i)].order);
  }
  std::vector<DataType> outputTypes;
  std::vector<std::vector<LongType>> outputShapes;
  for (const SlotOperand& operand : s.outputs) {
    outputTypes.push_back(operand.type);
    outputShapes.push_back(operand.shape);
  }
  bool* bArgs = new bool[s.bArgs.empty() ? 1 : s.bArgs.size()];
  for (size_t i = 0; i < s.bArgs.size(); ++i) bArgs[i] = s.bArgs[i] != 0;
  d.map = planKernelExprMap(spec, types, shapes, orders, outputTypes, outputShapes, s.tArgs.data(),
                            static_cast<int>(s.tArgs.size()), s.iArgs.data(), static_cast<int>(s.iArgs.size()), bArgs,
                            static_cast<int>(s.bArgs.size()), slotFp8CallMode(s), std::nullopt);
  delete[] bArgs;
  d.programSpec = spec;
  d.kind = RowProgramKind::MAP;
  if (!d.map.admitted()) return decline(d, d.map.rejection.empty() ? d.map.invocation.rejection : d.map.rejection);
  bindTypes(d, d.map.invocation.compute, d.map.invocation.storage);
  d.scalars = d.map.invocation.scalars;
}

// CAST: output k forwards input sources[k] -- one pair for a forwarding row,
// one per output for a variadic passthrough (identity_n). Every pair is its
// own copy (castProgram over its own input/output storage, its own shape), so
// pairs never share a compute type or an element domain: a HALF pair beside
// an INT32 pair keeps both exact, and pairs of different shapes are legal.
void describeCast(RowDispatch& d, const std::vector<int>& sources) {
  const SlotDescriptor& s = d.slot;
  d.kind = RowProgramKind::CAST;
  d.castPairs.clear();
  if (sources.empty() || s.outputs.size() != sources.size())
    return decline(d, "a forwarding row needs one forwarded input per output");
  if (d.row != nullptr && d.row->name == "cast" && !s.inputs.empty() && s.outputs.size() == 1) {
    auto isCastStorageType = [](DataType type) {
      return DataTypeUtils::isR(type) || DataTypeUtils::isB(type) ||
             (DataTypeUtils::validDataType(type) && !DataTypeUtils::isS(type));
    };
    auto isCastType = [&](DataType type) { return isCastStorageType(type) || DataTypeUtils::isS(type); };
    if (s.iArgs.size() > 1 || s.dArgs.size() > 1 || (s.iArgs.empty() && s.dArgs.empty()))
      return decline(d, "cast: expected one target dtype in IArgs or DArgs");
    DataType target = DataType::UNKNOWN;
    if (!s.iArgs.empty()) {
      const LongType code = s.iArgs[0];
      if (code < 0 || code > 255) return decline(d, "cast: target dtype code is out of range");
      target = DataTypeUtils::fromInt(static_cast<int>(code));
      if (!isCastType(target)) return decline(d, "cast: target must be numeric, BOOL or a string type");
    }
    if (!s.dArgs.empty()) {
      if (!isCastType(s.dArgs[0])) return decline(d, "cast: target must be numeric, BOOL or a string type");
      if (!s.iArgs.empty() && target != s.dArgs[0]) return decline(d, "cast: IArg and DArg targets disagree");
      target = s.dArgs[0];
    }
    const DataType inputLive = operandLiveType(s.inputs[0]);
    const DataType outputLive = operandLiveType(s.outputs[0]);
    if (!isCastType(inputLive)) return decline(d, "cast: input must be numeric, BOOL or a string type");
    if (DataTypeUtils::isS(inputLive) != DataTypeUtils::isS(target))
      return decline(d, "cast: a string array casts to a string type and a numeric/BOOL array to a numeric/BOOL type");
    if (outputLive != target || s.outputs[0].shape != s.inputs[0].shape)
      return decline(d, "cast: output must have the requested dtype and input shape");
  }
  for (size_t k = 0; k < sources.size(); ++k) {
    const int source = sources[k];
    if (source < 0 || static_cast<size_t>(source) >= s.inputs.size())
      return decline(d, "forwarded input " + std::to_string(source) + " of output " + std::to_string(k) +
                            " is not a slot input");
    const SlotOperand& input = s.inputs[static_cast<size_t>(source)];
    KernelExprRead read;
    const std::string why = kernelExprCopyRead(input.shape, s.outputs[k].shape, read);
    if (!why.empty()) return decline(d, "output " + std::to_string(k) + ": " + why);
    d.castPairs.push_back({source, castProgram(input.type, s.outputs[k].type)});
  }
  // A narrow-float identity transports words, even on a device that would
  // promote a floating boundary tensor for arithmetic. Use the same signed
  // storage view as bitcast; the caller's arrays still hold the live dtype.
  for (size_t k = 0; k < d.castPairs.size(); ++k) {
    auto& pair = d.castPairs[k];
    if (pair.program.step != CastStep::IDENTITY ||
        (pair.program.from != DataType::HALF && pair.program.from != DataType::BFLOAT16))
      continue;
    bool convertsSource = false;
    for (const auto& other : d.castPairs)
      convertsSource |= other.source == pair.source && other.program.step != CastStep::IDENTITY;
    if (convertsSource) continue;
    const auto source = static_cast<size_t>(pair.source);
    auto input = d.slot.inputs[source];
    auto output = d.slot.outputs[k];
    if (!viewAsSignedStorageInteger(input) || !viewAsSignedStorageInteger(output) ||
        !s.device.holdsStorage(input.type))
      continue;
    d.slot.inputs[source] = std::move(input);
    d.slot.outputs[k] = std::move(output);
    pair.program = castProgram(d.slot.inputs[source].type, d.slot.outputs[k].type);
  }
  // The dispatch's own types are pair 0's; every pair rebinds its own
  // (castPairTypes, RowDispatchStages.cpp).
  bindTypes(d, castBoundCompute(outputTypeOf(s)), outputTypeOf(s));
}

// identity_n (KernelSpec::variadicPassthrough, identity_n.cpp): output k is
// input k unchanged, each pair with its own dtype and shape -- the CAST of
// every pair at once.
void describeVariadicPassthrough(RowDispatch& d, const KernelSpec* row) {
  const SlotDescriptor& s = d.slot;
  if (s.inputs.empty() || s.inputs.size() != s.outputs.size()) {
    d.kind = RowProgramKind::CAST;
    return decline(d, row->name + ": a variadic passthrough needs the same number of inputs and outputs");
  }
  std::vector<int> sources(s.inputs.size());
  for (size_t k = 0; k < sources.size(); ++k) sources[k] = static_cast<int>(k);
  describeCast(d, sources);
}

void describeReduceFamily(RowDispatch& d, const KernelSpec* row) {
  if (row->lossReductionAuthored.present()) {
    d.kind = RowProgramKind::LOSS_REDUCTION;
    d.loss = describeLossReductionContract(d.slot);
    if (!d.loss.supported()) return decline(d, d.loss.reason);
    d.lossProgram = lossReductionProgramOf(d.loss);
    if (!d.lossProgram.ok()) return decline(d, d.lossProgram.error);
    bindTypes(d, d.loss.accumulatorType, d.loss.outputType);
    return;
  }
  d.kind = RowProgramKind::REDUCE;
  if (!row->reduceOutputRows.empty()) {
    for (int k = 0; k < static_cast<int>(d.slot.outputs.size()); ++k) {
      ReduceContract contract = describeReduceOutputContract(d.slot, k);
      if (!contract.supported()) return decline(d, contract.reason);
      d.reduceOutputs.push_back(contract);
    }
    if (d.reduceOutputs.empty()) return decline(d, row->name + ": a multi-output reduction with no outputs");
    d.reduce = d.reduceOutputs.front();
  } else {
    d.reduce = describeReduceContract(d.slot);
    if (!d.reduce.supported()) {
      if (d.reduce.identity && d.reduce.outputType != d.reduce.inputType && d.slot.inputs.size() >= 1 &&
          d.slot.outputs.size() == 1 && !DataTypeUtils::isS(d.reduce.inputType) &&
          d.slot.outputs[0].shape == d.slot.inputs[0].shape) {
        // Wired empty axes with an output dtype different from the input dtype (e.g.
        // LegacyReduceBoolOp / LegacyReduceLongOp: any, is_inf, is_nan, count_non_zero,
        // count_zero): run the op's own singleton-group reduction over a trailing unit axis.
        const auto lit = [](LongType v) { return ArgBinding{ArgBinding::Kind::LITERAL, v, 0.0, false}; };
        const auto litD = [](double v) { return ArgBinding{ArgBinding::Kind::LITERAL, 0, v, false}; };
        const auto litB = [](bool v) { return ArgBinding{ArgBinding::Kind::LITERAL, v ? 1 : 0, 0.0, v}; };
        const auto& inShape = d.slot.inputs[0].shape;
        std::vector<ArgBinding> reshapeArgs;
        reshapeArgs.reserve(inShape.size() + 2);
        reshapeArgs.push_back(lit(-99));
        for (LongType dim : inShape) reshapeArgs.push_back(lit(dim));
        reshapeArgs.push_back(lit(1));
        std::vector<ArgBinding> reduceTArgs;
        for (double tv : d.slot.tArgs) reduceTArgs.push_back(litD(tv));
        RowGraph graph;
        graph.opLabel = row->name.c_str();
        graph.realInputs = static_cast<int>(d.slot.inputs.size());
        graph.realOutputs = 1;
        graph.rank = -1;
        for (int idx = 1; idx < static_cast<int>(d.slot.inputs.size()); ++idx) graph.anyRankInputs.push_back(idx);
        graph.nodes.push_back(
            RowGraphNode{"reshape", {RowValue::input(0)}, RowValue::node(0), std::move(reshapeArgs), {}, {}});
        graph.nodes.push_back(RowGraphNode{row->name.c_str(),
                                           {RowValue::node(0)},
                                           RowValue::output(0),
                                           {lit(static_cast<LongType>(inShape.size()))},
                                           std::move(reduceTArgs),
                                           {litB(false)}});
        d.reduce = ReduceContract{};
        describeRowGraph(d, row, graph);
        return;
      }
      return decline(d, d.reduce.reason);
    }
    d.reduceOutputs = {d.reduce};
  }
  d.reduceProgram = reduceProgramOf(d.reduce);
  if (!d.reduceProgram.ok()) return decline(d, d.reduceProgram.error);
  // reduceAmbientCompute (ReduceContract.h/.cpp): ordinarily d.reduce.accumulatorType, as before. A
  // predicate fold (reduce_bool's Any/All/IsFinite/IsInfOrNan/IsNan/IsInf/IsPositive/IsNegative) over a
  // non-BOOL input is the one exception -- binding the lane's ambient compute to its BOOL fold carrier
  // collapsed every element to a truth value (x != 0) before e.widen(d, contract.inputType)
  // (KernelTemplates.h's emitReduce/runStreamedPasses) ever let the predicate see it, so IsNegative(x)
  // became (x != 0) < 0, always false. Binding the ambient to the input's own numeric type instead
  // keeps the predicate's map, its MAX/MIN fold over the resulting {0.0, 1.0} indicator, and the
  // finalize truthy() all in that one numeric type (reduceAmbientCompute's doc comment explains why
  // this does not need, and must not use, an AccumulatorRegion).
  // Native FP8 WIDEN_COMPUTE legalization (DeclarableOp.cpp Fp8LegalizationGuard) widens FP8 inputs to FLOAT32,
  // executes the entire reduction in FLOAT32 storage (so intermediate STORAGE_ROUND nodes such as mean_square's
  // storageRound(x * x) are FLOAT32->FLOAT32 identity), and narrows once at the final output store (contract.outputType).
  const DataType reduceCompute = reduceAmbientCompute(d.reduce);
  const bool fp8Widen =
      isFp8StorageType(d.reduce.outputType) && slotFp8CallMode(d.slot) == kFp8ModeWidenCompute;
  bindTypes(d, reduceCompute, fp8Widen ? reduceCompute : d.reduce.outputType);
}

void describeNorm(RowDispatch& d, const KernelSpec* row) {
  d.kind = RowProgramKind::NORM;
  d.norm = describeNormContract(d.slot);
  if (!d.norm.supported()) return decline(d, d.norm.reason);
  d.normProgram = normProgramOf(*row, static_cast<int>(d.norm.params.size()));
  if (!d.normProgram.ok()) return decline(d, d.normProgram.error);
  const bool fp8WidenOut =
      isFp8StorageType(d.norm.outputType) && slotFp8CallMode(d.slot) == kFp8ModeWidenCompute;
  const DataType effectiveNormOut = fp8WidenOut ? DataType::FLOAT32 : d.norm.outputType;
  const DataType normStorage = (!d.norm.inputViaOutput && effectiveNormOut != d.norm.inputType)
                                   ? DataTypeUtils::resultType(d.norm.inputType, effectiveNormOut)
                                   : effectiveNormOut;
  bindTypes(d, d.norm.accumulatorType, normStorage);
  d.scalars = d.norm.scalars;
}

// The digits of one component spread C-order over `dims` of `shape`.
void appendDigits(std::vector<MatmulDim>& out, const std::vector<LongType>& shape, const std::vector<int>& dims,
                  MatmulDim::Component component) {
  LongType divisor = 1;
  std::vector<MatmulDim> digits(dims.size());
  for (int i = static_cast<int>(dims.size()) - 1; i >= 0; --i) {
    const LongType extent = shape.at(static_cast<size_t>(dims[static_cast<size_t>(i)]));
    digits[static_cast<size_t>(i)] = MatmulDim{component, divisor, extent};
    divisor *= extent;
  }
  for (size_t i = 0; i < dims.size(); ++i) out.at(static_cast<size_t>(dims[i])) = digits[i];
}

std::vector<int> allDims(size_t rank) {
  std::vector<int> dims(rank);
  for (size_t d = 0; d < rank; ++d) dims[d] = static_cast<int>(d);
  return dims;
}

// MatmulAddressing from the single-product presentation (matmulMatrix).
MatmulAddressing matrixAddressing(const RowDispatch& d, const std::vector<std::vector<LongType>>& roles) {
  MatmulAddressing a;
  const MatmulMatrixLayout& l = d.matmulMatrix;
  const MatmulContract& c = d.matmul;
  a.m = l.m;
  a.k = l.k;
  a.n = l.n;
  const auto mapOperand = [](const std::vector<LongType>& shape, const MatmulMatrixView& view,
                             MatmulDim::Component rows, MatmulDim::Component cols) {
    std::vector<MatmulDim> dims(shape.size());
    appendDigits(dims, shape, view.rows, rows);
    appendDigits(dims, shape, view.cols, cols);
    return dims;
  };
  a.leftInput = c.operandInputs.at(0);
  a.left = mapOperand(roles.at(0), l.left, MatmulDim::M, MatmulDim::K);
  a.epilogueParams = d.matmulProgram.epilogueParams();
  for (int p = 0; p < c.numParams; ++p) {
    const std::vector<LongType>& shape = roles.at(static_cast<size_t>(1 + p));
    std::vector<MatmulDim> dims(shape.size());
    appendDigits(dims, shape, allDims(shape.size()), a.epilogueParams ? MatmulDim::N : MatmulDim::K);
    a.paramInputs.push_back(c.operandInputs.at(static_cast<size_t>(1 + p)));
    a.params.push_back(std::move(dims));
  }
  for (int j = 0; j < c.numRights; ++j) {
    const size_t role = static_cast<size_t>(1 + c.numParams + j);
    a.rightInputs.push_back(c.operandInputs.at(role));
    a.rights.push_back(mapOperand(roles.at(role), l.right, MatmulDim::K, MatmulDim::N));
  }
  a.output = mapOperand(outputShapeOf(d.slot), l.output, MatmulDim::M, MatmulDim::N);
  return a;
}

// MatmulAddressing from the batched presentation (matmulStrides): the left
// operand [.., M, K] (transposeA: [.., K, M]), each right [.., K, N]
// (transposeB: [.., N, K]), leading dims aligned right against batchShape
// (an extent-1 dim of a larger batch broadcasts), vector operands only K.
MatmulAddressing batchedAddressing(const RowDispatch& d, const std::vector<std::vector<LongType>>& roles) {
  MatmulAddressing a;
  const MatmulLayout& l = d.matmulStrides;
  const MatmulContract& c = d.matmul;
  a.m = l.m;
  a.k = l.k;
  a.n = l.n;
  const std::vector<LongType>& batch = l.batchShape;
  std::vector<LongType> batchDivisor(batch.size(), 1);
  for (int b = static_cast<int>(batch.size()) - 2; b >= 0; --b)
    batchDivisor[static_cast<size_t>(b)] = batchDivisor[static_cast<size_t>(b) + 1] * batch[static_cast<size_t>(b) + 1];
  for (LongType e : batch) a.batch *= e;
  const auto mapOperand = [&](const std::vector<LongType>& shape, bool vector, bool transposed,
                              MatmulDim::Component outer, MatmulDim::Component inner,
                              std::string& why) -> std::vector<MatmulDim> {
    std::vector<MatmulDim> dims(shape.size());
    if (vector) {
      if (shape.size() != 1) why = "a vector operand of rank " + std::to_string(shape.size());
      else dims[0] = MatmulDim{MatmulDim::K, 1, shape[0]};
      return dims;
    }
    if (shape.size() < 2) {
      why = "a rank-" + std::to_string(shape.size()) + " matrix operand";
      return dims;
    }
    const size_t r = shape.size();
    const MatmulDim::Component last = transposed ? outer : inner;
    const MatmulDim::Component second = transposed ? inner : outer;
    dims[r - 2] = MatmulDim{second, 1, shape[r - 2]};
    dims[r - 1] = MatmulDim{last, 1, shape[r - 1]};
    const size_t lead = r - 2;
    if (lead > batch.size()) {
      why = "an operand with more leading dims than the batch";
      return dims;
    }
    for (size_t i = 0; i < lead; ++i) {
      const size_t b = batch.size() - lead + i;
      if (shape[i] == batch[b]) dims[i] = MatmulDim{MatmulDim::BATCH, batchDivisor[b], shape[i]};
      else if (shape[i] != 1) why = "a leading dim that neither matches nor broadcasts against the batch";
    }
    return dims;
  };
  std::string why;
  a.leftInput = c.operandInputs.at(0);
  a.left = mapOperand(roles.at(0), l.leftVector, c.transposeA, MatmulDim::M, MatmulDim::K, why);
  for (int j = 0; j < c.numRights && why.empty(); ++j) {
    const size_t role = static_cast<size_t>(1 + c.numParams + j);
    a.rightInputs.push_back(c.operandInputs.at(role));
    a.rights.push_back(mapOperand(roles.at(role), l.rightVector, c.transposeB, MatmulDim::K, MatmulDim::N, why));
  }
  // The one batched parameter a GEMM has is its prior output
  // (MatmulContract::priorOutputInput, a caller-supplied output's current
  // content): an epilogue parameter read at the output's own coordinates.
  const bool priorOutput = c.numParams == 1 && c.priorOutputInput >= 0;
  if (c.numParams != 0 && !priorOutput && why.empty()) why = "batched parameters";
  const std::vector<LongType> out = outputShapeOf(d.slot);
  const size_t expected = batch.size() + (l.leftVector ? 0 : 1) + (l.rightVector ? 0 : 1);
  if (why.empty() && out.size() != expected)
    why = "a rank-" + std::to_string(out.size()) + " output (the batched product is rank " + std::to_string(expected) + ")";
  if (why.empty()) {
    a.output.resize(out.size());
    for (size_t b = 0; b < batch.size(); ++b) a.output[b] = MatmulDim{MatmulDim::BATCH, batchDivisor[b], batch[b]};
    size_t at = batch.size();
    if (!l.leftVector) a.output[at++] = MatmulDim{MatmulDim::M, 1, l.m};
    if (!l.rightVector) a.output[at] = MatmulDim{MatmulDim::N, 1, l.n};
    for (size_t i = 0; i < out.size() && why.empty(); ++i)
      if (out[i] != a.output[i].extent) why = "an output extent that is not the batched product's";
  }
  if (why.empty() && priorOutput) {
    if (roles.at(1) != out) {
      why = "a prior-output operand whose shape is not the output's";
    } else {
      a.epilogueParams = d.matmulProgram.epilogueParams();
      a.paramInputs.push_back(c.priorOutputInput);
      a.params.push_back(a.output);
    }
  }
  if (!why.empty()) a.reason = "the batched matmul presentation has " + why;
  return a;
}

// matmul_bp's part p as the forward matmul slot native runs for it
// (describeMatmulBackwardProgram's synthetic "matmul" identity and arguments,
// no beta: native passes 0.0), its rank-1 operands in their presented shape.
SlotDescriptor matmulBackwardPartSlot(const SlotDescriptor& s, const MatmulBackwardProgram& program, int p) {
  SlotDescriptor part = program.contractions[p];
  const int sources[2] = {program.bindings[p].left, program.bindings[p].right};
  for (int o = 0; o < 2; ++o) {
    SlotOperand operand = s.inputs.at(static_cast<size_t>(sources[o]));
    program.presentOperand(p, o, operand);
    part.inputs.push_back(operand);
  }
  part.outputs = {s.outputs.at(static_cast<size_t>(program.bindings[p].output))};
  part.device = s.device;
  part.device.mapExtentsFromShapeTable = false;
  part.opTraits = s.opTraits;
  return part;
}

// Moves part p onto the parent slot's operands: a presented operand's unit K
// axis is dropped (it always reads coordinate 0, so the rank-1 original
// addresses the same elements) and the part's operand roles name the
// parent's inputs, so the part reads them as the parent's member wiring
// binds them.
std::string rebaseBackwardPart(RowDispatch& part, const SlotDescriptor& parent, const MatmulBackwardProgram& program,
                               int p) {
  MatmulContract& c = part.matmul;
  MatmulAddressing& a = part.matmulAddressing;
  const std::string which = "backward part " + std::to_string(p);
  if (c.arguments.operandLists || c.numParams != 0 || c.biasInput >= 0 || c.priorOutputInput >= 0 ||
      a.rightInputs.size() != 1 || !a.paramInputs.empty() || !part.runtimeState.empty())
    return which + " is not a plain GEMM";
  for (int o = 0; o < 2; ++o) {
    const MatmulOperandPresentation presentation = program.presentations[p][o];
    if (presentation == MatmulOperandPresentation::AS_IS) continue;
    std::vector<MatmulDim>* dims = a.leftInput == o ? &a.left : a.rightInputs[0] == o ? &a.rights[0] : nullptr;
    const size_t axis = presentation == MatmulOperandPresentation::COLUMN ? 1 : 0;
    if (dims == nullptr || dims->size() != 2 || (*dims)[axis].component != MatmulDim::K || (*dims)[axis].extent != 1)
      return which + "'s presented operand is not a unit-K view of its rank-1 original";
    dims->erase(dims->begin() + static_cast<std::ptrdiff_t>(axis));
  }
  const int toParent[2] = {program.bindings[p].left, program.bindings[p].right};
  for (int& input : c.operandInputs) input = toParent[input];
  a.leftInput = toParent[a.leftInput];
  a.rightInputs[0] = toParent[a.rightInputs[0]];
  part.slot.inputs = parent.inputs;
  return "";
}

// matmul_bp: two independent forward GEMMs (MatmulContract.h), each the very
// dispatch a forward matmul slot with the part's arguments produces, so its
// transposes, alpha, accumulator and admission are forward matmul's.
void describeMatmulBackward(RowDispatch& d, const KernelSpec* row) {
  d.kind = RowProgramKind::MATMUL;
  const SlotDescriptor& s = d.slot;
  MatmulBackwardProgram program;
  if (!describeMatmulBackwardProgram(s, program))
    return decline(d, program.reason);
  const std::string why = row->name + ": a backward pair contracts each part through its own forward GEMM "
                                      "dispatch (matmulParts)";
  d.matmul.reason = why;
  d.matmulProgram.error = why;
  d.matmulAddressing.reason = why;
  d.matmulStrides.reason = why;
  d.matmulMatrix.reason = why;
  d.matmulContraction.reason = why;
  for (int p = 0; p < 2; ++p) {
    if (program.bindings[p].output != p) return decline(d, row->name + ": backward part output is not its stage index");
    RowDispatch part;
    try {
      part = dispatchSlot(matmulBackwardPartSlot(s, program, p));
    } catch (const std::exception& e) {
      // A part whose central dispatch throws is a dispatch defect, never the row's native fallback: rethrown in
      // production, the census's answer inside a KernelSpecCensusProbeScope (CensusProbeScope.h).
      if (!kernelSpecCensusAbsorbsDefect()) throw;
      return decline(d, e.what());
    }
    if (part.kind != RowProgramKind::MATMUL || !part.hasProgram())
      return decline(d, row->name + (p == 0 ? " dLdx" : " dLdy") + " part: " + part.nativeReason);
    const std::string rebased = rebaseBackwardPart(part, s, program, p);
    if (!rebased.empty()) return decline(d, rebased);
    d.matmulParts.push_back(std::move(part));
  }
  bindTypes(d, d.matmulParts[0].compute, d.matmulParts[0].storage);
  d.scalars = d.matmulParts[0].scalars;
}

// xw_plus_b_bp's GEMM part (dLdx or dLdw) as the forward matmul slot native
// runs for it (describeMatmulComposedReduceProgram's synthetic "matmul"
// identity and arguments). `left`/`right` name the parent's input indices
// this part contracts; `output` names the parent's output index. Unlike
// matmulBackwardPartSlot, there is no rank-1 presentation case: x/w/gradOut/
// dLdx/dLdw are always rank 2 (describeMatmulComposedReduceProgram already
// declined every other rank).
SlotDescriptor xwPlusBGemmPartSlot(const SlotDescriptor& s, const SlotDescriptor& gemm, int left, int right,
                                   int output) {
  SlotDescriptor part = gemm;
  part.inputs = {s.inputs.at(static_cast<size_t>(left)), s.inputs.at(static_cast<size_t>(right))};
  part.outputs = {s.outputs.at(static_cast<size_t>(output))};
  part.device = s.device;
  part.device.mapExtentsFromShapeTable = false;
  part.opTraits = s.opTraits;
  return part;
}

// xw_plus_b_bp's dLdb REDUCE_SUM part, over the parent's gradOut input
// (`gradOutInput`), writing the parent's output 2 (dLdb).
SlotDescriptor xwPlusBReducePartSlot(const SlotDescriptor& s, const SlotDescriptor& reduceSlot, int gradOutInput) {
  SlotDescriptor part = reduceSlot;
  part.inputs = {s.inputs.at(static_cast<size_t>(gradOutInput))};
  part.outputs = {s.outputs.at(2)};
  part.device = s.device;
  part.device.mapExtentsFromShapeTable = false;
  part.opTraits = s.opTraits;
  return part;
}

// Moves a composed GEMM part onto the parent slot's operands -- the same
// remap rebaseBackwardPart applies for matmul_bp's parts, minus the rank-1
// presentation case xw_plus_b_bp's parts never take.
std::string rebaseComposedGemmPart(RowDispatch& part, const SlotDescriptor& parent, int leftParent, int rightParent) {
  MatmulContract& c = part.matmul;
  MatmulAddressing& a = part.matmulAddressing;
  if (c.arguments.operandLists || c.numParams != 0 || c.biasInput >= 0 || c.priorOutputInput >= 0 ||
      a.rightInputs.size() != 1 || !a.paramInputs.empty() || !part.runtimeState.empty() || !part.matmulParts.empty())
    return "xw_plus_b_bp GEMM part is not a plain GEMM";
  const int toParent[2] = {leftParent, rightParent};
  for (int& input : c.operandInputs) input = toParent[input];
  a.leftInput = toParent[a.leftInput];
  a.rightInputs[0] = toParent[a.rightInputs[0]];
  part.slot.inputs = parent.inputs;
  return "";
}

// Moves the dLdb REDUCE_SUM part onto the parent slot's operands: its one
// data source is rebased from the synthetic slot's own input 0 to the
// parent's real gradOut input, the same role rebaseComposedGemmPart's
// toParent remap plays for a GEMM part's operandInputs.
std::string rebaseComposedReducePart(RowDispatch& part, const SlotDescriptor& parent, int gradOutParent) {
  ReduceContract& c = part.reduce;
  // describeReduceFamily gives EVERY single-output REDUCE dispatch reduceOutputs == {reduce} (its
  // `d.reduceOutputs = {d.reduce}`), so a plain part holds exactly one entry; the earlier
  // `!reduceOutputs.empty()` guard therefore rejected every dLdb part and left xw_plus_b_bp with no
  // program on every lane. rebaseStagedReducePart states the same predicate. The rebased contract is
  // written back to that entry: RowDispatchTemplates.h's REDUCE member emission and
  // partTouchesScratch read reduceOutputs, never the singular `reduce`, once the dispatch is complete.
  if (c.dataSrcs.size() != 1 || c.axesFromInput || part.reduceOutputs.size() != 1 || !part.runtimeState.empty() ||
      !part.matmulParts.empty())
    return "xw_plus_b_bp dLdb part is not a plain single-input REDUCE_SUM";
  if (c.dataSrcs[0] != 0) return "xw_plus_b_bp dLdb part's data source is not its own single input";
  const int ownOutput = dispatchOutputOf(part, c.outSlot);
  if (ownOutput < 0) return "xw_plus_b_bp dLdb part's output slot names none of its own outputs";
  c.dataSrcs[0] = gradOutParent;
  part.slot.inputs = parent.inputs;
  // The outSlot is rebased with the inputs, keeping the part's own output ordinal (its slot.outputs is
  // unchanged; the member wiring maps that output to the parent's dLdb).
  c.outSlot = static_cast<int>(parent.inputs.size()) + ownOutput;
  part.reduceOutputs[0] = c;
  return "";
}

// xw_plus_b_bp (KernelSpec::matmulComposedReducePair): two independent
// forward GEMMs (dLdx, dLdw) plus one REDUCE_SUM (dLdb), each the very
// dispatch a forward "matmul" / "reduce_sum" slot with the part's own
// arguments produces -- describeMatmulBackward's pattern for matmul_bp,
// generalized to a mixed-kind, 3-part program. Input wiring (x=0, w=1, b=2,
// gradOut=3) and output wiring (dLdx=0, dLdw=1, dLdb=2) are xw_plus_b_bp's
// own fixed arity (KernelSpecOpTable.cpp's categoryRow({"xw_plus_b_bp",
// MATMUL, 4})), the same fixed wiring describeMatmulComposedReduceProgram
// already checked.
void describeXwPlusBBackward(RowDispatch& d, const KernelSpec* row) {
  d.kind = RowProgramKind::MATMUL;
  const SlotDescriptor& s = d.slot;
  MatmulComposedReduceProgram program;
  if (!describeMatmulComposedReduceProgram(s, program))
    return decline(d, program.reason);
  const std::string why = row->name + ": a composed-reduce program contracts each part through its own forward "
                                      "GEMM / REDUCE_SUM dispatch (matmulParts)";
  d.matmul.reason = why;
  d.matmulProgram.error = why;
  d.matmulAddressing.reason = why;
  d.matmulStrides.reason = why;
  d.matmulMatrix.reason = why;
  d.matmulContraction.reason = why;

  {
    RowDispatch part;
    try {
      part = dispatchSlot(xwPlusBGemmPartSlot(s, program.dLdxGemm, /*left=*/3, /*right=*/1, /*output=*/0));
    } catch (const std::exception& e) {
      if (!kernelSpecCensusAbsorbsDefect()) throw;
      return decline(d, e.what());
    }
    if (part.kind != RowProgramKind::MATMUL || !part.hasProgram())
      return decline(d, row->name + " dLdx part: " + part.nativeReason);
    const std::string rebased = rebaseComposedGemmPart(part, s, /*leftParent=*/3, /*rightParent=*/1);
    if (!rebased.empty()) return decline(d, rebased);
    d.matmulParts.push_back(std::move(part));
  }
  {
    RowDispatch part;
    try {
      part = dispatchSlot(xwPlusBGemmPartSlot(s, program.dLdwGemm, /*left=*/0, /*right=*/3, /*output=*/1));
    } catch (const std::exception& e) {
      if (!kernelSpecCensusAbsorbsDefect()) throw;
      return decline(d, e.what());
    }
    if (part.kind != RowProgramKind::MATMUL || !part.hasProgram())
      return decline(d, row->name + " dLdw part: " + part.nativeReason);
    const std::string rebased = rebaseComposedGemmPart(part, s, /*leftParent=*/0, /*rightParent=*/3);
    if (!rebased.empty()) return decline(d, rebased);
    d.matmulParts.push_back(std::move(part));
  }
  {
    RowDispatch part;
    try {
      part = dispatchSlot(xwPlusBReducePartSlot(s, program.dLdbReduce, /*gradOutInput=*/3));
    } catch (const std::exception& e) {
      if (!kernelSpecCensusAbsorbsDefect()) throw;
      return decline(d, e.what());
    }
    if (part.kind != RowProgramKind::REDUCE || !part.hasProgram())
      return decline(d, row->name + " dLdb part: " + part.nativeReason);
    const std::string rebased = rebaseComposedReducePart(part, s, /*gradOutParent=*/3);
    if (!rebased.empty()) return decline(d, rebased);
    d.matmulParts.push_back(std::move(part));
  }
  bindTypes(d, d.matmulParts[0].compute, d.matmulParts[0].storage);
  d.scalars = d.matmulParts[0].scalars;
}

// batched_gemm pair p as native computes it (helpers/cpu/batched_gemm.cpp's
// AccT loop; its batched BLAS path keeps the same reference-BLAS semantics):
// value = alpha == 0 ? +0 : alpha * acc (A and B are not read when alpha is
// zero), then value + beta * C when beta != 0, where C is the op's nullified
// output (+0). alpha and beta are read at RUN time from the op's alpha / beta
// arrays -- epilogue parameters INPUT(1) / INPUT(2), never baked scalars -- so
// a captured plan replays with the current values. An empty array is the BLAS
// default (1 / 0) and is not read at all. They apply in promote(AccT, their own
// dtype), as native's widened loop does: a DOUBLE alpha/beta over a 32-bit
// accumulator binds the epilogue to 64 bits (the dot product stays in AccT and
// widens exactly into the epilogue), and each lane then admits that compute type
// or declines it by its own f64 capability -- a scalar is never narrowed to the
// accumulator width.
MatmulProgram operandListPairProgram(bool readsAlpha, bool readsBeta, DataType accumulator, DataType alphaType,
                                     DataType betaType) {
  MatmulProgram program;
  program.numParams = (readsAlpha ? 1 : 0) + (readsBeta ? 1 : 0);
  program.epilogue = exprGraphOf([=](ExprGraph& g) {
    Expr value = g.input(0);
    int next = 1;
    if (readsAlpha) {
      const Expr alpha = g.input(next++);
      value = select(eq(alpha, g.c(0.0)), g.c(0.0), alpha * value);
    }
    if (readsBeta) {
      const Expr beta = g.input(next);
      value = select(eq(beta, g.c(0.0)), value, value + beta * g.c(0.0));
    }
    return value;
  });
  // A float accumulator at 32 bits or more (exactly FLOAT32 / DOUBLE) binds the epilogue to its held-as
  // width; an integer accumulator leaves the width to the lane.
  const ElementTypeInfo& accumulatorInfo = elementTypeInfo(accumulator);
  const bool boundCompute = accumulatorInfo.isFloat() && accumulatorInfo.storageBits >= 32;
  DataType epilogueType = boundCompute ? accumulator : DataType::UNKNOWN;
  if (boundCompute) {
    // widen to the widest float scalar the epilogue reads (DOUBLE over FLOAT32 -> DOUBLE); a narrower scalar
    // widens exactly
    const std::pair<bool, DataType> scalars[2] = {{readsAlpha, alphaType}, {readsBeta, betaType}};
    for (const auto& scalar : scalars) {
      if (!scalar.first) continue;
      const ElementTypeInfo& scalarInfo = elementTypeInfo(scalar.second);
      if (scalarInfo.isFloat() && scalarInfo.valueBits > elementTypeInfo(epilogueType).valueBits)
        epilogueType = scalar.second;
    }
  }
  program.enforceEpiloguePolicy(epilogueType);
  return program;
}

// The coordinates of the element an operand-list scalar array gives pair p:
// element 0 of a one-value array, element p (C order) of a per-pair one.
std::vector<MatmulDim> operandListScalarDims(const SlotOperand& values, int pair) {
  std::vector<MatmulDim> dims(values.shape.size());
  LongType flat = values.elements() == 1 ? 0 : static_cast<LongType>(pair);
  for (size_t i = values.shape.size(); i-- > 0;) {
    const LongType extent = std::max<LongType>(1, values.shape[i]);
    dims[i] = MatmulDim{MatmulDim::ZERO, 1, extent, flat % extent};
    flat /= extent;
  }
  return dims;
}

// ADR-0204 (f): a RowGraph GEMM node whose alpha (tArg 0) is element 0 of real input `alphaInput`, read at RUN time.
// `part` is the node's plain GEMM, dispatched at the walk's placeholder alpha 1 (an identity epilogue) and already
// rebased onto the parent's roles; the input becomes its epilogue parameter exactly as describeMatmulOperandList
// binds the forward batched_gemm's alpha -- operandListPairProgram's alpha == 0 ? +0 : alpha * acc, in promote(AccT,
// alpha's own type) -- so every lane reads it on the device and a captured plan replays the current value.
std::string attachInputScalarAlpha(RowDispatch& part, const SlotDescriptor& parent, int alphaInput) {
  if (alphaInput < 0 || static_cast<size_t>(alphaInput) >= parent.inputs.size())
    return "the GEMM node's run-time alpha names no real input of the row";
  const SlotOperand& alphas = parent.inputs[static_cast<size_t>(alphaInput)];
  if (alphas.elements() != 1)
    return "the GEMM node's run-time alpha holds " + std::to_string(alphas.elements()) + " elements, not one";
  MatmulContract& c = part.matmul;
  MatmulAddressing& a = part.matmulAddressing;
  if (c.numParams != 0 || c.biasInput >= 0 || c.priorOutputInput >= 0 || a.rightInputs.size() != 1 ||
      !a.paramInputs.empty() || !part.runtimeState.empty() || !part.matmulParts.empty())
    return "the GEMM node is not a plain GEMM a run-time alpha can scale";
  a.paramInputs.push_back(alphaInput);
  a.params.push_back(operandListScalarDims(alphas, 0));
  // describeMatmulOperandList's role order: the left operand, the epilogue parameters, the right operand.
  c.operandInputs = {a.leftInput, alphaInput, a.rightInputs[0]};
  c.program = operandListPairProgram(true, false, c.accumulatorType, alphas.type, DataType::UNKNOWN);
  if (!c.program.ok()) return c.program.error;
  c.numParams = c.program.numParams;
  part.matmulProgram = c.program;
  a.epilogueParams = part.matmulProgram.epilogueParams();
  return "";
}

// batched_gemm (MatmulArgSpec::operandLists): one forward-GEMM part per pair,
// stage p writing slot output p (RowDispatch::matmulParts), so every lane that
// runs a plain GEMM runs the list with no emitter of its own. Part p is the
// dispatch a forward "matmul" slot over (A_p, B_p) with the list's transposes
// produces, rebased onto THIS slot's inputs, with operandListPairProgram as its
// epilogue and the alpha / beta arrays as its epilogue parameters. The parent
// keeps its operand-list contract, which CONTRACT_LIST/1 projects for a lane
// that maps the whole list onto one batched primitive.
void describeMatmulOperandList(RowDispatch& d) {
  const SlotDescriptor& s = d.slot;
  const MatmulContract& c = d.matmul;
  const KernelSpec* gemmRow = KernelSpecRegistry::getInstance().find("matmul");
  if (gemmRow == nullptr)
    return decline(d, s.opName + ": an operand list runs one 'matmul' part per pair, and no 'matmul' row is registered");
  const int pairs = c.listPairs();
  if (pairs < 1 || c.rightInputs.size() != static_cast<size_t>(pairs) || s.outputs.size() != static_cast<size_t>(pairs) ||
      c.alphaInput < 0 || c.betaInput < 0 || static_cast<size_t>(std::max(c.alphaInput, c.betaInput)) >= s.inputs.size())
    return decline(d, s.opName + ": the operand list does not wire alpha, beta, p left, p right and p results");
  const SlotOperand& alphas = s.inputs[static_cast<size_t>(c.alphaInput)];
  const SlotOperand& betas = s.inputs[static_cast<size_t>(c.betaInput)];
  for (const SlotOperand* values : {&alphas, &betas}) {
    const LongType count = values->empty() ? 0 : values->elements();
    if (count > 1 && count != pairs)
      return decline(d, s.opName + ": " + (values == &alphas ? "alpha" : "beta") +
                            " must hold one value or one value per pair (" + std::to_string(pairs) + "), got " +
                            std::to_string(count));
  }
  const bool readsAlpha = !alphas.empty(), readsBeta = !betas.empty();
  for (int p = 0; p < pairs; ++p) {
    const std::string which = s.opName + " pair " + std::to_string(p);
    SlotDescriptor gemm;
    gemm.opHash = gemmRow->descriptorHash;
    gemm.opName = gemmRow->name;
    gemm.legacyFamily = gemmRow->legacyFamily;
    gemm.legacyOpNum = gemmRow->legacyOpNum;
    gemm.iArgs = {c.transposeA ? 1 : 0, c.transposeB ? 1 : 0, 0};
    gemm.inputs = {s.inputs.at(static_cast<size_t>(c.leftInputs[static_cast<size_t>(p)])),
                   s.inputs.at(static_cast<size_t>(c.rightInputs[static_cast<size_t>(p)]))};
    gemm.outputs = {s.outputs[static_cast<size_t>(p)]};
    gemm.device = s.device;
    gemm.device.mapExtentsFromShapeTable = false;
    gemm.opTraits = s.opTraits;
    RowDispatch part;
    try {
      part = dispatchSlot(gemm);
    } catch (const std::exception& e) {
      if (!kernelSpecCensusAbsorbsDefect()) throw;
      return decline(d, which + ": " + e.what());
    }
    if (part.kind != RowProgramKind::MATMUL || !part.hasProgram()) return decline(d, which + ": " + part.nativeReason);
    MatmulContract& pc = part.matmul;
    MatmulAddressing& a = part.matmulAddressing;
    if (pc.numParams != 0 || pc.biasInput >= 0 || pc.priorOutputInput >= 0 || pc.operandInputs.size() != 2 ||
        a.rightInputs.size() != 1 || !a.paramInputs.empty() || !part.runtimeState.empty() || !part.matmulParts.empty())
      return decline(d, which + " is not a plain GEMM");
    const int toParent[2] = {c.leftInputs[static_cast<size_t>(p)], c.rightInputs[static_cast<size_t>(p)]};
    a.leftInput = toParent[a.leftInput];
    a.rightInputs[0] = toParent[a.rightInputs[0]];
    std::vector<int> roles{a.leftInput};
    if (readsAlpha) {
      a.paramInputs.push_back(c.alphaInput);
      a.params.push_back(operandListScalarDims(alphas, p));
      roles.push_back(c.alphaInput);
    }
    if (readsBeta) {
      a.paramInputs.push_back(c.betaInput);
      a.params.push_back(operandListScalarDims(betas, p));
      roles.push_back(c.betaInput);
    }
    roles.push_back(a.rightInputs[0]);
    pc.operandInputs = roles;
    pc.program = operandListPairProgram(readsAlpha, readsBeta, pc.accumulatorType, alphas.type, betas.type);
    if (!pc.program.ok()) return decline(d, which + ": " + pc.program.error);
    pc.numParams = pc.program.numParams;
    part.matmulProgram = pc.program;
    a.epilogueParams = part.matmulProgram.epilogueParams();
    part.slot.inputs = s.inputs;
    d.matmulParts.push_back(std::move(part));
  }
  bindTypes(d, d.matmulParts[0].compute, d.matmulParts[0].storage);
  d.scalars = d.matmulParts[0].scalars;
}

// The GEMM part of a RowGraph "matmul" node (RowDispatchSelect.cpp's
// describeRowGraph pass 2), built from the node's own resolved row-call
// slot: turns an already-resolved "matmul" call descriptor (its real iArgs =
// [transLeft, transRight, transOut] and tArgs = [alpha], as
// RowGraphLoweringPolicy::call/resolveRowCallShape built it for this
// RowGraph GEMM node, during the walk) into a dispatched RowDispatch part.
// Never re-derives or drops any of `gemm`'s args -- describeMatmulContract
// (MatmulContract.cpp) is the one place that interprets transOut/alpha.
RowDispatch stagedGemmPartFromCall(const SlotDescriptor& parent, const SlotDescriptor& gemm,
                                   const SlotOperand& left, const SlotOperand& right, const SlotOperand& output,
                                   std::string& reason) {
  SlotDescriptor part = gemm;
  part.inputs = {left, right};
  part.outputs = {output};
  part.device = parent.device;
  part.device.mapExtentsFromShapeTable = false;
  part.opTraits = parent.opTraits;
  try {
    return dispatchSlot(part);
  } catch (const std::exception& e) {
    reason = e.what();
    return RowDispatch{};
  }
}

// Rebases a stagedGemmPartFromCall result onto the parent row's real operand
// numbering: `leftRole`/`rightRole` are each either a parent real input
// index (rebaseComposedGemmPart's own toParent remap) or a scratch ordinal
// already encoded via matmulScratchEncode (RowDispatch.h's extended-index
// convention) -- the caller's job, since only it knows which source fed
// `left`/`right` when it called stagedGemmPartFromCall. `outputScratch`
// redirects the part's own GEMM write onto a plan-owned scratch slot (>= 0),
// or leaves it at MatmulAddressing's own "real output" sentinel (-1) when a
// RowGraph node's own result IS one of the row's real outputs
// (describeRowGraph pass 2, ADR-0156 v3): the caller then sets
// MatmulAddressing::outputIndex itself, since `stage.part`'s own sequence
// position among this row's matmulParts is never guaranteed to equal the
// real output index a RowGraph node declares.
std::string rebaseStagedGemmPart(RowDispatch& part, const SlotDescriptor& parent, int leftRole, int rightRole,
                                 int outputScratch) {
  MatmulContract& c = part.matmul;
  MatmulAddressing& a = part.matmulAddressing;
  if (c.arguments.operandLists || c.numParams != 0 || c.biasInput >= 0 || c.priorOutputInput >= 0 ||
      a.rightInputs.size() != 1 || !a.paramInputs.empty() || !part.runtimeState.empty() || !part.matmulParts.empty())
    return "a staged GEMM part is not a plain GEMM";
  const SlotOperand leftOperand = part.slot.inputs.at(0);
  const SlotOperand rightOperand = part.slot.inputs.at(1);
  // A real-input role is emitted through the parent's own operand (its shape,
  // strides and runtime stride arguments), so the part must have been admitted
  // against exactly that operand. A reshaped view of a real input is staged
  // into scratch first (a SCALE combine with leftIsRealInput), never passed here.
  const auto realRoleMismatch = [&](int role, const SlotOperand& operand) {
    if (role >= static_cast<int>(parent.inputs.size())) return false;
    const SlotOperand& real = parent.inputs.at(static_cast<size_t>(role));
    return operand.shape != real.shape || operand.strides != real.strides || operand.type != real.type;
  };
  if (realRoleMismatch(leftRole, leftOperand) || realRoleMismatch(rightRole, rightOperand))
    return "a staged GEMM part reads a real input through a view the parent does not bind; stage the view into "
           "scratch first";
  const int toRole[2] = {leftRole, rightRole};
  for (int& input : c.operandInputs) input = toRole[input];
  a.leftInput = toRole[a.leftInput];
  a.rightInputs[0] = toRole[a.rightInputs[0]];
  a.outputScratch = outputScratch;
  part.slot.inputs = parent.inputs;
  const auto place = [&](int role, const SlotOperand& operand) {
    if (role < static_cast<int>(parent.inputs.size())) return;  // a real parent input, already in place
    const size_t index = static_cast<size_t>(role);
    if (part.slot.inputs.size() <= index) part.slot.inputs.resize(index + 1);
    part.slot.inputs[index] = operand;
  };
  place(leftRole, leftOperand);
  place(rightRole, rightOperand);
  return "";
}

// A staged row's dense copy of a source -- a real input or an earlier node's
// scratch -- into a destination -- scratch, or (ADR-0156 v3) a real output
// directly, when nothing later reads that value from scratch -- in the
// source's own logical C order, whatever its strides: the one way a part
// reads a real input through another shape (lokr's lokrC as a [F,1] column
// or [1,F] row, since rebaseStagedGemmPart binds a real-input role only as
// the parent's own operand), or a RowGraph alias/copy node writes through
// (ADR-0156's "reshape" row, impl/RowGraph.cpp).
MatmulScratchCombine stagedRealInputCopy(int source, bool sourceIsRealInput, int dest, bool destIsRealOutput,
                                          LongType elements) {
  MatmulScratchCombine copy;
  copy.op = MatmulScratchCombine::Op::SCALE;
  copy.left = source;
  copy.right = source;
  copy.rightScale = 1.0;
  copy.output = destIsRealOutput ? dest : matmulCombineScratchEncode(dest);
  copy.elements = elements;
  copy.leftIsRealInput = sourceIsRealInput;
  return copy;
}

// A staged MATMUL row's own scratch-sourced REDUCE-kind member stage:
// dispatchSlot over a synthetic slot carrying THIS NODE'S OWN row identity
// (`reduceCall`, built by resolveRowCallShape/rowCallSlot the same way
// `nodeCalls[i]` already is for every family -- ADR-0156 v3), generalized
// exactly like stagedGemmPartFromCall so `input` may be either the
// parent's own real operand or a plan-owned scratch intermediate's
// synthetic operand (matmulScratchOperand). Dispatching through the node's
// own identity, rather than always a synthetic "reduce_sum" slot
// (reduceSumAxisKeepDimsSyntheticSlot -- MatmulContract.h's thin
// reduce_sum-only wrapper, still used by xwPlusBReducePartSlot's own
// reduceSumAxis0KeepDimsSyntheticSlot, just no longer by this function),
// lets dispatchSlot's own, already-correct describeReduceContract resolve
// THAT row's own monoid/accumulator/post-process (ReduceContract.h) --
// never assumed sum here. `output` is the part's own result shape; the
// caller redirects both ends onto scratch via rebaseStagedReducePart, the
// same two-step dispatch-then-rebase every composed GEMM part in this file
// already takes.
RowDispatch stagedReducePart(const SlotDescriptor& parent, const SlotDescriptor& reduceCall,
                             const SlotOperand& input, const SlotOperand& output, std::string& reason) {
  SlotDescriptor part = reduceCall;
  part.inputs = {input};
  part.outputs = {output};
  part.device = parent.device;
  part.device.mapExtentsFromShapeTable = false;
  part.opTraits = parent.opTraits;
  try {
    return dispatchSlot(part);
  } catch (const std::exception& e) {
    reason = e.what();
    return RowDispatch{};
  }
}

// Rebases a stagedReducePart result onto the parent row's scratch pool at
// both ends: `srcRole` is either a parent real input index or a scratch
// ordinal already encoded via matmulScratchEncode (the identical
// EXTENDED-INDEX convention rebaseStagedGemmPart's leftRole/rightRole already
// use), and `outputScratch` is either a plain scratch ordinal or
// ReduceContract::outputScratch's own "real output" sentinel (-1, left as-is
// when a RowGraph node's own result IS one of the row's real outputs --
// describeRowGraph pass 2, ADR-0156 v3): the caller then names that real
// output through MatmulAddressing::outputIndex, exactly as rebaseStagedGemmPart's
// caller does for a direct-output GEMM. outSlot is rebased here with the inputs
// and always names the part's own output 0 (rebaseComposedReducePart's rule). `reduce`
// AND `reduceOutputs.front()` are both rebased in lockstep: RowDispatchStages.cpp's
// partTouchesScratch/scratchOrdinalsOf and RowDispatchTemplates.h's REDUCE-kind
// member emission both read `reduceOutputs` (RowDispatchSelect.cpp:1282's own
// `d.reduceOutputs = {d.reduce}` construction, made before this rebase runs),
// never the singular `reduce` field, once a REDUCE-kind dispatch is complete.
// UNLIKE rebaseStagedGemmPart's `place()`, this never appends a synthetic
// SlotOperand past `parent.inputs.size()`: RowDispatchTemplates.h's REDUCE
// emission (the `case RowProgramKind::REDUCE:` block reached once
// emitMemberStage recurses into `*part`) never dereferences `d.slot.inputs`
// for a scratch dataSrcs entry -- it reads `contract.inputShapes` (baked at
// describe time, already correct) and resolves scratch-vs-real purely from
// `matmulOperandIsScratch(src, d.slot.inputs.size())`. That re-derives
// `realInputs` from `part.slot.inputs.size()` AT EMISSION, so it must stay
// exactly `parent.inputs.size()` (the SAME `realInputs` the caller encoded
// `srcRole` with via matmulScratchEncode) -- padding it, the way a GEMM
// part's `place()` does for its own (pre-resolved-before-recursion,
// MatmulAddressing-driven) roles, would silently shift the scratch/real
// threshold and misdecode every scratch dataSrcs entry.
std::string rebaseStagedReducePart(RowDispatch& part, const SlotDescriptor& parent, int srcRole, int outputScratch) {
  if (part.reduce.dataSrcs.size() != 1 || part.reduce.axesFromInput || part.reduceOutputs.size() != 1 ||
      !part.runtimeState.empty() || !part.matmulParts.empty())
    return "a staged REDUCE_SUM member part is not a plain single-input REDUCE_SUM";
  if (part.reduce.dataSrcs[0] != 0) return "a staged REDUCE_SUM member part's data source is not its own single input";
  // Read in the part's own one-input numbering, before slot.inputs is rebased below.
  const int ownOutput = dispatchOutputOf(part, part.reduce.outSlot);
  if (ownOutput < 0) return "a staged REDUCE member part's output slot names none of its own outputs";
  part.reduce.dataSrcs[0] = srcRole;
  part.reduce.outputScratch = outputScratch;
  // The outSlot is rebased with the inputs, keeping the part's own output ordinal: RowDispatchTemplates.h's
  // REDUCE emission resolves it through dispatchOutputOf(part, outSlot) to the part's own output 0, which the
  // member wiring (own.outputs, named by MatmulAddressing::outputIndex) maps to the parent's real output.
  part.reduce.outSlot = static_cast<int>(parent.inputs.size()) + ownOutput;
  part.reduceOutputs[0] = part.reduce;
  part.slot.inputs = parent.inputs;
  return "";
}

// A RowGraph row-call node's staged part (ADR-0156 4a): dispatchSlot over a
// synthetic slot of the called row (rowCallSlot), against the node's own
// operands -- a real input's own SlotOperand or an earlier node's dense
// scratch operand -- and `output`, the row's own result (rowCallOutputs). The
// part keeps its own operand numbering: `roles` names the parent role each
// operand reads (RowDispatch::partInputRoles) and `outputScratch` the scratch
// its output 0 is written to. A multi-result node's part (ADR-0184 D2) also
// names its results 1..R-1: `moreOutputs` their operands and `moreSinks`
// where each is written (RowDispatch::partMoreResultSinks). Its program is
// never rewritten.
// The called row's own slot for a RowGraph row-call node: the row (rowCallSlot), the node's resolved arguments,
// its operands and its results (one per node result, ADR-0184 D2), on `device`. False, with `reason`, when the
// row does not resolve.
bool rowCallDescriptor(const DeviceProfile& device, const RowGraphNode& node, const std::vector<LongType>& iArgs,
                       const std::vector<double>& tArgs, const std::vector<bool>& bArgs,
                       const std::vector<SlotOperand>& operands, const std::vector<SlotOperand>& outputs,
                       SlotDescriptor& slot, std::string& reason) {
  slot = SlotDescriptor{};
  if (!rowCallSlot(node.rowName, iArgs, tArgs, bArgs, slot, reason)) return false;
  slot.inputs = operands;
  slot.outputs = outputs;
  slot.device = device;
  return true;
}

// ADR-0194 BOUND_WORDS inside a RowGraph: a row-call node's tArgs are resolved by the walk from the node's own
// ArgBindings (rec.tArgs), and the execution's live tArgs are the PARENT row's (fused_norm_quantize's epsilon, ...),
// so a word staged from them (boundWordBytes) would read the parent's arguments. A bound whose binding is a graph
// LITERAL (ArgBinding::literal; typeMaximumOfOutput too, which rowGraphBindOperandTypes binds to a LITERAL before
// the walk) is a constant of the composite program: each such BOUND_WORDS input is restated as the literal fill it
// already holds (bindKernelExprTArgInputs: a value input's constant is its word's value, a compare input's constant
// its compare word's) and the part's runtime state cleared, so compilationIArgRule projects no bound (boundTArgs = 0)
// and the constants stay in the part's identity. A bound bound to anything else -- a live parent tArg
// (ArgBinding::parentTArg) above all -- varies per execution and needs a per-part stager that does not exist: the
// part is declined with its typed reason (coordinator ruling 3e999c05). A part with any other runtime state is left
// as it is; the caller's single-program check declines it.
static std::string bakeRowCallBoundWords(const RowGraphNode& node, RowDispatch& part) {
  bool onlyWords = !part.runtimeState.empty() && part.runtimeStateContents.size() == part.runtimeState.size();
  size_t words = 0;
  for (const RuntimeStateContent content : part.runtimeStateContents) {
    onlyWords = onlyWords && content == RuntimeStateContent::BOUND_WORDS;
    if (content == RuntimeStateContent::BOUND_WORDS) ++words;
  }
  if (!onlyWords) return "";
  if (part.kind != RowProgramKind::MAP) return "a BOUND_WORDS operand outside a MAP program";
  // A value and a compare word per bound: the leading words / 2 tArgs are the bounds (boundWordTArgCount's rule).
  const size_t bounds = words / 2;
  for (size_t k = 0; k < bounds; ++k) {
    const std::string which = "BOUND_WORDS bound " + std::to_string(k);
    if (k >= node.tArgs.size()) return which + " has no graph binding that proves it a constant of the composite";
    const ArgBinding::Kind kind = node.tArgs[k].kind;
    if (kind == ArgBinding::Kind::PARENT_TARG)
      return which + " reads a live parent tArg (ArgBinding::parentTArg): a per-part BOUND_WORDS stager does not exist"
                     " yet, so the part is not baked (ADR-0194)";
    if (kind != ArgBinding::Kind::LITERAL)
      return which + " is not a graph literal, so it is no constant of the composite program (ADR-0194)";
  }
  for (KernelExprMapInput& input : part.map.inputs) {
    if (input.boundWord < 0) continue;
    if (!input.bound) return "a BOUND_WORDS word that is not a bound tArg input";
    input.boundWord = -1;
    input.stream = 0;
    input.read = KernelExprRead();
    input.shape.clear();
    input.shapeKnown = false;
  }
  part.runtimeState.clear();
  part.runtimeStateContents.clear();
  return "";
}

// ADR-0194, ruling a6ef380a: the runtime state a row-call part may carry. A part runs inside its composite's one
// kernel and binds no runtime operand of its own.
// - A SHAPE_TABLE whose argument words are plan-fixed SCALAR_INTEGRAL values is accepted. Plan-fixed means the
//   extents of the part's own operands, or arguments its node binds to a graph literal, a shape or a dtype.
// - That table rides the composite's own SHAPE_TABLE: describeRowGraphNodes hoists the part's sources after every
//   earlier part's, each evaluated against the part's own slot (integralScalarValues), and the part's stage reads them
//   at its base (PartArgumentScope). The part's own operand is then dropped.
// - An iArg its node binds raw to the composite's own iArg (ArgBinding::parentIArg, no boolToInt) is a value of each
//   execution. The composite stages it as a source of its own: describeRowGraphNodes hoists that source with part -1
//   over the composite's iArg (RowCallParentSource), so the one SHAPE_TABLE reads the live argument every execution
//   (integralScalarValues) and the part still reads the word at its base. A caller that collects no such sources
//   (parentSources == nullptr) keeps the refusal.
// - Anything else is a value of each execution that the composite would have to stage per part. It is refused here,
//   typed by kind.
// BOUND_WORDS literals were already restated as the part's constants (bakeRowCallBoundWords).
static const char* runtimeStateContentLabel(RuntimeStateContent content) {
  switch (content) {
    case RuntimeStateContent::GENERATOR: return "GENERATOR";
    case RuntimeStateContent::STEP_SEED: return "STEP_SEED";
    case RuntimeStateContent::GENERATED_OFFSET: return "GENERATED_OFFSET";
    case RuntimeStateContent::SHAPE_TABLE: return "SHAPE_TABLE";
    case RuntimeStateContent::BOUND_WORDS: return "BOUND_WORDS";
    case RuntimeStateContent::TOKEN_PARAMS: return "TOKEN_PARAMS";
    default: return "runtime-state";
  }
}

static bool rowCallBindingIsPlanFixed(const ArgBinding& binding) {
  return binding.kind == ArgBinding::Kind::LITERAL || binding.kind == ArgBinding::Kind::SHAPE ||
         binding.kind == ArgBinding::Kind::DTYPE;
}

// One SCALAR_INTEGRAL source of a row-call part that reads the composite's own iArg (see above): the source's index in
// the part's integralScalarSources, the composite's iArg ordinal, and the binding's fallback for a call that omits it.
struct RowCallParentSource {
  size_t source = 0;
  int parentIArg = 0;
  LongType fallback = 0;
};

static std::string rowCallPartStateRejection(const RowGraphNode& node, RowDispatch& part,
                                             std::vector<RowCallParentSource>* parentSources) {
  if (!part.matmulParts.empty())
    return "the row is itself a staged composite (its program has parts), which a row-call part does not nest";
  if (part.runtimeState.empty()) return "";
  size_t shapeTables = 0;
  size_t generators = 0;
  for (size_t state = 0; state < part.runtimeState.size(); ++state) {
    const RuntimeStateContent content = runtimeStateContent(part, state);
    if (content == RuntimeStateContent::SHAPE_TABLE) {
      ++shapeTables;
    } else if (content == RuntimeStateContent::GENERATOR) {
      ++generators;
    } else {
      return std::string("its program carries a ") + runtimeStateContentLabel(content) +
             " operand, a value of each execution the composite stages for no part (ADR-0194)";
    }
  }
  if (shapeTables > 1) return "its program carries more than one SHAPE_TABLE operand";
  if (generators > 1) return "its program carries more than one GENERATOR operand";
  if (shapeTables == 1) {
    if (!part.shapeTableIArgs.empty())
      return "its program reads size arguments (shapeTableIArgs) from its own SHAPE_TABLE, whose words the composite's "
             "table does not carry";
    if (part.mapReadsShapeTableExtents)
      return "its program reads its extents from its own SHAPE_TABLE records, which name the part's operands and not "
             "the composite kernel's";
    std::vector<RowCallParentSource> found;
    for (size_t at = 0; at < part.integralScalarSources.size(); ++at) {
      const RowDispatch::IntegralScalarSource& source = part.integralScalarSources[at];
      if (source.op == ExprOp::INPUT_EXTENT) continue;
      if (source.op != ExprOp::ARG_PARAM)
        return std::string("a SCALAR_INTEGRAL source names ") + exprOpName(source.op) + ", which is no call value";
      // A window value reads every iArg of the call; any other argument value reads its own iArg or bArg.
      const bool window = exprArgSourceIsSliceWindow(source.selector);
      const bool bArg = static_cast<ExprArgSource>(source.selector) == ExprArgSource::BARG;
      const std::vector<ArgBinding>& bindings = bArg ? node.bArgs : node.iArgs;
      for (size_t k = 0; k < bindings.size(); ++k) {
        if (!window && static_cast<int32_t>(k) != source.ordinal) continue;
        if (rowCallBindingIsPlanFixed(bindings[k])) continue;
        // The composite's own iArg, read as it is: the composite stages the source from its live arguments.
        if (parentSources != nullptr && !window && !bArg && bindings[k].kind == ArgBinding::Kind::PARENT_IARG &&
            !bindings[k].boolToInt && bindings[k].parentIndex >= 0) {
          found.push_back(RowCallParentSource{at, bindings[k].parentIndex, bindings[k].defaultInt});
          continue;
        }
        return std::string("a SCALAR_INTEGRAL source reads ") + (bArg ? "bArg " : "iArg ") + std::to_string(k) +
               ", which the node binds to a value of the composite's execution (not a literal, shape or dtype, nor the "
               "composite's own iArg read as it is): a per-part stager for it does not exist (ADR-0194)";
      }
    }
    if (parentSources != nullptr) *parentSources = std::move(found);
  }
  // SHAPE_TABLE words ride the composite's own SHAPE_TABLE (describeRowGraphNodes); strip SHAPE_TABLE entries from the
  // part while keeping any single GENERATOR operand so the part's RandomStageHooks still sees its generator input.
  std::vector<SlotOperand> keptState;
  std::vector<RuntimeStateContent> keptContents;
  for (size_t state = 0; state < part.runtimeState.size(); ++state) {
    const RuntimeStateContent content = runtimeStateContent(part, state);
    if (content == RuntimeStateContent::SHAPE_TABLE) continue;
    keptState.push_back(part.runtimeState[state]);
    keptContents.push_back(content);
  }
  part.runtimeState = std::move(keptState);
  part.runtimeStateContents = std::move(keptContents);
  return "";
}

RowDispatch stagedRowCallPart(const SlotDescriptor& parent, const RowGraphNode& node, const std::vector<LongType>& iArgs,
                              const std::vector<double>& tArgs, const std::vector<bool>& bArgs,
                              const std::vector<SlotOperand>& operands, const SlotOperand& output,
                              const std::vector<int>& roles, int outputScratch, std::string& reason,
                              const std::vector<SlotOperand>& moreOutputs = {},
                              const std::vector<RowDispatch::PartResultSink>& moreSinks = {},
                              std::vector<RowCallParentSource>* parentSources = nullptr) {
  if (parentSources != nullptr) parentSources->clear();
  if (moreOutputs.size() != moreSinks.size()) {
    reason = node.rowName + ": a multi-result part names " + std::to_string(moreOutputs.size()) +
             " later result operands but " + std::to_string(moreSinks.size()) + " sinks";
    return RowDispatch{};
  }
  std::vector<SlotOperand> outputs{output};
  outputs.insert(outputs.end(), moreOutputs.begin(), moreOutputs.end());
  // Nested parts inside a ROW_GRAPH share the composite kernel's operands and
  // never carry their own SHAPE_TABLE extent records (rowCallPartStateRejection).
  SlotDescriptor slot;
  if (!rowCallDescriptor(parent.device, node, iArgs, tArgs, bArgs, operands, outputs, slot, reason))
    return RowDispatch{};
  slot.device.mapExtentsFromShapeTable = false;
  // The part's slot is the called row's own call: an operand holds the quantized storage THAT row declares
  // (MatmulArgSpec::packedWeightFormatIArg, input 1, from the node's own iArgs -- RowDispatchDescribe.cpp's
  // applyDeclaredQuantFormats rule), never the parent's tag. The parent tags its packed operand with the format a
  // contraction would read; a block-decode row (ggml_dequantize) reads the container bytes and decodes them itself.
  const KernelSpec* called = KernelSpecRegistry::getInstance().find(node.rowName);
  const int formatIArg = called != nullptr ? called->matmulArgs.packedWeightFormatIArg : -1;
  for (size_t i = 0; i < slot.inputs.size(); ++i)
    slot.inputs[i].quantFormat = i == 1 && formatIArg >= 0 && static_cast<size_t>(formatIArg) < iArgs.size()
                                     ? quantFormatOfGgml(iArgs[static_cast<size_t>(formatIArg)])
                                     : QuantFormat::NONE;
  RowDispatch part;
  try {
    part = dispatchSlot(slot);
  } catch (const std::exception& e) {
    reason = e.what();
    return RowDispatch{};
  }
  if (part.kind == RowProgramKind::NATIVE || !part.hasProgram()) {
    reason = part.nativeReason.empty() ? node.rowName + " has no central program at the node's operands"
                                       : part.nativeReason;
    return RowDispatch{};
  }
  const std::string baked = bakeRowCallBoundWords(node, part);
  if (!baked.empty()) {
    reason = node.rowName + ": " + baked;
    return RowDispatch{};
  }
  const std::string unstaged = rowCallPartStateRejection(node, part, parentSources);
  if (!unstaged.empty()) {
    reason = node.rowName + ": a row-call part cannot carry its runtime state: " + unstaged;
    return RowDispatch{};
  }
  if (part.slot.outputs.size() != outputs.size()) {
    if (parentSources != nullptr) parentSources->clear();
    reason = node.rowName + ": the row's program writes " + std::to_string(part.slot.outputs.size()) +
             " results, the node declares " + std::to_string(outputs.size());
    return RowDispatch{};
  }
  part.partInputRoles = roles;
  part.partOutputScratch = outputScratch;
  part.partMoreResultSinks = moreSinks;
  return part;
}

// lora_matmul [input, weight, loraA, loraB] -> output: ADR-0156
// composite-row-program, v3 -- ported onto kLoraMatmulGraph/describeRowGraph
// (RowGraph.h/.cpp, impl/RowGraph.cpp). This row has no hand-written
// `describe*` function in this file; its lane program is entirely the
// RowGraph DATA RowDispatchSelect.cpp's dispatch tail (describeMatmul,
// below) hands to describeRowGraph.

// lora_matmul_bp [input, weight, loraA, loraB, dLdOut] -> [dLdInput,
// dLdWeight, dLdLoraA, dLdLoraB]: ADR-0156 composite-row-program, v3 --
// ported onto kLoraMatmulBackwardGraph/describeRowGraph the same way.

// loha_matmul [input, weight, lohaA1, lohaB1, lohaA2, lohaB2] -> output:
// ADR-0156 composite-row-program, v3 -- ported onto kLohaMatmulGraph/
// describeRowGraph the same way.

// loha_matmul_bp [input, weight, lohaA1, lohaB1, lohaA2, lohaB2, dLdOut] ->
// [dLdInput, dLdWeight, dLdLohaA1, dLdLohaB1, dLdLohaA2, dLdLohaB2]: ADR-0156
// composite-row-program, v3 -- ported onto kLohaMatmulBackwardGraph/
// describeRowGraph. Its node declaration order (impl/RowGraph.cpp) is a
// valid dependency order (every node reads only real inputs or an earlier
// node), the only thing describeRowGraph's own scratch-ordinal assignment
// (by node position) requires.

// lokr_matmul, lokr_matmul_bp, matmul_bp_bp and dora_matmul_bp: ADR-0156
// composite-row-program, v3 -- kLokrMatmulGraph, kLokrMatmulBackwardGraph,
// kMatmulBpBpGraph and kDoraMatmulBackwardGraph through describeRowGraph
// the same way; no row in this family has a hand-written describer.

void describeMatmul(RowDispatch& d, const KernelSpec* row) {
  // A row with a declarative RowGraph never reaches here: selectProgram
  // routes it to describeRowGraph first (ADR-0156).
  if (row->matmulBackwardPair) {
    const SlotDescriptor& s = d.slot;
    if (s.inputs.size() == 3 && s.outputs.size() == 2 && s.inputs[0].shape.size() == 1 &&
        s.inputs[1].shape.size() == 1 && s.inputs[2].shape.empty() &&
        s.inputs[0].shape == s.inputs[1].shape && s.outputs[0].shape == s.inputs[0].shape &&
        s.outputs[1].shape == s.inputs[1].shape && s.inputs[0].type == s.inputs[1].type &&
        s.inputs[0].type == s.inputs[2].type && s.outputs[0].type == s.inputs[0].type &&
        s.outputs[1].type == s.inputs[0].type && (s.iArgs.size() < 4 || s.iArgs[3] == 0)) {
      const double alpha = s.tArgs.empty() ? 1.0 : s.tArgs[0];
      KernelSpec resolved = *row;
      resolved.category = KernelCategory::BINARY_ELEMENTWISE;
      resolved.matmulBackwardPair = false;
      resolved.numInputs = 3;
      resolved.indexSpaceInput = 0;
      resolved.scalars.clear();
      resolved.iArgDefaults.clear();
      resolved.signatures.clear();
      KernelTypeSignature sig;
      sig.inputs = {KDT_FLOAT_TYPES, KDT_FLOAT_TYPES, KDT_FLOAT_TYPES};
      sig.output = KDT_FLOAT_TYPES;
      sig.sameInputTypes = true;
      sig.compute = KernelComputeType::NATIVE_FLOAT;
      sig.bodyDescribes = true;
      resolved.signatures.push_back(std::move(sig));
      resolved.body = ExprGraph();
      ExprGraph& g = resolved.body;
      Expr dx = g.input(2) * g.input(1);
      Expr dy = g.input(2) * g.input(0);
      if (alpha != 1.0) {
        const Expr a = g.c(alpha);
        dx = dx * a;
        dy = dy * a;
      }
      g.setRoot(dx);
      g.addOutput(dy);
      resolved.hasBody = true;
      resolved.outputs = {KernelOutputSpec{0, false}, KernelOutputSpec{1, false}};
      const std::string key = alpha == 1.0 ? "dot_bp" : ("dot_bp:" + std::to_string(alpha));
      const KernelSpec* interned = internProgramSpec(spellKey(row, key), resolved);
      return describeMap(d, interned);
    }
    return describeMatmulBackward(d, row);
  }
  if (row->matmulComposedReducePair) return describeXwPlusBBackward(d, row);
  const SlotDescriptor& s = d.slot;
  d.kind = RowProgramKind::MATMUL;
  // The dispatcher walks the program's epilogue ExprGraph through the
  // templates (alpha / beta / bias are MAP tokens over the CONTRACT result)
  // and EXPANDs the K-loop serially when the contract is SERIAL_FMA
  // (dispatchExpandsContract), so both capabilities hold for every lane.
  d.matmul = describeMatmulContract(s, inputTypesOf(s), outputTypeOf(s),
                                    MatmulLaneCapabilities::SERIAL_K | MatmulLaneCapabilities::EVALUATES_EPILOGUE);
  if (!d.matmul.supported()) return decline(d, d.matmul.reason);
  if (row->matmulArgs.emptyContractionFills && !s.outputs.empty() && s.outputs.front().elements() > 0) {
    bool emptyContraction = false;
    for (const SlotOperand& operand : d.matmul.operandsOf(s.inputs))
      emptyContraction = emptyContraction || operand.elements() == 0;
    if (emptyContraction) {
      // generic/blas/matmul.cpp emptyContraction: a sum of zero terms, alpha never read. beta == 0 writes +0
      // (z->nullify()). beta != 0 computes z *= beta over a framework-allocated output that is zero on every
      // execution: fresh in eager (ADR-0131), pre-zeroed per execute by a DSP plan (dsp::matmulReadsOutputBuffer
      // clears FULLY_WRITING, so the slot needsPrezero). That is Z(+0) * static_cast<Z>(beta) -- NDArray::operator*=
      // builds the scalar in z's type -- a zero signed by beta's cast, NaN where the cast is infinite or NaN, and 0 in
      // an integral z. A caller-supplied output's current content is an operand, not a constant: no FILL states it.
      const DataType out = outputTypeOf(s);
      const double beta = d.matmul.beta;
      if (d.matmul.priorOutputInput >= 0 && beta != 0.0) {
        // generic/blas/matmul.cpp emptyContraction with a caller-supplied output and beta != 0: z *= beta.
        std::vector<RowGraphNode> nodes;
        nodes.push_back(RowGraphNode{"mul_scalar",
                                     {RowValue::input(d.matmul.priorOutputInput)},
                                     RowValue::output(0),
                                     {},
                                     {ArgBinding::literal(beta)},
                                     {}});
        std::vector<int> scaleInputRanks;
        scaleInputRanks.reserve(s.inputs.size());
        for (const SlotOperand& in : s.inputs) scaleInputRanks.push_back(static_cast<int>(in.shape.size()));
        RowGraph scaleGraph{row->name.c_str(),
                            /*realInputs=*/static_cast<int>(s.inputs.size()),
                            /*realOutputs=*/1,
                            /*rank=*/static_cast<int>(s.outputs.front().shape.size()),
                            std::move(nodes),
                            std::move(scaleInputRanks)};
        describeRowGraph(d, row, scaleGraph);
        return;
      }
      d.kind = RowProgramKind::FILL;
      d.fill = FillContract{};
      d.fill.outputType = out;
      d.fill.hasDefinedValue = true;
      d.fill.fillValue = beta == 0.0 || !DataTypeUtils::isR(out) ? 0.0 : roundToStorage(beta, out) * 0.0;
      bindTypes(d, out, out);
      return;
    }
  }
  d.matmulProgram = d.matmul.program;
  if (!d.matmulProgram.ok()) return decline(d, d.matmulProgram.error);
  // Native FP8 WIDEN_COMPUTE legalization widens FP8 operands to FLOAT32 and rounds the output to FP8 once at the
  // final store, so intermediate epilogue STORAGE_ROUND nodes (e.g. fused_gemm_swiglu) are FLOAT32->FLOAT32 identity.
  if (isFp8StorageType(outputTypeOf(s)) && slotFp8CallMode(s) == kFp8ModeWidenCompute &&
      exprGraphHasStorageRound(d.matmulProgram.epilogue)) {
    d.matmulProgram.epilogue = withoutStorageRounds(d.matmulProgram.epilogue);
  }
  std::vector<std::vector<LongType>> operandShapes;
  for (const SlotOperand& operand : d.matmul.operandsOf(s.inputs)) operandShapes.push_back(operand.shape);
  d.matmulStrides = describeMatmulLayout(d.matmul, s.inputs, s.outputs);
  d.matmulMatrix = describeMatmulMatrixLayout(d.matmul, operandShapes, outputShapeOf(s));
  if (operandShapes.size() >= 2)
    d.matmulContraction = describeMatmulContractionLayout(d.matmul, operandShapes[0], operandShapes[1]);
  else
    d.matmulContraction.reason = "a counted-axis contraction needs two operands";
  // The presentation the program needs gates admission. An operand-list row
  // (batched_gemm) runs one forward-GEMM part per (leftInputs[p],
  // rightInputs[p]) pair, each a plain [M, K] x [K, N] product with its own
  // addressing; it has no single slot-wide presentation to gate on.
  if (d.matmul.arguments.operandLists) {
    d.matmulAddressing.reason = row->name + ": an operand-list contraction addresses each pair in its own part "
                                            "(matmulParts)";
    return describeMatmulOperandList(d);
  }
  const bool countedAxes = row->matmulArgs.axesFromIArgs;
  const bool singleProduct = row->matmulArgs.biasInput >= 0 || row->matmulArgs.leftRowDims > 0 ||
                             row->matmulExpansion == MatmulExpansion::RMS_NORM_LINEAR ||
                             row->matmulExpansion == MatmulExpansion::FUSED_GEMM_SWIGLU;
  if (countedAxes && !d.matmulContraction.supported()) return decline(d, d.matmulContraction.reason);
  if (!countedAxes && singleProduct && !d.matmulMatrix.supported()) return decline(d, d.matmulMatrix.reason);
  if (!countedAxes && !singleProduct && !d.matmulStrides.supported()) return decline(d, d.matmulStrides.reason);
  d.matmulAddressing = countedAxes || singleProduct ? matrixAddressing(d, operandShapes) : batchedAddressing(d, operandShapes);
  if (!d.matmulAddressing.supported()) return decline(d, d.matmulAddressing.reason);
  bindTypes(d, d.matmul.accumulatorType, d.matmul.outputType);
  d.scalars = d.matmul.scalars;
}

void describeConstantGeneration(RowDispatch& d, const KernelSpec* row) {
  const DataType out = outputTypeOf(d.slot);
  switch (metaConstantGenExpansion(row)) {
    case ConstantGenExpansion::FILL:
      if (fillRowAdmissionReason(d.slot).empty()) {
        d.kind = RowProgramKind::FILL;
        d.fill = describeFillContract(d.slot);
        if (!d.fill.reason.empty()) return decline(d, d.fill.reason);
        if (!d.fill.hasDefinedValue) {
          if (d.slot.device.engine == "vulkan") {
            d.fill.hasDefinedValue = true;
            d.fill.fillValue = 0.0;
          } else {
            return decline(d, row->name + ": init=false leaves the output undefined");
          }
        }
        bindTypes(d, d.fill.outputType, d.fill.outputType);
      } else {
        d.kind = RowProgramKind::SCALAR_FILL;
        d.scalarFill = describeScalarFillContract(d.slot);
        if (!d.scalarFill.reason.empty()) return decline(d, d.scalarFill.reason);
        // fill_as's donor form assigns its donor whole (fill_as.cpp), and the
        // output takes the donor's shape: a copy of input 0, not a scalar fill.
        if (d.scalarFill.tensorValueInput == 0) return describeCast(d, {0});
        bindTypes(d, d.scalarFill.outputType, d.scalarFill.outputType);
      }
      return;
    case ConstantGenExpansion::IOTA:
      switch (metaConstantGenIotaKind(row)) {
        case ConstantGenIotaKind::ARITHMETIC_SEQUENCE:
          d.kind = RowProgramKind::ARITHMETIC_SEQUENCE;
          d.arithmeticSequence = describeArithmeticSequenceContract(d.slot);
          if (!d.arithmeticSequence.reason.empty()) return decline(d, d.arithmeticSequence.reason);
          return bindTypes(d, d.arithmeticSequence.outputType, d.arithmeticSequence.outputType);
        case ConstantGenIotaKind::SHAPE_OF:
        case ConstantGenIotaKind::RANK_OF:
        case ConstantGenIotaKind::SIZE_OF:
        case ConstantGenIotaKind::SIZE_AT_OF:
          d.kind = RowProgramKind::SHAPE_METADATA;
          d.shapeMetadata = describeShapeMetadataContract(d.slot);
          if (!d.shapeMetadata.reason.empty()) return decline(d, d.shapeMetadata.reason);
          return bindTypes(d, d.shapeMetadata.outputType, d.shapeMetadata.outputType);
        case ConstantGenIotaKind::DTYPE_LIMIT:
          d.kind = RowProgramKind::DTYPE_LIMIT;
          d.dtypeLimit = describeDtypeLimitContract(d.slot);
          if (!d.dtypeLimit.reason.empty()) return decline(d, d.dtypeLimit.reason);
          return bindTypes(d, d.dtypeLimit.outputType, d.dtypeLimit.outputType);
        case ConstantGenIotaKind::LINSPACE_LERP:
          d.kind = RowProgramKind::LINSPACE;
          d.linspace = describeLinspaceContract(d.slot);
          if (!d.linspace.reason.empty()) return decline(d, d.linspace.reason);
          return bindTypes(d, d.linspace.outputType, d.linspace.outputType);
        case ConstantGenIotaKind::ONE_HOT:
          d.kind = RowProgramKind::ONE_HOT;
          d.oneHot = describeOneHotContract(d.slot);
          if (!d.oneHot.reason.empty()) return decline(d, d.oneHot.reason);
          return bindTypes(d, d.oneHot.outputType, d.oneHot.outputType);
        case ConstantGenIotaKind::EYE:
          d.kind = RowProgramKind::EYE;
          d.eye = describeEyeContract(d.slot);
          if (!d.eye.reason.empty()) return decline(d, d.eye.reason);
          return bindTypes(d, d.eye.outputType, d.eye.outputType);
        case ConstantGenIotaKind::SEQUENCE_MASK:
          d.kind = RowProgramKind::SEQUENCE_MASK;
          d.sequenceMask = describeSequenceMaskContract(d.slot);
          if (!d.sequenceMask.reason.empty()) return decline(d, d.sequenceMask.reason);
          return bindTypes(d, d.sequenceMask.outputType, d.sequenceMask.outputType);
        case ConstantGenIotaKind::BROADCAST_SHAPE:
          d.kind = RowProgramKind::BROADCAST_SHAPE;
          d.broadcastShape = describeBroadcastShapeContract(d.slot);
          if (!d.broadcastShape.reason.empty()) {
            // Runtime shape vectors (values not held): lower on device via RowGraph.
            const SlotDescriptor& s = d.slot;
            if (s.inputs.size() == 2 && s.outputs.size() == 1 &&
                s.inputs[0].shape.size() == 1 && s.inputs[1].shape.size() == 1 &&
                s.outputs[0].shape.size() == 1) {
              const DataType t0 = operandLiveType(s.inputs[0]);
              const DataType t1 = operandLiveType(s.inputs[1]);
              const DataType tOut = operandLiveType(s.outputs[0]);
              const LongType rA = s.inputs[0].shape[0];
              const LongType rB = s.inputs[1].shape[0];
              const LongType rOut = s.outputs[0].shape[0];
              if (DataTypeUtils::isZ(t0) && !DataTypeUtils::isB(t0) && t1 == t0 && tOut == t0 &&
                  rOut == (rA > rB ? rA : rB) && rOut > 0 && rOut <= SD_MAX_RANK) {
                RowGraph graph;
                graph.opLabel = "broadcast_dynamic_shape";
                graph.realInputs = 2;
                graph.realOutputs = 1;
                graph.rank = -1;
                graph.anyRankInputs = {1};
                auto& nodes = graph.nodes;
                const auto lit = [](LongType v) { return ArgBinding::literal(v); };
                auto emit = [&](const char* opName, std::vector<RowValue> ins,
                                std::vector<ArgBinding> iArgs = {}) -> RowValue {
                  const int id = static_cast<int>(nodes.size());
                  nodes.push_back(RowGraphNode{opName, std::move(ins), RowValue::node(id), std::move(iArgs), {}, {}});
                  return RowValue::node(id);
                };
                if (rA == 0) {
                  nodes.push_back(RowGraphNode{"identity", {RowValue::input(1)}, RowValue::output(0), {}, {}, {}});
                } else if (rB == 0) {
                  nodes.push_back(RowGraphNode{"identity", {RowValue::input(0)}, RowValue::output(0), {}, {}, {}});
                } else {
                  const ArgBinding int64Type = lit(static_cast<LongType>(DataType::INT64));
                  const RowValue a64 = t0 == DataType::INT64 ? RowValue::input(0)
                                                             : emit("cast", {RowValue::input(0)}, {int64Type});
                  const RowValue b64 = t0 == DataType::INT64 ? RowValue::input(1)
                                                             : emit("cast", {RowValue::input(1)}, {int64Type});
                  RowValue aPad = a64;
                  RowValue bPad = b64;
                  if (rA < rOut || rB < rOut) {
                    const RowValue refSize = emit("size_at", {a64}, {lit(0)});
                    const RowValue oneScalar = emit("divide", {refSize, refSize});
                    const RowValue one1 = emit("reshape", {oneScalar}, {lit(1)});
                    if (rA < rOut) {
                      const RowValue pad = emit("tile", {one1}, {lit(rOut - rA)});
                      aPad = emit("concat", {pad, a64}, {lit(0)});
                    }
                    if (rB < rOut) {
                      const RowValue pad = emit("tile", {one1}, {lit(rOut - rB)});
                      bPad = emit("concat", {pad, b64}, {lit(0)});
                    }
                  }
                  const RowValue onesR = emit("ones_as", {aPad});
                  const RowValue aIs1 = emit("equals", {aPad, onesR});
                  const RowValue bIs1 = emit("equals", {bPad, onesR});
                  const RowValue maxAB = emit("maximum", {aPad, bPad});
                  const RowValue bOrMax = emit("Where", {bIs1, aPad, maxAB});
                  if (tOut == DataType::INT64) {
                    nodes.push_back(RowGraphNode{"Where", {aIs1, bPad, bOrMax}, RowValue::output(0), {}, {}, {}});
                  } else {
                    const RowValue res64 = emit("Where", {aIs1, bPad, bOrMax});
                    nodes.push_back(
                        RowGraphNode{"cast", {res64}, RowValue::output(0), {lit(static_cast<LongType>(tOut))}, {}, {}});
                  }
                }
                d.broadcastShape = BroadcastShapeContract{};
                describeRowGraph(d, row, graph);
                return;
              }
            }
            return decline(d, d.broadcastShape.reason);
          }
          return bindTypes(d, d.broadcastShape.shapeType, d.broadcastShape.shapeType);
        case ConstantGenIotaKind::REDUCTION_SHAPE: {
          d.kind = RowProgramKind::REDUCTION_SHAPE;
          d.reductionShape = describeReductionShapeContract(d.slot);
          if (!d.reductionShape.reason.empty()) {
            // Runtime shape or axis vectors (values not held): lower on device via RowGraph.
            const SlotDescriptor& s = d.slot;
            const bool keepDims = !s.bArgs.empty() && s.bArgs[0] != 0;
            const bool oldFormat = s.bArgs.size() > 1 && s.bArgs[1] != 0;
            if (!oldFormat && s.inputs.size() == 2 && s.outputs.size() == 1 &&
                s.inputs[0].shape.size() == 1 && s.inputs[1].shape.size() <= 1 &&
                s.outputs[0].shape.size() == 1) {
              const DataType tShape = operandLiveType(s.inputs[0]);
              const DataType tAxis = operandLiveType(s.inputs[1]);
              const DataType tOut = operandLiveType(s.outputs[0]);
              const LongType rIn = s.inputs[0].shape[0];
              const LongType kAxis = s.inputs[1].elements();
              const LongType outLen = s.outputs[0].shape[0];
              if (DataTypeUtils::isZ(tShape) && !DataTypeUtils::isB(tShape) &&
                  DataTypeUtils::isZ(tAxis) && !DataTypeUtils::isB(tAxis) &&
                  DataTypeUtils::isZ(tOut) && !DataTypeUtils::isB(tOut) &&
                  rIn > 0 && outLen > 0 && (!keepDims || outLen == rIn)) {
                RowGraph graph;
                graph.opLabel = "evaluate_reduction_shape";
                graph.realInputs = 2;
                graph.realOutputs = 1;
                graph.rank = -1;
                graph.anyRankInputs = {1};
                auto& nodes = graph.nodes;
                const auto lit = [](LongType v) { return ArgBinding::literal(v); };
                const ArgBinding keepFalse = ArgBinding::literalBoolArg(false);
                const ArgBinding int64Type = lit(static_cast<LongType>(DataType::INT64));
                const ArgBinding outTypeArg = lit(static_cast<LongType>(tOut));
                auto emit = [&](const char* opName, std::vector<RowValue> ins, std::vector<ArgBinding> iArgs = {},
                                std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) -> RowValue {
                  const int id = static_cast<int>(nodes.size());
                  nodes.push_back(RowGraphNode{opName, std::move(ins), RowValue::node(id), std::move(iArgs),
                                               std::move(tArgs), std::move(bArgs)});
                  return RowValue::node(id);
                };
                const RowValue shape64 = tShape == DataType::INT64 ? RowValue::input(0)
                                                                   : emit("cast", {RowValue::input(0)}, {int64Type});
                const RowValue onesR = emit("ones_as", {shape64});
                if (kAxis == 0) {
                  // Empty axis vector reduces all dimensions; keepDims fills output with 1s.
                  if (tOut == DataType::INT64) {
                    nodes.push_back(RowGraphNode{"ones_as", {shape64}, RowValue::output(0), {}, {}, {}});
                  } else {
                    nodes.push_back(RowGraphNode{"cast", {onesR}, RowValue::output(0), {outTypeArg}, {}, {}});
                  }
                } else {
                  const RowValue axesFlat = s.inputs[1].shape.size() == 1
                                                ? RowValue::input(1)
                                                : emit("reshape", {RowValue::input(1)}, {lit(kAxis)});
                  const RowValue axes64 = tAxis == DataType::INT64 ? axesFlat : emit("cast", {axesFlat}, {int64Type});
                  const RowValue rAt = emit("size_at", {shape64}, {lit(0)});
                  const RowValue zero = emit("subtract", {rAt, rAt});
                  const RowValue one = emit("divide", {rAt, rAt});
                  const RowValue rTileK = emit("tile", {emit("reshape", {rAt}, {lit(1)})}, {lit(kAxis)});
                  const RowValue zeroTileK = emit("zeros_as", {axes64});
                  const RowValue normAxes =
                      emit("Where", {emit("less", {axes64, zeroTileK}), emit("add", {axes64, rTileK}), axes64});
                  const RowValue idxR = emit("range", {zero, rAt, one});
                  const RowValue idxGrid = emit("tile", {emit("reshape", {idxR}, {lit(rIn), lit(1)})}, {lit(1), lit(kAxis)});
                  const RowValue axGrid =
                      emit("tile", {emit("reshape", {normAxes}, {lit(1), lit(kAxis)})}, {lit(rIn), lit(1)});
                  const RowValue eqGrid = emit("cast", {emit("equals", {idxGrid, axGrid})}, {int64Type});
                  const RowValue dropped = emit("reduce_max", {eqGrid}, {lit(1)}, {}, {keepFalse});
                  if (keepDims) {
                    const RowValue zerosR = emit("zeros_as", {shape64});
                    const RowValue isDropped = emit("not_equals", {dropped, zerosR});
                    if (tOut == DataType::INT64) {
                      nodes.push_back(
                          RowGraphNode{"Where", {isDropped, onesR, shape64}, RowValue::output(0), {}, {}, {}});
                    } else {
                      const RowValue res64 = emit("Where", {isDropped, onesR, shape64});
                      nodes.push_back(RowGraphNode{"cast", {res64}, RowValue::output(0), {outTypeArg}, {}, {}});
                    }
                  } else {
                    const RowValue kept = emit("subtract", {onesR, dropped});
                    const RowValue keptPos = emit("subtract", {emit("cumsum", {kept}, {lit(0), lit(0)}), onesR});
                    const RowValue pOnes = emit("tile", {emit("reshape", {one}, {lit(1)})}, {lit(outLen)});
                    const RowValue pRange = emit("subtract", {emit("cumsum", {pOnes}, {lit(0), lit(0)}), pOnes});
                    const RowValue pGrid =
                        emit("tile", {emit("reshape", {pRange}, {lit(outLen), lit(1)})}, {lit(1), lit(rIn)});
                    const RowValue posGrid =
                        emit("tile", {emit("reshape", {keptPos}, {lit(1), lit(rIn)})}, {lit(outLen), lit(1)});
                    const RowValue keptGrid =
                        emit("tile", {emit("reshape", {kept}, {lit(1), lit(rIn)})}, {lit(outLen), lit(1)});
                    const RowValue shapeGrid =
                        emit("tile", {emit("reshape", {shape64}, {lit(1), lit(rIn)})}, {lit(outLen), lit(1)});
                    const RowValue eqPos = emit("cast", {emit("equals", {posGrid, pGrid})}, {int64Type});
                    const RowValue matchMask = emit("multiply", {keptGrid, eqPos});
                    const RowValue maskedShape = emit("multiply", {matchMask, shapeGrid});
                    if (tOut == DataType::INT64) {
                      nodes.push_back(
                          RowGraphNode{"reduce_sum", {maskedShape}, RowValue::output(0), {lit(1)}, {}, {keepFalse}});
                    } else {
                      const RowValue res64 = emit("reduce_sum", {maskedShape}, {lit(1)}, {}, {keepFalse});
                      nodes.push_back(RowGraphNode{"cast", {res64}, RowValue::output(0), {outTypeArg}, {}, {}});
                    }
                  }
                }
                d.reductionShape = ReductionShapeContract{};
                describeRowGraph(d, row, graph);
                return;
              }
            }
            return decline(d, d.reductionShape.reason);
          }
          return bindTypes(d, d.reductionShape.shapeType, d.reductionShape.shapeType);
        }
        default:
          return decline(d, row->name + ": the IOTA row resolves no value family");
      }
    case ConstantGenExpansion::RNG:
      if (row->name == "randomuniform") {
        if (!d.slot.iArgs.empty() && static_cast<DataType>(d.slot.iArgs[0]) != out) {
          return decline(d, "RandomUniform: data type of output should be equals to given.");
        }
        const bool boundsFromTArgs = d.slot.inputs.size() <= 1 || d.slot.tArgs.size() >= 2;
        if (boundsFromTArgs && d.slot.tArgs.size() < 2) {
          return decline(d, "RandomUniform: without min/max inputs, min and max must be T-arguments 0 and 1");
        }
      }
      d.kind = RowProgramKind::RANDOM_GENERATION;
      d.randomGeneration = describeRandomGenerationProgram(row);
      if (!d.randomGeneration.ok()) return decline(d, d.randomGeneration.reason);
      // A DOUBLE-held Bernoulli trial with a scalar FP8 probability tensor reads only
      // its 8 raw storage bits (BERNOULLI_WORDS: randomBernoulliWordsTensorProgram).
      // View that scalar operand as its same-width storage integer (INT8 with liveType
      // preserving FLOAT8/FLOAT8_E5M2) so lanes without native FP8 storage (OpenVINO)
      // bind the bytes unchanged via operandBindsLive and decode the exact FP8 format.
      if (d.randomGeneration.kind == ConstantGenRngKind::BERNOULLI &&
          randomFamilyDrawStorage(out) == DataType::DOUBLE) {
        const RandomGenerationMap probe =
            describeRandomGenerationMap(row, static_cast<int>(d.slot.inputs.size()),
                                        static_cast<int>(d.slot.tArgs.size()), DataType::DOUBLE);
        if (probe.ok() && probe.inputs.size() == 2 &&
            probe.inputs[1].source == RandomGenerationMapInput::Source::TENSOR &&
            probe.inputs[1].scalar && probe.inputs[1].ordinal >= 0 &&
            static_cast<size_t>(probe.inputs[1].ordinal) < d.slot.inputs.size()) {
          SlotOperand& param = d.slot.inputs[static_cast<size_t>(probe.inputs[1].ordinal)];
          const DataType live = operandLiveType(param);
          if (live == DataType::FLOAT8 || live == DataType::FLOAT8_E5M2) {
            viewAsStorageInteger(param);
          }
        }
      }
      return bindTypes(d, out, out);
    case ConstantGenExpansion::NONE:
      // A generator whose values are an equation of the output position (tri: ones at and below diagonal k) states
      // it as a body over output 0's index space: the MAP program, with no tensor input.
      if (row->hasBody) return describeMap(d, row);
      if (row->name == "mel_filterbank") {
        const SlotDescriptor& s = d.slot;
        if (s.iArgs.size() < 3) {
          return decline(d, "mel_filterbank: requires the integer arguments {numMelBins, fftSize, sampleRate}");
        }
        const LongType numMelBins = s.iArgs[0];
        const LongType fftSize = s.iArgs[1];
        const LongType sampleRate = s.iArgs[2];
        const double lowerEdgeHz = s.tArgs.size() > 0 ? s.tArgs[0] : 0.0;
        const double upperEdgeHz = s.tArgs.size() > 1 ? s.tArgs[1] : 8000.0;
        if (numMelBins <= 0) return decline(d, "mel_filterbank: numMelBins must be positive");
        if (fftSize <= 0) return decline(d, "mel_filterbank: fftSize must be positive");
        if (sampleRate <= 0) return decline(d, "mel_filterbank: sampleRate must be positive");
        if (!(upperEdgeHz > lowerEdgeHz)) return decline(d, "mel_filterbank: upperEdgeHz must be > lowerEdgeHz");
        if (s.outputs.size() != 1 || !DataTypeUtils::isR(s.outputs[0].type)) {
          return decline(d, "mel_filterbank: output must be a single floating-point tensor");
        }
        const std::vector<LongType> expectedShape = {numMelBins, fftSize / 2 + 1};
        if (s.outputs[0].shape != expectedShape) {
          return decline(d, "mel_filterbank: output shape mismatch");
        }
        const double lowerMel = 2595.0 * std::log10(1.0 + lowerEdgeHz / 700.0);
        const double upperMel = 2595.0 * std::log10(1.0 + upperEdgeHz / 700.0);
        const double melStep = (upperMel - lowerMel) / static_cast<double>(numMelBins + 1);
        const double binScale = 700.0 * static_cast<double>(fftSize) / static_cast<double>(sampleRate);

        ExprGraph g;
        const int32_t f64First = static_cast<int32_t>(g.nodes().size());
        const Expr m = g.outputCoord(0);
        const Expr k = g.outputCoord(1);
        auto binAt = [&](Expr idx) {
          const Expr mel = g.binary(ExprOp::ADD, g.c(lowerMel), g.binary(ExprOp::MUL, g.c(melStep), idx));
          const Expr p = g.binary(ExprOp::POW, g.c(10.0), g.binary(ExprOp::DIV, mel, g.c(2595.0)));
          return g.binary(ExprOp::MUL, g.c(binScale), g.binary(ExprOp::SUB, p, g.c(1.0)));
        };
        const Expr fLeft = binAt(m);
        const Expr fCenter = binAt(g.binary(ExprOp::ADD, m, g.c(1.0)));
        const Expr fRight = binAt(g.binary(ExprOp::ADD, m, g.c(2.0)));
        const Expr cGtL = g.binary(ExprOp::CMP_GT, fCenter, fLeft);
        const Expr rGtC = g.binary(ExprOp::CMP_GT, fRight, fCenter);
        const Expr d1 = select(cGtL, g.binary(ExprOp::SUB, fCenter, fLeft), g.c(1.0));
        const Expr d2 = select(rGtC, g.binary(ExprOp::SUB, fRight, fCenter), g.c(1.0));
        const Expr up = g.binary(ExprOp::DIV, g.binary(ExprOp::SUB, k, fLeft), d1);
        const Expr dn = g.binary(ExprOp::DIV, g.binary(ExprOp::SUB, fRight, k), d2);
        const Expr rising = select(g.binary(ExprOp::CMP_GE, k, fLeft), select(cGtL, up, g.c(0.0)), g.c(0.0));
        const Expr falling = select(g.binary(ExprOp::CMP_LE, k, fRight), select(rGtC, dn, g.c(0.0)), g.c(0.0));
        const Expr value = select(g.binary(ExprOp::CMP_LE, k, fCenter), rising, falling);
        const int32_t f64Last = static_cast<int32_t>(g.nodes().size());
        for (int32_t node = f64First; node < f64Last; ++node) g.setNodePolicy(Expr(&g, node), DataType::DOUBLE, true);
        g.setRoot(value);

        KernelSpec resolved = *row;
        resolved.hasBody = true;
        resolved.body = std::move(g);
        resolved.signatures.clear();
        KernelTypeSignature sig;
        sig.output = KDT_FLOAT_TYPES;
        sig.outputRule = KernelOutputRule::ANY_IN_MASK;
        sig.compute = KernelComputeType::OUTPUT;
        sig.bodyDescribes = true;
        resolved.signatures.push_back(std::move(sig));
        uint64_t loBits = 0, hiBits = 0;
        std::memcpy(&loBits, &lowerEdgeHz, sizeof(double));
        std::memcpy(&hiBits, &upperEdgeHz, sizeof(double));
        std::ostringstream key;
        key << "mel_filterbank:" << numMelBins << ":" << fftSize << ":" << sampleRate << ":" << loBits << ":" << hiBits;
        const KernelSpec* spec = internProgramSpec(spellKey(row, key.str()), resolved);
        return describeMap(d, spec);
      }
      break;
  }
  if (row->name == "set_shape" && d.slot.inputs.size() >= 1 && d.slot.outputs.size() == 1 &&
      !DataTypeUtils::isS(d.slot.inputs[0].type) && d.slot.inputs[0].type == d.slot.outputs[0].type &&
      d.slot.inputs[0].elements() == d.slot.outputs[0].elements()) {
    const auto lit = [](LongType v) { return ArgBinding{ArgBinding::Kind::LITERAL, v, 0.0, false}; };
    const auto& in0 = d.slot.inputs[0];
    const auto& out0 = d.slot.outputs[0];
    RowGraph graph;
    graph.opLabel = "set_shape";
    graph.realInputs = static_cast<int>(d.slot.inputs.size());
    graph.realOutputs = 1;
    graph.rank = -1;
    for (int idx = 1; idx < static_cast<int>(d.slot.inputs.size()); ++idx) graph.anyRankInputs.push_back(idx);
    if (in0.shape == out0.shape) {
      graph.nodes.push_back(RowGraphNode{"identity", {RowValue::input(0)}, RowValue::output(0), {}, {}, {}});
    } else if (!out0.shape.empty()) {
      const LongType orderMarker = (in0.order == 'f') ? -102 : -99;
      std::vector<ArgBinding> reshapeArgs;
      reshapeArgs.reserve(out0.shape.size() + 1);
      reshapeArgs.push_back(lit(orderMarker));
      for (LongType dim : out0.shape) reshapeArgs.push_back(lit(dim));
      graph.nodes.push_back(
          RowGraphNode{"reshape", {RowValue::input(0)}, RowValue::output(0), std::move(reshapeArgs), {}, {}});
    }
    if (!graph.nodes.empty()) {
      describeRowGraph(d, row, graph);
      return;
    }
  }
  decline(d, row->name + ": the CONSTANT_GENERATION row declares no value family");
}

void describeRandomRowLocal(RowDispatch& d, const KernelSpec* row) {
  const SlotDescriptor& s = d.slot;
  bool* bArgs = new bool[s.bArgs.empty() ? 1 : s.bArgs.size()];
  for (size_t i = 0; i < s.bArgs.size(); ++i) bArgs[i] = s.bArgs[i] != 0;
  d.kind = RowProgramKind::RANDOM_GENERATION;
  if (isDropoutFamilyRow(row)) {
    d.dropout = describeDropoutFamilyProgram(row, static_cast<int>(s.inputs.size()), static_cast<int>(s.outputs.size()),
                                             s.tArgs.data(), static_cast<int>(s.tArgs.size()), bArgs,
                                             static_cast<int>(s.bArgs.size()),
                                             s.inputs.empty() ? DataType::UNKNOWN : s.inputs[0].type);
    if (!d.dropout.ok()) decline(d, d.dropout.reason);
  } else {
    d.stochasticBiasSum = describeStochasticBiasSumProgram(row, static_cast<int>(s.inputs.size()),
                                                           static_cast<int>(s.outputs.size()), s.tArgs.data(),
                                                           static_cast<int>(s.tArgs.size()), bArgs,
                                                           static_cast<int>(s.bArgs.size()));
    if (!d.stochasticBiasSum.ok()) decline(d, d.stochasticBiasSum.reason);
  }
  delete[] bArgs;
  if (d.nativeReason.empty()) bindTypes(d, outputTypeOf(s), outputTypeOf(s));
}

void describeConvolutionFamily(RowDispatch& d, const KernelSpec* row) {
  const SlotDescriptor& s = d.slot;
  if (hasWindowProgram(row)) {
    d.kind = RowProgramKind::WINDOW;
    d.window = describeWindowInvocation(s);
    if (!d.window.rejection.empty()) return decline(d, d.window.rejection);
    return bindTypes(d, outputTypeOf(s), outputTypeOf(s));
  }
  d.kind = RowProgramKind::CONVOLUTION;
  std::vector<int> inputRanks;
  inputRanks.reserve(s.inputs.size());
  for (const SlotOperand& input : s.inputs) inputRanks.push_back(static_cast<int>(input.shape.size()));
  const ConvolutionBindings bindings = describeConvolutionBindings(row, inputRanks);
  if (!bindings.supported()) return decline(d, bindings.reason);
  const auto shapeAt = [&](int i) -> const std::vector<LongType>* {
    return i >= 0 && i < static_cast<int>(s.inputs.size()) ? &s.inputs[static_cast<size_t>(i)].shape : nullptr;
  };
  const auto typeAt = [&](int i) {
    return i >= 0 && i < static_cast<int>(s.inputs.size()) ? s.inputs[static_cast<size_t>(i)].type : DataType::UNKNOWN;
  };
  if (s.outputs.empty()) return decline(d, "a convolution needs an output");
  // An output-shape row (ConvolutionBindings::outputShape) has no data tensor:
  // its data geometry is the data-gradient output's, its data type the
  // upstream gradient's -- the same pairing describeEagerConvolutionContract uses.
  const bool shaped = bindings.outputShape >= 0;
  if (shaped && (bindings.dataGradientOutput < 0 || bindings.dataGradientOutput >= static_cast<int>(s.outputs.size())))
    return decline(d, "an output-shape convolution gradient needs its data-gradient output");
  const std::vector<LongType>* dataShape =
      shaped ? &s.outputs[static_cast<size_t>(bindings.dataGradientOutput)].shape : shapeAt(bindings.data);
  const std::vector<LongType>* resultShape = bindings.gradient >= 0 ? shapeAt(bindings.gradient) : &s.outputs[0].shape;
  if (dataShape == nullptr) return decline(d, row->name + ": the convolution's data operand is not bound");
  if (resultShape == nullptr) return decline(d, row->name + ": the convolution's gradient operand is not bound");
  const DataType dataType = shaped ? typeAt(bindings.gradient) : typeAt(bindings.data);
  d.convolution = describeConvolutionContract(row, s.iArgs.data(), static_cast<int>(s.iArgs.size()), *dataShape,
                                              *resultShape, shapeAt(bindings.weights), dataType,
                                              typeAt(bindings.weights), outputTypeOf(s), bindings.bias >= 0,
                                              typeAt(bindings.history));
  if (!d.convolution.supported()) return decline(d, d.convolution.reason);
  if (d.convolution.rank == ConvSpatialRank::RANK_2D &&
      isQuantizableForwardExpansion(d.convolution.expansion) &&
      isQuantizedConvolutionPair(dataType, typeAt(bindings.weights)) &&
      DataTypeUtils::isR(outputTypeOf(s))) {
    const QuantizedConvolutionAccumulation q = describeQuantizedConvolution(
        d.convolution, row->name.c_str(), *dataShape, typeAt(bindings.bias), typeAt(bindings.pointwise));
    if (!q.supported()) return decline(d, q.reason);
  }
  d.convolution.bindings = bindings;
  bindTypes(d, d.convolution.accumulatorType, d.convolution.outputType);
}

// The first rotation iArg native narrows to int before it reads it, as the reason the call is native's, else "".
// rope, rope_bp, fused_rope and fused_rope_bp read `int ropeType = INT_ARG(0)` and `int rotaryDims = INT_ARG(2)`
// (generic/nn/llm_ops.cpp, fused_llm_ops.cpp), and the two backward ops also `int positionOffset = INT_ARG(1)`; the
// forward ops read the offset as the 64-bit LongType the contract does. The contract reads every iArg at 64 bits, so
// an iArg that does not fit an int is another rotation to native than the one the contract states (a ropeType of
// 2^32 + 1 is the interleaved layout there, a rotaryDims of 2^32 + 8 is 8): the call declines and native runs it.
// dual_rope validates its selector at 64 bits and a sectioned row's sections must sum to half the head, which no
// wrapped value does, so those two rows state no guard.
std::string narrowedRotationIArg(const KernelSpec* row, const std::vector<LongType>& iArgs) {
  if (row->rotaryArgs.sectioned || row->rotaryArgs.selectedFrequencies) return "";
  const LongType intMin = static_cast<LongType>(std::numeric_limits<int>::min());
  const LongType intMax = static_cast<LongType>(std::numeric_limits<int>::max());
  for (size_t ordinal = 0; ordinal < iArgs.size() && ordinal < 3; ++ordinal) {
    if (ordinal == 1 && !row->rotaryArgs.backward) continue;
    const LongType value = iArgs[ordinal];
    if (value < intMin || value > intMax)
      return row->name + ": native narrows iArg " + std::to_string(ordinal) + " to int before it reads it, and " +
             std::to_string(value) + " does not fit one, so native computes another rotation than the one stated";
  }
  return "";
}

void describeRope(RowDispatch& d, const KernelSpec* row) {
  const SlotDescriptor& s = d.slot;
  if (!row->rotationElement.empty()) {
    d.kind = RowProgramKind::ROTATION;
    const std::string narrowed = narrowedRotationIArg(row, s.iArgs);
    if (!narrowed.empty()) return decline(d, narrowed);
    std::vector<std::vector<LongType>> shapes;
    for (const SlotOperand& operand : s.inputs) shapes.push_back(operand.shape);
    d.rotation = describeRotationContract(row, shapes, inputTypesOf(s), s.iArgs.data(), static_cast<int>(s.iArgs.size()),
                                          s.tArgs.data(), static_cast<int>(s.tArgs.size()), outputShapeOf(s),
                                          outputTypeOf(s));
    // Native fusedRoPE (helpers/cpu/fused_llm_ops.cpp:414-415) computes halfRotate = rotateDims / 2;
    // when headDim == 1 and rotaryDims == 0 (no explicit odd override), halfRotate == 0 so zero
    // pairs rotate and the entire tensor is copied unchanged as a width-1 identity.
    if (!d.rotation.reason.empty() && !row->rotaryArgs.sectioned && !row->rotaryArgs.selectedFrequencies &&
        row->rotaryArgs.cachedInputsStart < 0 && !shapes.empty() && !shapes[0].empty() && shapes[0].back() == 1 &&
        (s.iArgs.size() <= 2 || s.iArgs[2] == 0) && !s.outputs.empty() && s.outputs[0].shape == shapes[0]) {
      d.rotation = RotationContract{};
      return describeCast(d, {0});
    }
    if (!d.rotation.reason.empty()) return decline(d, d.rotation.reason);
    return bindTypes(d, outputTypeOf(s), outputTypeOf(s));
  }
  if (!row->positionBias.empty()) {
    d.kind = RowProgramKind::POSITION_BIAS;
    if (s.inputs.empty()) return decline(d, "a position bias needs its input");
    d.positionBias = describePositionBiasContract(row, s.inputs[0].shape, s.inputs[0].type, s.iArgs.data(),
                                                  static_cast<int>(s.iArgs.size()), outputShapeOf(s), outputTypeOf(s));
    if (!d.positionBias.reason.empty()) return decline(d, d.positionBias.reason);
    d.scalars = d.positionBias.scalars;
    return bindTypes(d, outputTypeOf(s), outputTypeOf(s));
  }
  decline(d, row->name + ": the ROPE row has no rotation or position-bias program");
}

void describeAttentionFamily(RowDispatch& d, const KernelSpec* row) {
  const SlotDescriptor& s = d.slot;
  // A FUSED_ATTENTION row whose own program is a position bias over one score tensor
  // (apply_alibi; KernelSpec::positionBias's own doc comment: "ATTENTION rows only"), not a
  // forward/backward attention ABI at all -- the same positionBias branch describeRope takes for
  // a ROPE-category row, read here because this row's category is FUSED_ATTENTION. Checked first:
  // a positionBias row never sets attentionArgs, so falling through to the ABI check below would
  // always decline it as neither forward nor backward.
  if (!row->positionBias.empty()) {
    d.kind = RowProgramKind::POSITION_BIAS;
    if (s.inputs.empty()) return decline(d, "a position bias needs its input");
    d.positionBias = describePositionBiasContract(row, s.inputs[0].shape, s.inputs[0].type, s.iArgs.data(),
                                                  static_cast<int>(s.iArgs.size()), outputShapeOf(s), outputTypeOf(s));
    if (!d.positionBias.reason.empty()) return decline(d, d.positionBias.reason);
    d.scalars = d.positionBias.scalars;
    return bindTypes(d, outputTypeOf(s), outputTypeOf(s));
  }
  if (row->attentionArgs.backward) {
    d.kind = RowProgramKind::ATTENTION_BP;
    d.attentionBp = describeAttentionBpContract(row->attentionArgs.backwardKind, s);
    if (!d.attentionBp.supported()) return decline(d, d.attentionBp.reason);
    return bindTypes(d, d.attentionBp.accumulatorType, d.attentionBp.storageType);
  }
  d.kind = RowProgramKind::ATTENTION;
  if (!row->attentionArgs.present)
    return decline(d, row->name + ": the FUSED_ATTENTION row declares neither a forward nor a backward attention ABI");
  d.attention = describeAttentionContract(s);
  if (!d.attention.supported()) {
    std::string refused;
    const RowGraph* built = callBuiltRowGraph(*row, s, &refused);
    if (built != nullptr) {
      RowDispatch attempt;
      attempt.row = row;
      attempt.slot = s;
      describeRowGraph(attempt, row, *built);
      if (attempt.nativeReason.empty()) {
        d = std::move(attempt);
        return;
      }
      return decline(d, attempt.nativeReason);
    }
    return decline(d, d.attention.reason);
  }
  // An active in-place KV cache (dot_product_attention_v2's gguf form, a float cache: the contract rejects INT8) on a
  // lane binding device memory claims the kernel status record for a window that does not fit
  // (kvInPlaceWriteBSHD's whole-window rule, helpers/kv_window.h): the plan's host guard leaves a device-resident or
  // in-plan position to it. On a host-memory lane a fed position is host-actual and the host guard refuses first, and
  // an in-plan one declines in describeSlot (inPlanCheckOperandRejection).
  // The record names the cache layout's window decode (helpers/kv_window.h): BHSD for onnx_multi_head_attention's cache,
  // BSHD for dot_product_attention_v2's.
  if (d.attention.gguf && dispatchRecordsKernelStatus(s.device))
    appendKernelStatusRecord(d, d.attention.cacheBhsd ? KERNEL_STATUS_KV_IN_PLACE_WRITE : KERNEL_STATUS_KV_IN_PLACE_WRITE_BSHD);
  // Storage is output 0's; scores and the running softmax state accumulate
  // in FLOAT32 (DOUBLE for DOUBLE storage), the attention family's one rule
  // (describeAttentionBpContract's accumulatorType).
  const DataType storage = outputTypeOf(s);
  bindTypes(d, floatAccumulatorOf(storage, FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32), storage);
}

// bitcast (OP_bitcast, layoutRawBytes(true)) between two dtypes of one
// storage width keeps the shape (bitcast.cpp's shape fn), so native's
// DataBuffer::memcpy is a same-shape elementwise copy of each element's bits.
// Every such pair -- float of any width, BOOL or integer, on either side -- is
// an IDENTITY forward over storage views (ADR-0141 "A storage-view operand"):
// both operands are read and written as the ONE signed integer of their storage
// width (viewAsSignedStorageInteger), so the region moves bits and never values,
// and no signedness conversion runs either. That forward is a storage-only CAST
// (RowDispatch::storageOnly), so a lane is asked whether it holds the view type,
// never whether it computes in it. No program computes in a narrow float
// (bindTypes widens it on load), and a value round trip would quiet a
// signalling NaN, so the view is the one form under which a HALF / BFLOAT16 /
// FP8 / BOOL element reaches a lane unchanged. Unequal widths (bitcast.cpp's
// trailing-axis regroup) keep the LAYOUT program.
bool bitcastReinterpretsElementwise(DataType from, DataType to) {
  const ElementTypeInfo& source = elementTypeInfo(from);
  const ElementTypeInfo& target = elementTypeInfo(to);
  return source.known() && target.known() && source.storageBits == target.storageBits;
}

// The IDENTITY forward above, committed to `d` only when the CAST describes;
// otherwise `d` keeps the LAYOUT program describeLayoutFamily already built.
// The committed dispatch carries the views in d.slot itself, so the kernel
// operands, admission, range planning and every lane's bind read the view
// from the one place they already read operand types.
bool describeBitcastElementwise(RowDispatch& d, const KernelSpec*) {
  if (d.slot.inputs.size() != 1 || d.slot.outputs.size() != 1) return false;
  SlotOperand viewIn = d.slot.inputs[0];
  SlotOperand viewOut = d.slot.outputs[0];
  if (!viewAsSignedStorageInteger(viewIn) || !viewAsSignedStorageInteger(viewOut)) return false;
  if (viewIn.type != viewOut.type || viewIn.shape != viewOut.shape) return false;
  RowDispatch forward = d;
  forward.slot.inputs[0] = viewIn;
  forward.slot.outputs[0] = viewOut;
  describeCast(forward, {0});
  if (!forward.hasProgram() || !forward.storageOnly()) return false;
  d = std::move(forward);
  return true;
}

void describeLayoutFamily(RowDispatch& d, const KernelSpec* row) {
  d.kind = RowProgramKind::LAYOUT;
  d.layout = describeLayoutContract(d.slot);
  if (!d.layout.reason.empty()) return decline(d, d.layout.reason);
  if (row->layoutReinterpret && bitcastReinterpretsElementwise(d.layout.inputType, d.layout.outputType) &&
      describeBitcastElementwise(d, row))
    return;
  // A guarded tensor control (matrix_band_part's bounds, LayoutRuntimeGuard::statusCode) on a lane binding device
  // memory claims the kernel status record: the plan's host guard leaves a device-resident value to it (guard-A's
  // DEVICE_RESIDENT verdict). The dispatch carries the first guard's code; its position program records each guard's
  // own (PositionRefusal). On a host-memory lane every value is host-actual and the host guard refuses first.
  if (dispatchRecordsKernelStatus(d.slot.device)) {
    for (const auto& guard : d.layout.runtimeGuards) {
      if (guard.statusCode == 0) continue;
      appendKernelStatusRecord(d, guard.statusCode);
      break;
    }
  }
  bindTypes(d, d.layout.outputType, d.layout.outputType);
}

void describeScatterUpdate(RowDispatch& d) {
  d.kind = RowProgramKind::SCATTER_UPDATE;
  if (d.slot.inputs.size() < 2 || d.slot.outputs.empty())
    return decline(d, "scatter_update needs its operand/updates inputs and one output bound");
  d.scatterUpdate = describeScatterUpdateTadFold(d.slot);
  if (!d.scatterUpdate.reason.empty()) return decline(d, d.scatterUpdate.reason);
  // Entries above kScatterUpdateUnrolledEntries loop over target TAD indices
  // staged in the SHAPE_TABLE runtime state instead of host-unrolling them.
  if (!d.scatterUpdate.noOpFold && d.scatterUpdate.groupStarts.size() > 1 &&
      static_cast<int64_t>(d.scatterUpdate.order.size()) > kScatterUpdateUnrolledEntries &&
      d.slot.iArgs.size() >= 3) {
    const LongType numDims = d.slot.iArgs[1];
    const size_t firstIdxArg = static_cast<size_t>(3 + numDims);
    const size_t numIndices = d.scatterUpdate.order.size();
    if (numDims >= 0 && firstIdxArg + numIndices <= d.slot.iArgs.size()) {
      d.shapeTableIArgs.clear();
      d.shapeTableIArgs.reserve(numIndices);
      for (size_t e = 0; e < numIndices; ++e) d.shapeTableIArgs.push_back(static_cast<int>(firstIdxArg + e));
      appendRuntimeShapeTable(d, {static_cast<LongType>(numIndices)});
    }
  }
  bindTypes(d, d.scatterUpdate.dtype, d.scatterUpdate.dtype);
}

// An index-tensor SCATTER row (IndexMovement.h): scatter_add/sub/mul/div/max/
// min/upd, scatter_nd, scatter_nd_add/sub/update, get_rows_bp.
bool isScatterIndexRow(const KernelSpec* row) {
  return row != nullptr && row->category == KernelCategory::DATA_MOVEMENT &&
         row->sourceCoordKind == SourceCoordKind::INDIRECT &&
         row->indexMovement.direction == IndexDirection::SCATTER && !row->indexMovement.tadIArgs;
}

// ── O(N log N) GPU RowGraph lowering for SCATTER_INDEX / KEYED_FOLD / barnes_symmetrized ──
// When an owner-computes scatter or segment program exceeds kScatterIndexOwnerWork (2^28 element-rows),
// lower it into a rank-independent, O(1)-module-size RowGraph over ORDER (top_k bitonic sort),
// O(log N) binary-search LOOP, O(N) SCAN (integer sums) and O(log N) Hillis-Steele segmented-scan LOOP
// (floating sums/means/sqrt_n, products, NaN-first max/min). Zero host readback, zero unrolling.
namespace large_indexed {

RowValue emitNode(std::vector<RowGraphNode>& nodes, std::string op, std::vector<RowValue> ins,
                  std::vector<ArgBinding> iArgs = {}, std::vector<ArgBinding> tArgs = {},
                  std::vector<ArgBinding> bArgs = {}) {
  const int id = static_cast<int>(nodes.size());
  nodes.push_back(RowGraphNode{std::move(op), std::move(ins), RowValue::node(id), std::move(iArgs),
                               std::move(tArgs), std::move(bArgs)});
  return RowValue::node(id);
}

ArgBinding litI(LongType v) { return ArgBinding::literal(v); }
ArgBinding litD(double v) { return ArgBinding::literal(v); }
ArgBinding litB(bool v) { return ArgBinding::literalBoolArg(v); }

// 1-D slice that always preserves rank 1 (slice.cpp squeezes 1-D size-1 slices to rank-0 scalar).
RowValue emitSlice1d(std::vector<RowGraphNode>& nodes, RowValue arr, LongType offset, LongType count) {
  const RowValue s = emitNode(nodes, "slice", {arr}, {litI(offset), litI(count)});
  return (count == 1) ? emitNode(nodes, "reshape", {s}, {litI(1)}) : s;
}

// Vectorized binary search in sorted non-decreasing INT64 rank-1 `sortedArr` [len] for each element of
// rank-1 INT64 `queries` [Q]. Returns rank-1 INT64 [Q]:
//   upperBound == false -> lower_bound (first idx in [0, len] with sortedArr[idx] >= q)
//   upperBound == true  -> upper_bound (first idx in [0, len] with sortedArr[idx] >  q)
RowValue emitBinarySearchLoop(std::vector<RowGraphNode>& nodes, RowValue sortedArr, RowValue queries,
                              LongType len, bool upperBound) {
  const RowValue lo0 = emitNode(nodes, "zeros_as", {queries});
  const RowValue hi0 = emitNode(nodes, "set_scalar", {lo0}, {}, {litD(static_cast<double>(len))});
  const RowValue z1 = emitSlice1d(nodes, lo0, 0, 1);
  const RowValue lenM1 = emitNode(nodes, "set_scalar", {z1}, {}, {litD(static_cast<double>(std::max<LongType>(0, len - 1)))});
  const RowValue one1 = emitNode(nodes, "set_scalar", {z1}, {}, {litD(1.0)});
  const RowValue two1 = emitNode(nodes, "set_scalar", {z1}, {}, {litD(2.0)});

  LongType trips = 0;
  for (LongType span = len; span > 0; span >>= 1) ++trips;
  if (trips < 1) trips = 1;

  RowGraph body;
  body.opLabel = upperBound ? "binary_search_ub_step" : "binary_search_lb_step";
  body.realInputs = 7;   // 0:lo, 1:hi, 2:sortedArr, 3:queries, 4:lenM1, 5:one1, 6:two1
  body.realOutputs = 2;  // 0:loNext, 1:hiNext
  body.rank = 1;
  body.inputRanks = {1, 1, 1, 1, 1, 1, 1};
  auto& bn = body.nodes;
  const RowValue active = emitNode(bn, "less", {RowValue::input(0), RowValue::input(1)});
  const RowValue sum = emitNode(bn, "add", {RowValue::input(0), RowValue::input(1)});
  const RowValue mid = emitNode(bn, "divide", {sum, RowValue::input(6)});
  const RowValue safeMid = emitNode(bn, "minimum", {mid, RowValue::input(4)});
  const RowValue val = emitNode(bn, "gather", {RowValue::input(2), safeMid}, {litI(0)}, {}, {litB(false)});
  const RowValue goRight =
      emitNode(bn, upperBound ? "less_equal" : "less", {val, RowValue::input(3)});
  const RowValue midPlus1 = emitNode(bn, "add", {mid, RowValue::input(5)});
  const RowValue loCand = emitNode(bn, "Where", {goRight, midPlus1, RowValue::input(0)});
  const RowValue hiCand = emitNode(bn, "Where", {goRight, RowValue::input(1), mid});
  bn.push_back(RowGraphNode{"Where", {active, loCand, RowValue::input(0)}, RowValue::output(0), {}, {}, {}});
  bn.push_back(RowGraphNode{"Where", {active, hiCand, RowValue::input(1)}, RowValue::output(1), {}, {}, {}});

  const int loopId = static_cast<int>(nodes.size());
  RowGraphNode loopNode{"",
                        {lo0, hi0, sortedArr, queries, lenM1, one1, two1},
                        RowValue::node(loopId),
                        {litI(trips)},
                        {},
                        {},
                        RowGraphNode::Kind::LOOP,
                        {std::move(body)},
                        /*carriedInputs=*/2,
                        /*carriedOutputs=*/2,
                        /*ordinalInput=*/-1};
  nodes.push_back(std::move(loopNode));
  return RowValue::node(loopId);
}

// Inclusive segmented scan over `vals` ([len] if sliceLen == 1, else [len, sliceLen], dtype accT) with
// segment head markers `headFlag` ([len], INT32: 1 at segment starts, 0 inside segments) and `iota`
// ([len], INT64: 0..len-1). Uses Hillis-Steele doubling in ceil(log2(len)) rounds (O(1) IR size).
// For floating MAX/MIN, preserves NaN-FIRST (earliest NaN in row order wins and keeps its bits).
enum class SegScanOp : uint8_t { SUM, PROD, MAX, MIN };

RowValue emitSegmentedScanLoop(std::vector<RowGraphNode>& nodes, RowValue vals, RowValue headFlag,
                               RowValue iota, LongType len, LongType sliceLen, SegScanOp op, bool isFloat) {
  if (len <= 1) return vals;
  LongType trips = 0;
  for (LongType step = 1; step < len; step <<= 1) ++trips;

  const RowValue z1 = emitSlice1d(nodes, emitNode(nodes, "zeros_as", {iota}), 0, 1);
  const RowValue one1 = emitNode(nodes, "set_scalar", {z1}, {}, {litD(1.0)});
  const RowValue z32 = emitSlice1d(nodes, emitNode(nodes, "zeros_as", {headFlag}), 0, 1);
  const RowValue one32 = emitNode(nodes, "set_scalar", {z32}, {}, {litD(1.0)});

  RowGraph body;
  body.opLabel = "segmented_scan_step";
  body.realInputs = 7;   // 0:val, 1:flag(INT32), 2:stride(INT64 [1]), 3:iota, 4:z1(INT64 [1]), 5:z32(INT32 [1]), 6:one32(INT32 [1])
  body.realOutputs = 3;  // 0:valNext, 1:flagNext, 2:strideNext
  body.rank = -1;
  body.anyRankInputs = {1, 2, 3, 4, 5, 6};
  auto& bn = body.nodes;
  const RowValue geStride = emitNode(bn, "greater_equal", {RowValue::input(3), RowValue::input(2)});
  const RowValue prevRaw = emitNode(bn, "subtract", {RowValue::input(3), RowValue::input(2)});
  const RowValue prevIdx = emitNode(bn, "maximum", {prevRaw, RowValue::input(4)});
  const RowValue prevVal = emitNode(bn, "gather", {RowValue::input(0), prevIdx}, {litI(0)}, {}, {litB(false)});
  const RowValue prevFlag = emitNode(bn, "gather", {RowValue::input(1), prevIdx}, {litI(0)}, {}, {litB(false)});
  const RowValue notHead = emitNode(bn, "equals", {RowValue::input(1), RowValue::input(5)});
  const RowValue hasPrev1d = emitNode(bn, "boolean_and", {geStride, notHead});
  const RowValue hasPrev =
      (sliceLen > 1) ? emitNode(bn, "reshape", {hasPrev1d}, {litI(len), litI(1)}) : hasPrev1d;

  RowValue combined = RowValue::input(0);
  if (op == SegScanOp::SUM) {
    combined = emitNode(bn, "add", {prevVal, RowValue::input(0)});
  } else if (op == SegScanOp::PROD) {
    combined = emitNode(bn, "multiply", {prevVal, RowValue::input(0)});
  } else {
    const char* cmpOp = (op == SegScanOp::MAX) ? "greater" : "less";
    if (isFloat) {
      const RowValue prevNan = emitNode(bn, "not_equals", {prevVal, prevVal});
      const RowValue curNan = emitNode(bn, "not_equals", {RowValue::input(0), RowValue::input(0)});
      const RowValue cmpBetter = emitNode(bn, cmpOp, {RowValue::input(0), prevVal});
      const RowValue pickCur = emitNode(
          bn, "boolean_and",
          {emitNode(bn, "boolean_not", {prevNan}), emitNode(bn, "boolean_or", {curNan, cmpBetter})});
      combined = emitNode(bn, "Where", {pickCur, RowValue::input(0), prevVal});
    } else {
      const RowValue cmpBetter = emitNode(bn, cmpOp, {RowValue::input(0), prevVal});
      combined = emitNode(bn, "Where", {cmpBetter, RowValue::input(0), prevVal});
    }
  }

  bn.push_back(RowGraphNode{"Where", {hasPrev, combined, RowValue::input(0)}, RowValue::output(0), {}, {}, {}});
  const RowValue mergedFlag = emitNode(bn, "maximum", {RowValue::input(1), prevFlag});
  bn.push_back(RowGraphNode{"Where", {geStride, mergedFlag, RowValue::input(6)}, RowValue::output(1), {}, {}, {}});
  bn.push_back(RowGraphNode{"add", {RowValue::input(2), RowValue::input(2)}, RowValue::output(2), {}, {}, {}});

  const int loopId = static_cast<int>(nodes.size());
  RowGraphNode loopNode{"",
                        {vals, headFlag, one1, iota, z1, z32, one32},
                        RowValue::node(loopId),
                        {litI(trips)},
                        {},
                        {},
                        RowGraphNode::Kind::LOOP,
                        {std::move(body)},
                        /*carriedInputs=*/3,
                        /*carriedOutputs=*/3,
                        /*ordinalInput=*/-1};
  nodes.push_back(std::move(loopNode));
  return RowValue::node(loopId);
}

// Emits a [1] scalar holding the empty-segment value for (seg, sorted, outType) in accType.
RowValue emitSegmentEmptyScalar(std::vector<RowGraphNode>& nodes, RowValue zeroAcc1, SegmentReduction seg,
                                bool sorted, DataType outType, DataType accType) {
  if (seg == SegmentReduction::PROD) return emitNode(nodes, "set_scalar", {zeroAcc1}, {}, {litD(1.0)});
  if (!sorted && (seg == SegmentReduction::MAX || seg == SegmentReduction::MIN)) {
    const bool isMaxOp = (seg == SegmentReduction::MAX);  // MAX empty -> lowest(); MIN empty -> max()
    if (DataTypeUtils::isR(outType)) {
      const double lim = scatter_index_templates::segmentFloatMax(outType);
      return emitNode(nodes, "set_scalar", {zeroAcc1}, {}, {litD(isMaxOp ? -lim : lim)});
    }
    if (outType == DataType::INT64) {
      // Exact 64-bit signed limits without double precision loss: 2^62 + (2^62 - 1) = INT64_MAX.
      const RowValue p31 = emitNode(nodes, "set_scalar", {zeroAcc1}, {}, {litD(2147483648.0)});
      const RowValue p62 = emitNode(nodes, "multiply", {p31, p31});
      const RowValue one = emitNode(nodes, "set_scalar", {zeroAcc1}, {}, {litD(1.0)});
      const RowValue i64Max = emitNode(nodes, "add", {p62, emitNode(nodes, "subtract", {p62, one})});
      if (!isMaxOp) return i64Max;
      return emitNode(nodes, "subtract", {emitNode(nodes, "neg", {i64Max}), one});
    }
    if (outType == DataType::UINT64) {
      if (isMaxOp) return zeroAcc1;
      const RowValue one = emitNode(nodes, "set_scalar", {zeroAcc1}, {}, {litD(1.0)});
      return emitNode(nodes, "subtract", {zeroAcc1, one});
    }
    double val = 0.0;
    switch (outType) {
      case DataType::INT8: val = isMaxOp ? -128.0 : 127.0; break;
      case DataType::INT16: val = isMaxOp ? -32768.0 : 32767.0; break;
      case DataType::INT32: val = isMaxOp ? -2147483648.0 : 2147483647.0; break;
      case DataType::UINT8: val = isMaxOp ? 0.0 : 255.0; break;
      case DataType::UINT16: val = isMaxOp ? 0.0 : 65535.0; break;
      case DataType::UINT32: val = isMaxOp ? 0.0 : 4294967295.0; break;
      default: val = 0.0; break;
    }
    return emitNode(nodes, "set_scalar", {zeroAcc1}, {}, {litD(val)});
  }
  (void)accType;
  return zeroAcc1;
}

// Emits [0, 1, ..., count - 1] INT64 rank-1 vector using `one1` ([1] INT64 == 1).
RowValue emitIota1d(std::vector<RowGraphNode>& nodes, RowValue one1, LongType count) {
  const RowValue ones = emitNode(nodes, "tile", {one1}, {litI(count)});
  if (count <= 1) return emitNode(nodes, "zeros_as", {ones});
  const RowValue scan = emitNode(nodes, "cumsum", {ones}, {litI(0), litI(0)});
  return emitNode(nodes, "subtract", {scan, one1});
}

// Emits a single top_k stable ascending sort of rank-1 INT64 `keys` [N] (values must not be INT64_MIN).
// Returns {sortedKeys [N] INT64, order [N] INT64}.
std::pair<RowValue, RowValue> emitStableAscSortInt64(std::vector<RowGraphNode>& nodes, RowValue keys, LongType len) {
  const RowValue negKeys = emitNode(nodes, "neg", {keys});
  const int topKId = static_cast<int>(nodes.size());
  RowGraphNode tk{"top_k", {negKeys}, RowValue::node(topKId), {litI(len)}, {}, {litB(true)}};
  tk.moreResults = {RowValue::nodeResult(topKId, 1)};
  nodes.push_back(std::move(tk));
  const RowValue sortedKeys = emitNode(nodes, "neg", {RowValue::node(topKId)});
  const RowValue order64 =
      emitNode(nodes, "cast", {RowValue::nodeResult(topKId, 1)}, {litI(static_cast<LongType>(DataType::INT64))});
  return {sortedKeys, order64};
}

// Builds an O(N log N) RowGraph for segment_* / unsorted_segment_* / KEYED_FOLD (rank-1 or rank-2+ values).
bool buildLargeSegmentRowGraph(const std::vector<SlotOperand>& inputs, const SlotOperand& output,
                               const IndexMovement& m, DataType explicitAccType, RowGraph& graph) {
  if (inputs.size() < 2) return false;
  const int valIdx = m.updatesOperand >= 0 ? m.updatesOperand : 0;
  const int idIdx = m.indexOperand >= 0 ? m.indexOperand : 1;
  if (valIdx >= static_cast<int>(inputs.size()) || idIdx >= static_cast<int>(inputs.size())) return false;
  const SlotOperand& valsOp = inputs[static_cast<size_t>(valIdx)];
  const SlotOperand& idsOp = inputs[static_cast<size_t>(idIdx)];
  if (valsOp.shape.empty() || idsOp.shape.size() != 1 || output.shape.empty()) return false;
  const LongType n = idsOp.shape[0];
  const LongType classes = output.shape[0];
  const LongType outElems = kernel_templates::elementsOf(output.shape);
  if (n <= 0 || classes <= 0 || outElems <= 0 || valsOp.shape[0] != n) return false;
  const LongType sliceLen = outElems / classes;
  if (valsOp.elements() != n * sliceLen) return false;

  const DataType inT = valsOp.type;
  const DataType idT = idsOp.type;
  const DataType outT = output.type;
  if (!DataTypeUtils::isZ(idT) || idT == DataType::BOOL) return false;
  const DataType accT = explicitAccType != DataType::UNKNOWN
                            ? explicitAccType
                            : scatter_index_templates::segmentAccumulatorType(m.segment, inT, outT);
  if (accT == DataType::UNKNOWN) return false;

  graph = RowGraph{};
  graph.opLabel = "large_segment";
  graph.realInputs = static_cast<int>(inputs.size());
  graph.realOutputs = 1;
  graph.rank = -1;
  for (int idx = 1; idx < graph.realInputs; ++idx) graph.anyRankInputs.push_back(idx);
  auto& nodes = graph.nodes;
  const ArgBinding asI64 = litI(static_cast<LongType>(DataType::INT64));
  const ArgBinding asI32 = litI(static_cast<LongType>(DataType::INT32));
  const ArgBinding asAcc = litI(static_cast<LongType>(accT));
  const ArgBinding asOut = litI(static_cast<LongType>(outT));

  const RowValue ids64 =
      (idT == DataType::INT64) ? RowValue::input(idIdx) : emitNode(nodes, "cast", {RowValue::input(idIdx)}, {asI64});
  const RowValue dataFlat =
      (sliceLen > 1) ? emitNode(nodes, "reshape", {RowValue::input(valIdx)}, {litI(n), litI(sliceLen)})
                     : emitNode(nodes, "reshape", {RowValue::input(valIdx)}, {litI(n)});
  const RowValue dataAcc = (inT == accT) ? dataFlat : emitNode(nodes, "cast", {dataFlat}, {asAcc});

  const RowValue zerosN = emitNode(nodes, "zeros_as", {ids64});
  const RowValue zero1 = emitSlice1d(nodes, zerosN, 0, 1);
  const RowValue one1 = emitNode(nodes, "set_scalar", {zero1}, {}, {litD(1.0)});
  const RowValue c1 = emitNode(nodes, "set_scalar", {zero1}, {}, {litD(static_cast<double>(classes))});
  const RowValue validKey = emitNode(
      nodes, "boolean_and",
      {emitNode(nodes, "greater_equal", {ids64, zero1}), emitNode(nodes, "less", {ids64, c1})});
  const RowValue clampedKey = emitNode(nodes, "Where", {validKey, ids64, c1});

  RowValue sortedKeys = clampedKey;
  RowValue sortedVals = dataAcc;
  if (!m.sortedSegments && n > 1) {
    const auto sorted = emitStableAscSortInt64(nodes, clampedKey, n);
    sortedKeys = sorted.first;
    sortedVals = emitNode(nodes, "gather", {dataAcc, sorted.second}, {litI(0)}, {}, {litB(false)});
  }

  const RowValue cRange = emitIota1d(nodes, one1, classes + 1);
  const RowValue bounds = emitBinarySearchLoop(nodes, sortedKeys, cRange, n, /*upperBound=*/false);
  const RowValue starts = emitSlice1d(nodes, bounds, 0, classes);
  const RowValue ends = emitSlice1d(nodes, bounds, 1, classes);
  const RowValue counts = emitNode(nodes, "subtract", {ends, starts});
  const RowValue nonEmpty = emitNode(nodes, "greater", {counts, zero1});
  const RowValue lastIdx = emitNode(nodes, "maximum", {emitNode(nodes, "subtract", {ends, one1}), zero1});

  const RowValue zeroAcc1 = emitNode(nodes, "cast", {zero1}, {asAcc});
  RowValue segRaw = zeroAcc1;

  if (m.segment == SegmentReduction::SUM && DataTypeUtils::isZ(accT)) {
    // Integer SUM: exact O(N) prefix-sum difference (zero cross-segment cancellation, zero scan loop).
    RowValue prefix = sortedVals;
    if (n > 1) {
      std::vector<ArgBinding> cumArgs = {litI(0), litI(0)};
      if (sliceLen > 1) cumArgs.push_back(litI(0));
      prefix = emitNode(nodes, "cumsum", {sortedVals}, std::move(cumArgs));
    }
    const RowValue endSum = emitNode(nodes, "gather", {prefix, lastIdx}, {litI(0)}, {}, {litB(false)});
    const RowValue hasPrev1d = emitNode(nodes, "greater", {starts, zero1});
    const RowValue hasPrev =
        (sliceLen > 1) ? emitNode(nodes, "reshape", {hasPrev1d}, {litI(classes), litI(1)}) : hasPrev1d;
    const RowValue prevIdx = emitNode(nodes, "maximum", {emitNode(nodes, "subtract", {starts, one1}), zero1});
    const RowValue prevSum = emitNode(
        nodes, "Where",
        {hasPrev, emitNode(nodes, "gather", {prefix, prevIdx}, {litI(0)}, {}, {litB(false)}), zeroAcc1});
    segRaw = emitNode(nodes, "subtract", {endSum, prevSum});
  } else {
    SegScanOp scanOp = SegScanOp::SUM;
    if (m.segment == SegmentReduction::PROD) scanOp = SegScanOp::PROD;
    else if (m.segment == SegmentReduction::MAX) scanOp = SegScanOp::MAX;
    else if (m.segment == SegmentReduction::MIN) scanOp = SegScanOp::MIN;

    RowValue scanOut = sortedVals;
    if (n > 1) {
      const RowValue iota = emitIota1d(nodes, one1, n);
      const RowValue prevKeyIdx = emitNode(nodes, "maximum", {emitNode(nodes, "subtract", {iota, one1}), zero1});
      const RowValue prevKeys = emitNode(nodes, "gather", {sortedKeys, prevKeyIdx}, {litI(0)}, {}, {litB(false)});
      const RowValue headBool = emitNode(
          nodes, "boolean_or",
          {emitNode(nodes, "equals", {iota, zero1}), emitNode(nodes, "not_equals", {sortedKeys, prevKeys})});
      const RowValue headFlag = emitNode(nodes, "cast", {headBool}, {asI32});
      scanOut = emitSegmentedScanLoop(nodes, sortedVals, headFlag, iota, n, sliceLen, scanOp,
                                      DataTypeUtils::isR(accT));
    }
    segRaw = emitNode(nodes, "gather", {scanOut, lastIdx}, {litI(0)}, {}, {litB(false)});
    if (m.segment == SegmentReduction::MEAN || m.segment == SegmentReduction::SQRT_N) {
      RowValue denom = emitNode(nodes, "cast", {emitNode(nodes, "maximum", {counts, one1})}, {asAcc});
      if (m.segment == SegmentReduction::SQRT_N) denom = emitNode(nodes, "sqrt", {denom});
      if (sliceLen > 1) denom = emitNode(nodes, "reshape", {denom}, {litI(classes), litI(1)});
      segRaw = emitNode(nodes, "divide", {segRaw, denom});
    }
  }

  const RowValue emptyAcc = emitSegmentEmptyScalar(nodes, zeroAcc1, m.segment, m.sortedSegments, outT, accT);
  const RowValue nonEmptyMask =
      (sliceLen > 1) ? emitNode(nodes, "reshape", {nonEmpty}, {litI(classes), litI(1)}) : nonEmpty;
  const RowValue segOutAcc = emitNode(nodes, "Where", {nonEmptyMask, segRaw, emptyAcc});
  const RowValue segOutTyped = (accT == outT) ? segOutAcc : emitNode(nodes, "cast", {segOutAcc}, {asOut});

  std::vector<ArgBinding> outDims;
  outDims.reserve(output.shape.size());
  for (LongType dim : output.shape) outDims.push_back(litI(dim));
  nodes.push_back(RowGraphNode{"reshape", {segOutTyped}, RowValue::output(0), std::move(outDims), {}, {}});
  return true;
}

// Builds an O(N log N) RowGraph for segment_softmax and segment_softmax_bp (sorted ids in [0, K)).
bool buildLargeSegmentSoftmaxRowGraph(const SlotDescriptor& s, const IndexMovement& m, RowGraph& graph) {
  const bool isGrad = (m.segmentRows == SegmentRowForm::SOFTMAX_GRADIENT);
  if (s.inputs.size() < (isGrad ? 4u : 2u) || s.outputs.size() != 1 || s.iArgs.empty()) return false;
  const LongType classes = s.iArgs[0];
  const SlotOperand& xOp = s.inputs[0];
  const SlotOperand& idsOp = s.inputs[1];
  const SlotOperand& outOp = s.outputs[0];
  if (classes <= 0 || xOp.shape.empty() || idsOp.shape.size() != 1 || outOp.shape != xOp.shape) return false;
  const LongType n = xOp.shape[0];
  const LongType outElems = outOp.elements();
  if (n <= 0 || outElems <= 0 || idsOp.shape[0] != n) return false;
  const LongType sliceLen = outElems / n;
  const DataType outT = outOp.type;
  if (!DataTypeUtils::isR(outT)) return false;
  const DataType accT = (outT == DataType::DOUBLE) ? DataType::DOUBLE : DataType::FLOAT32;

  graph = RowGraph{};
  graph.opLabel = isGrad ? "large_segment_softmax_bp" : "large_segment_softmax";
  graph.realInputs = static_cast<int>(s.inputs.size());
  graph.realOutputs = 1;
  graph.rank = -1;
  for (int idx = 1; idx < graph.realInputs; ++idx) graph.anyRankInputs.push_back(idx);
  auto& nodes = graph.nodes;
  const ArgBinding asI64 = litI(static_cast<LongType>(DataType::INT64));
  const ArgBinding asI32 = litI(static_cast<LongType>(DataType::INT32));
  const ArgBinding asAcc = litI(static_cast<LongType>(accT));
  const ArgBinding asOut = litI(static_cast<LongType>(outT));

  const RowValue ids64 =
      (idsOp.type == DataType::INT64) ? RowValue::input(1) : emitNode(nodes, "cast", {RowValue::input(1)}, {asI64});
  const RowValue zerosN = emitNode(nodes, "zeros_as", {ids64});
  const RowValue zero1 = emitSlice1d(nodes, zerosN, 0, 1);
  const RowValue one1 = emitNode(nodes, "set_scalar", {zero1}, {}, {litD(1.0)});
  const RowValue c1 = emitNode(nodes, "set_scalar", {zero1}, {}, {litD(static_cast<double>(classes))});
  const RowValue validKey = emitNode(
      nodes, "boolean_and",
      {emitNode(nodes, "greater_equal", {ids64, zero1}), emitNode(nodes, "less", {ids64, c1})});
  const RowValue safeIds = emitNode(nodes, "Where", {validKey, ids64, zero1});
  const RowValue validMask =
      (sliceLen > 1) ? emitNode(nodes, "reshape", {validKey}, {litI(n), litI(1)}) : validKey;
  const RowValue zeroAcc1 = emitNode(nodes, "cast", {zero1}, {asAcc});

  // segment_softmax / segment_softmax_bp ids are sorted in [0, K).
  const RowValue iota = emitIota1d(nodes, one1, n);
  const RowValue prevKeyIdx = emitNode(nodes, "maximum", {emitNode(nodes, "subtract", {iota, one1}), zero1});
  const RowValue prevKeys = emitNode(nodes, "gather", {ids64, prevKeyIdx}, {litI(0)}, {}, {litB(false)});
  const RowValue headBool = emitNode(
      nodes, "boolean_or",
      {emitNode(nodes, "equals", {iota, zero1}), emitNode(nodes, "not_equals", {ids64, prevKeys})});
  const RowValue headFlag = emitNode(nodes, "cast", {headBool}, {asI32});
  const RowValue cRange = emitIota1d(nodes, one1, classes + 1);
  const RowValue bounds = emitBinarySearchLoop(nodes, ids64, cRange, n, /*upperBound=*/false);
  const RowValue ends = emitSlice1d(nodes, bounds, 1, classes);
  const RowValue lastIdx = emitNode(nodes, "maximum", {emitNode(nodes, "subtract", {ends, one1}), zero1});

  auto toAccFlat = [&](int inputIdx) {
    const RowValue flat =
        (sliceLen > 1) ? emitNode(nodes, "reshape", {RowValue::input(inputIdx)}, {litI(n), litI(sliceLen)})
                       : emitNode(nodes, "reshape", {RowValue::input(inputIdx)}, {litI(n)});
    return (s.inputs[static_cast<size_t>(inputIdx)].type == accT) ? flat : emitNode(nodes, "cast", {flat}, {asAcc});
  };

  RowValue resAcc = zeroAcc1;
  if (!isGrad) {
    const RowValue xAcc = toAccFlat(0);
    const RowValue scanMax = emitSegmentedScanLoop(nodes, xAcc, headFlag, iota, n, sliceLen, SegScanOp::MAX, true);
    const RowValue segMax = emitNode(nodes, "gather", {scanMax, lastIdx}, {litI(0)}, {}, {litB(false)});
    const RowValue rowMax = emitNode(nodes, "gather", {segMax, safeIds}, {litI(0)}, {}, {litB(false)});
    const RowValue exps = emitNode(nodes, "exp", {emitNode(nodes, "subtract", {xAcc, rowMax})});
    const RowValue scanSum = emitSegmentedScanLoop(nodes, exps, headFlag, iota, n, sliceLen, SegScanOp::SUM, true);
    const RowValue segSum = emitNode(nodes, "gather", {scanSum, lastIdx}, {litI(0)}, {}, {litB(false)});
    const RowValue rowSum = emitNode(nodes, "gather", {segSum, safeIds}, {litI(0)}, {}, {litB(false)});
    resAcc = emitNode(nodes, "Where", {validMask, emitNode(nodes, "divide", {exps, rowSum}), zeroAcc1});
  } else {
    const RowValue fwdAcc = toAccFlat(m.forwardOperand >= 0 ? m.forwardOperand : 2);
    const RowValue gradAcc = toAccFlat(m.gradientOperand >= 0 ? m.gradientOperand : 3);
    const RowValue prod = emitNode(nodes, "multiply", {gradAcc, fwdAcc});
    const RowValue scanDot = emitSegmentedScanLoop(nodes, prod, headFlag, iota, n, sliceLen, SegScanOp::SUM, true);
    const RowValue segDot = emitNode(nodes, "gather", {scanDot, lastIdx}, {litI(0)}, {}, {litB(false)});
    const RowValue rowDot = emitNode(nodes, "gather", {segDot, safeIds}, {litI(0)}, {}, {litB(false)});
    const RowValue dOut = emitNode(nodes, "multiply", {fwdAcc, emitNode(nodes, "subtract", {gradAcc, rowDot})});
    resAcc = emitNode(nodes, "Where", {validMask, dOut, zeroAcc1});
  }

  const RowValue resTyped = (accT == outT) ? resAcc : emitNode(nodes, "cast", {resAcc}, {asOut});
  std::vector<ArgBinding> outDims;
  outDims.reserve(outOp.shape.size());
  for (LongType dim : outOp.shape) outDims.push_back(litI(dim));
  nodes.push_back(RowGraphNode{"reshape", {resTyped}, RowValue::output(0), std::move(outDims), {}, {}});
  return true;
}

// Builds an O(N log N) RowGraph for scatter_{upd,add,sub,mul,div,max,min} and scatter_nd* when
// rows * outputs > kScatterIndexOwnerWork.
bool buildLargeScatterRowGraph(const SlotDescriptor& s, const IndexMovement& m, RowGraph& graph) {
  if (s.outputs.size() != 1) return false;
  const SlotOperand& outOp = s.outputs[0];
  const LongType outElems = outOp.elements();
  if (outElems <= 0 || outOp.shape.empty()) return false;
  const int idxOpIdx = m.indexOperand;
  const int updOpIdx = m.updatesOperand;
  const int baseOpIdx = m.dataOperand;
  if (idxOpIdx < 0 || updOpIdx < 0 || static_cast<size_t>(idxOpIdx) >= s.inputs.size() ||
      static_cast<size_t>(updOpIdx) >= s.inputs.size())
    return false;
  if (baseOpIdx >= 0 && static_cast<size_t>(baseOpIdx) >= s.inputs.size()) return false;
  const SlotOperand& idxOp = s.inputs[static_cast<size_t>(idxOpIdx)];
  const SlotOperand& updOp = s.inputs[static_cast<size_t>(updOpIdx)];
  const DataType outT = outOp.type;
  const DataType updT = updOp.type;
  const DataType idxT = idxOp.type;
  if (!DataTypeUtils::isZ(idxT) || idxT == DataType::BOOL) return false;
  if (outT == DataType::UNKNOWN || DataTypeUtils::isS(outT)) return false;

  const bool singleAxis = (m.indexDepth == 0);
  if (singleAxis && m.axis != 0) return false;
  LongType depth = 1;
  LongType rows = 0;
  LongType numSlices = 0;
  std::vector<LongType> targets;
  if (singleAxis) {
    rows = idxOp.elements();
    numSlices = outOp.shape[0];
    targets = {numSlices};
  } else {
    if (idxOp.shape.empty()) return false;
    depth = idxOp.shape.back();
    if (depth < 1 || depth > static_cast<LongType>(outOp.shape.size())) return false;
    rows = idxOp.elements() / depth;
    targets.assign(outOp.shape.begin(), outOp.shape.begin() + depth);
    numSlices = 1;
    for (LongType t : targets) numSlices *= t;
  }
  if (rows <= 0 || numSlices <= 0) return false;
  const LongType sliceLen = outElems / numSlices;
  if (updOp.elements() != rows * sliceLen) return false;
  if (baseOpIdx >= 0 && s.inputs[static_cast<size_t>(baseOpIdx)].elements() != outElems) return false;

  const bool isReplace = (m.monoid == IndexMonoid::REPLACE);
  const bool boolWork = isReplace && (outT == DataType::BOOL);
  const bool fp8Work = isReplace && (outT == DataType::FLOAT8 || outT == DataType::FLOAT8_E5M2);
  DataType accT = outT;
  if (boolWork || fp8Work) {
    accT = DataType::UINT8;
  } else if (!isReplace) {
    if (outT == DataType::BOOL || outT == DataType::FLOAT8 || outT == DataType::FLOAT8_E5M2) return false;
    accT = scatterUpdateComputeType(outT);
  }

  graph = RowGraph{};
  graph.opLabel = "large_scatter";
  graph.realInputs = static_cast<int>(s.inputs.size());
  graph.realOutputs = 1;
  graph.rank = -1;
  for (int idx = 1; idx < graph.realInputs; ++idx) graph.anyRankInputs.push_back(idx);
  auto& nodes = graph.nodes;
  const ArgBinding asI64 = litI(static_cast<LongType>(DataType::INT64));
  const ArgBinding asI32 = litI(static_cast<LongType>(DataType::INT32));
  const ArgBinding asU8 = litI(static_cast<LongType>(DataType::UINT8));
  const ArgBinding asAcc = litI(static_cast<LongType>(accT));
  const ArgBinding asOut = litI(static_cast<LongType>(outT));

  // Flatten and linearize indices to rank-1 [rows] INT64 in [0, numSlices), invalid -> numSlices.
  const RowValue idx64 =
      (idxT == DataType::INT64) ? RowValue::input(idxOpIdx) : emitNode(nodes, "cast", {RowValue::input(idxOpIdx)}, {asI64});
  RowValue linIdx = idx64;
  RowValue zerosR = idx64;
  if (singleAxis) {
    linIdx = emitNode(nodes, "reshape", {idx64}, {litI(rows)});
    zerosR = emitNode(nodes, "zeros_as", {linIdx});
  } else {
    const RowValue idx2d = emitNode(nodes, "reshape", {idx64}, {litI(rows), litI(depth)});
    const RowValue col0 = emitNode(
        nodes, "reshape",
        {emitNode(nodes, "slice", {idx2d}, {litI(0), litI(0), litI(rows), litI(1)})},
        {litI(rows)});
    zerosR = emitNode(nodes, "zeros_as", {col0});
    linIdx = idx2d;
  }
  const RowValue zero1 = emitSlice1d(nodes, zerosR, 0, 1);
  const RowValue one1 = emitNode(nodes, "set_scalar", {zero1}, {}, {litD(1.0)});
  const RowValue s1 = emitNode(nodes, "set_scalar", {zero1}, {}, {litD(static_cast<double>(numSlices))});

  RowValue key = zerosR;
  if (singleAxis) {
    const RowValue valid = emitNode(
        nodes, "boolean_and",
        {emitNode(nodes, "greater_equal", {linIdx, zero1}), emitNode(nodes, "less", {linIdx, s1})});
    key = emitNode(nodes, "Where", {valid, linIdx, s1});
  } else {
    const RowValue idx2d = linIdx;
    RowValue acc = zerosR;
    RowValue allValid = emitNode(nodes, "equals", {zerosR, zerosR});
    for (LongType dIdx = 0; dIdx < depth; ++dIdx) {
      const RowValue col = emitNode(
          nodes, "reshape",
          {emitNode(nodes, "slice", {idx2d}, {litI(0), litI(dIdx), litI(rows), litI(1)})},
          {litI(rows)});
      const RowValue lim = emitNode(nodes, "set_scalar", {zero1}, {}, {litD(static_cast<double>(targets[static_cast<size_t>(dIdx)]))});
      const RowValue ok = emitNode(
          nodes, "boolean_and",
          {emitNode(nodes, "greater_equal", {col, zero1}), emitNode(nodes, "less", {col, lim})});
      allValid = emitNode(nodes, "boolean_and", {allValid, ok});
      acc = (dIdx == 0) ? col : emitNode(nodes, "add", {emitNode(nodes, "multiply", {acc, lim}), col});
    }
    key = emitNode(nodes, "Where", {allValid, acc, s1});
  }

  auto prepareTensor = [&](RowValue raw, DataType rawT, LongType dim0) -> RowValue {
    RowValue v = raw;
    if (fp8Work) {
      if (rawT != outT) v = emitNode(nodes, "cast", {v}, {asOut});
      v = emitNode(nodes, "bitcast", {v}, {asU8});
    } else if (boolWork) {
      if (rawT != DataType::BOOL) v = emitNode(nodes, "cast", {v}, {asOut});
      v = emitNode(nodes, "cast", {v}, {asU8});
    } else if (rawT != accT) {
      v = emitNode(nodes, "cast", {v}, {asAcc});
    }
    return (sliceLen > 1) ? emitNode(nodes, "reshape", {v}, {litI(dim0), litI(sliceLen)})
                          : emitNode(nodes, "reshape", {v}, {litI(dim0)});
  };

  const RowValue updAcc = prepareTensor(RowValue::input(updOpIdx), updT, rows);
  const RowValue zeroAcc1 = emitNode(nodes, "cast", {zero1}, {asAcc});
  RowValue baseAcc = zeroAcc1;
  if (baseOpIdx >= 0) {
    baseAcc = prepareTensor(RowValue::input(baseOpIdx), s.inputs[static_cast<size_t>(baseOpIdx)].type, numSlices);
  } else {
    baseAcc = (sliceLen > 1)
                  ? emitNode(nodes, "tile", {emitNode(nodes, "reshape", {zeroAcc1}, {litI(1), litI(1)})},
                             {litI(numSlices), litI(sliceLen)})
                  : emitNode(nodes, "tile", {zeroAcc1}, {litI(numSlices)});
  }

  RowValue sortedKeys = key;
  RowValue order64 = emitIota1d(nodes, one1, rows);
  if (rows > 1) {
    const auto sorted = emitStableAscSortInt64(nodes, key, rows);
    sortedKeys = sorted.first;
    order64 = sorted.second;
  }

  const RowValue sRange = emitIota1d(nodes, one1, numSlices + 1);
  const RowValue bounds = emitBinarySearchLoop(nodes, sortedKeys, sRange, rows, /*upperBound=*/false);
  const RowValue starts = emitSlice1d(nodes, bounds, 0, numSlices);
  const RowValue ends = emitSlice1d(nodes, bounds, 1, numSlices);
  const RowValue hit1d = emitNode(nodes, "greater", {ends, starts});
  const RowValue hitMask =
      (sliceLen > 1) ? emitNode(nodes, "reshape", {hit1d}, {litI(numSlices), litI(1)}) : hit1d;
  const RowValue lastIdx = emitNode(nodes, "maximum", {emitNode(nodes, "subtract", {ends, one1}), zero1});

  RowValue outAcc = baseAcc;
  if (isReplace) {
    // Last update targeting each slice wins (top_k breaks equal-key ties by ia < ib -> ends[s] - 1 is last).
    const RowValue lastOrd = emitNode(nodes, "gather", {order64, lastIdx}, {litI(0)}, {}, {litB(false)});
    const RowValue lastUpd = emitNode(nodes, "gather", {updAcc, lastOrd}, {litI(0)}, {}, {litB(false)});
    outAcc = emitNode(nodes, "Where", {hitMask, lastUpd, baseAcc});
  } else {
    const RowValue sortedUpd =
        (rows > 1) ? emitNode(nodes, "gather", {updAcc, order64}, {litI(0)}, {}, {litB(false)}) : updAcc;
    RowValue segVal = zeroAcc1;
    if ((m.monoid == IndexMonoid::ADD || m.monoid == IndexMonoid::SUB) && DataTypeUtils::isZ(accT)) {
      RowValue prefix = sortedUpd;
      if (rows > 1) {
        std::vector<ArgBinding> cumArgs = {litI(0), litI(0)};
        if (sliceLen > 1) cumArgs.push_back(litI(0));
        prefix = emitNode(nodes, "cumsum", {sortedUpd}, std::move(cumArgs));
      }
      const RowValue endSum = emitNode(nodes, "gather", {prefix, lastIdx}, {litI(0)}, {}, {litB(false)});
      const RowValue hasPrev1d = emitNode(nodes, "greater", {starts, zero1});
      const RowValue hasPrev =
          (sliceLen > 1) ? emitNode(nodes, "reshape", {hasPrev1d}, {litI(numSlices), litI(1)}) : hasPrev1d;
      const RowValue prevIdx = emitNode(nodes, "maximum", {emitNode(nodes, "subtract", {starts, one1}), zero1});
      const RowValue prevSum = emitNode(
          nodes, "Where",
          {hasPrev, emitNode(nodes, "gather", {prefix, prevIdx}, {litI(0)}, {}, {litB(false)}), zeroAcc1});
      segVal = emitNode(nodes, "subtract", {endSum, prevSum});
    } else {
      SegScanOp scanOp = SegScanOp::SUM;
      if (m.monoid == IndexMonoid::MUL || m.monoid == IndexMonoid::DIV) scanOp = SegScanOp::PROD;
      else if (m.monoid == IndexMonoid::MAX) scanOp = SegScanOp::MAX;
      else if (m.monoid == IndexMonoid::MIN) scanOp = SegScanOp::MIN;
      RowValue scanOut = sortedUpd;
      if (rows > 1) {
        const RowValue iota = emitIota1d(nodes, one1, rows);
        const RowValue prevKeyIdx = emitNode(nodes, "maximum", {emitNode(nodes, "subtract", {iota, one1}), zero1});
        const RowValue prevKeys = emitNode(nodes, "gather", {sortedKeys, prevKeyIdx}, {litI(0)}, {}, {litB(false)});
        const RowValue headBool = emitNode(
            nodes, "boolean_or",
            {emitNode(nodes, "equals", {iota, zero1}), emitNode(nodes, "not_equals", {sortedKeys, prevKeys})});
        const RowValue headFlag = emitNode(nodes, "cast", {headBool}, {asI32});
        scanOut = emitSegmentedScanLoop(nodes, sortedUpd, headFlag, iota, rows, sliceLen, scanOp,
                                        DataTypeUtils::isR(accT));
      }
      segVal = emitNode(nodes, "gather", {scanOut, lastIdx}, {litI(0)}, {}, {litB(false)});
    }
    RowValue combined = baseAcc;
    switch (m.monoid) {
      case IndexMonoid::ADD: combined = emitNode(nodes, "add", {baseAcc, segVal}); break;
      case IndexMonoid::SUB: combined = emitNode(nodes, "subtract", {baseAcc, segVal}); break;
      case IndexMonoid::MUL: combined = emitNode(nodes, "multiply", {baseAcc, segVal}); break;
      case IndexMonoid::DIV: combined = emitNode(nodes, "divide", {baseAcc, segVal}); break;
      case IndexMonoid::MAX:
      case IndexMonoid::MIN: {
        const char* cmpOp = (m.monoid == IndexMonoid::MAX) ? "greater" : "less";
        if (DataTypeUtils::isR(accT)) {
          const RowValue bNan = emitNode(nodes, "not_equals", {baseAcc, baseAcc});
          const RowValue sNan = emitNode(nodes, "not_equals", {segVal, segVal});
          const RowValue pickSeg = emitNode(
              nodes, "boolean_and",
              {emitNode(nodes, "boolean_not", {bNan}),
               emitNode(nodes, "boolean_or", {sNan, emitNode(nodes, cmpOp, {segVal, baseAcc})})});
          combined = emitNode(nodes, "Where", {pickSeg, segVal, baseAcc});
        } else {
          combined = emitNode(nodes, "Where", {emitNode(nodes, cmpOp, {segVal, baseAcc}), segVal, baseAcc});
        }
        break;
      }
      default: return false;
    }
    outAcc = emitNode(nodes, "Where", {hitMask, combined, baseAcc});
  }

  std::vector<ArgBinding> outDims;
  outDims.reserve(outOp.shape.size());
  for (LongType dim : outOp.shape) outDims.push_back(litI(dim));
  if (fp8Work) {
    const RowValue reshaped = emitNode(nodes, "reshape", {outAcc}, std::move(outDims));
    nodes.push_back(RowGraphNode{"bitcast", {reshaped}, RowValue::output(0), {asOut}, {}, {}});
  } else if (boolWork || accT != outT) {
    const RowValue reshaped = emitNode(nodes, "reshape", {outAcc}, std::move(outDims));
    nodes.push_back(RowGraphNode{"cast", {reshaped}, RowValue::output(0), {asOut}, {}, {}});
  } else {
    nodes.push_back(RowGraphNode{"reshape", {outAcc}, RowValue::output(0), std::move(outDims), {}, {}});
  }
  return true;
}

bool buildLargeScatterIndexRowGraph(const SlotDescriptor& s, const IndexMovement& m, RowGraph& graph) {
  if (m.segmentRows == SegmentRowForm::SOFTMAX || m.segmentRows == SegmentRowForm::SOFTMAX_GRADIENT)
    return buildLargeSegmentSoftmaxRowGraph(s, m, graph);
  if (m.segmentRows != SegmentRowForm::NONE) return false;
  if (m.segment != SegmentReduction::NONE) {
    if (s.outputs.size() != 1) return false;
    return buildLargeSegmentRowGraph(s.inputs, s.outputs[0], m, DataType::UNKNOWN, graph);
  }
  return buildLargeScatterRowGraph(s, m, graph);
}

// Splices single-output `sub` (whose final node writes RowValue::output(0) and uses only LITERAL ArgBindings)
// into `parent` in place of node `nodeIdx`, remapping every downstream NODE / shapeValueNode reference.
RowGraph spliceSubgraphIntoRowGraph(const RowGraph& parent, size_t nodeIdx, const RowGraph& sub) {
  const RowGraphNode& target = parent.nodes[nodeIdx];
  const int base = static_cast<int>(nodeIdx);
  const int delta = static_cast<int>(sub.nodes.size()) - 1;
  auto remapParentIdx = [&](int idx) -> int {
    return idx < base ? idx : idx + delta;
  };
  auto remapParentVal = [&](RowValue& v) {
    if (v.kind != RowValue::Kind::NODE) return;
    v.index = remapParentIdx(v.index);
    if (v.guardArgIndex >= 0 && v.guardAltIndex >= 0) v.guardAltIndex = remapParentIdx(v.guardAltIndex);
  };
  std::function<void(ArgBinding&)> remapParentArg = [&](ArgBinding& b) {
    if (b.kind == ArgBinding::Kind::SHAPE && b.shapeValueNode >= 0) b.shapeValueNode = remapParentIdx(b.shapeValueNode);
    if (b.kind == ArgBinding::Kind::ARITH) {
      for (ArgBinding& term : b.arithTerms) remapParentArg(term);
    }
  };

  RowGraph out = parent;
  out.nodes.clear();
  out.nodes.reserve(parent.nodes.size() + sub.nodes.size() - 1);
  for (size_t k = 0; k < nodeIdx; ++k) out.nodes.push_back(parent.nodes[k]);
  for (size_t j = 0; j < sub.nodes.size(); ++j) {
    RowGraphNode sn = sub.nodes[j];
    for (RowValue& op : sn.operands) {
      if (op.kind == RowValue::Kind::INPUT) {
        op = target.operands.at(static_cast<size_t>(op.index));
      } else if (op.kind == RowValue::Kind::NODE) {
        op.index += base;
        if (op.guardArgIndex >= 0 && op.guardAltIndex >= 0) op.guardAltIndex += base;
      }
    }
    if (sn.result.kind == RowValue::Kind::OUTPUT) {
      sn.result = (target.result.kind == RowValue::Kind::OUTPUT) ? target.result : RowValue::node(base + delta);
    } else if (sn.result.kind == RowValue::Kind::NODE) {
      sn.result.index += base;
    }
    for (RowValue& mr : sn.moreResults) {
      if (mr.kind == RowValue::Kind::NODE) mr.index += base;
    }
    for (ArgBinding& a : sn.iArgs) {
      if (a.kind == ArgBinding::Kind::SHAPE && a.shapeValueNode >= 0) a.shapeValueNode += base;
    }
    out.nodes.push_back(std::move(sn));
  }
  for (size_t k = nodeIdx + 1; k < parent.nodes.size(); ++k) {
    RowGraphNode pn = parent.nodes[k];
    for (RowValue& op : pn.operands) remapParentVal(op);
    remapParentVal(pn.result);
    for (RowValue& mr : pn.moreResults) remapParentVal(mr);
    for (ArgBinding& a : pn.iArgs) remapParentArg(a);
    out.nodes.push_back(std::move(pn));
  }
  return out;
}

// Constant-size O(M log M + P * inner) RowGraph for large or runtime-move TAD_SLOT_MOVE
// (`legacy_shuffle`). Avoids unrolling M `select` branches into an ExprGraph (which blows
// the stack and fails past kMaxDescribedValues).
bool tadSlotMoveNeedsLargeGraph(const SlotDescriptor& s) {
  if (s.iArgs.empty() || s.iArgs[0] <= 0) return false;
  const int count = static_cast<int>(s.iArgs[0]);
  if (s.inputs.size() != static_cast<size_t>(3 * count) || s.outputs.size() != static_cast<size_t>(2 * count)) {
    return false;
  }
  for (int pair = 0; pair < count; ++pair) {
    const SlotOperand& x = s.inputs[static_cast<size_t>(pair)];
    const SlotOperand& moves = s.inputs[static_cast<size_t>(2 * count + pair)];
    const LongType moveCount = moves.elements() / 2;
    if (moveCount > 64) return true;
    if (x.elements() != 0 && moveCount > 0 &&
        (!moves.valuesKnown || moves.values.size() != static_cast<size_t>(moves.elements()))) {
      return true;
    }
  }
  return false;
}

bool buildLargeTadSlotMoveRowGraph(const SlotDescriptor& s, RowGraph& graph, std::string& reason) {
  auto reject = [&](const std::string& why) {
    reason = "TAD_SLOT_MOVE: " + why;
    return false;
  };
  if (s.iArgs.empty() || s.iArgs[0] <= 0 || s.iArgs[0] > static_cast<LongType>(s.inputs.size() / 3))
    return reject("positive payload count and three inputs per pair required");
  const int count = static_cast<int>(s.iArgs[0]);
  if (s.inputs.size() != static_cast<size_t>(3 * count) || s.outputs.size() != static_cast<size_t>(2 * count))
    return reject("paired x/z outputs and INT32 move vectors required");

  struct PairPlan {
    int pair = 0;
    std::vector<LongType> shape;
    LongType elements = 0;
    DataType storage = DataType::UNKNOWN;
    std::vector<int> axes;
    LongType slots = 1;
    LongType innerElems = 1;
    bool onePayload = false;
    LongType moveCount = 0;
  };
  std::vector<PairPlan> plans;
  plans.reserve(static_cast<size_t>(count));

  size_t argument = 1;
  for (int pair = 0; pair < count; ++pair) {
    const SlotOperand& x = s.inputs[static_cast<size_t>(pair)];
    const SlotOperand& z = s.inputs[static_cast<size_t>(count + pair)];
    const SlotOperand& moves = s.inputs[static_cast<size_t>(2 * count + pair)];
    const SlotOperand& outX = s.outputs[static_cast<size_t>(pair)];
    const SlotOperand& outZ = s.outputs[static_cast<size_t>(count + pair)];
    if (x.shape != z.shape || x.shape != outX.shape || x.shape != outZ.shape ||
        x.type != z.type || x.type != outX.type || x.type != outZ.type)
      return reject("payload/output shapes and storage must match within each pair");
    if (DataTypeUtils::isS(x.type)) return reject("string payloads are unsupported in large TAD_SLOT_MOVE");
    if (argument >= s.iArgs.size() || s.iArgs[argument] <= 0 ||
        s.iArgs[argument] > static_cast<LongType>(s.iArgs.size() - argument - 1))
      return reject("missing or truncated positive TAD dimension vector");
    const LongType dimensions = s.iArgs[argument++];
    std::vector<int> axes;
    for (LongType d = 0; d < dimensions; ++d) {
      const LongType axis = s.iArgs[argument++];
      if (axis < 0 || axis >= static_cast<LongType>(x.shape.size()) ||
          std::find(axes.begin(), axes.end(), static_cast<int>(axis)) != axes.end())
        return reject("TAD dimensions must be distinct nonnegative axes within rank");
      axes.push_back(static_cast<int>(axis));
    }
    if (x.shape.size() == 1) axes.clear();
    const LongType moveElements = moves.empty() ? 0 : moves.elements();
    if (moves.type != DataType::INT32 || moves.shape.size() > 1 || moveElements % 2 != 0)
      return reject("slot moves must be an even-length INT32 vector");

    PairPlan q;
    q.pair = pair;
    q.shape = x.shape;
    q.elements = x.empty() ? 0 : x.elements();
    q.storage = x.type;
    q.axes = std::move(axes);
    for (size_t a = 0; a < q.shape.size(); ++a) {
      const bool inInner = std::find(q.axes.begin(), q.axes.end(), static_cast<int>(a)) != q.axes.end();
      if (inInner) q.innerElems *= q.shape[a];
      else q.slots *= q.shape[a];
    }
    q.onePayload = x.id != SlotOperand::kUnwiredOperand && x.id == z.id;
    for (const auto& views : s.sameInputViews) {
      if (views.first == pair && views.second == count + pair) q.onePayload = true;
    }
    const LongType slotIds = q.onePayload ? q.slots : 2 * q.slots;
    q.moveCount = moveElements / 2;
    if (q.elements != 0 && q.moveCount > slotIds) return reject("more moves than payload slots");
    if (q.elements != 0 && q.moveCount > 0 && moves.valuesKnown &&
        moves.values.size() == static_cast<size_t>(moveElements)) {
      std::vector<uint8_t> seenDest(static_cast<size_t>(slotIds), 0);
      for (LongType m = 0; m < moveElements; ++m) {
        const double value = moves.values[static_cast<size_t>(m)];
        if (!(value >= 0.0 && value < static_cast<double>(slotIds) && value <= 2147483647.0))
          return reject("slot id outside the payload slot space");
        const LongType id = static_cast<LongType>(value);
        if (value != static_cast<double>(id)) return reject("nonintegral slot id");
        if (m >= q.moveCount) {
          if (seenDest[static_cast<size_t>(id)] != 0) return reject("destination slot is written twice");
          seenDest[static_cast<size_t>(id)] = 1;
        }
      }
    }
    plans.push_back(std::move(q));
  }
  if (argument != s.iArgs.size()) return reject("unexpected trailing dimension arguments");

  graph = RowGraph{};
  graph.opLabel = "large_tad_slot_move";
  graph.realInputs = 3 * count;
  graph.realOutputs = 2 * count;
  graph.rank = -1;
  for (int idx = 1; idx < graph.realInputs; ++idx) graph.anyRankInputs.push_back(idx);
  auto& nodes = graph.nodes;
  const ArgBinding asI64 = litI(static_cast<LongType>(DataType::INT64));

  std::vector<RowValue> outXNodes(static_cast<size_t>(count));
  std::vector<RowValue> outZNodes(static_cast<size_t>(count));

  for (int pair = 0; pair < count; ++pair) {
    const PairPlan& q = plans[static_cast<size_t>(pair)];
    const RowValue xIn = RowValue::input(pair);
    const RowValue zIn = RowValue::input(count + pair);
    const RowValue movesIn = RowValue::input(2 * count + pair);
    const ArgBinding asT = litI(static_cast<LongType>(q.storage));

    if (q.elements == 0 || q.moveCount == 0) {
      outXNodes[static_cast<size_t>(pair)] = emitNode(nodes, "cast", {xIn}, {asT});
      outZNodes[static_cast<size_t>(pair)] = emitNode(nodes, "cast", {zIn}, {asT});
      continue;
    }

    const int rank = static_cast<int>(q.shape.size());
    std::vector<int> perm;
    perm.reserve(static_cast<size_t>(rank));
    for (int a = 0; a < rank; ++a) {
      if (std::find(q.axes.begin(), q.axes.end(), a) == q.axes.end()) perm.push_back(a);
    }
    for (int a = 0; a < rank; ++a) {
      if (std::find(q.axes.begin(), q.axes.end(), a) != q.axes.end()) perm.push_back(a);
    }
    bool needPerm = false;
    for (int i = 0; i < rank; ++i) {
      if (perm[static_cast<size_t>(i)] != i) {
        needPerm = true;
        break;
      }
    }
    std::vector<ArgBinding> permArgs, invPermArgs, outerInnerShapeArgs;
    if (needPerm) {
      std::vector<int> invPerm(static_cast<size_t>(rank), 0);
      for (int i = 0; i < rank; ++i) {
        permArgs.push_back(litI(perm[static_cast<size_t>(i)]));
        invPerm[static_cast<size_t>(perm[static_cast<size_t>(i)])] = i;
      }
      for (int i = 0; i < rank; ++i) invPermArgs.push_back(litI(invPerm[static_cast<size_t>(i)]));
    }
    for (int a : perm) outerInnerShapeArgs.push_back(litI(q.shape[static_cast<size_t>(a)]));

    const RowValue xPerm = needPerm ? emitNode(nodes, "permute", {xIn}, permArgs) : xIn;
    const RowValue x2d = emitNode(nodes, "reshape", {xPerm}, {litI(q.slots), litI(q.innerElems)});
    RowValue pool = x2d;
    const LongType P = q.onePayload ? q.slots : 2 * q.slots;
    if (!q.onePayload) {
      const RowValue zPerm = needPerm ? emitNode(nodes, "permute", {zIn}, permArgs) : zIn;
      const RowValue z2d = emitNode(nodes, "reshape", {zPerm}, {litI(q.slots), litI(q.innerElems)});
      pool = emitNode(nodes, "concat", {x2d, z2d}, {litI(0)});
    }

    const LongType M = q.moveCount;
    const RowValue srcs32 = emitSlice1d(nodes, movesIn, 0, M);
    const RowValue dsts32 = emitSlice1d(nodes, movesIn, M, M);
    const RowValue srcs64 = emitNode(nodes, "cast", {srcs32}, {asI64});
    const RowValue dsts64 = emitNode(nodes, "cast", {dsts32}, {asI64});
    RowValue sortedDsts = dsts64;
    RowValue sortedSrcs = srcs64;
    if (M > 1) {
      const auto sorted = emitStableAscSortInt64(nodes, dsts64, M);
      sortedDsts = sorted.first;
      sortedSrcs = emitNode(nodes, "gather", {srcs64, sorted.second}, {litI(0)}, {}, {litB(false)});
    }
    const RowValue zerosM = emitNode(nodes, "zeros_as", {dsts64});
    const RowValue zero1 = emitSlice1d(nodes, zerosM, 0, 1);
    const RowValue one1 = emitNode(nodes, "set_scalar", {zero1}, {}, {litD(1.0)});
    const RowValue m1 = emitNode(nodes, "set_scalar", {zero1}, {}, {litD(static_cast<double>(M))});
    const RowValue mMinus1 = emitNode(nodes, "set_scalar", {zero1}, {}, {litD(static_cast<double>(M - 1))});
    const RowValue pRange = emitIota1d(nodes, one1, P);
    const RowValue pos = emitBinarySearchLoop(nodes, sortedDsts, pRange, M, /*upperBound=*/false);
    const RowValue clampedPos = emitNode(nodes, "minimum", {pos, mMinus1});
    const RowValue foundDst = emitNode(nodes, "gather", {sortedDsts, clampedPos}, {litI(0)}, {}, {litB(false)});
    const RowValue matched = emitNode(
        nodes, "boolean_and",
        {emitNode(nodes, "less", {pos, m1}), emitNode(nodes, "equals", {foundDst, pRange})});
    const RowValue candSrc = emitNode(nodes, "gather", {sortedSrcs, clampedPos}, {litI(0)}, {}, {litB(false)});
    const RowValue gatherIdx = emitNode(nodes, "Where", {matched, candSrc, pRange});

    // Write gathered rows into scratch before any pair writes back to in-place outputs.
    const RowValue outPool = emitNode(nodes, "gather", {pool, gatherIdx}, {litI(0)}, {}, {litB(false)});
    auto unpack = [&](RowValue slice2d) -> RowValue {
      const RowValue shaped = emitNode(nodes, "reshape", {slice2d}, outerInnerShapeArgs);
      return needPerm ? emitNode(nodes, "permute", {shaped}, invPermArgs) : shaped;
    };
    if (q.onePayload) {
      const RowValue resX = unpack(outPool);
      outXNodes[static_cast<size_t>(pair)] = resX;
      outZNodes[static_cast<size_t>(pair)] = resX;
    } else {
      const RowValue outX2d =
          emitNode(nodes, "slice", {outPool}, {litI(0), litI(0), litI(q.slots), litI(q.innerElems)});
      const RowValue outZ2d =
          emitNode(nodes, "slice", {outPool}, {litI(q.slots), litI(0), litI(q.slots), litI(q.innerElems)});
      outXNodes[static_cast<size_t>(pair)] = unpack(outX2d);
      outZNodes[static_cast<size_t>(pair)] = unpack(outZ2d);
    }
  }

  for (int pair = 0; pair < count; ++pair) {
    const ArgBinding asT = litI(static_cast<LongType>(plans[static_cast<size_t>(pair)].storage));
    nodes.push_back(RowGraphNode{"cast", {outXNodes[static_cast<size_t>(pair)]}, RowValue::output(pair), {asT}, {}, {}});
    nodes.push_back(
        RowGraphNode{"cast", {outZNodes[static_cast<size_t>(pair)]}, RowValue::output(count + pair), {asT}, {}, {}});
  }
  return true;
}

}  // namespace large_indexed

void describeScatterIndex(RowDispatch& d) {
  d.kind = RowProgramKind::SCATTER_INDEX;
  const ScatterIndexProgram program = dispatchScatterIndexProgram(d);
  if (!program.supported()) {
    if (program.reason.find("past its bound of ") != std::string::npos) {
      const IndexMovement& movement = d.movementOverride != nullptr ? *d.movementOverride : d.row->indexMovement;
      RowGraph largeGraph;
      if (large_indexed::buildLargeScatterIndexRowGraph(d.slot, movement, largeGraph)) {
        RowDispatch attempt;
        attempt.slot = d.slot;
        attempt.row = d.row;
        attempt.movementOverride = d.movementOverride;
        describeRowGraph(attempt, d.row, largeGraph);
        if (attempt.nativeReason.empty()) {
          d = std::move(attempt);
          return;
        }
      }
    }
    return decline(d, program.reason);
  }
  // ADR-0194: a row-shaped segment program reads its extents and its segment
  // count (segment_softmax's iArg 0; a GRADIENT reads its gradient's extent 0)
  // from the dispatch's SHAPE_TABLE, so its artifact holds no size.
  if (program.rowShaped()) {
    if (program.rowForm != SegmentRowForm::GRADIENT) d.shapeTableIArgs = {0};
    std::vector<LongType> derivedCounts{kernel_templates::elementsOf(program.shape)};
    if (program.copiesIds()) derivedCounts.push_back(kernel_templates::elementsOf(program.idsCopyShape));
    appendRuntimeShapeTable(d, derivedCounts);
    const ScatterIndexProgram runtime = dispatchScatterIndexProgram(d);
    if (!runtime.supported()) return decline(d, runtime.reason);
  }
  // scatter_* / scatter_nd_* asked to check their indices (checkIndices, bArg 1; lock is bArg 0, as
  // IndexMovementSlot.cpp's guard reads it) on a lane binding device memory claim the kernel status record with
  // the first out-of-range index row, as native's device kernel does (KERNEL_STATUS_SCATTER_INDEX / _ND_INDEX); the
  // row's update is skipped either way. On a host-memory lane every index is host-actual when the segment runs and
  // the plan's host guard refuses a bad one first (ADR-0145), so the kernel records nothing. A program with no index
  // row reads no index (native returns first), and a row-shaped segment program checks none.
  if (!program.rowShaped() && !program.segmented() && program.rows > 0 && d.slot.bArgs.size() > 1 &&
      d.slot.bArgs[1] != 0 && dispatchRecordsKernelStatus(d.slot.device)) {
    appendKernelStatusRecord(d, program.singleAxis ? KERNEL_STATUS_SCATTER_INDEX : KERNEL_STATUS_SCATTER_ND_INDEX);
    const ScatterIndexProgram recording = dispatchScatterIndexProgram(d);
    if (!recording.supported()) return decline(d, recording.reason);
  }
  // segment_* / unsorted_segment_* validate their ids on every call. On a lane binding device memory the ids the host
  // guard could not read (device-resident, or produced by an op of the plan) are the program's to check: it claims the
  // record with the first row breaking native's rule, as helpers/cuda/segment.cu's check kernels do
  // (KERNEL_STATUS_SEGMENT_IDS_ORDER for sorted ids, _RANGE for unsorted ones), and drops a row naming no class either
  // way. A DROP_OUTSIDE fold (ADR-0204 (a)) validates nothing.
  const IndexMovement& movement = d.movementOverride != nullptr ? *d.movementOverride : d.row->indexMovement;
  if (program.segmented() && movement.keyDomain == SegmentKeyDomain::VALIDATE && program.rows > 0 &&
      dispatchRecordsKernelStatus(d.slot.device)) {
    appendKernelStatusRecord(d, program.sortedSegments ? KERNEL_STATUS_SEGMENT_IDS_ORDER
                                                       : KERNEL_STATUS_SEGMENT_IDS_RANGE);
    const ScatterIndexProgram recording = dispatchScatterIndexProgram(d);
    if (!recording.supported()) return decline(d, recording.reason);
  }
  // A sorted segment_* keeps OP_TRAIT_DYNAMIC_OUTPUT_SIZE: its extent (one past
  // the last id) changes with the ids, so only a lane that sizes data-dependent
  // extents may hold it. That lane sizes it exactly before launch from the op's
  // shape function over the guard-held ids (hostShapesDataDependentExtent,
  // DynamicOutputExtents.h); the program then reduces into that output.
  bindTypes(d, program.compute, program.storage);
}

void describeCompaction(RowDispatch& d) {
  d.kind = RowProgramKind::COMPACTION;
  d.compaction = describeCompactionContract(d.slot);
  if (!d.compaction.reason.empty()) return decline(d, d.compaction.reason);
  // ADR-0144: OP_TRAIT_DYNAMIC_OUTPUT_SIZE is set once on the op descriptor
  // for every arity a compaction op admits (DECLARE_TYPES runs once, not per
  // call) -- accurate for where/where_np's 1-input coordinate form and for
  // unique/unique_with_counts/listdiff, but not for Where's/where_np's
  // 3-input replacement/row-selection/broadcast-selection forms, whose
  // output describeCompactionContract just proved is already fixed by
  // broadcasting, never data-dependent in length. Narrow this dispatch's own
  // copy of the trait to what its contract actually describes, so a lane
  // with no data-dependent-extent support (RowDispatchTemplates.h's
  // admitDispatch) is never declined for an invocation whose output was
  // never data-dependent to begin with.
  CoordinateCompactionContract bound = d.compaction;
  widenCompactionContractToUpperBound(bound);
  bool anyDataDependent = false;
  for (bool dependent : bound.outputIsDataDependentLength) anyDataDependent = anyDataDependent || dependent;
  if (!anyDataDependent) d.slot.opTraits &= ~static_cast<uint64_t>(ops::OP_TRAIT_DYNAMIC_OUTPUT_SIZE);
  // where_np 3-input selection/replacement accepts an empty replacement when the
  // mask has no matches (copy x -> output) and accepts a replacement/y operand
  // whose dtype differs from x/output (cast y to output's dtype first).
  if (d.compaction.kind == KernelSpec::CompactionKind::WHERE_NP &&
      d.slot.inputs.size() == 3 && d.slot.outputs.size() == 1) {
    if (d.compaction.replacement && d.compaction.inputLengths.size() > 2 &&
        d.compaction.inputLengths[2] == 0) {
      describeCast(d, {1});
      return;
    }
    const DataType outType = d.slot.outputs[0].type;
    if (d.slot.inputs[2].type != outType) {
      std::vector<RowGraphNode> nodes;
      nodes.push_back(RowGraphNode{"cast", {RowValue::input(2)}, RowValue::node(0),
                                   {ArgBinding::typeOfOutput(0)}, {}, {}});
      nodes.push_back(RowGraphNode{"where_np", {RowValue::input(0), RowValue::input(1), RowValue::node(0)},
                                   RowValue::output(0), {}, {}, {}});
      RowGraph whereGraph{"where_np",
                          /*realInputs=*/3,
                          /*realOutputs=*/1,
                          /*rank=*/static_cast<int>(d.slot.outputs[0].shape.size()),
                          std::move(nodes),
                          {static_cast<int>(d.slot.inputs[0].shape.size()),
                           static_cast<int>(d.slot.inputs[1].shape.size()),
                           static_cast<int>(d.slot.inputs[2].shape.size())}};
      describeRowGraph(d, d.row, whereGraph);
      return;
    }
  }
  if (d.compaction.kind == KernelSpec::CompactionKind::NON_MAX_SUPPRESSION) {
    const DataType work = d.compaction.inputTypes.at(0) == DataType::DOUBLE ? DataType::DOUBLE : DataType::FLOAT32;
    bindTypes(d, work, work);
    return;
  }
  bindTypes(d, outputTypeOf(d.slot), outputTypeOf(d.slot));
}

void describeUpdater(RowDispatch& d, const KernelSpec* row) {
  d.kind = RowProgramKind::OPTIMIZER_UPDATER;
  d.optimizerUpdater = describeOptimizerUpdater(row->updaterKind);
  if (!d.optimizerUpdater.ok()) return decline(d, row->name + ": the updater kind has no central program");
  const SlotDescriptor& s = d.slot;
  const int operands = d.optimizerUpdater.operands;
  if (static_cast<int>(s.outputs.size()) != operands)
    return decline(d, row->name + ": the updater writes " + std::to_string(operands) + " outputs, the slot has " +
                          std::to_string(s.outputs.size()));
  const int inputs = static_cast<int>(s.inputs.size());
  if (inputs != operands && inputs != operands + d.optimizerUpdater.tArgs)
    return decline(d, row->name + ": the slot binds " + std::to_string(inputs) + " inputs, the updater takes " +
                          std::to_string(operands) + " (or " + std::to_string(operands + d.optimizerUpdater.tArgs) +
                          " with scalar tensors)");
  const DataType storage = s.outputs.front().type;
  if (!optimizerUpdaterStorageType(storage))
    return decline(d, row->name + ": the updater has no compute type for " + DataTypeUtils::asString(storage));
  for (int role = 0; role < operands; ++role) {
    const auto& input = s.inputs[static_cast<size_t>(role)];
    const auto& output = s.outputs[static_cast<size_t>(role)];
    // Native ADAM rejects an empty update (the other updater kinds permit
    // zero work). It cannot be turned into a successful zero-launch program.
    if (d.optimizerUpdater.kind == OptimizerUpdaterKind::ADAM && input.empty())
      return decline(d, row->name + ": native ADAM rejects an empty update");
    if (input.type != storage || output.type != storage || input.shape != s.outputs[0].shape ||
        output.shape != s.outputs[0].shape)
      return decline(d, row->name + ": gradient/state roles must share the output shape and native storage type");
  }
  if (inputs == operands && s.tArgs.size() != static_cast<size_t>(d.optimizerUpdater.tArgs))
    return decline(d, row->name + ": updater scalar hyperparameters are missing");
  for (int i = operands; i < inputs; ++i) {
    const auto& hyper = s.inputs[static_cast<size_t>(i)];
    if (hyper.elements() != 1) return decline(d, row->name + ": each tensor hyperparameter must be scalar");
    const char* why = optimizerUpdaterHyperparameterRejection(storage, hyper.type);
    if (why != nullptr) return decline(d, row->name + ": " + why);
  }
  bindTypes(d, optimizerUpdaterComputeType(storage), storage);
}

// kv_cache_update (llm_ops.cpp:598 CUSTOM_OP_IMPL(kv_cache_update, 4, 2, ...)):
// inputs (keyCache, valueCache, newKeys, newValues), outputs (outputKeyCache,
// outputValueCache). copies[0] is the key pair (cache ordinal 0, fresh
// ordinal 2, output role 0); copies[1] is the value pair (cache ordinal 1,
// fresh ordinal 3, output role 1) -- KvCacheStageHooks.h's runCacheUpdate
// derives both ordinal pairs from stage_.part the same way. startPosition
// here is only this call's representative sample (native defaults IArg 0 to
// 0 when absent, llm_ops.cpp:607); the family hook re-reads it fresh from
// d.slot.iArgs on every admission/emission instead of trusting this field.
void describeKvCacheUpdate(RowDispatch& d, const KernelSpec* row) {
  d.kind = RowProgramKind::KV_CACHE_UPDATE;
  const SlotDescriptor& s = d.slot;
  if (s.inputs.size() != 4 || s.outputs.size() != 2)
    return decline(d, row->name +
                          ": kv_cache_update needs 4 inputs (keyCache, valueCache, newKeys, newValues) and 2 outputs "
                          "(outputKeyCache, outputValueCache)");
  std::vector<KvCacheUpdateCopyFacts> copies(2);
  for (size_t i = 0; i < 2; ++i) {
    copies[i].cacheShape = s.inputs[i].shape;
    copies[i].freshShape = s.inputs[i + 2].shape;
    copies[i].outputShape = s.outputs[i].shape;
    copies[i].cacheType = s.inputs[i].type;
    copies[i].freshType = s.inputs[i + 2].type;
    copies[i].outputType = s.outputs[i].type;
  }
  const LongType startPosition = s.iArgs.empty() ? 0 : static_cast<LongType>(s.iArgs[0]);
  d.kvCacheUpdate = admitKvCacheUpdate(copies, startPosition);
  if (!d.kvCacheUpdate.ok()) return decline(d, row->name + ": " + d.kvCacheUpdate.reason);
  // Keep output 0 as the dispatch-level default only; the KV family binds
  // each copy stage to its own paired output/cache dtype in KvCacheStageHooks.
  const DataType storage = s.outputs[0].type;
  bindTypes(d, storage, storage);
}

// Static/present pairs share one cache position. Output 0 aliases static 0;
// the batched ABI also publishes every other static through its mutable input.
void describeKvScatter(RowDispatch& d, const KernelSpec* row) {
  d.kind = RowProgramKind::KV_SCATTER;
  const SlotDescriptor& s = d.slot;
  if (s.inputs.size() < 2 || s.inputs.size() % 2 != 0 || s.outputs.size() != 1)
    return decline(d, row->name + ": kv_scatter needs (static, present) pairs and 1 aliased output");
  if (s.inputs[0].shape != s.outputs[0].shape || s.inputs[0].type != s.outputs[0].type)
    return decline(d, row->name + ": kv_scatter output must alias input 0's shape and type exactly");
  const LongType cachePos = s.iArgs.empty() ? 0 : static_cast<LongType>(s.iArgs[0]);
  for (size_t pair = 0; pair < s.inputs.size() / 2; ++pair) {
    KvScatterFacts facts;
    facts.staticShape = s.inputs[2 * pair].shape;
    facts.presentShape = s.inputs[2 * pair + 1].shape;
    facts.staticType = s.inputs[2 * pair].type;
    facts.presentType = s.inputs[2 * pair + 1].type;
    if (!DataTypeUtils::isR(facts.staticType) || facts.staticType != s.inputs[0].type)
      return decline(d, row->name + ": kv_scatter pairs require one shared floating storage dtype");
    const auto program = admitKvScatter(facts, cachePos);
    if (!program.ok()) return decline(d, row->name + ": " + program.reason);
    if (pair == 0) d.kvScatter = program;
  }
  const DataType storage = s.outputs[0].type;
  bindTypes(d, storage, storage);
}

// kv_scatter_dynamic (kv_scatter.cpp:146 CUSTOM_OP_IMPL(kv_scatter_dynamic, 3, 1, ...)): numInputs
// % 3 == 0, groups = numInputs/3 groups of (static, present, position); position is shared by
// every group (kv_scatter.cpp:162-167 checks they are literally the same buffer -- a runtime
// buffer-identity fact this shape/dtype-level describer cannot see and does not need to: a
// mismatched position operand across groups is a native-level caller bug, not an admission
// concern). mode = IArg(0): 0 scatters present's own last row into static at the position
// tensor's device-resident VALUE (kv_scatter.cpp:182-190 kvCheckedScatterHost) -- read through
// ExprOp::INPUT_GATHER on the position operand itself, never baked as an iArg, because this is a
// per-decode-step value under CUDA-graph replay (ADR-0089/0106); 1 advances the shared position by
// one and takes exactly one group (kv_scatter.cpp:169-173). Both write their target through an
// in-place-written INPUT (setInPlaceWrittenInputs({0,2},3,3), kv_scatter.cpp:201), never the
// declared output (output 0 is an unrelated FLOAT32 [5] status record encoding raw int32 words as
// bit patterns, kv_scatter.h:83-93,125-127) -- the only row in this table whose family hook calls
// RowDispatch.h's DispatchIO::writeInput, so a lane without LaneInputWrite<Lane>::available
// declines before any write is attempted (KvCacheStageHooks.h kv_scatter_dynamic family).
void describeKvScatterDynamic(RowDispatch& d, const KernelSpec* row) {
  d.kind = RowProgramKind::KV_SCATTER_DYNAMIC;
  const SlotDescriptor& s = d.slot;
  if (s.outputs.size() != 1 || s.outputs[0].type != DataType::FLOAT32 ||
      s.outputs[0].shape != std::vector<LongType>{5})
    return decline(d, row->name + ": kv_scatter_dynamic needs one FLOAT32 [5] status output");
  if (s.iArgs.empty()) return decline(d, row->name + ": kv_scatter_dynamic states its mode as IArg 0");
  const int mode = static_cast<int>(s.iArgs[0]);
  const int numInputs = static_cast<int>(s.inputs.size());
  if (numInputs < 3 || numInputs % 3 != 0)
    return decline(d, row->name + ": kv_scatter_dynamic needs (static, present, position) groups of 3");
  const int groups = numInputs / 3;
  for (int g = 0; g < groups; ++g) {
    const SlotOperand& position = s.inputs[static_cast<size_t>(3 * g + 2)];
    if (position.type != DataType::INT64 || position.elements() != 1)
      return decline(d, row->name + ": kv_scatter_dynamic position must be one INT64 element per group");
  }
  if (mode == 1) {
    if (groups != 1) return decline(d, row->name + ": kv_scatter_dynamic advance takes exactly one group");
    d.kvScatterDynamic.groups = 1;
    return bindTypes(d, DataType::INT64, DataType::INT64);
  }
  if (mode != 0 && mode != 2)
    return decline(d, row->name + ": kv_scatter_dynamic mode must be 0 (scatter), 1 (advance), or 2 (BSHD window)");
  KvScatterDynamicFacts facts;
  facts.bshdWindow = (mode == 2);
  facts.staticShapes.resize(static_cast<size_t>(groups));
  facts.presentShapes.resize(static_cast<size_t>(groups));
  facts.dtypes.resize(static_cast<size_t>(groups));
  for (int g = 0; g < groups; ++g) {
    const SlotOperand& st = s.inputs[static_cast<size_t>(3 * g)];
    const SlotOperand& pr = s.inputs[static_cast<size_t>(3 * g + 1)];
    if (pr.type != st.type)
      return decline(d, row->name + ": kv_scatter_dynamic requires each group's static and present to share one dtype");
    facts.dtypes[static_cast<size_t>(g)] = st.type;
    facts.staticShapes[static_cast<size_t>(g)] = st.shape;
    facts.presentShapes[static_cast<size_t>(g)] = pr.shape;
  }
  // The scatter moves cache rows and computes nothing on them, so it takes every storage the
  // native op declares (kv_scatter.cpp: DataType::ANY), one per group as the op does; a lane that
  // cannot hold or convert one says so through its own typed tables. The dispatch binds the first
  // group's storage; each group's stage binds its own (KvCacheStageHooks.h familyLaneTypes).
  d.kvScatterDynamic = admitKvScatterDynamic(facts);
  if (!d.kvScatterDynamic.ok()) return decline(d, row->name + ": " + d.kvScatterDynamic.reason);
  const DataType kvCompute =
      (facts.dtypes[0] == DataType::HALF || facts.dtypes[0] == DataType::BFLOAT16 ||
       facts.dtypes[0] == DataType::FLOAT8 || facts.dtypes[0] == DataType::FLOAT8_E5M2)
          ? DataType::FLOAT32
          : facts.dtypes[0];
  bindTypes(d, kvCompute, facts.dtypes[0]);
}

// Paged append's output 0 is the key-pool view; the value-pool mutation is
// the descriptor's separate input-1 write effect and is emitted by the family
// stage (not represented as a synthetic output).
void describePagedKvAppend(RowDispatch& d, const KernelSpec* row) {
  d.kind = RowProgramKind::PAGED_KV_APPEND;
  const SlotDescriptor& s = d.slot;
  if (s.inputs.size() != 6 || s.outputs.size() != 1)
    return decline(d, row->name + ": paged_kv_append needs six inputs and one key-pool output");
  if (s.iArgs.empty()) return decline(d, row->name + ": paged_kv_append requires blockSize as IArg 0");
  PagedKvAppendFacts facts;
  for (const SlotOperand& input : s.inputs) {
    facts.inputShapes.push_back(input.shape);
    facts.inputTypes.push_back(input.type);
  }
  facts.outputShape = s.outputs[0].shape;
  facts.outputType = s.outputs[0].type;
  facts.blockSize = static_cast<LongType>(s.iArgs[0]);
  d.pagedKvAppend = admitPagedKvAppend(facts);
  if (!d.pagedKvAppend.ok()) return decline(d, row->name + ": " + d.pagedKvAppend.reason);
  bindTypes(d, d.pagedKvAppend.computeType, d.pagedKvAppend.keyPoolType);
}

// vision_embedding_merge (fused_llm_ops.cpp:691-707): out[b,s,:] = vision[b,count(s),:] when
// tokenIds[b,s]==target AND count(s) < visionTokens, else text[b,s,:]; count(s) is the exclusive
// prefix count of (tokenIds==target) matches before s (helpers/cpu/vision_embedding_merge.cpp:57-82
// visionIdx; hand-verified equal to min(exclusive unbounded prefix sum, visionTokens) by induction,
// see /tmp/cov-dm-cache-2-report.md). count(s) < visionTokens is native's own bound; past it native
// silently falls back to text (no error/throw), which this program's SELECT reproduces exactly --
// there is no separate "error behaviour" branch to emit.
void describeVisionEmbeddingMerge(RowDispatch& d, const KernelSpec* row) {
  d.kind = RowProgramKind::VISION_EMBEDDING_MERGE;
  const SlotDescriptor& s = d.slot;
  if (s.inputs.size() != 3 || s.outputs.size() != 1)
    return decline(d, row->name + ": vision_embedding_merge needs 3 inputs (text, vision, tokenIds) and 1 output");
  const SlotOperand& text = s.inputs[0];
  const SlotOperand& vision = s.inputs[1];
  const SlotOperand& tokenIds = s.inputs[2];
  if (text.shape.size() != 3 || vision.shape.size() != 3 || tokenIds.shape.size() != 2)
    return decline(d, row->name + ": vision_embedding_merge needs rank-3 text/vision and rank-2 tokenIds");
  if (text.shape[2] != vision.shape[2])
    return decline(d, row->name + ": vision_embedding_merge requires text and vision to share one hidden dim");
  if (text.shape[0] != vision.shape[0] || text.shape[0] != tokenIds.shape[0] || text.shape[1] != tokenIds.shape[1])
    return decline(d, row->name + ": vision_embedding_merge requires text/vision/tokenIds to share batch and seqLen");
  if (!DataTypeUtils::isR(text.type) || !DataTypeUtils::isR(vision.type))
    return decline(d, row->name + ": vision_embedding_merge requires independently floating text and vision storage");
  if (s.outputs[0].shape != text.shape || s.outputs[0].type != text.type)
    return decline(d, row->name + ": vision_embedding_merge output must alias text's shape and type exactly");
  if (!DataTypeUtils::isZ(tokenIds.type))
    return decline(d, row->name + ": vision_embedding_merge requires an integral tokenIds operand");
  bindTypes(d, text.type, text.type);
}

// ADR-0156 Decision 1 (predicate-selected composite, KernelSpec::
// compositeAlternatives): a row whose native op has more than one branch
// that each need their own RowGraph (matmul_bp_bp's rank-2 plain-GEMM
// branch, kMatmulBpBpGraph, vs its eps->isScalar()&&x/y->isVector() branch,
// kMatmulBpBpEpsScalarVectorGraph) tries `row->composite` first, then each
// alternative in declared order. No separate predicate function exists --
// describeRowGraph's own rank-admission check (the `rank`/`inputRanks`
// loop near its top) is every candidate's own predicate, since a row's
// alternative graphs are only ever written for real-input rank/shape
// combinations the row's PRIMARY graph cannot also describe (the two
// graphs' admission is therefore already mutually exclusive by
// construction, never by a second runtime check here). Each candidate
// runs on its OWN fresh RowDispatch: describeRowGraph mutates `d`
// incrementally (matmulParts/matmulCombines/...) before any decline, so
// retrying a declined candidate on the SAME `d` would leave its partial
// state behind for the next candidate to silently inherit. The first
// candidate whose own attempt leaves `nativeReason` empty wins and is
// moved into `d`; if every candidate declines, `d` is left with the LAST
// candidate's own reason (finishDispatch's own kind/nativeReason
// normalization, run once by the outer dispatchSlot after selectProgram
// returns, is unaffected either way).
void selectCompositeGraph(RowDispatch& d, const KernelSpec* row) {
  describeRowGraph(d, row, *row->composite);
  if (d.nativeReason.empty()) return;
  // A row whose calls outnumber its declared graphs builds the graph of this call from the call's own arguments
  // (callBuiltRowGraph), tried once every declared graph has declined. Its reason is the call's own -- native's
  // refusal, or the built graph's describe -- so it replaces a declared sample graph's "another call's arguments".
  const auto tryCallBuiltGraph = [&]() {
    std::string refused;
    const RowGraph* built = callBuiltRowGraph(*row, d.slot, &refused);
    if (built == nullptr) {
      if (!refused.empty()) d.nativeReason = refused;
      return;
    }
    RowDispatch attempt;
    attempt.slot = d.slot;
    attempt.row = d.row;
    attempt.programSpec = d.programSpec;
    describeRowGraph(attempt, row, *built);
    if (attempt.nativeReason.empty()) {
      d = std::move(attempt);
      return;
    }
    d.nativeReason = attempt.nativeReason;
  };
  if (row->compositeAlternatives.empty()) {
    tryCallBuiltGraph();
    return;
  }
  // The reason a fully declined call reports: a candidate whose real arity is not the slot's addresses another form
  // of the call (norm's axes-input graphs against a one-input call), so its "needs N inputs" decline never replaces
  // the reason of a candidate whose arity is the slot's -- that one is the call's own (norm's mode or Frobenius-domain
  // check, the error native raises).
  const auto arityMatches = [&](const RowGraph& graph) {
    return d.slot.inputs.size() == static_cast<size_t>(graph.realInputs) &&
           d.slot.outputs.size() == static_cast<size_t>(graph.realOutputs);
  };
  const auto passedExtent = [&](const RowDispatch& cand) {
    return cand.nativeReason.find("'s operands: ") == std::string::npos;
  };
  bool reasonOfMatchingArity = arityMatches(*row->composite);
  bool reasonPassedExtent = reasonOfMatchingArity && passedExtent(d);
  for (const RowGraph* alt : row->compositeAlternatives) {
    RowDispatch attempt;
    attempt.slot = d.slot;
    attempt.row = d.row;
    attempt.programSpec = d.programSpec;
    describeRowGraph(attempt, row, *alt);
    if (attempt.nativeReason.empty()) {
      d = std::move(attempt);
      return;
    }
    const bool matches = arityMatches(*alt);
    const bool altPassedExtent = matches && passedExtent(attempt);
    if (altPassedExtent || (!reasonPassedExtent && (matches || !reasonOfMatchingArity))) {
      d.nativeReason = attempt.nativeReason;
      reasonOfMatchingArity = reasonOfMatchingArity || matches;
      reasonPassedExtent = reasonPassedExtent || altPassedExtent;
    }
  }
  tryCallBuiltGraph();
}

// The CTC family's own describe, factored out of describeSelectedProgram's
// selector branch so the building-block carrier route (U7 UNIT 3,
// describeRowGraphNodes) states the SAME program the family path does: a
// composite whose graph carries a LOOP/STORE_AT/KEYED_FOLD node and whose row
// contracts with `ctcOp` dispatches through this describe -- the graph is the
// declared form of the composition, the carried-region machinery
// (CtcLatticeTemplates.h, ridden by CarriedStageHooks.h's LOOP token) is what
// executes it, and the carrier gate (KernelSpecConsistency.cpp's
// ROW_GRAPH_BUILDING_BLOCK_WITHOUT_CARRIER) enforces the pairing at
// registration. The other three carriers (RECURRENT_SCAN, DENSE_RECURRENCE,
// LINALG) route the same way when their own migration units land; until then
// a composite carrying a building block under one of them keeps the typed
// pass-2 decline (fail closed, its text names the machinery).
void describeCtcCarrierProgram(RowDispatch& d) {
  const KernelSpec* row = d.row;
  const SlotDescriptor& s = d.slot;
  d.kind = RowProgramKind::CTC;
  // Each op states its blank in its own iArg slot (the native bodies): ctc_loss / ctc_loss_grad INT_ARG(0),
  // required; ctc_beam INT_ARG(0), absent = -1; ctc_greedy_decoder INT_ARG(1) behind merge_repeated at
  // INT_ARG(0), both required. describeCtcContract normalizes an out-of-range raw blank (the -1 convention)
  // to the last class.
  LongType rawBlank = -1;
  if (row->ctcOp == CtcOpKind::GREEDY_DECODE) {
    if (s.iArgs.size() < 2)
      return decline(d, "CTC: ctc_greedy_decoder states merge_repeated and its blank index as its first two iArgs");
    rawBlank = s.iArgs[1];
  } else if (row->ctcOp == CtcOpKind::BEAM_SEARCH) {
    if (!s.iArgs.empty()) rawBlank = s.iArgs[0];
  } else {
    if (s.iArgs.empty()) return decline(d, "CTC: the op states its blank index as its first iArg");
    rawBlank = s.iArgs[0];
  }
  std::vector<std::vector<LongType>> shapes;
  for (const SlotOperand& operand : s.inputs) shapes.push_back(operand.shape);
  d.ctc = describeCtcContract(row->ctcOp, shapes, inputTypesOf(s), rawBlank);
  if (!d.ctc.supported()) return decline(d, "CTC: " + d.ctc.reason);
  bindTypes(d, d.ctc.logitType, d.ctc.logitType);
}

// The program of a row that declares `selector` (RowProgramSelector.h): the selector, not the row's
// category, names it. Each arm is that selector's whole description -- it describes the program or
// declines the slot, and never defers to another arm -- so the arms are independent of one another
// and their order here means nothing; the precedence between two selectors a row declares lives in
// rowProgramSelectors() alone.
void describeSelectedProgram(RowProgramSelector selector, RowDispatch& d) {
  const KernelSpec* row = d.row;
  const SlotDescriptor& s = d.slot;

  // ADR-0156: a row with a declarative RowGraph lowers through the one
  // generic materializer whatever its category (lora_matmul is MATMUL,
  // multi_lora_matmul FUSED_LLM): the graph, not the category, is its program.
  if (selector == RowProgramSelector::COMPOSITE) return selectCompositeGraph(d, row);
  if (selector == RowProgramSelector::UPDATER) return describeUpdater(d, row);
  if (selector == RowProgramSelector::KV_CACHE) {
    switch (row->kvCacheExpansion) {
      case KvCacheExpansion::CACHE_UPDATE: return describeKvCacheUpdate(d, row);
      case KvCacheExpansion::SCATTER: return describeKvScatter(d, row);
      case KvCacheExpansion::PAGED_APPEND: return describePagedKvAppend(d, row);
      case KvCacheExpansion::NONE: break;
    }
    THROW_EXCEPTION((row->name + ": the KV_CACHE program selector was chosen for a row with no KV-cache expansion").c_str());
  }
  if (selector == RowProgramSelector::KV_SCATTER_DYNAMIC) return describeKvScatterDynamic(d, row);
  if (selector == RowProgramSelector::VISION_EMBEDDING_MERGE) return describeVisionEmbeddingMerge(d, row);
  if (selector == RowProgramSelector::TOKEN_SAMPLER &&
      (row->tokenSamplerExpansion == TokenSamplerExpansion::TOKEN_SAMPLE ||
       row->tokenSamplerExpansion == TokenSamplerExpansion::TOKEN_SAMPLE_PROBABILITIES ||
       row->tokenSamplerExpansion == TokenSamplerExpansion::PROBABILITY_ROW_SAMPLE ||
       row->tokenSamplerExpansion == TokenSamplerExpansion::SPECULATIVE_VERIFY)) {
    // The distribution row (token_sample_probabilities, ADR-0188) is a sampler
    // too: the same contract decode (its IArg tail sits at base 1 and it draws
    // nothing) and the same emitTokenStage arm, whose expansion branch emits
    // emitTokenSampleProbabilitiesProgram into the [rows, vocab] output slot.
    // The stored-rows readers (probability_row_sample / speculative_verify,
    // ADR-0188 decision 3) follow the same path: the sampler contract decodes
    // their stored-rows geometry, their uniforms come from the ROOT_SEED IArg
    // (no generator lease, no STEP_SEED operand, no GENERATED_OFFSET -- their
    // policy tail decodes absent), and their hook arms emit their own
    // programs into their declared outputs.
    d.kind = RowProgramKind::TOKEN_SAMPLER;
    d.tokenSampler = describeTokenSamplerContract(d.slot);
    if (!d.tokenSampler.reason.empty()) return decline(d, d.tokenSampler.reason);
    return bindTypes(d, d.tokenSampler.accType, d.tokenSampler.storageType);
  }
  if (selector == RowProgramSelector::TOKEN_SAMPLER) {
    d.kind = RowProgramKind::TOKEN_FILTER;
    d.tokenFilter = describeTokenFilterContract(d.slot);
    if (!d.tokenFilter.reason.empty()) return decline(d, d.tokenFilter.reason);
    return bindTypes(d, d.tokenFilter.accType, d.tokenFilter.storageType);
  }
  if (selector == RowProgramSelector::RECURRENT_SCAN) {
    d.kind = RowProgramKind::RECURRENT_SCAN;
    d.recurrentScan = describeRecurrentScanContract(d.slot);
    if (!d.recurrentScan.reason.empty()) return decline(d, d.recurrentScan.reason);
    return bindTypes(d, d.recurrentScan.outputType, d.recurrentScan.outputType);
  }
  if (selector == RowProgramSelector::DENSE_RECURRENCE) {
    d.kind = RowProgramKind::DENSE_RECURRENCE;
    d.denseRecurrence = describeDenseRecurrenceContract(s);
    if (!d.denseRecurrence.reason.empty()) return decline(d, d.denseRecurrence.reason);
    if (!d.denseRecurrence.program.ok()) return decline(d, d.denseRecurrence.program.error);
    // The plan-time constant-source check for seqLen (ADR-0159 item E, value-baked): the seqLen
    // operand's SlotOperand::valuesKeyed, computed by describeSlot (RowDispatchDescribe.cpp) via
    // the constantSourceAdmissionReason rule. A vendor that must bake seqLen's host values into a descriptor/artifact reused across CUDA
    // graph replays (cuDNN's v8 RNN API) can only admit it when this is true -- see
    // DenseRecurrenceContract.h's seqLenIsConstantSource field comment and RowDispatch.cpp's
    // DENSE_RECURRENCE dispatch case, which reads this to decide whether to project the seqLen
    // role into "value_baked_inputs".
    if (d.denseRecurrence.seqLenWiringIndex >= 0) {
      const auto seqLenIdx = static_cast<size_t>(d.denseRecurrence.seqLenWiringIndex);
      d.denseRecurrence.seqLenIsConstantSource = seqLenIdx < s.inputs.size() && s.inputs[seqLenIdx].valuesKeyed;
    }
    const DataType outType = d.denseRecurrence.program.outputType;
    const bool fp8Widen = isFp8StorageType(outType) && slotFp8CallMode(s) == kFp8ModeWidenCompute;
    return bindTypes(d, d.denseRecurrence.program.accumulatorType,
                     fp8Widen ? d.denseRecurrence.program.accumulatorType : outType);
  }
  // ADR-0159 Section 3p / ADR-0184 decision 3: the LINALG and CTC regions (carried-region programs, LinalgTemplates.h and
  // CtcLatticeTemplates.h; a vendor's LINALG/1 or CTC/1 mapping is an op-list entry beside them). Both are selectors,
  // applied before the category switch, so a LINEAR_SOLVE row stating a LINALG op never reaches the TRIANGULAR_SOLVE
  // describer and a REDUCTION row stating a CTC op never reaches the reduce describers. The region is decided here, once;
  // a lane never re-reads the op's arguments.
  if (selector == RowProgramSelector::LINALG) {
    // generic/linalg/matrix_inverse.cpp: integer/BOOL inputs widen to DOUBLE for LUP inversion and narrow once at
    // store, so compose cast(DOUBLE) -> matrix_inverse -> cast(output) centrally instead of declining non-float inputs.
    if (row->linalgOp == LinalgOpKind::INVERSE && s.inputs.size() == 1 && s.outputs.size() == 1 &&
        !DataTypeUtils::isR(s.inputs[0].type) &&
        (DataTypeUtils::isZ(s.inputs[0].type) || s.inputs[0].type == DataType::BOOL) &&
        s.inputs[0].shape.size() >= 2 &&
        s.inputs[0].shape.back() == s.inputs[0].shape[s.inputs[0].shape.size() - 2] &&
        s.inputs[0].elements() > 0) {
      std::vector<RowGraphNode> nodes;
      nodes.push_back(RowGraphNode{"cast", {RowValue::input(0)}, RowValue::node(0),
                                   {ArgBinding::literal(static_cast<LongType>(DataType::DOUBLE))}, {}, {}});
      nodes.push_back(RowGraphNode{"matrix_inverse", {RowValue::node(0)}, RowValue::node(1), {}, {}, {}});
      nodes.push_back(RowGraphNode{"cast", {RowValue::node(1)}, RowValue::output(0),
                                   {ArgBinding::typeOfOutput(0)}, {}, {}});
      RowGraph invGraph{"matrix_inverse",
                        /*realInputs=*/1,
                        /*realOutputs=*/1,
                        /*rank=*/static_cast<int>(s.inputs[0].shape.size()),
                        std::move(nodes)};
      describeRowGraph(d, row, invGraph);
      return;
    }
    d.kind = RowProgramKind::LINALG;
    // The native ops' own flag arguments: qr B_ARG(0) fullMatrices; svd INT_ARG(0) fullUV, INT_ARG(1) calcUV
    // (describeLinalgContract forces fullUV off without calcUV); solve B_ARG(0) adjoint. Absent optional
    // arguments take the native defaults (false; svd's three iArgs are required by the op itself).
    const auto bArg = [&](size_t i) { return i < s.bArgs.size() && s.bArgs[i] != 0; };
    const auto iArg = [&](size_t i) { return i < s.iArgs.size() && s.iArgs[i] != 0; };
    LinalgFlags flags;
    if (row->linalgOp == LinalgOpKind::QR) flags.fullMatrices = bArg(0);
    if (row->linalgOp == LinalgOpKind::SVD) {
      if (s.iArgs.size() < 2) return decline(d, "LINALG: svd states fullUV and calcUV as its first two iArgs");
      flags.fullMatrices = iArg(0);
      flags.computeUV = iArg(1);
    }
    if (row->linalgOp == LinalgOpKind::SOLVE) flags.adjoint = bArg(0);
    if (row->linalgOp == LinalgOpKind::LSTSQ) {
      // lstsq.cpp:38-45: B_ARG(0) fast (true when absent) and T_ARG(0) the L2 term (0 when absent).
      flags.fast = s.bArgs.empty() || s.bArgs[0] != 0;
      flags.l2 = s.tArgs.empty() ? 0.0 : s.tArgs[0];
    }
    std::vector<std::vector<LongType>> inputShapes, outputShapes;
    std::vector<DataType> outputTypes;
    for (const SlotOperand& operand : s.inputs) inputShapes.push_back(operand.shape);
    for (const SlotOperand& operand : s.outputs) {
      outputShapes.push_back(operand.shape);
      outputTypes.push_back(operand.type);
    }
    d.linalg = describeLinalgContract(row->linalgOp, inputShapes, inputTypesOf(s), outputShapes, outputTypes, flags);
    if (!d.linalg.supported() && row->linalgOp == LinalgOpKind::QR &&
        s.device.engine == "vulkan" &&
        !inputShapes.empty() && inputShapes[0].size() >= 2 &&
        outputShapes.size() == 2 && !s.inputs.empty() && s.outputs.size() == 2 &&
        DataTypeUtils::isR(s.inputs[0].type) &&
        s.inputs[0].type != DataType::FLOAT8 && s.inputs[0].type != DataType::FLOAT8_E5M2 &&
        s.outputs[0].type == s.inputs[0].type && s.outputs[1].type == s.inputs[0].type) {
      // On CPU/CUDA, describeLinalgContract declines reduced wide (m < n) and full tall (m > n) QR so
      // vendor libraries (cuSOLVER/Accelerate) do not run where native leaves trailing elements unwritten.
      // On device-only Vulkan, LinalgTemplates::qrFactor executes native qrSingle's exact modified
      // Gram-Schmidt into Q's first k columns and R's first k rows, so admit directly.
      const LongType m = inputShapes[0][inputShapes[0].size() - 2];
      const LongType n = inputShapes[0][inputShapes[0].size() - 1];
      if ((!flags.fullMatrices && m < n) || (flags.fullMatrices && m > n)) {
        d.linalg.reason.clear();
        d.linalg.factorRawBuffer = false;
        d.linalg.normalizeRSigns = true;
        d.linalg.workspaceQuery = true;
      }
    }
    if (!d.linalg.supported()) return decline(d, "LINALG: " + d.linalg.reason);
    return bindTypes(d, d.linalg.work, d.linalg.storage);
  }
  if (selector == RowProgramSelector::CTC) return describeCtcCarrierProgram(d);
  if (selector == RowProgramSelector::SPATIAL_TRANSFORM) {
    // affine_grid / grid_sample / deformable_conv2d: a DATA_MOVEMENT row stating its spatial-transform op is the
    // SPATIAL_TRANSFORM family (the SPATIAL_TRANSFORM/1 delegation region for the first two), never a layout or
    // resize describer. An empty operand (deformable_conv2d's omitted bias) is named, so the contract reads it absent.
    d.kind = RowProgramKind::SPATIAL_TRANSFORM;
    if (s.outputs.size() != 1) return decline(d, "SPATIAL_TRANSFORM: one output");
    std::vector<std::vector<LongType>> shapes;
    std::vector<uint8_t> empties;
    for (const SlotOperand& operand : s.inputs) {
      shapes.push_back(operand.shape);
      empties.push_back(operand.empty() ? 1 : 0);
    }
    d.spatialTransformer = describeSpatialTransformerContract(row->spatialTransformOp, shapes, inputTypesOf(s),
                                                              s.outputs[0].shape, s.outputs[0].type, s.iArgs, empties);
    if (!d.spatialTransformer.supported()) return decline(d, "SPATIAL_TRANSFORM: " + d.spatialTransformer.reason);
    return bindTypes(d, d.spatialTransformer.storage, d.spatialTransformer.storage);
  }
  if (selector == RowProgramSelector::EINSUM) {
    // An equation that is one plain batched GEMM is the MATMUL program
    // (describeMatmulContract decodes it); every other equation is EINSUM's.
    RowDispatch gemm = d;
    describeMatmul(gemm, row);
    if (gemm.nativeReason.empty()) {
      d = std::move(gemm);
      return;
    }
    d.kind = RowProgramKind::EINSUM;
    d.einsum = describeEinsumContract(s, inputTypesOf(s), outputTypeOf(s));
    if (!d.einsum.reason.empty()) return decline(d, d.einsum.reason);
    // Single-input scalar-output einsum (e.g. trace "ii->", whole sum "ij->"): lower to a parallel GPU
    // RowGraph on Vulkan so CarriedStageHooks's contraction > 1 && outElements == 1 decline does not block
    // trace / whole reduction.
    if (s.device.engine == "vulkan" && s.inputs.size() == 1 && s.outputs.size() == 1 &&
        d.einsum.equation.inputSubs.size() == 1 && d.einsum.equation.outputSub.empty() &&
        s.outputs[0].elements() == 1 && !s.inputs[0].shape.empty() && s.inputs[0].elements() > 0 &&
        !DataTypeUtils::isS(s.inputs[0].type) && !DataTypeUtils::isS(s.outputs[0].type)) {
      const auto& inShape = s.inputs[0].shape;
      const int inRank = static_cast<int>(inShape.size());
      const std::string& sub = d.einsum.equation.inputSubs[0];
      if (static_cast<int>(sub.size()) == inRank) {
        const bool is2dTrace = (inRank == 2 && sub[0] == sub[1] && inShape[0] == inShape[1]);
        bool allDistinct = true;
        for (int a = 0; a < inRank && allDistinct; ++a)
          for (int b = a + 1; b < inRank; ++b)
            if (sub[a] == sub[b]) allDistinct = false;
        if (is2dTrace || allDistinct) {
          RowGraph graph;
          graph.opLabel = "einsum_scalar_reduce";
          graph.realInputs = 1;
          graph.realOutputs = 1;
          graph.rank = -1;
          auto& nodes = graph.nodes;
          auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                          std::vector<ArgBinding> bArgs = {}) {
            const int id = static_cast<int>(nodes.size());
            nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs), {},
                                         std::move(bArgs)});
            return RowValue::node(id);
          };
          const DataType outType = s.outputs[0].type;
          RowValue src = (s.inputs[0].type == outType)
                             ? RowValue::input(0)
                             : emit("cast", {RowValue::input(0)}, {ArgBinding::literal(static_cast<LongType>(outType))});
          if (is2dTrace) {
            src = emit("matrix_diag_part", {src});
          } else {
            src = emit("reshape", {src}, {ArgBinding::literal(s.inputs[0].elements())});
          }
          if (s.outputs[0].shape.empty()) {
            nodes.push_back(RowGraphNode{"reduce_sum", {src}, RowValue::output(0),
                                         {ArgBinding::literal(static_cast<LongType>(0))}, {},
                                         {ArgBinding::literalBoolArg(false)}});
          } else {
            const RowValue sum = emit("reduce_sum", {src}, {ArgBinding::literal(static_cast<LongType>(0))},
                                      {ArgBinding::literalBoolArg(false)});
            std::vector<ArgBinding> outShapeArgs;
            for (LongType ext : s.outputs[0].shape) outShapeArgs.push_back(ArgBinding::literal(ext));
            nodes.push_back(RowGraphNode{"reshape", {sum}, RowValue::output(0), std::move(outShapeArgs), {}, {}});
          }
          describeRowGraph(d, row, graph);
          return;
        }
      }
    }
    // Two-operand einsum contraction on Vulkan when storage/output is outside Vulkan's f32 spirv.Dot CONTRACT
    // coverage (e.g. DOUBLE or integer): lower via permute + reshape + matmul + reshape + permute so MATMUL's
    // ordered expansion handles DOUBLE/integer cleanly.
    if (s.device.engine == "vulkan" && d.einsum.kind == EinsumKind::TWO_OPERAND_CONTRACTION &&
        s.inputs.size() == 2 && s.outputs.size() == 1 && !d.einsum.hasActiveBroadcast &&
        s.inputs[0].elements() > 0 && s.inputs[1].elements() > 0 && s.outputs[0].elements() > 0 &&
        !DataTypeUtils::isS(s.inputs[0].type) && !DataTypeUtils::isS(s.inputs[1].type) &&
        !DataTypeUtils::isS(s.outputs[0].type)) {
      const DataType outType = s.outputs[0].type;
      const bool needsMatmulExpansion =
          outType == DataType::DOUBLE || s.inputs[0].type == DataType::DOUBLE ||
          s.inputs[1].type == DataType::DOUBLE || DataTypeUtils::isZ(outType);
      const EinsumPairwiseRoles& roles = d.einsum.twoOperand;
      const auto& shapeA = s.inputs[0].shape;
      const auto& shapeB = s.inputs[1].shape;
      if (needsMatmulExpansion && !roles.contractLabels.empty() &&
          roles.subA == d.einsum.equation.inputSubs[0] && roles.subB == d.einsum.equation.inputSubs[1] &&
          roles.permA.size() == shapeA.size() && roles.permB.size() == shapeB.size()) {
        std::map<char, LongType> labelExtent;
        for (size_t i = 0; i < shapeA.size(); ++i) labelExtent[roles.subA[i]] = shapeA[i];
        for (size_t i = 0; i < shapeB.size(); ++i) labelExtent[roles.subB[i]] = shapeB[i];
        auto prodOf = [&](const std::vector<char>& labels) -> LongType {
          LongType p = 1;
          for (char c : labels) p *= labelExtent[c];
          return p;
        };
        const LongType batchProd = prodOf(roles.batchLabels);
        const LongType mProd = prodOf(roles.freeALabels);
        const LongType nProd = prodOf(roles.freeBLabels);
        const LongType kProd = prodOf(roles.contractLabels);
        RowGraph graph;
        graph.opLabel = "einsum_two_operand_matmul";
        graph.realInputs = 2;
        graph.realOutputs = 1;
        graph.rank = -1;
        graph.anyRankInputs = {1};
        auto& nodes = graph.nodes;
        auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                        std::vector<ArgBinding> tArgs = {}) {
          const int id = static_cast<int>(nodes.size());
          nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                       std::move(tArgs), {}});
          return RowValue::node(id);
        };
        auto lit = [](LongType v) { return ArgBinding::literal(v); };
        const ArgBinding asOut = lit(static_cast<LongType>(outType));
        RowValue aVal = (s.inputs[0].type == outType) ? RowValue::input(0) : emit("cast", {RowValue::input(0)}, {asOut});
        RowValue bVal = (s.inputs[1].type == outType) ? RowValue::input(1) : emit("cast", {RowValue::input(1)}, {asOut});
        if (!roles.permAIsIdentity) {
          std::vector<ArgBinding> pArgs;
          for (int ax : roles.permA) pArgs.push_back(lit(static_cast<LongType>(ax)));
          aVal = emit("permute", {aVal}, std::move(pArgs));
        }
        if (!roles.permBIsIdentity) {
          std::vector<ArgBinding> pArgs;
          for (int ax : roles.permB) pArgs.push_back(lit(static_cast<LongType>(ax)));
          bVal = emit("permute", {bVal}, std::move(pArgs));
        }
        if (roles.batchLabels.empty()) {
          aVal = emit("reshape", {aVal}, {lit(mProd), lit(kProd)});
          bVal = emit("reshape", {bVal}, {lit(kProd), lit(nProd)});
        } else {
          aVal = emit("reshape", {aVal}, {lit(batchProd), lit(mProd), lit(kProd)});
          bVal = emit("reshape", {bVal}, {lit(batchProd), lit(kProd), lit(nProd)});
        }
        const RowValue mm =
            emit("matmul", {aVal, bVal}, {lit(0), lit(0), lit(0)}, {ArgBinding::literal(1.0)});
        if (roles.outputPermute.empty()) {
          std::vector<ArgBinding> outShapeArgs;
          for (LongType ext : s.outputs[0].shape) outShapeArgs.push_back(lit(ext));
          nodes.push_back(RowGraphNode{"reshape", {mm}, RowValue::output(0), std::move(outShapeArgs), {}, {}});
        } else {
          std::vector<ArgBinding> resShapeArgs;
          for (char c : roles.resultLabels) resShapeArgs.push_back(lit(labelExtent[c]));
          const RowValue mmReshaped = emit("reshape", {mm}, std::move(resShapeArgs));
          std::vector<ArgBinding> outPermArgs;
          for (int ax : roles.outputPermute) outPermArgs.push_back(lit(static_cast<LongType>(ax)));
          nodes.push_back(RowGraphNode{"permute", {mmReshaped}, RowValue::output(0), std::move(outPermArgs), {}, {}});
        }
        describeRowGraph(d, row, graph);
        return;
      }
    }
    return bindTypes(d, outputTypeOf(s), outputTypeOf(s));
  }
  if (selector == RowProgramSelector::DROPOUT) return describeRandomRowLocal(d, row);
  if (selector == RowProgramSelector::STOCHASTIC_BIAS_SUM) return describeRandomRowLocal(d, row);
  if (selector == RowProgramSelector::SCATTER_UPDATE_TAD) return describeScatterUpdate(d);
  if (selector == RowProgramSelector::SCATTER_INDEX) return describeScatterIndex(d);
  THROW_EXCEPTION((row->name + ": a program selector with no describer was chosen").c_str());
}

// `row` called as the one node of a graph of its own op: every real input an operand at the rank it arrives at, the
// call's integer, floating and boolean arguments the node's, output 0 its result. A row that owns no RowGraph has
// this one for the single purpose selectProgram states below; it is built per call and lowered at once, so nothing
// holds it.
RowGraph singleRowCallGraph(const KernelSpec& row, const SlotDescriptor& s) {
  RowGraph graph;
  graph.opLabel = row.name.c_str();
  graph.realInputs = static_cast<int>(s.inputs.size());
  graph.realOutputs = static_cast<int>(s.outputs.size());
  RowGraphNode call;
  call.rowName = row.name;
  for (size_t i = 0; i < s.inputs.size(); ++i) {
    call.operands.push_back(RowValue::input(static_cast<int>(i)));
    graph.inputRanks.push_back(static_cast<int>(s.inputs[i].shape.size()));
  }
  call.result = RowValue::output(0);
  for (const LongType value : s.iArgs) call.iArgs.push_back(ArgBinding::literal(value));
  for (const double value : s.tArgs) call.tArgs.push_back(ArgBinding::literal(value));
  for (const uint8_t value : s.bArgs) call.bArgs.push_back(ArgBinding::literalBoolArg(value != 0));
  graph.nodes.push_back(std::move(call));
  return graph;
}

// True when the call is lowered as `row`'s single-row-call graph behind the cast nodes of its converted inputs.
// Native converts an op's VALUE inputs to output 0's type before the op's body runs (OpDescriptor::isValueInput,
// DeclarableOp::execute). Where a row states that conversion is a fact of the row, settled before any describer is
// asked: a row that owns a RowGraph states it as that graph's leading cast nodes (describeRowGraph), and a row with a
// body states it in the OUTPUT compute of its signature, converted inline. A row with neither runs a category
// program over the operands it is given, so its call is the one node of its own graph behind the same cast nodes:
// the cast row rounds each converted input to output 0's storage type as native does, and the row's program then
// runs on the operands native runs it on. A row-call node holds one result and carries integer, floating and
// boolean arguments, so a call with further outputs or with data type or string arguments is not statable this way
// and stays with the row's own describer. So does a call of an op whose result shape is read from operand values
// (deconv2d_tf's output-shape operand): a node's result shape comes from the called row's shape function over
// shape-only operands (rowCallOutputs), which has no values to read.
bool rowDeclaresConvolutionProgram(const KernelSpec* row) {
  return hasWindowProgram(row) || row->convolutionExpansion != ConvolutionExpansion::NONE;
}

bool rowDeclaresNormProgram(const KernelSpec* row) {
  return row->normAuthored.present() || row->normExpansion != NormExpansion::NONE;
}

bool rowDeclaresReduceProgram(const KernelSpec* row) {
  return row->lossReductionAuthored.present() || !row->reduceOutputRows.empty() ||
         row->reduceArgs.expansion != ReduceExpansion::NONE || row->reduction.present;
}

bool rowDeclaresNonCompositeProgram(const KernelSpec* row) {
  for (const RowProgramSelectorEntry& entry : rowProgramSelectors())
    if (entry.declares(*row)) return true;
  if (normExpansionIsRowStatistics(row->normExpansion)) return true;
  switch (row->category) {
    case KernelCategory::LINEAR_SOLVE:
      return row->name == "triangular_solve";
    case KernelCategory::ROPE:
    case KernelCategory::FUSED_ATTENTION:
    case KernelCategory::ORDER:
    case KernelCategory::SCAN:
    case KernelCategory::CONSTANT_GENERATION:
    case KernelCategory::IDENTITY:
    case KernelCategory::CAST:
    case KernelCategory::MATMUL:
      return true;
    case KernelCategory::CONVOLUTION:
      return rowDeclaresConvolutionProgram(row);
    case KernelCategory::REDUCTION:
      return rowDeclaresReduceProgram(row);
    case KernelCategory::NORMALIZATION:
      return rowDeclaresNormProgram(row);
    case KernelCategory::DATA_MOVEMENT:
      return row->layoutExpansion == LayoutExpansion::BROADCAST ||
             resizeProgramKind(row) != ResizeProgramKind::NONE || row->resizeMethodIArgIndex >= 0 ||
             row->blockRearrangeExpansion != BlockRearrangeExpansion::NONE ||
             row->colorSpaceExpansion != ColorSpaceExpansion::NONE || row->tadSlotMoves || row->variadicPassthrough ||
             row->cropAndResize || row->sliceWindowScatter || metaLayoutExpansion(row) != LayoutExpansion::NONE;
    default:
      return kernelExprReadsByIndex(row) || isFusedElementwiseChainRow(row) || !row->lastAxisHalves.empty();
  }
}

bool describeConvertedRowCall(RowDispatch& d, const KernelSpec* row) {
  const SlotDescriptor& s = d.slot;
  if (row->composite != nullptr || !row->compositeAlternatives.empty() || row->hasBody) return false;
  if (!rowDeclaresNonCompositeProgram(row)) return false;
  if (s.outputs.size() != 1 || !s.dArgs.empty() || !s.sArgs.empty()) return false;
  if (slotHasValueDependentShape(s) || (s.opTraits & ops::OP_TRAIT_VALUE_DEPENDENT_SHAPE) != 0) return false;
  const DataType outputType = outputTypeOf(s);
  bool sameTypes = true;
  for (const SlotOperand& input : s.inputs) sameTypes = sameTypes && input.type == outputType;
  if (sameTypes) return false;
  const RowGraph call = singleRowCallGraph(*row, s);
  const std::vector<bool> converted = rowGraphConvertedInputs(call, s, inputTypesOf(s), outputType);
  if (std::find(converted.begin(), converted.end(), true) == converted.end()) return false;
  describeRowGraph(d, row, call);
  return true;
}

// The nine broadcastable predicate ops (generic/broadcastable, BROADCASTABLE_BOOL_OP_IMPL). `sameShapeIsPairwise`:
// the op's own body takes NDArray::applyPairwiseTransform for every pair of equal shapes, two rank-0 operands
// included, before BroadcastHelper::broadcastApply chooses -- the six comparisons; the three logical ops go to
// broadcastApply directly.
bool broadcastablePredicateOp(const std::string& name, bool& sameShapeIsPairwise) {
  static const std::unordered_map<std::string, bool> ops = {
      {"greater", true},     {"greater_equal", true}, {"less", true},
      {"less_equal", true},  {"equals", true},        {"not_equals", true},
      {"boolean_and", false}, {"boolean_or", false},  {"boolean_xor", false}};
  const auto it = ops.find(name);
  if (it == ops.end()) return false;
  sameShapeIsPairwise = it->second;
  return true;
}

// True when the call is a broadcastable predicate over operands of two types, lowered as the casts native applies
// before its kernel and the row's own call over one type. Native compares both operands in one type:
//   * NDArray::applyPairwiseTransform(BoolOps) and NDArray::applyTrueBroadcast(BroadcastBoolOpsTuple) cast y to x's
//     type (NDArray.hXX): operands of one shape, a rank-0 x against an array y, and every other broadcast;
//   * NDArray::applyScalarArr(BoolOps) holds a rank-0 y in scalar_operands::scalarBoolOpComputeType(x, y) and compares
//     x and y in scalar_operands::scalarKernelType of it: an array x against a rank-0 y, and for the three logical
//     ops two rank-0 operands as well (BroadcastHelper::broadcastApply; the six comparisons take the pairwise form
//     for those, the same-shape path of their own bodies).
// Which conversion applies depends on the operands' shapes, which no signature states, so the call is a graph of its
// own: each conversion a cast node -- the cast row's rounding is NDArray::cast's -- and then the row over one type.
// It is built per call and lowered at once, as singleRowCallGraph's is.
bool describeMixedTypePredicateCall(RowDispatch& d, const KernelSpec* row) {
  const SlotDescriptor& s = d.slot;
  bool sameShapeIsPairwise = false;
  if (!broadcastablePredicateOp(row->name, sameShapeIsPairwise)) return false;
  if (s.inputs.size() != 2 || s.outputs.size() != 1 || !s.dArgs.empty() || !s.sArgs.empty()) return false;
  const SlotOperand& x = s.inputs[0];
  const SlotOperand& y = s.inputs[1];
  if (x.type == y.type || x.elements() == 0 || y.elements() == 0) return false;
  const bool xScalar = x.shape.empty();
  const bool yScalar = y.shape.empty();
  // The scalar form: a rank-0 y, except where the op's body compared the pair as two operands of one shape first.
  const bool scalarForm = yScalar && (!xScalar || !sameShapeIsPairwise);
  DataType compute = x.type;
  DataType held = y.type;
  if (scalarForm) {
    const DataType operandType = scalar_operands::scalarBoolOpComputeType(x.type, y.type);
    compute = scalar_operands::scalarKernelType(operandType);
    if (operandType != compute && y.type != operandType) held = operandType;
  }

  RowGraph graph;
  graph.opLabel = row->name.c_str();
  graph.realInputs = 2;
  graph.realOutputs = 1;
  graph.inputRanks = {static_cast<int>(x.shape.size()), static_cast<int>(y.shape.size())};
  const auto castTo = [&graph](const RowValue& value, DataType type) {
    RowGraphNode node;
    node.rowName = "cast";
    node.operands = {value};
    node.result = RowValue::node(static_cast<int>(graph.nodes.size()));
    node.iArgs = {ArgBinding::literal(static_cast<LongType>(type))};
    const RowValue result = node.result;
    graph.nodes.push_back(std::move(node));
    return result;
  };
  RowValue a = RowValue::input(0);
  RowValue b = RowValue::input(1);
  if (x.type != compute) a = castTo(a, compute);
  DataType bType = y.type;
  if (held != bType) {
    b = castTo(b, held);
    bType = held;
  }
  if (bType != compute) b = castTo(b, compute);
  RowGraphNode call;
  call.rowName = row->name;
  call.operands = {a, b};
  call.result = RowValue::output(0);
  for (const LongType value : s.iArgs) call.iArgs.push_back(ArgBinding::literal(value));
  for (const double value : s.tArgs) call.tArgs.push_back(ArgBinding::literal(value));
  for (const uint8_t value : s.bArgs) call.bArgs.push_back(ArgBinding::literalBoolArg(value != 0));
  graph.nodes.push_back(std::move(call));
  describeRowGraph(d, row, graph);
  return true;
}

// True when a legacy scalar or scalar-bool call has mixed operand/output dtypes that native's
// LegacyScalarOp / LegacyScalarBoolOp executes by widening x and scalar to
// scalar_operands::scalarKernelType(scalar[Bool]OpComputeType(...)), running the uniform scalar
// kernel there, and narrowing the result once to z.
bool describeMixedTypeLegacyScalarCall(RowDispatch& d, const KernelSpec* row) {
  const SlotDescriptor& s = d.slot;
  if (!isLegacyScalarFamily(row->legacyFamily)) return false;
  if ((s.inputs.size() != 1 && s.inputs.size() != 2) || s.outputs.size() != 1 || !s.dArgs.empty() || !s.sArgs.empty())
    return false;
  const SlotOperand& x = s.inputs[0];
  const SlotOperand& z = s.outputs[0];
  const bool isBool = row->legacyFamily == graph::LEGACY_SCALAR_BOOL;
  DataType operandType = DataType::UNKNOWN;
  if (s.inputs.size() == 2) {
    const SlotOperand& y = s.inputs[1];
    operandType = isBool ? scalar_operands::scalarBoolOpComputeType(x.type, y.type)
                         : scalar_operands::scalarOpComputeType(x.type, y.type, z.type);
  } else {
    if (s.tArgs.empty()) return false;
    const DataType scalarValueType =
        DataTypeUtils::isR(x.type) || scalar_operands::holdsExactly(x.type, s.tArgs[0]) ? x.type : DataType::DOUBLE;
    operandType = isBool ? scalar_operands::scalarBoolOpComputeType(x.type, scalarValueType)
                         : scalar_operands::scalarOpComputeType(x.type, scalarValueType, z.type);
  }
  const DataType compute = scalar_operands::scalarKernelType(operandType);
  if (s.inputs.size() == 2) {
    const SlotOperand& y = s.inputs[1];
    if (x.type == compute && y.type == compute && (isBool || z.type == compute)) return false;
    // Keep same-type FP8 scalar ops on the single-kernel FP8 legalization path.
    if (x.type == y.type && isFp8StorageType(x.type) && (isBool || z.type == x.type)) return false;
  } else {
    if (x.type == compute && (isBool || z.type == compute)) return false;
    // Keep WidenedScalarSignature and same-type FP8 legalization on their single-kernel MAP paths.
    if ((DataTypeUtils::isZ(x.type) || DataTypeUtils::isB(x.type)) && compute == DataType::DOUBLE &&
        (isBool || z.type == x.type))
      return false;
    if (isFp8StorageType(x.type) && (isBool || z.type == x.type)) return false;
  }
  if (x.elements() == 0 || z.elements() == 0) return false;
  if (s.inputs.size() == 2 && s.inputs[1].elements() == 0) return false;

  RowGraph graph;
  graph.opLabel = row->name.c_str();
  graph.realInputs = static_cast<int>(s.inputs.size());
  graph.realOutputs = 1;
  for (const SlotOperand& in : s.inputs) graph.inputRanks.push_back(static_cast<int>(in.shape.size()));
  const auto castTo = [&graph](const RowValue& value, DataType type) {
    RowGraphNode node;
    node.rowName = "cast";
    node.operands = {value};
    node.result = RowValue::node(static_cast<int>(graph.nodes.size()));
    node.iArgs = {ArgBinding::literal(static_cast<LongType>(type))};
    const RowValue result = node.result;
    graph.nodes.push_back(std::move(node));
    return result;
  };
  RowValue a = RowValue::input(0);
  if (x.type != compute) a = castTo(a, compute);
  std::vector<RowValue> callOperands = {a};
  if (s.inputs.size() == 2) {
    const SlotOperand& y = s.inputs[1];
    RowValue b = RowValue::input(1);
    DataType bType = y.type;
    if (operandType != compute && bType != operandType) {
      b = castTo(b, operandType);
      bType = operandType;
    }
    if (bType != compute) b = castTo(b, compute);
    callOperands.push_back(b);
  }
  const bool castOutput = !isBool && z.type != compute;
  RowGraphNode call;
  call.rowName = row->name;
  call.operands = std::move(callOperands);
  call.result = castOutput ? RowValue::node(static_cast<int>(graph.nodes.size())) : RowValue::output(0);
  for (const LongType value : s.iArgs) call.iArgs.push_back(ArgBinding::literal(value));
  for (const double value : s.tArgs) call.tArgs.push_back(ArgBinding::literal(value));
  for (const uint8_t value : s.bArgs) call.bArgs.push_back(ArgBinding::literalBoolArg(value != 0));
  const RowValue callResult = call.result;
  graph.nodes.push_back(std::move(call));
  if (castOutput) {
    RowGraphNode outCast;
    outCast.rowName = "cast";
    outCast.operands = {callResult};
    outCast.result = RowValue::output(0);
    outCast.iArgs = {ArgBinding::literal(static_cast<LongType>(z.type))};
    graph.nodes.push_back(std::move(outCast));
  }
  describeRowGraph(d, row, graph);
  return true;
}

// Broadcast assign(x, y) -> z with FP8 or mixed operand/output types (assign.cpp:95-126):
// convert y into z's type once (cast), then broadcast-copy into z (over UINT8 byte views when z is FP8
// so every FP8 code is copied bit for bit without a value round trip).
bool describeMixedTypeBroadcastAssign(RowDispatch& d, const KernelSpec* row) {
  const SlotDescriptor& s = d.slot;
  if (row->name != "assign" || s.inputs.size() != 2 || s.outputs.size() != 1 || !s.dArgs.empty() || !s.sArgs.empty())
    return false;
  const SlotOperand& x = s.inputs[0];
  const SlotOperand& y = s.inputs[1];
  const SlotOperand& z = s.outputs[0];
  if (!isFp8StorageType(z.type) && x.type == z.type && y.type == z.type) return false;
  KernelExprRead read;
  if (kernelExprCopyRead(y.shape, z.shape, read).empty()) return false;
  if (x.elements() == 0 || y.elements() == 0 || z.elements() == 0) return false;

  RowGraph graph;
  graph.opLabel = row->name.c_str();
  graph.realInputs = 2;
  graph.realOutputs = 1;
  graph.inputRanks = {static_cast<int>(x.shape.size()), static_cast<int>(y.shape.size())};
  const auto emitUnaryType = [&graph](const char* opName, const RowValue& value, DataType type) {
    RowGraphNode node;
    node.rowName = opName;
    node.operands = {value};
    node.result = RowValue::node(static_cast<int>(graph.nodes.size()));
    node.iArgs = {ArgBinding::literal(static_cast<LongType>(type))};
    const RowValue result = node.result;
    graph.nodes.push_back(std::move(node));
    return result;
  };
  RowValue yTyped = RowValue::input(1);
  if (y.type != z.type) yTyped = emitUnaryType("cast", yTyped, z.type);
  if (isFp8StorageType(z.type)) {
    const RowValue yBytes = emitUnaryType("bitcast", yTyped, DataType::UINT8);
    RowValue xBytes = RowValue::input(0);
    if (x.type != DataType::UINT8) {
      xBytes = emitUnaryType(isFp8StorageType(x.type) ? "bitcast" : "cast", xBytes, DataType::UINT8);
    }
    RowGraphNode copy;
    copy.rowName = "assign";
    copy.operands = {xBytes, yBytes};
    copy.result = RowValue::node(static_cast<int>(graph.nodes.size()));
    const RowValue zBytes = copy.result;
    graph.nodes.push_back(std::move(copy));
    RowGraphNode outCast;
    outCast.rowName = "bitcast";
    outCast.operands = {zBytes};
    outCast.result = RowValue::output(0);
    outCast.iArgs = {ArgBinding::literal(static_cast<LongType>(z.type))};
    graph.nodes.push_back(std::move(outCast));
  } else {
    RowValue xTyped = RowValue::input(0);
    if (x.type != z.type) xTyped = emitUnaryType("cast", xTyped, z.type);
    RowGraphNode copy;
    copy.rowName = "assign";
    copy.operands = {xTyped, yTyped};
    copy.result = RowValue::output(0);
    graph.nodes.push_back(std::move(copy));
  }
  describeRowGraph(d, row, graph);
  return true;
}

bool describeSpecializedRowCall(RowDispatch& d, const KernelSpec* row) {
  const SlotDescriptor& s = d.slot;
  const auto lit = [](LongType v) { return ArgBinding::literal(v); };

  // onnx_multi_head_attention with mixed float operand dtypes in concat mode (onnx_multi_head_attention.cpp:262-292):
  // native widens every present float operand to the join dtype (output 0's dtype) before running attention.
  if (row->name == "onnx_multi_head_attention" && s.inputs.size() >= 3 && s.outputs.size() >= 1 &&
      s.outputs.size() <= 3 && s.dArgs.empty() && s.sArgs.empty()) {
    const bool inPlace = s.inputs.size() > 6 && s.inputs[6].elements() > 0 && s.inputs[4].elements() > 0 &&
                         s.inputs[5].elements() > 0;
    const DataType targetType = s.outputs[0].type;
    if (!inPlace && isNativeFloatStorage(targetType)) {
      const size_t floatBound = std::min<size_t>(s.inputs.size(), 6u);
      bool needsCast = false;
      bool allFloat = true;
      for (size_t i = 0; i < floatBound; ++i) {
        const SlotOperand& in = s.inputs[i];
        const bool present = in.elements() > 0 && (i < 3 || !in.shape.empty());
        if (!present) continue;
        if (!isNativeFloatStorage(in.type)) {
          allFloat = false;
          break;
        }
        if (in.type != targetType) needsCast = true;
      }
      if (allFloat && needsCast) {
        RowGraph graph;
        graph.opLabel = "onnx_multi_head_attention";
        graph.realInputs = static_cast<int>(s.inputs.size());
        graph.realOutputs = static_cast<int>(s.outputs.size());
        for (const SlotOperand& in : s.inputs) graph.inputRanks.push_back(static_cast<int>(in.shape.size()));
        std::vector<RowValue> operands;
        operands.reserve(s.inputs.size());
        for (size_t i = 0; i < s.inputs.size(); ++i) {
          const SlotOperand& in = s.inputs[i];
          const bool present = i < floatBound && in.elements() > 0 && (i < 3 || !in.shape.empty());
          if (present && in.type != targetType) {
            const int castIdx = static_cast<int>(graph.nodes.size());
            graph.nodes.push_back(RowGraphNode{"cast", {RowValue::input(static_cast<int>(i))},
                                               RowValue::node(castIdx), {lit(static_cast<LongType>(targetType))}, {},
                                               {}});
            operands.push_back(RowValue::node(castIdx));
          } else {
            operands.push_back(RowValue::input(static_cast<int>(i)));
          }
        }
        RowGraphNode call;
        call.rowName = "onnx_multi_head_attention";
        call.operands = std::move(operands);
        call.result = RowValue::output(0);
        const int callNodeIdx = static_cast<int>(graph.nodes.size());
        // DECLARE_SHAPE_FN(onnx_multi_head_attention) always produces 3 results: output, present_key, present_value.
        for (size_t o = 1; o < 3; ++o) {
          if (o < s.outputs.size()) {
            call.moreResults.push_back(RowValue::output(static_cast<int>(o)));
          } else {
            call.moreResults.push_back(RowValue::node(callNodeIdx + static_cast<int>(o)));
          }
        }
        for (const LongType value : s.iArgs) call.iArgs.push_back(lit(value));
        for (const double value : s.tArgs) call.tArgs.push_back(ArgBinding::literal(value));
        for (const uint8_t value : s.bArgs) call.bArgs.push_back(ArgBinding::literalBoolArg(value != 0));
        graph.nodes.push_back(std::move(call));
        describeRowGraph(d, row, graph);
        return true;
      }
    }
  }

  // fp8_quantize per-group mode (mode == 2, fp8_quantize.cpp:83-86): pad hiddenDim to a multiple of
  // groupSize with 0.0 (zero never affects per-group AMax, NaN-first preserved), reshape to
  // [T * numGroups, groupSize], compute per-group FP8 scale and quantized INT8 bytes, reshape scales
  // to [T, numGroups] and slice quantized codes back to [T, hiddenDim].
  if (row->name == "fp8_quantize" && s.inputs.size() == 1 && s.outputs.size() == 2 &&
      !s.iArgs.empty() && s.iArgs[0] == 2 && s.inputs[0].shape.size() == 2 &&
      s.inputs[0].shape[0] > 0 && s.inputs[0].shape[1] > 0) {
    const LongType groupSize = s.iArgs.size() > 1 ? s.iArgs[1] : 128;
    const LongType format = s.iArgs.size() > 2 ? s.iArgs[2] : 0;
    if (groupSize > 0 && groupSize <= std::numeric_limits<int>::max() && (format == 0 || format == 1)) {
      const LongType numTokens = s.inputs[0].shape[0];
      const LongType hiddenDim = s.inputs[0].shape[1];
      const LongType numGroups = (hiddenDim + groupSize - 1) / groupSize;
      const LongType paddedDim = numGroups * groupSize;
      const LongType padCols = paddedDim - hiddenDim;
      const DataType fp8Type = format == 0 ? DataType::FLOAT8 : DataType::FLOAT8_E5M2;
      const double fp8Max = format == 0 ? 448.0 : 57344.0;

      RowGraph graph;
      graph.opLabel = "fp8_quantize";
      graph.realInputs = 1;
      graph.realOutputs = 2;
      graph.rank = 2;
      auto emitNode = [&](std::string opName, std::vector<RowValue> operands, std::vector<ArgBinding> iArgs = {},
                          std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
        const int idx = static_cast<int>(graph.nodes.size());
        graph.nodes.push_back(
            RowGraphNode{std::move(opName), std::move(operands), RowValue::node(idx), std::move(iArgs),
                         std::move(tArgs), std::move(bArgs)});
        return idx;
      };
      RowValue source = RowValue::input(0);
      if (padCols > 0) {
        const int col0 = emitNode("slice", {source}, {lit(0), lit(0), lit(numTokens), lit(1)});
        const int zeroCol = emitNode("zeros_as", {RowValue::node(col0)});
        const int padBlock =
            padCols == 1 ? zeroCol : emitNode("tile", {RowValue::node(zeroCol)}, {lit(1), lit(padCols)});
        source = RowValue::node(emitNode("concat", {source, RowValue::node(padBlock)}, {lit(1)}));
      }
      const int grouped = emitNode("reshape", {source}, {lit(numTokens * numGroups), lit(groupSize)});
      const int absMax = emitNode("reduce_same/AMax", {RowValue::node(grouped)}, {lit(1)}, {},
                                  {ArgBinding::literalBoolArg(true)});
      const int absMaxF32 = emitNode("cast", {RowValue::node(absMax)}, {lit(static_cast<LongType>(DataType::FLOAT32))});
      const int rawScale = emitNode("div_scalar", {RowValue::node(absMaxF32)}, {}, {ArgBinding::literal(fp8Max)});
      const int isZero = emitNode("equals_scalar", {RowValue::node(rawScale)}, {}, {ArgBinding::literal(0.0)});
      const int one = emitNode("ones_as", {RowValue::node(rawScale)});
      const int scale2d = emitNode("Where", {RowValue::node(isZero), RowValue::node(one), RowValue::node(rawScale)});
      graph.nodes.push_back(RowGraphNode{"reshape", {RowValue::node(scale2d)}, RowValue::output(1),
                                         {lit(numTokens), lit(numGroups)}, {}, {}});
      const int xF32 = emitNode("cast", {RowValue::node(grouped)}, {lit(static_cast<LongType>(DataType::FLOAT32))});
      const int scaled = emitNode("divide", {RowValue::node(xF32), RowValue::node(scale2d)});
      const int clamped =
          emitNode("clipbyvalue", {RowValue::node(scaled)}, {}, {ArgBinding::literal(-fp8Max), ArgBinding::literal(fp8Max)});
      const int asFp8 = emitNode("cast", {RowValue::node(clamped)}, {lit(static_cast<LongType>(fp8Type))});
      const int codesGrouped = emitNode("bitcast", {RowValue::node(asFp8)}, {lit(static_cast<LongType>(DataType::INT8))});
      if (padCols > 0) {
        const int codesPadded = emitNode("reshape", {RowValue::node(codesGrouped)}, {lit(numTokens), lit(paddedDim)});
        graph.nodes.push_back(RowGraphNode{"slice", {RowValue::node(codesPadded)}, RowValue::output(0),
                                           {lit(0), lit(0), lit(numTokens), lit(hiddenDim)}, {}, {}});
      } else {
        graph.nodes.push_back(RowGraphNode{"reshape", {RowValue::node(codesGrouped)}, RowValue::output(0),
                                           {lit(numTokens), lit(hiddenDim)}, {}, {}});
      }
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // bits_hamming_distance accepts two equal-length inputs of differing shapes by walking both in
  // logical C order; reshape input 1 to input 0's shape so the coequal REDUCE contract holds.
  if (row->name == "bits_hamming_distance" && s.inputs.size() == 2 && s.outputs.size() == 1 &&
      s.inputs[0].shape != s.inputs[1].shape && s.inputs[0].elements() == s.inputs[1].elements()) {
    RowGraph graph;
    graph.opLabel = "bits_hamming_distance";
    graph.realInputs = 2;
    graph.realOutputs = 1;
    graph.rank = -1;
    graph.anyRankInputs = {1};
    std::vector<ArgBinding> targetDims;
    targetDims.reserve(s.inputs[0].shape.size());
    for (LongType dim : s.inputs[0].shape) targetDims.push_back(lit(dim));
    graph.nodes = {
        RowGraphNode{"reshape", {RowValue::input(1)}, RowValue::node(0), std::move(targetDims), {}, {}},
        RowGraphNode{"bits_hamming_distance", {RowValue::input(0), RowValue::node(0)}, RowValue::output(0), {}, {}, {}},
    };
    describeRowGraph(d, row, graph);
    return true;
  }

  // cascade_attention empty operands: an empty query has an empty output (no-op copy), and a
  // non-empty query with an empty KV cache (kvLen == 0) writes all zeros to the output.
  if (row->name == "cascade_attention" && s.inputs.size() == 3 && s.outputs.size() == 1 &&
      s.inputs[0].shape.size() == 4 && s.inputs[1].shape.size() == 4 && s.inputs[2].shape.size() == 4) {
    const auto& q = s.inputs[0].shape;
    const auto& k = s.inputs[1].shape;
    const auto& v = s.inputs[2].shape;
    const LongType chunkSize = s.iArgs.empty() ? 512 : s.iArgs[0];
    const bool valid = chunkSize > 0 && k[0] == q[0] && k[1] == q[1] && k[3] == q[3] && v == k &&
                       s.outputs[0].shape == q && DataTypeUtils::isR(s.inputs[0].type) &&
                       s.inputs[1].type == s.inputs[0].type && s.inputs[2].type == s.inputs[0].type &&
                       s.outputs[0].type == s.inputs[0].type;
    if (valid && (s.outputs[0].elements() == 0 || k[2] == 0)) {
      if (s.outputs[0].elements() == 0) {
        describeCast(d, {0});
      } else {
        RowGraph graph;
        graph.opLabel = "cascade_attention";
        graph.realInputs = 3;
        graph.realOutputs = 1;
        graph.rank = 4;
        graph.nodes = {RowGraphNode{"zeros_as", {RowValue::input(0)}, RowValue::output(0), {}, {}, {}}};
        describeRowGraph(d, row, graph);
      }
      return true;
    }
  }

  // per_layer_embedding with an empty vocab table (ple_weight[0] == 0): every token id is
  // out-of-range (zero-filled PLE contribution), so output == hidden_states.
  if (row->name == "per_layer_embedding" && s.inputs.size() == 3 && s.outputs.size() == 1 &&
      s.inputs[0].shape.size() == 3 && s.inputs[1].shape.size() == 2 && s.inputs[2].shape.size() == 2 &&
      s.inputs[1].shape[0] == 0) {
    const auto& hidden = s.inputs[0].shape;
    const auto& table = s.inputs[1].shape;
    const auto& ids = s.inputs[2].shape;
    if (ids[0] == hidden[0] && ids[1] == hidden[1] && table[1] == hidden[2] && s.outputs[0].shape == hidden &&
        s.inputs[1].type == s.inputs[0].type && s.outputs[0].type == s.inputs[0].type) {
      describeCast(d, {0});
      return true;
    }
  }

  // attention_distillation_loss / attention_distillation_loss_grad with remainder teacher heads
  // (tHeads > sHeads && tHeads % sHeads != 0): student head h averages teacher heads
  // [h*ratio, (h+1)*ratio) where ratio = tHeads / sHeads; teacher heads past sHeads*ratio are
  // ungrouped and receive zero gradient. Emitted flat (no nested composite calls).
  if ((row->name == "attention_distillation_loss" || row->name == "attention_distillation_loss_grad") &&
      s.inputs.size() == 2 && s.inputs[0].shape.size() == 4 && s.inputs[1].shape.size() == 4) {
    const auto& student = s.inputs[0].shape;
    const auto& teacher = s.inputs[1].shape;
    const bool isGrad = row->name == "attention_distillation_loss_grad";
    const bool valid = student[0] > 0 && student[1] > 0 && student[2] > 0 && student[3] > 0 &&
                       teacher[0] == student[0] && teacher[2] == student[2] && teacher[3] == student[3] &&
                       teacher[1] > student[1] && (teacher[1] % student[1]) != 0 &&
                       DataTypeUtils::isR(s.inputs[0].type) && DataTypeUtils::isR(s.inputs[1].type) &&
                       (isGrad ? (s.outputs.size() == 2 && s.outputs[0].shape == student &&
                                  s.outputs[1].shape == teacher && s.outputs[0].type == s.inputs[0].type &&
                                  s.outputs[1].type == s.inputs[1].type)
                               : (s.outputs.size() == 1 && s.outputs[0].shape.empty() &&
                                  s.outputs[0].type == s.inputs[0].type));
    if (valid) {
      const LongType B = student[0];
      const LongType sHeads = student[1];
      const LongType seq = student[2];
      const LongType cols = student[3];
      const LongType ratio = teacher[1] / sHeads;
      const LongType usedHeads = sHeads * ratio;
      const LongType remHeads = teacher[1] - usedHeads;
      const ArgBinding accType = ArgBinding::accumulatorOf({0, 1}, {});
      const ArgBinding dbl = lit(static_cast<LongType>(DataType::DOUBLE));
      const ArgBinding litFalse = ArgBinding::literalBoolArg(false);
      RowGraph graph;
      graph.opLabel = row->name.c_str();
      graph.realInputs = 2;
      graph.realOutputs = isGrad ? 2 : 1;
      graph.rank = 4;
      auto& nodes = graph.nodes;
      auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                      std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
        const int id = static_cast<int>(nodes.size());
        nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                     std::move(tArgs), std::move(bArgs)});
        return id;
      };
      const int tUsed = emit("slice", {RowValue::input(1)},
                             {lit(0), lit(0), lit(0), lit(0), lit(B), lit(usedHeads), lit(seq), lit(cols)});
      const int sCast = emit("cast", {RowValue::input(0)}, {accType});
      const int tCast = emit("cast", {RowValue::node(tUsed)}, {accType});
      const int tGrouped = emit("reshape", {RowValue::node(tCast)},
                                {lit(B), lit(sHeads), lit(ratio), lit(seq), lit(cols)});
      const int tAvg = emit("reduce_mean", {RowValue::node(tGrouped)}, {lit(2)}, {}, {litFalse});
      const int nB = emit("size_at", {RowValue::input(0)}, {lit(0)});
      const int nSh = emit("size_at", {RowValue::input(0)}, {lit(1)});
      const int nSeq = emit("size_at", {RowValue::input(0)}, {lit(2)});
      const int nCols = emit("size_at", {RowValue::input(0)}, {lit(3)});
      const int n01 = emit("multiply", {RowValue::node(nB), RowValue::node(nSh)});
      const int n012 = emit("multiply", {RowValue::node(n01), RowValue::node(nSeq)});
      const int nAll = emit("multiply", {RowValue::node(n012), RowValue::node(nCols)});
      const int nDbl = emit("cast", {RowValue::node(nAll)}, {dbl});
      const int diff = emit("subtract", {RowValue::node(sCast), RowValue::node(tAvg)});
      if (!isGrad) {
        const int sq = emit("multiply", {RowValue::node(diff), RowValue::node(diff)});
        const int rowSums = emit("reduce_sum", {RowValue::node(sq)}, {lit(3)}, {}, {litFalse});
        const int rowFlat = emit("reshape", {RowValue::node(rowSums)}, {lit(-1)});
        const int totalLoss = emit("reduce_sum", {RowValue::node(rowFlat)}, {lit(0)}, {}, {litFalse});
        const int totalLossD = emit("cast", {RowValue::node(totalLoss)}, {dbl});
        const int mseDbl = emit("divide", {RowValue::node(totalLossD), RowValue::node(nDbl)});
        nodes.push_back(
            RowGraphNode{"cast", {RowValue::node(mseDbl)}, RowValue::output(0), {ArgBinding::typeOfOutput(0)}, {}, {}});
      } else {
        const int oneDbl = emit("divide", {RowValue::node(nDbl), RowValue::node(nDbl)});
        const int twoDbl = emit("add", {RowValue::node(oneDbl), RowValue::node(oneDbl)});
        const int scaleDbl = emit("divide", {RowValue::node(twoDbl), RowValue::node(nDbl)});
        const int scaleAcc = emit("cast", {RowValue::node(scaleDbl)}, {accType});
        const int dStudentAcc = emit("multiply", {RowValue::node(diff), RowValue::node(scaleAcc)});
        nodes.push_back(RowGraphNode{"cast", {RowValue::node(dStudentAcc)}, RowValue::output(0),
                                     {ArgBinding::typeOfOutput(0)}, {}, {}});
        const int negGrad = emit("neg", {RowValue::node(dStudentAcc)});
        const int numHeadsInt = emit("size_at", {RowValue::node(tGrouped)}, {lit(2)});
        const int numHeadsAcc = emit("cast", {RowValue::node(numHeadsInt)}, {accType});
        const int tGradGrouped = emit("divide", {RowValue::node(negGrad), RowValue::node(numHeadsAcc)});
        const int tGrad5 =
            emit("reshape", {RowValue::node(tGradGrouped)}, {lit(B), lit(sHeads), lit(1), lit(seq), lit(cols)});
        const int tGradTiled =
            emit("tile", {RowValue::node(tGrad5)}, {lit(1), lit(1), lit(ratio), lit(1), lit(1)});
        const int tGradUsedAcc =
            emit("reshape", {RowValue::node(tGradTiled)}, {lit(B), lit(usedHeads), lit(seq), lit(cols)});
        const int tGradUsed = emit("cast", {RowValue::node(tGradUsedAcc)}, {ArgBinding::typeOfOutput(1)});
        const int tRem = emit("slice", {RowValue::input(1)},
                              {lit(0), lit(usedHeads), lit(0), lit(0), lit(B), lit(remHeads), lit(seq), lit(cols)});
        const int tRemZeros = emit("zeros_as", {RowValue::node(tRem)});
        nodes.push_back(RowGraphNode{"concat", {RowValue::node(tGradUsed), RowValue::node(tRemZeros)},
                                     RowValue::output(1), {lit(1)}, {}, {}});
      }
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // upsampling2d_bp / upsampling3d_bp with integer gradO: fold in EXACT_DOUBLE_OR_FLOAT32
  // (DOUBLE for 32/64-bit integer gradO or DOUBLE gradI, FLOAT32 for 8/16-bit integer gradO into
  // narrower float) via flat non-composite matmul(serialFma=true) nodes.
  if ((row->name == "upsampling2d_bp" || row->name == "upsampling3d_bp") && s.inputs.size() == 2 &&
      s.outputs.size() == 1 && DataTypeUtils::isZ(s.inputs[1].type) && DataTypeUtils::isR(s.outputs[0].type)) {
    const int spatial = (row->name == "upsampling2d_bp") ? 2 : 3;
    const size_t rank = static_cast<size_t>(spatial) + 2;
    const bool channelsFirst = !s.iArgs.empty() && static_cast<int>(s.iArgs[0]) != 0;
    const auto& x = s.inputs[0].shape;
    const auto& g = s.inputs[1].shape;
    const int channel = channelsFirst ? 1 : spatial + 1;
    const int firstSpatial = channelsFirst ? 2 : 1;
    bool valid = x.size() == rank && g.size() == rank && s.outputs[0].shape == x && g[0] == x[0] &&
                 g[channel] == x[channel];
    LongType windowSize = 1;
    for (int k = 0; k < spatial && valid; ++k) {
      const LongType inExt = x[firstSpatial + k];
      const LongType outExt = g[firstSpatial + k];
      if (inExt <= 0 || outExt <= 0 || (outExt % inExt) != 0) {
        valid = false;
      } else {
        windowSize *= (outExt / inExt);
      }
    }
    if (valid && x[0] > 0 && x[channel] > 0) {
      const DataType accType =
          (DataTypeUtils::sizeOfElement(s.inputs[1].type) >= 4 || s.outputs[0].type == DataType::DOUBLE)
              ? DataType::DOUBLE
              : DataType::FLOAT32;
      std::vector<ArgBinding> dims = {lit(x[0])};
      std::vector<ArgBinding> nonFactorAxes = {lit(0)};
      if (channelsFirst) {
        nonFactorAxes.push_back(lit(static_cast<LongType>(dims.size())));
        dims.push_back(lit(x[channel]));
      }
      std::vector<ArgBinding> factorAxes;
      for (int k = 0; k < spatial; ++k) {
        nonFactorAxes.push_back(lit(static_cast<LongType>(dims.size())));
        dims.push_back(lit(x[firstSpatial + k]));
        factorAxes.push_back(lit(static_cast<LongType>(dims.size())));
        dims.push_back(lit(g[firstSpatial + k] / x[firstSpatial + k]));
      }
      if (!channelsFirst) {
        nonFactorAxes.push_back(lit(static_cast<LongType>(dims.size())));
        dims.push_back(lit(x[channel]));
      }
      std::vector<ArgBinding> perm = std::move(nonFactorAxes);
      perm.insert(perm.end(), factorAxes.begin(), factorAxes.end());
      const ArgBinding bFalse = ArgBinding::literalBoolArg(false);
      const ArgBinding bTrue = ArgBinding::literalBoolArg(true);
      RowGraph graph;
      graph.opLabel = row->name.c_str();
      graph.realInputs = 2;
      graph.realOutputs = 1;
      graph.rank = static_cast<int>(rank);
      graph.nodes = {
          {"cast", {RowValue::input(1)}, RowValue::node(0), {lit(static_cast<LongType>(accType))}, {}, {}},
          {"reshape", {RowValue::node(0)}, RowValue::node(1), std::move(dims), {}, {}},
          {"permute", {RowValue::node(1)}, RowValue::node(2), std::move(perm), {}, {}},
          {"reshape", {RowValue::node(2)}, RowValue::node(3), {lit(-1), lit(windowSize)}, {}, {}},
          {"slice", {RowValue::node(3)}, RowValue::node(4), {lit(0), lit(0), lit(1), lit(windowSize)}, {}, {}},
          {"ones_as", {RowValue::node(4)}, RowValue::node(5), {}, {}, {}},
          {"reshape", {RowValue::node(5)}, RowValue::node(6), {lit(windowSize), lit(1)}, {}, {}},
          {"matmul", {RowValue::node(3), RowValue::node(6)}, RowValue::node(7), {bFalse, bFalse, bFalse, bTrue},
           {ArgBinding::literal(1.0)}, {}},
          {"reshape", {RowValue::node(7)}, RowValue::node(8), {ArgBinding::dimsOfOutput(0)}, {}, {}},
          {"cast", {RowValue::node(8)}, RowValue::output(0), {ArgBinding::typeOfOutput(0)}, {}, {}},
      };
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // modelopt_fp8_linear / modelopt_nvfp4_linear with empty batch/output or zero inner dimension K:
  // after validating the structural contract, K == 0 yields a zero-filled output (and m == 0 || n == 0
  // is a valid empty no-op).
  if ((row->name == "modelopt_fp8_linear" || row->name == "modelopt_nvfp4_linear") && s.inputs.size() == 4 &&
      s.outputs.size() == 1 && s.iArgs.size() == 1 && s.tArgs.empty() && s.bArgs.empty()) {
    const LongType floatOut = s.iArgs[0];
    const auto& x = s.inputs[0].shape;
    const auto& w = s.inputs[1].shape;
    const auto& sc = s.inputs[2].shape;
    const auto& sec = s.inputs[3].shape;
    const bool isNv = (row->name == "modelopt_nvfp4_linear");
    if ((floatOut == 0 || floatOut == 1) && !x.empty() && w.size() == 2 && sec.empty()) {
      const LongType k = x.back();
      const LongType n = w[0];
      LongType m = 1;
      for (size_t i = 0; i + 1 < x.size(); ++i) m *= x[i];
      std::vector<LongType> expectedOut = x;
      expectedOut.back() = n;
      const DataType xType = s.inputs[0].type;
      const DataType wType = s.inputs[1].type;
      const DataType sType = s.inputs[2].type;
      const DataType secType = s.inputs[3].type;
      const DataType zType = s.outputs[0].type;
      const bool numeric = (DataTypeUtils::isR(xType) || DataTypeUtils::isZ(xType)) &&
                           (DataTypeUtils::isR(zType) || DataTypeUtils::isZ(zType));
      const bool shapeAndDtypeOk =
          numeric && s.outputs[0].shape == expectedOut && (floatOut == 0 || zType == DataType::FLOAT32) &&
          (isNv ? (sc.size() == 2 && (k % 16) == 0 && w[1] == k / 2 && sc[0] == n && sc[1] == k / 16 &&
                   wType == DataType::UINT8 && sType == DataType::FLOAT8 && secType == DataType::FLOAT32)
                : (sc.empty() && w[1] == k && wType == DataType::FLOAT8 && sType == DataType::FLOAT32 &&
                   secType == DataType::FLOAT32));
      if (shapeAndDtypeOk && (m == 0 || n == 0 || k == 0)) {
        d.kind = RowProgramKind::FILL;
        d.fill = FillContract{};
        d.fill.outputType = zType;
        d.fill.hasDefinedValue = true;
        d.fill.fillValue = 0.0;
        bindTypes(d, zType, zType);
        return true;
      }
    }
  }

  // random_multinomial (generic/random/multinomial.cpp, helpers/cpu/random.cpp fillRandomMultiNomial):
  // Gumbel-max trick with uniform draws in [DataTypeUtils::min<Tx>(), 1.0] indexed [B, S, K].
  if (row->name == "random_multinomial" && s.inputs.size() == 2 && s.outputs.size() == 1 &&
      s.inputs[0].shape.size() == 2 && s.inputs[0].elements() > 0 && s.inputs[1].elements() == 1 &&
      s.outputs[0].shape.size() == 2) {
    const LongType rawDimC = !s.iArgs.empty() ? (s.iArgs[0] >= 0 ? s.iArgs[0] : s.iArgs[0] + 2) : 1;
    if (rawDimC == 0 || rawDimC == 1) {
      const int dimC = static_cast<int>(rawDimC);
      const int dimA = dimC == 0 ? 1 : 0;
      const LongType B = s.inputs[0].shape[static_cast<size_t>(dimC)];
      const LongType K = s.inputs[0].shape[static_cast<size_t>(dimA)];
      const LongType S = s.outputs[0].shape[static_cast<size_t>(dimA)];
      if (s.outputs[0].shape[static_cast<size_t>(dimC)] == B && S > 0 && K > 0) {
        RowGraph graph;
        graph.opLabel = "random_multinomial";
        graph.realInputs = 2;
        graph.realOutputs = 1;
        graph.rank = 2;
        graph.inputRanks = {2, static_cast<int>(s.inputs[1].shape.size())};
        auto& nodes = graph.nodes;
        auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                        std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
          const int id = static_cast<int>(nodes.size());
          nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                       std::move(tArgs), std::move(bArgs)});
          return id;
        };
        const int flatIn = emit("reshape", {RowValue::input(0)}, {lit(-1), lit(1)});
        const int firstEl = emit("slice", {RowValue::node(flatIn)}, {lit(0), lit(0), lit(1), lit(1)});
        if (K == 1) {
          const int zeroEl = emit("zeros_as", {RowValue::node(firstEl)});
          const int zeroCast = emit("cast", {RowValue::node(zeroEl)}, {ArgBinding::typeOfOutput(0)});
          nodes.push_back(
              RowGraphNode{"tile", {RowValue::node(zeroCast)}, RowValue::output(0), {ArgBinding::dimsOfOutput(0)}, {}, {}});
        } else {
          const DataType workType = DataTypeUtils::isR(s.inputs[0].type) ? s.inputs[0].type : DataType::FLOAT32;
          const double minVal = (workType == DataType::DOUBLE) ? 2.2250738585072014e-308
                                : (workType == DataType::HALF) ? 6.103515625e-5
                                                               : 1.1754943508222875e-38;
          const int outGrid = emit("tile", {RowValue::node(firstEl)}, {ArgBinding::dimsOfOutput(0)});
          const int bSize = emit("size_at", {RowValue::input(0)}, {lit(dimC)});
          const int kSize = emit("size_at", {RowValue::input(0)}, {lit(dimA)});
          const int sSize = emit("size_at", {RowValue::node(outGrid)}, {lit(dimA)});
          const int bs = emit("multiply", {RowValue::node(bSize), RowValue::node(sSize)});
          const int bsk = emit("multiply", {RowValue::node(bs), RowValue::node(kSize)});
          const int shapeVec = emit("reshape", {RowValue::node(bsk)}, {lit(1)});
          const int u1d = emit("randomuniform", {RowValue::node(shapeVec)}, {lit(static_cast<LongType>(workType))},
                               {ArgBinding::literal(minVal), ArgBinding::literal(1.0)});
          const int u3d = emit("reshape", {RowValue::node(u1d)}, {lit(B), lit(S), lit(K)});
          const int logU = emit("log", {RowValue::node(u3d)});
          const int negLogU = emit("neg", {RowValue::node(logU)});
          const int gumbel = emit("log", {RowValue::node(negLogU)});
          int logitsWork = emit("cast", {RowValue::input(0)}, {lit(static_cast<LongType>(workType))});
          if (dimC == 1) {
            logitsWork = emit("transpose", {RowValue::node(logitsWork)}, {lit(1), lit(0)});
          }
          const int logits3d = emit("reshape", {RowValue::node(logitsWork)}, {lit(B), lit(1), lit(K)});
          const int scores = emit("subtract", {RowValue::node(logits3d), RowValue::node(gumbel)});
          int idx = emit("argmax", {RowValue::node(scores)}, {lit(2)}, {}, {ArgBinding::literalBoolArg(false)});
          if (dimC == 1) {
            idx = emit("transpose", {RowValue::node(idx)}, {lit(1), lit(0)});
          }
          nodes.push_back(
              RowGraphNode{"cast", {RowValue::node(idx)}, RowValue::output(0), {ArgBinding::typeOfOutput(0)}, {}, {}});
        }
        describeRowGraph(d, row, graph);
        return true;
      }
    }
  }

  // dynamic_stitch (transforms/dynamic_stitch.cpp:32-128): K integer index inputs followed by K data inputs.
  // Output [max(index) + 1, row...] with output[index[k][j]] = data[k][j], last partition/entry wins on
  // duplicate indices, unnamed rows zero-filled. Lowered centrally for any K >= 1, mixed dtypes, BOOL,
  // and bit-exact FP8 (via UINT8 bitcast).
  if (row->name == "dynamic_stitch" && s.inputs.size() >= 2 && (s.inputs.size() % 2) == 0 && s.outputs.size() == 1 &&
      !s.outputs[0].shape.empty()) {
    const size_t kParts = s.inputs.size() / 2;
    const DataType outType = s.outputs[0].type;
    bool typesOk = outType != DataType::UNKNOWN && !DataTypeUtils::isS(outType);
    for (size_t e = 0; e < kParts && typesOk; ++e) {
      if (!DataTypeUtils::isZ(s.inputs[e].type)) typesOk = false;
      if (s.inputs[kParts + e].type == DataType::UNKNOWN || DataTypeUtils::isS(s.inputs[kParts + e].type))
        typesOk = false;
      if (s.inputs[kParts + e].shape.size() < s.inputs[e].shape.size()) typesOk = false;
      for (size_t dIdx = 0; dIdx < s.inputs[e].shape.size() && typesOk; ++dIdx) {
        if (s.inputs[kParts + e].shape[dIdx] != s.inputs[e].shape[dIdx]) typesOk = false;
      }
    }
    if (typesOk) {
      const LongType outElems = s.outputs[0].elements();
      const LongType numRows = s.outputs[0].shape[0];
      std::vector<size_t> nonEmpty;
      for (size_t e = 0; e < kParts; ++e) {
        if (s.inputs[e].elements() > 0 && s.inputs[kParts + e].elements() > 0) nonEmpty.push_back(e);
      }
      if (outElems == 0 || numRows <= 0 || nonEmpty.empty()) {
        d.kind = RowProgramKind::FILL;
        d.fill = FillContract{};
        d.fill.outputType = outType;
        d.fill.hasDefinedValue = true;
        d.fill.fillValue = 0.0;
        bindTypes(d, outType, outType);
        return true;
      }
      const LongType rowElems = outElems / numRows;
      const bool outIsFp8 = (outType == DataType::FLOAT8 || outType == DataType::FLOAT8_E5M2);
      const bool outIsBool = (outType == DataType::BOOL);
      RowGraph graph;
      graph.opLabel = "dynamic_stitch";
      graph.realInputs = static_cast<int>(s.inputs.size());
      graph.realOutputs = 1;
      graph.rank = -1;
      for (int idx = 1; idx < graph.realInputs; ++idx) graph.anyRankInputs.push_back(idx);
      auto& nodes = graph.nodes;
      auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                      std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
        const int id = static_cast<int>(nodes.size());
        nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                     std::move(tArgs), std::move(bArgs)});
        return RowValue::node(id);
      };
      const ArgBinding asInt64 = lit(static_cast<LongType>(DataType::INT64));
      const ArgBinding asUint8 = lit(static_cast<LongType>(DataType::UINT8));
      const ArgBinding asOut = lit(static_cast<LongType>(outType));
      const ArgBinding unchecked = ArgBinding::literalBoolArg(false);
      std::vector<RowValue> flatIdxs;
      std::vector<RowValue> flatDatas;
      flatIdxs.reserve(nonEmpty.size());
      flatDatas.reserve(nonEmpty.size());
      for (size_t e : nonEmpty) {
        const RowValue idxCast = s.inputs[e].type == DataType::INT64
                                     ? RowValue::input(static_cast<int>(e))
                                     : emit("cast", {RowValue::input(static_cast<int>(e))}, {asInt64});
        flatIdxs.push_back(emit("reshape", {idxCast}, {lit(-1)}));
        const int dataIn = static_cast<int>(kParts + e);
        const DataType dType = s.inputs[kParts + e].type;
        RowValue dataVal = RowValue::input(dataIn);
        if (outIsFp8) {
          if (dType != outType) dataVal = emit("cast", {dataVal}, {asOut});
          dataVal = emit("bitcast", {dataVal}, {asUint8});
        } else if (outIsBool) {
          if (dType != DataType::BOOL) dataVal = emit("cast", {dataVal}, {asOut});
          dataVal = emit("cast", {dataVal}, {asUint8});
        } else if (dType != outType) {
          dataVal = emit("cast", {dataVal}, {asOut});
        }
        flatDatas.push_back(emit("reshape", {dataVal}, {lit(-1), lit(rowElems)}));
      }
      const RowValue idxCat = flatIdxs.size() == 1 ? flatIdxs[0] : emit("concat", std::move(flatIdxs), {lit(0)});
      const RowValue dataCat = flatDatas.size() == 1 ? flatDatas[0] : emit("concat", std::move(flatDatas), {lit(0)});
      const RowValue flatData = emit("reshape", {dataCat}, {lit(-1)});
      const RowValue firstEl = emit("slice", {flatData}, {lit(0), lit(1)});
      const RowValue zeroEl = emit("zeros_as", {firstEl});
      const RowValue zero2d = emit("reshape", {zeroEl}, {lit(1), lit(1)});
      const RowValue base = emit("tile", {zero2d}, {lit(numRows), lit(rowElems)});
      const RowValue scattered = emit("scatter_upd", {base, idxCat, dataCat}, {}, {}, {unchecked, unchecked});
      if (outIsFp8) {
        const RowValue reshaped = emit("reshape", {scattered}, {ArgBinding::dimsOfOutput(0)});
        nodes.push_back(RowGraphNode{"bitcast", {reshaped}, RowValue::output(0), {asOut}, {}, {}});
      } else if (outIsBool) {
        const RowValue reshaped = emit("reshape", {scattered}, {ArgBinding::dimsOfOutput(0)});
        nodes.push_back(RowGraphNode{"cast", {reshaped}, RowValue::output(0), {asOut}, {}, {}});
      } else {
        nodes.push_back(
            RowGraphNode{"reshape", {scattered}, RowValue::output(0), {ArgBinding::dimsOfOutput(0)}, {}, {}});
      }
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // dynamic_partition_bp with empty partitions, empty data, or > 4 partitions (kDynamicPartitionBp*Graph handles
  // 2..4 non-empty partitions).
  if (row->name == "dynamic_partition_bp" && s.inputs.size() >= 3 && !s.iArgs.empty() && s.iArgs[0] >= 1 &&
      s.inputs.size() == static_cast<size_t>(s.iArgs[0] + 2) && s.outputs.size() == 1) {
    const int kParts = static_cast<int>(s.iArgs[0]);
    const auto& dataShape = s.inputs[0].shape;
    const auto& idxShape = s.inputs[1].shape;
    const DataType storage = s.inputs[0].type;
    const DataType outType = s.outputs[0].type;
    bool ok = storage != DataType::UNKNOWN && !DataTypeUtils::isS(storage) && storage != DataType::FLOAT8 &&
              storage != DataType::FLOAT8_E5M2 && outType == storage && DataTypeUtils::isZ(s.inputs[1].type) &&
              idxShape.size() <= dataShape.size() && s.outputs[0].shape == dataShape;
    for (size_t di = 0; di < idxShape.size() && ok; ++di) {
      if (idxShape[di] != dataShape[di]) ok = false;
    }
    const size_t sliceRank = ok ? (dataShape.size() - idxShape.size()) : 0;
    std::vector<int> nonEmptyParts;
    bool hasEmptyPart = false;
    for (int p = 0; p < kParts && ok; ++p) {
      const auto& g = s.inputs[static_cast<size_t>(p + 2)];
      if (g.type != storage || g.shape.size() != sliceRank + 1) {
        ok = false;
        break;
      }
      for (size_t di = 0; di < sliceRank && ok; ++di) {
        if (g.shape[di + 1] != dataShape[idxShape.size() + di]) ok = false;
      }
      if (g.elements() == 0)
        hasEmptyPart = true;
      else
        nonEmptyParts.push_back(p);
    }
    if (ok && (hasEmptyPart || kParts < 2 || kParts > 4 || s.inputs[0].elements() == 0)) {
      if (s.inputs[0].elements() == 0 || nonEmptyParts.empty()) {
        d.kind = RowProgramKind::FILL;
        d.fill = FillContract{};
        d.fill.outputType = outType;
        d.fill.hasDefinedValue = true;
        d.fill.fillValue = 0.0;
        bindTypes(d, outType, outType);
        return true;
      }
      RowGraph graph;
      graph.opLabel = "dynamic_partition_bp";
      graph.realInputs = kParts + 2;
      graph.realOutputs = 1;
      graph.rank = -1;
      for (int input = 1; input < kParts + 2; ++input) graph.anyRankInputs.push_back(input);
      auto& nodes = graph.nodes;
      auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                      std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
        const int id = static_cast<int>(nodes.size());
        nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                     std::move(tArgs), std::move(bArgs)});
        return RowValue::node(id);
      };
      const ArgBinding d0 = lit(0);
      const ArgBinding d1 = lit(1);
      const ArgBinding minusOne = lit(-1);
      const ArgBinding asInt64 = lit(static_cast<LongType>(DataType::INT64));
      const RowValue indices64 = emit("cast", {RowValue::input(1)}, {asInt64});
      const RowValue flat = emit("reshape", {indices64}, {minusOne});
      const RowValue zeros = emit("zeros_as", {flat});
      const RowValue ones = emit("ones_as", {flat});
      ArgBinding zerosDims;
      zerosDims.kind = ArgBinding::Kind::SHAPE;
      zerosDims.shapeValueNode = zeros.index;
      zerosDims.allDims = true;
      RowValue result = zeros;
      bool haveResult = false;
      for (int p : nonEmptyParts) {
        const RowValue partition = emit("set_scalar", {zeros}, {}, {ArgBinding::literal(static_cast<double>(p))});
        const RowValue member = emit("equals", {flat, partition});
        const RowValue memberCount = emit("cast", {member}, {asInt64});
        const RowValue running = emit("cumsum", {memberCount}, {d0, d0});
        const RowValue position = emit("subtract", {running, ones});
        const RowValue at = emit("Where", {member, position, zeros});
        const RowValue pickedRaw = emit("gather", {RowValue::input(p + 2), at}, {d0});
        const RowValue picked = emit("reshape", {pickedRaw}, {zerosDims, minusOne});
        const RowValue column = emit("reshape", {member}, {minusOne, d1});
        if (!haveResult) {
          result = emit("zeros_as", {picked});
          haveResult = true;
        }
        result = emit("Where", {column, picked, result});
      }
      nodes.push_back(RowGraphNode{"reshape", {result}, RowValue::output(0), {ArgBinding::dimsOfOutput(0)}, {}, {}});
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // dynamic_partition specialization for FP8 bit-exact moves (UINT8 bitcast), mixed output dtypes,
  // numPartitions > 4, or large index counts (> 16384, where per-partition scatter_add would exceed
  // kScatterIndexOwnerWork and splice large_scatter numParts times).
  if (row->name == "dynamic_partition" && s.inputs.size() == 2 && !s.iArgs.empty() && s.iArgs[0] >= 1 &&
      s.outputs.size() == static_cast<size_t>(s.iArgs[0])) {
    const LongType numParts = s.iArgs[0];
    const DataType dataType = s.inputs[0].type;
    const DataType idxType = s.inputs[1].type;
    const bool dataIsFp8 = (dataType == DataType::FLOAT8 || dataType == DataType::FLOAT8_E5M2);
    bool hasMixedOut = false;
    bool typesOk = dataType != DataType::UNKNOWN && !DataTypeUtils::isS(dataType) && DataTypeUtils::isZ(idxType);
    for (size_t p = 0; p < s.outputs.size() && typesOk; ++p) {
      if (s.outputs[p].type == DataType::UNKNOWN || DataTypeUtils::isS(s.outputs[p].type)) typesOk = false;
      if (s.outputs[p].type != dataType) hasMixedOut = true;
    }
    const auto& dataShape = s.inputs[0].shape;
    const auto& idxShape = s.inputs[1].shape;
    const LongType idxElems = s.inputs[1].elements();
    const bool useSingleSort = idxElems > 16384;
    if (typesOk && (dataIsFp8 || hasMixedOut || numParts > 4 || useSingleSort) && s.inputs[0].elements() > 0 &&
        idxElems > 0 && idxShape.size() <= dataShape.size()) {
      bool prefixOk = true;
      for (size_t dIdx = 0; dIdx < idxShape.size(); ++dIdx) {
        if (idxShape[dIdx] != dataShape[dIdx]) prefixOk = false;
      }
      if (prefixOk) {
        RowGraph graph;
        graph.opLabel = "dynamic_partition";
        graph.realInputs = 2;
        graph.realOutputs = static_cast<int>(numParts);
        graph.rank = -1;
        graph.anyRankInputs = {1};
        auto& nodes = graph.nodes;
        auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                        std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
          const int id = static_cast<int>(nodes.size());
          nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                       std::move(tArgs), std::move(bArgs)});
          return RowValue::node(id);
        };
        const ArgBinding d0 = lit(0);
        const ArgBinding minusOne = lit(-1);
        const ArgBinding asInt64 = lit(static_cast<LongType>(DataType::INT64));
        const ArgBinding asUint8 = lit(static_cast<LongType>(DataType::UINT8));
        const ArgBinding unchecked = ArgBinding::literalBoolArg(false);

        const RowValue flat = emit("reshape", {emit("cast", {RowValue::input(1)}, {asInt64})}, {minusOne});
        const RowValue zeros = emit("zeros_as", {flat});
        ArgBinding sliceCount;
        sliceCount.kind = ArgBinding::Kind::SHAPE;
        sliceCount.shapeValueNode = flat.index;
        sliceCount.allDims = true;
        const RowValue dataView = dataIsFp8 ? emit("bitcast", {RowValue::input(0)}, {asUint8}) : RowValue::input(0);
        const RowValue rows = emit("reshape", {dataView}, {sliceCount, minusOne});
        if (useSingleSort) {
          // O(N log N) single-top_k stable partition: clamp out-of-range ids to numParts, sort ascending
          // stably once via top_k(neg(clampedKey), N, sorted=true), then slice each partition p at its
          // prefix offset [runningOffset, runningOffset + partCount).
          const RowValue partBound = emit("set_scalar", {zeros}, {}, {ArgBinding::literal(static_cast<double>(numParts))});
          const RowValue ge0 = emit("greater_equal", {flat, zeros});
          const RowValue ltP = emit("less", {flat, partBound});
          const RowValue valid = emit("boolean_and", {ge0, ltP});
          const RowValue clampedKey = emit("Where", {valid, flat, partBound});
          const RowValue order = large_indexed::emitStableAscSortInt64(nodes, clampedKey, idxElems).second;
          LongType runningOffset = 0;
          for (int p = 0; p < static_cast<int>(numParts); ++p) {
            const LongType partCount =
                s.outputs[static_cast<size_t>(p)].shape.empty() ? 0 : s.outputs[static_cast<size_t>(p)].shape[0];
            const LongType beginPos = partCount > 0 ? runningOffset : 0;
            runningOffset += partCount;
            const RowValue picks =
                partCount == 1 ? large_indexed::emitSlice1d(nodes, order, beginPos, 1)
                               : emit("slice", {order}, {lit(beginPos), lit(partCount)});
            const RowValue picked = emit("gather", {rows, picks}, {d0}, {}, {unchecked});
            const DataType outType = s.outputs[static_cast<size_t>(p)].type;
            if (dataIsFp8 && outType == dataType) {
              const RowValue reshaped = emit("reshape", {picked}, {ArgBinding::dimsOfOutput(p)});
              nodes.push_back(RowGraphNode{"bitcast", {reshaped}, RowValue::output(p),
                                           {lit(static_cast<LongType>(outType))}, {}, {}});
            } else if (dataIsFp8) {
              const RowValue asFp8 = emit("bitcast", {picked}, {lit(static_cast<LongType>(dataType))});
              const RowValue castOut = emit("cast", {asFp8}, {ArgBinding::typeOfOutput(p)});
              nodes.push_back(
                  RowGraphNode{"reshape", {castOut}, RowValue::output(p), {ArgBinding::dimsOfOutput(p)}, {}, {}});
            } else if (outType != dataType) {
              const RowValue castOut = emit("cast", {picked}, {ArgBinding::typeOfOutput(p)});
              nodes.push_back(
                  RowGraphNode{"reshape", {castOut}, RowValue::output(p), {ArgBinding::dimsOfOutput(p)}, {}, {}});
            } else {
              nodes.push_back(
                  RowGraphNode{"reshape", {picked}, RowValue::output(p), {ArgBinding::dimsOfOutput(p)}, {}, {}});
            }
          }
        } else {
          const RowValue ones = emit("ones_as", {flat});
          const RowValue iota = emit("subtract", {emit("cumsum", {ones}, {d0, d0}), ones});
          const RowValue count = emit("size_at", {flat}, {d0});
          const RowValue fromEnd = emit("add", {emit("subtract", {zeros, emit("add", {iota, ones})}), count});
          for (int p = 0; p < static_cast<int>(numParts); ++p) {
            const RowValue partition = emit("set_scalar", {zeros}, {}, {ArgBinding::literal(static_cast<double>(p))});
            const RowValue member = emit("equals", {flat, partition});
            const RowValue running = emit("cumsum", {emit("cast", {member}, {asInt64})}, {d0, d0});
            const RowValue inside = emit("subtract", {running, ones});
            const RowValue outside = emit("add", {fromEnd, running});
            const RowValue at = emit("Where", {member, inside, outside});
            const RowValue order =
                emit("scatter_add", {emit("zeros_as", {flat}), at, iota}, {}, {}, {unchecked, unchecked});
            ArgBinding members;
            members.kind = ArgBinding::Kind::SHAPE;
            members.shapeValueOutput = p;
            members.loAxis = 0;
            members.hiAxis = 1;
            const RowValue picks = emit("slice", {order}, {d0, members});
            const RowValue picked = emit("gather", {rows, picks}, {d0}, {}, {unchecked});
            const DataType outType = s.outputs[static_cast<size_t>(p)].type;
            if (dataIsFp8 && outType == dataType) {
              const RowValue reshaped = emit("reshape", {picked}, {ArgBinding::dimsOfOutput(p)});
              nodes.push_back(RowGraphNode{"bitcast", {reshaped}, RowValue::output(p),
                                           {lit(static_cast<LongType>(outType))}, {}, {}});
            } else if (dataIsFp8) {
              const RowValue asFp8 = emit("bitcast", {picked}, {lit(static_cast<LongType>(dataType))});
              const RowValue castOut = emit("cast", {asFp8}, {ArgBinding::typeOfOutput(p)});
              nodes.push_back(
                  RowGraphNode{"reshape", {castOut}, RowValue::output(p), {ArgBinding::dimsOfOutput(p)}, {}, {}});
            } else if (outType != dataType) {
              const RowValue castOut = emit("cast", {picked}, {ArgBinding::typeOfOutput(p)});
              nodes.push_back(
                  RowGraphNode{"reshape", {castOut}, RowValue::output(p), {ArgBinding::dimsOfOutput(p)}, {}, {}});
            } else {
              nodes.push_back(
                  RowGraphNode{"reshape", {picked}, RowValue::output(p), {ArgBinding::dimsOfOutput(p)}, {}, {}});
            }
          }
        }
        describeRowGraph(d, row, graph);
        return true;
      }
    }
  }

  // barnes_symmetrized above kMaxTransposeRankMatrix (1 << 20): O(E log^2 E) GPU RowGraph over
  // top_k stable sort + O(log N) binary search, avoiding N*N pair tables and [2E, N] dense rank masks.
  if (row->name == "barnes_symmetrized" && s.inputs.size() == 3 && s.outputs.size() == 3 &&
      s.inputs[0].shape.size() == 1 && s.inputs[1].shape.size() == 1 && s.inputs[2].shape.size() == 1 &&
      s.inputs[0].type == DataType::INT32 && s.inputs[1].type == DataType::INT32 &&
      s.outputs[0].type == DataType::INT32 && s.outputs[1].type == DataType::INT32) {
    const LongType n = s.inputs[0].shape[0] - 1;
    const LongType edges = s.inputs[1].shape[0];
    const DataType valT = s.inputs[2].type;
    const bool numericVal = (DataTypeUtils::isR(valT) && valT != DataType::FLOAT8 && valT != DataType::FLOAT8_E5M2) ||
                            (DataTypeUtils::isIntegerType(valT) && valT != DataType::BOOL);
    const LongType len = s.outputs[2].elements();
    constexpr LongType kDenseBound = LongType{1} << 20;
    if (n > 0 && edges > 0 && s.inputs[2].shape[0] == edges && numericVal && s.outputs[2].type == valT &&
        (s.iArgs.empty() || s.iArgs[0] == n) && s.outputs[0].elements() == n + 1 &&
        s.outputs[1].elements() == len && len > 0 && len <= 2 * edges &&
        (n > kDenseBound / n || n > kDenseBound / (2 * edges))) {
      RowGraph graph;
      graph.opLabel = "barnes_symmetrized_large";
      graph.realInputs = 3;
      graph.realOutputs = 3;
      graph.rank = 1;
      graph.inputRanks = {1, 1, 1};
      auto& nodes = graph.nodes;
      using namespace large_indexed;
      const ArgBinding asI64 = litI(static_cast<LongType>(DataType::INT64));
      const ArgBinding asI32 = litI(static_cast<LongType>(DataType::INT32));

      const RowValue rowP64 = emitNode(nodes, "cast", {RowValue::input(0)}, {asI64});
      const RowValue colIdx = emitNode(nodes, "cast", {RowValue::input(1)}, {asI64});
      const RowValue zerosE = emitNode(nodes, "zeros_as", {colIdx});
      const RowValue zero1 = emitSlice1d(nodes, zerosE, 0, 1);
      const RowValue one1 = emitNode(nodes, "set_scalar", {zero1}, {}, {litD(1.0)});
      const RowValue rows1 = emitNode(nodes, "set_scalar", {zero1}, {}, {litD(static_cast<double>(n))});
      const RowValue negOne1 = emitNode(nodes, "set_scalar", {zero1}, {}, {litD(-1.0)});
      const RowValue edgeIota = emitIota1d(nodes, one1, edges);

      // row(i) = upper_bound(rowP, i) - 1 (rowP is sorted non-decreasing of length N + 1).
      const RowValue rowIds =
          emitNode(nodes, "subtract", {emitBinarySearchLoop(nodes, rowP64, edgeIota, n + 1, /*upperBound=*/true), one1});

      // Reverse edge lookup: sort pair = row * N + col stably, binary-search reversed = col * N + row.
      const RowValue pair = emitNode(nodes, "add", {emitNode(nodes, "multiply", {rowIds, rows1}), colIdx});
      const RowValue reversed = emitNode(nodes, "add", {emitNode(nodes, "multiply", {colIdx, rows1}), rowIds});
      RowValue sortedPair = pair;
      RowValue pairOrder = edgeIota;
      if (edges > 1) {
        const auto sp = emitStableAscSortInt64(nodes, pair, edges);
        sortedPair = sp.first;
        pairOrder = sp.second;
      }
      const RowValue ubRev = emitBinarySearchLoop(nodes, sortedPair, reversed, edges, /*upperBound=*/true);
      const RowValue posRev = emitNode(nodes, "maximum", {emitNode(nodes, "subtract", {ubRev, one1}), zero1});
      const RowValue foundPair = emitNode(nodes, "gather", {sortedPair, posRev}, {litI(0)}, {}, {litB(false)});
      const RowValue present = emitNode(
          nodes, "boolean_and",
          {emitNode(nodes, "greater", {ubRev, zero1}), emitNode(nodes, "equals", {foundPair, reversed})});
      const RowValue absent = emitNode(nodes, "boolean_not", {present});
      const RowValue mLast = emitNode(
          nodes, "Where",
          {present, emitNode(nodes, "gather", {pairOrder, posRev}, {litI(0)}, {}, {litB(false)}), negOne1});

      const RowValue partner = emitNode(
          nodes, "gather", {RowValue::input(2), emitNode(nodes, "Where", {present, mLast, zerosE})},
          {litI(0)}, {}, {litB(false)});
      const RowValue summed = emitNode(
          nodes, "Where", {present, emitNode(nodes, "add", {RowValue::input(2), partner}), RowValue::input(2)});
      const RowValue two = emitNode(nodes, "set_scalar", {emitNode(nodes, "zeros_as", {summed})}, {}, {litD(2.0)});
      const RowValue value = emitNode(nodes, "divide", {summed, two});
      const RowValue emits = emitNode(nodes, "boolean_or", {absent, emitNode(nodes, "less_equal", {rowIds, colIdx})});
      const RowValue mirrored = emitNode(nodes, "boolean_and", {emits, emitNode(nodes, "not_equals", {rowIds, colIdx})});

      auto interleaved = [&](RowValue own, RowValue mirror) {
        const RowValue ownCol = emitNode(nodes, "reshape", {own}, {litI(edges), litI(1)});
        const RowValue mirrorCol = emitNode(nodes, "reshape", {mirror}, {litI(edges), litI(1)});
        return emitNode(nodes, "reshape", {emitNode(nodes, "concat", {ownCol, mirrorCol}, {litI(1)})},
                        {litI(2 * edges)});
      };
      const RowValue entryRow = interleaved(rowIds, colIdx);
      const RowValue entryCol = interleaved(colIdx, rowIds);
      const RowValue entryStored =
          interleaved(emitNode(nodes, "cast", {emits}, {asI64}), emitNode(nodes, "cast", {mirrored}, {asI64}));
      const RowValue entryValue = interleaved(value, value);

      // Row counts: outgoing edges per row + absent incoming edges per column.
      const RowValue nRange = emitIota1d(nodes, one1, n + 1);
      const RowValue perRow =
          emitNode(nodes, "subtract", {emitSlice1d(nodes, rowP64, 1, n), emitSlice1d(nodes, rowP64, 0, n)});
      const RowValue absentCol = emitNode(nodes, "Where", {absent, colIdx, rows1});
      RowValue sortedAbsCol = absentCol;
      if (edges > 1) sortedAbsCol = emitStableAscSortInt64(nodes, absentCol, edges).first;
      const RowValue absBounds = emitBinarySearchLoop(nodes, sortedAbsCol, nRange, edges, /*upperBound=*/false);
      const RowValue mirroredIn =
          emitNode(nodes, "subtract", {emitSlice1d(nodes, absBounds, 1, n), emitSlice1d(nodes, absBounds, 0, n)});
      const RowValue counts = emitNode(nodes, "add", {perRow, mirroredIn});
      const RowValue offsets =
          emitNode(nodes, "cumsum", {emitNode(nodes, "concat", {counts, zero1}, {litI(0)})}, {litI(1), litI(0)});

      // Stably sort the 2E candidates by (stored ? row : N); top_k breaks ties by original candidate ordinal,
      // producing exact sequential store order for every row.
      const RowValue candKey =
          emitNode(nodes, "Where", {emitNode(nodes, "greater", {entryStored, zero1}), entryRow, rows1});
      const RowValue sortedCandOrd = emitStableAscSortInt64(nodes, candKey, 2 * edges).second;
      const RowValue picks = emitSlice1d(nodes, sortedCandOrd, 0, len);

      const RowValue rowsOut = emitNode(nodes, "cast", {offsets}, {asI32});
      nodes.push_back(RowGraphNode{"reshape", {rowsOut}, RowValue::output(0), {ArgBinding::dimsOfOutput(0)}, {}, {}});
      const RowValue colsOut =
          emitNode(nodes, "cast", {emitNode(nodes, "gather", {entryCol, picks}, {litI(0)}, {}, {litB(false)})}, {asI32});
      nodes.push_back(RowGraphNode{"reshape", {colsOut}, RowValue::output(1), {ArgBinding::dimsOfOutput(1)}, {}, {}});
      const RowValue valsOut = emitNode(nodes, "gather", {entryValue, picks}, {litI(0)}, {}, {litB(false)});
      nodes.push_back(RowGraphNode{"reshape", {valsOut}, RowValue::output(2), {ArgBinding::dimsOfOutput(2)}, {}, {}});
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // dropout_bp: when keepProb >= 1.0 (or inverted && p <= 0.0), native returns gradOut directly
  // without multiplying by mask (dropout.cpp:155-176).
  if (row->name == "dropout_bp" && s.inputs.size() == 3 && s.outputs.size() == 1 && !s.tArgs.empty()) {
    const double p = s.tArgs[0];
    const bool inverted = !s.bArgs.empty() && s.bArgs[0] != 0;
    if (inverted ? (p <= 0.0) : (p >= 1.0)) {
      RowGraph graph;
      graph.opLabel = "dropout_bp";
      graph.realInputs = 3;
      graph.realOutputs = 1;
      graph.rank = -1;
      graph.anyRankInputs = {1, 2};
      graph.nodes.push_back(
          RowGraphNode{"cast", {RowValue::input(2)}, RowValue::output(0), {ArgBinding::typeOfOutput(0)}, {}, {}});
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // fused_layer_norm / fused_rms_norm_swiglu into a caller-provided output of another non-FP8 float dtype:
  // compute in the input's float dtype and cast once to the output's dtype.
  if ((row->name == "fused_layer_norm" || row->name == "fused_rms_norm_swiglu") && !s.inputs.empty() &&
      s.outputs.size() == 1) {
    const DataType inType = s.inputs[0].type;
    const DataType outType = s.outputs[0].type;
    auto isPlainFloat = [](DataType dt) {
      return DataTypeUtils::isR(dt) && dt != DataType::FLOAT8 && dt != DataType::FLOAT8_E5M2;
    };
    if (inType != outType && isPlainFloat(inType) && isPlainFloat(outType)) {
      RowGraph graph;
      graph.opLabel = row->name.c_str();
      graph.realInputs = static_cast<int>(s.inputs.size());
      graph.realOutputs = 1;
      graph.rank = -1;
      for (int idx = 1; idx < graph.realInputs; ++idx) graph.anyRankInputs.push_back(idx);
      std::vector<RowValue> ins;
      ins.reserve(s.inputs.size());
      for (int idx = 0; idx < graph.realInputs; ++idx) ins.push_back(RowValue::input(idx));
      std::vector<ArgBinding> iArgs;
      for (LongType v : s.iArgs) iArgs.push_back(lit(v));
      std::vector<ArgBinding> tArgs;
      for (double v : s.tArgs) tArgs.push_back(ArgBinding::literal(v));
      std::vector<ArgBinding> bArgs;
      for (uint8_t v : s.bArgs) bArgs.push_back(ArgBinding::literalBoolArg(v != 0));
      graph.nodes.push_back(
          RowGraphNode{row->name, std::move(ins), RowValue::node(0), std::move(iArgs), std::move(tArgs), std::move(bArgs)});
      graph.nodes.push_back(
          RowGraphNode{"cast", {RowValue::node(0)}, RowValue::output(0), {ArgBinding::typeOfOutput(0)}, {}, {}});
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  auto isPlainFloat = [](DataType dt) {
    return DataTypeUtils::isR(dt) && dt != DataType::FLOAT8 && dt != DataType::FLOAT8_E5M2;
  };

  // clip_by_global_norm variadic N-input form (N >= 2 inputs -> N + 1 outputs).
  if (row->name == "clip_by_global_norm" && s.inputs.size() >= 2 && s.outputs.size() == s.inputs.size() + 1 &&
      !s.tArgs.empty()) {
    const int n = static_cast<int>(s.inputs.size());
    bool valid = true;
    for (int i = 0; i < n && valid; ++i) {
      if (DataTypeUtils::isS(s.inputs[static_cast<size_t>(i)].type) ||
          !isPlainFloat(s.outputs[static_cast<size_t>(i)].type) ||
          s.inputs[static_cast<size_t>(i)].elements() == 0)
        valid = false;
    }
    if (valid && isPlainFloat(s.outputs[static_cast<size_t>(n)].type)) {
      RowGraph graph;
      graph.opLabel = "clip_by_global_norm";
      graph.realInputs = n;
      graph.realOutputs = n + 1;
      graph.rank = -1;
      for (int i = 1; i < n; ++i) graph.anyRankInputs.push_back(i);
      auto& nodes = graph.nodes;
      auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                      std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
        const int id = static_cast<int>(nodes.size());
        nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                     std::move(tArgs), std::move(bArgs)});
        return RowValue::node(id);
      };
      const ArgBinding doubleType = lit(static_cast<LongType>(DataType::DOUBLE));
      const ArgBinding keepFalse = ArgBinding::literalBoolArg(false);
      std::vector<RowValue> zs(static_cast<size_t>(n));
      RowValue sumSq = RowValue::node(0);
      for (int i = 0; i < n; ++i) {
        const ArgBinding outT = ArgBinding::typeOfOutput(i);
        zs[static_cast<size_t>(i)] = emit("cast", {RowValue::input(i)}, {outT});
        const RowValue norm = emit("reduce_norm2", {zs[static_cast<size_t>(i)]}, {}, {}, {keepFalse});
        const RowValue normD = emit("cast", {norm}, {doubleType});
        const RowValue sq = emit("multiply", {normD, normD});
        sumSq = (i == 0) ? sq : emit("add", {sumSq, sq});
      }
      const RowValue globalNorm = emit("sqrt", {sumSq});
      nodes.push_back(RowGraphNode{"cast", {globalNorm}, RowValue::output(n), {ArgBinding::typeOfOutput(n)}, {}, {}});
      const RowValue zero = emit("zeros_as", {globalNorm});
      const RowValue clip = emit("set_scalar", {zero}, {}, {ArgBinding::parentTArg(0, 0.0)});
      const RowValue factorD = emit("divide", {clip, globalNorm});
      const RowValue kept = emit("less_equal", {globalNorm, clip});
      for (int i = 0; i < n; ++i) {
        const RowValue factor = emit("cast", {factorD}, {ArgBinding::typeOfOutput(i)});
        const RowValue scaled = emit("multiply", {zs[static_cast<size_t>(i)], factor});
        nodes.push_back(
            RowGraphNode{"Where", {kept, zs[static_cast<size_t>(i)], scaled}, RowValue::output(i), {}, {}, {}});
      }
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // normalize_moments with non-floating / mixed inputs (ADR-0131 value-input cast before 2-output MAP call).
  if (row->name == "normalize_moments" && s.inputs.size() == 3 && s.outputs.size() == 2 &&
      isPlainFloat(s.outputs[0].type)) {
    const DataType targetType = s.outputs[0].type;
    bool needsCast = false;
    for (const SlotOperand& in : s.inputs) {
      if (in.type != targetType) needsCast = true;
    }
    if (needsCast) {
      RowGraph graph;
      graph.opLabel = "normalize_moments";
      graph.realInputs = 3;
      graph.realOutputs = 2;
      graph.rank = -1;
      graph.anyRankInputs = {1, 2};
      auto& nodes = graph.nodes;
      std::vector<RowValue> ins;
      ins.reserve(3);
      for (int i = 0; i < 3; ++i) {
        if (s.inputs[static_cast<size_t>(i)].type != targetType) {
          const int id = static_cast<int>(nodes.size());
          nodes.push_back(RowGraphNode{"cast", {RowValue::input(i)}, RowValue::node(id),
                                       {lit(static_cast<LongType>(targetType))}, {}, {}});
          ins.push_back(RowValue::node(id));
        } else {
          ins.push_back(RowValue::input(i));
        }
      }
      std::vector<ArgBinding> tArgs;
      for (double v : s.tArgs) tArgs.push_back(ArgBinding::literal(v));
      RowGraphNode call;
      call.rowName = "normalize_moments";
      call.operands = std::move(ins);
      call.result = RowValue::output(0);
      call.moreResults.push_back(RowValue::output(1));
      call.tArgs = std::move(tArgs);
      nodes.push_back(std::move(call));
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // Adapter backward ops (lora_matmul_bp, lokr_matmul_bp, loha_matmul_bp, dora_matmul_bp) with mixed/non-floating
  // operands (widened_gradient_operands.h + ValueInputStage in the operands' joined floating type). Inline/flatten
  // row->composite directly between input casts and output casts (describeRowGraph does not nest composite row-calls).
  if ((row->name == "lora_matmul_bp" || row->name == "lokr_matmul_bp" || row->name == "loha_matmul_bp" ||
       row->name == "dora_matmul_bp") &&
      row->composite != nullptr && !s.inputs.empty() && !s.outputs.empty() && s.dArgs.empty() && s.sArgs.empty()) {
    bool uniformPlainFloat = isPlainFloat(s.outputs[0].type);
    const DataType firstOut = s.outputs[0].type;
    for (const SlotOperand& in : s.inputs) uniformPlainFloat = uniformPlainFloat && in.type == firstOut;
    for (const SlotOperand& out : s.outputs) uniformPlainFloat = uniformPlainFloat && out.type == firstOut;
    if (!uniformPlainFloat) {
      bool hasDouble = false, hasFloat = false, hasHalf = false, hasBf16 = false, hasFp8 = false;
      auto scan = [&](DataType dt) {
        if (dt == DataType::DOUBLE) hasDouble = true;
        else if (dt == DataType::FLOAT32) hasFloat = true;
        else if (dt == DataType::HALF) hasHalf = true;
        else if (dt == DataType::BFLOAT16) hasBf16 = true;
        else if (dt == DataType::FLOAT8 || dt == DataType::FLOAT8_E5M2) hasFp8 = true;
      };
      for (const SlotOperand& in : s.inputs) scan(in.type);
      for (const SlotOperand& out : s.outputs) scan(out.type);
      const DataType joinType = hasDouble                                      ? DataType::DOUBLE
                                : (hasFloat || hasFp8 || (hasHalf && hasBf16)) ? DataType::FLOAT32
                                : hasBf16                                      ? DataType::BFLOAT16
                                : hasHalf                                      ? DataType::HALF
                                                                               : DataType::FLOAT32;
      const RowGraph& baseGraph = *row->composite;
      std::vector<int> castNode(s.inputs.size(), -1);
      int casts = 0;
      for (size_t i = 0; i < s.inputs.size(); ++i) {
        if (s.inputs[i].type != joinType) castNode[i] = casts++;
      }
      auto convertedInput = [&](const RowValue& v) -> int {
        if (v.kind != RowValue::Kind::INPUT) return -1;
        const int idx = v.resolveInputIndex(s);
        return (idx >= 0 && static_cast<size_t>(idx) < castNode.size() && castNode[static_cast<size_t>(idx)] >= 0)
                   ? idx
                   : -1;
      };
      std::vector<RowValue> source(s.inputs.size());
      for (size_t i = 0; i < s.inputs.size(); ++i) source[i] = RowValue::input(static_cast<int>(i));
      for (const RowGraphNode& node : baseGraph.nodes) {
        for (const RowValue& operand : node.operands) {
          const int idx = convertedInput(operand);
          if (idx < 0) continue;
          RowValue& read = source[static_cast<size_t>(idx)];
          read.liftRank = read.liftRank || operand.liftRank;
          read.foldLeadingRank = read.foldLeadingRank || operand.foldLeadingRank;
        }
      }
      RowGraph graph = baseGraph;
      graph.nodes.clear();
      graph.nodes.reserve(baseGraph.nodes.size() + static_cast<size_t>(casts) + s.outputs.size());
      for (size_t i = 0; i < s.inputs.size(); ++i) {
        if (castNode[i] < 0) continue;
        RowGraphNode cast;
        cast.rowName = "cast";
        cast.operands = {source[i]};
        cast.result = RowValue::node(castNode[i]);
        cast.iArgs = {lit(static_cast<LongType>(joinType))};
        graph.nodes.push_back(std::move(cast));
      }
      auto moved = [&](RowValue v) {
        if (v.kind == RowValue::Kind::NODE) {
          v.index += casts;
          if (v.guardArgIndex >= 0) v.guardAltIndex += casts;
          return v;
        }
        const int idx = convertedInput(v);
        return idx < 0 ? v : RowValue::node(castNode[static_cast<size_t>(idx)]);
      };
      const std::function<void(ArgBinding&)> shiftBinding = [&](ArgBinding& binding) {
        if (binding.kind == ArgBinding::Kind::SHAPE && binding.shapeValueNode >= 0) binding.shapeValueNode += casts;
        for (ArgBinding& term : binding.arithTerms) shiftBinding(term);
      };
      struct PendingOutCast {
        RowValue src;
        int outIdx;
        DataType dstType;
      };
      std::vector<PendingOutCast> pendingOutputCasts;
      for (const RowGraphNode& node : baseGraph.nodes) {
        RowGraphNode copy = node;
        const int nodeIdx = static_cast<int>(graph.nodes.size());
        for (RowValue& operand : copy.operands) operand = moved(operand);
        if (copy.result.kind == RowValue::Kind::NODE) {
          copy.result.index += casts;
        } else if (copy.result.kind == RowValue::Kind::OUTPUT && copy.result.index >= 0 &&
                   static_cast<size_t>(copy.result.index) < s.outputs.size() &&
                   s.outputs[static_cast<size_t>(copy.result.index)].type != joinType) {
          const int outIdx = copy.result.index;
          copy.result = RowValue::node(nodeIdx);
          pendingOutputCasts.push_back({RowValue::node(nodeIdx), outIdx, s.outputs[static_cast<size_t>(outIdx)].type});
        }
        for (size_t m = 0; m < copy.moreResults.size(); ++m) {
          RowValue& extra = copy.moreResults[m];
          if (extra.kind == RowValue::Kind::NODE) {
            extra.index += casts;
          } else if (extra.kind == RowValue::Kind::OUTPUT && extra.index >= 0 &&
                     static_cast<size_t>(extra.index) < s.outputs.size() &&
                     s.outputs[static_cast<size_t>(extra.index)].type != joinType) {
            const int outIdx = extra.index;
            extra = RowValue::nodeResult(nodeIdx, static_cast<int>(m) + 1);
            pendingOutputCasts.push_back(
                {RowValue::nodeResult(nodeIdx, static_cast<int>(m) + 1), outIdx,
                 s.outputs[static_cast<size_t>(outIdx)].type});
          }
        }
        for (ArgBinding& binding : copy.iArgs) shiftBinding(binding);
        for (ArgBinding& binding : copy.storeCoords) shiftBinding(binding);
        graph.nodes.push_back(std::move(copy));
      }
      for (const PendingOutCast& outCast : pendingOutputCasts) {
        RowGraphNode cast;
        cast.rowName = "cast";
        cast.operands = {outCast.src};
        cast.result = RowValue::output(outCast.outIdx);
        cast.iArgs = {lit(static_cast<LongType>(outCast.dstType))};
        graph.nodes.push_back(std::move(cast));
      }
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // Mixed-dtype / non-floating convolution and convolution-gradient calls (WidenedGradientOperands + ADR-0131).
  // Compute in the promotion join of all value inputs and outputs, then round each output once to its target type.
  // Exclude quantized forward deconv2d ((UINT8|INT8) x INT8 -> float) so describeQuantizedConvolution enforces the
  // int32 accumulation term bound and FLOAT32 output/bias contract.
  // Also exclude direct mixed FLOAT32/HALF forward deconv2d (whose output equals matmulOutputType(x, w)):
  // deconvolutionScheduleOf (ConvolutionSchedule.cpp) and VulkanDynamicConvToSpirv already handle mixed
  // FLOAT32/HALF x/w/bias directly in a single scratch-free CONVOLUTION stage with SHAPE_TABLE and tiled
  // shared memory (avoiding a 2-kernel cast-to-scratch + un-tiled fallback).
  const bool quantizedForwardDeconv2d =
      row->name == "deconv2d" && s.inputs.size() >= 2 &&
      isQuantizedConvolutionPair(s.inputs[0].type, s.inputs[1].type);
  const bool directFloatForwardDeconv2d =
      row->name == "deconv2d" && s.inputs.size() >= 2 && s.inputs.size() <= 3 && s.outputs.size() == 1 &&
      (s.inputs[0].type == DataType::FLOAT32 || s.inputs[0].type == DataType::HALF) &&
      (s.inputs[1].type == DataType::FLOAT32 || s.inputs[1].type == DataType::HALF) &&
      (s.inputs.size() < 3 || s.inputs[2].type == DataType::FLOAT32 || s.inputs[2].type == DataType::HALF) &&
      (s.outputs[0].type == DataType::FLOAT32 || s.outputs[0].type == DataType::HALF) &&
      s.outputs[0].type ==
          ((s.inputs[0].type == DataType::FLOAT32 || s.inputs[1].type == DataType::FLOAT32)
               ? DataType::FLOAT32
               : DataType::HALF);
  if ((row->name == "conv1d_bp" || row->name == "conv2d_bp" || row->name == "conv2d_input_bp" ||
       row->name == "conv3dnew_bp" || row->name == "depthwise_conv2d_bp" ||
       (row->name == "deconv2d" && !quantizedForwardDeconv2d && !directFloatForwardDeconv2d) ||
       row->name == "deconv2d_bp" || row->name == "deconv2d_tf" || row->name == "deconv3d_bp" ||
       row->name == "deconv3d_tf") &&
      !s.inputs.empty() && !s.outputs.empty() && s.dArgs.empty() && s.sArgs.empty()) {
    const bool hasShapeInput0 =
        (row->name == "conv2d_input_bp" || row->name == "deconv2d_tf" || row->name == "deconv3d_tf");
    bool allOutPlainFloat = true;
    for (const SlotOperand& out : s.outputs) allOutPlainFloat = allOutPlainFloat && isPlainFloat(out.type);
    bool hasDouble = false, hasFloat = false, hasHalf = false, hasBf16 = false, hasFp8 = false, hasString = false;
    auto scanConv = [&](DataType dt) {
      if (dt == DataType::DOUBLE) hasDouble = true;
      else if (dt == DataType::FLOAT32) hasFloat = true;
      else if (dt == DataType::HALF) hasHalf = true;
      else if (dt == DataType::BFLOAT16) hasBf16 = true;
      else if (dt == DataType::FLOAT8 || dt == DataType::FLOAT8_E5M2) hasFp8 = true;
      else if (DataTypeUtils::isS(dt)) hasString = true;
    };
    for (size_t i = hasShapeInput0 ? 1u : 0u; i < s.inputs.size(); ++i) scanConv(s.inputs[i].type);
    for (const SlotOperand& out : s.outputs) scanConv(out.type);
    const DataType joinType = hasDouble                                      ? DataType::DOUBLE
                              : (hasFloat || hasFp8 || (hasHalf && hasBf16)) ? DataType::FLOAT32
                              : hasBf16                                      ? DataType::BFLOAT16
                              : hasHalf                                      ? DataType::HALF
                                                                             : DataType::FLOAT32;
    bool needsCast = false;
    for (size_t i = hasShapeInput0 ? 1u : 0u; i < s.inputs.size(); ++i) {
      if (s.inputs[i].type != joinType) needsCast = true;
    }
    for (const SlotOperand& out : s.outputs) {
      if (out.type != joinType) needsCast = true;
    }
    if (allOutPlainFloat && needsCast && !hasString) {
      RowGraph graph;
      graph.opLabel = row->name.c_str();
      graph.realInputs = static_cast<int>(s.inputs.size());
      graph.realOutputs = static_cast<int>(s.outputs.size());
      graph.rank = -1;
      for (int idx = 1; idx < graph.realInputs; ++idx) graph.anyRankInputs.push_back(idx);
      auto& nodes = graph.nodes;
      std::vector<RowValue> ins;
      ins.reserve(s.inputs.size());
      for (size_t i = 0; i < s.inputs.size(); ++i) {
        if ((!hasShapeInput0 || i > 0) && s.inputs[i].type != joinType) {
          const int id = static_cast<int>(nodes.size());
          nodes.push_back(RowGraphNode{"cast", {RowValue::input(static_cast<int>(i))}, RowValue::node(id),
                                       {lit(static_cast<LongType>(joinType))}, {}, {}});
          ins.push_back(RowValue::node(id));
        } else {
          ins.push_back(RowValue::input(static_cast<int>(i)));
        }
      }
      const int callId = static_cast<int>(nodes.size());
      struct OutCast {
        RowValue src;
        int outIdx;
        DataType dstType;
      };
      std::vector<OutCast> outCasts;
      RowGraphNode call;
      call.rowName = row->name;
      call.operands = std::move(ins);
      if (s.outputs[0].type != joinType) {
        call.result = RowValue::node(callId);
        outCasts.push_back({RowValue::node(callId), 0, s.outputs[0].type});
      } else {
        call.result = RowValue::output(0);
      }
      for (size_t o = 1; o < s.outputs.size(); ++o) {
        if (s.outputs[o].type != joinType) {
          call.moreResults.push_back(RowValue::nodeResult(callId, static_cast<int>(o)));
          outCasts.push_back({RowValue::nodeResult(callId, static_cast<int>(o)), static_cast<int>(o),
                              s.outputs[o].type});
        } else {
          call.moreResults.push_back(RowValue::output(static_cast<int>(o)));
        }
      }
      for (LongType v : s.iArgs) call.iArgs.push_back(lit(v));
      for (double v : s.tArgs) call.tArgs.push_back(ArgBinding::literal(v));
      for (uint8_t v : s.bArgs) call.bArgs.push_back(ArgBinding::literalBoolArg(v != 0));
      nodes.push_back(std::move(call));
      for (const OutCast& oc : outCasts) {
        nodes.push_back(RowGraphNode{"cast", {oc.src}, RowValue::output(oc.outIdx),
                                     {lit(static_cast<LongType>(oc.dstType))}, {}, {}});
      }
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // cumsum / cumprod with floating input into an integer or bool output: native converts each input element to the
  // output type (truncating floats with NaN -> 0) before scanning in the output type. Running cast first avoids
  // SIMT WIDEN(float -> INTEGRAL) truthiness semantics (CountNonZero).
  if ((row->name == "cumsum" || row->name == "cumprod") && !s.inputs.empty() && s.outputs.size() == 1 &&
      DataTypeUtils::isR(s.inputs[0].type) &&
      (DataTypeUtils::isZ(s.outputs[0].type) || s.outputs[0].type == DataType::BOOL) &&
      s.dArgs.empty() && s.sArgs.empty()) {
    RowGraph graph;
    graph.opLabel = row->name.c_str();
    graph.realInputs = static_cast<int>(s.inputs.size());
    graph.realOutputs = 1;
    graph.rank = -1;
    for (int idx = 1; idx < graph.realInputs; ++idx) graph.anyRankInputs.push_back(idx);
    graph.nodes.push_back(RowGraphNode{"cast", {RowValue::input(0)}, RowValue::node(0),
                                       {lit(static_cast<LongType>(s.outputs[0].type))}, {}, {}});
    RowGraphNode call;
    call.rowName = row->name;
    call.operands.push_back(RowValue::node(0));
    for (size_t i = 1; i < s.inputs.size(); ++i) call.operands.push_back(RowValue::input(static_cast<int>(i)));
    call.result = RowValue::output(0);
    for (LongType v : s.iArgs) call.iArgs.push_back(lit(v));
    for (double v : s.tArgs) call.tArgs.push_back(ArgBinding::literal(v));
    for (uint8_t v : s.bArgs) call.bArgs.push_back(ArgBinding::literalBoolArg(v != 0));
    graph.nodes.push_back(std::move(call));
    describeRowGraph(d, row, graph);
    return true;
  }

  // draw_bounding_boxes with zero boxes / empty images (copy images) or empty color table (DefaultColorTable(C)).
  if (row->name == "draw_bounding_boxes" && s.inputs.size() == 3 && s.outputs.size() == 1) {
    const auto& img = s.inputs[0].shape;
    const auto& boxes = s.inputs[1].shape;
    const auto& colors = s.inputs[2].shape;
    const DataType imgT = s.inputs[0].type;
    const DataType boxT = s.inputs[1].type;
    const DataType colT = s.inputs[2].type;
    const bool validBasic = img.size() == 4 && boxes.size() == 3 && colors.size() == 2 &&
                            img[0] >= 0 && img[1] >= 0 && img[2] >= 0 && (img[3] == 1 || img[3] == 3 || img[3] == 4) &&
                            boxes[0] == img[0] && boxes[1] >= 0 && boxes[2] == 4 && colors[0] >= 0 &&
                            s.outputs[0].shape == img && s.outputs[0].type == imgT &&
                            DataTypeUtils::isR(imgT) && DataTypeUtils::isR(boxT) && DataTypeUtils::isR(colT) &&
                            imgT != DataType::FLOAT8 && imgT != DataType::FLOAT8_E5M2 &&
                            boxT != DataType::FLOAT8 && boxT != DataType::FLOAT8_E5M2 &&
                            colT != DataType::FLOAT8 && colT != DataType::FLOAT8_E5M2;
    if (validBasic && (boxes[1] == 0 || img[0] == 0 || img[1] == 0 || img[2] == 0)) {
      d.kind = RowProgramKind::CAST;
      d.castPairs = {RowDispatch::CastPair{0, CastProgram{CastStep::IDENTITY, imgT, imgT}}};
      bindTypes(d, imgT, imgT);
      return true;
    }
    if (validBasic && img[0] > 0 && img[1] > 0 && img[2] > 0 && boxes[1] > 0 && colors[0] == 0) {
      const LongType C = img[3];
      const bool kBoxesDouble = (boxT == DataType::DOUBLE);
      RowGraph graph;
      graph.opLabel = "draw_bounding_boxes";
      graph.realInputs = 3;
      graph.realOutputs = 1;
      graph.rank = 4;
      graph.inputRanks = {4, 3, 2};
      auto& nodes = graph.nodes;
      auto emit = [&](const char* op, std::vector<RowValue> ins, std::vector<ArgBinding> iArgs = {},
                      std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
        const int id = static_cast<int>(nodes.size());
        nodes.push_back(RowGraphNode{op, std::move(ins), RowValue::node(id), std::move(iArgs),
                                     std::move(tArgs), std::move(bArgs)});
        return RowValue::node(id);
      };
      const ArgBinding d0 = lit(0), d1 = lit(1), d2 = lit(2), d3 = lit(3);
      const ArgBinding i64Type = lit(static_cast<LongType>(DataType::INT64));
      const ArgBinding outTypeArg = lit(static_cast<LongType>(imgT));
      const ArgBinding boxAccType =
          lit(static_cast<LongType>(kBoxesDouble ? DataType::DOUBLE : DataType::FLOAT32));
      const ArgBinding B = ArgBinding::shapeOfInput(0, 0, 1);
      const ArgBinding H = ArgBinding::shapeOfInput(0, 1, 2);
      const ArgBinding W = ArgBinding::shapeOfInput(0, 2, 3);
      const ArgBinding N = ArgBinding::shapeOfInput(1, 1, 2);

      const RowValue hSize = emit("size_at", {RowValue::input(0)}, {d1});
      const RowValue wSize = emit("size_at", {RowValue::input(0)}, {d2});
      const RowValue nSize = emit("size_at", {RowValue::input(1)}, {d1});
      const RowValue zero64 = emit("subtract", {hSize, hSize});
      const RowValue one64 = emit("divide", {hSize, hSize});
      const RowValue negOne64 = emit("subtract", {zero64, one64});
      const RowValue hM1 = emit("cast", {emit("subtract", {hSize, one64})}, {boxAccType});
      const RowValue wM1 = emit("cast", {emit("subtract", {wSize, one64})}, {boxAccType});

      const RowValue boxesAcc = emit("cast", {RowValue::input(1)}, {boxAccType});
      const RowValue yMinF = emit("slice", {boxesAcc}, {d0, d0, d0, B, N, d1});
      const RowValue xMinF = emit("slice", {boxesAcc}, {d0, d0, d1, B, N, d1});
      const RowValue yMaxF = emit("slice", {boxesAcc}, {d0, d0, d2, B, N, d1});
      const RowValue xMaxF = emit("slice", {boxesAcc}, {d0, d0, d3, B, N, d1});

      const RowValue rowStart = emit("reshape", {emit("cast", {emit("multiply", {yMinF, hM1})}, {i64Type})}, {B, d1, d1, N});
      const RowValue colStart = emit("reshape", {emit("cast", {emit("multiply", {xMinF, wM1})}, {i64Type})}, {B, d1, d1, N});
      const RowValue rowEnd = emit("reshape", {emit("cast", {emit("multiply", {yMaxF, hM1})}, {i64Type})}, {B, d1, d1, N});
      const RowValue colEnd = emit("reshape", {emit("cast", {emit("multiply", {xMaxF, wM1})}, {i64Type})}, {B, d1, d1, N});

      const RowValue v12 = emit("boolean_and", {emit("less_equal", {rowStart, rowEnd}),
                                                emit("less_equal", {colStart, colEnd})});
      const RowValue v34 = emit("boolean_and", {emit("less", {rowStart, hSize}),
                                                emit("greater_equal", {rowEnd, zero64})});
      const RowValue v56 = emit("boolean_and", {emit("less", {colStart, wSize}),
                                                emit("greater_equal", {colEnd, zero64})});
      const RowValue valid = emit("boolean_and", {emit("boolean_and", {v12, v34}), v56});

      const RowValue hGrid = emit("reshape", {emit("range", {zero64, hSize, one64})}, {d1, H, d1, d1});
      const RowValue wGrid = emit("reshape", {emit("range", {zero64, wSize, one64})}, {d1, d1, W, d1});
      const RowValue inRowBand = emit("boolean_and", {emit("greater_equal", {hGrid, rowStart}),
                                                      emit("less_equal", {hGrid, rowEnd})});
      const RowValue inColBand = emit("boolean_and", {emit("greater_equal", {wGrid, colStart}),
                                                      emit("less_equal", {wGrid, colEnd})});
      const RowValue onRowEdge = emit("boolean_or", {emit("equals", {hGrid, rowStart}),
                                                     emit("equals", {hGrid, rowEnd})});
      const RowValue onColEdge = emit("boolean_or", {emit("equals", {wGrid, colStart}),
                                                     emit("equals", {wGrid, colEnd})});
      const RowValue hit = emit("boolean_and", {valid, emit("boolean_or", {emit("boolean_and", {onRowEdge, inColBand}),
                                                                           emit("boolean_and", {onColEdge, inRowBand})})});

      const RowValue boxIdx = emit("reshape", {emit("range", {zero64, nSize, one64})}, {d1, d1, d1, N});
      const RowValue hitIdx = emit("Where", {hit, boxIdx, negOne64});
      const RowValue winner = emit("reduce_max", {hitIdx}, {d3}, {}, {ArgBinding::literalBoolArg(false)});
      const RowValue hasHit = emit("greater_equal", {winner, zero64});
      const RowValue hasHit4 = emit("reshape", {hasHit}, {B, H, W, d1});
      RowValue picked = RowValue::node(0);
      if (C == 1) {
        picked = emit("ones_as", {RowValue::input(0)});
      } else {
        // DefaultColorTable(C) from helpers/cpu/image_draw_bounding_boxes.cpp:105-124.
        static constexpr double kDefaultColors[10][4] = {
            {1.0, 1.0, 0.0, 1.0}, {0.0, 0.0, 1.0, 1.0}, {1.0, 0.0, 0.0, 1.0}, {0.0, 1.0, 0.0, 1.0},
            {0.5, 0.0, 0.5, 1.0}, {0.5, 0.5, 0.0, 1.0}, {0.5, 0.0, 0.0, 1.0}, {0.0, 0.0, 0.5, 1.0},
            {0.0, 1.0, 1.0, 1.0}, {1.0, 0.0, 1.0, 1.0}};
        const RowValue safeWinner = emit("Where", {hasHit, winner, zero64});
        const RowValue ten64 = emit("add_scalar", {zero64}, {}, {ArgBinding::literal(10.0)});
        const RowValue colorIdx = emit("floormod", {safeWinner, ten64});
        const RowValue zeroMap = emit("zeros_as", {colorIdx});
        const RowValue zeroOut = emit("cast", {zeroMap}, {outTypeArg});
        const RowValue oneOut = emit("add_scalar", {zeroOut}, {}, {ArgBinding::literal(1.0)});
        const RowValue halfOut = emit("add_scalar", {zeroOut}, {}, {ArgBinding::literal(0.5)});
        std::vector<RowValue> eqRow(10, RowValue::node(0));
        for (int r = 0; r < 10; ++r) {
          const RowValue rScalar = emit("add_scalar", {zero64}, {}, {ArgBinding::literal(static_cast<double>(r))});
          eqRow[static_cast<size_t>(r)] = emit("equals", {colorIdx, rScalar});
        }
        std::vector<RowValue> chPlanes;
        chPlanes.reserve(static_cast<size_t>(C));
        for (LongType ch = 0; ch < C; ++ch) {
          RowValue plane = (ch == 3) ? oneOut : zeroOut;
          if (ch < 3) {
            for (int r = 0; r < 10; ++r) {
              const double v = kDefaultColors[r][static_cast<size_t>(ch)];
              if (v == 0.0) continue;
              const RowValue cVal = (v == 1.0) ? oneOut : halfOut;
              plane = emit("Where", {eqRow[static_cast<size_t>(r)], cVal, plane});
            }
          }
          chPlanes.push_back(emit("reshape", {plane}, {B, H, W, d1}));
        }
        picked = emit("concat", std::move(chPlanes), {d3});
      }
      nodes.push_back(RowGraphNode{"Where", {hasHit4, picked, RowValue::input(0)}, RowValue::output(0), {}, {}, {}});
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // fused_rms_norm_swiglu with zero hidden width (empty contraction -> zero-filled output).
  if (row->name == "fused_rms_norm_swiglu" && s.inputs.size() == 4 && s.outputs.size() == 1 &&
      s.inputs[0].shape.size() >= 2 && s.inputs[1].shape.size() == 1 && s.inputs[2].shape.size() == 2 &&
      s.inputs[3].shape.size() == 2 && s.inputs[0].shape.back() == 0 && s.inputs[1].shape[0] == 0 &&
      s.inputs[2].shape[0] == 0 && s.inputs[3].shape[0] == 0 && s.inputs[2].shape[1] == s.inputs[3].shape[1] &&
      DataTypeUtils::isR(s.outputs[0].type)) {
    d.kind = RowProgramKind::FILL;
    d.fill = FillContract{};
    d.fill.outputType = s.outputs[0].type;
    d.fill.hasDefinedValue = true;
    d.fill.fillValue = 0.0;
    bindTypes(d, s.outputs[0].type, s.outputs[0].type);
    return true;
  }

  // fused_rms_norm_swiglu_bp with empty rows, zero hidden width, or zero intermediate width -> zero-filled gradients.
  if (row->name == "fused_rms_norm_swiglu_bp" && s.inputs.size() == 5 && s.outputs.size() == 4) {
    const auto& x = s.inputs[0].shape;
    const auto& gamma = s.inputs[1].shape;
    const auto& wGate = s.inputs[2].shape;
    const auto& wUp = s.inputs[3].shape;
    const auto& gradOut = s.inputs[4].shape;
    bool validZero = x.size() >= 2 && gradOut.size() == x.size() && gamma.size() == 1 && wGate.size() == 2 &&
                     wUp.size() == 2 && gamma[0] == x.back() && wGate[0] == x.back() && wUp[0] == x.back() &&
                     wGate[1] == gradOut.back() && wUp[1] == gradOut.back() &&
                     s.outputs[0].shape == x && s.outputs[1].shape == gamma && s.outputs[2].shape == wGate &&
                     s.outputs[3].shape == wUp;
    for (size_t di = 0; validZero && di + 1 < x.size(); ++di) {
      if (x[di] < 0 || x[di] != gradOut[di]) validZero = false;
    }
    for (size_t i = 0; validZero && i < 5; ++i) {
      if (!DataTypeUtils::isR(s.inputs[i].type)) validZero = false;
    }
    for (size_t o = 0; validZero && o < 4; ++o) {
      if (!DataTypeUtils::isR(s.outputs[o].type)) validZero = false;
    }
    if (validZero && (s.inputs[0].elements() == 0 || s.inputs[4].elements() == 0)) {
      RowGraph graph;
      graph.opLabel = "fused_rms_norm_swiglu_bp";
      graph.realInputs = 5;
      graph.realOutputs = 4;
      graph.rank = -1;
      for (int idx = 1; idx < 5; ++idx) graph.anyRankInputs.push_back(idx);
      for (int o = 0; o < 4; ++o) {
        if (s.outputs[static_cast<size_t>(o)].type == s.inputs[static_cast<size_t>(o)].type) {
          graph.nodes.push_back(RowGraphNode{"zeros_as", {RowValue::input(o)}, RowValue::output(o), {}, {}, {}});
        } else {
          const int zId = static_cast<int>(graph.nodes.size());
          graph.nodes.push_back(RowGraphNode{"zeros_as", {RowValue::input(o)}, RowValue::node(zId), {}, {}, {}});
          graph.nodes.push_back(RowGraphNode{"cast", {RowValue::node(zId)}, RowValue::output(o),
                                             {lit(static_cast<LongType>(s.outputs[static_cast<size_t>(o)].type))},
                                             {}, {}});
        }
      }
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // tensormmul_bp for arbitrary ranks / axes / dtypes / layouts (tensormmul.cpp:279-377).
  if (row->name == "tensormmul_bp" && s.inputs.size() == 4 && s.outputs.size() == 2 && s.iArgs.size() >= 2) {
    const LongType numAxesA = s.iArgs[0];
    if (numAxesA >= 0 && static_cast<size_t>(numAxesA + 2) <= s.iArgs.size()) {
      const LongType numAxesB = s.iArgs[static_cast<size_t>(numAxesA + 1)];
      if (numAxesB == numAxesA && static_cast<size_t>(numAxesA + numAxesB + 2) <= s.iArgs.size()) {
        const auto& aShapeOrig = s.inputs[0].shape;
        const auto& bShapeOrig = s.inputs[1].shape;
        const auto& cShape = s.inputs[2].shape;
        const auto& dCShapeOrig = s.inputs[3].shape;
        const bool transposeA = !s.bArgs.empty() && s.bArgs[0] != 0;
        const bool transposeB = s.bArgs.size() > 1 && s.bArgs[1] != 0;
        const bool transposeC = s.bArgs.size() > 2 && s.bArgs[2] != 0;
        const int aRank = static_cast<int>(aShapeOrig.size());
        const int bRank = static_cast<int>(bShapeOrig.size());
        const bool needsGeneral = (aRank != 2 || bRank != 2 || transposeA || transposeB || transposeC ||
                                   s.inputs[0].type != s.inputs[1].type || s.inputs[0].type != s.inputs[3].type ||
                                   s.outputs[0].type != s.inputs[0].type || s.outputs[1].type != s.inputs[0].type ||
                                   s.inputs[0].order != 'c' || s.inputs[1].order != 'c' || s.inputs[3].order != 'c' ||
                                   s.inputs[0].elements() == 0 || s.inputs[1].elements() == 0 ||
                                   s.inputs[3].elements() == 0);
        if (needsGeneral && aRank >= 1 && bRank >= 1 &&
            DataTypeUtils::isR(s.inputs[0].type) && DataTypeUtils::isR(s.inputs[1].type) &&
            DataTypeUtils::isR(s.inputs[3].type) && DataTypeUtils::isR(s.outputs[0].type) &&
            DataTypeUtils::isR(s.outputs[1].type) &&
            s.outputs[0].shape == aShapeOrig && s.outputs[1].shape == bShapeOrig) {
          std::vector<LongType> aShape = aShapeOrig;
          std::vector<LongType> bShape = bShapeOrig;
          if (transposeA) std::reverse(aShape.begin(), aShape.end());
          if (transposeB) std::reverse(bShape.begin(), bShape.end());
          std::vector<int> axesA(static_cast<size_t>(numAxesA));
          std::vector<int> axesB(static_cast<size_t>(numAxesB));
          std::vector<uint8_t> inA(static_cast<size_t>(aRank), 0);
          std::vector<uint8_t> inB(static_cast<size_t>(bRank), 0);
          bool axesOk = true;
          for (LongType e = 0; e < numAxesA && axesOk; ++e) {
            LongType axA = s.iArgs[static_cast<size_t>(e + 1)];
            LongType axB = s.iArgs[static_cast<size_t>(e + numAxesA + 2)];
            if (axA < 0) axA += aRank;
            if (axB < 0) axB += bRank;
            if (axA < 0 || axA >= aRank || axB < 0 || axB >= bRank ||
                inA[static_cast<size_t>(axA)] || inB[static_cast<size_t>(axB)] ||
                aShape[static_cast<size_t>(axA)] != bShape[static_cast<size_t>(axB)]) {
              axesOk = false;
              break;
            }
            inA[static_cast<size_t>(axA)] = 1;
            inB[static_cast<size_t>(axB)] = 1;
            axesA[static_cast<size_t>(e)] = static_cast<int>(axA);
            axesB[static_cast<size_t>(e)] = static_cast<int>(axB);
          }
          if (axesOk) {
            std::vector<int> freeA, freeB;
            LongType faSize = 1, fbSize = 1, kSize = 1;
            for (int i = 0; i < aRank; ++i) {
              if (!inA[static_cast<size_t>(i)]) {
                freeA.push_back(i);
                faSize *= aShape[static_cast<size_t>(i)];
              }
            }
            for (int i = 0; i < bRank; ++i) {
              if (!inB[static_cast<size_t>(i)]) {
                freeB.push_back(i);
                fbSize *= bShape[static_cast<size_t>(i)];
              }
            }
            for (int ax : axesA) kSize *= aShape[static_cast<size_t>(ax)];
            const LongType cLen = faSize * fbSize;
            const LongType dCLen = s.inputs[3].elements();
            if (dCLen == cLen || dCLen == 1) {
              RowGraph graph;
              graph.opLabel = "tensormmul_bp";
              graph.realInputs = 4;
              graph.realOutputs = 2;
              graph.rank = -1;
              graph.anyRankInputs = {1, 2, 3};
              auto& nodes = graph.nodes;
              auto emit = [&](const char* op, std::vector<RowValue> ins, std::vector<ArgBinding> iArgs = {},
                              std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
                const int id = static_cast<int>(nodes.size());
                nodes.push_back(RowGraphNode{op, std::move(ins), RowValue::node(id), std::move(iArgs),
                                             std::move(tArgs), std::move(bArgs)});
                return RowValue::node(id);
              };
              if (cLen == 0 || kSize == 0 || dCLen == 0) {
                for (int o = 0; o < 2; ++o) {
                  if (s.outputs[static_cast<size_t>(o)].type == s.inputs[static_cast<size_t>(o)].type) {
                    nodes.push_back(RowGraphNode{"zeros_as", {RowValue::input(o)}, RowValue::output(o), {}, {}, {}});
                  } else {
                    const RowValue z = emit("zeros_as", {RowValue::input(o)});
                    nodes.push_back(RowGraphNode{"cast", {z}, RowValue::output(o),
                                                 {lit(static_cast<LongType>(s.outputs[static_cast<size_t>(o)].type))},
                                                 {}, {}});
                  }
                }
                describeRowGraph(d, row, graph);
                return true;
              }
              auto reversePerm = [&](int rank) {
                std::vector<ArgBinding> p;
                p.reserve(static_cast<size_t>(rank));
                for (int i = rank - 1; i >= 0; --i) p.push_back(lit(i));
                return p;
              };
              auto isIdentityPerm = [](const std::vector<int>& p) {
                for (size_t i = 0; i < p.size(); ++i)
                  if (p[i] != static_cast<int>(i)) return false;
                return true;
              };
              auto permBindings = [&](const std::vector<int>& p) {
                std::vector<ArgBinding> out;
                out.reserve(p.size());
                for (int ax : p) out.push_back(lit(ax));
                return out;
              };
              auto invertPerm = [](const std::vector<int>& p) {
                std::vector<int> inv(p.size(), 0);
                for (size_t i = 0; i < p.size(); ++i) inv[static_cast<size_t>(p[i])] = static_cast<int>(i);
                return inv;
              };
              RowValue aVal = (transposeA && aRank > 1) ? emit("permute", {RowValue::input(0)}, reversePerm(aRank))
                                                        : RowValue::input(0);
              RowValue bVal = (transposeB && bRank > 1) ? emit("permute", {RowValue::input(1)}, reversePerm(bRank))
                                                        : RowValue::input(1);
              RowValue dCVal = RowValue::input(3);
              if (dCLen == 1 && cLen > 1) {
                const RowValue zC = emit("zeros_as", {RowValue::input(2)});
                dCVal = emit("add", {zC, dCVal});
              } else if (transposeC && dCShapeOrig.size() > 1) {
                dCVal = emit("permute", {dCVal}, reversePerm(static_cast<int>(dCShapeOrig.size())));
              }
              const RowValue dCMat = emit("reshape", {dCVal}, {lit(faSize), lit(fbSize)});

              // B_mat = permute(B, freeB ++ axesB) -> [FB, K]
              std::vector<int> bPerm = freeB;
              bPerm.insert(bPerm.end(), axesB.begin(), axesB.end());
              const RowValue bPermed = isIdentityPerm(bPerm) ? bVal : emit("permute", {bVal}, permBindings(bPerm));
              const RowValue bMat = emit("reshape", {bPermed}, {lit(fbSize), lit(kSize)});

              // A_mat = permute(A, axesA ++ freeA) -> [K, FA]
              std::vector<int> aPerm = axesA;
              aPerm.insert(aPerm.end(), freeA.begin(), freeA.end());
              const RowValue aPermed = isIdentityPerm(aPerm) ? aVal : emit("permute", {aVal}, permBindings(aPerm));
              const RowValue aMat = emit("reshape", {aPermed}, {lit(kSize), lit(faSize)});

              const std::vector<ArgBinding> mmIArgs = {lit(0), lit(0), lit(0)};
              const std::vector<ArgBinding> mmTArgs = {ArgBinding::literal(1.0)};

              // gradA: dC_mat [FA, FB] * B_mat [FB, K] -> [FA, K] -> reshape(freeA ++ axesA) -> invert(freeA ++ axesA)
              const RowValue dAMat = emit("matmul", {dCMat, bMat}, mmIArgs, mmTArgs);
              std::vector<int> gradAPerm = freeA;
              gradAPerm.insert(gradAPerm.end(), axesA.begin(), axesA.end());
              std::vector<ArgBinding> gradAPermShape;
              gradAPermShape.reserve(static_cast<size_t>(aRank));
              for (int ax : gradAPerm) gradAPermShape.push_back(lit(aShape[static_cast<size_t>(ax)]));
              RowValue dA = emit("reshape", {dAMat}, std::move(gradAPermShape));
              const std::vector<int> invA = invertPerm(gradAPerm);
              if (!isIdentityPerm(invA)) dA = emit("permute", {dA}, permBindings(invA));
              if (transposeA && aRank > 1) dA = emit("permute", {dA}, reversePerm(aRank));
              nodes.push_back(RowGraphNode{"cast", {dA}, RowValue::output(0),
                                           {lit(static_cast<LongType>(s.outputs[0].type))}, {}, {}});

              // gradB: A_mat [K, FA] * dC_mat [FA, FB] -> [K, FB] -> reshape(axesB ++ freeB) -> invert(axesB ++ freeB)
              const RowValue dBMat = emit("matmul", {aMat, dCMat}, mmIArgs, mmTArgs);
              std::vector<int> gradBPerm = axesB;
              gradBPerm.insert(gradBPerm.end(), freeB.begin(), freeB.end());
              std::vector<ArgBinding> gradBPermShape;
              gradBPermShape.reserve(static_cast<size_t>(bRank));
              for (int ax : gradBPerm) gradBPermShape.push_back(lit(bShape[static_cast<size_t>(ax)]));
              RowValue dB = emit("reshape", {dBMat}, std::move(gradBPermShape));
              const std::vector<int> invB = invertPerm(gradBPerm);
              if (!isIdentityPerm(invB)) dB = emit("permute", {dB}, permBindings(invB));
              if (transposeB && bRank > 1) dB = emit("permute", {dB}, reversePerm(bRank));
              nodes.push_back(RowGraphNode{"cast", {dB}, RowValue::output(1),
                                           {lit(static_cast<LongType>(s.outputs[1].type))}, {}, {}});
              (void)cShape;
              describeRowGraph(d, row, graph);
              return true;
            }
          }
        }
      }
    }
  }

  auto joinPlainFloatTypes = [](const std::vector<DataType>& dts, bool promoteInt32WithFloat32 = false) -> DataType {
    bool hasDouble = false, hasFloat = false, hasHalf = false, hasBf16 = false, hasFp8 = false, hasWideInt = false;
    for (DataType dt : dts) {
      if (dt == DataType::DOUBLE) hasDouble = true;
      else if (dt == DataType::FLOAT32) hasFloat = true;
      else if (dt == DataType::HALF) hasHalf = true;
      else if (dt == DataType::BFLOAT16) hasBf16 = true;
      else if (dt == DataType::FLOAT8 || dt == DataType::FLOAT8_E5M2) hasFp8 = true;
      else if (dt == DataType::INT32 || dt == DataType::UINT32 || dt == DataType::INT64 || dt == DataType::UINT64)
        hasWideInt = true;
    }
    if (hasDouble) return DataType::DOUBLE;
    if (promoteInt32WithFloat32 && hasWideInt && (hasFloat || hasHalf || hasBf16 || hasFp8)) return DataType::DOUBLE;
    if (hasFloat || hasFp8 || (hasHalf && hasBf16)) return DataType::FLOAT32;
    if (hasBf16) return DataType::BFLOAT16;
    if (hasHalf) return DataType::HALF;
    return DataType::FLOAT32;
  };

  // prelu / prelu_bp with non-floating inputs or widened alpha/dLdA types (prelu.cpp:56-68, :129-145).
  if (row->name == "prelu" && s.inputs.size() == 2 && s.outputs.size() == 1 &&
      isPlainFloat(s.outputs[0].type) && !DataTypeUtils::isS(s.inputs[0].type) &&
      !DataTypeUtils::isS(s.inputs[1].type) &&
      (!isPlainFloat(s.inputs[0].type) || !isPlainFloat(s.inputs[1].type)) &&
      s.dArgs.empty() && s.sArgs.empty()) {
    const DataType outT = s.outputs[0].type;
    RowGraph graph;
    graph.opLabel = "prelu";
    graph.realInputs = 2;
    graph.realOutputs = 1;
    graph.rank = -1;
    graph.anyRankInputs = {1};
    auto& nodes = graph.nodes;
    RowValue xVal = RowValue::input(0);
    if (s.inputs[0].type != outT) {
      const int id = static_cast<int>(nodes.size());
      nodes.push_back(RowGraphNode{"cast", {xVal}, RowValue::node(id), {lit(static_cast<LongType>(outT))}, {}, {}});
      xVal = RowValue::node(id);
    }
    RowValue aVal = RowValue::input(1);
    if (!isPlainFloat(s.inputs[1].type)) {
      const int id = static_cast<int>(nodes.size());
      nodes.push_back(RowGraphNode{"cast", {aVal}, RowValue::node(id), {lit(static_cast<LongType>(outT))}, {}, {}});
      aVal = RowValue::node(id);
    }
    RowGraphNode call{"prelu", {xVal, aVal}, RowValue::output(0), {}, {}, {}};
    for (LongType v : s.iArgs) call.iArgs.push_back(lit(v));
    nodes.push_back(std::move(call));
    describeRowGraph(d, row, graph);
    return true;
  }
  if (row->name == "prelu_bp" && s.inputs.size() == 3 && s.outputs.size() == 2 &&
      isPlainFloat(s.outputs[0].type) && isPlainFloat(s.outputs[1].type) &&
      !DataTypeUtils::isS(s.inputs[0].type) && !DataTypeUtils::isS(s.inputs[1].type) &&
      !DataTypeUtils::isS(s.inputs[2].type) &&
      (s.inputs[0].type != s.outputs[0].type || s.inputs[2].type != s.outputs[0].type ||
       !isPlainFloat(s.inputs[1].type) || s.inputs[1].type != s.outputs[1].type) &&
      s.dArgs.empty() && s.sArgs.empty()) {
    const DataType out0T = s.outputs[0].type;
    const DataType out1T = s.outputs[1].type;
    RowGraph graph;
    graph.opLabel = "prelu_bp";
    graph.realInputs = 3;
    graph.realOutputs = 2;
    graph.rank = -1;
    graph.anyRankInputs = {1, 2};
    auto& nodes = graph.nodes;
    auto castIf = [&](int inIdx, DataType target) -> RowValue {
      if (s.inputs[static_cast<size_t>(inIdx)].type == target) return RowValue::input(inIdx);
      const int id = static_cast<int>(nodes.size());
      nodes.push_back(RowGraphNode{"cast", {RowValue::input(inIdx)}, RowValue::node(id),
                                   {lit(static_cast<LongType>(target))}, {}, {}});
      return RowValue::node(id);
    };
    const RowValue xVal = castIf(0, out0T);
    const RowValue aVal = castIf(1, out1T);
    const RowValue dVal = castIf(2, out0T);
    RowGraphNode call{"prelu_bp", {xVal, aVal, dVal}, RowValue::output(0), {}, {}, {}};
    call.moreResults.push_back(RowValue::output(1));
    for (LongType v : s.iArgs) call.iArgs.push_back(lit(v));
    nodes.push_back(std::move(call));
    describeRowGraph(d, row, graph);
    return true;
  }

  // static_bidirectional_rnn with optional h0FW, h0BW, and/or maxTimeStep (8, 9, or 10 inputs;
  // staticBidirectionalRNN.cpp:50-180, helpers/impl/rnn.cpp:85-130): direct primitive LOOP-based
  // Elman forward + backward passes without nesting staged composites.
  if (row->name == "static_bidirectional_rnn" && s.inputs.size() >= 8 && s.inputs.size() <= 10 &&
      s.outputs.size() == 3 && s.dArgs.empty() && s.sArgs.empty()) {
    const auto& xSh = s.inputs[0].shape;
    const auto& wxFwSh = s.inputs[1].shape;
    const auto& whFwSh = s.inputs[2].shape;
    const auto& bFwSh = s.inputs[3].shape;
    const auto& wxBwSh = s.inputs[4].shape;
    const auto& whBwSh = s.inputs[5].shape;
    const auto& bBwSh = s.inputs[6].shape;
    const bool hasH0 = s.inputs.size() >= 9;
    const bool hasSeqLen = s.inputs.size() == 8 || s.inputs.size() == 10;
    const int seqLenIdx = s.inputs.size() == 8 ? 7 : 9;
    bool valid = xSh.size() == 3 && wxFwSh.size() == 2 && whFwSh.size() == 2 && bFwSh.size() == 1 &&
                 wxBwSh.size() == 2 && whBwSh.size() == 2 && bBwSh.size() == 1 &&
                 isPlainFloat(s.outputs[0].type) && isPlainFloat(s.outputs[1].type) &&
                 isPlainFloat(s.outputs[2].type);
    if (valid) {
      const LongType T = xSh[0], B = xSh[1], inSize = xSh[2], nUFW = wxFwSh[1], nUBW = wxBwSh[1];
      if (T <= 0 || B <= 0 || inSize <= 0 || nUFW <= 0 || nUBW <= 0 || wxFwSh[0] != inSize ||
          whFwSh[0] != nUFW || whFwSh[1] != nUFW || bFwSh[0] != 2 * nUFW || wxBwSh[0] != inSize ||
          whBwSh[0] != nUBW || whBwSh[1] != nUBW || bBwSh[0] != 2 * nUBW) {
        valid = false;
      }
      if (valid && hasH0) {
        if (s.inputs[7].shape != std::vector<LongType>{B, nUFW} ||
            s.inputs[8].shape != std::vector<LongType>{B, nUBW}) {
          valid = false;
        }
      }
      if (valid && hasSeqLen) {
        const DataType lenT = s.inputs[static_cast<size_t>(seqLenIdx)].type;
        if (s.inputs[static_cast<size_t>(seqLenIdx)].shape != std::vector<LongType>{B} ||
            (!DataTypeUtils::isZ(lenT) && !isPlainFloat(lenT))) {
          valid = false;
        }
      }
      bool hasDouble = false, hasFloat = false, hasHalf = false, hasBf16 = false;
      for (size_t i = 0; valid && i < s.inputs.size(); ++i) {
        if (hasSeqLen && static_cast<int>(i) == seqLenIdx) continue;
        const DataType dt = s.inputs[i].type;
        if (!isPlainFloat(dt) && !DataTypeUtils::isZ(dt) && dt != DataType::BOOL) valid = false;
        if (dt == DataType::DOUBLE) hasDouble = true;
        else if (dt == DataType::FLOAT32) hasFloat = true;
        else if (dt == DataType::HALF) hasHalf = true;
        else if (dt == DataType::BFLOAT16) hasBf16 = true;
      }
      if (valid) {
        const DataType computeT = hasDouble ? DataType::DOUBLE
                                : hasFloat  ? DataType::FLOAT32
                                : (hasHalf && hasBf16) ? DataType::FLOAT32
                                : hasHalf   ? DataType::HALF
                                : hasBf16   ? DataType::BFLOAT16
                                            : DataType::FLOAT32;
        const DataType wideT =
            (computeT == DataType::HALF || computeT == DataType::BFLOAT16) ? DataType::FLOAT32 : computeT;
        const ArgBinding computeB = lit(static_cast<LongType>(computeT));
        const ArgBinding wideB = lit(static_cast<LongType>(wideT));
        const ArgBinding floatB = lit(static_cast<LongType>(DataType::FLOAT32));
        const ArgBinding boolB = lit(static_cast<LongType>(DataType::BOOL));
        const ArgBinding falseArg = ArgBinding::literalBoolArg(false);
        const ArgBinding alphaOne = ArgBinding::literal(1.0);

        auto makeStepBody = [&](bool backward, LongType nU) -> RowGraph {
          RowGraph body;
          body.opLabel = backward ? "static_birnn_bw_step_body" : "static_birnn_fw_step_body";
          const int ordIdx = backward ? 9 : 7;
          body.realInputs = ordIdx + 1;
          body.realOutputs = 1;
          body.rank = 3;
          auto& bn = body.nodes;
          auto bPush = [&](const char* op, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                           std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) -> int {
            const int idx = static_cast<int>(bn.size());
            bn.push_back(RowGraphNode{op, std::move(ops), RowValue::node(idx), std::move(iArgs), std::move(tArgs),
                                      std::move(bArgs)});
            return idx;
          };
          const int hSeq = bPush("slice", {RowValue::input(0)}, {lit(0), lit(0), lit(0), lit(T), lit(B), lit(nU)});
          const int hPrev3 = bPush("slice", {RowValue::input(0)}, {lit(T), lit(0), lit(0), lit(1), lit(B), lit(nU)});
          const int hPrev = bPush("reshape", {RowValue::node(hPrev3)}, {lit(B), lit(nU)});
          const int live = bPush("greater", {RowValue::input(6), RowValue::input(ordIdx)});
          const int liveF = bPush("cast", {RowValue::node(live)}, {floatB});
          const int liveF2 = bPush("reshape", {RowValue::node(liveF)}, {lit(1), lit(B)});

          int xt = -1;
          int writeMask = -1;
          if (!backward) {
            const int xtG = bPush("gather", {RowValue::input(1), RowValue::input(ordIdx)}, {lit(0)}, {}, {falseArg});
            xt = bPush("reshape", {RowValue::node(xtG)}, {lit(B), lit(inSize)});
            const int tOh = bPush("onehot", {RowValue::input(ordIdx)}, {lit(0), lit(T)});
            const int writeF = bPush("multiply", {RowValue::node(tOh), RowValue::node(liveF2)});
            const int writeB = bPush("cast", {RowValue::node(writeF)}, {boolB});
            writeMask = bPush("reshape", {RowValue::node(writeB)}, {lit(T), lit(B), lit(1)});
          } else {
            const int srcT = bPush("subtract", {RowValue::input(7), RowValue::input(ordIdx)});
            const int srcOh = bPush("onehot", {RowValue::node(srcT)}, {lit(0), lit(T)});
            const int srcBool = bPush("cast", {RowValue::node(srcOh)}, {boolB});
            const int srcBool3 = bPush("reshape", {RowValue::node(srcBool)}, {lit(T), lit(B), lit(1)});
            const int xPicked = bPush("Where", {RowValue::node(srcBool3), RowValue::input(1), RowValue::input(8)});
            xt = bPush("reduce_sum", {RowValue::node(xPicked)}, {lit(0)}, {}, {falseArg});
            const int writeF = bPush("multiply", {RowValue::node(srcOh), RowValue::node(liveF2)});
            const int writeB = bPush("cast", {RowValue::node(writeF)}, {boolB});
            writeMask = bPush("reshape", {RowValue::node(writeB)}, {lit(T), lit(B), lit(1)});
          }

          const RowValue xtW =
              (wideT == computeT) ? RowValue::node(xt) : RowValue::node(bPush("cast", {RowValue::node(xt)}, {wideB}));
          const RowValue wxW = (wideT == computeT) ? RowValue::input(2)
                                                   : RowValue::node(bPush("cast", {RowValue::input(2)}, {wideB}));
          const RowValue hpW = (wideT == computeT) ? RowValue::node(hPrev)
                                                   : RowValue::node(bPush("cast", {RowValue::node(hPrev)}, {wideB}));
          const RowValue whW = (wideT == computeT) ? RowValue::input(3)
                                                   : RowValue::node(bPush("cast", {RowValue::input(3)}, {wideB}));
          const int z = bPush("matmul", {xtW, wxW}, {lit(0), lit(0), lit(0)}, {alphaOne});
          const int zH = bPush("matmul", {hpW, whW}, {lit(0), lit(0), lit(0)}, {alphaOne});
          const int s1 = bPush("add", {RowValue::node(z), RowValue::input(4)});
          const int s2 = bPush("add", {RowValue::node(s1), RowValue::node(zH)});
          const int s3 = bPush("add", {RowValue::node(s2), RowValue::input(5)});
          const int th = bPush("tanh", {RowValue::node(s3)});
          const int ht = (wideT == computeT) ? th : bPush("cast", {RowValue::node(th)}, {computeB});
          const int ht3 = bPush("reshape", {RowValue::node(ht)}, {lit(1), lit(B), lit(nU)});
          const int newSeq = bPush("Where", {RowValue::node(writeMask), RowValue::node(ht3), RowValue::node(hSeq)});
          const int live2 = bPush("reshape", {RowValue::node(live)}, {lit(B), lit(1)});
          const int hNext = bPush("Where", {RowValue::node(live2), RowValue::node(ht), RowValue::node(hPrev)});
          const int hNext3 = bPush("reshape", {RowValue::node(hNext)}, {lit(1), lit(B), lit(nU)});
          bn.push_back(RowGraphNode{"concat", {RowValue::node(newSeq), RowValue::node(hNext3)}, RowValue::output(0),
                                    {lit(0)}, {}, {}});
          body.inputRanks = backward ? std::vector<int>{3, 3, 2, 2, 1, 1, 1, 1, 3, 1}
                                     : std::vector<int>{3, 3, 2, 2, 1, 1, 1, 1};
          return body;
        };

        RowGraph graph;
        graph.opLabel = "static_bidirectional_rnn";
        graph.realInputs = static_cast<int>(s.inputs.size());
        graph.realOutputs = 3;
        for (const SlotOperand& in : s.inputs) graph.inputRanks.push_back(static_cast<int>(in.shape.size()));
        auto& nodes = graph.nodes;
        auto pushNode = [&](const char* op, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                            std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) -> int {
          const int idx = static_cast<int>(nodes.size());
          nodes.push_back(RowGraphNode{op, std::move(ops), RowValue::node(idx), std::move(iArgs), std::move(tArgs),
                                       std::move(bArgs)});
          return idx;
        };
        auto asCompute = [&](int inputIdx) -> RowValue {
          if (s.inputs[static_cast<size_t>(inputIdx)].type == computeT) return RowValue::input(inputIdx);
          return RowValue::node(pushNode("cast", {RowValue::input(inputIdx)}, {computeB}));
        };
        const RowValue xV = asCompute(0);
        const RowValue wxFwV = asCompute(1), whFwV = asCompute(2), bFwV = asCompute(3);
        const RowValue wxBwV = asCompute(4), whBwV = asCompute(5), bBwV = asCompute(6);
        auto splitBiasWide = [&](RowValue bVal, LongType offset, LongType len) -> RowValue {
          const int sl = pushNode("slice", {bVal}, {lit(offset), lit(len)});
          if (wideT == computeT) return RowValue::node(sl);
          return RowValue::node(pushNode("cast", {RowValue::node(sl)}, {wideB}));
        };
        const RowValue bFW1 = splitBiasWide(bFwV, 0, nUFW);
        const RowValue bFW2 = splitBiasWide(bFwV, nUFW, nUFW);
        const RowValue bBW1 = splitBiasWide(bBwV, 0, nUBW);
        const RowValue bBW2 = splitBiasWide(bBwV, nUBW, nUBW);

        const int zerosX = pushNode("zeros_as", {xV});
        const int xOne = pushNode("slice", {xV}, {lit(0), lit(0), lit(0), lit(1), lit(1), lit(1)});
        const int zScalar = pushNode("zeros_as", {RowValue::node(xOne)});
        int fwInit = -1;
        int bwInit = -1;
        if (hasH0) {
          const int fwZeros = pushNode("tile", {RowValue::node(zScalar)}, {lit(T), lit(B), lit(nUFW)});
          const int h0Fw3 = pushNode("reshape", {asCompute(7)}, {lit(1), lit(B), lit(nUFW)});
          fwInit = pushNode("concat", {RowValue::node(fwZeros), RowValue::node(h0Fw3)}, {lit(0)});
          const int bwZeros = pushNode("tile", {RowValue::node(zScalar)}, {lit(T), lit(B), lit(nUBW)});
          const int h0Bw3 = pushNode("reshape", {asCompute(8)}, {lit(1), lit(B), lit(nUBW)});
          bwInit = pushNode("concat", {RowValue::node(bwZeros), RowValue::node(h0Bw3)}, {lit(0)});
        } else {
          fwInit = pushNode("tile", {RowValue::node(zScalar)}, {lit(T + 1), lit(B), lit(nUFW)});
          bwInit = pushNode("tile", {RowValue::node(zScalar)}, {lit(T + 1), lit(B), lit(nUBW)});
        }

        RowValue seqLenV = RowValue::input(0);
        if (hasSeqLen) {
          if (s.inputs[static_cast<size_t>(seqLenIdx)].type == DataType::INT64) {
            seqLenV = RowValue::input(seqLenIdx);
          } else {
            seqLenV = RowValue::node(
                pushNode("cast", {RowValue::input(seqLenIdx)}, {lit(static_cast<LongType>(DataType::INT64))}));
          }
        } else {
          const int tSize = pushNode("size_at", {xV}, {lit(0)});
          const int t1 = pushNode("reshape", {RowValue::node(tSize)}, {lit(1)});
          seqLenV = RowValue::node(pushNode("tile", {RowValue::node(t1)}, {lit(B)}));
        }
        const int seqLenM1 = pushNode("add_scalar", {seqLenV}, {}, {ArgBinding::literal(-1.0)});

        const int fwLoop = static_cast<int>(nodes.size());
        nodes.push_back(RowGraphNode{"",
                                     {RowValue::node(fwInit), xV, wxFwV, whFwV, bFW1, bFW2, seqLenV},
                                     RowValue::node(fwLoop),
                                     {lit(T)},
                                     {},
                                     {},
                                     RowGraphNode::Kind::LOOP,
                                     {makeStepBody(false, nUFW)},
                                     /*carriedInputs=*/1,
                                     /*carriedOutputs=*/1,
                                     /*ordinalInput=*/7});

        const int bwLoop = static_cast<int>(nodes.size());
        nodes.push_back(RowGraphNode{
            "",
            {RowValue::node(bwInit), xV, wxBwV, whBwV, bBW1, bBW2, seqLenV, RowValue::node(seqLenM1),
             RowValue::node(zerosX)},
            RowValue::node(bwLoop),
            {lit(T)},
            {},
            {},
            RowGraphNode::Kind::LOOP,
            {makeStepBody(true, nUBW)},
            /*carriedInputs=*/1,
            /*carriedOutputs=*/1,
            /*ordinalInput=*/9});

        const int hFW = pushNode("slice", {RowValue::node(fwLoop)}, {lit(0), lit(0), lit(0), lit(T), lit(B), lit(nUFW)});
        const int hFWFin3 =
            pushNode("slice", {RowValue::node(fwLoop)}, {lit(T), lit(0), lit(0), lit(1), lit(B), lit(nUFW)});
        const int hFWFin = pushNode("reshape", {RowValue::node(hFWFin3)}, {lit(B), lit(nUFW)});
        const int hBW = pushNode("slice", {RowValue::node(bwLoop)}, {lit(0), lit(0), lit(0), lit(T), lit(B), lit(nUBW)});
        const int hBWFin3 =
            pushNode("slice", {RowValue::node(bwLoop)}, {lit(T), lit(0), lit(0), lit(1), lit(B), lit(nUBW)});
        const int hBWFin = pushNode("reshape", {RowValue::node(hBWFin3)}, {lit(B), lit(nUBW)});
        const int hCat = pushNode("concat", {RowValue::node(hFW), RowValue::node(hBW)}, {lit(2)});
        nodes.push_back(RowGraphNode{"cast", {RowValue::node(hCat)}, RowValue::output(0),
                                     {lit(static_cast<LongType>(s.outputs[0].type))}, {}, {}});
        nodes.push_back(RowGraphNode{"cast", {RowValue::node(hFWFin)}, RowValue::output(1),
                                     {lit(static_cast<LongType>(s.outputs[1].type))}, {}, {}});
        nodes.push_back(RowGraphNode{"cast", {RowValue::node(hBWFin)}, RowValue::output(2),
                                     {lit(static_cast<LongType>(s.outputs[2].type))}, {}, {}});
        describeRowGraph(d, row, graph);
        return true;
      }
    }
  }

  // shared_kv_attention with causal masking, sliding window, and/or optional external mask
  // (shared_kv_attention.cpp, helpers/cpu/shared_kv_attention.cpp:133-262, attention_mask_semantics.h).
  if (row->name == "shared_kv_attention" && s.inputs.size() >= 3 && s.inputs.size() <= 4 &&
      s.outputs.size() == 1 && s.dArgs.empty() && s.sArgs.empty()) {
    const bool causal = s.iArgs.size() > 2 && s.iArgs[2] != 0;
    const LongType slidingWindow = s.iArgs.size() > 3 ? s.iArgs[3] : 0;
    const bool hasMask = s.inputs.size() == 4 && !s.inputs[3].empty();
    if (causal || slidingWindow > 0 || hasMask || s.inputs.size() == 4) {
      const auto& qSh = s.inputs[0].shape;
      const auto& kSh = s.inputs[1].shape;
      const auto& vSh = s.inputs[2].shape;
      const DataType T = s.inputs[0].type;
      bool valid = qSh.size() == 4 && kSh.size() == 4 && vSh.size() == 4 && isPlainFloat(T) &&
                   s.inputs[1].type == T && s.inputs[2].type == T && s.outputs[0].type == T &&
                   s.outputs[0].shape == qSh;
      if (valid) {
        const LongType B = qSh[0], H = qSh[1], Sq = qSh[2], D = qSh[3];
        const LongType Hkv = kSh[1], Skv = kSh[2];
        const LongType numHeads = s.iArgs.size() > 0 ? s.iArgs[0] : H;
        const LongType numKvHeads = s.iArgs.size() > 1 ? s.iArgs[1] : Hkv;
        if (B <= 0 || H <= 0 || Sq <= 0 || D <= 0 || Hkv <= 0 || Skv <= 0 || kSh[0] != B || vSh[0] != B ||
            kSh[3] != D || vSh[3] != D || vSh[1] != Hkv || vSh[2] != Skv || numHeads != H || numKvHeads != Hkv ||
            H % Hkv != 0) {
          valid = false;
        }
        if (valid && hasMask) {
          if (s.inputs[3].shape != std::vector<LongType>{B, 1, Sq, Skv} || s.inputs[3].type != T) valid = false;
        }
        if (valid) {
          const DataType accT = (T == DataType::DOUBLE) ? DataType::DOUBLE : DataType::FLOAT32;
          const double negInf = (T == DataType::HALF)       ? -65504.0
                                : (T == DataType::BFLOAT16) ? -3.3895313892515355e+38
                                                            : -3.4028234663852886e+38;
          const double maskThresh = (T == DataType::HALF) ? -65504.0 : -1.0e30;
          const double scaleVal =
              (!s.tArgs.empty() && s.tArgs[0] != 0.0) ? s.tArgs[0] : (1.0 / std::sqrt(static_cast<double>(D)));
          const ArgBinding keepTrue = ArgBinding::literalBoolArg(true);
          const ArgBinding accBind = lit(static_cast<LongType>(accT));
          const ArgBinding int64Bind = lit(static_cast<LongType>(DataType::INT64));

          RowGraph graph;
          graph.opLabel = "shared_kv_attention";
          graph.realInputs = static_cast<int>(s.inputs.size());
          graph.realOutputs = 1;
          graph.rank = -1;
          auto& nodes = graph.nodes;
          auto pushNode = [&](const char* op, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                              std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) -> int {
            const int idx = static_cast<int>(nodes.size());
            nodes.push_back(RowGraphNode{op, std::move(ops), RowValue::node(idx), std::move(iArgs), std::move(tArgs),
                                         std::move(bArgs)});
            return idx;
          };
          const int qAcc = pushNode("cast", {RowValue::input(0)}, {accBind});
          const int kAcc = pushNode("cast", {RowValue::input(1)}, {accBind});
          const int vAcc = pushNode("cast", {RowValue::input(2)}, {accBind});
          int khT = -1, vh = -1;
          if (H == Hkv) {
            khT = pushNode("permute", {RowValue::node(kAcc)}, {lit(0), lit(1), lit(3), lit(2)});
            vh = vAcc;
          } else {
            const LongType group = H / Hkv;
            const int k5 = pushNode("reshape", {RowValue::node(kAcc)}, {lit(B), lit(Hkv), lit(1), lit(Skv), lit(D)});
            const int kT5 = pushNode("tile", {RowValue::node(k5)}, {lit(1), lit(1), lit(group), lit(1), lit(1)});
            const int kh4 = pushNode("reshape", {RowValue::node(kT5)}, {lit(B), lit(H), lit(Skv), lit(D)});
            khT = pushNode("permute", {RowValue::node(kh4)}, {lit(0), lit(1), lit(3), lit(2)});
            const int v5 = pushNode("reshape", {RowValue::node(vAcc)}, {lit(B), lit(Hkv), lit(1), lit(Skv), lit(D)});
            const int vT5 = pushNode("tile", {RowValue::node(v5)}, {lit(1), lit(1), lit(group), lit(1), lit(1)});
            vh = pushNode("reshape", {RowValue::node(vT5)}, {lit(B), lit(H), lit(Skv), lit(D)});
          }
          const int rawScores =
              pushNode("matmul", {RowValue::node(qAcc), RowValue::node(khT)}, {lit(0), lit(0), lit(0)},
                       {ArgBinding::literal(1.0)});
          int scores = pushNode("mul_scalar", {RowValue::node(rawScores)}, {}, {ArgBinding::literal(scaleVal)});
          const int negInfT = pushNode("fill_as", {RowValue::node(scores)}, {}, {ArgBinding::literal(negInf)});
          if (causal || slidingWindow > 0) {
            const int sqAt = pushNode("size_at", {RowValue::input(0)}, {lit(2)});
            const int skvAt = pushNode("size_at", {RowValue::input(1)}, {lit(2)});
            const int zero64 = pushNode("subtract", {RowValue::node(sqAt), RowValue::node(sqAt)});
            const int one64 = pushNode("divide", {RowValue::node(sqAt), RowValue::node(sqAt)});
            const int qRange = pushNode("range", {RowValue::node(zero64), RowValue::node(sqAt), RowValue::node(one64)});
            const int kRange = pushNode("range", {RowValue::node(zero64), RowValue::node(skvAt), RowValue::node(one64)});
            const int qCol = pushNode("reshape", {RowValue::node(qRange)}, {lit(1), lit(1), lit(Sq), lit(1)});
            const int kRow = pushNode("reshape", {RowValue::node(kRange)}, {lit(1), lit(1), lit(1), lit(Skv)});
            int structM = -1;
            if (causal) structM = pushNode("greater", {RowValue::node(kRow), RowValue::node(qCol)});
            if (slidingWindow > 0) {
              const int diff = pushNode("subtract", {RowValue::node(qCol), RowValue::node(kRow)});
              const int winRaw = pushNode("fill", {RowValue::node(one64)}, {lit(slidingWindow)});
              const int win64 = pushNode("cast", {RowValue::node(winRaw)}, {int64Bind});
              const int winM = pushNode("greater", {RowValue::node(diff), RowValue::node(win64)});
              structM = (structM < 0) ? winM : pushNode("boolean_or", {RowValue::node(structM), RowValue::node(winM)});
            }
            const int structM4 = pushNode("tile", {RowValue::node(structM)}, {lit(B), lit(H), lit(1), lit(1)});
            scores = pushNode("select", {RowValue::node(structM4), RowValue::node(negInfT), RowValue::node(scores)});
          }
          if (hasMask) {
            const int mAcc = pushNode("cast", {RowValue::input(3)}, {accBind});
            const int m4 = (H == 1) ? mAcc : pushNode("tile", {RowValue::node(mAcc)}, {lit(1), lit(H), lit(1), lit(1)});
            const int threshT = pushNode("fill_as", {RowValue::node(m4)}, {}, {ArgBinding::literal(maskThresh)});
            const int isMasked =
                pushNode(T == DataType::HALF ? "less_equal" : "less", {RowValue::node(m4), RowValue::node(threshT)});
            const int added = pushNode("add", {RowValue::node(scores), RowValue::node(m4)});
            scores = pushNode("select", {RowValue::node(isMasked), RowValue::node(negInfT), RowValue::node(added)});
          }
          const int maxScore = pushNode("reduce_max", {RowValue::node(scores)}, {lit(3)}, {}, {keepTrue});
          const int shifted = pushNode("subtract", {RowValue::node(scores), RowValue::node(maxScore)});
          const int exps = pushNode("exp", {RowValue::node(shifted)});
          const int sumExp = pushNode("reduce_sum", {RowValue::node(exps)}, {lit(3)}, {}, {keepTrue});
          const int probs = pushNode("divide", {RowValue::node(exps), RowValue::node(sumExp)});
          const int outHeads =
              pushNode("matmul", {RowValue::node(probs), RowValue::node(vh)}, {lit(0), lit(0), lit(0)},
                       {ArgBinding::literal(1.0)});
          nodes.push_back(RowGraphNode{"cast", {RowValue::node(outHeads)}, RowValue::output(0),
                                       {lit(static_cast<LongType>(T))}, {}, {}});
          describeRowGraph(d, row, graph);
          return true;
        }
      }
    }
  }

  // windowed_attention with optional bias (may be empty), optional mask (input 4), and/or attentionWeights output 1
  // (windowed_attention.cpp, helpers/cpu/windowed_attention.cpp:205-303, attention_mask_semantics.h).
  if (row->name == "windowed_attention" && s.inputs.size() >= 3 && s.inputs.size() <= 5 &&
      s.outputs.size() >= 1 && s.outputs.size() <= 2 && s.iArgs.size() >= 3 && s.dArgs.empty() && s.sArgs.empty()) {
    const bool biasPresent = s.inputs.size() > 3 && !s.inputs[3].empty();
    const bool maskPresent = s.inputs.size() > 4 && !s.inputs[4].empty();
    if (s.inputs.size() == 5 || s.outputs.size() == 2 || (s.inputs.size() == 4 && !biasPresent)) {
      const auto& qSh = s.inputs[0].shape;
      const auto& kSh = s.inputs[1].shape;
      const auto& vSh = s.inputs[2].shape;
      const DataType T = s.inputs[0].type;
      const LongType windowSize = s.iArgs[0];
      const LongType numHeads = s.iArgs[1];
      const LongType shiftSize = s.iArgs[2];
      bool valid = qSh.size() == 4 && kSh == qSh && vSh == qSh && isPlainFloat(T) &&
                   s.inputs[1].type == T && s.inputs[2].type == T && s.outputs[0].type == T &&
                   s.outputs[0].shape == qSh && windowSize > 0 && numHeads > 0 && numHeads == qSh[2];
      if (valid) {
        const LongType B = qSh[0], S = qSh[1], H = qSh[2], D = qSh[3];
        if (B <= 0 || S <= 0 || H <= 0 || D <= 0) valid = false;
        if (valid && biasPresent) {
          if (s.inputs[3].shape != std::vector<LongType>{H, windowSize, windowSize} || s.inputs[3].type != T)
            valid = false;
        }
        if (valid && maskPresent) {
          if (s.inputs[4].shape != std::vector<LongType>{B, S, S} || s.inputs[4].type != T) valid = false;
        }
        if (valid && s.outputs.size() == 2) {
          if (s.outputs[1].shape != std::vector<LongType>{B, H, S, S} || s.outputs[1].type != T) valid = false;
        }
        if (valid) {
          const DataType accT = (T == DataType::DOUBLE) ? DataType::DOUBLE : DataType::FLOAT32;
          const double negInf = (T == DataType::HALF)       ? -65504.0
                                : (T == DataType::BFLOAT16) ? -3.3895313892515355e+38
                                                            : -3.4028234663852886e+38;
          const double maskThresh = (T == DataType::HALF) ? -65504.0 : -1.0e30;
          const double scaleVal =
              (!s.tArgs.empty() && s.tArgs[0] != 0.0) ? s.tArgs[0] : (1.0 / std::sqrt(static_cast<double>(D)));
          const ArgBinding keepTrue = ArgBinding::literalBoolArg(true);
          const ArgBinding keepFalse = ArgBinding::literalBoolArg(false);
          const ArgBinding accBind = lit(static_cast<LongType>(accT));
          const ArgBinding int64Bind = lit(static_cast<LongType>(DataType::INT64));

          RowGraph graph;
          graph.opLabel = "windowed_attention";
          graph.realInputs = static_cast<int>(s.inputs.size());
          graph.realOutputs = static_cast<int>(s.outputs.size());
          for (const SlotOperand& in : s.inputs) graph.inputRanks.push_back(static_cast<int>(in.shape.size()));
          auto& nodes = graph.nodes;
          auto pushNode = [&](const char* op, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                              std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) -> int {
            const int idx = static_cast<int>(nodes.size());
            nodes.push_back(RowGraphNode{op, std::move(ops), RowValue::node(idx), std::move(iArgs), std::move(tArgs),
                                         std::move(bArgs)});
            return idx;
          };
          const int qAcc = pushNode("cast", {RowValue::input(0)}, {accBind});
          const int kAcc = pushNode("cast", {RowValue::input(1)}, {accBind});
          const int vAcc = pushNode("cast", {RowValue::input(2)}, {accBind});
          const int qh = pushNode("permute", {RowValue::node(qAcc)}, {lit(0), lit(2), lit(1), lit(3)});
          const int khT = pushNode("permute", {RowValue::node(kAcc)}, {lit(0), lit(2), lit(3), lit(1)});
          const int vh = pushNode("permute", {RowValue::node(vAcc)}, {lit(0), lit(2), lit(1), lit(3)});
          const int rawScores =
              pushNode("matmul", {RowValue::node(qh), RowValue::node(khT)}, {lit(0), lit(0), lit(0)},
                       {ArgBinding::literal(1.0)});
          int scores = pushNode("mul_scalar", {RowValue::node(rawScores)}, {}, {ArgBinding::literal(scaleVal)});

          const int sAt = pushNode("size_at", {RowValue::input(0)}, {lit(1)});
          const int zero64 = pushNode("subtract", {RowValue::node(sAt), RowValue::node(sAt)});
          const int one64 = pushNode("divide", {RowValue::node(sAt), RowValue::node(sAt)});
          const int two64 = pushNode("add", {RowValue::node(one64), RowValue::node(one64)});
          const int winRaw = pushNode("fill", {RowValue::node(one64)}, {lit(windowSize)});
          const int win64 = pushNode("cast", {RowValue::node(winRaw)}, {int64Bind});
          const int halfWin = pushNode("divide", {RowValue::node(win64), RowValue::node(two64)});
          const int shiftRaw = pushNode("fill", {RowValue::node(one64)}, {lit(shiftSize > 0 ? shiftSize : 0)});
          const int shift64 = pushNode("cast", {RowValue::node(shiftRaw)}, {int64Bind});
          const int sRange = pushNode("range", {RowValue::node(zero64), RowValue::node(sAt), RowValue::node(one64)});
          if (biasPresent) {
            const int biasAcc = pushNode("cast", {RowValue::input(3)}, {accBind});
            const int sMod = pushNode("mod", {RowValue::node(sRange), RowValue::node(win64)});
            const int biasQ = pushNode("gather", {RowValue::node(biasAcc), RowValue::node(sMod)}, {lit(1)}, {}, {keepFalse});
            const int biasQK = pushNode("gather", {RowValue::node(biasQ), RowValue::node(sMod)}, {lit(2)}, {}, {keepFalse});
            const int bias4 = pushNode("reshape", {RowValue::node(biasQK)}, {lit(1), lit(H), lit(S), lit(S)});
            scores = pushNode("add", {RowValue::node(scores), RowValue::node(bias4)});
          }
          if (maskPresent) {
            const int mAcc = pushNode("cast", {RowValue::input(4)}, {accBind});
            const int m4u = pushNode("reshape", {RowValue::node(mAcc)}, {lit(B), lit(1), lit(S), lit(S)});
            const int m4 = (H == 1) ? m4u : pushNode("tile", {RowValue::node(m4u)}, {lit(1), lit(H), lit(1), lit(1)});
            const int threshT = pushNode("fill_as", {RowValue::node(m4)}, {}, {ArgBinding::literal(maskThresh)});
            const int isMasked =
                pushNode(T == DataType::HALF ? "less_equal" : "less", {RowValue::node(m4), RowValue::node(threshT)});
            const int negInfT = pushNode("fill_as", {RowValue::node(scores)}, {}, {ArgBinding::literal(negInf)});
            scores = pushNode("select", {RowValue::node(isMasked), RowValue::node(negInfT), RowValue::node(scores)});
          }
          const int shiftedQ =
              pushNode("mod", {RowValue::node(pushNode("add", {RowValue::node(sRange), RowValue::node(shift64)})),
                               RowValue::node(sAt)});
          const int winLo = pushNode("subtract", {RowValue::node(shiftedQ), RowValue::node(halfWin)});
          const int winHi =
              pushNode("add", {RowValue::node(pushNode("add", {RowValue::node(shiftedQ), RowValue::node(halfWin)})),
                               RowValue::node(one64)});
          const int qLoCol = pushNode("reshape", {RowValue::node(winLo)}, {lit(S), lit(1)});
          const int qHiCol = pushNode("reshape", {RowValue::node(winHi)}, {lit(S), lit(1)});
          const int qCenterCol = pushNode("reshape", {RowValue::node(shiftedQ)}, {lit(S), lit(1)});
          const int kRow = pushNode("reshape", {RowValue::node(sRange)}, {lit(1), lit(S)});
          const int geLo = pushNode("greater_equal", {RowValue::node(kRow), RowValue::node(qLoCol)});
          const int ltHi = pushNode("less", {RowValue::node(kRow), RowValue::node(qHiCol)});
          const int inWin2 = pushNode("boolean_and", {RowValue::node(geLo), RowValue::node(ltHi)});
          const int inWin4 =
              pushNode("tile", {RowValue::node(pushNode("reshape", {RowValue::node(inWin2)}, {lit(1), lit(1), lit(S), lit(S)}))},
                       {lit(B), lit(H), lit(1), lit(1)});
          const int isCenter2 = pushNode("equals", {RowValue::node(kRow), RowValue::node(qCenterCol)});
          const int isCenter4 = pushNode(
              "tile", {RowValue::node(pushNode("reshape", {RowValue::node(isCenter2)}, {lit(1), lit(1), lit(S), lit(S)}))},
              {lit(B), lit(H), lit(1), lit(1)});
          const int zeroScores = pushNode("zeros_as", {RowValue::node(scores)});
          const int centerOnly =
              pushNode("select", {RowValue::node(isCenter4), RowValue::node(scores), RowValue::node(zeroScores)});
          const int seedMax = pushNode("reduce_sum", {RowValue::node(centerOnly)}, {lit(3)}, {}, {keepTrue});
          const int seedTile = pushNode("tile", {RowValue::node(seedMax)}, {lit(1), lit(1), lit(1), lit(S)});
          const int scoresForMax =
              pushNode("select", {RowValue::node(inWin4), RowValue::node(scores), RowValue::node(seedTile)});
          const int maxInWin = pushNode("reduce_max", {RowValue::node(scoresForMax)}, {lit(3)}, {}, {keepTrue});
          const int diff = pushNode("subtract", {RowValue::node(scores), RowValue::node(maxInWin)});
          const int shifted = pushNode("select", {RowValue::node(inWin4), RowValue::node(diff), RowValue::node(zeroScores)});
          const int rawExps = pushNode("exp", {RowValue::node(shifted)});
          const int exps = pushNode("select", {RowValue::node(inWin4), RowValue::node(rawExps), RowValue::node(zeroScores)});
          const int sumExp = pushNode("reduce_sum", {RowValue::node(exps)}, {lit(3)}, {}, {keepTrue});
          const int probs = pushNode("divide", {RowValue::node(exps), RowValue::node(sumExp)});
          const int outHeads =
              pushNode("matmul", {RowValue::node(probs), RowValue::node(vh)}, {lit(0), lit(0), lit(0)},
                       {ArgBinding::literal(1.0)});
          const int outSeq = pushNode("permute", {RowValue::node(outHeads)}, {lit(0), lit(2), lit(1), lit(3)});
          nodes.push_back(RowGraphNode{"cast", {RowValue::node(outSeq)}, RowValue::output(0),
                                       {lit(static_cast<LongType>(T))}, {}, {}});
          if (s.outputs.size() == 2) {
            nodes.push_back(RowGraphNode{"cast", {RowValue::node(probs)}, RowValue::output(1),
                                         {lit(static_cast<LongType>(T))}, {}, {}});
          }
          describeRowGraph(d, row, graph);
          return true;
        }
      }
    }
  }

  // mergeadd with BOOL or mixed inputs; mergeavg with non-floating or mixed inputs (ADR-0131 VALUE inputs).
  if ((row->name == "mergeadd" || row->name == "mergeavg") && s.inputs.size() >= 2 && s.outputs.size() == 1 &&
      s.dArgs.empty() && s.sArgs.empty()) {
    const DataType outT = s.outputs[0].type;
    const bool validOut =
        row->name == "mergeavg"
            ? isPlainFloat(outT)
            : (!DataTypeUtils::isS(outT) && outT != DataType::FLOAT8 && outT != DataType::FLOAT8_E5M2 &&
               outT != DataType::UNKNOWN);
    bool anyString = false;
    bool needsWrap = (row->name == "mergeadd" && outT == DataType::BOOL);
    for (const SlotOperand& in : s.inputs) {
      if (DataTypeUtils::isS(in.type) || in.type == DataType::UNKNOWN) anyString = true;
      if (in.type != outT) needsWrap = true;
    }
    if (validOut && !anyString && needsWrap) {
      const DataType computeT = (outT == DataType::BOOL) ? DataType::INT32 : outT;
      RowGraph graph;
      graph.opLabel = row->name.c_str();
      graph.realInputs = static_cast<int>(s.inputs.size());
      graph.realOutputs = 1;
      graph.rank = -1;
      auto& nodes = graph.nodes;
      std::vector<RowValue> ins;
      ins.reserve(s.inputs.size());
      for (size_t i = 0; i < s.inputs.size(); ++i) {
        if (s.inputs[i].type != computeT) {
          const int id = static_cast<int>(nodes.size());
          nodes.push_back(RowGraphNode{"cast", {RowValue::input(static_cast<int>(i))}, RowValue::node(id),
                                       {lit(static_cast<LongType>(computeT))}, {}, {}});
          ins.push_back(RowValue::node(id));
        } else {
          ins.push_back(RowValue::input(static_cast<int>(i)));
        }
      }
      const int callId = static_cast<int>(nodes.size());
      nodes.push_back(RowGraphNode{row->name, std::move(ins),
                                   (outT == computeT) ? RowValue::output(0) : RowValue::node(callId), {}, {}, {}});
      if (outT != computeT) {
        nodes.push_back(RowGraphNode{"cast", {RowValue::node(callId)}, RowValue::output(0),
                                     {lit(static_cast<LongType>(outT))}, {}, {}});
      }
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // batched_gemm_bp for arbitrary batch size B >= 3 (static RowGraphs cover B=1 and B=2).
  if (row->name == "batched_gemm_bp" && s.inputs.size() >= 11 && (s.inputs.size() - 2) % 3 == 0 &&
      s.iArgs.size() >= 2 && s.dArgs.empty() && s.sArgs.empty()) {
    const int B = static_cast<int>((s.inputs.size() - 2) / 3);
    if (s.outputs.size() == static_cast<size_t>(2 + 2 * B)) {
      const bool transA = s.iArgs[0] != 0;
      const bool transB = s.iArgs[1] != 0;
      const SlotOperand& alphaOp = s.inputs[0];
      const SlotOperand& betaOp = s.inputs[1];
      const bool alphaIsVec = !alphaOp.empty() && alphaOp.shape.size() == 1 && alphaOp.shape[0] == B;
      const bool alphaIsScalar = !alphaOp.empty() && alphaOp.elements() == 1 && !alphaIsVec;
      const bool betaOk = betaOp.empty() || betaOp.shape.empty() ||
                          (betaOp.shape.size() == 1 && (betaOp.shape[0] == 1 || betaOp.shape[0] == B));
      const DataType matType = s.inputs[2].type;
      bool valid = (alphaIsVec || alphaIsScalar) && betaOk && isPlainFloat(matType) &&
                   s.outputs[0].type == alphaOp.type && s.outputs[1].type == betaOp.type;
      for (int i = 0; valid && i < B; ++i) {
        const auto& a = s.inputs[static_cast<size_t>(2 + i)];
        const auto& b = s.inputs[static_cast<size_t>(2 + B + i)];
        const auto& dc = s.inputs[static_cast<size_t>(2 + 2 * B + i)];
        const auto& dA = s.outputs[static_cast<size_t>(2 + i)];
        const auto& dB = s.outputs[static_cast<size_t>(2 + B + i)];
        if (a.shape.size() != 2 || b.shape.size() != 2 || dc.shape.size() != 2 ||
            a.type != matType || b.type != matType || dc.type != matType ||
            dA.type != matType || dB.type != matType) {
          valid = false;
          break;
        }
        const LongType m = transA ? a.shape[1] : a.shape[0];
        const LongType k = transA ? a.shape[0] : a.shape[1];
        const LongType kB = transB ? b.shape[1] : b.shape[0];
        const LongType n = transB ? b.shape[0] : b.shape[1];
        if (k != kB || dc.shape[0] != m || dc.shape[1] != n || m <= 0 || k <= 0 || n <= 0) valid = false;
      }
      if (valid) {
        RowGraph graph;
        graph.opLabel = "batched_gemm_bp";
        graph.realInputs = 2 + 3 * B;
        graph.realOutputs = 2 + 2 * B;
        graph.rank = 2;
        graph.inputRanks.reserve(static_cast<size_t>(graph.realInputs));
        graph.inputRanks.push_back(static_cast<int>(alphaOp.shape.size()));
        graph.inputRanks.push_back(static_cast<int>(betaOp.shape.size()));
        for (int i = 0; i < 3 * B; ++i) graph.inputRanks.push_back(2);
        auto& nodes = graph.nodes;
        auto emit = [&](const char* op, std::vector<RowValue> ins, RowValue res,
                        std::vector<ArgBinding> iArgs = {}, std::vector<ArgBinding> tArgs = {},
                        std::vector<ArgBinding> bArgs = {}) -> RowValue {
          const int idx = static_cast<int>(nodes.size());
          if (res.kind == RowValue::Kind::NODE) res = RowValue::node(idx);
          nodes.push_back(RowGraphNode{op, std::move(ins), res, std::move(iArgs), std::move(tArgs), std::move(bArgs)});
          return res;
        };
        auto transIArgs = [&](bool tL, bool tR) -> std::vector<ArgBinding> {
          return {lit(static_cast<LongType>(tL ? 1 : 0)), lit(static_cast<LongType>(tR ? 1 : 0)), lit(0)};
        };
        const ArgBinding alphaScalar = ArgBinding::inputScalar(0);
        std::vector<RowValue> sums(static_cast<size_t>(B));
        for (int i = 0; i < B; ++i) {
          const RowValue a = RowValue::input(2 + i);
          const RowValue b = RowValue::input(2 + B + i);
          const RowValue dc = RowValue::input(2 + 2 * B + i);
          const RowValue dAOut = RowValue::output(2 + i);
          const RowValue dBOut = RowValue::output(2 + B + i);
          if (alphaIsScalar) {
            if (!transA)
              emit("matmul", {dc, b}, dAOut, transIArgs(false, !transB), {alphaScalar});
            else
              emit("matmul", {b, dc}, dAOut, transIArgs(transB, true), {alphaScalar});
            if (!transB)
              emit("matmul", {a, dc}, dBOut, transIArgs(!transA, false), {alphaScalar});
            else
              emit("matmul", {dc, a}, dBOut, transIArgs(true, transA), {alphaScalar});
          } else {
            const RowValue aSlice = emit("slice", {RowValue::input(0)}, RowValue::node(0), {lit(i), lit(1)});
            const RowValue aCast = emit("cast", {aSlice}, RowValue::node(0), {ArgBinding::typeOfOutput(2 + i)});
            const RowValue rawA = !transA
                                      ? emit("matmul", {dc, b}, RowValue::node(0), transIArgs(false, !transB),
                                             {ArgBinding::literal(1.0)})
                                      : emit("matmul", {b, dc}, RowValue::node(0), transIArgs(transB, true),
                                             {ArgBinding::literal(1.0)});
            emit("multiply", {rawA, aCast}, dAOut);
            const RowValue rawB = !transB
                                      ? emit("matmul", {a, dc}, RowValue::node(0), transIArgs(!transA, false),
                                             {ArgBinding::literal(1.0)})
                                      : emit("matmul", {dc, a}, RowValue::node(0), transIArgs(true, transA),
                                             {ArgBinding::literal(1.0)});
            emit("multiply", {rawB, aCast}, dBOut);
          }
          const RowValue prod =
              emit("matmul", {a, b}, RowValue::node(0), transIArgs(transA, transB), {ArgBinding::literal(1.0)});
          const RowValue mul = emit("multiply", {prod, dc}, RowValue::node(0));
          sums[static_cast<size_t>(i)] =
              emit("reduce_sum", {mul}, RowValue::node(0), {lit(0), lit(1)}, {}, {ArgBinding::literalBoolArg(false)});
        }
        if (alphaIsScalar) {
          RowValue total = sums[0];
          for (int i = 1; i < B; ++i) total = emit("add", {total, sums[static_cast<size_t>(i)]}, RowValue::node(0));
          if (!s.outputs[0].shape.empty()) {
            total = emit("reshape", {total}, RowValue::node(0), {ArgBinding::dimsOfOutput(0)});
          }
          emit("cast", {total}, RowValue::output(0), {ArgBinding::typeOfOutput(0)});
        } else {
          std::vector<RowValue> pieces;
          pieces.reserve(static_cast<size_t>(B));
          for (int i = 0; i < B; ++i) {
            pieces.push_back(emit("reshape", {sums[static_cast<size_t>(i)]}, RowValue::node(0), {lit(1)}));
          }
          const RowValue cat = emit("concat", std::move(pieces), RowValue::node(0), {lit(0)});
          emit("cast", {cat}, RowValue::output(0), {ArgBinding::typeOfOutput(0)});
        }
        emit("zeros_as", {RowValue::input(1)}, RowValue::output(1));
        describeRowGraph(d, row, graph);
        return true;
      }
    }
  }

  // crelu_bp with mixed input/gradient/output types (generic/nn/activations/crelu.cpp:113-155):
  // native casts input 0 to gradO's float type, computes the difference in gradO's type, and casts to output.
  if (row->name == "crelu_bp" && s.inputs.size() == 2 && s.outputs.size() == 1 &&
      s.dArgs.empty() && s.sArgs.empty()) {
    const DataType inT = s.inputs[0].type;
    const DataType gradT = s.inputs[1].type;
    const DataType outT = s.outputs[0].type;
    const bool inAllowed = isPlainFloat(inT) || DataTypeUtils::isZ(inT) || inT == DataType::BOOL;
    if ((inT != gradT || outT != gradT) && inAllowed && isPlainFloat(gradT) && isPlainFloat(outT) &&
        !s.inputs[0].shape.empty() && s.inputs[0].shape.size() == s.inputs[1].shape.size() &&
        s.outputs[0].shape == s.inputs[0].shape) {
      RowGraph graph;
      graph.opLabel = "crelu_bp";
      graph.realInputs = 2;
      graph.realOutputs = 1;
      graph.rank = -1;
      auto& nodes = graph.nodes;
      RowValue xVal = RowValue::input(0);
      if (inT != gradT) {
        const int id = static_cast<int>(nodes.size());
        nodes.push_back(RowGraphNode{"cast", {xVal}, RowValue::node(id), {lit(static_cast<LongType>(gradT))}, {}, {}});
        xVal = RowValue::node(id);
      }
      const int bpId = static_cast<int>(nodes.size());
      nodes.push_back(RowGraphNode{"crelu_bp", {xVal, RowValue::input(1)},
                                   (outT == gradT) ? RowValue::output(0) : RowValue::node(bpId), {}, {}, {}});
      if (outT != gradT) {
        nodes.push_back(RowGraphNode{"cast", {RowValue::node(bpId)}, RowValue::output(0),
                                     {lit(static_cast<LongType>(outT))}, {}, {}});
      }
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // dual_rope with a floating scalar position input (generic/nn/dual_rope.cpp:62-78):
  // native truncates the scalar position to INT64 before computing angles.
  if (row->name == "dual_rope" && s.inputs.size() == 2 && s.outputs.size() == 1 &&
      s.dArgs.empty() && s.sArgs.empty()) {
    const DataType xT = s.inputs[0].type;
    const DataType posT = s.inputs[1].type;
    const DataType outT = s.outputs[0].type;
    if (DataTypeUtils::isR(posT) && isPlainFloat(xT) && outT == xT &&
        s.inputs[0].shape.size() == 4 && s.inputs[1].shape.empty()) {
      RowGraph graph;
      graph.opLabel = "dual_rope";
      graph.realInputs = 2;
      graph.realOutputs = 1;
      graph.rank = -1;
      graph.anyRankInputs = {1};
      auto& nodes = graph.nodes;
      nodes.push_back(RowGraphNode{"cast", {RowValue::input(1)}, RowValue::node(0),
                                   {lit(static_cast<LongType>(DataType::INT64))}, {}, {}});
      std::vector<ArgBinding> iBindings;
      iBindings.reserve(s.iArgs.size());
      for (LongType v : s.iArgs) iBindings.push_back(lit(v));
      std::vector<ArgBinding> tBindings;
      tBindings.reserve(s.tArgs.size());
      for (double v : s.tArgs) tBindings.push_back(ArgBinding::literal(v));
      nodes.push_back(RowGraphNode{"dual_rope", {RowValue::input(0), RowValue::node(0)}, RowValue::output(0),
                                   std::move(iBindings), std::move(tBindings), {}});
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // mergeadd_bp / mergeavg_bp / mergemax_bp with mixed/non-floating inputs or mixed outputs (merge_*.cpp).
  if ((row->name == "mergeadd_bp" || row->name == "mergeavg_bp" || row->name == "mergemax_bp") &&
      s.outputs.size() >= 1 && s.inputs.size() == s.outputs.size() + 1 && s.dArgs.empty() && s.sArgs.empty()) {
    const size_t n = s.outputs.size();
    const DataType gradT = s.inputs[n].type;
    bool uniformPlainFloat = isPlainFloat(gradT) && n >= 2;
    bool allOutPlainFloat = true;
    bool anyString = DataTypeUtils::isS(gradT);
    for (size_t i = 0; i < n; ++i) {
      if (DataTypeUtils::isS(s.inputs[i].type) || DataTypeUtils::isS(s.outputs[i].type)) anyString = true;
      allOutPlainFloat = allOutPlainFloat && isPlainFloat(s.outputs[i].type);
      uniformPlainFloat = uniformPlainFloat && s.inputs[i].type == gradT && s.outputs[i].type == gradT;
    }
    if (!anyString && !uniformPlainFloat) {
      if (row->name == "mergeadd_bp" || (row->name == "mergemax_bp" && n == 1)) {
        bool allOutValid = true;
        for (const SlotOperand& out : s.outputs) {
          if (out.type == DataType::UNKNOWN || out.type == DataType::FLOAT8 || out.type == DataType::FLOAT8_E5M2)
            allOutValid = false;
        }
        if (allOutValid) {
          RowGraph graph;
          graph.opLabel = "mergeadd_bp";
          graph.realInputs = static_cast<int>(n + 1);
          graph.realOutputs = static_cast<int>(n);
          graph.rank = -1;
          for (size_t i = 0; i < n; ++i) {
            graph.nodes.push_back(RowGraphNode{"cast", {RowValue::input(static_cast<int>(n))},
                                               RowValue::output(static_cast<int>(i)),
                                               {lit(static_cast<LongType>(s.outputs[i].type))}, {}, {}});
          }
          describeRowGraph(d, row, graph);
          return true;
        }
      } else if (row->name == "mergeavg_bp" && allOutPlainFloat) {
        std::vector<DataType> dts;
        dts.push_back(DataTypeUtils::pickFloatingType(gradT));
        for (const SlotOperand& out : s.outputs) dts.push_back(out.type);
        const DataType computeT = joinPlainFloatTypes(dts);
        RowGraph graph;
        graph.opLabel = "mergeavg_bp";
        graph.realInputs = static_cast<int>(n + 1);
        graph.realOutputs = static_cast<int>(n);
        graph.rank = -1;
        auto& nodes = graph.nodes;
        RowValue gVal = RowValue::input(static_cast<int>(n));
        if (gradT != computeT) {
          const int id = static_cast<int>(nodes.size());
          nodes.push_back(RowGraphNode{"cast", {gVal}, RowValue::node(id),
                                       {lit(static_cast<LongType>(computeT))}, {}, {}});
          gVal = RowValue::node(id);
        }
        const int shareId = static_cast<int>(nodes.size());
        nodes.push_back(RowGraphNode{"scalar/Divide", {gVal}, RowValue::node(shareId), {},
                                     {ArgBinding::literal(static_cast<double>(n))}, {}});
        const RowValue share = RowValue::node(shareId);
        for (size_t i = 0; i < n; ++i) {
          nodes.push_back(RowGraphNode{"cast", {share}, RowValue::output(static_cast<int>(i)),
                                       {lit(static_cast<LongType>(s.outputs[i].type))}, {}, {}});
        }
        describeRowGraph(d, row, graph);
        return true;
      } else if (row->name == "mergemax_bp" && n >= 2 && allOutPlainFloat) {
        // Two-pass routing (merge_max.cpp:118-145): exact max winner index in Pass 1, then route grad in computeT.
        bool allFwdSame = true;
        bool allFwdPlainFloat = true;
        bool allFwdInt = true;
        const DataType fwd0 = s.inputs[0].type;
        for (size_t i = 0; i < n; ++i) {
          const DataType t = s.inputs[i].type;
          if (t != fwd0) allFwdSame = false;
          if (!isPlainFloat(t)) allFwdPlainFloat = false;
          if (!DataTypeUtils::isZ(t)) allFwdInt = false;
        }
        DataType cmpT = DataType::DOUBLE;
        if (allFwdSame && (isPlainFloat(fwd0) || DataTypeUtils::isZ(fwd0))) {
          cmpT = fwd0;
        } else if (allFwdPlainFloat) {
          std::vector<DataType> fts;
          for (size_t i = 0; i < n; ++i) fts.push_back(s.inputs[i].type);
          cmpT = joinPlainFloatTypes(fts);
        } else if (allFwdInt) {
          cmpT = DataType::INT64;
        }
        std::vector<DataType> gdts = {gradT};
        for (const SlotOperand& out : s.outputs) gdts.push_back(out.type);
        const DataType computeT = joinPlainFloatTypes(gdts);
        RowGraph graph;
        graph.opLabel = "mergemax_bp";
        graph.realInputs = static_cast<int>(n + 1);
        graph.realOutputs = static_cast<int>(n);
        graph.rank = -1;
        auto& nodes = graph.nodes;
        auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                        std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
          const int id = static_cast<int>(nodes.size());
          nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                       std::move(tArgs), std::move(bArgs)});
          return RowValue::node(id);
        };
        std::vector<RowValue> cmpIns;
        cmpIns.reserve(n);
        for (size_t i = 0; i < n; ++i) {
          if (s.inputs[i].type != cmpT) {
            cmpIns.push_back(emit("cast", {RowValue::input(static_cast<int>(i))},
                                  {lit(static_cast<LongType>(cmpT))}));
          } else {
            cmpIns.push_back(RowValue::input(static_cast<int>(i)));
          }
        }
        const RowValue winners = emit("mergemaxindex", std::move(cmpIns));
        const RowValue gVal = (gradT == computeT)
                                  ? RowValue::input(static_cast<int>(n))
                                  : emit("cast", {RowValue::input(static_cast<int>(n))},
                                         {lit(static_cast<LongType>(computeT))});
        const RowValue zeros = emit("zeros_as", {gVal});
        const RowValue zIdx = emit("zeros_as", {winners});
        for (size_t i = 0; i < n; ++i) {
          const RowValue idxConst = emit("set_scalar", {zIdx}, {}, {ArgBinding::literal(static_cast<double>(i))});
          const RowValue mask = emit("equals", {winners, idxConst});
          if (s.outputs[i].type == computeT) {
            nodes.push_back(RowGraphNode{"Where", {mask, gVal, zeros}, RowValue::output(static_cast<int>(i)), {}, {}, {}});
          } else {
            const RowValue routed = emit("Where", {mask, gVal, zeros});
            nodes.push_back(RowGraphNode{"cast", {routed}, RowValue::output(static_cast<int>(i)),
                                         {lit(static_cast<LongType>(s.outputs[i].type))}, {}, {}});
          }
        }
        describeRowGraph(d, row, graph);
        return true;
      }
    }
  }

  // maximum_bp / minimum_bp / Pow_bp with mixed float or non-floating operands (WidenedGradientOperands).
  if ((row->name == "maximum_bp" || row->name == "minimum_bp" || row->name == "Pow_bp") &&
      s.inputs.size() == 3 && s.outputs.size() == 2 && isPlainFloat(s.outputs[0].type) &&
      isPlainFloat(s.outputs[1].type) && s.dArgs.empty() && s.sArgs.empty()) {
    const DataType t0 = s.inputs[0].type;
    const DataType t1 = s.inputs[1].type;
    const DataType t2 = s.inputs[2].type;
    const DataType o0 = s.outputs[0].type;
    const DataType o1 = s.outputs[1].type;
    const bool anyString = DataTypeUtils::isS(t0) || DataTypeUtils::isS(t1) || DataTypeUtils::isS(t2);
    const bool alreadyDirect =
        row->name == "Pow_bp"
            ? (isPlainFloat(t0) && isPlainFloat(t1) && isPlainFloat(t2) && o0 == t0 && o1 == t1)
            : (isPlainFloat(t0) && t0 == t1 && t0 == t2 && t0 == o0 && t0 == o1);
    if (!anyString && !alreadyDirect) {
      const DataType joinT =
          joinPlainFloatTypes({t0, t1, t2, o0, o1}, /*promoteInt32WithFloat32=*/row->name != "Pow_bp");
      RowGraph graph;
      graph.opLabel = row->name.c_str();
      graph.realInputs = 3;
      graph.realOutputs = 2;
      graph.rank = -1;
      graph.anyRankInputs = {1, 2};
      auto& nodes = graph.nodes;
      std::vector<RowValue> ins;
      for (int i = 0; i < 3; ++i) {
        if (s.inputs[static_cast<size_t>(i)].type != joinT) {
          const int id = static_cast<int>(nodes.size());
          nodes.push_back(RowGraphNode{"cast", {RowValue::input(i)}, RowValue::node(id),
                                       {lit(static_cast<LongType>(joinT))}, {}, {}});
          ins.push_back(RowValue::node(id));
        } else {
          ins.push_back(RowValue::input(i));
        }
      }
      const int callId = static_cast<int>(nodes.size());
      RowGraphNode call{row->name,
                        std::move(ins),
                        (o0 == joinT) ? RowValue::output(0) : RowValue::node(callId),
                        {},
                        {},
                        {}};
      call.moreResults.push_back((o1 == joinT) ? RowValue::output(1) : RowValue::nodeResult(callId, 1));
      nodes.push_back(std::move(call));
      if (o0 != joinT) {
        nodes.push_back(RowGraphNode{"cast", {RowValue::node(callId)}, RowValue::output(0),
                                     {lit(static_cast<LongType>(o0))}, {}, {}});
      }
      if (o1 != joinT) {
        nodes.push_back(RowGraphNode{"cast", {RowValue::nodeResult(callId, 1)}, RowValue::output(1),
                                     {lit(static_cast<LongType>(o1))}, {}, {}});
      }
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // tile_bp / tile_to_shape_bp with mixed/non-floating operands or rank > 4 (tile.cpp:128-173, tile_to_shape.cpp:78-96).
  if ((row->name == "tile_bp" || row->name == "tile_to_shape_bp") && s.inputs.size() == 2 && s.outputs.size() == 1 &&
      isPlainFloat(s.outputs[0].type) && !DataTypeUtils::isS(s.inputs[1].type) && s.dArgs.empty() && s.sArgs.empty()) {
    const auto& xShape = s.inputs[0].shape;
    const auto& gShape = s.inputs[1].shape;
    const int rank = static_cast<int>(xShape.size());
    const bool alreadyUniform = isPlainFloat(s.inputs[0].type) && s.inputs[0].type == s.inputs[1].type &&
                                s.inputs[0].type == s.outputs[0].type && rank >= 1 && rank <= 4;
    if (!alreadyUniform && rank >= 1 && static_cast<int>(gShape.size()) == rank && s.inputs[0].elements() > 0) {
      const bool repsFromIArgs = (row->name == "tile_bp");
      bool validExtents = !repsFromIArgs || static_cast<int>(s.iArgs.size()) == rank;
      for (int ax = 0; validExtents && ax < rank; ++ax) {
        const size_t u = static_cast<size_t>(ax);
        if (repsFromIArgs) {
          validExtents = (xShape[u] > 0 && s.iArgs[u] > 0 && gShape[u] == xShape[u] * s.iArgs[u]);
        } else {
          validExtents = (xShape[u] == 1 || xShape[u] == gShape[u]) && gShape[u] > 0;
        }
      }
      if (validExtents) {
        const DataType joinT = joinPlainFloatTypes({s.inputs[1].type, s.outputs[0].type});
        RowGraph graph;
        graph.opLabel = row->name.c_str();
        graph.realInputs = 2;
        graph.realOutputs = 1;
        graph.rank = rank;
        auto& nodes = graph.nodes;
        RowValue gVal = RowValue::input(1);
        if (s.inputs[1].type != joinT) {
          const int id = static_cast<int>(nodes.size());
          nodes.push_back(RowGraphNode{"cast", {gVal}, RowValue::node(id),
                                       {lit(static_cast<LongType>(joinT))}, {}, {}});
          gVal = RowValue::node(id);
        }
        std::vector<ArgBinding> split;
        std::vector<ArgBinding> repeatAxes;
        for (int ax = 0; ax < rank; ++ax) {
          const size_t u = static_cast<size_t>(ax);
          split.push_back(lit(gShape[u] / xShape[u]));
          split.push_back(lit(xShape[u]));
          repeatAxes.push_back(lit(2 * ax));
        }
        const int tilesId = static_cast<int>(nodes.size());
        nodes.push_back(RowGraphNode{"reshape", {gVal}, RowValue::node(tilesId), std::move(split), {}, {}});
        const int sumId = static_cast<int>(nodes.size());
        const bool needOutCast = (s.outputs[0].type != joinT);
        nodes.push_back(RowGraphNode{"reduce_sum", {RowValue::node(tilesId)},
                                     needOutCast ? RowValue::node(sumId) : RowValue::output(0),
                                     std::move(repeatAxes), {}, {ArgBinding::literalBoolArg(false)}});
        if (needOutCast) {
          nodes.push_back(RowGraphNode{"cast", {RowValue::node(sumId)}, RowValue::output(0),
                                       {lit(static_cast<LongType>(s.outputs[0].type))}, {}, {}});
        }
        describeRowGraph(d, row, graph);
        return true;
      }
    }
  }

  // concat_bp with mixed/non-floating operands, rank > 4, or > 3 forward inputs (concat.cpp:499-551).
  if (row->name == "concat_bp" && s.outputs.size() >= 1 && s.dArgs.empty() && s.sArgs.empty()) {
    const bool axisTensor = !s.bArgs.empty() && s.bArgs[0] != 0;
    const size_t numOrig = s.outputs.size();
    const size_t expectedIns = numOrig + 1 + (axisTensor ? 1 : 0);
    if (s.inputs.size() == expectedIns) {
      const SlotOperand& grad = s.inputs[numOrig];
      const int rank = static_cast<int>(grad.shape.size());
      bool allOutPlainFloat = true;
      bool uniformPlainFloat = isPlainFloat(grad.type) && rank >= 1 && rank <= 4 && numOrig <= 3;
      for (size_t i = 0; i < numOrig; ++i) {
        allOutPlainFloat = allOutPlainFloat && isPlainFloat(s.outputs[i].type);
        uniformPlainFloat = uniformPlainFloat && s.inputs[i].type == grad.type && s.outputs[i].type == grad.type;
      }
      if (allOutPlainFloat && !DataTypeUtils::isS(grad.type) &&
          (!uniformPlainFloat || (axisTensor && numOrig != 2)) && rank >= 1) {
        LongType axis = 0;
        bool hasAxis = false;
        if (!axisTensor && !s.iArgs.empty()) {
          axis = s.iArgs[0];
          hasAxis = true;
        } else if (axisTensor && s.inputs[numOrig + 1].valuesKnown && !s.inputs[numOrig + 1].values.empty()) {
          axis = static_cast<LongType>(s.inputs[numOrig + 1].values[0]);
          hasAxis = true;
        }
        if (hasAxis) {
          if (axis < 0) axis += rank;
          bool valid = axis >= 0 && axis < rank;
          for (int ax = 0; valid && ax < rank; ++ax) {
            const size_t u = static_cast<size_t>(ax);
            if (ax == axis) {
              LongType sum = 0;
              for (size_t i = 0; i < numOrig; ++i) {
                if (static_cast<int>(s.inputs[i].shape.size()) != rank || s.inputs[i].shape[u] < 0) {
                  valid = false;
                  break;
                }
                sum += s.inputs[i].shape[u];
              }
              if (sum != grad.shape[u]) valid = false;
            } else {
              for (size_t i = 0; i < numOrig; ++i) {
                if (static_cast<int>(s.inputs[i].shape.size()) != rank || s.inputs[i].shape[u] != grad.shape[u]) {
                  valid = false;
                  break;
                }
              }
            }
          }
          if (valid) {
            RowGraph graph;
            graph.opLabel = "concat_bp";
            graph.realInputs = static_cast<int>(expectedIns);
            graph.realOutputs = static_cast<int>(numOrig);
            graph.rank = -1;
            if (axisTensor) graph.anyRankInputs = {static_cast<int>(numOrig + 1)};
            auto& nodes = graph.nodes;
            LongType offset = 0;
            for (size_t i = 0; i < numOrig; ++i) {
              std::vector<ArgBinding> sliceArgs;
              sliceArgs.reserve(static_cast<size_t>(2 * rank));
              for (int ax = 0; ax < rank; ++ax) sliceArgs.push_back(lit(ax == axis ? offset : 0));
              for (int ax = 0; ax < rank; ++ax) sliceArgs.push_back(lit(s.inputs[i].shape[static_cast<size_t>(ax)]));
              offset += s.inputs[i].shape[static_cast<size_t>(axis)];
              const bool needCast = (s.outputs[i].type != grad.type);
              const int sliceId = static_cast<int>(nodes.size());
              nodes.push_back(RowGraphNode{"slice", {RowValue::input(static_cast<int>(numOrig))},
                                           needCast ? RowValue::node(sliceId) : RowValue::output(static_cast<int>(i)),
                                           std::move(sliceArgs), {}, {}});
              if (needCast) {
                nodes.push_back(RowGraphNode{"cast", {RowValue::node(sliceId)}, RowValue::output(static_cast<int>(i)),
                                             {lit(static_cast<LongType>(s.outputs[i].type))}, {}, {}});
              }
            }
            describeRowGraph(d, row, graph);
            return true;
          }
        }
      }
    }
  }

  // standardize_bp (mixed/integer), clipbynorm / clipbyavgnorm (3-arg axes operand or non-float),
  // clipbynorm_bp / clipbyavgnorm_bp (mixed/integer or 4-arg axes operand).
  if ((row->name == "standardize_bp" || row->name == "clipbynorm" || row->name == "clipbynorm_bp" ||
       row->name == "clipbyavgnorm" || row->name == "clipbyavgnorm_bp") &&
      row->composite != nullptr && !s.inputs.empty() && s.outputs.size() == 1 && isPlainFloat(s.outputs[0].type) &&
      s.inputs[0].elements() > 0 && s.dArgs.empty() && s.sArgs.empty()) {
    const bool isStd = (row->name == "standardize_bp");
    const bool isClipFwd = (row->name == "clipbynorm" || row->name == "clipbyavgnorm");
    const bool isClipBp = (row->name == "clipbynorm_bp" || row->name == "clipbyavgnorm_bp");
    const bool hasAxesTensor = (isClipFwd && s.inputs.size() == 3) || (isClipBp && s.inputs.size() == 4);
    const int axesTensorIdx = isClipFwd ? 2 : 3;
    const bool useClipOperand =
        !isStd && s.tArgs.empty() && ((isClipFwd && s.inputs.size() >= 2) || (isClipBp && s.inputs.size() >= 3));
    const size_t valueInputCount = isStd ? 2u : (isClipFwd ? (useClipOperand ? 2u : 1u) : (useClipOperand ? 3u : 2u));
    const bool arityOk = isStd ? (s.inputs.size() == 2)
                               : (isClipFwd ? (s.inputs.size() >= valueInputCount && s.inputs.size() <= 3)
                                            : (s.inputs.size() >= valueInputCount && s.inputs.size() <= 4));
    const bool altOk = !useClipOperand || !row->compositeAlternatives.empty();
    if (arityOk && altOk) {
      bool anyString = false;
      bool uniformOut = true;
      std::vector<DataType> dts = {s.outputs[0].type};
      for (size_t i = 0; i < valueInputCount; ++i) {
        if (DataTypeUtils::isS(s.inputs[i].type)) anyString = true;
        if (s.inputs[i].type != s.outputs[0].type) uniformOut = false;
        dts.push_back(s.inputs[i].type);
      }
      if (!anyString && (hasAxesTensor || !uniformOut)) {
        const DataType joinT = joinPlainFloatTypes(dts);
        const DataType accT = (joinT == DataType::DOUBLE) ? DataType::DOUBLE : DataType::FLOAT32;
        const RowGraph& baseGraph = useClipOperand ? *row->compositeAlternatives[0] : *row->composite;
        std::vector<int> castNode(valueInputCount, -1);
        int casts = 0;
        for (size_t i = 0; i < valueInputCount; ++i) {
          if (s.inputs[i].type != joinT) castNode[i] = casts++;
        }
        RowGraph graph = baseGraph;
        graph.realInputs = static_cast<int>(s.inputs.size());
        graph.anyRankInputs.clear();
        for (int idx = 1; idx < graph.realInputs; ++idx) graph.anyRankInputs.push_back(idx);
        graph.nodes.clear();
        graph.operandExtent = nullptr;
        for (size_t i = 0; i < valueInputCount; ++i) {
          if (castNode[i] < 0) continue;
          graph.nodes.push_back(RowGraphNode{"cast", {RowValue::input(static_cast<int>(i))},
                                             RowValue::node(castNode[i]), {lit(static_cast<LongType>(joinT))}, {}, {}});
        }
        auto moved = [&](RowValue v) {
          if (v.kind == RowValue::Kind::NODE) {
            v.index += casts;
            if (v.guardArgIndex >= 0) v.guardAltIndex += casts;
            return v;
          }
          if (v.kind == RowValue::Kind::INPUT) {
            const int idx = v.resolveInputIndex(s);
            if (idx >= 0 && static_cast<size_t>(idx) < castNode.size() && castNode[static_cast<size_t>(idx)] >= 0)
              return RowValue::node(castNode[static_cast<size_t>(idx)]);
          }
          return v;
        };
        const std::function<void(ArgBinding&)> rewriteBinding = [&](ArgBinding& b) {
          if (b.kind == ArgBinding::Kind::SHAPE && b.shapeValueNode >= 0) b.shapeValueNode += casts;
          if (b.kind == ArgBinding::Kind::DTYPE && !b.typeMaximum && b.typeCodec == nullptr) {
            b = lit(static_cast<LongType>(b.typeAccumulator ? accT : joinT));
            return;
          }
          if (b.kind == ArgBinding::Kind::AXIS_SET && hasAxesTensor && s.iArgs.empty()) {
            b.axisSource = AxisSetSource::valuesOfInput(axesTensorIdx, AxisSetSource::WhenEmpty::ALL_AXES);
          }
          for (ArgBinding& term : b.arithTerms) rewriteBinding(term);
        };
        const bool needOutCast = (s.outputs[0].type != joinT);
        RowValue finalResult = RowValue::output(0);
        for (const RowGraphNode& node : baseGraph.nodes) {
          RowGraphNode copy = node;
          const int nodeIdx = static_cast<int>(graph.nodes.size());
          for (RowValue& op : copy.operands) op = moved(op);
          if (copy.result.kind == RowValue::Kind::NODE) {
            copy.result.index += casts;
          } else if (copy.result.kind == RowValue::Kind::OUTPUT && copy.result.index == 0 && needOutCast) {
            copy.result = RowValue::node(nodeIdx);
            finalResult = RowValue::node(nodeIdx);
          }
          for (ArgBinding& b : copy.iArgs) rewriteBinding(b);
          for (ArgBinding& b : copy.storeCoords) rewriteBinding(b);
          graph.nodes.push_back(std::move(copy));
        }
        if (needOutCast) {
          graph.nodes.push_back(RowGraphNode{"cast", {finalResult}, RowValue::output(0),
                                             {lit(static_cast<LongType>(s.outputs[0].type))}, {}, {}});
        }
        describeRowGraph(d, row, graph);
        return true;
      }
    }
  }

  // fused_rope / rope with an output of another plain float type: native helpers stage the rotation in input 0's
  // storage type and convert once to the output's type (FusedLlmOpsLayoutTest.outputsOfAnotherTypeHoldTheStagedResult).
  if ((row->name == "fused_rope" || row->name == "rope") && !s.inputs.empty() && s.outputs.size() == 1 &&
      isPlainFloat(s.inputs[0].type) && isPlainFloat(s.outputs[0].type) &&
      s.inputs[0].type != s.outputs[0].type && s.dArgs.empty() && s.sArgs.empty()) {
    RowGraph graph;
    graph.opLabel = row->name.c_str();
    graph.realInputs = static_cast<int>(s.inputs.size());
    graph.realOutputs = 1;
    graph.rank = -1;
    for (int idx = 1; idx < graph.realInputs; ++idx) graph.anyRankInputs.push_back(idx);
    RowGraphNode call;
    call.rowName = row->name;
    for (int idx = 0; idx < graph.realInputs; ++idx) call.operands.push_back(RowValue::input(idx));
    call.result = RowValue::node(0);
    for (LongType v : s.iArgs) call.iArgs.push_back(lit(v));
    for (double v : s.tArgs) call.tArgs.push_back(ArgBinding::literal(v));
    graph.nodes.push_back(std::move(call));
    graph.nodes.push_back(RowGraphNode{"cast", {RowValue::node(0)}, RowValue::output(0),
                                       {lit(static_cast<LongType>(s.outputs[0].type))}, {}, {}});
    describeRowGraph(d, row, graph);
    return true;
  }

  // csr_segment_max / csr_segment_max_bp (sparse/csr_segment_max*.cpp).
  if ((row->name == "csr_segment_max" && s.inputs.size() == 3 && s.outputs.size() == 1) ||
      (row->name == "csr_segment_max_bp" && s.inputs.size() == 4 && s.outputs.size() == 1)) {
    const bool isBp = (row->name == "csr_segment_max_bp");
    const bool idxOk = DataTypeUtils::isZ(s.inputs[0].type) && DataTypeUtils::isZ(s.inputs[1].type);
    const bool xOk = s.inputs[2].shape.size() == 2 && isPlainFloat(s.inputs[2].type);
    const bool outOk = s.outputs[0].shape.size() == 2 && isPlainFloat(s.outputs[0].type);
    const bool gOk = !isBp || (s.inputs[3].shape.size() == 2 && isPlainFloat(s.inputs[3].type));
    if (idxOk && xOk && outOk && gOk && !s.iArgs.empty() && s.iArgs[0] > 0 && s.dArgs.empty() && s.sArgs.empty()) {
      const LongType rows = s.iArgs[0];
      const LongType nnz = s.inputs[0].elements();
      const LongType nNodes = s.inputs[2].shape[0];
      const LongType feats = s.inputs[2].shape[1];
      const DataType outT = s.outputs[0].type;
      if (nnz == 0) {
        d.kind = RowProgramKind::FILL;
        d.fill = FillContract{};
        d.fill.outputType = outT;
        d.fill.hasDefinedValue = true;
        d.fill.fillValue = 0.0;
        bindTypes(d, outT, outT);
        return true;
      }
      if (nnz > 0 && nNodes > 0 && feats > 0 && s.inputs[1].elements() == rows + 1) {
        const DataType workT = isBp ? joinPlainFloatTypes({s.inputs[2].type, s.inputs[3].type, outT})
                                    : joinPlainFloatTypes({s.inputs[2].type, outT});
        RowGraph graph;
        graph.opLabel = row->name.c_str();
        graph.realInputs = static_cast<int>(s.inputs.size());
        graph.realOutputs = 1;
        graph.rank = -1;
        for (int idx = 1; idx < graph.realInputs; ++idx) graph.anyRankInputs.push_back(idx);
        auto& nodes = graph.nodes;
        auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                        std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
          const int id = static_cast<int>(nodes.size());
          nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                       std::move(tArgs), std::move(bArgs)});
          return RowValue::node(id);
        };
        const ArgBinding dim0 = lit(0);
        const ArgBinding int64Arg = lit(static_cast<LongType>(DataType::INT64));
        const ArgBinding noCheck = ArgBinding::literalBoolArg(false);
        const RowValue col64 = (s.inputs[0].type == DataType::INT64)
                                   ? RowValue::input(0)
                                   : emit("cast", {RowValue::input(0)}, {int64Arg});
        const RowValue rp64 = (s.inputs[1].type == DataType::INT64)
                                  ? RowValue::input(1)
                                  : emit("cast", {RowValue::input(1)}, {int64Arg});
        const RowValue nnzAt = emit("size_at", {RowValue::input(0)}, {dim0});
        const RowValue rowsPlus1 = emit("size_at", {RowValue::input(1)}, {dim0});
        const RowValue one = emit("divide", {rowsPlus1, rowsPlus1});
        const RowValue zero = emit("subtract", {rowsPlus1, rowsPlus1});
        const RowValue nnzIota = emit("range", {zero, nnzAt, one});
        const RowValue onesRp = emit("cast", {emit("ones_as", {RowValue::input(1)})}, {int64Arg});
        const RowValue hist = emit("unsorted_segment_sum", {onesRp, rp64}, {lit(nnz + 1)});
        const RowValue scan = emit("cumsum", {hist}, {dim0, dim0});
        const RowValue rowIdAll = emit("subtract", {scan, one});
        const RowValue rowIds = emit("gather", {rowIdAll, nnzIota}, {dim0}, {}, {noCheck});
        const RowValue xVal = (s.inputs[2].type == workT)
                                  ? RowValue::input(2)
                                  : emit("cast", {RowValue::input(2)}, {lit(static_cast<LongType>(workT))});
        const RowValue xEdge = emit("gather", {xVal, col64}, {dim0}, {}, {noCheck});
        const RowValue segMax = emit("unsorted_segment_max", {xEdge, rowIds}, {lit(rows)});
        if (!isBp) {
          const RowValue rowsScalar = emit("subtract", {rowsPlus1, one});
          const RowValue rowIota = emit("range", {zero, rowsScalar, one});
          const RowValue nextIota = emit("add", {rowIota, one});
          const RowValue deg = emit("subtract", {emit("gather", {rp64, nextIota}, {dim0}, {}, {noCheck}),
                                                 emit("gather", {rp64, rowIota}, {dim0}, {}, {noCheck})});
          const RowValue hasEdge = emit("reshape", {emit("greater", {deg, zero})}, {lit(rows), lit(1)});
          const RowValue zeros = emit("zeros_as", {segMax});
          if (outT == workT) {
            nodes.push_back(RowGraphNode{"Where", {hasEdge, segMax, zeros}, RowValue::output(0), {}, {}, {}});
          } else {
            const RowValue masked = emit("Where", {hasEdge, segMax, zeros});
            nodes.push_back(RowGraphNode{"cast", {masked}, RowValue::output(0),
                                         {lit(static_cast<LongType>(outT))}, {}, {}});
          }
        } else {
          const RowValue gVal = (s.inputs[3].type == workT)
                                    ? RowValue::input(3)
                                    : emit("cast", {RowValue::input(3)}, {lit(static_cast<LongType>(workT))});
          const RowValue rowMaxEdge = emit("gather", {segMax, rowIds}, {dim0}, {}, {noCheck});
          const RowValue isMax = emit("equals", {xEdge, rowMaxEdge});
          const RowValue edgeIdx2d = emit("reshape", {nnzIota}, {lit(nnz), lit(1)});
          const RowValue zeroGrid = emit("cast", {emit("zeros_as", {xEdge})}, {int64Arg});
          const RowValue edgeIdxGrid = emit("add", {zeroGrid, edgeIdx2d});
          const RowValue hugeGrid = emit("set_scalar", {zeroGrid}, {}, {ArgBinding::literal(static_cast<double>(nnz))});
          const RowValue candIdx = emit("Where", {isMax, edgeIdxGrid, hugeGrid});
          const RowValue winEdgeRow = emit("unsorted_segment_min", {candIdx, rowIds}, {lit(rows)});
          const RowValue winEdgeAtK = emit("gather", {winEdgeRow, rowIds}, {dim0}, {}, {noCheck});
          const RowValue isWinner = emit("equals", {edgeIdxGrid, winEdgeAtK});
          const RowValue gradEdge = emit("gather", {gVal, rowIds}, {dim0}, {}, {noCheck});
          const RowValue contrib = emit("Where", {isWinner, gradEdge, emit("zeros_as", {gradEdge})});
          if (outT == workT) {
            nodes.push_back(RowGraphNode{"unsorted_segment_sum", {contrib, col64}, RowValue::output(0),
                                         {lit(nNodes)}, {}, {}});
          } else {
            const RowValue dX = emit("unsorted_segment_sum", {contrib, col64}, {lit(nNodes)});
            nodes.push_back(RowGraphNode{"cast", {dX}, RowValue::output(0),
                                         {lit(static_cast<LongType>(outT))}, {}, {}});
          }
        }
        describeRowGraph(d, row, graph);
        return true;
      }
    }
  }

  // graph_disjoint_union(X_0..X_{K-1}, vals_0..vals_{K-1}, colIdx_0..colIdx_{K-1}, rowPtr_0..rowPtr_{K-1}) -> 5 outputs.
  if (row->name == "graph_disjoint_union" && !s.iArgs.empty() && s.iArgs[0] >= 1 && s.outputs.size() == 5 &&
      s.dArgs.empty() && s.sArgs.empty()) {
    const LongType K = s.iArgs[0];
    if (static_cast<LongType>(s.inputs.size()) == 4 * K) {
      bool valid = true;
      for (int o = 0; o < 5; ++o) {
        if (DataTypeUtils::isS(s.outputs[static_cast<size_t>(o)].type) ||
            s.outputs[static_cast<size_t>(o)].type == DataType::FLOAT8 ||
            s.outputs[static_cast<size_t>(o)].type == DataType::FLOAT8_E5M2)
          valid = false;
      }
      for (LongType k = 0; valid && k < K; ++k) {
        const auto& xs = s.inputs[static_cast<size_t>(k)].shape;
        const auto& vs = s.inputs[static_cast<size_t>(K + k)].shape;
        const auto& cs = s.inputs[static_cast<size_t>(2 * K + k)].shape;
        const auto& rps = s.inputs[static_cast<size_t>(3 * K + k)].shape;
        if (xs.size() != 2 || vs.size() != 1 || cs.size() != 1 || rps.size() != 1 ||
            xs[0] <= 0 || rps[0] != xs[0] + 1 || vs[0] != cs[0])
          valid = false;
      }
      if (valid) {
        const DataType xOutT = s.outputs[0].type;
        const DataType vOutT = s.outputs[1].type;
        const DataType cOutT = s.outputs[2].type;
        const DataType rpOutT = s.outputs[3].type;
        const DataType bvOutT = s.outputs[4].type;
        RowGraph graph;
        graph.opLabel = "graph_disjoint_union";
        graph.realInputs = static_cast<int>(4 * K);
        graph.realOutputs = 5;
        graph.rank = -1;
        for (int idx = 1; idx < graph.realInputs; ++idx) graph.anyRankInputs.push_back(idx);
        auto& nodes = graph.nodes;
        auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                        std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
          const int id = static_cast<int>(nodes.size());
          nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                       std::move(tArgs), std::move(bArgs)});
          return RowValue::node(id);
        };
        std::vector<RowValue> xParts, vParts, cParts, rpParts, bvParts;
        LongType cumNodes = 0;
        LongType cumNnz = 0;
        for (LongType k = 0; k < K; ++k) {
          const int xi = static_cast<int>(k);
          const int vi = static_cast<int>(K + k);
          const int ci = static_cast<int>(2 * K + k);
          const int rpi = static_cast<int>(3 * K + k);
          const LongType nK = s.inputs[static_cast<size_t>(xi)].shape[0];
          const LongType nnzK = s.inputs[static_cast<size_t>(vi)].shape[0];
          xParts.push_back(s.inputs[static_cast<size_t>(xi)].type == xOutT
                               ? RowValue::input(xi)
                               : emit("cast", {RowValue::input(xi)}, {lit(static_cast<LongType>(xOutT))}));
          if (nnzK > 0) {
            vParts.push_back(s.inputs[static_cast<size_t>(vi)].type == vOutT
                                 ? RowValue::input(vi)
                                 : emit("cast", {RowValue::input(vi)}, {lit(static_cast<LongType>(vOutT))}));
            RowValue cVal = s.inputs[static_cast<size_t>(ci)].type == cOutT
                                ? RowValue::input(ci)
                                : emit("cast", {RowValue::input(ci)}, {lit(static_cast<LongType>(cOutT))});
            if (cumNodes > 0) {
              const RowValue shift =
                  emit("set_scalar", {emit("zeros_as", {cVal})}, {}, {ArgBinding::literal(static_cast<double>(cumNodes))});
              cVal = emit("add", {cVal, shift});
            }
            cParts.push_back(cVal);
          }
          RowValue rpCast = s.inputs[static_cast<size_t>(rpi)].type == rpOutT
                                ? RowValue::input(rpi)
                                : emit("cast", {RowValue::input(rpi)}, {lit(static_cast<LongType>(rpOutT))});
          if (k == 0) {
            rpParts.push_back(rpCast);
          } else {
            RowValue rpTail = emit("slice", {rpCast}, {lit(1), lit(nK)});
            if (cumNnz > 0) {
              const RowValue shift =
                  emit("set_scalar", {emit("zeros_as", {rpTail})}, {}, {ArgBinding::literal(static_cast<double>(cumNnz))});
              rpTail = emit("add", {rpTail, shift});
            }
            rpParts.push_back(rpTail);
          }
          RowValue bvBase = emit("zeros_as", {emit("cast", {emit("slice", {rpCast}, {lit(0), lit(nK)})},
                                                   {lit(static_cast<LongType>(bvOutT))})});
          if (k > 0) {
            bvBase = emit("set_scalar", {bvBase}, {}, {ArgBinding::literal(static_cast<double>(k))});
          }
          bvParts.push_back(bvBase);
          cumNodes += nK;
          cumNnz += nnzK;
        }
        auto emitCatOrCopy = [&](std::vector<RowValue> parts, int outIdx, DataType outT) {
          if (parts.size() == 1) {
            nodes.push_back(RowGraphNode{"cast", {parts[0]}, RowValue::output(outIdx),
                                         {lit(static_cast<LongType>(outT))}, {}, {}});
          } else {
            nodes.push_back(RowGraphNode{"concat", std::move(parts), RowValue::output(outIdx), {lit(0)}, {}, {}});
          }
        };
        if (!vParts.empty() && !cParts.empty()) {
          emitCatOrCopy(std::move(xParts), 0, xOutT);
          emitCatOrCopy(std::move(vParts), 1, vOutT);
          emitCatOrCopy(std::move(cParts), 2, cOutT);
          emitCatOrCopy(std::move(rpParts), 3, rpOutT);
          emitCatOrCopy(std::move(bvParts), 4, bvOutT);
          describeRowGraph(d, row, graph);
          return true;
        }
      }
    }
  }

  // Legacy reduce3 (EuclideanDistance / ManhattanDistance / CosineSimilarity / CosineDistance / Dot /
  // SimpleHammingDistance / JaccardDistance / EqualsWithEps) with allPairs or each-TAD-against-whole-Y shapes.
  if ((row->name == "reduce3/EuclideanDistance" || row->name == "reduce3/ManhattanDistance" ||
       row->name == "reduce3/CosineSimilarity" || row->name == "reduce3/CosineDistance" ||
       row->name == "reduce3/Dot" || row->name == "reduce3/SimpleHammingDistance" ||
       row->name == "reduce3/JaccardDistance" || row->name == "reduce3/EqualsWithEps") &&
      s.inputs.size() == 2 && s.outputs.size() == 1 &&
      isPlainFloat(s.outputs[0].type) &&
      !DataTypeUtils::isS(s.inputs[0].type) && !DataTypeUtils::isS(s.inputs[1].type) &&
      s.dArgs.empty() && s.sArgs.empty()) {
    const bool allPairs = s.bArgs.size() >= 2 && s.bArgs[1] != 0;
    if (allPairs || s.inputs[0].shape != s.inputs[1].shape) {
      const auto& xShape = s.inputs[0].shape;
      const auto& yShape = s.inputs[1].shape;
      const int xRank = static_cast<int>(xShape.size());
      const int yRank = static_cast<int>(yShape.size());
      const bool keepDims = !s.bArgs.empty() && s.bArgs[0] != 0;
      const bool isEuclid = (row->name == "reduce3/EuclideanDistance");
      const bool isManhat = (row->name == "reduce3/ManhattanDistance");
      const bool isCosSim = (row->name == "reduce3/CosineSimilarity");
      const bool isCosDist = (row->name == "reduce3/CosineDistance");
      const bool isDot = (row->name == "reduce3/Dot");
      const bool isHamming = (row->name == "reduce3/SimpleHammingDistance");
      const bool isJaccard = (row->name == "reduce3/JaccardDistance");
      const bool isEps = (row->name == "reduce3/EqualsWithEps");
      const double epsVal = s.tArgs.size() > 2 ? s.tArgs[2] : (s.tArgs.size() == 1 ? s.tArgs[0] : 1e-5);
      const DataType outType = s.outputs[0].type;
      const ArgBinding asOut = lit(static_cast<LongType>(outType));
      std::vector<int> axes;
      for (LongType a : s.iArgs) {
        if (a == DataTypeUtils::max<int>()) continue;
        int ax = static_cast<int>(a);
        if (ax < 0) ax += xRank;
        if (ax >= 0 && ax < xRank) axes.push_back(ax);
      }
      std::sort(axes.begin(), axes.end());
      axes.erase(std::unique(axes.begin(), axes.end()), axes.end());
      RowGraph graph;
      graph.opLabel = row->name.c_str();
      graph.realInputs = 2;
      graph.realOutputs = 1;
      graph.rank = -1;
      graph.anyRankInputs = {1};
      auto& nodes = graph.nodes;
      auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                      std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
        const int id = static_cast<int>(nodes.size());
        nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                     std::move(tArgs), std::move(bArgs)});
        return RowValue::node(id);
      };
      if (allPairs && xRank == 2 && yRank == 2 && axes.size() == 1 &&
          ((axes[0] == 1 && xShape[1] == yShape[1]) || (axes[0] == 0 && xShape[0] == yShape[0]))) {
        const RowValue xIn =
            (s.inputs[0].type == outType) ? RowValue::input(0) : emit("cast", {RowValue::input(0)}, {asOut});
        const RowValue yIn =
            (s.inputs[1].type == outType) ? RowValue::input(1) : emit("cast", {RowValue::input(1)}, {asOut});
        const LongType xTads = (axes[0] == 1) ? xShape[0] : xShape[1];
        const LongType yTads = (axes[0] == 1) ? yShape[0] : yShape[1];
        const LongType kLen = (axes[0] == 1) ? xShape[1] : xShape[0];
        const bool useTiled =
            xTads > 0 && yTads > 0 && kLen > 1 && (xTads * yTads > 4000000LL / std::max<LongType>(1, kLen));

        if (isDot || isCosSim || isCosDist) {
          const RowValue x2 = (axes[0] == 1) ? xIn : emit("permute", {xIn}, {lit(1), lit(0)});
          const RowValue y2 = (axes[0] == 1) ? yIn : emit("permute", {yIn}, {lit(1), lit(0)});
          const RowValue dot = emit("matmul", {x2, y2}, {lit(0), lit(1), lit(0)}, {ArgBinding::literal(1.0)});
          if (isDot) {
            nodes.push_back(RowGraphNode{"identity", {dot}, RowValue::output(0), {}, {}, {}});
          } else {
            const RowValue xSq = emit("multiply", {xIn, xIn});
            const RowValue ySq = emit("multiply", {yIn, yIn});
            const RowValue xNormFlat =
                emit("sqrt", {emit("reduce_sum", {xSq}, {lit(axes[0])}, {}, {ArgBinding::literalBoolArg(false)})});
            const RowValue yNormFlat =
                emit("sqrt", {emit("reduce_sum", {ySq}, {lit(axes[0])}, {}, {ArgBinding::literalBoolArg(false)})});
            const RowValue xNorm = emit("reshape", {xNormFlat}, {lit(xTads), lit(1)});
            const RowValue yNorm = emit("reshape", {yNormFlat}, {lit(1), lit(yTads)});
            const RowValue denom = emit("multiply", {xNorm, yNorm});
            if (isCosSim) {
              nodes.push_back(RowGraphNode{"divide", {dot, denom}, RowValue::output(0), {}, {}, {}});
            } else {
              const RowValue sim = emit("divide", {dot, denom});
              const RowValue ones = emit("ones_as", {sim});
              nodes.push_back(RowGraphNode{"subtract", {ones, sim}, RowValue::output(0), {}, {}, {}});
            }
          }
          describeRowGraph(d, row, graph);
          return true;
        }

        if (useTiled && (isEuclid || isManhat || isHamming || isEps)) {
          const RowValue x2 = (axes[0] == 1) ? xIn : emit("permute", {xIn}, {lit(1), lit(0)});
          const RowValue y2 = (axes[0] == 1) ? yIn : emit("permute", {yIn}, {lit(1), lit(0)});
          const LongType chunkK =
              std::max<LongType>(1, std::min<LongType>(kLen, 4000000LL / std::max<LongType>(1, xTads * yTads)));
          const LongType numTiles = (kLen + chunkK - 1) / chunkK;
          const bool hasTail = (numTiles * chunkK != kLen);

          const RowValue xCol0 = emit("slice", {x2}, {lit(0), lit(0), lit(xTads), lit(1)});
          const RowValue yRow0 =
              emit("reshape", {emit("slice", {y2}, {lit(0), lit(0), lit(yTads), lit(1)})}, {lit(1), lit(yTads)});
          const RowValue zeroGrid = emit("add", {emit("zeros_as", {xCol0}), emit("zeros_as", {yRow0})});
          const RowValue accInit = isEps ? emit("ones_as", {zeroGrid}) : zeroGrid;

          const RowValue kSz = emit("size_at", {x2}, {lit(1)});
          const RowValue oneI = emit("divide", {kSz, kSz});
          const RowValue zeroI = emit("subtract", {kSz, kSz});
          const RowValue tStart0 = emit("reshape", {zeroI}, {lit(1)});
          const RowValue one1 = emit("reshape", {oneI}, {lit(1)});
          const RowValue onesChunk = emit("tile", {one1}, {lit(chunkK)});
          const RowValue iotaK = emit("cumsum", {onesChunk}, {lit(1), lit(0), lit(0)});
          const RowValue kLen1 = emit("reshape", {kSz}, {lit(1)});
          const RowValue kMax1 = emit("subtract", {kLen1, one1});
          const RowValue chunkK1 =
              emit("reduce_sum", {onesChunk}, {lit(0)}, {}, {ArgBinding::literalBoolArg(true)});

          RowGraph body;
          body.opLabel = "reduce3_tiled_step";
          body.realInputs = 8;
          body.realOutputs = 1;
          body.rank = -1;
          body.anyRankInputs = {0, 1, 2, 3, 4, 5, 6, 7};
          auto& bn = body.nodes;
          auto bEmit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                           std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
            const int id = static_cast<int>(bn.size());
            bn.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                      std::move(tArgs), std::move(bArgs)});
            return RowValue::node(id);
          };
          const RowValue bAcc = RowValue::input(0);
          const RowValue bStep = RowValue::input(1);
          const RowValue bX = RowValue::input(2);
          const RowValue bY = RowValue::input(3);
          const RowValue bIota = RowValue::input(4);
          const RowValue bKLen = RowValue::input(5);
          const RowValue bKMax = RowValue::input(6);
          const RowValue bChunkK = RowValue::input(7);

          const RowValue kRaw = bEmit("add", {bEmit("multiply", {bStep, bChunkK}), bIota});
          const RowValue kClamped = hasTail ? bEmit("minimum", {kRaw, bKMax}) : kRaw;
          const RowValue xTile2 = bEmit("gather", {bX, kClamped}, {lit(1)}, {}, {ArgBinding::literalBoolArg(false)});
          const RowValue yTile2 = bEmit("gather", {bY, kClamped}, {lit(1)}, {}, {ArgBinding::literalBoolArg(false)});
          const RowValue xTile3 = bEmit("reshape", {xTile2}, {lit(xTads), lit(1), lit(chunkK)});
          const RowValue yTile3 = bEmit("reshape", {yTile2}, {lit(1), lit(yTads), lit(chunkK)});
          if (isEuclid || isManhat) {
            const RowValue diff = bEmit("subtract", {xTile3, yTile3});
            RowValue term = isEuclid ? bEmit("multiply", {diff, diff}) : bEmit("abs", {diff});
            if (hasTail) {
              const RowValue validF =
                  bEmit("reshape", {bEmit("cast", {bEmit("less", {kRaw, bKLen})}, {asOut})}, {lit(1), lit(1), lit(chunkK)});
              term = bEmit("multiply", {term, validF});
            }
            const RowValue tileSum =
                bEmit("reduce_sum", {term}, {lit(2)}, {}, {ArgBinding::literalBoolArg(false)});
            bn.push_back(RowGraphNode{"add", {bAcc, tileSum}, RowValue::output(0), {}, {}, {}});
          } else if (isHamming) {
            RowValue term = bEmit("cast", {bEmit("not_equals", {xTile3, yTile3})}, {asOut});
            if (hasTail) {
              const RowValue validF =
                  bEmit("reshape", {bEmit("cast", {bEmit("less", {kRaw, bKLen})}, {asOut})}, {lit(1), lit(1), lit(chunkK)});
              term = bEmit("multiply", {term, validF});
            }
            const RowValue tileSum =
                bEmit("reduce_sum", {term}, {lit(2)}, {}, {ArgBinding::literalBoolArg(false)});
            bn.push_back(RowGraphNode{"add", {bAcc, tileSum}, RowValue::output(0), {}, {}, {}});
          } else {
            const RowValue diff = bEmit("abs", {bEmit("subtract", {xTile3, yTile3})});
            const RowValue epsArr = bEmit("mul_scalar", {bEmit("ones_as", {diff})}, {}, {ArgBinding::literal(epsVal)});
            RowValue withinF = bEmit("cast", {bEmit("less_equal", {diff, epsArr})}, {asOut});
            if (hasTail) {
              const RowValue validB = bEmit("reshape", {bEmit("less", {kRaw, bKLen})}, {lit(1), lit(1), lit(chunkK)});
              withinF = bEmit("Where", {validB, withinF, bEmit("ones_as", {withinF})});
            }
            const RowValue tileProd =
                bEmit("reduce_prod", {withinF}, {lit(2)}, {}, {ArgBinding::literalBoolArg(false)});
            bn.push_back(RowGraphNode{"multiply", {bAcc, tileProd}, RowValue::output(0), {}, {}, {}});
          }

          const int loopId = static_cast<int>(nodes.size());
          RowGraphNode loopNode{"",
                                {accInit, tStart0, x2, y2, iotaK, kLen1, kMax1, chunkK1},
                                RowValue::node(loopId),
                                {lit(numTiles)},
                                {},
                                {},
                                RowGraphNode::Kind::LOOP,
                                {std::move(body)},
                                /*carriedInputs=*/1,
                                /*carriedOutputs=*/1,
                                /*ordinalInput=*/1};
          nodes.push_back(std::move(loopNode));
          const RowValue loopOut = RowValue::node(loopId);
          if (isEuclid) {
            nodes.push_back(RowGraphNode{"sqrt", {loopOut}, RowValue::output(0), {}, {}, {}});
          } else if (isHamming) {
            nodes.push_back(RowGraphNode{"mul_scalar", {loopOut}, RowValue::output(0), {},
                                         {ArgBinding::literal(1.0 / static_cast<double>(kLen))}, {}});
          } else {
            nodes.push_back(RowGraphNode{"identity", {loopOut}, RowValue::output(0), {}, {}, {}});
          }
          describeRowGraph(d, row, graph);
          return true;
        }

        RowValue x3, y3;
        int redAxis = 0;
        if (axes[0] == 1) {
          x3 = emit("reshape", {xIn}, {lit(xShape[0]), lit(1), lit(xShape[1])});
          y3 = emit("reshape", {yIn}, {lit(1), lit(yShape[0]), lit(yShape[1])});
          redAxis = 2;
        } else {
          x3 = emit("reshape", {xIn}, {lit(xShape[0]), lit(xShape[1]), lit(1)});
          y3 = emit("reshape", {yIn}, {lit(yShape[0]), lit(1), lit(yShape[1])});
          redAxis = 0;
        }
        if (isEuclid || isManhat) {
          const RowValue diff = emit("subtract", {x3, y3});
          const RowValue term = isEuclid ? emit("multiply", {diff, diff}) : emit("abs", {diff});
          if (isEuclid) {
            const RowValue sum = emit("reduce_sum", {term}, {lit(redAxis)}, {}, {ArgBinding::literalBoolArg(false)});
            nodes.push_back(RowGraphNode{"sqrt", {sum}, RowValue::output(0), {}, {}, {}});
          } else {
            nodes.push_back(RowGraphNode{"reduce_sum", {term}, RowValue::output(0), {lit(redAxis)}, {},
                                         {ArgBinding::literalBoolArg(false)}});
          }
        } else if (isHamming) {
          const RowValue neq = emit("cast", {emit("not_equals", {x3, y3})}, {asOut});
          nodes.push_back(RowGraphNode{"reduce_mean", {neq}, RowValue::output(0), {lit(redAxis)}, {},
                                       {ArgBinding::literalBoolArg(false)}});
        } else if (isJaccard) {
          const RowValue num = emit("reduce_sum", {emit("minimum", {x3, y3})}, {lit(redAxis)}, {},
                                    {ArgBinding::literalBoolArg(false)});
          const RowValue den = emit("reduce_sum", {emit("maximum", {x3, y3})}, {lit(redAxis)}, {},
                                    {ArgBinding::literalBoolArg(false)});
          const RowValue ratio = emit("divide", {num, den});
          const RowValue ones = emit("ones_as", {ratio});
          nodes.push_back(RowGraphNode{"subtract", {ones, ratio}, RowValue::output(0), {}, {}, {}});
        } else if (isEps) {
          const RowValue diff = emit("abs", {emit("subtract", {x3, y3})});
          const RowValue epsArr = emit("mul_scalar", {emit("ones_as", {diff})}, {}, {ArgBinding::literal(epsVal)});
          const RowValue withinF = emit("cast", {emit("less_equal", {diff, epsArr})}, {asOut});
          nodes.push_back(RowGraphNode{"reduce_prod", {withinF}, RowValue::output(0), {lit(redAxis)}, {},
                                       {ArgBinding::literalBoolArg(false)}});
        }
        describeRowGraph(d, row, graph);
        return true;
      }
      if (!allPairs && xRank >= 1) {
        std::vector<int> effAxes = axes;
        if (effAxes.empty()) {
          effAxes.reserve(static_cast<size_t>(xRank));
          for (int ax = 0; ax < xRank; ++ax) effAxes.push_back(ax);
        }
        const bool effKeepDims = axes.empty() ? !s.outputs[0].shape.empty() : keepDims;
        LongType reducedProd = 1;
        for (int ax : effAxes) reducedProd *= xShape[static_cast<size_t>(ax)];
        if (s.inputs[1].elements() == reducedProd && reducedProd > 0) {
          const RowValue xIn =
              (s.inputs[0].type == outType) ? RowValue::input(0) : emit("cast", {RowValue::input(0)}, {asOut});
          const RowValue yIn =
              (s.inputs[1].type == outType) ? RowValue::input(1) : emit("cast", {RowValue::input(1)}, {asOut});
          std::vector<ArgBinding> bcastShape;
          std::vector<ArgBinding> redAxes;
          for (int ax = 0; ax < xRank; ++ax) {
            const bool inAxes = std::binary_search(effAxes.begin(), effAxes.end(), ax);
            bcastShape.push_back(lit(inAxes ? xShape[static_cast<size_t>(ax)] : 1));
          }
          for (int ax : effAxes) redAxes.push_back(lit(ax));
          const RowValue yBcast = emit("reshape", {yIn}, std::move(bcastShape));
          if (isEuclid || isManhat) {
            const RowValue diff = emit("subtract", {xIn, yBcast});
            const RowValue term = isEuclid ? emit("multiply", {diff, diff}) : emit("abs", {diff});
            if (isEuclid) {
              const RowValue sum =
                  emit("reduce_sum", {term}, std::move(redAxes), {}, {ArgBinding::literalBoolArg(effKeepDims)});
              nodes.push_back(RowGraphNode{"sqrt", {sum}, RowValue::output(0), {}, {}, {}});
            } else {
              nodes.push_back(RowGraphNode{"reduce_sum", {term}, RowValue::output(0), std::move(redAxes), {},
                                           {ArgBinding::literalBoolArg(effKeepDims)}});
            }
          } else if (isDot) {
            const RowValue prod = emit("multiply", {xIn, yBcast});
            nodes.push_back(RowGraphNode{"reduce_sum", {prod}, RowValue::output(0), std::move(redAxes), {},
                                         {ArgBinding::literalBoolArg(effKeepDims)}});
          } else if (isHamming) {
            const RowValue neq = emit("cast", {emit("not_equals", {xIn, yBcast})}, {asOut});
            nodes.push_back(RowGraphNode{"reduce_mean", {neq}, RowValue::output(0), std::move(redAxes), {},
                                         {ArgBinding::literalBoolArg(effKeepDims)}});
          } else if (isJaccard) {
            const RowValue num = emit("reduce_sum", {emit("minimum", {xIn, yBcast})}, redAxes, {},
                                      {ArgBinding::literalBoolArg(effKeepDims)});
            const RowValue den = emit("reduce_sum", {emit("maximum", {xIn, yBcast})}, redAxes, {},
                                      {ArgBinding::literalBoolArg(effKeepDims)});
            const RowValue ratio = emit("divide", {num, den});
            const RowValue ones = emit("ones_as", {ratio});
            nodes.push_back(RowGraphNode{"subtract", {ones, ratio}, RowValue::output(0), {}, {}, {}});
          } else if (isEps) {
            const RowValue diff = emit("abs", {emit("subtract", {xIn, yBcast})});
            const RowValue epsArr = emit("mul_scalar", {emit("ones_as", {diff})}, {}, {ArgBinding::literal(epsVal)});
            const RowValue withinF = emit("cast", {emit("less_equal", {diff, epsArr})}, {asOut});
            nodes.push_back(RowGraphNode{"reduce_prod", {withinF}, RowValue::output(0), std::move(redAxes), {},
                                         {ArgBinding::literalBoolArg(effKeepDims)}});
          } else if (isCosSim || isCosDist) {
            const RowValue prod = emit("multiply", {xIn, yBcast});
            const RowValue dot = emit("reduce_sum", {prod}, redAxes, {}, {ArgBinding::literalBoolArg(effKeepDims)});
            const RowValue xNorm = emit("sqrt", {emit("reduce_sum", {emit("multiply", {xIn, xIn})}, redAxes, {},
                                                      {ArgBinding::literalBoolArg(effKeepDims)})});
            const RowValue yNorm = emit("sqrt", {emit("reduce_sum", {emit("multiply", {yBcast, yBcast})}, redAxes, {},
                                                      {ArgBinding::literalBoolArg(effKeepDims)})});
            const RowValue denom = emit("multiply", {xNorm, yNorm});
            if (isCosSim) {
              nodes.push_back(RowGraphNode{"divide", {dot, denom}, RowValue::output(0), {}, {}, {}});
            } else {
              const RowValue sim = emit("divide", {dot, denom});
              const RowValue ones = emit("ones_as", {sim});
              nodes.push_back(RowGraphNode{"subtract", {ones, sim}, RowValue::output(0), {}, {}, {}});
            }
          }
          describeRowGraph(d, row, graph);
          return true;
        }
      }
    }
  }

  // meshgrid (broadcastable/meshgrid.cpp): N 1-D vectors -> N rank-N grids of their product shape,
  // with axes 0 and 1 swapped when swapFirst2Dims (iArgs.empty() ? true : iArgs[0] != 0) is set.
  if (row->name == "meshgrid" && !s.inputs.empty() && s.outputs.size() == s.inputs.size() &&
      s.dArgs.empty() && s.sArgs.empty()) {
    const int n = static_cast<int>(s.inputs.size());
    const bool swapFirst2 = s.iArgs.empty() ? true : (s.iArgs[0] != 0);
    bool ok = true;
    std::vector<LongType> gridShape(static_cast<size_t>(n), 0);
    for (int k = 0; k < n; ++k) {
      if (DataTypeUtils::isS(s.inputs[static_cast<size_t>(k)].type) ||
          DataTypeUtils::isS(s.outputs[static_cast<size_t>(k)].type) ||
          s.inputs[static_cast<size_t>(k)].elements() <= 0) {
        ok = false;
        break;
      }
      gridShape[static_cast<size_t>(k)] = s.inputs[static_cast<size_t>(k)].elements();
    }
    if (ok && swapFirst2 && n >= 2) std::swap(gridShape[0], gridShape[1]);
    for (int k = 0; k < n && ok; ++k) {
      if (s.outputs[static_cast<size_t>(k)].shape != gridShape) ok = false;
    }
    if (ok) {
      RowGraph graph;
      graph.opLabel = "meshgrid";
      graph.realInputs = n;
      graph.realOutputs = n;
      graph.rank = -1;
      for (int idx = 1; idx < n; ++idx) graph.anyRankInputs.push_back(idx);
      auto& nodes = graph.nodes;
      auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {}) {
        const int id = static_cast<int>(nodes.size());
        nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs), {}, {}});
        return RowValue::node(id);
      };
      if (n == 1) {
        nodes.push_back(RowGraphNode{"cast", {RowValue::input(0)}, RowValue::output(0),
                                     {lit(static_cast<LongType>(s.outputs[0].type))}, {}, {}});
      } else {
        for (int k = 0; k < n; ++k) {
          const int axisOfK = (swapFirst2 && k < 2) ? (1 - k) : k;
          const DataType outT = s.outputs[static_cast<size_t>(k)].type;
          const RowValue src = (s.inputs[static_cast<size_t>(k)].type == outT)
                                   ? RowValue::input(k)
                                   : emit("cast", {RowValue::input(k)}, {lit(static_cast<LongType>(outT))});
          std::vector<ArgBinding> reshapeDims;
          std::vector<ArgBinding> tileReps;
          reshapeDims.reserve(static_cast<size_t>(n));
          tileReps.reserve(static_cast<size_t>(n));
          for (int axis = 0; axis < n; ++axis) {
            reshapeDims.push_back(lit(axis == axisOfK ? s.inputs[static_cast<size_t>(k)].elements() : 1));
            tileReps.push_back(lit(axis == axisOfK ? 1 : gridShape[static_cast<size_t>(axis)]));
          }
          const RowValue oriented = emit("reshape", {src}, std::move(reshapeDims));
          nodes.push_back(RowGraphNode{"tile", {oriented}, RowValue::output(k), std::move(tileReps), {}, {}});
        }
      }
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // create_view (tensor/create_view.cpp): materializes a strided view of input 0 under the NDIndex spec
  // value vectors in inputs[1..N-1] via an INPUT_GATHER MAP over input 0's own axes.
  if (row->name == "create_view" && s.inputs.size() >= 2 && s.outputs.size() == 1 &&
      !DataTypeUtils::isS(s.inputs[0].type) && s.inputs[0].type == s.outputs[0].type &&
      s.dArgs.empty() && s.sArgs.empty()) {
    bool allSpecsKnown = true;
    for (size_t i = 1; i < s.inputs.size(); ++i) {
      if (!s.inputs[i].holdsValues() || s.inputs[i].values.size() < 3) {
        allSpecsKnown = false;
        break;
      }
    }
    if (allSpecsKnown) {
      const auto& inShape = s.inputs[0].shape;
      const int inRank = static_cast<int>(inShape.size());
      std::vector<std::vector<LongType>> specs;
      specs.reserve(s.inputs.size() - 1 + static_cast<size_t>(inRank));
      std::vector<LongType> inclusive;
      int numNewAxis = 0;
      int numPoint = 0;
      bool validSpecs = true;
      for (size_t i = 1; i < s.inputs.size(); ++i) {
        std::vector<LongType> vec;
        vec.reserve(s.inputs[i].values.size());
        for (double v : s.inputs[i].values) vec.push_back(static_cast<LongType>(std::llround(v)));
        const LongType idxType = vec[0];
        if (idxType == 0) {  // POINT_TYPE
          ++numPoint;
          inclusive.push_back(1);
        } else if (idxType == 1) {  // INTERVAL_TYPE
          inclusive.push_back(vec.back());
        } else if (idxType == 2) {  // ALL_TYPE
          inclusive.push_back(1);
        } else if (idxType == 3) {  // NEW_AXIS
          ++numNewAxis;
          inclusive.push_back(1);
        } else {
          validSpecs = false;
          break;
        }
        specs.push_back(std::move(vec));
      }
      if (validSpecs && inRank + numNewAxis - numPoint >= 0) {
        const size_t numIndices = specs.size();
        if (numIndices - static_cast<size_t>(numNewAxis) < static_cast<size_t>(inRank)) {
          for (size_t e = numIndices; e < static_cast<size_t>(inRank + numNewAxis); ++e) {
            specs.push_back({2, 0, 1, 1});  // ALL_TYPE
            inclusive.push_back(1);
          }
        }
        struct AxisMap {
          bool isPoint = false;
          int outAxis = -1;
          LongType start = 0;
          LongType step = 1;
        };
        std::vector<AxisMap> axisMaps(static_cast<size_t>(inRank));
        std::vector<LongType> computedOutShape(static_cast<size_t>(inRank + numNewAxis - numPoint), 0);
        int inIdx = 0;
        int outIdx = 0;
        for (size_t i = 0; i < specs.size() && validSpecs; ++i) {
          const auto& vec = specs[i];
          const LongType idxType = vec[0];
          const LongType hdrStride = vec[2];
          if (idxType == 0) {  // POINT_TYPE
            if (inIdx >= inRank || vec.size() < 4) {
              validSpecs = false;
              break;
            }
            LongType pt = vec[3];
            if (pt < 0) pt += inShape[static_cast<size_t>(inIdx)];
            if (pt < 0 || pt >= inShape[static_cast<size_t>(inIdx)]) {
              validSpecs = false;
              break;
            }
            axisMaps[static_cast<size_t>(inIdx)] = AxisMap{true, -1, pt, 0};
            ++inIdx;
          } else if (idxType == 2) {  // ALL_TYPE
            if (inIdx >= inRank || outIdx >= static_cast<int>(computedOutShape.size())) {
              validSpecs = false;
              break;
            }
            axisMaps[static_cast<size_t>(inIdx)] = AxisMap{false, outIdx, 0, 1};
            computedOutShape[static_cast<size_t>(outIdx)] = inShape[static_cast<size_t>(inIdx)];
            ++inIdx;
            ++outIdx;
          } else if (idxType == 1) {  // INTERVAL_TYPE
            if (inIdx >= inRank || outIdx >= static_cast<int>(computedOutShape.size()) || vec.size() < 5) {
              validSpecs = false;
              break;
            }
            LongType start = vec[3];
            LongType end = vec[4];
            const LongType intervalStride = vec.size() > 5 ? vec[5] : hdrStride;
            const LongType dimSize = inShape[static_cast<size_t>(inIdx)];
            if (intervalStride == 0) {
              validSpecs = false;
              break;
            }
            if (start < 0) start += dimSize;
            if (start < 0) start = 0;
            if (start > dimSize) start = dimSize;
            if (end < 0) end = dimSize;
            if (end > dimSize) end = dimSize;
            const LongType endInc = end - (inclusive[i] > 0 ? 0 : 1);
            if (endInc > dimSize) {
              validSpecs = false;
              break;
            }
            const LongType len = (endInc - start) / intervalStride + 1;
            if (len < 0) {
              validSpecs = false;
              break;
            }
            axisMaps[static_cast<size_t>(inIdx)] = AxisMap{false, outIdx, start, intervalStride};
            computedOutShape[static_cast<size_t>(outIdx)] = len;
            ++inIdx;
            ++outIdx;
          } else if (idxType == 3) {  // NEW_AXIS
            if (outIdx >= static_cast<int>(computedOutShape.size())) {
              validSpecs = false;
              break;
            }
            computedOutShape[static_cast<size_t>(outIdx)] = 1;
            ++outIdx;
          }
        }
        if (validSpecs && inIdx == inRank && computedOutShape == s.outputs[0].shape) {
          ExprGraph g;
          std::vector<Expr> coords;
          coords.reserve(static_cast<size_t>(inRank));
          std::ostringstream key;
          key << "create_view:r=" << inRank;
          for (int a = 0; a < inRank; ++a) {
            const AxisMap& am = axisMaps[static_cast<size_t>(a)];
            if (am.isPoint) {
              coords.push_back(g.c(static_cast<double>(am.start)));
              key << ":p" << am.start;
            } else {
              Expr c = g.outputCoord(am.outAxis);
              if (am.step != 1) c = c * g.c(static_cast<double>(am.step));
              if (am.start != 0) c = g.c(static_cast<double>(am.start)) + c;
              coords.push_back(c);
              key << ":a" << am.outAxis << '@' << am.start << ':' << am.step;
            }
          }
          g.setRoot(g.inputGather(0, std::move(coords)));
          if (g.validate().empty()) {
            KernelSpec resolved = *row;
            resolved.category = KernelCategory::DATA_MOVEMENT;
            resolved.dtypes = KDT_COMMON_TYPES;
            resolved.signatures.clear();
            resolved.body = std::move(g);
            resolved.hasBody = true;
            resolved.numInputs = 1;
            resolved.alignments = {KernelOperandAlignment::GATHERED};
            const KernelSpec* spec = internProgramSpec(spellKey(row, key.str()), resolved);
            const std::vector<DataType> types = {s.inputs[0].type};
            const std::vector<std::vector<LongType>> shapes = {s.inputs[0].shape};
            const std::vector<char> orders = {s.inputs[0].order};
            const std::vector<DataType> outputTypes = {s.outputs[0].type};
            const std::vector<std::vector<LongType>> outputShapes = {s.outputs[0].shape};
            bool* bArgs = new bool[s.bArgs.empty() ? 1 : s.bArgs.size()];
            for (size_t i = 0; i < s.bArgs.size(); ++i) bArgs[i] = s.bArgs[i] != 0;
            d.map = planKernelExprMap(spec, types, shapes, orders, outputTypes, outputShapes, s.tArgs.data(),
                                      static_cast<int>(s.tArgs.size()), s.iArgs.data(), static_cast<int>(s.iArgs.size()),
                                      bArgs, static_cast<int>(s.bArgs.size()), slotFp8CallMode(s), std::nullopt);
            delete[] bArgs;
            d.programSpec = spec;
            d.kind = RowProgramKind::MAP;
            if (!d.map.admitted()) {
              decline(d, d.map.rejection.empty() ? d.map.invocation.rejection : d.map.rejection);
            } else {
              bindTypes(d, d.map.invocation.compute, d.map.invocation.storage);
              d.scalars = d.map.invocation.scalars;
            }
            return true;
          }
        }
      }
    }
  }

  // ctc_greedy_decoder (nn/ctc_greedy_decoder.cpp, helpers/cpu/ctc_decode.cpp):
  // Per-frame ADR-0182 argmax (first NaN wins) + float/double log-prob sum + parallel CTC collapse/pack.
  if (row->name == "ctc_greedy_decoder" && (s.inputs.size() == 1 || s.inputs.size() == 2) &&
      s.outputs.size() == 2 && s.inputs[0].shape.size() == 3 && isPlainFloat(s.inputs[0].type) &&
      DataTypeUtils::isZ(s.outputs[0].type) && s.outputs[1].type == s.inputs[0].type &&
      s.dArgs.empty() && s.sArgs.empty()) {
    const LongType B = s.inputs[0].shape[0];
    const LongType T = s.inputs[0].shape[1];
    const LongType C = s.inputs[0].shape[2];
    const bool hasSeqLen = (s.inputs.size() == 2);
    const bool seqOk = !hasSeqLen || (s.inputs[1].shape.size() == 1 && s.inputs[1].shape[0] == B &&
                                      DataTypeUtils::isZ(s.inputs[1].type));
    const bool outOk = s.outputs[0].shape == std::vector<LongType>{B, T} &&
                       s.outputs[1].shape == std::vector<LongType>{B};
    const bool mergeRepeated = s.iArgs.empty() ? true : (s.iArgs[0] != 0);
    const LongType rawBlank = s.iArgs.size() > 1 ? s.iArgs[1] : -1;
    const LongType blankIdx = rawBlank < 0 ? (C - 1) : rawBlank;
    if (B > 0 && T > 0 && C > 0 && seqOk && outOk && blankIdx >= 0 && blankIdx < C) {
      const DataType workT = (s.inputs[0].type == DataType::DOUBLE) ? DataType::DOUBLE : DataType::FLOAT32;
      const DataType out0T = s.outputs[0].type;
      const DataType out1T = s.outputs[1].type;
      const ArgBinding i64Arg = lit(static_cast<LongType>(DataType::INT64));
      const ArgBinding workArg = lit(static_cast<LongType>(workT));
      const ArgBinding out0Arg = lit(static_cast<LongType>(out0T));
      const ArgBinding out1Arg = lit(static_cast<LongType>(out1T));
      const ArgBinding noCheck = ArgBinding::literalBoolArg(false);
      RowGraph graph;
      graph.opLabel = "ctc_greedy_decoder";
      graph.realInputs = static_cast<int>(s.inputs.size());
      graph.realOutputs = 2;
      graph.rank = -1;
      if (hasSeqLen) graph.anyRankInputs = {1};
      auto& nodes = graph.nodes;
      auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                      std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
        const int id = static_cast<int>(nodes.size());
        nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                     std::move(tArgs), std::move(bArgs)});
        return RowValue::node(id);
      };
      const RowValue bSz = emit("size_at", {RowValue::input(0)}, {lit(0)});
      const RowValue tSz = emit("size_at", {RowValue::input(0)}, {lit(1)});
      const RowValue cSz = emit("size_at", {RowValue::input(0)}, {lit(2)});
      const RowValue oneI = emit("divide", {cSz, cSz});
      const RowValue zeroI = emit("subtract", {cSz, cSz});
      const RowValue btSz = emit("multiply", {bSz, tSz});

      // Output 1: per-frame winner value accumulated in workT (float for half/bf16/float, double for double).
      const RowValue bestIdx =
          emit("argmax", {RowValue::input(0)}, {lit(2)}, {}, {ArgBinding::literalBoolArg(false)});
      const RowValue logitsWork = (s.inputs[0].type == workT)
                                      ? RowValue::input(0)
                                      : emit("cast", {RowValue::input(0)}, {workArg});
      const RowValue flatLogits = emit("reshape", {logitsWork}, {lit(B * T * C)});
      const RowValue btIota = emit("range", {zeroI, btSz, oneI});
      const RowValue flatIdx =
          emit("add", {emit("multiply", {btIota, cSz}), emit("reshape", {bestIdx}, {lit(B * T)})});
      const RowValue bestVal =
          emit("reshape", {emit("gather", {flatLogits, flatIdx}, {lit(0)}, {}, {noCheck})}, {lit(B), lit(T)});

      RowValue validMask;
      if (hasSeqLen) {
        const RowValue tIota = emit("reshape", {emit("range", {zeroI, tSz, oneI})}, {lit(1), lit(T)});
        const RowValue seq64 = (s.inputs[1].type == DataType::INT64)
                                   ? RowValue::input(1)
                                   : emit("cast", {RowValue::input(1)}, {i64Arg});
        const RowValue seqCol = emit("reshape", {seq64}, {lit(B), lit(1)});
        validMask = emit("less", {tIota, seqCol});
      }

      const RowValue maskedVal = hasSeqLen ? emit("Where", {validMask, bestVal, emit("zeros_as", {bestVal})}) : bestVal;
      if (workT == out1T) {
        nodes.push_back(RowGraphNode{"reduce_sum", {maskedVal}, RowValue::output(1), {lit(1)}, {},
                                     {ArgBinding::literalBoolArg(false)}});
      } else {
        const RowValue sumVal =
            emit("reduce_sum", {maskedVal}, {lit(1)}, {}, {ArgBinding::literalBoolArg(false)});
        nodes.push_back(RowGraphNode{"cast", {sumVal}, RowValue::output(1), {out1Arg}, {}, {}});
      }

      // Output 0: collapse consecutive repeats (if mergeRepeated), strip blank, pack left with -1 padding.
      const RowValue onesBTF = emit("ones_as", {bestVal});
      const RowValue blankArr =
          emit("cast", {emit("mul_scalar", {onesBTF}, {}, {ArgBinding::literal(static_cast<double>(blankIdx))})},
               {i64Arg});
      const RowValue tok = hasSeqLen ? emit("Where", {validMask, bestIdx, blankArr}) : bestIdx;
      const RowValue notBlank = emit("not_equals", {tok, blankArr});
      RowValue emitMask = notBlank;
      if (mergeRepeated && T > 1) {
        const RowValue blankCol = emit("slice", {blankArr}, {lit(0), lit(0), lit(B), lit(1)});
        const RowValue tokPrev = emit("slice", {tok}, {lit(0), lit(0), lit(B), lit(T - 1)});
        const RowValue shifted = emit("concat", {blankCol, tokPrev}, {lit(1)});
        emitMask = emit("boolean_and", {notBlank, emit("not_equals", {tok, shifted})});
      }
      const RowValue emitI64 = emit("cast", {emitMask}, {i64Arg});
      const RowValue pos = emit("subtract", {emit("cumsum", {emitI64}, {lit(0), lit(0), lit(1)}), oneI});
      const RowValue bBase =
          emit("reshape", {emit("multiply", {emit("range", {zeroI, bSz, oneI}), tSz})}, {lit(B), lit(1)});
      const RowValue dstIdx2d = emit("Where", {emitMask, emit("add", {bBase, pos}), btSz});
      const RowValue payload2d = emit("Where", {emitMask, emit("add", {tok, oneI}), zeroI});
      const RowValue packed =
          emit("unsorted_segment_sum",
               {emit("reshape", {payload2d}, {lit(B * T)}), emit("reshape", {dstIdx2d}, {lit(B * T)})},
               {lit(B * T + 1)});
      const RowValue sliced = emit("slice", {packed}, {lit(0), lit(B * T)});
      const RowValue decoded64 = emit("subtract", {emit("reshape", {sliced}, {lit(B), lit(T)}), oneI});
      if (out0T == DataType::INT64) {
        nodes.push_back(RowGraphNode{"identity", {decoded64}, RowValue::output(0), {}, {}, {}});
      } else {
        nodes.push_back(RowGraphNode{"cast", {decoded64}, RowValue::output(0), {out0Arg}, {}, {}});
      }
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // ctc_beam (decoder/ctc_beam_op.cpp, helpers/impl/ctcBeam.cpp):
  // Exact CTC prefix beam search lowered as an O(1)-IR-size RowGraph LOOP over timesteps t = 0..T-1.
  if (row->name == "ctc_beam" && s.inputs.size() == 2 && s.outputs.size() == 3 &&
      s.inputs[0].shape.size() == 3 && s.inputs[1].shape.size() == 1 &&
      isPlainFloat(s.inputs[0].type) && DataTypeUtils::isZ(s.inputs[1].type) &&
      DataTypeUtils::isZ(s.outputs[0].type) && s.outputs[1].type == s.inputs[0].type &&
      DataTypeUtils::isZ(s.outputs[2].type) && s.dArgs.empty() && s.sArgs.empty()) {
    const LongType B = s.inputs[0].shape[0];
    const LongType T = s.inputs[0].shape[1];
    const LongType C = s.inputs[0].shape[2];
    const bool normalizeLogits = !s.bArgs.empty() && s.bArgs[0] != 0;
    const LongType rawBlank = !s.iArgs.empty() ? s.iArgs[0] : -1;
    const LongType K = s.iArgs.size() > 1 ? s.iArgs[1] : 25;
    const LongType nbest = s.iArgs.size() > 2 ? s.iArgs[2] : 1;
    const LongType blankIdx = normalizeCtcBlankIndex(rawBlank, C);
    const bool shapesOk = B > 0 && T > 0 && C > 0 && K > 0 && nbest > 0 && nbest <= K &&
                          s.inputs[1].shape[0] == B &&
                          s.outputs[0].shape == std::vector<LongType>{B, nbest, T} &&
                          s.outputs[1].shape == std::vector<LongType>{B, nbest} &&
                          s.outputs[2].shape == std::vector<LongType>{B, nbest};
    if (shapesOk) {
      const DataType workT = (s.inputs[0].type == DataType::DOUBLE) ? DataType::DOUBLE : DataType::FLOAT32;
      const DataType out0T = s.outputs[0].type;
      const DataType out1T = s.outputs[1].type;
      const DataType out2T = s.outputs[2].type;
      const ArgBinding i64Arg = lit(static_cast<LongType>(DataType::INT64));
      const ArgBinding workArg = lit(static_cast<LongType>(workT));
      const ArgBinding out0Arg = lit(static_cast<LongType>(out0T));
      const ArgBinding out1Arg = lit(static_cast<LongType>(out1T));
      const ArgBinding out2Arg = lit(static_cast<LongType>(out2T));
      const ArgBinding noCheck = ArgBinding::literalBoolArg(false);
      const ArgBinding keepFalse = ArgBinding::literalBoolArg(false);
      RowGraph graph;
      graph.opLabel = "ctc_beam";
      graph.realInputs = 2;
      graph.realOutputs = 3;
      graph.rank = -1;
      graph.anyRankInputs = {1};
      auto& nodes = graph.nodes;
      auto emitTo = [](std::vector<RowGraphNode>& target, std::string name, std::vector<RowValue> ops,
                       std::vector<ArgBinding> iArgs = {}, std::vector<ArgBinding> tArgs = {},
                       std::vector<ArgBinding> bArgs = {}) {
        const int id = static_cast<int>(target.size());
        target.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                      std::move(tArgs), std::move(bArgs)});
        return RowValue::node(id);
      };
      auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                      std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
        return emitTo(nodes, std::move(name), std::move(ops), std::move(iArgs), std::move(tArgs), std::move(bArgs));
      };
      auto emitLogAddExp = [&](std::vector<RowGraphNode>& target, RowValue a, RowValue b, RowValue negInf1,
                               RowValue one1F) {
        const RowValue m = emitTo(target, "maximum", {a, b});
        const RowValue diff = emitTo(target, "abs", {emitTo(target, "subtract", {a, b})});
        const RowValue sumExp = emitTo(target, "add", {one1F, emitTo(target, "exp", {emitTo(target, "neg", {diff})})});
        const RowValue lse = emitTo(target, "add", {m, emitTo(target, "log", {sumExp})});
        return emitTo(target, "Where", {emitTo(target, "less_equal", {m, negInf1}), negInf1, lse});
      };

      const RowValue logitsWork = (s.inputs[0].type == workT)
                                      ? RowValue::input(0)
                                      : emit("cast", {RowValue::input(0)}, {workArg});
      const RowValue lpAll = normalizeLogits ? emit("log_softmax", {logitsWork}, {lit(-1)}) : logitsWork;
      const RowValue seqLen64 = (s.inputs[1].type == DataType::INT64)
                                    ? RowValue::input(1)
                                    : emit("cast", {RowValue::input(1)}, {i64Arg});

      const RowValue bSz = emit("size_at", {RowValue::input(0)}, {lit(0)});
      const RowValue tSz = emit("size_at", {RowValue::input(0)}, {lit(1)});
      const RowValue cSz = emit("size_at", {RowValue::input(0)}, {lit(2)});
      const RowValue oneI = emit("divide", {cSz, cSz});
      const RowValue zeroI = emit("subtract", {cSz, cSz});
      const RowValue negOneI = emit("subtract", {zeroI, oneI});
      const RowValue tIota = emit("range", {zeroI, tSz, oneI});
      const RowValue bIota = emit("range", {zeroI, bSz, oneI});
      const RowValue zero1F = emit("slice", {emit("reshape", {emit("zeros_as", {lpAll})}, {lit(B * T * C)})},
                                   {lit(0), lit(1)});
      const RowValue one1F = emit("ones_as", {zero1F});
      const RowValue negInf1 = emit("log", {zero1F});

      if (C == 1) {
        // Only the blank class exists: empty sequence of length 0 with total log-prob over valid frames.
        const RowValue lp2d = emit("reshape", {lpAll}, {lit(B), lit(T)});
        const RowValue valid =
            emit("less", {emit("reshape", {tIota}, {lit(1), lit(T)}), emit("reshape", {seqLen64}, {lit(B), lit(1)})});
        const RowValue masked = emit("Where", {valid, lp2d, emit("zeros_as", {lp2d})});
        const RowValue totB = emit("reshape", {emit("reduce_sum", {masked}, {lit(1)}, {}, {keepFalse})},
                                   {lit(B), lit(1)});
        const RowValue probsWork =
            (nbest == 1) ? totB
                         : emit("concat", {totB, emit("tile", {emit("reshape", {negInf1}, {lit(1), lit(1)})},
                                                      {lit(B), lit(nbest - 1)})},
                                {lit(1)});
        const RowValue zerosSeq = emit("tile", {emit("reshape", {zeroI}, {lit(1), lit(1), lit(1)})},
                                       {lit(B), lit(nbest), lit(T)});
        const RowValue zerosLen = emit("tile", {emit("reshape", {zeroI}, {lit(1), lit(1)})}, {lit(B), lit(nbest)});
        nodes.push_back(RowGraphNode{"cast", {zerosSeq}, RowValue::output(0), {out0Arg}, {}, {}});
        nodes.push_back(RowGraphNode{"cast", {probsWork}, RowValue::output(1), {out1Arg}, {}, {}});
        nodes.push_back(RowGraphNode{"cast", {zerosLen}, RowValue::output(2), {out2Arg}, {}, {}});
      } else {
        const LongType NC = C - 1;
        const LongType M = K * C;
        const RowValue one1I = emit("reshape", {oneI}, {lit(1)});
        const RowValue kIota = large_indexed::emitIota1d(nodes, one1I, K);
        const RowValue ncIota = large_indexed::emitIota1d(nodes, one1I, NC);
        const RowValue blank1I =
            emit("cast", {emit("mul_scalar", {one1F}, {}, {ArgBinding::literal(static_cast<double>(blankIdx))})},
                 {i64Arg});
        const RowValue nonBlankCls =
            emit("Where", {emit("less", {ncIota, blank1I}), ncIota, emit("add", {ncIota, oneI})});

        // Initial carried states (state 0 is the packed output returned to the outer graph):
        //   0: outPack [B, K, T + 2] (workT): [seq[0..T-1], len, pTotal]
        //   1: seq [B, K, T] (INT64) = -1
        //   2: len [B, K] (INT64) = 0
        //   3: pBlank [B, K] (workT) = [0.0, -inf, ..., -inf]
        //   4: pNonBlank [B, K] (workT) = -inf
        const RowValue initSeq =
            emit("tile", {emit("reshape", {negOneI}, {lit(1), lit(1), lit(1)})}, {lit(B), lit(K), lit(T)});
        const RowValue initLen = emit("tile", {emit("reshape", {zeroI}, {lit(1), lit(1)})}, {lit(B), lit(K)});
        const RowValue kIs0 = emit("equals", {emit("reshape", {kIota}, {lit(1), lit(K)}), zeroI});
        const RowValue initPBlank = emit("tile", {emit("Where", {kIs0, zero1F, negInf1})}, {lit(B), lit(1)});
        const RowValue initPNB = emit("tile", {emit("reshape", {negInf1}, {lit(1), lit(1)})}, {lit(B), lit(K)});
        const RowValue initPack =
            emit("concat",
                 {emit("cast", {initSeq}, {workArg}), emit("reshape", {emit("cast", {initLen}, {workArg})}, {lit(B), lit(K), lit(1)}),
                  emit("reshape", {initPBlank}, {lit(B), lit(K), lit(1)})},
                 {lit(2)});
        const RowValue kConst1 =
            emit("cast", {emit("mul_scalar", {one1F}, {}, {ArgBinding::literal(static_cast<double>(K))})}, {i64Arg});
        const RowValue ncConst1 =
            emit("cast", {emit("mul_scalar", {one1F}, {}, {ArgBinding::literal(static_cast<double>(NC))})}, {i64Arg});
        const RowValue mConst1 =
            emit("cast", {emit("mul_scalar", {one1F}, {}, {ArgBinding::literal(static_cast<double>(M))})}, {i64Arg});
        const RowValue tStart0 = emit("reshape", {zeroI}, {lit(1)});

        // LOOP body inputs:
        //  0: outPack [B, K, T+2] 1: seq [B, K, T]   2: len [B, K]        3: pBlank [B, K]
        //  4: pNonBlank [B, K]    5: tIdx [1] (ord)  6: lpAll [B, T, C]   7: seqLen64 [B]
        //  8: nonBlankCls [NC]    9: tIota [T]      10: kIota [K]        11: bIota [B]
        // 12: blank1I [1]        13: oneI           14: zeroI            15: negOneI
        // 16: negInf1 [1]        17: one1F [1]      18: kConst1 [1]      19: ncConst1 [1]
        // 20: mConst1 [1]        21: cSz            22: tSz
        RowGraph body;
        body.opLabel = "ctc_beam_step";
        body.realInputs = 23;
        body.realOutputs = 5;
        body.rank = -1;
        for (int idx = 1; idx < 23; ++idx) body.anyRankInputs.push_back(idx);
        auto& bn = body.nodes;
        auto bEmit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                         std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
          return emitTo(bn, std::move(name), std::move(ops), std::move(iArgs), std::move(tArgs), std::move(bArgs));
        };

        const RowValue outPack = RowValue::input(0);
        const RowValue seq = RowValue::input(1);
        const RowValue len = RowValue::input(2);
        const RowValue pBlank = RowValue::input(3);
        const RowValue pNB = RowValue::input(4);
        const RowValue tIdx = RowValue::input(5);
        const RowValue lpAllB = RowValue::input(6);
        const RowValue seqLenB = RowValue::input(7);
        const RowValue nbClsB = RowValue::input(8);
        const RowValue tIotaB = RowValue::input(9);
        const RowValue kIotaB = RowValue::input(10);
        const RowValue bIotaB = RowValue::input(11);
        const RowValue blank1B = RowValue::input(12);
        const RowValue oneIB = RowValue::input(13);
        const RowValue zeroIB = RowValue::input(14);
        const RowValue negOneIB = RowValue::input(15);
        const RowValue negInfB = RowValue::input(16);
        const RowValue one1FB = RowValue::input(17);
        const RowValue kConstB = RowValue::input(18);
        const RowValue ncConstB = RowValue::input(19);
        const RowValue mConstB = RowValue::input(20);
        const RowValue cSzB = RowValue::input(21);
        const RowValue tSzB = RowValue::input(22);

        // Current frame log-probs [B, C]
        const RowValue lpT = bEmit("reshape", {bEmit("gather", {lpAllB, tIdx}, {lit(1)}, {}, {noCheck})},
                                   {lit(B), lit(C)});
        const RowValue lpBlank = bEmit("reshape", {bEmit("gather", {lpT, blank1B}, {lit(1)}, {}, {noCheck})},
                                       {lit(B), lit(1)});
        const RowValue lpNB = bEmit("gather", {lpT, nbClsB}, {lit(1)}, {}, {noCheck});  // [B, NC]

        const RowValue pTot = emitLogAddExp(bn, pBlank, pNB, negInfB, one1FB);
        const RowValue alive = bEmit("greater", {pTot, negInfB});
        const RowValue hasLast = bEmit("greater", {len, zeroIB});
        const RowValue lastPos = bEmit("maximum", {bEmit("subtract", {len, oneIB}), zeroIB});

        // Gather lastChar [B, K] from seq [B, K, T]
        const RowValue bkBase =
            bEmit("add", {bEmit("multiply", {bEmit("reshape", {bIotaB}, {lit(B), lit(1)}), kConstB}),
                          bEmit("reshape", {kIotaB}, {lit(1), lit(K)})});  // [B, K]
        const RowValue seqFlatIdx =
            bEmit("reshape", {bEmit("add", {bEmit("multiply", {bkBase, tSzB}), lastPos})}, {lit(B * K)});
        const RowValue lastChar =
            bEmit("reshape",
                  {bEmit("gather", {bEmit("reshape", {seq}, {lit(B * K * T)}), seqFlatIdx}, {lit(0)}, {}, {noCheck})},
                  {lit(B), lit(K)});
        const RowValue safeLast = bEmit("Where", {hasLast, lastChar, zeroIB});
        const RowValue lpLastIdx =
            bEmit("reshape",
                  {bEmit("add", {bEmit("multiply", {bEmit("reshape", {bIotaB}, {lit(B), lit(1)}), cSzB}), safeLast})},
                  {lit(B * K)});
        const RowValue lpLast =
            bEmit("reshape",
                  {bEmit("gather", {bEmit("reshape", {lpT}, {lit(B * C)}), lpLastIdx}, {lit(0)}, {}, {noCheck})},
                  {lit(B), lit(K)});

        // Stay candidates [B, K]
        const RowValue stayBlank = bEmit("Where", {alive, bEmit("add", {pTot, lpBlank}), negInfB});
        const RowValue stayNB =
            bEmit("Where", {bEmit("boolean_and", {alive, hasLast}), bEmit("add", {pNB, lpLast}), negInfB});

        // Extension candidates [B, K, NC]
        const RowValue isRep =
            bEmit("boolean_and",
                  {bEmit("reshape", {hasLast}, {lit(B), lit(K), lit(1)}),
                   bEmit("equals", {bEmit("reshape", {lastChar}, {lit(B), lit(K), lit(1)}),
                                    bEmit("reshape", {nbClsB}, {lit(1), lit(1), lit(NC)})})});
        const RowValue extBase =
            bEmit("Where", {isRep, bEmit("reshape", {pBlank}, {lit(B), lit(K), lit(1)}),
                            bEmit("reshape", {pTot}, {lit(B), lit(K), lit(1)})});
        const RowValue extNB =
            bEmit("Where",
                  {bEmit("reshape", {alive}, {lit(B), lit(K), lit(1)}),
                   bEmit("add", {extBase, bEmit("reshape", {lpNB}, {lit(B), lit(1), lit(NC)})}), negInfB});

        // Prefix-overlap merge: extension (k1, ci) collides with existing beam k2 iff
        // alive[k1] & alive[k2] & len[k2] == len[k1] + 1 & seq[k1, 0..len[k1]-1] == seq[k2, 0..len[k1]-1]
        // & lastChar[k2] == nonBlankCls[ci].
        const RowValue bothAlive =
            bEmit("boolean_and", {bEmit("reshape", {alive}, {lit(B), lit(K), lit(1)}),
                                  bEmit("reshape", {alive}, {lit(B), lit(1), lit(K)})});
        const RowValue lenMatch =
            bEmit("equals", {bEmit("add", {bEmit("reshape", {len}, {lit(B), lit(K), lit(1)}), oneIB}),
                             bEmit("reshape", {len}, {lit(B), lit(1), lit(K)})});
        const RowValue pastPrefix =
            bEmit("greater_equal", {bEmit("reshape", {tIotaB}, {lit(1), lit(1), lit(1), lit(T)}),
                                    bEmit("reshape", {len}, {lit(B), lit(K), lit(1), lit(1)})});
        const RowValue tokEq =
            bEmit("boolean_or",
                  {pastPrefix, bEmit("equals", {bEmit("reshape", {seq}, {lit(B), lit(K), lit(1), lit(T)}),
                                                bEmit("reshape", {seq}, {lit(B), lit(1), lit(K), lit(T)})})});
        const RowValue allTokEq =
            bEmit("equals", {bEmit("reduce_sum", {bEmit("cast", {tokEq}, {i64Arg})}, {lit(3)}, {}, {keepFalse}), tSzB});
        const RowValue isParent = bEmit("boolean_and", {bothAlive, bEmit("boolean_and", {lenMatch, allTokEq})});
        const RowValue matches =
            bEmit("boolean_and",
                  {bEmit("reshape", {isParent}, {lit(B), lit(K), lit(K), lit(1)}),
                   bEmit("equals", {bEmit("reshape", {lastChar}, {lit(B), lit(1), lit(K), lit(1)}),
                                    bEmit("reshape", {nbClsB}, {lit(1), lit(1), lit(1), lit(NC)})})});  // [B, K, K, NC]
        const RowValue matchedAnyK2 =
            bEmit("greater", {bEmit("reduce_sum", {bEmit("cast", {matches}, {i64Arg})}, {lit(2)}, {}, {keepFalse}),
                              zeroIB});  // [B, K, NC]
        const RowValue maskedExt =
            bEmit("Where", {matches, bEmit("reshape", {extNB}, {lit(B), lit(K), lit(1), lit(NC)}), negInfB});
        const RowValue mergedForK2 =
            bEmit("reduce_max", {maskedExt}, {lit(1), lit(3)}, {}, {keepFalse});  // [B, K]
        const RowValue stayNBMerged = emitLogAddExp(bn, stayNB, mergedForK2, negInfB, one1FB);
        const RowValue extNBDedup = bEmit("Where", {matchedAnyK2, negInfB, extNB});

        // Concatenate all M = K * C candidates and pick top K by total log-prob.
        const RowValue negInfExt =
            bEmit("tile", {bEmit("reshape", {negInfB}, {lit(1), lit(1)})}, {lit(B), lit(K * NC)});
        const RowValue candBlank = bEmit("concat", {stayBlank, negInfExt}, {lit(1)});  // [B, M]
        const RowValue candNB =
            bEmit("concat", {stayNBMerged, bEmit("reshape", {extNBDedup}, {lit(B), lit(K * NC)})}, {lit(1)});
        const RowValue candTot = emitLogAddExp(bn, candBlank, candNB, negInfB, one1FB);

        const int tkId = static_cast<int>(bn.size());
        RowGraphNode tkNode{"top_k", {candTot}, RowValue::node(tkId), {lit(K)}, {}, {ArgBinding::literalBoolArg(true)}};
        tkNode.moreResults = {RowValue::nodeResult(tkId, 1)};
        bn.push_back(std::move(tkNode));
        const RowValue topIdx = bEmit("cast", {RowValue::nodeResult(tkId, 1)}, {i64Arg});  // [B, K]

        const RowValue topFlatM =
            bEmit("reshape",
                  {bEmit("add", {bEmit("multiply", {bEmit("reshape", {bIotaB}, {lit(B), lit(1)}), mConstB}), topIdx})},
                  {lit(B * K)});
        const RowValue nextPBlank =
            bEmit("reshape",
                  {bEmit("gather", {bEmit("reshape", {candBlank}, {lit(B * M)}), topFlatM}, {lit(0)}, {}, {noCheck})},
                  {lit(B), lit(K)});
        const RowValue nextPNB =
            bEmit("reshape",
                  {bEmit("gather", {bEmit("reshape", {candNB}, {lit(B * M)}), topFlatM}, {lit(0)}, {}, {noCheck})},
                  {lit(B), lit(K)});
        const RowValue nextPTot = emitLogAddExp(bn, nextPBlank, nextPNB, negInfB, one1FB);

        // Reconstruct nextSeq [B, K, T] and nextLen [B, K] from topIdx.
        const RowValue isExt = bEmit("greater_equal", {topIdx, kConstB});
        const RowValue extFlat = bEmit("Where", {isExt, bEmit("subtract", {topIdx, kConstB}), zeroIB});
        const RowValue extParentK = bEmit("divide", {extFlat, ncConstB});
        const RowValue extCi = bEmit("subtract", {extFlat, bEmit("multiply", {extParentK, ncConstB})});
        const RowValue parentK = bEmit("Where", {isExt, extParentK, topIdx});
        const RowValue addedChar =
            bEmit("Where",
                  {isExt,
                   bEmit("reshape",
                         {bEmit("gather", {nbClsB, bEmit("reshape", {extCi}, {lit(B * K)})}, {lit(0)}, {}, {noCheck})},
                         {lit(B), lit(K)}),
                   negOneIB});
        const RowValue parentBK =
            bEmit("reshape",
                  {bEmit("add", {bEmit("multiply", {bEmit("reshape", {bIotaB}, {lit(B), lit(1)}), kConstB}), parentK})},
                  {lit(B * K)});
        const RowValue parentSeq =
            bEmit("reshape",
                  {bEmit("gather", {bEmit("reshape", {seq}, {lit(B * K), lit(T)}), parentBK}, {lit(0)}, {}, {noCheck})},
                  {lit(B), lit(K), lit(T)});
        const RowValue parentLen =
            bEmit("reshape",
                  {bEmit("gather", {bEmit("reshape", {len}, {lit(B * K)}), parentBK}, {lit(0)}, {}, {noCheck})},
                  {lit(B), lit(K)});
        const RowValue atAppend =
            bEmit("boolean_and",
                  {bEmit("reshape", {isExt}, {lit(B), lit(K), lit(1)}),
                   bEmit("equals", {bEmit("reshape", {tIotaB}, {lit(1), lit(1), lit(T)}),
                                    bEmit("reshape", {parentLen}, {lit(B), lit(K), lit(1)})})});
        const RowValue nextSeq =
            bEmit("Where", {atAppend, bEmit("reshape", {addedChar}, {lit(B), lit(K), lit(1)}), parentSeq});
        const RowValue nextLen = bEmit("Where", {isExt, bEmit("add", {parentLen, oneIB}), parentLen});

        const RowValue nextPack =
            bEmit("concat",
                  {bEmit("cast", {nextSeq}, {workArg}),
                   bEmit("reshape", {bEmit("cast", {nextLen}, {workArg})}, {lit(B), lit(K), lit(1)}),
                   bEmit("reshape", {nextPTot}, {lit(B), lit(K), lit(1)})},
                  {lit(2)});

        // Freeze batch elements with t >= seqLen[b].
        const RowValue activeB = bEmit("less", {tIdx, bEmit("reshape", {seqLenB}, {lit(B), lit(1)})});
        const RowValue activeB3 = bEmit("reshape", {activeB}, {lit(B), lit(1), lit(1)});
        bn.push_back(RowGraphNode{"Where", {activeB3, nextPack, outPack}, RowValue::output(0), {}, {}, {}});
        bn.push_back(RowGraphNode{"Where", {activeB3, nextSeq, seq}, RowValue::output(1), {}, {}, {}});
        bn.push_back(RowGraphNode{"Where", {activeB, nextLen, len}, RowValue::output(2), {}, {}, {}});
        bn.push_back(RowGraphNode{"Where", {activeB, nextPBlank, pBlank}, RowValue::output(3), {}, {}, {}});
        bn.push_back(RowGraphNode{"Where", {activeB, nextPNB, pNB}, RowValue::output(4), {}, {}, {}});

        const int loopId = static_cast<int>(nodes.size());
        RowGraphNode loopNode{"",
                              {initPack, initSeq, initLen, initPBlank, initPNB, tStart0, lpAll, seqLen64, nonBlankCls,
                               tIota, kIota, bIota, blank1I, oneI, zeroI, negOneI, negInf1, one1F, kConst1,
                               ncConst1, mConst1, cSz, tSz},
                              RowValue::node(loopId),
                              {lit(T)},
                              {},
                              {},
                              RowGraphNode::Kind::LOOP,
                              {std::move(body)},
                              /*carriedInputs=*/5,
                              /*carriedOutputs=*/5,
                              /*ordinalInput=*/5};
        nodes.push_back(std::move(loopNode));

        const RowValue finPack = RowValue::node(loopId);
        const RowValue finSeq =
            emit("cast", {emit("slice", {finPack}, {lit(0), lit(0), lit(0), lit(B), lit(K), lit(T)})}, {i64Arg});
        const RowValue finLen =
            emit("cast",
                 {emit("reshape", {emit("slice", {finPack}, {lit(0), lit(0), lit(T), lit(B), lit(K), lit(1)})},
                       {lit(B), lit(K)})},
                 {i64Arg});
        const RowValue finTot =
            emit("reshape", {emit("slice", {finPack}, {lit(0), lit(0), lit(T + 1), lit(B), lit(K), lit(1)})},
                 {lit(B), lit(K)});

        // Zero unused tail entries past finLen (matching ctcBeam.cpp writing only 0..seq_size-1).
        const RowValue finSeqClean =
            emit("Where",
                 {emit("less", {emit("reshape", {tIota}, {lit(1), lit(1), lit(T)}),
                                emit("reshape", {finLen}, {lit(B), lit(K), lit(1)})}),
                  finSeq, zeroI});
        const RowValue outSeq64 =
            (nbest == K) ? finSeqClean : emit("slice", {finSeqClean}, {lit(0), lit(0), lit(0), lit(B), lit(nbest), lit(T)});
        const RowValue outProbW =
            (nbest == K) ? finTot : emit("slice", {finTot}, {lit(0), lit(0), lit(B), lit(nbest)});
        const RowValue outLen64 =
            (nbest == K) ? finLen : emit("slice", {finLen}, {lit(0), lit(0), lit(B), lit(nbest)});
        nodes.push_back(RowGraphNode{"cast", {outSeq64}, RowValue::output(0), {out0Arg}, {}, {}});
        if (workT == out1T) {
          nodes.push_back(RowGraphNode{"identity", {outProbW}, RowValue::output(1), {}, {}, {}});
        } else {
          nodes.push_back(RowGraphNode{"cast", {outProbW}, RowValue::output(1), {out1Arg}, {}, {}});
        }
        nodes.push_back(RowGraphNode{"cast", {outLen64}, RowValue::output(2), {out2Arg}, {}, {}});
      }
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // cosine_distance_loss / mean_pairwssqerr_loss with tileToShape-sliced weights:
  // native cosineDistance.cpp:95 and meanPairWsSqErr.cpp:141 allow weights whose rank matches
  // (or is <=) E when ShapeUtils::areShapesBroadcastable(weights, E), calling
  // weights->tileToShape(E.shapeInfo()) which reads index 0 along any axis where E has extent 1
  // and weights has extent > 1 (shape::subArrayOffset). Static Unit-J RowGraphs only admit
  // weights broadcastable into E (weights[i] == 1 || weights[i] == E[i]), so handle the
  // slice-then-broadcast case here.
  if ((row->name == "cosine_distance_loss" || row->name == "mean_pairwssqerr_loss") &&
      s.inputs.size() == 3 && s.outputs.size() == 1 && isPlainFloat(s.outputs[0].type) &&
      !DataTypeUtils::isS(s.inputs[0].type) && !DataTypeUtils::isS(s.inputs[1].type) &&
      !DataTypeUtils::isS(s.inputs[2].type) && s.dArgs.empty() && s.sArgs.empty()) {
    const bool isCosine = (row->name == "cosine_distance_loss");
    const auto& preds = s.inputs[0].shape;
    const auto& wShape = s.inputs[1].shape;
    const auto& labels = s.inputs[2].shape;
    const LongType mode = s.iArgs.empty() ? 0 : s.iArgs[0];
    const LongType totalLen = s.inputs[0].elements();
    const LongType wLen = s.inputs[1].elements();
    if (preds == labels && !preds.empty() && totalLen > 0 && wLen > 1 && mode >= 0 && mode <= 3) {
      bool validOp = false;
      std::vector<LongType> eShape;
      int cosDim = 0;
      LongType pairN = 0;
      if (isCosine) {
        LongType dim = s.iArgs.size() > 1 ? s.iArgs[1] : 1;
        if (dim < 0) dim += static_cast<LongType>(preds.size());
        if (dim >= 0 && dim < static_cast<LongType>(preds.size())) {
          cosDim = static_cast<int>(dim);
          eShape = preds;
          eShape[static_cast<size_t>(cosDim)] = 1;
          validOp = true;
        }
      } else if (preds.size() >= 2 && preds[0] > 0 && (totalLen / preds[0]) > 1) {
        pairN = totalLen / preds[0];
        eShape.assign(preds.size(), 1);
        eShape[0] = preds[0];
        validOp = true;
      }
      const bool requireSameRank = (!isCosine || mode == 0);
      if (validOp && (requireSameRank ? (wShape.size() == eShape.size()) : (wShape.size() <= eShape.size()))) {
        const size_t lead = eShape.size() - wShape.size();
        bool compat = true;
        bool needsSlice = false;
        for (size_t i = 0; i < wShape.size(); ++i) {
          const LongType wd = wShape[i];
          const LongType ed = eShape[lead + i];
          if (wd != 1 && ed != 1 && wd != ed) {
            compat = false;
            break;
          }
          if (wd > 1 && ed == 1) needsSlice = true;
        }
        if (compat && needsSlice) {
          const DataType outType = s.outputs[0].type;
          const ArgBinding asOut = lit(static_cast<LongType>(outType));
          RowGraph graph;
          graph.opLabel = row->name.c_str();
          graph.realInputs = 3;
          graph.realOutputs = 1;
          graph.rank = -1;
          graph.anyRankInputs = {1};
          auto& nodes = graph.nodes;
          auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                          std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
            const int id = static_cast<int>(nodes.size());
            nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                         std::move(tArgs), std::move(bArgs)});
            return RowValue::node(id);
          };
          const RowValue pCast =
              (s.inputs[0].type == outType) ? RowValue::input(0) : emit("cast", {RowValue::input(0)}, {asOut});
          const RowValue wCast =
              (s.inputs[1].type == outType) ? RowValue::input(1) : emit("cast", {RowValue::input(1)}, {asOut});
          const RowValue lCast =
              (s.inputs[2].type == outType) ? RowValue::input(2) : emit("cast", {RowValue::input(2)}, {asOut});
          RowValue e;
          if (isCosine) {
            const RowValue prod = emit("multiply", {pCast, lCast});
            const RowValue dot =
                emit("reduce_sum", {prod}, {lit(cosDim)}, {}, {ArgBinding::literalBoolArg(true)});
            e = emit("rsub_scalar", {dot}, {}, {ArgBinding::literal(1.0)});
          } else {
            const LongType batch = preds[0];
            const RowValue p2 = emit("reshape", {pCast}, {lit(batch), lit(pairN)});
            const RowValue l2 = emit("reshape", {lCast}, {lit(batch), lit(pairN)});
            const RowValue diffs = emit("subtract", {p2, l2});
            const RowValue sumSq =
                emit("reduce_sum", {emit("multiply", {diffs, diffs})}, {lit(1)}, {}, {ArgBinding::literalBoolArg(true)});
            const RowValue sumD =
                emit("reduce_sum", {diffs}, {lit(1)}, {}, {ArgBinding::literalBoolArg(true)});
            const RowValue sqSum = emit("multiply", {sumD, sumD});
            const double pairScale = 2.0 / (static_cast<double>(pairN) * static_cast<double>(pairN - 1));
            const RowValue numE =
                emit("subtract", {emit("mul_scalar", {sumSq}, {}, {ArgBinding::literal(static_cast<double>(pairN))}),
                                  sqSum});
            const RowValue e2 = emit("mul_scalar", {numE}, {}, {ArgBinding::literal(pairScale)});
            std::vector<ArgBinding> eDims;
            for (LongType dVal : eShape) eDims.push_back(lit(dVal));
            e = emit("reshape", {e2}, std::move(eDims));
          }
          std::vector<ArgBinding> sliceArgs;
          sliceArgs.reserve(wShape.size() * 2);
          for (size_t i = 0; i < wShape.size(); ++i) sliceArgs.push_back(lit(0));
          for (size_t i = 0; i < wShape.size(); ++i) {
            sliceArgs.push_back(lit(std::min(wShape[i], eShape[lead + i])));
          }
          const RowValue wSliced = emit("slice", {wCast}, std::move(sliceArgs));
          const RowValue wBroad = emit("add", {emit("zeros_as", {e}), wSliced});
          const RowValue ew = emit("multiply", {e, wBroad});
          if (mode == 0) {
            nodes.push_back(RowGraphNode{"reshape", {ew}, RowValue::output(0), {ArgBinding::dimsOfOutput(0)}, {}, {}});
          } else if (mode == 1) {
            const RowValue flat = emit("reshape", {ew}, {lit(-1)});
            nodes.push_back(RowGraphNode{"reduce_sum", {flat}, RowValue::output(0), {lit(0)}, {},
                                         {ArgBinding::literalBoolArg(false)}});
          } else {
            const RowValue ewFlat = emit("reshape", {ew}, {lit(-1)});
            const RowValue num = emit("reduce_sum", {ewFlat}, {lit(0)}, {}, {ArgBinding::literalBoolArg(false)});
            RowValue den;
            if (mode == 2) {
              const RowValue wFlat = emit("reshape", {wBroad}, {lit(-1)});
              den = emit("reduce_sum", {wFlat}, {lit(0)}, {}, {ArgBinding::literalBoolArg(false)});
            } else {
              const RowValue nz = emit("cast", {emit("not_equals", {wBroad, emit("zeros_as", {wBroad})})}, {asOut});
              const RowValue nzFlat = emit("reshape", {nz}, {lit(-1)});
              den = emit("reduce_sum", {nzFlat}, {lit(0)}, {}, {ArgBinding::literalBoolArg(false)});
            }
            const RowValue z0 = emit("zeros_as", {den});
            const RowValue isZero = emit("equals", {den, z0});
            const RowValue safeDen = emit("Where", {isZero, emit("ones_as", {den}), den});
            const RowValue q = emit("divide", {num, safeDen});
            nodes.push_back(RowGraphNode{"Where", {isZero, z0, q}, RowValue::output(0), {}, {}, {}});
          }
          describeRowGraph(d, row, graph);
          return true;
        }
      }
    }
  }

  // dft: [..., N, ..., 2] complex [real, imag] discrete Fourier transform along normalized axis
  // (iArgs: [0]=axis default -2, [1]=inverse default 0, [2]=onesided default 0).
  if (row->name == "dft" && s.inputs.size() == 1 && s.outputs.size() == 1 &&
      s.inputs[0].shape.size() >= 2 && s.inputs[0].shape.back() == 2 &&
      s.outputs[0].shape.size() == s.inputs[0].shape.size() &&
      DataTypeUtils::isR(operandLiveType(s.inputs[0])) &&
      DataTypeUtils::isR(operandLiveType(s.outputs[0])) &&
      s.inputs[0].elements() > 0 && s.outputs[0].elements() > 0) {
    const auto& inShape = s.inputs[0].shape;
    const auto& outShape = s.outputs[0].shape;
    const int rank = static_cast<int>(inShape.size());
    LongType axis = s.iArgs.size() > 0 ? s.iArgs[0] : -2;
    if (axis < 0) axis += rank;
    const bool inverse = s.iArgs.size() > 1 && s.iArgs[1] != 0;
    const bool onesided = s.iArgs.size() > 2 && s.iArgs[2] != 0;
    if (axis >= 0 && axis < rank - 1) {
      const LongType N = inShape[static_cast<size_t>(axis)];
      const LongType M = onesided ? (N / 2 + 1) : N;
      bool shapeMatches = (N > 0 && M > 0 && outShape[static_cast<size_t>(axis)] == M && outShape.back() == 2);
      for (int i = 0; shapeMatches && i < rank - 1; ++i) {
        if (i != static_cast<int>(axis) && outShape[static_cast<size_t>(i)] != inShape[static_cast<size_t>(i)])
          shapeMatches = false;
      }
      if (shapeMatches) {
        LongType outer = 1;
        for (int i = 0; i < static_cast<int>(axis); ++i) outer *= inShape[static_cast<size_t>(i)];
        LongType inner = 1;
        for (int i = static_cast<int>(axis) + 1; i < rank - 1; ++i) inner *= inShape[static_cast<size_t>(i)];
        const LongType batch = outer * inner;
        const DataType inType = operandLiveType(s.inputs[0]);
        const DataType outType = operandLiveType(s.outputs[0]);
        const DataType accType =
            (inType == DataType::DOUBLE || outType == DataType::DOUBLE) ? DataType::DOUBLE : DataType::FLOAT32;
        RowGraph graph;
        graph.opLabel = "dft";
        graph.realInputs = 1;
        graph.realOutputs = 1;
        graph.rank = -1;
        auto& nodes = graph.nodes;
        auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                        std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
          const int id = static_cast<int>(nodes.size());
          nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                       std::move(tArgs), std::move(bArgs)});
          return RowValue::node(id);
        };
        const RowValue xAcc =
            (inType == accType) ? RowValue::input(0)
                                : emit("cast", {RowValue::input(0)}, {lit(static_cast<LongType>(accType))});
        const RowValue x4 = emit("reshape", {xAcc}, {lit(outer), lit(N), lit(inner), lit(2)});
        const RowValue xT = (inner == 1) ? x4 : emit("transpose", {x4}, {lit(0), lit(2), lit(1), lit(3)});
        const RowValue x3 = emit("reshape", {xT}, {lit(batch), lit(N), lit(2)});
        const RowValue reIn =
            emit("reshape", {emit("slice", {x3}, {lit(0), lit(0), lit(0), lit(batch), lit(N), lit(1)})},
                 {lit(batch), lit(N)});
        const RowValue imIn =
            emit("reshape", {emit("slice", {x3}, {lit(0), lit(0), lit(1), lit(batch), lit(N), lit(1)})},
                 {lit(batch), lit(N)});
        // Construct n = [0..N-1] and k = [0..M-1] in accType without host constant buffers.
        const RowValue row0 = emit("reshape", {emit("slice", {reIn}, {lit(0), lit(0), lit(1), lit(N)})}, {lit(N)});
        const RowValue onesN = emit("ones_as", {row0});
        const RowValue n1d = emit("subtract", {emit("cumsum", {onesN}, {lit(0), lit(0)}), onesN});
        const RowValue nCol = emit("reshape", {n1d}, {lit(N), lit(1)});
        const RowValue k1d = (M == N) ? n1d : emit("slice", {n1d}, {lit(0), lit(M)});
        const RowValue kRow = emit("reshape", {k1d}, {lit(1), lit(M)});
        const double angleCoeff =
            (inverse ? 2.0 : -2.0) * 3.14159265358979323846 / static_cast<double>(N);
        const RowValue angle =
            emit("mul_scalar", {emit("multiply", {nCol, kRow})}, {}, {ArgBinding::literal(angleCoeff)});
        RowValue cMat = emit("cos", {angle});
        RowValue sMat = emit("sin", {angle});
        if (inverse && N > 1) {
          const double invN = 1.0 / static_cast<double>(N);
          cMat = emit("mul_scalar", {cMat}, {}, {ArgBinding::literal(invN)});
          sMat = emit("mul_scalar", {sMat}, {}, {ArgBinding::literal(invN)});
        }
        const std::vector<ArgBinding> mmNoTrans = {lit(0), lit(0)};
        const RowValue reOut =
            emit("subtract", {emit("matmul", {reIn, cMat}, mmNoTrans), emit("matmul", {imIn, sMat}, mmNoTrans)});
        const RowValue imOut =
            emit("add", {emit("matmul", {reIn, sMat}, mmNoTrans), emit("matmul", {imIn, cMat}, mmNoTrans)});
        const RowValue reCol = emit("reshape", {reOut}, {lit(batch), lit(M), lit(1)});
        const RowValue imCol = emit("reshape", {imOut}, {lit(batch), lit(M), lit(1)});
        const RowValue out3 = emit("concat", {reCol, imCol}, {lit(2)});
        const RowValue out4 = emit("reshape", {out3}, {lit(outer), lit(inner), lit(M), lit(2)});
        const RowValue out4T = (inner == 1) ? out4 : emit("transpose", {out4}, {lit(0), lit(2), lit(1), lit(3)});
        std::vector<ArgBinding> outDims;
        outDims.reserve(static_cast<size_t>(rank));
        for (LongType ext : outShape) outDims.push_back(lit(ext));
        if (accType == outType) {
          nodes.push_back(RowGraphNode{"reshape", {out4T}, RowValue::output(0), std::move(outDims), {}, {}});
        } else {
          const RowValue reshaped = emit("reshape", {out4T}, std::move(outDims));
          nodes.push_back(
              RowGraphNode{"cast", {reshaped}, RowValue::output(0), {lit(static_cast<LongType>(outType))}, {}, {}});
        }
        describeRowGraph(d, row, graph);
        return true;
      }
    }
  }

  // Empty-sparsity and one-side-empty sparse conversions/ops:
  // When nnz == 0 (or one operand of csr_add is empty), the static dense-scatter RowGraphs in RowGraph.cpp
  // cannot touch 0-length tensors, so synthesize a minimal zero/copy RowGraph directly.
  if (row->name == "csr_to_dense" || row->name == "csc_to_dense" || row->name == "bsr_to_dense") {
    if (s.inputs.size() == 3 && s.outputs.size() == 1 && s.inputs[0].elements() == 0 && s.inputs[2].elements() > 0 &&
        s.outputs[0].shape.size() == 2 && s.outputs[0].elements() > 0) {
      auto lit = [](LongType v) { return ArgBinding::literal(v); };
      RowGraph graph;
      graph.opLabel = row->name.c_str();
      graph.realInputs = 3;
      graph.realOutputs = 1;
      graph.rank = -1;
      graph.anyRankInputs = {1, 2};
      auto& nodes = graph.nodes;
      auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {}) {
        const int id = static_cast<int>(nodes.size());
        nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs), {}, {}});
        return RowValue::node(id);
      };
      const RowValue z1 =
          emit("cast", {emit("zeros_as", {emit("reshape", {emit("slice", {RowValue::input(2)}, {lit(0), lit(1)})}, {lit(1)})})},
               {ArgBinding::typeOfOutput(0)});
      const RowValue z2d = emit("reshape", {z1}, {lit(1), lit(1)});
      nodes.push_back(RowGraphNode{"tile", {z2d}, RowValue::output(0),
                                   {lit(s.outputs[0].shape[0]), lit(s.outputs[0].shape[1])}, {}, {}});
      describeRowGraph(d, row, graph);
      return true;
    }
  }
  if (row->name == "csr_add" && s.inputs.size() == 6 && s.outputs.size() == 3 &&
      (s.inputs[0].elements() == 0 || s.inputs[3].elements() == 0)) {
    const LongType annz = s.inputs[0].elements();
    const LongType bnnz = s.inputs[3].elements();
    if (annz == 0 && bnnz > 0 && s.outputs[0].elements() == bnnz) {
      RowGraph graph;
      graph.opLabel = "csr_add";
      graph.realInputs = 6;
      graph.realOutputs = 3;
      graph.rank = -1;
      graph.anyRankInputs = {1, 2, 3, 4, 5};
      graph.nodes.push_back(
          RowGraphNode{"cast", {RowValue::input(3)}, RowValue::output(0), {ArgBinding::typeOfOutput(0)}, {}, {}});
      graph.nodes.push_back(
          RowGraphNode{"cast", {RowValue::input(4)}, RowValue::output(1), {ArgBinding::typeOfOutput(1)}, {}, {}});
      graph.nodes.push_back(
          RowGraphNode{"cast", {RowValue::input(5)}, RowValue::output(2), {ArgBinding::typeOfOutput(2)}, {}, {}});
      describeRowGraph(d, row, graph);
      return true;
    }
    if (bnnz == 0 && annz > 0 && s.outputs[0].elements() == annz) {
      RowGraph graph;
      graph.opLabel = "csr_add";
      graph.realInputs = 6;
      graph.realOutputs = 3;
      graph.rank = -1;
      graph.anyRankInputs = {1, 2, 3, 4, 5};
      graph.nodes.push_back(
          RowGraphNode{"cast", {RowValue::input(0)}, RowValue::output(0), {ArgBinding::typeOfOutput(0)}, {}, {}});
      graph.nodes.push_back(
          RowGraphNode{"cast", {RowValue::input(1)}, RowValue::output(1), {ArgBinding::typeOfOutput(1)}, {}, {}});
      graph.nodes.push_back(
          RowGraphNode{"cast", {RowValue::input(2)}, RowValue::output(2), {ArgBinding::typeOfOutput(2)}, {}, {}});
      describeRowGraph(d, row, graph);
      return true;
    }
  }
  if ((row->name == "csr_to_csc" || row->name == "coo_to_csr" || row->name == "csr_add" ||
       row->name == "csr_to_bsr" || row->name == "csr_spgemm" || row->name == "csr_subgraph_extract") &&
      s.outputs.size() == 3 && s.outputs[0].elements() == 0 && s.outputs[1].elements() == 0 &&
      s.outputs[2].shape.size() == 1 && s.outputs[2].elements() > 0) {
    int seedInput = -1;
    for (size_t i = 0; i < s.inputs.size(); ++i) {
      if (!s.inputs[i].shape.empty()) {
        seedInput = static_cast<int>(i);
        if (s.inputs[i].elements() > 0) break;
      }
    }
    if (seedInput >= 0) {
      auto lit = [](LongType v) { return ArgBinding::literal(v); };
      RowGraph graph;
      graph.opLabel = row->name.c_str();
      graph.realInputs = static_cast<int>(s.inputs.size());
      graph.realOutputs = 3;
      graph.rank = -1;
      for (int i = 1; i < graph.realInputs; ++i) graph.anyRankInputs.push_back(i);
      auto& nodes = graph.nodes;
      auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {}) {
        const int id = static_cast<int>(nodes.size());
        nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs), {}, {}});
        return RowValue::node(id);
      };
      const RowValue zeroScalar = emit("zeros_as", {emit("size_at", {RowValue::input(seedInput)}, {lit(0)})});
      const RowValue zeroVec1 = emit("reshape", {zeroScalar}, {lit(1)});
      const RowValue z0 = emit("cast", {zeroVec1}, {ArgBinding::typeOfOutput(0)});
      nodes.push_back(RowGraphNode{"slice", {z0}, RowValue::output(0), {lit(0), lit(0)}, {}, {}});
      const RowValue z1 = emit("cast", {zeroVec1}, {ArgBinding::typeOfOutput(1)});
      nodes.push_back(RowGraphNode{"slice", {z1}, RowValue::output(1), {lit(0), lit(0)}, {}, {}});
      const LongType ptrLen = s.outputs[2].elements();
      if (ptrLen == 1) {
        nodes.push_back(RowGraphNode{"cast", {zeroVec1}, RowValue::output(2), {ArgBinding::typeOfOutput(2)}, {}, {}});
      } else {
        const RowValue z2 = emit("cast", {zeroVec1}, {ArgBinding::typeOfOutput(2)});
        nodes.push_back(RowGraphNode{"tile", {z2}, RowValue::output(2), {lit(ptrLen)}, {}, {}});
      }
      describeRowGraph(d, row, graph);
      return true;
    }
  }
  if (row->name == "csr_spgemm_bp" && s.inputs.size() == 9 && s.outputs.size() == 2 &&
      (s.inputs[0].elements() == 0 || s.inputs[3].elements() == 0 || s.inputs[8].elements() == 0)) {
    auto lit = [](LongType v) { return ArgBinding::literal(v); };
    RowGraph graph;
    graph.opLabel = "csr_spgemm_bp";
    graph.realInputs = 9;
    graph.realOutputs = 2;
    graph.rank = -1;
    graph.anyRankInputs = {1, 2, 3, 4, 5, 6, 7, 8};
    auto& nodes = graph.nodes;
    auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {}) {
      const int id = static_cast<int>(nodes.size());
      nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs), {}, {}});
      return RowValue::node(id);
    };
    const RowValue zeroScalar = emit("zeros_as", {emit("size_at", {RowValue::input(2)}, {lit(0)})});
    const RowValue zeroVec1 = emit("reshape", {zeroScalar}, {lit(1)});
    for (int o = 0; o < 2; ++o) {
      const int inIdx = (o == 0) ? 0 : 3;
      if (s.outputs[static_cast<size_t>(o)].elements() == 0) {
        const RowValue z = emit("cast", {zeroVec1}, {ArgBinding::typeOfOutput(o)});
        nodes.push_back(RowGraphNode{"slice", {z}, RowValue::output(o), {lit(0), lit(0)}, {}, {}});
      } else {
        const RowValue c = emit("cast", {RowValue::input(inIdx)}, {ArgBinding::typeOfOutput(o)});
        nodes.push_back(RowGraphNode{"zeros_as", {c}, RowValue::output(o), {}, {}, {}});
      }
    }
    describeRowGraph(d, row, graph);
    return true;
  }
  if (row->name == "csr_subgraph_extract_bp" && s.inputs.size() == 5 && s.outputs.size() == 1 &&
      (s.inputs[0].elements() == 0 || s.inputs[3].elements() == 0 || s.inputs[4].elements() == 0)) {
    auto lit = [](LongType v) { return ArgBinding::literal(v); };
    RowGraph graph;
    graph.opLabel = "csr_subgraph_extract_bp";
    graph.realInputs = 5;
    graph.realOutputs = 1;
    graph.rank = -1;
    graph.anyRankInputs = {1, 2, 3, 4};
    auto& nodes = graph.nodes;
    auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {}) {
      const int id = static_cast<int>(nodes.size());
      nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs), {}, {}});
      return RowValue::node(id);
    };
    if (s.outputs[0].elements() == 0) {
      const RowValue zeroScalar = emit("zeros_as", {emit("size_at", {RowValue::input(2)}, {lit(0)})});
      const RowValue zeroVec1 = emit("reshape", {zeroScalar}, {lit(1)});
      const RowValue z = emit("cast", {zeroVec1}, {ArgBinding::typeOfOutput(0)});
      nodes.push_back(RowGraphNode{"slice", {z}, RowValue::output(0), {lit(0), lit(0)}, {}, {}});
    } else {
      const RowValue c = emit("cast", {RowValue::input(0)}, {ArgBinding::typeOfOutput(0)});
      nodes.push_back(RowGraphNode{"zeros_as", {c}, RowValue::output(0), {}, {}, {}});
    }
    describeRowGraph(d, row, graph);
    return true;
  }

  // compat_sparse_to_dense(indices, shape, values[, default]) -> dense scatter_nd_update over default/zero base.
  if (row->name == "compat_sparse_to_dense" && (s.inputs.size() == 3 || s.inputs.size() == 4) &&
      s.outputs.size() == 1) {
    const auto& idxShape = s.inputs[0].shape;
    const auto& valShape = s.inputs[2].shape;
    const auto& outShape = s.outputs[0].shape;
    const DataType outType = s.outputs[0].type;
    const int outRank = static_cast<int>(outShape.size());
    const LongType numTuples = idxShape.empty() ? 1 : idxShape[0];
    const bool validIdx = (idxShape.size() == 2 && idxShape[1] == outRank) ||
                          (idxShape.size() <= 1 && outRank == 1);
    const bool scalarVal = valShape.empty() || (valShape.size() == 1 && valShape[0] == 1 && numTuples != 1);
    const bool validVal = scalarVal || (valShape.size() == 1 && valShape[0] == numTuples);
    if (validIdx && validVal && outRank >= 1 && s.outputs[0].elements() > 0 && !DataTypeUtils::isS(outType)) {
      RowGraph graph;
      graph.opLabel = "compat_sparse_to_dense";
      graph.realInputs = static_cast<int>(s.inputs.size());
      graph.realOutputs = 1;
      graph.rank = -1;
      for (int i = 1; i < graph.realInputs; ++i) graph.anyRankInputs.push_back(i);
      auto& nodes = graph.nodes;
      auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                      std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
        const int id = static_cast<int>(nodes.size());
        nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                     std::move(tArgs), std::move(bArgs)});
        return RowValue::node(id);
      };
      std::vector<ArgBinding> onesRank(static_cast<size_t>(outRank), lit(1));
      std::vector<ArgBinding> outDims;
      for (LongType ext : outShape) outDims.push_back(lit(ext));
      RowValue base = RowValue::node(0);
      if (s.inputs.size() == 4) {
        const RowValue defCast = s.inputs[3].type == outType ? RowValue::input(3)
                                                             : emit("cast", {RowValue::input(3)}, {lit(static_cast<LongType>(outType))});
        const RowValue defRank = emit("reshape", {defCast}, onesRank);
        base = emit("tile", {defRank}, outDims);
      } else {
        const RowValue seed = emit("size_at", {emit("reshape", {RowValue::input(1)}, {lit(-1)})}, {lit(0)});
        const RowValue z1 = emit("cast", {emit("zeros_as", {seed})}, {lit(static_cast<LongType>(outType))});
        const RowValue zRank = emit("reshape", {z1}, onesRank);
        base = emit("tile", {zRank}, outDims);
      }
      if (numTuples == 0) {
        nodes.push_back(RowGraphNode{"identity", {base}, RowValue::output(0), {}, {}, {}});
      } else {
        const RowValue idx64 = s.inputs[0].type == DataType::INT64
                                   ? RowValue::input(0)
                                   : emit("cast", {RowValue::input(0)}, {lit(static_cast<LongType>(DataType::INT64))});
        const RowValue idx2d = emit("reshape", {idx64}, {lit(numTuples), lit(outRank)});
        RowValue vals = s.inputs[2].type == outType
                            ? RowValue::input(2)
                            : emit("cast", {RowValue::input(2)}, {lit(static_cast<LongType>(outType))});
        if (scalarVal) {
          vals = emit("tile", {emit("reshape", {vals}, {lit(1)})}, {lit(numTuples)});
        } else {
          vals = emit("reshape", {vals}, {lit(numTuples)});
        }
        nodes.push_back(RowGraphNode{"scatter_nd_update", {base, idx2d, vals}, RowValue::output(0), {}, {},
                                     {ArgBinding::literalBoolArg(true), ArgBinding::literalBoolArg(true)}});
      }
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // hashcode: 32-element tree of r = 31 * r + longBytes(x) (wrapping INT64) via exact cumprod powers of 31.
  if (row->name == "hashcode" && s.inputs.size() == 1 && s.outputs.size() == 1 &&
      s.outputs[0].type == DataType::INT64 && s.outputs[0].shape.empty() && !DataTypeUtils::isS(s.inputs[0].type)) {
    const LongType n = s.inputs[0].elements();
    const DataType inType = s.inputs[0].type;
    RowGraph graph;
    graph.opLabel = "hashcode";
    graph.realInputs = 1;
    graph.realOutputs = 1;
    graph.rank = -1;
    auto& nodes = graph.nodes;
    auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                    std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
      const int id = static_cast<int>(nodes.size());
      nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                   std::move(tArgs), std::move(bArgs)});
      return RowValue::node(id);
    };
    const ArgBinding int64Type = lit(static_cast<LongType>(DataType::INT64));
    const ArgBinding int32Type = lit(static_cast<LongType>(DataType::INT32));
    const ArgBinding float32Type = lit(static_cast<LongType>(DataType::FLOAT32));
    if (n == 0) {
      const RowValue zeroScalar =
          emit("zeros_as", {emit("size_at", {RowValue::input(0)}, {lit(0)})});
      nodes.push_back(RowGraphNode{"add_scalar", {zeroScalar}, RowValue::output(0), {}, {ArgBinding::literal(1.0)}, {}});
    } else {
      const RowValue flat = emit("reshape", {RowValue::input(0)}, {lit(n)});
      RowValue cur = flat;
      if (inType == DataType::DOUBLE) {
        cur = emit("bitcast", {flat}, {int64Type});
      } else if (inType == DataType::FLOAT32) {
        cur = emit("cast", {emit("bitcast", {flat}, {int32Type})}, {int64Type});
      } else if (inType == DataType::HALF || inType == DataType::BFLOAT16 || inType == DataType::FLOAT8 ||
                 inType == DataType::FLOAT8_E5M2) {
        cur = emit("cast", {emit("bitcast", {emit("cast", {flat}, {float32Type})}, {int32Type})}, {int64Type});
      } else if (inType != DataType::INT64) {
        cur = emit("cast", {flat}, {int64Type});
      }
      // Build exact wrapping INT64 powers weights32 = [31^31, 31^30, ..., 31^0] and bias32 = 31^32.
      // Note: slice on 1D with size 1 returns a rank-0 scalar (slice.cpp:269), so reshape thirtyOne1 to [1]
      // before tile({32}) and guard rem == 1 without a rank-0 reduce_sum.
      const RowValue zeroScalar = emit("zeros_as", {emit("slice", {cur}, {lit(0), lit(1)})});
      const RowValue thirtyOneScalar = emit("add_scalar", {zeroScalar}, {}, {ArgBinding::literal(31.0)});
      const RowValue thirtyOne1 = emit("reshape", {thirtyOneScalar}, {lit(1)});
      const RowValue thirtyOnes32 = emit("tile", {thirtyOne1}, {lit(32)});
      const RowValue weights32 = emit("cumprod", {thirtyOnes32}, {lit(1), lit(1), lit(0)});
      const RowValue weights32Row = emit("reshape", {weights32}, {lit(1), lit(32)});
      const RowValue bias32 = emit("multiply", {emit("slice", {weights32}, {lit(0), lit(1)}), thirtyOneScalar});
      const ArgBinding keepFalse = ArgBinding::literalBoolArg(false);
      const ArgBinding keepTrue = ArgBinding::literalBoolArg(true);
      LongType count = n;
      bool firstLevel = true;
      while (count > 1 || firstLevel) {
        firstLevel = false;
        const LongType fullBlocks = count / 32;
        const LongType rem = count % 32;
        RowValue fullHashes = RowValue::node(0);
        if (fullBlocks > 0) {
          const RowValue fullSlice = (rem == 0) ? cur : emit("slice", {cur}, {lit(0), lit(fullBlocks * 32)});
          const RowValue full2d = emit("reshape", {fullSlice}, {lit(fullBlocks), lit(32)});
          const RowValue prod = emit("multiply", {full2d, weights32Row});
          const RowValue sum = emit("reduce_sum", {prod}, {lit(1)}, {}, {keepFalse});
          fullHashes = emit("add", {sum, bias32});
        }
        if (rem > 0) {
          const RowValue tailSlice = (fullBlocks == 0) ? cur : emit("slice", {cur}, {lit(fullBlocks * 32), lit(rem)});
          const RowValue wTail = emit("slice", {weights32}, {lit(32 - rem), lit(rem)});
          const RowValue biasTail = emit("slice", {weights32}, {lit(31 - rem), lit(1)});
          RowValue tailHash = RowValue::node(0);
          if (rem == 1) {
            const RowValue tail1 = emit("reshape", {tailSlice}, {lit(1)});
            tailHash = emit("add", {tail1, biasTail});
          } else {
            const RowValue prod = emit("multiply", {tailSlice, wTail});
            const RowValue sum = emit("reduce_sum", {prod}, {lit(0)}, {}, {keepTrue});
            tailHash = emit("reshape", {emit("add", {sum, biasTail})}, {lit(1)});
          }
          cur = (fullBlocks > 0) ? emit("concat", {fullHashes, tailHash}, {lit(0)}) : tailHash;
        } else {
          cur = fullHashes;
        }
        count = fullBlocks + (rem > 0 ? 1 : 0);
      }
      // slice(cur, {0, 1}) on 1D [1] produces a rank-0 scalar (slice.cpp:269).
      nodes.push_back(RowGraphNode{"slice", {cur}, RowValue::output(0), {lit(0), lit(1)}, {}, {}});
    }
    describeRowGraph(d, row, graph);
    return true;
  }

  // broadcastgradientargs(s0, s1) -> (r0, r1): TF BroadcastGradientArgs over constant/keyed shape vectors.
  if (row->name == "broadcastgradientargs" && s.inputs.size() == 2 && s.outputs.size() == 2 &&
      s.inputs[0].holdsValues() && s.inputs[1].holdsValues()) {
    const auto& v0 = s.inputs[0].values;
    const auto& v1 = s.inputs[1].values;
    const LongType rank0 = static_cast<LongType>(v0.size());
    const LongType rank1 = static_cast<LongType>(v1.size());
    const LongType rank = rank0 > rank1 ? rank0 : rank1;
    std::vector<LongType> axes[2];
    bool ok = true;
    for (LongType ax = 0; ax < rank && ok; ++ax) {
      const double d0 = ax < rank - rank0 ? 1.0 : v0[static_cast<size_t>(ax - (rank - rank0))];
      const double d1 = ax < rank - rank1 ? 1.0 : v1[static_cast<size_t>(ax - (rank - rank1))];
      const LongType e0 = static_cast<LongType>(d0);
      const LongType e1 = static_cast<LongType>(d1);
      if (std::floor(d0) != d0 || std::floor(d1) != d1 || e0 < 0 || e1 < 0 || (e0 != 1 && e1 != 1 && e0 != e1)) {
        ok = false;
      } else {
        if (e0 == 1) axes[0].push_back(ax);
        if (e1 == 1) axes[1].push_back(ax);
      }
    }
    if (ok && static_cast<LongType>(axes[0].size()) == s.outputs[0].elements() &&
        static_cast<LongType>(axes[1].size()) == s.outputs[1].elements()) {
      RowGraph graph;
      graph.opLabel = "broadcastgradientargs";
      graph.realInputs = 2;
      graph.realOutputs = 2;
      graph.rank = -1;
      graph.anyRankInputs = {1};
      auto& nodes = graph.nodes;
      auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                      std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
        const int id = static_cast<int>(nodes.size());
        nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                     std::move(tArgs), std::move(bArgs)});
        return RowValue::node(id);
      };
      if (rank0 == 0 && rank1 == 0) {
        nodes.push_back(RowGraphNode{"cast", {RowValue::input(0)}, RowValue::output(0),
                                     {ArgBinding::typeOfOutput(0)}, {}, {}});
        nodes.push_back(RowGraphNode{"cast", {RowValue::input(0)}, RowValue::output(1),
                                     {ArgBinding::typeOfOutput(1)}, {}, {}});
      } else {
        const int nonEmptyInput = rank0 > 0 ? 0 : 1;
        const LongType nonEmptyRank = rank0 > 0 ? rank0 : rank1;
        const RowValue zeroScalar = emit(
            "zeros_as", {emit("size_at", {emit("reshape", {RowValue::input(nonEmptyInput)}, {lit(nonEmptyRank)})},
                              {lit(0)})});
        const RowValue zeroVec1 = emit("reshape", {zeroScalar}, {lit(1)});
        for (int o = 0; o < 2; ++o) {
          const ArgBinding outType = ArgBinding::typeOfOutput(o);
          const RowValue z1 = emit("cast", {zeroVec1}, {outType});
          if (axes[o].empty()) {
            nodes.push_back(RowGraphNode{"slice", {z1}, RowValue::output(o), {lit(0), lit(0)}, {}, {}});
          } else if (axes[o].size() == 1) {
            nodes.push_back(RowGraphNode{"add_scalar", {z1}, RowValue::output(o), {},
                                         {ArgBinding::literal(static_cast<double>(axes[o][0]))}, {}});
          } else {
            std::vector<RowValue> elems;
            elems.reserve(axes[o].size());
            for (LongType ax : axes[o]) {
              elems.push_back(emit("add_scalar", {z1}, {}, {ArgBinding::literal(static_cast<double>(ax))}));
            }
            while (elems.size() > 1) {
              std::vector<RowValue> next;
              for (size_t k = 0; k + 1 < elems.size(); k += 2) {
                if (elems.size() == 2) {
                  nodes.push_back(
                      RowGraphNode{"concat", {elems[k], elems[k + 1]}, RowValue::output(o), {lit(0)}, {}, {}});
                  next.clear();
                  break;
                }
                next.push_back(emit("concat", {elems[k], elems[k + 1]}, {lit(0)}));
              }
              if (!next.empty() && elems.size() % 2 == 1) next.push_back(elems.back());
              elems = std::move(next);
            }
          }
        }
      }
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // histogram_fixed_width: 3-input (values, range, nbins) form for float/integer, and 2-input integer form.
  // Exact integer binning matches helpers/histogramFixedWidth.h (histogramFixedWidthIntegerBin):
  // value < left -> 0; value >= right -> nbins - 1; else floor((uint64(value) - uint64(left)) * nbins /
  // (uint64(right) - uint64(left))), using exact 64-bit math for <=32-bit storage and exact 96-bit (hi, lo)
  // double-seeded refinement for INT64/UINT64.
  if (row->name == "histogram_fixed_width" && (s.inputs.size() == 2 || s.inputs.size() == 3) &&
      s.outputs.size() == 1 && s.inputs[0].elements() > 0 && s.inputs[1].shape.size() == 1 &&
      s.inputs[1].shape[0] == 2 && s.outputs[0].shape.size() == 1 && s.outputs[0].shape[0] >= 1) {
    const DataType in0 = s.inputs[0].type;
    const DataType in1 = s.inputs[1].type;
    const DataType out0 = s.outputs[0].type;
    const LongType nbins = s.outputs[0].shape[0];
    const bool isIntIn = DataTypeUtils::isZ(in0) && in0 != DataType::BOOL;
    const bool isFloatIn =
        in0 == DataType::HALF || in0 == DataType::BFLOAT16 || in0 == DataType::FLOAT32 || in0 == DataType::DOUBLE;
    const bool validRange =
        in1 != DataType::BOOL && in1 != DataType::FLOAT8 && in1 != DataType::FLOAT8_E5M2 &&
        (DataTypeUtils::isR(in1) || DataTypeUtils::isZ(in1));
    const bool validOut = DataTypeUtils::isZ(out0) && out0 != DataType::BOOL;
    if ((isIntIn || (isFloatIn && s.inputs.size() == 3)) && validRange && validOut &&
        nbins <= 2147483647LL) {
      RowGraph graph;
      graph.opLabel = "histogram_fixed_width";
      graph.realInputs = static_cast<int>(s.inputs.size());
      graph.realOutputs = 1;
      graph.rank = -1;
      for (int idx = 1; idx < graph.realInputs; ++idx) graph.anyRankInputs.push_back(idx);
      auto& nodes = graph.nodes;
      auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                      std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {},
                      RowGraphNode::Kind nodeKind = RowGraphNode::Kind::CALL) {
        const int id = static_cast<int>(nodes.size());
        RowGraphNode node{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                          std::move(tArgs), std::move(bArgs)};
        node.nodeKind = nodeKind;
        nodes.push_back(std::move(node));
        return RowValue::node(id);
      };
      const ArgBinding int64Type = lit(static_cast<LongType>(DataType::INT64));
      const ArgBinding uint64Type = lit(static_cast<LongType>(DataType::UINT64));
      const ArgBinding doubleType = lit(static_cast<LongType>(DataType::DOUBLE));
      const ArgBinding in0Type = lit(static_cast<LongType>(in0));
      const ArgBinding numBinsDim = ArgBinding::dimsOfOutput(0);

      const RowValue xFlat = emit("reshape", {RowValue::input(0)}, {lit(-1)});
      const RowValue zero64 = emit("cast", {emit("zeros_as", {xFlat})}, {int64Type});
      const RowValue ones64 = emit("add_scalar", {zero64}, {}, {ArgBinding::literal(1.0)});
      RowValue keys = zero64;
      if (nbins > 1) {
        const RowValue rangeC =
            (in1 == in0) ? RowValue::input(1) : emit("cast", {RowValue::input(1)}, {in0Type});
        const RowValue range2d = emit("reshape", {rangeC}, {lit(2), lit(1)});
        const RowValue left = emit("reshape", {emit("slice", {range2d}, {lit(0), lit(0), lit(1), lit(1)})}, {lit(1)});
        const RowValue right = emit("reshape", {emit("slice", {range2d}, {lit(1), lit(0), lit(1), lit(1)})}, {lit(1)});
        const RowValue lastBin64 =
            emit("add_scalar", {zero64}, {}, {ArgBinding::literal(static_cast<double>(nbins - 1))});
        if (isFloatIn) {
          const RowValue nbinsScalar =
              emit("cast",
                   {emit("add_scalar", {emit("cast", {emit("zeros_as", {left})}, {int64Type})}, {},
                         {ArgBinding::literal(static_cast<double>(nbins))})},
                   {in0Type});
          const RowValue span = emit("subtract", {right, left});
          const RowValue binWidth = emit("divide", {span, nbinsScalar});
          const RowValue secondEdge = emit("add", {left, binWidth});
          const RowValue lastButOne = emit("subtract", {right, binWidth});
          const RowValue offset = emit("subtract", {xFlat, left});
          const RowValue scaled = emit("divide", {offset, binWidth});
          const RowValue floored = emit("Floor", {scaled});
          const RowValue rawBin = emit("cast", {floored}, {int64Type});
          const RowValue isHigh = emit("greater_equal", {xFlat, lastButOne});
          const RowValue clampedHigh = emit("Where", {isHigh, lastBin64, rawBin});
          const RowValue isLow = emit("less", {xFlat, secondEdge});
          keys = emit("Where", {isLow, zero64, clampedHigh});
        } else {
          const RowValue isLow = emit("less", {xFlat, left});
          const RowValue isHigh = emit("greater_equal", {xFlat, right});
          const RowValue inMid =
              emit("boolean_and", {emit("greater_equal", {xFlat, left}), emit("less", {xFlat, right})});
          const RowValue zeroU64_1 = emit("cast", {emit("zeros_as", {left})}, {uint64Type});
          const RowValue oneU64_1 = emit("add_scalar", {zeroU64_1}, {}, {ArgBinding::literal(1.0)});
          const RowValue nbinsU64_1 =
              emit("add_scalar", {zeroU64_1}, {}, {ArgBinding::literal(static_cast<double>(nbins))});
          const RowValue zeroU64_N = emit("cast", {zero64}, {uint64Type});
          RowValue offsetRaw = zeroU64_N;
          RowValue spanRaw = oneU64_1;
          if (in0 == DataType::INT64) {
            const RowValue xU = emit("bitcast", {xFlat}, {uint64Type});
            const RowValue lU = emit("bitcast", {left}, {uint64Type});
            const RowValue rU = emit("bitcast", {right}, {uint64Type});
            offsetRaw = emit("subtract", {xU, lU});
            spanRaw = emit("subtract", {rU, lU});
          } else if (in0 == DataType::UINT64) {
            offsetRaw = emit("subtract", {xFlat, left});
            spanRaw = emit("subtract", {right, left});
          } else if (in0 == DataType::INT8 || in0 == DataType::INT16 || in0 == DataType::INT32) {
            const RowValue x64 = emit("cast", {xFlat}, {int64Type});
            const RowValue l64 = emit("cast", {left}, {int64Type});
            const RowValue r64 = emit("cast", {right}, {int64Type});
            offsetRaw = emit("bitcast", {emit("subtract", {x64, l64})}, {uint64Type});
            spanRaw = emit("bitcast", {emit("subtract", {r64, l64})}, {uint64Type});
          } else {
            const RowValue xU = emit("cast", {xFlat}, {uint64Type});
            const RowValue lU = emit("cast", {left}, {uint64Type});
            const RowValue rU = emit("cast", {right}, {uint64Type});
            offsetRaw = emit("subtract", {xU, lU});
            spanRaw = emit("subtract", {rU, lU});
          }
          const RowValue offsetU64 = emit("Where", {inMid, offsetRaw, zeroU64_N});
          const RowValue spanSafe = emit("Where", {emit("greater", {spanRaw, zeroU64_1}), spanRaw, oneU64_1});
          RowValue qU64 = zeroU64_N;
          if (DataTypeUtils::sizeOf(in0) <= 4) {
            qU64 = emit("divide", {emit("multiply", {offsetU64, nbinsU64_1}), spanSafe});
          } else {
            // Exact 96-bit (hi, lo) refinement around the double estimate for INT64/UINT64.
            const RowValue two32 = emit("add_scalar", {zeroU64_1}, {}, {ArgBinding::literal(4294967296.0)});
            const RowValue offsetDbl = emit("cast", {offsetU64}, {doubleType});
            const RowValue nbinsDbl = emit("cast", {nbinsU64_1}, {doubleType});
            const RowValue spanDbl = emit("cast", {spanSafe}, {doubleType});
            const RowValue qEstDbl = emit("Floor", {emit("divide", {emit("multiply", {offsetDbl, nbinsDbl}), spanDbl})});
            const RowValue zeroDbl = emit("cast", {zero64}, {doubleType});
            const RowValue maxBinDbl =
                emit("add_scalar", {zeroDbl}, {}, {ArgBinding::literal(static_cast<double>(nbins - 1))});
            const RowValue qEstGe0 = emit("Where", {emit("less", {qEstDbl, zeroDbl}), zeroDbl, qEstDbl});
            const RowValue qEstClamped = emit("Where", {emit("greater", {qEstGe0, maxBinDbl}), maxBinDbl, qEstGe0});
            const RowValue q0 = emit("cast", {qEstClamped}, {uint64Type});
            auto mul96 = [&](RowValue x, RowValue k) -> std::pair<RowValue, RowValue> {
              const RowValue xHi = emit("divide", {x, two32});
              const RowValue xLo = emit("subtract", {x, emit("multiply", {xHi, two32})});
              const RowValue pLo = emit("multiply", {xLo, k});
              const RowValue carry = emit("divide", {pLo, two32});
              const RowValue lo = emit("subtract", {pLo, emit("multiply", {carry, two32})});
              const RowValue hi = emit("add", {emit("multiply", {xHi, k}), carry});
              return {hi, lo};
            };
            const auto rhs = mul96(offsetU64, nbinsU64_1);
            const auto lhs0 = mul96(spanSafe, q0);
            const RowValue gt0 =
                emit("boolean_or",
                     {emit("greater", {lhs0.first, rhs.first}),
                      emit("boolean_and",
                           {emit("equals", {lhs0.first, rhs.first}), emit("greater", {lhs0.second, rhs.second})})});
            const RowValue tooHigh = emit("boolean_and", {emit("greater", {q0, zeroU64_1}), gt0});
            const RowValue q1 = emit("Where", {tooHigh, emit("subtract", {q0, oneU64_1}), q0});
            const RowValue q1Plus = emit("add", {q1, oneU64_1});
            const auto lhs1 = mul96(spanSafe, q1Plus);
            const RowValue le1 =
                emit("boolean_or",
                     {emit("less", {lhs1.first, rhs.first}),
                      emit("boolean_and",
                           {emit("equals", {lhs1.first, rhs.first}), emit("less_equal", {lhs1.second, rhs.second})})});
            const RowValue canInc = emit("boolean_and", {emit("less", {q1Plus, nbinsU64_1}), le1});
            qU64 = emit("Where", {canInc, q1Plus, q1});
          }
          const RowValue q64 = emit("cast", {qU64}, {int64Type});
          keys = emit("Where", {isLow, zero64, emit("Where", {isHigh, lastBin64, q64})});
        }
      }
      const RowValue folded =
          emit("", {ones64, keys}, {numBinsDim, lit(0), int64Type}, {}, {}, RowGraphNode::Kind::KEYED_FOLD);
      nodes.push_back(
          RowGraphNode{"cast", {folded}, RowValue::output(0), {ArgBinding::typeOfOutput(0)}, {}, {}});
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // awq_matmul AutoAWQ 4-byte INT32 word layout (numBits == 4, 8 nibbles per INT32 word in order {0,2,4,6,1,3,5,7}).
  if (row->name == "awq_matmul" && s.inputs.size() >= 3 && s.inputs.size() <= 5 && s.outputs.size() == 1 &&
      DataTypeUtils::isZ(s.inputs[1].type) && DataTypeUtils::sizeOf(s.inputs[1].type) == 4) {
    const LongType groupSize = !s.iArgs.empty() ? s.iArgs[0] : 128;
    const LongType numBits = s.iArgs.size() > 1 ? s.iArgs[1] : 4;
    const auto& xShape = s.inputs[0].shape;
    const auto& qwShape = s.inputs[1].shape;
    const auto& scShape = s.inputs[2].shape;
    if (groupSize > 0 && numBits == 4 && !xShape.empty() && qwShape.size() == 2 && scShape.size() == 2) {
      const LongType depth = xShape.back();
      const LongType nWords = qwShape[1];
      const LongType cols = nWords * 8;
      const LongType groups = (depth + groupSize - 1) / groupSize;
      LongType rows = 1;
      for (size_t i = 0; i + 1 < xShape.size(); ++i) rows *= xShape[i];
      if (rows > 0 && depth > 0 && cols > 0 && qwShape[0] == depth && scShape[0] == groups && scShape[1] == cols) {
        int zerosIdx = -1;
        int biasIdx = -1;
        bool zerosIsWord = false;
        bool shapeOk = true;
        for (size_t i = 3; i < s.inputs.size(); ++i) {
          if (s.inputs[i].elements() == 0) continue;
          if (s.inputs[i].shape.size() == 2 && zerosIdx < 0) {
            zerosIdx = static_cast<int>(i);
            zerosIsWord = DataTypeUtils::isZ(s.inputs[i].type) && DataTypeUtils::sizeOf(s.inputs[i].type) == 4 &&
                          s.inputs[i].shape[0] == groups && s.inputs[i].shape[1] == nWords;
            if (!zerosIsWord && !(DataTypeUtils::isR(s.inputs[i].type) && s.inputs[i].shape == scShape))
              shapeOk = false;
          } else if (s.inputs[i].shape.size() == 1 && s.inputs[i].shape[0] == cols && biasIdx < 0) {
            biasIdx = static_cast<int>(i);
          } else {
            shapeOk = false;
          }
        }
        if (shapeOk && isPlainFloat(s.inputs[0].type) && isPlainFloat(s.inputs[2].type) &&
            isPlainFloat(s.outputs[0].type)) {
          const DataType accDt = (s.outputs[0].type == DataType::DOUBLE || s.inputs[0].type == DataType::DOUBLE)
                                     ? DataType::DOUBLE
                                     : DataType::FLOAT32;
          const ArgBinding accType = lit(static_cast<LongType>(accDt));
          const ArgBinding u32Type = lit(static_cast<LongType>(DataType::UINT32));
          RowGraph graph;
          graph.opLabel = "awq_matmul";
          graph.realInputs = static_cast<int>(s.inputs.size());
          graph.realOutputs = 1;
          graph.rank = -1;
          for (int i = 1; i < graph.realInputs; ++i) graph.anyRankInputs.push_back(i);
          auto& nodes = graph.nodes;
          auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                          std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
            const int id = static_cast<int>(nodes.size());
            nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                         std::move(tArgs), std::move(bArgs)});
            return RowValue::node(id);
          };
          auto unpackAutoAwq = [&](int inputIdx, LongType rCount) -> RowValue {
            const RowValue u32 = emit("bitcast", {RowValue::input(inputIdx)}, {u32Type});
            const RowValue z = emit("zeros_as", {u32});
            const RowValue mask = emit("add_scalar", {z}, {}, {ArgBinding::literal(15.0)});
            // AutoAWQ stores channel {0, 2, 4, 6, 1, 3, 5, 7}[nib] in nibble nib, so channel c sits at nibble order[c].
            static constexpr int kNibbleForChannel[8] = {0, 4, 1, 5, 2, 6, 3, 7};
            std::vector<RowValue> chans;
            chans.reserve(8);
            for (int c = 0; c < 8; ++c) {
              const int nib = kNibbleForChannel[c];
              RowValue v = u32;
              if (nib > 0) {
                const RowValue sh = emit("add_scalar", {z}, {}, {ArgBinding::literal(static_cast<double>(nib * 4))});
                v = emit("rshift_bits", {u32, sh});
              }
              if (nib < 7) v = emit("bitwise_and", {v, mask});
              chans.push_back(emit("reshape", {v}, {lit(rCount), lit(nWords), lit(1)}));
            }
            while (chans.size() > 1) {
              std::vector<RowValue> next;
              for (size_t k = 0; k + 1 < chans.size(); k += 2)
                next.push_back(emit("concat", {chans[k], chans[k + 1]}, {lit(2)}));
              if (chans.size() % 2 == 1) next.push_back(chans.back());
              chans = std::move(next);
            }
            return emit("cast", {emit("reshape", {chans[0]}, {lit(rCount), lit(cols)})}, {accType});
          };
          auto expandGroups = [&](RowValue gMat) -> RowValue {
            const RowValue as3d = emit("reshape", {gMat}, {lit(groups), lit(1), lit(cols)});
            const RowValue tiled = emit("tile", {as3d}, {lit(1), lit(groupSize), lit(1)});
            const RowValue flat = emit("reshape", {tiled}, {lit(groups * groupSize), lit(cols)});
            return (groups * groupSize == depth) ? flat
                                                 : emit("slice", {flat}, {lit(0), lit(0), lit(depth), lit(cols)});
          };
          const RowValue codesAcc = unpackAutoAwq(1, depth);
          const RowValue scalesAcc = emit("cast", {RowValue::input(2)}, {accType});
          const RowValue scalesExp = expandGroups(scalesAcc);
          RowValue shifted = RowValue::node(0);
          if (zerosIdx >= 0) {
            const RowValue zerosAcc = zerosIsWord ? unpackAutoAwq(zerosIdx, groups)
                                                  : emit("cast", {RowValue::input(zerosIdx)}, {accType});
            shifted = emit("subtract", {codesAcc, expandGroups(zerosAcc)});
          } else {
            shifted = emit("add_scalar", {codesAcc}, {}, {ArgBinding::literal(-8.0)});
          }
          const RowValue weights = emit("multiply", {shifted, scalesExp});
          const RowValue x2d = emit("cast", {emit("reshape", {RowValue::input(0)}, {lit(rows), lit(depth)})}, {accType});
          RowValue accOut = emit("matmul", {x2d, weights},
                                 {ArgBinding::literalBoolArg(false), ArgBinding::literalBoolArg(false),
                                  ArgBinding::literalBoolArg(false)},
                                 {ArgBinding::literal(1.0)});
          if (biasIdx >= 0) {
            const RowValue bRow = emit("reshape", {emit("cast", {RowValue::input(biasIdx)}, {accType})},
                                       {lit(1), lit(cols)});
            accOut = emit("add", {accOut, bRow});
          }
          const RowValue castOut = emit("cast", {accOut}, {ArgBinding::typeOfOutput(0)});
          nodes.push_back(RowGraphNode{"reshape", {castOut}, RowValue::output(0), {ArgBinding::dimsOfOutput(0)}, {}, {}});
          describeRowGraph(d, row, graph);
          return true;
        }
      }
    }
  }

  // Word2Vec in-place training and inference rounds (skipgram, skipgram_inference, cbow, cbow_inference;
  // nlp/skipgram.cpp, nlp/cbow.cpp, helpers/cpu/sg_cb.cpp). Lowered centrally as nested RowGraph LOOPs
  // with device-checked index gathers before any mutation (zero host readback, O(1) MLIR size).
  if ((row->name == "skipgram" || row->name == "skipgram_inference" || row->name == "cbow" ||
       row->name == "cbow_inference") &&
      s.inputs.size() == s.outputs.size()) {
    const bool isCbow = (row->name == "cbow" || row->name == "cbow_inference");
    const bool isInfOp = (row->name == "skipgram_inference" || row->name == "cbow_inference");
    const size_t expectedArity = isInfOp ? 6u : (isCbow ? 15u : 12u);
    if (s.inputs.size() == expectedArity) {
      const size_t syn0Idx = isInfOp ? 0u : (isCbow ? 5u : 4u);
      const size_t syn1Idx = syn0Idx + 1u;
      const size_t syn1NegIdx = syn0Idx + 2u;
      const size_t expIdx = syn0Idx + 3u;
      const size_t negIdx = syn0Idx + 4u;
      const size_t infIdx = isInfOp ? 5u : (isCbow ? 14u : 11u);

      const SlotOperand& syn0Op = s.inputs[syn0Idx];
      const SlotOperand& syn1Op = s.inputs[syn1Idx];
      const SlotOperand& syn1NegOp = s.inputs[syn1NegIdx];
      const SlotOperand& expOp = s.inputs[expIdx];
      const SlotOperand& negOp = s.inputs[negIdx];
      const SlotOperand& infOp = s.inputs[infIdx];

      auto opLen = [](const SlotOperand& op) -> LongType { return op.empty() ? 0 : op.elements(); };
      const DataType tableType = syn0Op.type;
      const bool hasSyn1 = !syn1Op.empty();
      const bool hasSyn1Neg = !syn1NegOp.empty();
      const bool hasNegTable = !negOp.empty();
      const bool hasInf = !infOp.empty();

      bool valid = isNativeFloatStorage(tableType) && syn0Op.shape.size() == 2 && !syn0Op.empty() &&
                   syn1Op.type == tableType && syn1NegOp.type == tableType && expOp.type == tableType &&
                   !expOp.empty();
      const LongType V = valid ? syn0Op.shape[0] : 0;
      const LongType D = valid ? syn0Op.shape[1] : 0;
      const LongType expLen = valid ? opLen(expOp) : 0;
      const LongType negLen = hasNegTable ? opLen(negOp) : 0;
      if (valid && hasSyn1 && (syn1Op.shape.size() != 2 || syn1Op.shape[0] < V || syn1Op.shape[1] != D)) valid = false;
      if (valid && hasSyn1Neg && (syn1NegOp.shape.size() != 2 || syn1NegOp.shape[0] < V || syn1NegOp.shape[1] != D))
        valid = false;
      if (valid && hasInf && (infOp.type != tableType || opLen(infOp) != D)) valid = false;

      LongType nsRounds = 0;
      LongType iterations = 1;
      double minLearningRate = isCbow ? 1e-3 : 1e-4;
      bool trainWords = true;
      bool isBatch = false;
      LongType B = 1;
      LongType hsRounds = 0;
      LongType contextWidth = 0;
      LongType lockedWidth = 0;

      // Host-packed iArgs/tArgs for *_inference ops
      std::vector<LongType> infCodes, infIndices, infContext, infLocked;
      LongType infTarget = -1, infNgStarter = -1, infNumLabels = 0, infRandomValue = 0;
      double infAlpha = 0.025;

      if (valid && isInfOp && !isCbow) {
        // skipgram_inference: [numCodes, numIndices, iterations, codes..., indices..., target, ngStarter, randomValue, numWorkers?, nsRounds?]
        if (s.iArgs.size() < 6 || s.tArgs.empty()) {
          valid = false;
        } else {
          const LongType numCodes = s.iArgs[0];
          const LongType numIndices = s.iArgs[1];
          iterations = s.iArgs[2];
          const LongType numMin = 3 + numCodes + numIndices + 3;
          if (numCodes < 0 || numIndices < 0 || iterations <= 0 ||
              static_cast<LongType>(s.iArgs.size()) < numMin) {
            valid = false;
          } else {
            size_t cur = 3;
            for (LongType i = 0; i < numCodes; ++i) infCodes.push_back(s.iArgs[cur++]);
            for (LongType i = 0; i < numIndices; ++i) infIndices.push_back(s.iArgs[cur++]);
            infTarget = s.iArgs[cur++];
            infNgStarter = s.iArgs[cur++];
            infRandomValue = s.iArgs[cur++];
            if (static_cast<LongType>(s.iArgs.size()) > numMin) ++cur;  // numWorkers
            nsRounds = static_cast<LongType>(s.iArgs.size()) > numMin + 1 ? s.iArgs[cur++] : 0;
            infAlpha = s.tArgs[0];
            hsRounds = hasSyn1 ? numCodes : 0;
            if (hsRounds > numIndices) valid = false;
            if (!hasInf && (infTarget < 0 || infTarget >= V)) valid = false;
            if (nsRounds > 0 && (infNgStarter < 0 || infNgStarter >= V)) valid = false;
          }
        }
      } else if (valid && isInfOp && isCbow) {
        // cbow_inference: [numCodes, numIndices, numContext, numLocked, iterations, numWorkers, nsRounds,
        //                  codes..., indices..., context..., locked..., target, ngStarter, numLabels, randomValue]
        if (s.iArgs.size() < 11 || s.tArgs.empty()) {
          valid = false;
        } else {
          const LongType numCodes = s.iArgs[0];
          const LongType numIndices = s.iArgs[1];
          const LongType numContext = s.iArgs[2];
          const LongType numLocked = s.iArgs[3];
          iterations = s.iArgs[4];
          nsRounds = s.iArgs[6];
          const LongType needed = 11 + numCodes + numIndices + numContext + numLocked;
          if (numCodes < 0 || numIndices < 0 || numContext < 0 || numLocked < 0 || iterations <= 0 ||
              static_cast<LongType>(s.iArgs.size()) < needed) {
            valid = false;
          } else {
            size_t cur = 7;
            for (LongType i = 0; i < numCodes; ++i) infCodes.push_back(s.iArgs[cur++]);
            for (LongType i = 0; i < numIndices; ++i) infIndices.push_back(s.iArgs[cur++]);
            for (LongType i = 0; i < numContext; ++i) infContext.push_back(s.iArgs[cur++]);
            for (LongType i = 0; i < numLocked; ++i) infLocked.push_back(s.iArgs[cur++]);
            infTarget = s.iArgs[cur++];
            infNgStarter = s.iArgs[cur++];
            infNumLabels = s.iArgs[cur++];
            infRandomValue = s.iArgs[cur++];
            infAlpha = s.tArgs[0];
            minLearningRate = s.tArgs.size() > 1 ? s.tArgs[1] : 1e-3;
            trainWords = s.bArgs.empty() ? true : (s.bArgs[0] != 0);
            contextWidth = numContext;
            lockedWidth = numLocked;
            hsRounds = hasSyn1 ? numCodes : 0;
            if (hsRounds > numIndices) valid = false;
            if (nsRounds > 0 && (infNgStarter < 0 || infNgStarter >= V)) valid = false;
            for (LongType c : infContext)
              if (c >= V) valid = false;
            for (LongType h = 0; h < hsRounds; ++h)
              if (infIndices[static_cast<size_t>(h)] >= 0 && infCodes[static_cast<size_t>(h)] >= 0 &&
                  infIndices[static_cast<size_t>(h)] >= V)
                valid = false;
          }
        }
      } else if (valid && !isInfOp && !isCbow) {
        // skipgram: target=0, ngStarter=1, indices=2, codes=3, syn0=4, syn1=5, syn1Neg=6, exp=7, neg=8, alpha=9, rng=10, inf=11
        nsRounds = s.iArgs.size() > 1 ? s.iArgs[1] : 0;
        iterations = s.iArgs.size() > 2 ? s.iArgs[2] : 1;
        minLearningRate = !s.tArgs.empty() ? s.tArgs[0] : 1e-4;
        if (iterations <= 0) valid = false;
        const SlotOperand& targetOp = s.inputs[0];
        const SlotOperand& ngOp = s.inputs[1];
        const SlotOperand& idxOp = s.inputs[2];
        const SlotOperand& codeOp = s.inputs[3];
        const SlotOperand& alphaOp = s.inputs[9];
        const SlotOperand& rngOp = s.inputs[10];
        const bool targetScalar = !targetOp.empty() && targetOp.shape.empty();
        const bool ngScalar = !ngOp.empty() && ngOp.shape.empty();
        const bool targetVec = !targetOp.empty() && targetOp.shape.size() == 1;
        const bool ngVec = !ngOp.empty() && ngOp.shape.size() == 1;
        if (valid) {
          if (ngScalar || targetScalar) {
            isBatch = false;
            B = 1;
            hsRounds = (hasSyn1 && !codeOp.empty()) ? opLen(codeOp) : 0;
            if (hsRounds > opLen(idxOp)) valid = false;
            if (opLen(alphaOp) < 1 || opLen(rngOp) < 1) valid = false;
            if (nsRounds > 0 && ngOp.empty()) valid = false;
          } else if (ngVec || targetVec) {
            isBatch = true;
            B = !targetOp.empty() ? opLen(targetOp) : opLen(ngOp);
            if (B <= 0 || opLen(alphaOp) < B || opLen(rngOp) < B) valid = false;
            if (hasSyn1 && !codeOp.empty()) {
              if (codeOp.shape.size() != 2 || idxOp.shape.size() != 2 || codeOp.shape[0] < B || idxOp.shape[0] < B ||
                  idxOp.shape[1] < codeOp.shape[1]) {
                valid = false;
              } else {
                hsRounds = codeOp.shape[1];
              }
            }
            if (nsRounds > 0 && opLen(ngOp) < B) valid = false;
          } else {
            valid = false;
          }
        }
      } else if (valid && !isInfOp && isCbow) {
        // cbow: target=0, ngStarter=1, context=2, indices=3, codes=4, syn0=5, syn1=6, syn1Neg=7, exp=8, neg=9,
        //       alpha=10, rng=11, numLabels=12, lockedWords=13, inf=14
        nsRounds = s.iArgs.size() > 1 ? s.iArgs[1] : 0;
        iterations = s.iArgs.size() > 2 ? s.iArgs[2] : 1;
        trainWords = s.bArgs.empty() ? true : (s.bArgs[0] != 0);
        minLearningRate = !s.tArgs.empty() ? s.tArgs[0] : 1e-3;
        if (iterations <= 0) valid = false;
        const SlotOperand& ngOp = s.inputs[1];
        const SlotOperand& ctxOp = s.inputs[2];
        const SlotOperand& idxOp = s.inputs[3];
        const SlotOperand& codeOp = s.inputs[4];
        const SlotOperand& alphaOp = s.inputs[10];
        const SlotOperand& rngOp = s.inputs[11];
        const SlotOperand& lockedOp = s.inputs[13];
        if (valid) {
          if ((ctxOp.empty() || ctxOp.shape.size() <= 1) && (idxOp.empty() || idxOp.shape.size() <= 1)) {
            isBatch = false;
            B = 1;
            contextWidth = opLen(ctxOp);
            lockedWidth = opLen(lockedOp);
            hsRounds = (hasSyn1 && !codeOp.empty()) ? opLen(codeOp) : 0;
            if (hsRounds > opLen(idxOp)) valid = false;
            if (nsRounds > 0 && ngOp.empty()) valid = false;
          } else if (!ctxOp.empty() && ctxOp.shape.size() == 2 && (idxOp.empty() || idxOp.shape.size() == 2)) {
            isBatch = true;
            B = ctxOp.shape[0];
            contextWidth = ctxOp.shape[1];
            lockedWidth = (!lockedOp.empty() && lockedOp.shape.size() == 2 && lockedOp.shape[0] >= B) ? lockedOp.shape[1] : 0;
            if (B <= 0 || opLen(alphaOp) < B) valid = false;
            if (nsRounds > 0 && (opLen(ngOp) < B || opLen(rngOp) < B)) valid = false;
            if (hasSyn1 && !codeOp.empty() && !idxOp.empty()) {
              if (codeOp.shape.size() != 2 || idxOp.shape.size() != 2 || codeOp.shape[0] < B || idxOp.shape[0] < B ||
                  idxOp.shape[1] < codeOp.shape[1]) {
                valid = false;
              } else {
                hsRounds = codeOp.shape[1];
              }
            }
          } else {
            valid = false;
          }
        }
      }

      if (valid && nsRounds > 0 && (!hasSyn1Neg || !hasNegTable || negOp.type != tableType || V <= 1)) valid = false;

      if (valid) {
        const bool useHs = hasSyn1 && hsRounds > 0;
        const bool useNs = nsRounds > 0 && hasSyn1Neg && hasNegTable;
        const LongType outerIters = (isBatch && !hasInf) ? 1 : iterations;
        const LongType V1 = hasSyn1 ? syn1Op.shape[0] : 1;
        const LongType V2 = hasSyn1Neg ? syn1NegOp.shape[0] : 1;
        const LongType offSyn0 = 0;
        const LongType offSyn1 = V;
        const LongType offSyn1Neg = V + V1;
        const LongType offInf = V + V1 + V2;

        // Exact LCG state transition for nsRounds steps: r' = r * lcgA + lcgC (mod 2^64).
        uint64_t lcgA = 1ULL;
        uint64_t lcgC = 0ULL;
        for (LongType k = 0; k < nsRounds; ++k) {
          lcgA = lcgA * 25214903917ULL;
          lcgC = lcgC * 25214903917ULL + 11ULL;
        }

        RowGraph graph;
        graph.opLabel = row->name.c_str();
        graph.realInputs = static_cast<int>(expectedArity);
        graph.realOutputs = static_cast<int>(expectedArity);
        graph.rank = -1;
        for (int i = 1; i < static_cast<int>(expectedArity); ++i) graph.anyRankInputs.push_back(i);
        auto& nodes = graph.nodes;

        const ArgBinding d0 = lit(0);
        const ArgBinding d1 = lit(1);
        const ArgBinding minusOne = lit(-1);
        const ArgBinding asT = lit(static_cast<LongType>(tableType));
        const ArgBinding asF64 = lit(static_cast<LongType>(DataType::DOUBLE));
        const ArgBinding asI64 = lit(static_cast<LongType>(DataType::INT64));
        const ArgBinding asU64 = lit(static_cast<LongType>(DataType::UINT64));
        const ArgBinding bTrue = ArgBinding::literalBoolArg(true);
        const ArgBinding bFalse = ArgBinding::literalBoolArg(false);

        auto emitTo = [&](std::vector<RowGraphNode>& targetNodes, std::string name, std::vector<RowValue> ops,
                          std::vector<ArgBinding> iA = {}, std::vector<ArgBinding> tA = {},
                          std::vector<ArgBinding> bA = {}) {
          const int id = static_cast<int>(targetNodes.size());
          targetNodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iA),
                                             std::move(tA), std::move(bA)});
          return RowValue::node(id);
        };
        auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iA = {},
                        std::vector<ArgBinding> tA = {}, std::vector<ArgBinding> bA = {}) {
          return emitTo(nodes, std::move(name), std::move(ops), std::move(iA), std::move(tA), std::move(bA));
        };
        auto sliceRowsIn = [&](std::vector<RowGraphNode>& tn, RowValue mat, LongType startRow, LongType numRows) {
          return emitTo(tn, "slice", {mat}, {lit(startRow), d0, lit(numRows), lit(D)});
        };
        auto constI64In = [&](std::vector<RowGraphNode>& tn, RowValue z1_i64, LongType v) {
          constexpr LongType kExactDoubleMax = (1LL << 52);
          if (v >= -kExactDoubleMax && v <= kExactDoubleMax) {
            return emitTo(tn, "set_scalar", {z1_i64}, {}, {ArgBinding::literal(static_cast<double>(v))});
          }
          const uint64_t uv = static_cast<uint64_t>(v);
          const LongType lo = static_cast<LongType>(uv & 0xFFFFFFFFULL);
          const LongType hi = static_cast<LongType>(uv >> 32);
          const RowValue hiVal = emitTo(tn, "set_scalar", {z1_i64}, {}, {ArgBinding::literal(static_cast<double>(hi))});
          const RowValue loVal = emitTo(tn, "set_scalar", {z1_i64}, {}, {ArgBinding::literal(static_cast<double>(lo))});
          const RowValue sh32 = emitTo(tn, "set_scalar", {z1_i64}, {}, {ArgBinding::literal(32.0)});
          const RowValue hiShift = emitTo(tn, "shift_bits", {hiVal, sh32});
          return emitTo(tn, "add", {hiShift, loVal});
        };
        auto constI64Vec = [&](RowValue z1_i64, const std::vector<LongType>& vals) {
          std::vector<RowValue> elems;
          elems.reserve(vals.size());
          for (LongType v : vals) elems.push_back(constI64In(nodes, z1_i64, v));
          if (elems.size() == 1) return elems[0];
          return emit("concat", std::move(elems), {d0});
        };

        // Scalar/vector zero seeds derived from syn0 (guaranteed non-empty [V, D] of tableType).
        const RowValue syn0FlatZ = emit("reshape", {emit("zeros_as", {RowValue::input(static_cast<int>(syn0Idx))})},
                                        {minusOne});
        const RowValue zero1T = large_indexed::emitSlice1d(nodes, syn0FlatZ, 0, 1);
        const RowValue zero1I64 = emit("cast", {zero1T}, {asI64});
        const RowValue zero1F64 = emit("cast", {zero1T}, {asF64});
        const RowValue one1T = emit("set_scalar", {zero1T}, {}, {ArgBinding::literal(1.0)});
        const RowValue zero1D = emit("tile", {emit("reshape", {zero1T}, {d1, d1})}, {d1, lit(D)});
        const RowValue oneVT = emit("tile", {one1T}, {lit(V)});

        const RowValue expFlat = emit("reshape", {RowValue::input(static_cast<int>(expIdx))}, {lit(expLen)});
        const RowValue negFlat =
            useNs ? emit("reshape", {RowValue::input(static_cast<int>(negIdx))}, {lit(negLen)}) : zero1T;

        // Materialize normalized control tensors:
        //   targetVec [B] INT64, ngVec [B] INT64, alphaVec [B] DOUBLE, rngVec [B] INT64,
        //   hsIdxMat [B, hsRounds] INT64, hsCodeMat [B, hsRounds] INT64,
        //   ctxMat [B, contextWidth] INT64, lockedMat [B, contextWidth] INT64, numLabelsVec [B] INT64
        RowValue targetVec = zero1I64;
        RowValue ngVec = zero1I64;
        RowValue alphaVec = zero1F64;
        RowValue rngVec = zero1I64;
        RowValue hsIdxMat = zero1I64;
        RowValue hsCodeMat = zero1I64;
        RowValue ctxMat = zero1I64;
        RowValue lockedMat = zero1I64;
        RowValue numLabelsVec = zero1I64;

        if (isInfOp) {
          targetVec = constI64In(nodes, zero1I64, infTarget);
          ngVec = constI64In(nodes, zero1I64, infNgStarter);
          alphaVec = emit("set_scalar", {zero1F64}, {}, {ArgBinding::literal(infAlpha)});
          rngVec = constI64In(nodes, zero1I64, infRandomValue);
          if (useHs) {
            std::vector<LongType> idxTrim(infIndices.begin(), infIndices.begin() + hsRounds);
            std::vector<LongType> codeTrim(infCodes.begin(), infCodes.begin() + hsRounds);
            hsIdxMat = emit("reshape", {constI64Vec(zero1I64, idxTrim)}, {d1, lit(hsRounds)});
            hsCodeMat = emit("reshape", {constI64Vec(zero1I64, codeTrim)}, {d1, lit(hsRounds)});
          }
          if (isCbow) {
            numLabelsVec = constI64In(nodes, zero1I64, infNumLabels);
            if (contextWidth > 0) {
              ctxMat = emit("reshape", {constI64Vec(zero1I64, infContext)}, {d1, lit(contextWidth)});
              std::vector<LongType> padLocked(static_cast<size_t>(contextWidth), 0);
              for (LongType c = 0; c < contextWidth && c < lockedWidth; ++c)
                padLocked[static_cast<size_t>(c)] = infLocked[static_cast<size_t>(c)];
              lockedMat = emit("reshape", {constI64Vec(zero1I64, padLocked)}, {d1, lit(contextWidth)});
            }
          }
        } else {
          auto norm1dI64 = [&](int inIdx, LongType len) {
            const LongType total = opLen(s.inputs[static_cast<size_t>(inIdx)]);
            const RowValue flat = emit("reshape", {emit("cast", {RowValue::input(inIdx)}, {asI64})}, {lit(total)});
            if (total == len) return flat;
            return large_indexed::emitSlice1d(nodes, flat, 0, len);
          };
          if (!isCbow && !hasInf) targetVec = norm1dI64(0, B);
          if (useNs) ngVec = norm1dI64(1, B);
          const int alphaIn = isCbow ? 10 : 9;
          const int rngIn = isCbow ? 11 : 10;
          if (!s.inputs[static_cast<size_t>(alphaIn)].empty()) {
            const LongType aTotal = opLen(s.inputs[static_cast<size_t>(alphaIn)]);
            const RowValue aFlat = emit("reshape", {emit("cast", {RowValue::input(alphaIn)}, {asF64})}, {lit(aTotal)});
            alphaVec = (aTotal == B) ? aFlat : large_indexed::emitSlice1d(nodes, aFlat, 0, B);
          } else {
            alphaVec = emit("tile", {emit("set_scalar", {zero1F64}, {}, {ArgBinding::literal(0.025)})}, {lit(B)});
          }
          if (useNs) {
            rngVec = (opLen(s.inputs[static_cast<size_t>(rngIn)]) >= B)
                         ? norm1dI64(rngIn, B)
                         : emit("tile", {constI64In(nodes, zero1I64, -1)}, {lit(B)});
          }
          const int idxIn = isCbow ? 3 : 2;
          const int codeIn = isCbow ? 4 : 3;
          if (useHs) {
            if (!isBatch) {
              hsIdxMat = emit("reshape", {norm1dI64(idxIn, hsRounds)}, {d1, lit(hsRounds)});
              hsCodeMat = emit("reshape", {norm1dI64(codeIn, hsRounds)}, {d1, lit(hsRounds)});
            } else {
              const RowValue idxCast = emit("cast", {RowValue::input(idxIn)}, {asI64});
              const RowValue codeCast = emit("cast", {RowValue::input(codeIn)}, {asI64});
              hsIdxMat = (s.inputs[static_cast<size_t>(idxIn)].shape[0] == B &&
                          s.inputs[static_cast<size_t>(idxIn)].shape[1] == hsRounds)
                             ? idxCast
                             : emit("slice", {idxCast}, {d0, d0, lit(B), lit(hsRounds)});
              hsCodeMat = (s.inputs[static_cast<size_t>(codeIn)].shape[0] == B &&
                           s.inputs[static_cast<size_t>(codeIn)].shape[1] == hsRounds)
                              ? codeCast
                              : emit("slice", {codeCast}, {d0, d0, lit(B), lit(hsRounds)});
            }
          }
          if (isCbow) {
            if (opLen(s.inputs[12]) >= B) {
              numLabelsVec = norm1dI64(12, B);
            } else if (!s.inputs[12].empty()) {
              numLabelsVec = emit("tile", {norm1dI64(12, 1)}, {lit(B)});
            } else {
              numLabelsVec = emit("tile", {zero1I64}, {lit(B)});
            }
            if (contextWidth > 0) {
              if (!isBatch) {
                ctxMat = emit("reshape", {norm1dI64(2, contextWidth)}, {d1, lit(contextWidth)});
                if (lockedWidth >= contextWidth) {
                  lockedMat = emit("reshape", {norm1dI64(13, contextWidth)}, {d1, lit(contextWidth)});
                } else if (lockedWidth > 0) {
                  const RowValue lk = norm1dI64(13, lockedWidth);
                  const RowValue pad = emit("tile", {zero1I64}, {lit(contextWidth - lockedWidth)});
                  lockedMat = emit("reshape", {emit("concat", {lk, pad}, {d0})}, {d1, lit(contextWidth)});
                } else {
                  lockedMat = emit("tile", {emit("reshape", {zero1I64}, {d1, d1})}, {d1, lit(contextWidth)});
                }
              } else {
                ctxMat = emit("cast", {RowValue::input(2)}, {asI64});
                if (lockedWidth >= contextWidth) {
                  const RowValue lkCast = emit("cast", {RowValue::input(13)}, {asI64});
                  lockedMat = (s.inputs[13].shape[0] == B && s.inputs[13].shape[1] == contextWidth)
                                  ? lkCast
                                  : emit("slice", {lkCast}, {d0, d0, lit(B), lit(contextWidth)});
                } else if (lockedWidth > 0) {
                  const RowValue lkCast = emit("cast", {RowValue::input(13)}, {asI64});
                  const RowValue lkB = (s.inputs[13].shape[0] == B)
                                           ? lkCast
                                           : emit("slice", {lkCast}, {d0, d0, lit(B), lit(lockedWidth)});
                  const RowValue pad = emit("tile", {emit("reshape", {zero1I64}, {d1, d1})},
                                            {lit(B), lit(contextWidth - lockedWidth)});
                  lockedMat = emit("concat", {lkB, pad}, {d1});
                } else {
                  lockedMat = emit("tile", {emit("reshape", {zero1I64}, {d1, d1})}, {lit(B), lit(contextWidth)});
                }
              }
            }
          }
        }

        // Device-checked index guards BEFORE any update so out-of-range targets/ngStarters/context/hsIndices
        // raise KERNEL_STATUS_GATHER_INDEX before VulkanEagerExecutor copies staged outputs back.
        RowValue guardZero = zero1T;  // guaranteed +0.0 after reading all checked gathers
        auto addIndexGuard = [&](RowValue idxVec1d) {
          const RowValue chk = emit("gather", {oneVT, idxVec1d}, {d0});  // default bArgs: checked=true
          const RowValue chkFirst = large_indexed::emitSlice1d(nodes, chk, 0, 1);
          const RowValue chkNaN = emit("not_equals", {chkFirst, chkFirst});
          const RowValue z = emit("Where", {chkNaN, zero1T, zero1T});
          guardZero = emit("add", {guardZero, z});
        };
        if (!isInfOp) {
          if (!isCbow && !hasInf) addIndexGuard(targetVec);
          if (useNs) addIndexGuard(ngVec);
          if (isCbow && contextWidth > 0) {
            const RowValue ctxFlat = emit("reshape", {ctxMat}, {lit(B * contextWidth)});
            const RowValue ctxSafeNeg = emit("Where", {emit("less", {ctxFlat, zero1I64}), zero1I64, ctxFlat});
            addIndexGuard(ctxSafeNeg);
          }
          if (isCbow && useHs) {
            const RowValue hsIFlat = emit("reshape", {hsIdxMat}, {lit(B * hsRounds)});
            const RowValue hsCFlat = emit("reshape", {hsCodeMat}, {lit(B * hsRounds)});
            const RowValue hsCheckMask =
                emit("boolean_and", {emit("greater_equal", {hsIFlat, zero1I64}),
                                     emit("greater_equal", {hsCFlat, zero1I64})});
            addIndexGuard(emit("Where", {hsCheckMask, hsIFlat, zero1I64}));
          }
        }

        // Helper: emits the HS LOOP (trips = hsRounds) inside `parentNodes`.
        // Packs {neu1e [1,D], syn1 [V1,D]} into carried state 0 when !hasInf (LOOP returns carried 0 only).
        auto emitHsLoop = [&](std::vector<RowGraphNode>& pn, RowValue neu1eIn, RowValue syn1In, RowValue vecIn,
                              RowValue expIn, RowValue alphaTIn, RowValue hsIdxRowIn, RowValue hsCodeRowIn,
                              RowValue z1T) -> std::pair<RowValue, RowValue> {
          RowGraph hsBody;
          hsBody.opLabel = "w2v_hs_step";
          hsBody.realInputs = hasInf ? 9 : 8;
          hsBody.realOutputs = 1;
          hsBody.rank = -1;
          for (int i = 1; i < hsBody.realInputs; ++i) hsBody.anyRankInputs.push_back(i);
          auto& hn = hsBody.nodes;
          RowValue bNeu1e = RowValue::input(0);
          RowValue bSyn1 = RowValue::input(1);
          int argBase = 2;
          if (!hasInf) {
            bNeu1e = sliceRowsIn(hn, RowValue::input(0), 0, 1);
            bSyn1 = sliceRowsIn(hn, RowValue::input(0), 1, V1);
            argBase = 1;
          }
          const RowValue bVec = RowValue::input(argBase + 0);
          const RowValue bExp = RowValue::input(argBase + 1);
          const RowValue bAlphaT = RowValue::input(argBase + 2);
          const RowValue bHsIdx = RowValue::input(argBase + 3);
          const RowValue bHsCode = RowValue::input(argBase + 4);
          const RowValue bZ1T = RowValue::input(argBase + 5);
          const RowValue bH = RowValue::input(argBase + 6);

          const RowValue bZ1I = emitTo(hn, "cast", {bZ1T}, {asI64});
          const RowValue bV = constI64In(hn, bZ1I, V);
          const RowValue bE = constI64In(hn, bZ1I, expLen);
          const RowValue pt = emitTo(hn, "gather", {bHsIdx, bH}, {d0}, {}, {bFalse});
          const RowValue cd = emitTo(hn, "gather", {bHsCode, bH}, {d0}, {}, {bFalse});
          const RowValue ptGe0 = emitTo(hn, "greater_equal", {pt, bZ1I});
          const RowValue ptLtV = emitTo(hn, "less", {pt, bV});
          const RowValue cdGe0 = emitTo(hn, "greater_equal", {cd, bZ1I});
          const RowValue validPt = emitTo(hn, "boolean_and", {emitTo(hn, "boolean_and", {ptGe0, ptLtV}), cdGe0});
          const RowValue safePt = emitTo(hn, "Where", {validPt, pt, bZ1I});
          const RowValue syn1Row = emitTo(hn, "gather", {bSyn1, safePt}, {d0}, {}, {bFalse});
          const RowValue dot = emitTo(hn, "reduce_sum", {emitTo(hn, "multiply", {bVec, syn1Row})}, {d1}, {}, {bTrue});
          const RowValue six = emitTo(hn, "set_scalar", {bZ1T}, {}, {ArgBinding::literal(6.0)});
          const RowValue negSix = emitTo(hn, "set_scalar", {bZ1T}, {}, {ArgBinding::literal(-6.0)});
          const RowValue scale =
              emitTo(hn, "set_scalar", {bZ1T}, {}, {ArgBinding::literal(static_cast<double>(expLen) / 12.0)});
          const RowValue dot1d = emitTo(hn, "reshape", {dot}, {d1});
          const RowValue inRng = emitTo(hn, "boolean_and",
                                        {emitTo(hn, "greater_equal", {dot1d, negSix}),
                                         emitTo(hn, "less", {dot1d, six})});
          const RowValue idxF = emitTo(hn, "multiply", {emitTo(hn, "add", {dot1d, six}), scale});
          const RowValue idxI = emitTo(hn, "cast", {idxF}, {asI64});
          const RowValue idxOk = emitTo(hn, "boolean_and",
                                        {inRng, emitTo(hn, "boolean_and",
                                                       {emitTo(hn, "greater_equal", {idxI, bZ1I}),
                                                        emitTo(hn, "less", {idxI, bE})})});
          const RowValue stepOk = emitTo(hn, "boolean_and", {validPt, idxOk});
          const RowValue safeIdx = emitTo(hn, "Where", {idxOk, idxI, bZ1I});
          const RowValue fVal = emitTo(hn, "gather", {bExp, safeIdx}, {d0}, {}, {bFalse});
          const RowValue oneT = emitTo(hn, "set_scalar", {bZ1T}, {}, {ArgBinding::literal(1.0)});
          const RowValue cdT = emitTo(hn, "cast", {cd}, {asT});
          const RowValue gRaw =
              emitTo(hn, "multiply", {emitTo(hn, "subtract", {emitTo(hn, "subtract", {oneT, cdT}), fVal}), bAlphaT});
          const RowValue g = emitTo(hn, "reshape", {emitTo(hn, "Where", {stepOk, gRaw, bZ1T})}, {d1, d1});
          const RowValue neu1eNext = emitTo(hn, "add", {bNeu1e, emitTo(hn, "multiply", {g, syn1Row})});
          if (hasInf) {
            hn.push_back(RowGraphNode{"identity", {neu1eNext}, RowValue::output(0), {}, {}, {}});
          } else {
            const RowValue deltaSyn1 = emitTo(hn, "multiply", {g, bVec});
            const RowValue syn1Next =
                emitTo(hn, "scatter_add", {bSyn1, safePt, deltaSyn1}, {}, {}, {bFalse, bFalse});
            hn.push_back(RowGraphNode{"concat", {neu1eNext, syn1Next}, RowValue::output(0), {d0}, {}, {}});
          }
          std::vector<RowValue> loopOps;
          if (hasInf) {
            loopOps = {neu1eIn, syn1In, vecIn, expIn, alphaTIn, hsIdxRowIn, hsCodeRowIn, z1T};
          } else {
            const RowValue packIn = emitTo(pn, "concat", {neu1eIn, syn1In}, {d0});
            loopOps = {packIn, vecIn, expIn, alphaTIn, hsIdxRowIn, hsCodeRowIn, z1T};
          }
          const int loopId = static_cast<int>(pn.size());
          pn.push_back(RowGraphNode{"",
                                    std::move(loopOps),
                                    RowValue::node(loopId),
                                    {lit(hsRounds)},
                                    {},
                                    {},
                                    RowGraphNode::Kind::LOOP,
                                    {std::move(hsBody)},
                                    /*carriedInputs=*/1,
                                    /*carriedOutputs=*/1,
                                    /*ordinalInput=*/hasInf ? 8 : 7});
          const RowValue outPack = RowValue::node(loopId);
          if (hasInf) return {outPack, syn1In};
          return {sliceRowsIn(pn, outPack, 0, 1), sliceRowsIn(pn, outPack, 1, V1)};
        };

        // Helper: emits the NS LOOP (trips = nsRounds + 1) inside `parentNodes`.
        // Packs {neu1e [1,D], syn1Neg [V2,D]} into carried state 0 when !hasInf; carries rng [1] in state 1.
        auto emitNsLoop = [&](std::vector<RowGraphNode>& pn, RowValue neu1eIn, RowValue rngIn, RowValue syn1NegIn,
                              RowValue vecIn, RowValue expIn, RowValue negIn, RowValue alphaTIn, RowValue ngStartIn,
                              RowValue z1T) -> std::pair<RowValue, RowValue> {
          RowGraph nsBody;
          nsBody.opLabel = "w2v_ns_step";
          nsBody.realInputs = hasInf ? 10 : 9;
          nsBody.realOutputs = 2;
          nsBody.rank = -1;
          for (int i = 1; i < nsBody.realInputs; ++i) nsBody.anyRankInputs.push_back(i);
          auto& nn = nsBody.nodes;
          RowValue bNeu1e = RowValue::input(0);
          const RowValue bRng = RowValue::input(1);
          RowValue bSyn1Neg = RowValue::input(2);
          int argBase = 3;
          if (!hasInf) {
            bNeu1e = sliceRowsIn(nn, RowValue::input(0), 0, 1);
            bSyn1Neg = sliceRowsIn(nn, RowValue::input(0), 1, V2);
            argBase = 2;
          }
          const RowValue bVec = RowValue::input(argBase + 0);
          const RowValue bExp = RowValue::input(argBase + 1);
          const RowValue bNeg = RowValue::input(argBase + 2);
          const RowValue bAlphaT = RowValue::input(argBase + 3);
          const RowValue bNgStart = RowValue::input(argBase + 4);
          const RowValue bZ1T = RowValue::input(argBase + 5);
          const RowValue bR = RowValue::input(argBase + 6);

          const RowValue bZ1I = emitTo(nn, "cast", {bZ1T}, {asI64});
          const RowValue bOneI = constI64In(nn, bZ1I, 1);
          const RowValue bV = constI64In(nn, bZ1I, V);
          const RowValue bE = constI64In(nn, bZ1I, expLen);
          const RowValue bNegLen = constI64In(nn, bZ1I, negLen);
          const RowValue isPos = emitTo(nn, "equals", {bR, bZ1I});

          const RowValue lcgMul = constI64In(nn, bZ1I, 25214903917LL);
          const RowValue lcgAdd = constI64In(nn, bZ1I, 11LL);
          const RowValue rngAdv = emitTo(nn, "add", {emitTo(nn, "multiply", {bRng, lcgMul}), lcgAdd});
          const RowValue sh16 = constI64In(nn, bZ1I, 16LL);
          const RowValue shifted = emitTo(nn, "rshift_bits", {rngAdv, sh16});
          const RowValue rem = emitTo(nn, "mod", {shifted, bNegLen});
          const RowValue negIdx = emitTo(nn, "Where", {emitTo(nn, "less", {rem, bZ1I}), emitTo(nn, "neg", {rem}), rem});
          const RowValue safeNegIdx = emitTo(nn, "Where", {emitTo(nn, "less", {negIdx, bNegLen}), negIdx, bZ1I});
          const RowValue drawnF = emitTo(nn, "gather", {bNeg, safeNegIdx}, {d0}, {}, {bFalse});
          const RowValue drawnI = emitTo(nn, "cast", {drawnF}, {asI64});
          const RowValue drawnOk = emitTo(nn, "boolean_and",
                                          {emitTo(nn, "greater_equal", {drawnI, bZ1I}),
                                           emitTo(nn, "less", {drawnI, bV})});
          const RowValue rngU64 = emitTo(nn, "bitcast", {rngAdv}, {asU64});
          const RowValue vm1U64 = emitTo(nn, "cast", {constI64In(nn, bZ1I, V - 1)}, {asU64});
          const RowValue fbI = emitTo(nn, "add", {emitTo(nn, "cast", {emitTo(nn, "mod", {rngU64, vm1U64})}, {asI64}), bOneI});
          const RowValue negRow = emitTo(nn, "Where", {drawnOk, drawnI, fbI});
          const RowValue irow = emitTo(nn, "Where", {isPos, bNgStart, negRow});
          const RowValue active = emitTo(nn, "boolean_or", {isPos, emitTo(nn, "not_equals", {negRow, bNgStart})});
          const RowValue rowOk = emitTo(nn, "boolean_and",
                                        {emitTo(nn, "greater_equal", {irow, bZ1I}), emitTo(nn, "less", {irow, bV})});
          const RowValue safeRow = emitTo(nn, "Where", {rowOk, irow, bZ1I});
          const RowValue oneT = emitTo(nn, "set_scalar", {bZ1T}, {}, {ArgBinding::literal(1.0)});
          const RowValue labelT = emitTo(nn, "Where", {isPos, oneT, bZ1T});
          const RowValue syn1NegRow = emitTo(nn, "gather", {bSyn1Neg, safeRow}, {d0}, {}, {bFalse});
          const RowValue dot = emitTo(nn, "reduce_sum", {emitTo(nn, "multiply", {bVec, syn1NegRow})}, {d1}, {}, {bTrue});
          const RowValue dot1d = emitTo(nn, "reshape", {dot}, {d1});
          const RowValue six = emitTo(nn, "set_scalar", {bZ1T}, {}, {ArgBinding::literal(6.0)});
          const RowValue negSix = emitTo(nn, "set_scalar", {bZ1T}, {}, {ArgBinding::literal(-6.0)});
          const RowValue scale =
              emitTo(nn, "set_scalar", {bZ1T}, {}, {ArgBinding::literal(static_cast<double>(expLen) / 12.0)});
          const RowValue gt6 = emitTo(nn, "greater", {dot1d, six});
          const RowValue ltNeg6 = emitTo(nn, "less", {dot1d, negSix});
          const RowValue idxF = emitTo(nn, "multiply", {emitTo(nn, "add", {dot1d, six}), scale});
          const RowValue idxI = emitTo(nn, "cast", {idxF}, {asI64});
          const RowValue idxOk = emitTo(nn, "boolean_and",
                                        {emitTo(nn, "greater_equal", {idxI, bZ1I}), emitTo(nn, "less", {idxI, bE})});
          const RowValue safeIdx = emitTo(nn, "Where", {idxOk, idxI, bZ1I});
          const RowValue fVal = emitTo(nn, "gather", {bExp, safeIdx}, {d0}, {}, {bFalse});
          const RowValue gHigh = emitTo(nn, "multiply", {emitTo(nn, "subtract", {labelT, oneT}), bAlphaT});
          const RowValue gLow = emitTo(nn, "multiply", {labelT, bAlphaT});
          const RowValue gMid = emitTo(nn, "Where",
                                       {idxOk, emitTo(nn, "multiply", {emitTo(nn, "subtract", {labelT, fVal}), bAlphaT}),
                                        bZ1T});
          const RowValue gRaw = emitTo(nn, "Where", {gt6, gHigh, emitTo(nn, "Where", {ltNeg6, gLow, gMid})});
          const RowValue g = emitTo(nn, "reshape", {emitTo(nn, "Where", {emitTo(nn, "boolean_and", {active, rowOk}), gRaw, bZ1T})},
                                    {d1, d1});

          const RowValue neu1eNext = emitTo(nn, "add", {bNeu1e, emitTo(nn, "multiply", {g, syn1NegRow})});
          if (hasInf) {
            nn.push_back(RowGraphNode{"identity", {neu1eNext}, RowValue::output(0), {}, {}, {}});
          } else {
            const RowValue deltaNeg = emitTo(nn, "multiply", {g, bVec});
            const RowValue syn1NegNext =
                emitTo(nn, "scatter_add", {bSyn1Neg, safeRow, deltaNeg}, {}, {}, {bFalse, bFalse});
            nn.push_back(RowGraphNode{"concat", {neu1eNext, syn1NegNext}, RowValue::output(0), {d0}, {}, {}});
          }
          nn.push_back(RowGraphNode{"Where", {isPos, bRng, rngAdv}, RowValue::output(1), {}, {}, {}});
          std::vector<RowValue> loopOps;
          if (hasInf) {
            loopOps = {neu1eIn, rngIn, syn1NegIn, vecIn, expIn, negIn, alphaTIn, ngStartIn, z1T};
          } else {
            const RowValue packIn = emitTo(pn, "concat", {neu1eIn, syn1NegIn}, {d0});
            loopOps = {packIn, rngIn, vecIn, expIn, negIn, alphaTIn, ngStartIn, z1T};
          }
          const int loopId = static_cast<int>(pn.size());
          pn.push_back(RowGraphNode{"",
                                    std::move(loopOps),
                                    RowValue::node(loopId),
                                    {lit(nsRounds + 1)},
                                    {},
                                    {},
                                    RowGraphNode::Kind::LOOP,
                                    {std::move(nsBody)},
                                    /*carriedInputs=*/2,
                                    /*carriedOutputs=*/2,
                                    /*ordinalInput=*/hasInf ? 9 : 8});
          const RowValue outPack = RowValue::node(loopId);
          if (hasInf) return {outPack, syn1NegIn};
          return {sliceRowsIn(pn, outPack, 0, 1), sliceRowsIn(pn, outPack, 1, V2)};
        };

        // Initial mutable state packed into [packRows, D] = concat({syn0, syn1, syn1Neg, inf}).
        const RowValue guardZero2d = emit("reshape", {guardZero}, {d1, d1});
        const RowValue syn0State = emit("add", {RowValue::input(static_cast<int>(syn0Idx)), guardZero2d});
        const RowValue syn1State = hasSyn1 ? RowValue::input(static_cast<int>(syn1Idx)) : zero1D;
        const RowValue syn1NegState = hasSyn1Neg ? RowValue::input(static_cast<int>(syn1NegIdx)) : zero1D;
        const RowValue infState =
            hasInf ? emit("add", {emit("reshape", {RowValue::input(static_cast<int>(infIdx))}, {d1, lit(D)}), guardZero2d})
                   : zero1D;
        const RowValue packInit = emit("concat", {syn0State, syn1State, syn1NegState, infState}, {d0});
        const RowValue rngState = useNs ? rngVec : zero1I64;
        const RowValue alphaState = alphaVec;

        // Outer iteration LOOP (trips = outerIters) containing inner batch LOOP (trips = B).
        // Carried in outer LOOP: 0:pack [packRows,D], 1:rngVec [useNs?B:1], 2:alphaVec [B]
        // Non-carried in outer LOOP: 3:expFlat, 4:negFlat, 5:targetVec, 6:ngVec, 7:hsIdxMat, 8:hsCodeMat,
        //                            9:ctxMat, 10:lockedMat, 11:numLabelsVec, 12:zero1T, 13:zero1D
        // Ordinal in outer LOOP: 14:iterIdx [1] INT64
        RowGraph iterBody;
        iterBody.opLabel = "w2v_iter";
        iterBody.realInputs = 15;
        iterBody.realOutputs = 3;
        iterBody.rank = -1;
        for (int i = 1; i < iterBody.realInputs; ++i) iterBody.anyRankInputs.push_back(i);
        auto& in = iterBody.nodes;
        const RowValue iPack = RowValue::input(0);
        const RowValue iRng = RowValue::input(1);
        const RowValue iAlpha = RowValue::input(2);
        const RowValue iExp = RowValue::input(3);
        const RowValue iNeg = RowValue::input(4);
        const RowValue iTarget = RowValue::input(5);
        const RowValue iNg = RowValue::input(6);
        const RowValue iHsIdx = RowValue::input(7);
        const RowValue iHsCode = RowValue::input(8);
        const RowValue iCtx = RowValue::input(9);
        const RowValue iLocked = RowValue::input(10);
        const RowValue iNumLbl = RowValue::input(11);
        const RowValue iZ1T = RowValue::input(12);
        const RowValue iZ1D = RowValue::input(13);
        const RowValue iIter = RowValue::input(14);

        const RowValue iSyn0 = sliceRowsIn(in, iPack, offSyn0, V);
        const RowValue iSyn1 = sliceRowsIn(in, iPack, offSyn1, V1);
        const RowValue iSyn1Neg = sliceRowsIn(in, iPack, offSyn1Neg, V2);
        const RowValue iInf = sliceRowsIn(in, iPack, offInf, 1);

        // Inner batch LOOP (trips = B):
        // Carried: 0:bPack [packRows,D] (inf slot holds sumNeu1e when skipgramInfSum else live inf)
        // Non-carried: 1:fixedInf [1,D], 2:rngVec [useNs?B:1], 3:alphaVec [B], 4:expFlat, 5:negFlat, 6:targetVec,
        //              7:ngVec, 8:hsIdxMat, 9:hsCodeMat, 10:ctxMat, 11:lockedMat, 12:numLabelsVec, 13:zero1T, 14:zero1D
        // Ordinal: 15:tIdx [1] INT64
        const bool skipgramInfSum = (!isCbow && hasInf);
        RowGraph batchBody;
        batchBody.opLabel = "w2v_batch_item";
        batchBody.realInputs = 16;
        batchBody.realOutputs = 1;
        batchBody.rank = -1;
        for (int i = 1; i < batchBody.realInputs; ++i) batchBody.anyRankInputs.push_back(i);
        auto& bn = batchBody.nodes;
        const RowValue bPack = RowValue::input(0);
        const RowValue bFixedInf = RowValue::input(1);
        const RowValue bRngVec = RowValue::input(2);
        const RowValue bAlphaVec = RowValue::input(3);
        const RowValue bExp = RowValue::input(4);
        const RowValue bNeg = RowValue::input(5);
        const RowValue bTarget = RowValue::input(6);
        const RowValue bNg = RowValue::input(7);
        const RowValue bHsIdx = RowValue::input(8);
        const RowValue bHsCode = RowValue::input(9);
        const RowValue bCtx = RowValue::input(10);
        const RowValue bLocked = RowValue::input(11);
        const RowValue bNumLbl = RowValue::input(12);
        const RowValue bZ1T = RowValue::input(13);
        const RowValue bZ1D = RowValue::input(14);
        const RowValue bT = RowValue::input(15);

        const RowValue bSyn0 = sliceRowsIn(bn, bPack, offSyn0, V);
        const RowValue bSyn1 = sliceRowsIn(bn, bPack, offSyn1, V1);
        const RowValue bSyn1Neg = sliceRowsIn(bn, bPack, offSyn1Neg, V2);
        const RowValue bInfOrSum = sliceRowsIn(bn, bPack, offInf, 1);

        const RowValue bZ1I = emitTo(bn, "cast", {bZ1T}, {asI64});
        const RowValue alphaD = emitTo(bn, "gather", {bAlphaVec, bT}, {d0}, {}, {bFalse});
        const RowValue alphaT = emitTo(bn, "cast", {alphaD}, {asT});
        RowValue vec = bZ1D;
        RowValue targetRow1d = bZ1I;
        RowValue ctxRow1d = bZ1I;
        RowValue lockedRow1d = bZ1I;
        if (!isCbow) {
          if (hasInf) {
            vec = bFixedInf;
          } else {
            targetRow1d = emitTo(bn, "gather", {bTarget, bT}, {d0}, {}, {bFalse});
            vec = emitTo(bn, "gather", {bSyn0, targetRow1d}, {d0}, {}, {bFalse});
          }
        } else {
          RowValue neu1Sum = bZ1D;
          RowValue cntT = bZ1T;
          if (contextWidth > 0) {
            ctxRow1d = emitTo(bn, "reshape", {emitTo(bn, "gather", {bCtx, bT}, {d0}, {}, {bFalse})}, {lit(contextWidth)});
            lockedRow1d =
                emitTo(bn, "reshape", {emitTo(bn, "gather", {bLocked, bT}, {d0}, {}, {bFalse})}, {lit(contextWidth)});
            const RowValue ctxValid = emitTo(bn, "greater_equal", {ctxRow1d, bZ1I});
            const RowValue safeCtx = emitTo(bn, "Where", {ctxValid, ctxRow1d, bZ1I});
            const RowValue ctxVecs = emitTo(bn, "gather", {bSyn0, safeCtx}, {d0}, {}, {bFalse});
            const RowValue ctxMask2d = emitTo(bn, "reshape", {ctxValid}, {lit(contextWidth), d1});
            const RowValue maskedCtx = emitTo(bn, "Where", {ctxMask2d, ctxVecs, bZ1T});
            neu1Sum = emitTo(bn, "reduce_sum", {maskedCtx}, {d0}, {}, {bTrue});
            cntT = emitTo(bn, "reduce_sum", {emitTo(bn, "cast", {ctxValid}, {asT})}, {d0}, {}, {bTrue});
          }
          if (hasInf) {
            neu1Sum = emitTo(bn, "add", {neu1Sum, bInfOrSum});
            cntT = emitTo(bn, "add", {cntT, emitTo(bn, "set_scalar", {bZ1T}, {}, {ArgBinding::literal(1.0)})});
          }
          const RowValue oneT = emitTo(bn, "set_scalar", {bZ1T}, {}, {ArgBinding::literal(1.0)});
          const RowValue divDen = emitTo(bn, "reshape", {emitTo(bn, "maximum", {cntT, oneT})}, {d1, d1});
          vec = emitTo(bn, "divide", {neu1Sum, divDen});
        }

        RowValue neu1eCur = bZ1D;
        RowValue syn1Cur = bSyn1;
        RowValue syn1NegCur = bSyn1Neg;
        if (useHs) {
          const RowValue hsIdxRow =
              emitTo(bn, "reshape", {emitTo(bn, "gather", {bHsIdx, bT}, {d0}, {}, {bFalse})}, {lit(hsRounds)});
          const RowValue hsCodeRow =
              emitTo(bn, "reshape", {emitTo(bn, "gather", {bHsCode, bT}, {d0}, {}, {bFalse})}, {lit(hsRounds)});
          auto hsRes = emitHsLoop(bn, neu1eCur, syn1Cur, vec, bExp, alphaT, hsIdxRow, hsCodeRow, bZ1T);
          neu1eCur = hsRes.first;
          syn1Cur = hsRes.second;
        }
        if (useNs) {
          const RowValue ngStart1d = emitTo(bn, "gather", {bNg, bT}, {d0}, {}, {bFalse});
          const RowValue rng1d = emitTo(bn, "gather", {bRngVec, bT}, {d0}, {}, {bFalse});
          auto nsRes = emitNsLoop(bn, neu1eCur, rng1d, syn1NegCur, vec, bExp, bNeg, alphaT, ngStart1d, bZ1T);
          neu1eCur = nsRes.first;
          syn1NegCur = nsRes.second;
        }

        RowValue syn0Next = bSyn0;
        RowValue infOrSumNext = bInfOrSum;
        if (hasInf) {
          infOrSumNext = emitTo(bn, "add", {bInfOrSum, neu1eCur});
        } else if (!isCbow) {
          syn0Next = emitTo(bn, "scatter_add", {bSyn0, targetRow1d, neu1eCur}, {}, {}, {bFalse, bFalse});
        } else if (contextWidth > 0) {
          const RowValue oneI = constI64In(bn, bZ1I, 1);
          const RowValue cIdx = large_indexed::emitIota1d(bn, oneI, contextWidth);
          const RowValue ctxGe0 = emitTo(bn, "greater_equal", {ctxRow1d, bZ1I});
          const RowValue notLocked = emitTo(bn, "not_equals", {lockedRow1d, oneI});
          RowValue updMask = emitTo(bn, "boolean_and", {ctxGe0, notLocked});
          if (!trainWords) {
            const RowValue nl = emitTo(bn, "gather", {bNumLbl, bT}, {d0}, {}, {bFalse});
            const RowValue cw = constI64In(bn, bZ1I, contextWidth);
            const RowValue rawStart = emitTo(bn, "subtract", {cw, nl});
            const RowValue starter = emitTo(bn, "maximum", {rawStart, bZ1I});
            updMask = emitTo(bn, "boolean_and", {updMask, emitTo(bn, "greater_equal", {cIdx, starter})});
          }
          const RowValue safeCtx = emitTo(bn, "Where", {ctxGe0, ctxRow1d, bZ1I});
          const RowValue tiledErr = emitTo(bn, "tile", {neu1eCur}, {lit(contextWidth), d1});
          const RowValue updMask2d = emitTo(bn, "reshape", {updMask}, {lit(contextWidth), d1});
          const RowValue deltas = emitTo(bn, "Where", {updMask2d, tiledErr, bZ1T});
          syn0Next = emitTo(bn, "scatter_add", {bSyn0, safeCtx, deltas}, {}, {}, {bFalse, bFalse});
        }

        bn.push_back(
            RowGraphNode{"concat", {syn0Next, syn1Cur, syn1NegCur, infOrSumNext}, RowValue::output(0), {d0}, {}, {}});

        const RowValue batchPackInit =
            skipgramInfSum ? emitTo(in, "concat", {iSyn0, iSyn1, iSyn1Neg, iZ1D}, {d0}) : iPack;
        const int batchLoopId = static_cast<int>(in.size());
        in.push_back(RowGraphNode{"",
                                  {batchPackInit, iInf, iRng, iAlpha, iExp, iNeg, iTarget, iNg, iHsIdx, iHsCode, iCtx,
                                   iLocked, iNumLbl, iZ1T, iZ1D},
                                  RowValue::node(batchLoopId),
                                  {lit(B)},
                                  {},
                                  {},
                                  RowGraphNode::Kind::LOOP,
                                  {std::move(batchBody)},
                                  /*carriedInputs=*/1,
                                  /*carriedOutputs=*/1,
                                  /*ordinalInput=*/15});

        RowValue afterPack = RowValue::node(batchLoopId);
        if (skipgramInfSum) {
          const RowValue aSyn0 = sliceRowsIn(in, afterPack, offSyn0, V);
          const RowValue aSyn1 = sliceRowsIn(in, afterPack, offSyn1, V1);
          const RowValue aSyn1Neg = sliceRowsIn(in, afterPack, offSyn1Neg, V2);
          const RowValue aSum = sliceRowsIn(in, afterPack, offInf, 1);
          const RowValue aInf = emitTo(in, "add", {iInf, aSum});
          afterPack = emitTo(in, "concat", {aSyn0, aSyn1, aSyn1Neg, aInf}, {d0});
        }
        RowValue afterRng = iRng;
        if (useNs) {
          const RowValue iZ1I = emitTo(in, "cast", {iZ1T}, {asI64});
          const RowValue aConst = constI64In(in, iZ1I, static_cast<LongType>(lcgA));
          const RowValue cConst = constI64In(in, iZ1I, static_cast<LongType>(lcgC));
          afterRng = emitTo(in, "add", {emitTo(in, "multiply", {iRng, aConst}), cConst});
        }

        // Learning rate decay: alpha = (alpha - minLearningRate) / (iterations - iter) + minLearningRate
        const RowValue iZ1F64 = emitTo(in, "cast", {iZ1T}, {asF64});
        const RowValue minLr = emitTo(in, "set_scalar", {iZ1F64}, {}, {ArgBinding::literal(minLearningRate)});
        const RowValue itersF64 =
            emitTo(in, "set_scalar", {iZ1F64}, {}, {ArgBinding::literal(static_cast<double>(iterations))});
        const RowValue iterF64 = emitTo(in, "cast", {iIter}, {asF64});
        const RowValue denom = emitTo(in, "subtract", {itersF64, iterF64});
        const RowValue alphaNext =
            emitTo(in, "add", {emitTo(in, "divide", {emitTo(in, "subtract", {iAlpha, minLr}), denom}), minLr});

        in.push_back(RowGraphNode{"identity", {afterPack}, RowValue::output(0), {}, {}, {}});
        in.push_back(RowGraphNode{"identity", {afterRng}, RowValue::output(1), {}, {}, {}});
        in.push_back(RowGraphNode{"identity", {alphaNext}, RowValue::output(2), {}, {}, {}});

        const int iterLoopId = static_cast<int>(nodes.size());
        nodes.push_back(RowGraphNode{"",
                                     {packInit, rngState, alphaState, expFlat, negFlat, targetVec, ngVec, hsIdxMat,
                                      hsCodeMat, ctxMat, lockedMat, numLabelsVec, zero1T, zero1D},
                                     RowValue::node(iterLoopId),
                                     {lit(outerIters)},
                                     {},
                                     {},
                                     RowGraphNode::Kind::LOOP,
                                     {std::move(iterBody)},
                                     /*carriedInputs=*/3,
                                     /*carriedOutputs=*/3,
                                     /*ordinalInput=*/14});

        const RowValue finalPack = RowValue::node(iterLoopId);
        const RowValue finalSyn0 = sliceRowsIn(nodes, finalPack, offSyn0, V);
        const RowValue finalSyn1 = sliceRowsIn(nodes, finalPack, offSyn1, V1);
        const RowValue finalSyn1Neg = sliceRowsIn(nodes, finalPack, offSyn1Neg, V2);
        const RowValue finalInf = sliceRowsIn(nodes, finalPack, offInf, 1);

        // Bind all outputs (mutated tables receive updated values; empty outputs receive zeros_as;
        // unmodified non-empty outputs pass through cleanly for VulkanEagerExecutor alias staging).
        for (size_t o = 0; o < expectedArity; ++o) {
          const int oi = static_cast<int>(o);
          if (s.outputs[o].empty()) {
            nodes.push_back(RowGraphNode{"zeros_as", {RowValue::input(oi)}, RowValue::output(oi), {}, {}, {}});
          } else if (o == syn0Idx && !hasInf) {
            nodes.push_back(RowGraphNode{"identity", {finalSyn0}, RowValue::output(oi), {}, {}, {}});
          } else if (o == syn1Idx && useHs && !hasInf) {
            nodes.push_back(RowGraphNode{"identity", {finalSyn1}, RowValue::output(oi), {}, {}, {}});
          } else if (o == syn1NegIdx && useNs && !hasInf) {
            nodes.push_back(RowGraphNode{"identity", {finalSyn1Neg}, RowValue::output(oi), {}, {}, {}});
          } else if (o == infIdx && hasInf) {
            nodes.push_back(RowGraphNode{"reshape", {finalInf}, RowValue::output(oi), {ArgBinding::dimsOfOutput(oi)}, {}, {}});
          } else {
            nodes.push_back(RowGraphNode{"identity", {RowValue::input(oi)}, RowValue::output(oi), {}, {}, {}});
          }
        }
        describeRowGraph(d, row, graph);
        return true;
      }
    }
  }

  // matmul_bp with one rank-2 operand and one rank > 2 operand (generic/blas/matmul.cpp:448-482):
  // the rank-2 operand's gradient sums over the batch via a single flat^T * flat GEMM (matmulBatchSummedGradient).
  if (row->name == "matmul_bp" && s.inputs.size() == 3 && s.outputs.size() == 2 &&
      !s.inputs[0].empty() && !s.inputs[1].empty() && !s.inputs[2].empty() &&
      (s.iArgs.size() < 4 || s.iArgs[3] == 0) &&
      DataTypeUtils::isR(s.inputs[0].type) && DataTypeUtils::isR(s.inputs[1].type) &&
      DataTypeUtils::isR(s.inputs[2].type) && DataTypeUtils::isR(s.outputs[0].type) &&
      DataTypeUtils::isR(s.outputs[1].type)) {
    const int xRank = static_cast<int>(s.inputs[0].shape.size());
    const int yRank = static_cast<int>(s.inputs[1].shape.size());
    const int epsRank = static_cast<int>(s.inputs[2].shape.size());
    if (epsRank > 2 && ((xRank == 2 && yRank > 2) || (xRank > 2 && yRank == 2))) {
      const bool transX = s.iArgs.size() > 0 && s.iArgs[0] != 0;
      const bool transY = s.iArgs.size() > 1 && s.iArgs[1] != 0;
      const bool transZ = s.iArgs.size() > 2 && s.iArgs[2] != 0;
      const double alpha = !s.tArgs.empty() ? s.tArgs[0] : 1.0;
      RowGraph graph;
      graph.opLabel = "matmul_bp_batch_summed";
      graph.realInputs = 3;
      graph.realOutputs = 2;
      graph.rank = -1;
      graph.anyRankInputs = {1, 2};
      auto& nodes = graph.nodes;
      auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                      std::vector<ArgBinding> tArgs = {}) {
        const int id = static_cast<int>(nodes.size());
        nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                     std::move(tArgs), {}});
        return RowValue::node(id);
      };
      auto lit = [](LongType v) { return ArgBinding::literal(v); };
      auto swapLastTwo = [&](RowValue val, const std::vector<LongType>& sh, std::vector<LongType>& outSh) {
        outSh = sh;
        const size_t r = sh.size();
        std::swap(outSh[r - 2], outSh[r - 1]);
        std::vector<ArgBinding> perm;
        perm.reserve(r);
        for (size_t i = 0; i + 2 < r; ++i) perm.push_back(lit(static_cast<LongType>(i)));
        perm.push_back(lit(static_cast<LongType>(r - 1)));
        perm.push_back(lit(static_cast<LongType>(r - 2)));
        return emit("permute", {val}, std::move(perm));
      };
      auto foldRows = [&](RowValue val, const std::vector<LongType>& sh) {
        LongType rows = 1;
        for (size_t i = 0; i + 1 < sh.size(); ++i) rows *= sh[i];
        return emit("reshape", {val}, {lit(rows), lit(sh.back())});
      };
      const ArgBinding alphaArg = ArgBinding::literal(alpha);
      if (xRank == 2 && yRank > 2) {
        std::vector<LongType> gradTSh = s.inputs[2].shape;
        RowValue gradT = transZ ? RowValue::input(2) : swapLastTwo(RowValue::input(2), s.inputs[2].shape, gradTSh);
        std::vector<LongType> opYTSh = s.inputs[1].shape;
        RowValue opYT = transY ? RowValue::input(1) : swapLastTwo(RowValue::input(1), s.inputs[1].shape, opYTSh);
        const RowValue gFlat = foldRows(gradT, gradTSh);
        const RowValue yFlat = foldRows(opYT, opYTSh);
        nodes.push_back(RowGraphNode{"matmul",
                                     {transX ? yFlat : gFlat, transX ? gFlat : yFlat},
                                     RowValue::output(0),
                                     {lit(1), lit(0), lit(0)},
                                     {alphaArg},
                                     {}});
        std::vector<ArgBinding> xBroadSh;
        std::vector<ArgBinding> xTileReps;
        for (int i = 0; i + 2 < epsRank; ++i) {
          xBroadSh.push_back(lit(1));
          xTileReps.push_back(lit(s.inputs[2].shape[static_cast<size_t>(i)]));
        }
        xBroadSh.push_back(lit(s.inputs[0].shape[0]));
        xBroadSh.push_back(lit(s.inputs[0].shape[1]));
        xTileReps.push_back(lit(1));
        xTileReps.push_back(lit(1));
        const RowValue xBatched =
            emit("tile", {emit("reshape", {RowValue::input(0)}, std::move(xBroadSh))}, std::move(xTileReps));
        nodes.push_back(RowGraphNode{"matmul",
                                     {xBatched, RowValue::input(2)},
                                     RowValue::output(1),
                                     {lit(transX ? 0 : 1), lit(transZ ? 1 : 0), lit(transY ? 1 : 0)},
                                     {alphaArg},
                                     {}});
      } else {
        std::vector<LongType> gradSh = s.inputs[2].shape;
        RowValue grad = transZ ? swapLastTwo(RowValue::input(2), s.inputs[2].shape, gradSh) : RowValue::input(2);
        const RowValue gFlat = foldRows(grad, gradSh);
        const RowValue dxFlat = emit("matmul", {gFlat, RowValue::input(1)},
                                     {lit(0), lit(transY ? 0 : 1), lit(0)}, {alphaArg});
        std::vector<LongType> dxLogSh = gradSh;
        dxLogSh.back() = transY ? s.inputs[1].shape[1] : s.inputs[1].shape[0];
        std::vector<ArgBinding> dxLogArgs;
        for (LongType ext : dxLogSh) dxLogArgs.push_back(lit(ext));
        if (!transX) {
          nodes.push_back(RowGraphNode{"reshape", {dxFlat}, RowValue::output(0), std::move(dxLogArgs), {}, {}});
        } else {
          const RowValue dxLog = emit("reshape", {dxFlat}, std::move(dxLogArgs));
          std::vector<ArgBinding> perm;
          const size_t r = dxLogSh.size();
          for (size_t i = 0; i + 2 < r; ++i) perm.push_back(lit(static_cast<LongType>(i)));
          perm.push_back(lit(static_cast<LongType>(r - 1)));
          perm.push_back(lit(static_cast<LongType>(r - 2)));
          nodes.push_back(RowGraphNode{"permute", {dxLog}, RowValue::output(0), std::move(perm), {}, {}});
        }
        std::vector<LongType> opXSh = s.inputs[0].shape;
        RowValue opX = transX ? swapLastTwo(RowValue::input(0), s.inputs[0].shape, opXSh) : RowValue::input(0);
        const RowValue xFlat = foldRows(opX, opXSh);
        nodes.push_back(RowGraphNode{"matmul",
                                     {transY ? gFlat : xFlat, transY ? xFlat : gFlat},
                                     RowValue::output(1),
                                     {lit(1), lit(0), lit(0)},
                                     {alphaArg},
                                     {}});
      }
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // moe_weighted_sum flat mode (mode == 1, 3 inputs: expertOutputs [totalRows, D], weights [T, topK],
  // rowIndex [totalRows, 2] INT32/INT64 -> output [T, D]). Out-of-range {token, k} rows contribute nothing.
  if (row->name == "moe_weighted_sum" && s.inputs.size() == 3 && s.outputs.size() == 1 &&
      !s.iArgs.empty() && s.iArgs[0] == 1 &&
      DataTypeUtils::isR(s.inputs[0].type) && DataTypeUtils::isR(s.inputs[1].type) &&
      (s.inputs[2].type == DataType::INT32 || s.inputs[2].type == DataType::INT64) &&
      DataTypeUtils::isR(s.outputs[0].type) &&
      s.inputs[0].shape.size() == 2 && s.inputs[1].shape.size() == 2 && s.inputs[2].shape.size() == 2 &&
      s.outputs[0].shape.size() == 2 && s.inputs[2].shape[1] == 2 &&
      s.inputs[0].shape[0] == s.inputs[2].shape[0] &&
      s.outputs[0].shape[0] == s.inputs[1].shape[0] && s.outputs[0].shape[1] == s.inputs[0].shape[1]) {
    const LongType totalRows = s.inputs[0].shape[0];
    const LongType D = s.inputs[0].shape[1];
    const LongType T = s.inputs[1].shape[0];
    const LongType topK = s.inputs[1].shape[1];
    const DataType eoType = s.inputs[0].type;
    const DataType outType = s.outputs[0].type;
    if (T == 0 || D == 0 || totalRows == 0 || topK == 0) {
      d.kind = RowProgramKind::FILL;
      d.fill = FillContract{};
      d.fill.outputType = outType;
      d.fill.hasDefinedValue = true;
      d.fill.fillValue = 0.0;
      bindTypes(d, outType, outType);
      return true;
    }
    const DataType accType = (eoType == DataType::DOUBLE) ? DataType::DOUBLE : DataType::FLOAT32;
    RowGraph graph;
    graph.opLabel = "moe_weighted_sum_flat";
    graph.realInputs = 3;
    graph.realOutputs = 1;
    graph.rank = -1;
    graph.anyRankInputs = {1, 2};
    auto& nodes = graph.nodes;
    auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                    std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
      const int id = static_cast<int>(nodes.size());
      nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                   std::move(tArgs), std::move(bArgs)});
      return RowValue::node(id);
    };
    auto lit = [](LongType v) { return ArgBinding::literal(v); };
    const ArgBinding d0 = lit(0);
    const ArgBinding d1 = lit(1);
    const ArgBinding asI64 = lit(static_cast<LongType>(DataType::INT64));
    const ArgBinding asAcc = lit(static_cast<LongType>(accType));
    const ArgBinding asEo = lit(static_cast<LongType>(eoType));
    const ArgBinding asOut = lit(static_cast<LongType>(outType));
    const RowValue ri64 = (s.inputs[2].type == DataType::INT64) ? RowValue::input(2)
                                                                : emit("cast", {RowValue::input(2)}, {asI64});
    const RowValue tok = emit("reshape", {emit("slice", {ri64}, {d0, d0, lit(totalRows), d1})}, {lit(totalRows)});
    const RowValue kIdx = emit("reshape", {emit("slice", {ri64}, {d0, d1, lit(totalRows), d1})}, {lit(totalRows)});
    const RowValue z1I = emit("zeros_as", {emit("slice", {tok}, {d0, d1})});
    const RowValue tI = emit("add_scalar", {z1I}, {}, {ArgBinding::literal(static_cast<double>(T))});
    const RowValue topKI = emit("add_scalar", {z1I}, {}, {ArgBinding::literal(static_cast<double>(topK))});
    const RowValue validTok =
        emit("boolean_and", {emit("greater_equal", {tok, z1I}), emit("less", {tok, tI})});
    const RowValue validK =
        emit("boolean_and", {emit("greater_equal", {kIdx, z1I}), emit("less", {kIdx, topKI})});
    const RowValue valid = emit("boolean_and", {validTok, validK});
    const RowValue safeTok = emit("Where", {valid, tok, z1I});
    const RowValue safeK = emit("Where", {valid, kIdx, z1I});
    const RowValue flatWIdx = emit("add", {emit("multiply", {safeTok, topKI}), safeK});
    const RowValue wAcc =
        (s.inputs[1].type == accType) ? RowValue::input(1) : emit("cast", {RowValue::input(1)}, {asAcc});
    const RowValue wFlat = emit("reshape", {wAcc}, {lit(T * topK)});
    const RowValue wGath = emit("gather", {wFlat, flatWIdx}, {d0}, {}, {ArgBinding::literalBoolArg(false)});
    const RowValue eoAcc =
        (eoType == accType) ? RowValue::input(0) : emit("cast", {RowValue::input(0)}, {asAcc});
    const RowValue prod = emit("multiply", {eoAcc, emit("reshape", {wGath}, {lit(totalRows), d1})});
    const RowValue scaled =
        emit("Where", {emit("reshape", {valid}, {lit(totalRows), d1}), prod, emit("zeros_as", {eoAcc})});
    const RowValue summed = emit("unsorted_segment_sum", {scaled, safeTok}, {lit(T)});
    if (eoType == outType) {
      if (accType == outType) {
        nodes.push_back(RowGraphNode{"identity", {summed}, RowValue::output(0), {}, {}, {}});
      } else {
        nodes.push_back(RowGraphNode{"cast", {summed}, RowValue::output(0), {asOut}, {}, {}});
      }
    } else {
      const RowValue rounded = (accType == eoType) ? summed : emit("cast", {summed}, {asEo});
      nodes.push_back(RowGraphNode{"cast", {rounded}, RowValue::output(0), {asOut}, {}, {}});
    }
    describeRowGraph(d, row, graph);
    return true;
  }

  // Adaptive pooling with non-divisible spatial extents (adaptive_pooling.cpp:108-120):
  // stride = floor(in / out), kernel = in - (out - 1) * stride, VALID mode (isSameMode = 0),
  // layout = isNCHW ? 0 : 1.
  if ((row->name == "adaptive_avgpool2d" || row->name == "adaptive_maxpool2d" ||
       row->name == "adaptive_avgpool2d_bp" || row->name == "adaptive_maxpool2d_bp") &&
      s.outputs.size() == 1 && s.iArgs.size() >= 2 &&
      !s.inputs.empty() && s.inputs[0].shape.size() == 4) {
    const bool backward = (row->name == "adaptive_avgpool2d_bp" || row->name == "adaptive_maxpool2d_bp");
    const size_t expectedIn = backward ? 2u : 1u;
    const bool isNchw = s.iArgs.size() > 2 ? (s.iArgs[2] != 0) : true;
    const LongType outH = s.iArgs[0];
    const LongType outW = s.iArgs[1];
    const auto& inSh = s.inputs[0].shape;
    const LongType b = inSh[0];
    const LongType c = isNchw ? inSh[1] : inSh[3];
    const LongType inH = isNchw ? inSh[2] : inSh[1];
    const LongType inW = isNchw ? inSh[3] : inSh[2];
    const std::vector<LongType> pooledSh =
        isNchw ? std::vector<LongType>{b, c, outH, outW} : std::vector<LongType>{b, outH, outW, c};
    const bool shapesOk = s.inputs.size() == expectedIn && b > 0 && c > 0 && inH > 0 && inW > 0 &&
                          outH > 0 && outW > 0 && inH >= outH && inW >= outW &&
                          (backward ? (s.inputs[1].shape == pooledSh && s.outputs[0].shape == inSh)
                                    : (s.outputs[0].shape == pooledSh));
    const bool isGlobalFwd = !backward && outH == 1 && outW == 1;
    if (shapesOk && !isGlobalFwd && (inH % outH != 0 || inW % outW != 0)) {
      const LongType sH = inH / outH;
      const LongType sW = inW / outW;
      const LongType kH = inH - (outH - 1) * sH;
      const LongType kW = inW - (outW - 1) * sW;
      const char* innerOp =
          (row->name == "adaptive_avgpool2d") ? "avgpool2d"
          : (row->name == "adaptive_maxpool2d") ? "maxpool2d"
          : (row->name == "adaptive_avgpool2d_bp") ? "avgpool2d_bp" : "maxpool2d_bp";
      RowGraph graph;
      graph.opLabel = row->name.c_str();
      graph.realInputs = static_cast<int>(expectedIn);
      graph.realOutputs = 1;
      graph.rank = 4;
      graph.inputRanks.assign(expectedIn, 4);
      auto lit = [](LongType v) { return ArgBinding::literal(v); };
      std::vector<RowValue> ops = {RowValue::input(0)};
      if (backward) ops.push_back(RowValue::input(1));
      graph.nodes.push_back(RowGraphNode{
          innerOp,
          std::move(ops),
          RowValue::output(0),
          {lit(kH), lit(kW), lit(sH), lit(sW), lit(0), lit(0), lit(1), lit(1), lit(0), lit(0), lit(isNchw ? 0 : 1)},
          {},
          {}});
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  if (row->name == "adaptive_avgpool3d" && s.inputs.size() == 1 && s.outputs.size() == 1 &&
      s.iArgs.size() >= 3 && s.inputs[0].shape.size() == 5) {
    const bool isNcdhw = s.iArgs.size() > 3 ? (s.iArgs[3] != 0) : true;
    const LongType outD = s.iArgs[0];
    const LongType outH = s.iArgs[1];
    const LongType outW = s.iArgs[2];
    const auto& inSh = s.inputs[0].shape;
    const LongType b = inSh[0];
    const LongType c = isNcdhw ? inSh[1] : inSh[4];
    const LongType inD = isNcdhw ? inSh[2] : inSh[1];
    const LongType inH = isNcdhw ? inSh[3] : inSh[2];
    const LongType inW = isNcdhw ? inSh[4] : inSh[3];
    const std::vector<LongType> pooledSh =
        isNcdhw ? std::vector<LongType>{b, c, outD, outH, outW}
                : std::vector<LongType>{b, outD, outH, outW, c};
    if (b > 0 && c > 0 && inD > 0 && inH > 0 && inW > 0 && outD > 0 && outH > 0 && outW > 0 &&
        inD >= outD && inH >= outH && inW >= outW && !(outD == 1 && outH == 1 && outW == 1) &&
        s.outputs[0].shape == pooledSh && (inD % outD != 0 || inH % outH != 0 || inW % outW != 0)) {
      const LongType sD = inD / outD;
      const LongType sH = inH / outH;
      const LongType sW = inW / outW;
      const LongType kD = inD - (outD - 1) * sD;
      const LongType kH = inH - (outH - 1) * sH;
      const LongType kW = inW - (outW - 1) * sW;
      RowGraph graph;
      graph.opLabel = "adaptive_avgpool3d_nondiv";
      graph.realInputs = 1;
      graph.realOutputs = 1;
      graph.rank = 5;
      graph.inputRanks = {5};
      auto lit = [](LongType v) { return ArgBinding::literal(v); };
      graph.nodes.push_back(RowGraphNode{
          "avgpool3dnew",
          {RowValue::input(0)},
          RowValue::output(0),
          {lit(kD), lit(kH), lit(kW), lit(sD), lit(sH), lit(sW), lit(0), lit(0), lit(0),
           lit(1), lit(1), lit(1), lit(0), lit(0), lit(isNcdhw ? 0 : 1)},
          {},
          {}});
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // check_numerics (parity_ops/check_numerics.cpp): verifies every element of input 0 is finite (raising
  // KERNEL_STATUS_GATHER_INDEX on any NaN or Inf via a device-checked gather) and forwards input 0 bit-for-bit.
  // Optional input 1 (UTF8 message) is unread and bound via VulkanSegmentRecorder's unread-input placeholder.
  if (row->name == "check_numerics" && (s.inputs.size() == 1 || s.inputs.size() == 2) && s.outputs.size() == 1 &&
      DataTypeUtils::isR(s.inputs[0].type) && s.outputs[0].type == s.inputs[0].type &&
      s.outputs[0].shape == s.inputs[0].shape) {
    const LongType nElems = s.inputs[0].empty() ? 0 : s.inputs[0].elements();
    RowGraph graph;
    graph.opLabel = "check_numerics";
    graph.realInputs = static_cast<int>(s.inputs.size());
    graph.realOutputs = 1;
    graph.rank = -1;
    if (s.inputs.size() > 1) graph.anyRankInputs = {1};
    auto& nodes = graph.nodes;
    if (nElems <= 0) {
      nodes.push_back(RowGraphNode{"identity", {RowValue::input(0)}, RowValue::output(0), {}, {}, {}});
    } else {
      auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                      std::vector<ArgBinding> tArgs = {}) {
        const int id = static_cast<int>(nodes.size());
        nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                     std::move(tArgs), {}});
        return RowValue::node(id);
      };
      auto lit = [](LongType v) { return ArgBinding::literal(v); };
      const ArgBinding d0 = lit(0);
      const ArgBinding d1 = lit(1);
      const ArgBinding asI64 = lit(static_cast<LongType>(DataType::INT64));
      const RowValue fin = emit("isfinite", {RowValue::input(0)});
      const RowValue flatIn = emit("reshape", {RowValue::input(0)}, {lit(nElems)});
      const RowValue firstElem = large_indexed::emitSlice1d(nodes, flatIn, 0, 1);
      const RowValue z1T = emit("zeros_as", {firstElem});
      const RowValue one1T = emit("add_scalar", {z1T}, {}, {ArgBinding::literal(1.0)});
      const RowValue z1I = emit("cast", {z1T}, {asI64});
      const RowValue m1I = emit("add_scalar", {z1I}, {}, {ArgBinding::literal(-1.0)});
      const RowValue flatFin = emit("reshape", {fin}, {lit(nElems)});
      const RowValue idx = emit("Where", {flatFin, z1I, m1I});
      const RowValue chk = emit("gather", {one1T, idx}, {d0});  // default bArgs: checked=true
      const RowValue chk0 = large_indexed::emitSlice1d(nodes, chk, 0, 1);
      const RowValue chkFlag = emit("not_equals", {chk0, chk0});  // always false when finite; keeps chk live
      RowValue cond = chkFlag;
      if (!s.inputs[0].shape.empty()) {
        std::vector<ArgBinding> bcastShape(s.inputs[0].shape.size(), d1);
        cond = emit("reshape", {chkFlag}, std::move(bcastShape));
      } else {
        cond = emit("squeeze", {chkFlag}, {d0});
      }
      const RowValue zeroIn = emit("zeros_as", {RowValue::input(0)});
      nodes.push_back(RowGraphNode{"Where", {cond, zeroIn, RowValue::input(0)}, RowValue::output(0), {}, {}, {}});
    }
    describeRowGraph(d, row, graph);
    return true;
  }

  // mixture_of_experts & moe_shared_experts: handles positive capacityFactor (> 0), optional 1-output or
  // 4-output (returnRouterLogits) mixture_of_experts calls, and mixed floating weight/bias/output types.
  if ((row->name == "mixture_of_experts" || row->name == "moe_shared_experts") &&
      !s.inputs.empty() && !s.outputs.empty()) {
    const bool isShared = (row->name == "moe_shared_experts");
    const size_t minIn = isShared ? 6u : 3u;
    const size_t maxIn = isShared ? 7u : 4u;
    const bool validArity =
        s.inputs.size() >= minIn && s.inputs.size() <= maxIn &&
        (isShared ? (s.outputs.size() == 3) : (s.outputs.size() == 1 || s.outputs.size() == 3 || s.outputs.size() == 4));
    const double capacityFactor = !s.tArgs.empty() ? s.tArgs[0] : 0.0;
    const bool useSoftmaxGating = isShared || s.bArgs.empty() || s.bArgs[0] != 0;
    const bool returnRouterLogits = !isShared && s.bArgs.size() > 1 && s.bArgs[1] != 0;
    bool typesOk = validArity && useSoftmaxGating && !std::isnan(capacityFactor) &&
                   (!returnRouterLogits || s.outputs.size() >= 4) &&
                   s.iArgs.size() >= (isShared ? 3u : 2u);
    if (typesOk) {
      for (size_t i = 0; i < s.inputs.size(); ++i)
        if (!DataTypeUtils::isR(s.inputs[i].type)) typesOk = false;
      if (!DataTypeUtils::isR(s.outputs[0].type)) typesOk = false;
      if (s.outputs.size() > 1 && !DataTypeUtils::isR(s.outputs[1].type)) typesOk = false;
      if (s.outputs.size() > 2 && !DataTypeUtils::isZ(s.outputs[2].type)) typesOk = false;
      if (s.outputs.size() > 3 && !DataTypeUtils::isR(s.outputs[3].type)) typesOk = false;
    }
    bool mixedWeightTypes = false;
    if (typesOk) {
      const DataType baseT = s.inputs[0].type;
      for (size_t i = 1; i < s.inputs.size(); ++i)
        if (s.inputs[i].type != baseT) mixedWeightTypes = true;
      if (s.outputs[0].type != baseT) mixedWeightTypes = true;
      if (s.outputs.size() > 1 && s.outputs[1].type != baseT) mixedWeightTypes = true;
      if (s.outputs.size() > 2 && s.outputs[2].type != DataType::INT64) mixedWeightTypes = true;
      if (s.outputs.size() > 3 && s.outputs[3].type != baseT) mixedWeightTypes = true;
    }
    const bool needsSpecialized =
        capacityFactor > 0.0 || s.outputs.size() != 3 || returnRouterLogits || mixedWeightTypes;
    if (typesOk && needsSpecialized &&
        s.inputs[0].shape.size() == 3 && s.inputs[1].shape.size() == 2 && s.inputs[2].shape.size() == 3) {
      const auto& inSh = s.inputs[0].shape;
      const auto& gateSh = s.inputs[1].shape;
      const auto& expSh = s.inputs[2].shape;
      const LongType B = inSh[0], S = inSh[1], H = inSh[2];
      const LongType E = gateSh[1];
      const LongType numExpertsArg = s.iArgs[0];
      const LongType topK = s.iArgs[1];
      const bool normalizeProbs = s.iArgs.size() > 2 && s.iArgs[2] != 0;
      const bool hasBias = s.inputs.size() == maxIn;
      const int biasIdx = hasBias ? static_cast<int>(maxIn - 1) : -1;
      bool shapesOk = B > 0 && S > 0 && H > 0 && E > 0 && numExpertsArg == E && topK > 0 && topK <= E &&
                      gateSh[0] == H && expSh[0] == E && expSh[1] == H && expSh[2] == H &&
                      s.outputs[0].shape == std::vector<LongType>{B, S, H};
      if (shapesOk && s.outputs.size() > 1 && s.outputs[1].shape != std::vector<LongType>{B, S, E}) shapesOk = false;
      if (shapesOk && s.outputs.size() > 2 && s.outputs[2].shape != std::vector<LongType>{B, S, topK}) shapesOk = false;
      if (shapesOk && s.outputs.size() > 3 && s.outputs[3].shape != std::vector<LongType>{B, S, E}) shapesOk = false;
      if (shapesOk && hasBias &&
          (s.inputs[static_cast<size_t>(biasIdx)].shape != std::vector<LongType>{E, H}))
        shapesOk = false;
      LongType sharedInter = 0;
      if (shapesOk && isShared) {
        const auto& gSh = s.inputs[3].shape;
        const auto& uSh = s.inputs[4].shape;
        const auto& dSh = s.inputs[5].shape;
        if (gSh.size() != 2 || uSh.size() != 2 || dSh.size() != 2 || gSh[0] != H || uSh[0] != H ||
            uSh[1] != gSh[1] || dSh[0] != gSh[1] || dSh[1] != H || gSh[1] <= 0)
          shapesOk = false;
        else
          sharedInter = gSh[1];
      }
      if (shapesOk) {
        const LongType T = B * S;
        const DataType computeT = s.inputs[0].type;
        const DataType accT = (computeT == DataType::DOUBLE) ? DataType::DOUBLE : DataType::FLOAT32;
        LongType capacity = T;
        if (capacityFactor > 0.0) {
          const double perExpert = std::ceil(capacityFactor * static_cast<double>(T * topK) / static_cast<double>(E));
          if (perExpert < static_cast<double>(T)) capacity = perExpert < 1.0 ? 1 : static_cast<LongType>(perExpert);
        }
        const bool limited = (capacityFactor > 0.0 && capacity < T);

        RowGraph graph;
        graph.opLabel = isShared ? "moe_shared_experts_dyn" : "mixture_of_experts_dyn";
        graph.realInputs = static_cast<int>(s.inputs.size());
        graph.realOutputs = static_cast<int>(s.outputs.size());
        graph.rank = -1;
        for (int i = 1; i < graph.realInputs; ++i) graph.anyRankInputs.push_back(i);
        auto& nodes = graph.nodes;
        auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                        std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
          const int id = static_cast<int>(nodes.size());
          nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                       std::move(tArgs), std::move(bArgs)});
          return RowValue::node(id);
        };
        auto lit = [](LongType v) { return ArgBinding::literal(v); };
        const ArgBinding d0 = lit(0);
        const ArgBinding d1 = lit(1);
        const ArgBinding minusOne = lit(-1);
        const ArgBinding asComp = lit(static_cast<LongType>(computeT));
        const ArgBinding asAcc = lit(static_cast<LongType>(accT));
        const ArgBinding asI64 = lit(static_cast<LongType>(DataType::INT64));
        const ArgBinding keepTrue = ArgBinding::literalBoolArg(true);
        const ArgBinding keepFalse = ArgBinding::literalBoolArg(false);
        const ArgBinding alphaOne = ArgBinding::literal(1.0);
        auto toAcc = [&](int inIdx) -> RowValue {
          RowValue v = RowValue::input(inIdx);
          if (s.inputs[static_cast<size_t>(inIdx)].type != computeT) v = emit("cast", {v}, {asComp});
          if (accT != computeT) v = emit("cast", {v}, {asAcc});
          return v;
        };
        auto storeFloatOut = [&](RowValue valAcc, int outIdx) {
          const DataType outT = s.outputs[static_cast<size_t>(outIdx)].type;
          RowValue cur = valAcc;
          if (accT != computeT) cur = emit("cast", {cur}, {asComp});
          if (outT == computeT) {
            nodes.push_back(RowGraphNode{"identity", {cur}, RowValue::output(outIdx), {}, {}, {}});
          } else {
            nodes.push_back(RowGraphNode{"cast", {cur}, RowValue::output(outIdx),
                                         {lit(static_cast<LongType>(outT))}, {}, {}});
          }
        };

        const RowValue inAcc = toAcc(0);
        const RowValue gateWAcc = toAcc(1);
        const RowValue expWAcc = toAcc(2);
        const RowValue in2d = emit("reshape", {inAcc}, {lit(T), lit(H)});

        // Router logits + stable softmax + top_k in AccT.
        const RowValue logits2d = emit("matmul", {in2d, gateWAcc}, {d0, d0, d0}, {alphaOne});
        const RowValue maxLogit = emit("reduce_max", {logits2d}, {d1}, {}, {keepTrue});
        const RowValue shifted = emit("subtract", {logits2d, maxLogit});
        const RowValue expLogits = emit("exp", {shifted});
        const RowValue eZero = emit("zeros_as", {emit("slice", {gateWAcc}, {d0, d0, d1, lit(E)})});
        const RowValue onesERow = emit("add_scalar", {eZero}, {}, {alphaOne});
        const RowValue onesECol = emit("reshape", {onesERow}, {lit(E), d1});
        const RowValue sumExp = emit("matmul", {expLogits, onesECol}, {d0, d0, d0}, {alphaOne});
        const RowValue probs2d = emit("divide", {expLogits, sumExp});

        const int topKId = static_cast<int>(nodes.size());
        nodes.push_back(RowGraphNode{"top_k", {probs2d}, RowValue::node(topKId), {lit(topK)}, {}, {keepTrue}});
        nodes[static_cast<size_t>(topKId)].moreResults = {RowValue::nodeResult(topKId, 1)};
        const RowValue topKVals = RowValue::node(topKId);
        const RowValue topKIdx = RowValue::nodeResult(topKId, 1);

        const RowValue kZero = emit("zeros_as", {emit("slice", {topKVals}, {d0, d0, d1, lit(topK)})});
        const RowValue onesKRow = emit("add_scalar", {kZero}, {}, {alphaOne});
        RowValue scores = topKVals;
        if (normalizeProbs) {
          const RowValue onesKCol = emit("reshape", {onesKRow}, {lit(topK), d1});
          const RowValue scoreSum = emit("matmul", {topKVals, onesKCol}, {d0, d0, d0}, {alphaOne});
          const RowValue z1 = emit("zeros_as", {scoreSum});
          const RowValue pos = emit("greater", {scoreSum, z1});
          const RowValue safeSum = emit("Where", {pos, scoreSum, emit("add_scalar", {z1}, {}, {alphaOne})});
          scores = emit("Where", {pos, emit("divide", {topKVals, safeSum}), topKVals});
        }

        const RowValue flatIdx = emit("reshape", {topKIdx}, {lit(T * topK)});
        RowValue kept3d = RowValue::node(-1);
        if (limited) {
          const RowValue onesE1dI = emit("cast", {emit("reshape", {onesERow}, {lit(E)})}, {asI64});
          const RowValue eRange1E = emit("reshape",
                                         {emit("subtract", {emit("cumsum", {onesE1dI}, {d0, d0}), onesE1dI})},
                                         {d1, lit(E)});
          const RowValue ohBool = emit("equals", {emit("reshape", {flatIdx}, {lit(T * topK), d1}), eRange1E});
          const RowValue ohInt = emit("cast", {ohBool}, {asI64});
          const RowValue cum = emit("cumsum", {ohInt}, {d0, d0, d0});
          const RowValue posInExp = emit("reduce_sum", {emit("multiply", {cum, ohInt})}, {d1}, {}, {keepFalse});
          const RowValue capScalar = emit("add_scalar", {emit("zeros_as", {large_indexed::emitSlice1d(nodes, onesE1dI, 0, 1)})}, {},
                                          {ArgBinding::literal(static_cast<double>(capacity))});
          const RowValue keptFlat = emit("less_equal", {posInExp, capScalar});
          const RowValue kept2d = emit("reshape", {keptFlat}, {lit(T), lit(topK)});
          scores = emit("Where", {kept2d, scores, emit("zeros_as", {scores})});
          kept3d = emit("reshape", {keptFlat}, {lit(T), lit(topK), d1});
        }

        const RowValue wGathered = emit("gather", {expWAcc, flatIdx}, {d0}, {}, {keepFalse});
        const RowValue in3d = emit("reshape", {in2d}, {lit(T), d1, lit(H)});
        const RowValue inTiled = emit("tile", {in3d}, {d1, lit(topK), d1});
        const RowValue inBatched = emit("reshape", {inTiled}, {lit(T * topK), d1, lit(H)});
        const RowValue expertOutFlat = emit("matmul", {inBatched, wGathered}, {d0, d0, d0}, {alphaOne});
        RowValue expertOut = emit("reshape", {expertOutFlat}, {lit(T), lit(topK), lit(H)});
        if (hasBias) {
          const RowValue biasAcc = toAcc(biasIdx);
          const RowValue bGathered = emit("gather", {biasAcc, flatIdx}, {d0}, {}, {keepFalse});
          const RowValue b3d = emit("reshape", {bGathered}, {lit(T), lit(topK), lit(H)});
          expertOut = emit("add", {expertOut, b3d});
        }
        if (limited) {
          expertOut = emit("Where", {kept3d, expertOut, emit("zeros_as", {expertOut})});
        }
        const RowValue scores3d = emit("reshape", {scores}, {lit(T), lit(topK), d1});
        const RowValue weighted = emit("multiply", {expertOut, scores3d});
        const RowValue onesK3 = emit("tile", {emit("reshape", {onesKRow}, {d1, d1, lit(topK)})}, {lit(T), d1, d1});
        const RowValue routed3d = emit("matmul", {onesK3, weighted}, {d0, d0, d0}, {alphaOne});
        RowValue out2d = emit("reshape", {routed3d}, {lit(T), lit(H)});
        if (isShared) {
          (void)sharedInter;
          const RowValue sGateW = toAcc(3);
          const RowValue sUpW = toAcc(4);
          const RowValue sDownW = toAcc(5);
          const RowValue gateOut = emit("matmul", {in2d, sGateW}, {d0, d0, d0}, {alphaOne});
          const RowValue upOut = emit("matmul", {in2d, sUpW}, {d0, d0, d0}, {alphaOne});
          const RowValue denom = emit("add_scalar", {emit("exp", {emit("neg", {gateOut})})}, {}, {alphaOne});
          const RowValue silu = emit("divide", {gateOut, denom});
          const RowValue gated = emit("multiply", {silu, upOut});
          const RowValue sharedOut = emit("matmul", {gated, sDownW}, {d0, d0, d0}, {alphaOne});
          out2d = emit("add", {out2d, sharedOut});
        }
        const RowValue out3d = emit("reshape", {out2d}, {lit(B), lit(S), lit(H)});
        storeFloatOut(out3d, 0);
        if (s.outputs.size() > 1) {
          storeFloatOut(emit("reshape", {probs2d}, {lit(B), lit(S), lit(E)}), 1);
        }
        if (s.outputs.size() > 2) {
          const RowValue idx3d = emit("reshape", {topKIdx}, {lit(B), lit(S), lit(topK)});
          if (s.outputs[2].type == DataType::INT64) {
            nodes.push_back(RowGraphNode{"identity", {idx3d}, RowValue::output(2), {}, {}, {}});
          } else {
            nodes.push_back(RowGraphNode{"cast", {idx3d}, RowValue::output(2),
                                         {lit(static_cast<LongType>(s.outputs[2].type))}, {}, {}});
          }
        }
        if (s.outputs.size() > 3) {
          storeFloatOut(emit("reshape", {logits2d}, {lit(B), lit(S), lit(E)}), 3);
        }
        describeRowGraph(d, row, graph);
        return true;
      }
    }
  }

  // linear_attention_decode (generic/nn/linear_attention_decode.cpp):
  //   state_new = exp(-decay[h]) * state + v (x) k  (mutates input 4 in place via kv_scatter_dynamic mode 2)
  //   output    = q @ state_new
  if (row->name == "linear_attention_decode" && s.inputs.size() == 5 && s.outputs.size() == 1 &&
      s.inputs[0].shape.size() == 4 && s.inputs[1].shape.size() == 4 && s.inputs[2].shape.size() == 4 &&
      s.inputs[3].shape.size() == 1 && s.inputs[4].shape.size() == 4 && s.outputs[0].shape.size() == 4 &&
      DataTypeUtils::isR(s.inputs[0].type) && DataTypeUtils::isR(s.inputs[1].type) &&
      DataTypeUtils::isR(s.inputs[2].type) && DataTypeUtils::isR(s.inputs[3].type) &&
      DataTypeUtils::isR(s.inputs[4].type) && DataTypeUtils::isR(s.outputs[0].type)) {
    const auto& qSh = s.inputs[0].shape;
    const auto& kSh = s.inputs[1].shape;
    const auto& vSh = s.inputs[2].shape;
    const auto& dSh = s.inputs[3].shape;
    const auto& stSh = s.inputs[4].shape;
    const auto& oSh = s.outputs[0].shape;
    const LongType B = qSh[0], H = qSh[2], Dk = qSh[3], Dv = vSh[3];
    if (B > 0 && qSh[1] == 1 && H > 0 && Dk > 0 && Dv > 0 &&
        kSh == std::vector<LongType>{B, 1, H, Dk} &&
        vSh == std::vector<LongType>{B, 1, H, Dv} &&
        dSh == std::vector<LongType>{H} &&
        stSh == std::vector<LongType>{B, H, Dv, Dk} &&
        oSh == std::vector<LongType>{B, 1, H, Dv}) {
      const DataType qType = s.inputs[0].type;
      const DataType stType = s.inputs[4].type;
      const DataType dType = s.inputs[3].type;
      const DataType outType = s.outputs[0].type;
      const DataType accType =
          (qType == DataType::DOUBLE || stType == DataType::DOUBLE || dType == DataType::DOUBLE)
              ? DataType::DOUBLE : DataType::FLOAT32;
      RowGraph graph;
      graph.opLabel = "linear_attention_decode";
      graph.realInputs = 5;
      graph.realOutputs = 1;
      graph.rank = -1;
      graph.anyRankInputs = {1, 2, 3, 4};
      auto& nodes = graph.nodes;
      auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                      std::vector<ArgBinding> tArgs = {}) {
        const int id = static_cast<int>(nodes.size());
        nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                     std::move(tArgs), {}});
        return RowValue::node(id);
      };
      auto lit = [](LongType v) { return ArgBinding::literal(v); };
      const ArgBinding d0 = lit(0);
      const ArgBinding d1 = lit(1);
      const ArgBinding asQ = lit(static_cast<LongType>(qType));
      const ArgBinding asAcc = lit(static_cast<LongType>(accType));
      const ArgBinding asSt = lit(static_cast<LongType>(stType));
      const ArgBinding asOut = lit(static_cast<LongType>(outType));
      const ArgBinding asI64 = lit(static_cast<LongType>(DataType::INT64));
      auto qkvToAcc = [&](int idx) -> RowValue {
        RowValue v = RowValue::input(idx);
        if (s.inputs[static_cast<size_t>(idx)].type != qType) v = emit("cast", {v}, {asQ});
        if (accType != qType) v = emit("cast", {v}, {asAcc});
        return v;
      };
      const RowValue qAcc = qkvToAcc(0);
      const RowValue kAcc = qkvToAcc(1);
      const RowValue vAcc = qkvToAcc(2);
      const RowValue dAcc = (dType == accType) ? RowValue::input(3) : emit("cast", {RowValue::input(3)}, {asAcc});
      const RowValue stAcc = (stType == accType) ? RowValue::input(4) : emit("cast", {RowValue::input(4)}, {asAcc});
      const RowValue decayScale = emit("reshape", {emit("exp", {emit("neg", {dAcc})})}, {d1, lit(H), d1, d1});
      const RowValue k4 = emit("reshape", {kAcc}, {lit(B), lit(H), d1, lit(Dk)});
      const RowValue v4 = emit("reshape", {vAcc}, {lit(B), lit(H), lit(Dv), d1});
      const RowValue q4 = emit("reshape", {qAcc}, {lit(B), lit(H), lit(Dk), d1});
      const RowValue stNewAcc = emit("add", {emit("multiply", {decayScale, stAcc}), emit("multiply", {v4, k4})});
      const RowValue stNewStored = (stType == accType) ? stNewAcc : emit("cast", {stNewAcc}, {asSt});
      const RowValue zeroPos1d = emit("cast", {emit("zeros_as", {large_indexed::emitSlice1d(nodes, dAcc, 0, 1)})}, {asI64});
      const RowValue scatterStatus =
          emit("kv_scatter_dynamic", {RowValue::input(4), stNewStored, zeroPos1d}, {lit(2)});
      const RowValue outAcc4 =
          emit("matmul", {stNewAcc, q4}, {d0, d0, d0}, {ArgBinding::literal(1.0)});
      RowValue outReshaped = emit("reshape", {outAcc4}, {lit(B), d1, lit(H), lit(Dv)});
      // Keep kv_scatter_dynamic live on the data-flow graph without altering finite/zero values.
      const RowValue st0 = large_indexed::emitSlice1d(nodes, scatterStatus, 0, 1);
      const RowValue stFlag = emit("reshape", {emit("not_equals", {st0, st0})}, {d1, d1, d1, d1});
      outReshaped = emit("Where", {stFlag, emit("zeros_as", {outReshaped}), outReshaped});
      RowValue outQ = (accType == qType) ? outReshaped : emit("cast", {outReshaped}, {asQ});
      if (outType == qType) {
        nodes.push_back(RowGraphNode{"identity", {outQ}, RowValue::output(0), {}, {}, {}});
      } else {
        nodes.push_back(RowGraphNode{"cast", {outQ}, RowValue::output(0), {asOut}, {}, {}});
      }
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // lightning_attention (generic/nn/lightning_attention_ops.cpp):
  //   q,k,v,out [B, L, H, D], decay [H], state [B, H, D, D] updated in place via kv_scatter_dynamic mode 2.
  if (row->name == "lightning_attention" && s.inputs.size() == 5 && s.outputs.size() == 1 &&
      s.inputs[0].shape.size() == 4 && s.inputs[1].shape.size() == 4 && s.inputs[2].shape.size() == 4 &&
      s.inputs[3].shape.size() == 1 && s.inputs[4].shape.size() == 4 && s.outputs[0].shape.size() == 4 &&
      DataTypeUtils::isR(s.inputs[0].type) && DataTypeUtils::isR(s.inputs[1].type) &&
      DataTypeUtils::isR(s.inputs[2].type) && DataTypeUtils::isR(s.inputs[3].type) &&
      DataTypeUtils::isR(s.inputs[4].type) && DataTypeUtils::isR(s.outputs[0].type)) {
    const auto& qSh = s.inputs[0].shape;
    const LongType B = qSh[0], L = qSh[1], H = qSh[2], D = qSh[3];
    const bool isCausal = s.iArgs.empty() || s.iArgs[0] != 0;
    if (B > 0 && L > 0 && H > 0 && D > 0 && isCausal &&
        s.inputs[1].shape == qSh && s.inputs[2].shape == qSh &&
        s.inputs[3].shape == std::vector<LongType>{H} &&
        s.inputs[4].shape == std::vector<LongType>{B, H, D, D} &&
        s.outputs[0].shape == qSh) {
      const DataType stType = s.inputs[4].type;
      const DataType outType = s.outputs[0].type;
      const bool anyDouble = s.inputs[0].type == DataType::DOUBLE || s.inputs[1].type == DataType::DOUBLE ||
                             s.inputs[2].type == DataType::DOUBLE || s.inputs[3].type == DataType::DOUBLE ||
                             stType == DataType::DOUBLE || outType == DataType::DOUBLE;
      const DataType accType = anyDouble ? DataType::DOUBLE : DataType::FLOAT32;
      RowGraph graph;
      graph.opLabel = "lightning_attention";
      graph.realInputs = 5;
      graph.realOutputs = 1;
      graph.rank = -1;
      graph.anyRankInputs = {1, 2, 3, 4};
      auto& nodes = graph.nodes;
      auto emitTo = [](std::vector<RowGraphNode>& ns, std::string name, std::vector<RowValue> ops,
                       std::vector<ArgBinding> iArgs = {}, std::vector<ArgBinding> tArgs = {},
                       std::vector<ArgBinding> bArgs = {}) {
        const int id = static_cast<int>(ns.size());
        ns.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                  std::move(tArgs), std::move(bArgs)});
        return RowValue::node(id);
      };
      auto lit = [](LongType v) { return ArgBinding::literal(v); };
      const ArgBinding d0 = lit(0);
      const ArgBinding d1 = lit(1);
      const ArgBinding d2 = lit(2);
      const ArgBinding d3 = lit(3);
      const ArgBinding asAcc = lit(static_cast<LongType>(accType));
      const ArgBinding asSt = lit(static_cast<LongType>(stType));
      const ArgBinding asOut = lit(static_cast<LongType>(outType));
      const ArgBinding asI64 = lit(static_cast<LongType>(DataType::INT64));
      const ArgBinding bFalse = ArgBinding::literalBoolArg(false);
      auto toAcc = [&](int idx) -> RowValue {
        return (s.inputs[static_cast<size_t>(idx)].type == accType)
                   ? RowValue::input(idx)
                   : emitTo(nodes, "cast", {RowValue::input(idx)}, {asAcc});
      };
      const RowValue qAcc = toAcc(0);
      const RowValue kAcc = toAcc(1);
      const RowValue vAcc = toAcc(2);
      const RowValue dAcc = toAcc(3);
      const RowValue stAcc = toAcc(4);
      const RowValue qBHLD = emitTo(nodes, "permute", {qAcc}, {d0, d2, d1, d3});
      const RowValue kBHLD = emitTo(nodes, "permute", {kAcc}, {d0, d2, d1, d3});
      const RowValue vBHLD = emitTo(nodes, "permute", {vAcc}, {d0, d2, d1, d3});
      const RowValue decayScale =
          emitTo(nodes, "reshape", {emitTo(nodes, "exp", {emitTo(nodes, "neg", {dAcc})})}, {d1, lit(H), d1, d1});
      const RowValue outInit = emitTo(nodes, "zeros_as", {qAcc});
      const RowValue z1I = emitTo(nodes, "cast",
                                  {emitTo(nodes, "zeros_as", {large_indexed::emitSlice1d(nodes, dAcc, 0, 1)})},
                                  {asI64});
      const RowValue one1I = emitTo(nodes, "add_scalar", {z1I}, {}, {ArgBinding::literal(1.0)});
      const RowValue onesL = emitTo(nodes, "tile", {one1I}, {lit(L)});
      const RowValue tRange = emitTo(nodes, "reshape",
                                     {emitTo(nodes, "subtract", {emitTo(nodes, "cumsum", {onesL}, {d0, d0}), onesL})},
                                     {d1, lit(L), d1, d1});

      const LongType sRows = B * H * D;
      const LongType oRows = B * L * H;
      const RowValue packInit = emitTo(nodes, "concat",
                                       {emitTo(nodes, "reshape", {stAcc}, {lit(sRows), lit(D)}),
                                        emitTo(nodes, "reshape", {outInit}, {lit(oRows), lit(D)})},
                                       {d0});

      RowGraph stepBody;
      stepBody.opLabel = "lightning_attn_step";
      stepBody.realInputs = 7;
      stepBody.realOutputs = 1;
      stepBody.rank = -1;
      for (int i = 1; i < 7; ++i) stepBody.anyRankInputs.push_back(i);
      auto& bn = stepBody.nodes;
      // Inputs: 0:pack [sRows+oRows, D], 1:qBHLD, 2:kBHLD, 3:vBHLD, 4:decayScale, 5:tRange, 6:t [1]
      const RowValue bPack = RowValue::input(0);
      const RowValue bS = emitTo(bn, "reshape", {emitTo(bn, "slice", {bPack}, {d0, d0, lit(sRows), lit(D)})},
                                 {lit(B), lit(H), lit(D), lit(D)});
      const RowValue bOut = emitTo(bn, "reshape", {emitTo(bn, "slice", {bPack}, {lit(sRows), d0, lit(oRows), lit(D)})},
                                   {lit(B), lit(L), lit(H), lit(D)});
      const RowValue bT = RowValue::input(6);
      const RowValue qt = emitTo(bn, "gather", {RowValue::input(1), bT}, {d2}, {}, {bFalse});
      const RowValue kt = emitTo(bn, "gather", {RowValue::input(2), bT}, {d2}, {}, {bFalse});
      const RowValue vt = emitTo(bn, "gather", {RowValue::input(3), bT}, {d2}, {}, {bFalse});
      const RowValue ktCol = emitTo(bn, "reshape", {kt}, {lit(B), lit(H), lit(D), d1});
      const RowValue sNew =
          emitTo(bn, "add", {emitTo(bn, "multiply", {RowValue::input(4), bS}), emitTo(bn, "multiply", {ktCol, vt})});
      const RowValue ot = emitTo(bn, "matmul", {qt, sNew}, {d0, d0, d0}, {ArgBinding::literal(1.0)});
      const RowValue otBLHD = emitTo(bn, "reshape", {ot}, {lit(B), d1, lit(H), lit(D)});
      const RowValue isStep = emitTo(bn, "equals", {RowValue::input(5), emitTo(bn, "reshape", {bT}, {d1, d1, d1, d1})});
      const RowValue outNext = emitTo(bn, "Where", {isStep, otBLHD, bOut});
      bn.push_back(RowGraphNode{"concat",
                                {emitTo(bn, "reshape", {sNew}, {lit(sRows), lit(D)}),
                                 emitTo(bn, "reshape", {outNext}, {lit(oRows), lit(D)})},
                                RowValue::output(0),
                                {d0},
                                {},
                                {}});

      const int loopId = static_cast<int>(nodes.size());
      nodes.push_back(RowGraphNode{"",
                                   {packInit, qBHLD, kBHLD, vBHLD, decayScale, tRange},
                                   RowValue::node(loopId),
                                   {lit(L)},
                                   {},
                                   {},
                                   RowGraphNode::Kind::LOOP,
                                   {std::move(stepBody)},
                                   /*carriedInputs=*/1,
                                   /*carriedOutputs=*/1,
                                   /*ordinalInput=*/6});

      const RowValue finalPack = RowValue::node(loopId);
      const RowValue finalS = emitTo(nodes, "reshape", {emitTo(nodes, "slice", {finalPack}, {d0, d0, lit(sRows), lit(D)})},
                                     {lit(B), lit(H), lit(D), lit(D)});
      RowValue finalOut = emitTo(nodes, "reshape", {emitTo(nodes, "slice", {finalPack}, {lit(sRows), d0, lit(oRows), lit(D)})},
                                 {lit(B), lit(L), lit(H), lit(D)});
      const RowValue finalSStored = (stType == accType) ? finalS : emitTo(nodes, "cast", {finalS}, {asSt});
      const RowValue scatterStatus =
          emitTo(nodes, "kv_scatter_dynamic", {RowValue::input(4), finalSStored, z1I}, {d2});
      const RowValue st0 = large_indexed::emitSlice1d(nodes, scatterStatus, 0, 1);
      const RowValue stFlag = emitTo(nodes, "reshape", {emitTo(nodes, "not_equals", {st0, st0})}, {d1, d1, d1, d1});
      finalOut = emitTo(nodes, "Where", {stFlag, emitTo(nodes, "zeros_as", {finalOut}), finalOut});
      if (outType == accType) {
        nodes.push_back(RowGraphNode{"identity", {finalOut}, RowValue::output(0), {}, {}, {}});
      } else {
        nodes.push_back(RowGraphNode{"cast", {finalOut}, RowValue::output(0), {asOut}, {}, {}});
      }
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  // image_resize with Lanczos3 / Lanczos5 / Gaussian span filters: separable 2D RowGraph (Y pass then X pass)
  // reproducing computeSpans + LanczosKernelFunc / GaussianKernelFunc in ResizeWorkType<Z> with O(1) MLIR size.
  if (row->name == "image_resize" && !s.inputs.empty() && s.outputs.size() == 1) {
    const WindowInvocation w = describeWindowInvocation(s);
    const bool lanczosOrGaussianRejection =
        w.rejection.empty() || w.rejection.find("Lanczos/Gaussian") != std::string::npos;
    if (!w.pooling && lanczosOrGaussianRejection && w.resize.span() &&
        (w.resize.spanKernel == ResizeSpanKernel::LANCZOS3 ||
         w.resize.spanKernel == ResizeSpanKernel::LANCZOS5 ||
         w.resize.spanKernel == ResizeSpanKernel::GAUSSIAN) &&
        w.resize.inputShape.size() == 4 && w.resize.outputShape.size() == 4 &&
        w.resize.inputShape[0] == w.resize.outputShape[0] &&
        w.resize.inputShape[3] == w.resize.outputShape[3] &&
        w.resize.inputShape[1] >= 1 && w.resize.inputShape[2] >= 1 &&
        w.resize.outputShape[1] >= 1 && w.resize.outputShape[2] >= 1 &&
        ops::helpers::imageResizeTypesValid(w.resize.inputType, w.resize.outputType, false)) {
      const ResizeProgram& p = w.resize;
      const LongType B = p.inputShape[0];
      const LongType Hin = p.inputShape[1], Win = p.inputShape[2], C = p.inputShape[3];
      const LongType Hout = p.outputShape[1], Wout = p.outputShape[2];
      const DataType compT = p.computeType();
      const DataType outT = p.outputType;
      const bool isDouble = (compT == DataType::DOUBLE);
      const SpanAxisConstants kY = spanAxisConstants(p, 1);
      const SpanAxisConstants kX = spanAxisConstants(p, 2);
      if (kY.spanSize >= 1 && kX.spanSize >= 1) {
        RowGraph graph;
        graph.opLabel = "image_resize_span_separable";
        graph.realInputs = static_cast<int>(s.inputs.size());
        graph.realOutputs = 1;
        graph.rank = -1;
        for (int i = 1; i < graph.realInputs; ++i) graph.anyRankInputs.push_back(i);
        auto& nodes = graph.nodes;
        auto emit = [&](std::string name, std::vector<RowValue> ops, std::vector<ArgBinding> iArgs = {},
                        std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
          const int id = static_cast<int>(nodes.size());
          nodes.push_back(RowGraphNode{std::move(name), std::move(ops), RowValue::node(id), std::move(iArgs),
                                       std::move(tArgs), std::move(bArgs)});
          return RowValue::node(id);
        };
        auto lit = [](LongType v) { return ArgBinding::literal(v); };
        auto litD = [&](double v) {
          return ArgBinding::literal(isDouble ? v : static_cast<double>(static_cast<float>(v)));
        };
        const ArgBinding d0 = lit(0);
        const ArgBinding d1 = lit(1);
        const ArgBinding d2 = lit(2);
        const ArgBinding d3 = lit(3);
        const ArgBinding asComp = lit(static_cast<LongType>(compT));
        const ArgBinding asOut = lit(static_cast<LongType>(outT));
        const ArgBinding asI64 = lit(static_cast<LongType>(DataType::INT64));
        const ArgBinding bTrue = ArgBinding::literalBoolArg(true);
        const ArgBinding bFalse = ArgBinding::literalBoolArg(false);

        RowValue inComp =
            (p.inputType == compT) ? RowValue::input(0) : emit("cast", {RowValue::input(0)}, {asComp});
        if (s.inputs[0].shape.size() == 3) {
          inComp = emit("reshape", {inComp}, {lit(B), lit(Hin), lit(Win), lit(C)});
        }
        const RowValue elem0 =
            large_indexed::emitSlice1d(nodes, emit("reshape", {inComp}, {lit(B * Hin * Win * C)}), 0, 1);
        const RowValue z1C = emit("zeros_as", {elem0});
        const RowValue one1C = emit("add_scalar", {z1C}, {}, {litD(1.0)});
        const RowValue half1C = emit("add_scalar", {z1C}, {}, {litD(0.5)});
        const RowValue z1I = emit("cast", {z1C}, {asI64});
        const RowValue one1I = emit("add_scalar", {z1I}, {}, {ArgBinding::literal(1.0)});

        auto constC = [&](double v) { return emit("add_scalar", {z1C}, {}, {litD(v)}); };

        auto buildSpanAxis = [&](LongType inSize, LongType outSize, const SpanAxisConstants& k)
            -> std::pair<RowValue, RowValue> {
          const LongType spanSz = static_cast<LongType>(k.spanSize);
          const RowValue onesOutC = emit("tile", {one1C}, {lit(outSize)});
          const RowValue outCoordC =
              emit("reshape", {emit("subtract", {emit("cumsum", {onesOutC}, {d0, d0}), onesOutC})}, {lit(outSize), d1});
          const RowValue onesTapI = emit("tile", {one1I}, {lit(spanSz)});
          const RowValue tapI =
              emit("reshape", {emit("subtract", {emit("cumsum", {onesTapI}, {d0, d0}), onesTapI})}, {d1, lit(spanSz)});

          const RowValue column = emit("add", {outCoordC, half1C});
          const RowValue sample =
              emit("add_scalar", {emit("multiply", {column, constC(k.invScale)})}, {}, {litD(k.invTranslate)});
          const RowValue inSizeC = constC(static_cast<double>(inSize));
          const RowValue outside =
              emit("boolean_or", {emit("less", {sample, z1C}), emit("greater", {sample, inSizeC})});
          const RowValue radPlusHalf = constC(k.radiusScaled);
          const RowValue startRaw =
              emit("cast", {emit("ceil", {emit("subtract", {emit("subtract", {sample, radPlusHalf}), half1C})})},
                   {asI64});
          const RowValue endRaw =
              emit("cast", {emit("Floor", {emit("subtract", {emit("add", {sample, radPlusHalf}), half1C})})}, {asI64});
          const RowValue lastI = emit("add_scalar", {z1I}, {}, {ArgBinding::literal(static_cast<double>(inSize - 1))});
          const RowValue inSizeI = emit("add_scalar", {z1I}, {}, {ArgBinding::literal(static_cast<double>(inSize))});
          const RowValue spanSzI = emit("add_scalar", {z1I}, {}, {ArgBinding::literal(static_cast<double>(spanSz))});
          const RowValue start = emit("maximum", {z1I, emit("minimum", {lastI, startRaw})});
          const RowValue end = emit("add", {emit("maximum", {z1I, emit("minimum", {lastI, endRaw})}), one1I});
          const RowValue count = emit("subtract", {end, start});
          const RowValue live = emit("less", {tapI, count});

          const RowValue srcCoordC = emit("cast", {emit("add", {start, tapI})}, {asComp});
          const RowValue kernelPos = emit("subtract", {emit("add", {srcCoordC, half1C}), sample});
          const RowValue sVal = emit("multiply", {kernelPos, constC(k.invKernelScale)});
          const RowValue a = emit("abs", {sVal});
          const RowValue zGrid = emit("zeros_as", {a});
          RowValue raw = zGrid;
          if (p.spanKernel == ResizeSpanKernel::GAUSSIAN) {
            const double rVal = 1.5;
            const double sigma = isDouble ? (1.5 / 3.0) : static_cast<double>(1.5f / 3.0f);
            const double twoSigmaSq =
                isDouble ? (2.0 * sigma * sigma)
                         : static_cast<double>(2.0f * static_cast<float>(sigma) * static_cast<float>(sigma));
            const RowValue rC = constC(rVal);
            const RowValue negSq = emit("neg", {emit("multiply", {a, a})});
            const RowValue expVal = emit("exp", {emit("divide", {negSq, constC(twoSigmaSq)})});
            raw = emit("Where", {emit("greater_equal", {a, rC}), zGrid, expVal});
          } else {
            const double rVal = (p.spanKernel == ResizeSpanKernel::LANCZOS3) ? 3.0 : 5.0;
            const double piVal = 3.141592653589793;
            const RowValue rC = constC(rVal);
            const RowValue epsC = constC(1.0e-3);
            const RowValue piA = emit("multiply", {a, constC(piVal)});
            const RowValue piAOverR = emit("divide", {piA, rC});
            const RowValue num = emit("multiply",
                                      {emit("multiply", {emit("sin", {piA}), rC}), emit("sin", {piAOverR})});
            const RowValue denom = emit("multiply", {emit("multiply", {a, constC(piVal * piVal)}), a});
            const RowValue nearZero = emit("less_equal", {a, epsC});
            const RowValue safeDenom = emit("Where", {nearZero, one1C, denom});
            const RowValue val = emit("divide", {num, safeDenom});
            raw = emit("Where", {emit("greater", {a, rC}), zGrid, emit("Where", {nearZero, one1C, val})});
          }

          const RowValue rawLive = emit("Where", {live, raw, zGrid});
          const RowValue total = emit("reduce_sum", {rawLive}, {d1}, {}, {bTrue});
          const RowValue threshC = emit("add_scalar", {z1C}, {}, {litD(k.normThreshold)});
          const RowValue normalizes = emit("greater_equal", {emit("abs", {total}), threshC});
          const RowValue safeTotal = emit("Where", {normalizes, total, one1C});
          const RowValue invTotal = emit("divide", {one1C, safeTotal});
          const RowValue weighted =
              emit("Where", {emit("boolean_and", {live, normalizes}), emit("multiply", {raw, invTotal}), zGrid});
          RowValue wAxis = emit("Where", {outside, zGrid, weighted});
          const RowValue effStart = emit("Where", {outside, z1I, start});
          const RowValue realSpan =
              emit("subtract", {emit("minimum", {emit("add", {effStart, spanSzI}), inSizeI}), effStart});
          wAxis = emit("Where", {emit("less", {tapI, realSpan}), wAxis, zGrid});
          const RowValue idxAxis = emit("minimum", {lastI, emit("add", {effStart, tapI})});
          return {idxAxis, wAxis};
        };

        const auto ySpan = buildSpanAxis(Hin, Hout, kY);
        const auto xSpan = buildSpanAxis(Win, Wout, kX);
        const LongType spanY = static_cast<LongType>(kY.spanSize);
        const LongType spanX = static_cast<LongType>(kX.spanSize);

        // Y pass: [B, Hin, Win, C] -> [B, Hout, Win, C]
        const RowValue idxYFlat = emit("reshape", {ySpan.first}, {lit(Hout * spanY)});
        const RowValue gY = emit("gather", {inComp, idxYFlat}, {d1}, {}, {bFalse});
        const RowValue gY5 = emit("reshape", {gY}, {lit(B), lit(Hout), lit(spanY), lit(Win), lit(C)});
        const RowValue wY5 = emit("reshape", {ySpan.second}, {d1, lit(Hout), lit(spanY), d1, d1});
        const RowValue yPass = emit("reduce_sum", {emit("multiply", {gY5, wY5})}, {d2}, {}, {bFalse});

        // X pass: [B, Hout, Win, C] -> [B, Hout, Wout, C]
        const RowValue idxXFlat = emit("reshape", {xSpan.first}, {lit(Wout * spanX)});
        const RowValue gX = emit("gather", {yPass, idxXFlat}, {d2}, {}, {bFalse});
        const RowValue gX5 = emit("reshape", {gX}, {lit(B), lit(Hout), lit(Wout), lit(spanX), lit(C)});
        const RowValue wX5 = emit("reshape", {xSpan.second}, {d1, d1, lit(Wout), lit(spanX), d1});
        RowValue xPass = emit("reduce_sum", {emit("multiply", {gX5, wX5})}, {d3}, {}, {bFalse});
        if (s.outputs[0].shape.size() == 3) {
          xPass = emit("reshape", {xPass}, {lit(Hout), lit(Wout), lit(C)});
        }

        if (outT == compT) {
          nodes.push_back(RowGraphNode{"identity", {xPass}, RowValue::output(0), {}, {}, {}});
        } else {
          nodes.push_back(RowGraphNode{"cast", {xPass}, RowValue::output(0), {asOut}, {}, {}});
        }
        describeRowGraph(d, row, graph);
        return true;
      }
    }
  }

  // reverse_sequence for arbitrary rank >= 2 and arbitrary (batchDim, seqDim) beyond the four
  // static rank-2/3 (0,1)/(1,0) variants: permute (batchDim, seqDim) to axes (0, 1), fold
  // trailing dimensions into rank 3 [B, T, inner], invoke the rank-3 (seqDim=1, batchDim=0)
  // RowGraph, then unreshape and inverse-permute back.
  if (row->name == "reverse_sequence" && s.inputs.size() == 2 && s.outputs.size() == 1 &&
      !DataTypeUtils::isS(s.inputs[0].type) && s.inputs[0].type == s.outputs[0].type &&
      s.inputs[0].shape.size() >= 2 && s.outputs[0].shape == s.inputs[0].shape &&
      s.inputs[1].shape.size() == 1) {
    const auto& xShape = s.inputs[0].shape;
    const int rank = static_cast<int>(xShape.size());
    LongType seqDim = !s.iArgs.empty() ? s.iArgs[0] : 1;
    LongType batchDim = s.iArgs.size() > 1 ? s.iArgs[1] : 0;
    if (seqDim < 0) seqDim += rank;
    if (batchDim < 0) batchDim += rank;
    const bool handledStatically =
        (rank == 2 || rank == 3) && ((batchDim == 0 && seqDim == 1) || (batchDim == 1 && seqDim == 0));
    bool nonEmpty = true;
    for (LongType dim : xShape) nonEmpty = nonEmpty && dim > 0;
    if (!handledStatically && nonEmpty && seqDim >= 0 && seqDim < rank && batchDim >= 0 && batchDim < rank &&
        seqDim != batchDim && s.inputs[1].shape[0] == xShape[static_cast<size_t>(batchDim)]) {
      const auto lit = [](LongType v) { return ArgBinding{ArgBinding::Kind::LITERAL, v, 0.0, false}; };
      std::vector<int> perm;
      perm.reserve(static_cast<size_t>(rank));
      perm.push_back(static_cast<int>(batchDim));
      perm.push_back(static_cast<int>(seqDim));
      for (int ax = 0; ax < rank; ++ax) {
        if (ax != static_cast<int>(batchDim) && ax != static_cast<int>(seqDim)) perm.push_back(ax);
      }
      std::vector<int> invPerm(static_cast<size_t>(rank), 0);
      bool isIdentity = true;
      for (int k = 0; k < rank; ++k) {
        invPerm[static_cast<size_t>(perm[static_cast<size_t>(k)])] = k;
        if (perm[static_cast<size_t>(k)] != k) isIdentity = false;
      }
      std::vector<LongType> permShape(static_cast<size_t>(rank), 1);
      for (int k = 0; k < rank; ++k) permShape[static_cast<size_t>(k)] = xShape[static_cast<size_t>(perm[static_cast<size_t>(k)])];
      const LongType B = permShape[0];
      const LongType T = permShape[1];
      LongType inner = 1;
      for (int k = 2; k < rank; ++k) inner *= permShape[static_cast<size_t>(k)];

      RowGraph graph;
      graph.opLabel = "reverse_sequence";
      graph.realInputs = 2;
      graph.realOutputs = 1;
      graph.rank = -1;
      graph.anyRankInputs = {1};
      auto& nodes = graph.nodes;
      auto emit = [&](const char* opName, std::vector<RowValue> ins, std::vector<ArgBinding> iArgs = {},
                      std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) -> RowValue {
        const int id = static_cast<int>(nodes.size());
        nodes.push_back(
            RowGraphNode{opName, std::move(ins), RowValue::node(id), std::move(iArgs), std::move(tArgs), std::move(bArgs)});
        return RowValue::node(id);
      };
      const ArgBinding d0 = ArgBinding::literal(static_cast<LongType>(0));
      const ArgBinding d1 = ArgBinding::literal(static_cast<LongType>(1));
      const ArgBinding negOne = ArgBinding::literal(static_cast<LongType>(-1));
      const ArgBinding keepFalse = ArgBinding::literalBoolArg(false);
      const ArgBinding int64Type = ArgBinding::literal(static_cast<LongType>(DataType::INT64));
      const ArgBinding bLit = lit(B);
      const ArgBinding tLit = lit(T);

      RowValue cur = RowValue::input(0);
      if (!isIdentity) {
        std::vector<ArgBinding> pArgs;
        pArgs.reserve(static_cast<size_t>(rank));
        for (int p : perm) pArgs.push_back(lit(p));
        cur = emit("permute", {cur}, std::move(pArgs));
      }
      const RowValue x3d = emit("reshape", {cur}, {lit(-99), bLit, tLit, lit(inner)});
      const RowValue bAt = emit("size_at", {x3d}, {d0});
      const RowValue sAt = emit("size_at", {x3d}, {d1});
      const RowValue zero = emit("subtract", {sAt, sAt});
      const RowValue one = emit("divide", {sAt, sAt});
      const RowValue len64 = emit("cast", {RowValue::input(1)}, {int64Type});
      const RowValue lenTile = emit("tile", {emit("reshape", {len64}, {bLit, d1})}, {d1, tLit});
      const RowValue bRange = emit("range", {zero, bAt, one});
      const RowValue bTile = emit("tile", {emit("reshape", {bRange}, {bLit, d1})}, {d1, tLit});
      const RowValue sRange = emit("range", {zero, sAt, one});
      const RowValue sTile = emit("tile", {emit("reshape", {sRange}, {d1, tLit})}, {bLit, d1});
      const RowValue inRev = emit("less", {sTile, lenTile});
      const RowValue oneTile = emit("tile", {emit("reshape", {one}, {d1, d1})}, {bLit, tLit});
      const RowValue revT = emit("subtract", {emit("subtract", {lenTile, oneTile}), sTile});
      const RowValue srcT = emit("Where", {inRev, revT, sTile});
      const RowValue sAtTile = emit("tile", {emit("reshape", {sAt}, {d1, d1})}, {bLit, tLit});
      const RowValue flatMat = emit("add", {emit("multiply", {bTile, sAtTile}), srcT});
      const RowValue flatIdx = emit("reshape", {flatMat}, {negOne});
      const RowValue xFlat = emit("reshape", {x3d}, {negOne, lit(inner)});
      const RowValue gathered = emit("gather", {xFlat, flatIdx}, {d0}, {}, {keepFalse});

      std::vector<ArgBinding> rArgs;
      rArgs.reserve(static_cast<size_t>(rank) + 1);
      rArgs.push_back(lit(-99));
      for (LongType dim : permShape) rArgs.push_back(lit(dim));
      if (isIdentity) {
        nodes.push_back(RowGraphNode{"reshape", {gathered}, RowValue::output(0), std::move(rArgs), {}, {}});
      } else {
        const RowValue unflat = emit("reshape", {gathered}, std::move(rArgs));
        std::vector<ArgBinding> ipArgs;
        ipArgs.reserve(static_cast<size_t>(rank));
        for (int p : invPerm) ipArgs.push_back(lit(p));
        nodes.push_back(RowGraphNode{"permute", {unflat}, RowValue::output(0), std::move(ipArgs), {}, {}});
      }
      describeRowGraph(d, row, graph);
      return true;
    }
  }

  return false;
}

void selectProgram(RowDispatch& d) {
  const KernelSpec* row = d.row;
  const SlotDescriptor& s = d.slot;

  if (hasCompactionProgram(s)) return describeCompaction(d);
  if (describeConvertedRowCall(d, row)) return;
  if (describeMixedTypePredicateCall(d, row)) return;
  if (describeMixedTypeLegacyScalarCall(d, row)) return;
  if (describeMixedTypeBroadcastAssign(d, row)) return;
  if (describeSpecializedRowCall(d, row)) return;
  // A selector the row declares names its program whatever the row's category is. The selectors and
  // their precedence are declared once (rowProgramSelectors, RowProgramSelector.h): the first one the
  // row declares describes the slot, and the category switch below is reached only by a row that
  // declares none.
  for (const RowProgramSelectorEntry& entry : rowProgramSelectors()) {
    if (!entry.declares(*row)) continue;
    // The one selector that also depends on the slot: stochasticBiasSum names the program only of a
    // slot with no expression-map row; a slot that has one is described by what follows this
    // selector, exactly as if the row had not declared it.
    if (entry.selector == RowProgramSelector::STOCHASTIC_BIAS_SUM && mapRowOf(s) != nullptr) continue;
    return describeSelectedProgram(entry.selector, d);
  }

  switch (row->category) {
    case KernelCategory::LINEAR_SOLVE:
      if (row->name != "triangular_solve") break;
      d.kind = RowProgramKind::TRIANGULAR_SOLVE;
      d.triangularSolve = describeTriangularSolveContract(s, inputTypesOf(s), outputTypeOf(s));
      if (!d.triangularSolve.reason.empty()) return decline(d, d.triangularSolve.reason);
      return bindTypes(d, outputTypeOf(s), outputTypeOf(s));
    case KernelCategory::CONVOLUTION:
      if (rowDeclaresConvolutionProgram(row)) return describeConvolutionFamily(d, row);
      break;
    case KernelCategory::ROPE: return describeRope(d, row);
    case KernelCategory::FUSED_ATTENTION:
      if (iArgVariantsDeclared(row)) return describeMap(d, row);
      return describeAttentionFamily(d, row);
    case KernelCategory::ORDER:
      d.kind = RowProgramKind::ORDER;
      d.order = describeOrderContract(s);
      if (!d.order.reason.empty()) return decline(d, d.order.reason);
      return bindTypes(d, d.order.inputType, outputTypeOf(s));
    case KernelCategory::SCAN:
      d.kind = RowProgramKind::SCAN;
      d.scan = describeScanContract(s);
      if (!d.scan.reason.empty()) return decline(d, d.scan.reason);
      return bindTypes(d, d.scan.outputType, d.scan.outputType);
    case KernelCategory::CONSTANT_GENERATION:
      if (iArgVariantsDeclared(row)) return describeMap(d, row);
      return describeConstantGeneration(d, row);
    default: break;
  }
  if (row->category == KernelCategory::DATA_MOVEMENT && row->layoutExpansion == LayoutExpansion::BROADCAST) {
    // A value tensor of more than one element numpy-broadcasts into the
    // output (fill.cpp), which is the layout family's BROADCAST program; only
    // a one-element value or an argument value is a scalar fill.
    const int value = row->layoutDataInput;
    if (value >= 0 && static_cast<size_t>(value) < d.slot.inputs.size() &&
        d.slot.inputs[static_cast<size_t>(value)].elements() != 1)
      return describeLayoutFamily(d, row);
    d.kind = RowProgramKind::SCALAR_FILL;
    d.scalarFill = describeScalarFillContract(d.slot);
    if (!d.scalarFill.reason.empty()) return decline(d, d.scalarFill.reason);
    return bindTypes(d, d.scalarFill.outputType, d.scalarFill.outputType);
  }
  if (row->category == KernelCategory::DATA_MOVEMENT &&
      (resizeProgramKind(row) != ResizeProgramKind::NONE || row->resizeMethodIArgIndex >= 0)) {
    // resize_bilinear/resize_nearest_neighbor declare a static window program
    // (KernelSpecOpTable.cpp's withResizeExpansion); resize_images/image_resize
    // declare a per-call one instead (resizeMethodIArgIndex). Either way,
    // WindowInvocation.h's describeWindowInvocation already builds a full
    // ResizeProgram for a non-pooling row (inputShape/outputShape/
    // alignCorners/halfPixelCenters) and ResizeTemplates.h's emitResizeStage
    // already runs it on every MAP-capable lane. Only the dispatcher-level
    // route here was missing, so every such row fell through to the generic
    // "declares no primitive program" decline below.
    d.kind = RowProgramKind::WINDOW;
    if (row->name == "resize_images" && s.inputs.size() >= 2) {
      // resize_images.cpp:39-54: when size is passed as input 1, method comes from
      // scalar integer input 2 (if width > 2) or iArgs[0] (if numI == 1), not iArgs[2].
      bool adjustedOk = s.inputs.size() == 2;
      LongType method = 0;
      if (s.inputs.size() == 3 && DataTypeUtils::isZ(s.inputs[2].type) && s.inputs[2].shape.empty() &&
          s.inputs[2].holdsValues() && !s.inputs[2].values.empty()) {
        method = static_cast<LongType>(s.inputs[2].values[0]);
        adjustedOk = true;
      } else if (s.inputs.size() == 2 && s.iArgs.size() == 1) {
        method = s.iArgs[0];
      }
      if (adjustedOk) {
        SlotDescriptor adjusted = s;
        adjusted.iArgs = {0, 0, method};
        if (adjusted.inputs.size() > 2) adjusted.inputs.resize(2);
        d.window = describeWindowInvocation(adjusted);
      } else {
        d.window = describeWindowInvocation(s);
      }
    } else {
      d.window = describeWindowInvocation(s);
    }
    if (!d.window.rejection.empty()) return decline(d, d.window.rejection);
    return bindTypes(d, outputTypeOf(s), outputTypeOf(s));
  }
  if (row->category == KernelCategory::DATA_MOVEMENT && row->blockRearrangeExpansion != BlockRearrangeExpansion::NONE)
    return describeBlockRearrange(d, row);
  if (row->category == KernelCategory::DATA_MOVEMENT && row->colorSpaceExpansion != ColorSpaceExpansion::NONE)
    return describeColorSpace(d, row);
  if (row->category == KernelCategory::DATA_MOVEMENT && row->tadSlotMoves) {
    if (large_indexed::tadSlotMoveNeedsLargeGraph(s)) {
      RowGraph largeGraph;
      std::string reason;
      if (!large_indexed::buildLargeTadSlotMoveRowGraph(s, largeGraph, reason)) return decline(d, reason);
      return describeRowGraph(d, row, largeGraph);
    }
    const auto program = tad_slot_move::describe(s);
    if (!program.reason.empty()) return decline(d, program.reason);
    d.kind = RowProgramKind::TAD_SLOT_MOVE;
    return bindTypes(d, program.index, outputTypeOf(s));
  }
  if (row->category == KernelCategory::DATA_MOVEMENT && row->variadicPassthrough)
    return describeVariadicPassthrough(d, row);
  if (row->category == KernelCategory::DATA_MOVEMENT && row->cropAndResize) return describeCropAndResize(d, row);
  // A slice gradient places dL/dz into its window: the slice-window MAP (restateSliceWindow), never the LAYOUT
  // family's forward gather (LayoutContract.cpp's SLICE case).
  if (row->sliceWindowScatter) return describeMap(d, row);
  if (metaLayoutExpansion(row) != LayoutExpansion::NONE) return describeLayoutFamily(d, row);
  if (row->category == KernelCategory::IDENTITY || row->category == KernelCategory::CAST) {
    const int forwarded = metaForwardedInput(row);
    if (forwarded >= 0) {
      if (row->hasBody && s.outputs.size() != 1) return describeMap(d, row);
      // CAST is the same-length copy of the forwarded input. A per-element
      // body reads its inputs after numpy broadcast (isPerElementCategory),
      // so a forwarded operand of another length -- assign(x, y) with y
      // broadcast into x's shape, the legacy BROADCAST CopyPws alias -- is
      // the row's MAP program, which aligns it (or names why it cannot).
      KernelExprRead read;
      const bool sameLengthCopy =
          !row->hasBody || static_cast<size_t>(forwarded) >= s.inputs.size() ||
          kernelExprCopyRead(s.inputs[static_cast<size_t>(forwarded)].shape, s.outputs.front().shape, read).empty();
      if (sameLengthCopy) return describeCast(d, {forwarded});
      return describeMap(d, row);
    }
  }
  // A row-statistics normalization is a REDUCTION row (distillation_kl_loss, NormExpansion::DISTILLATION_KL: it
  // reduces its logits to one scalar) or a FUSED_LLM one (its gradient, DISTILLATION_KL_BP: two full-shape
  // outputs), and its program is the NORM family's: per-row statistics, then an ordered fold of those statistics
  // across the rows (the loss) or their read-back at every element (the gradient). Its declared expansion
  // names the program, so it is routed before the reduce family, which has no triple or expansion for it.
  if (normExpansionIsRowStatistics(row->normExpansion)) return describeNorm(d, row);
  if (row->category == KernelCategory::REDUCTION && !isIndexSpaceMap(row) && rowDeclaresReduceProgram(row))
    return describeReduceFamily(d, row);
  if (row->category == KernelCategory::NORMALIZATION && rowDeclaresNormProgram(row)) return describeNorm(d, row);
  // Every MATMUL row: expansion rows (GEMM, RMS_NORM_LINEAR,
  // FUSED_GEMM_SWIGLU) and the argument-convention rows (tensormmul /
  // tensordot's counted axes, xw_plus_b's bias, batched_gemm's operand
  // lists) -- describeMatmulContract decodes both and names what it cannot.
  if (row->category == KernelCategory::MATMUL) return describeMatmul(d, row);
  if (mapRowOf(s) != nullptr || kernelExprReadsByIndex(row) || isFusedElementwiseChainRow(row) ||
      (row->hasBody && row->category != KernelCategory::REDUCTION))
    return describeMap(d, row);
  if (!row->lastAxisHalves.empty()) return describeLastAxisHalves(d, row);
  decline(d, row->name + ": the row (" + kernelCategoryName(row->category) + ") declares no primitive program");
}

namespace {

// Whether `graph`, or a BOUNDED_LOOP body nested in it, reads the index space's geometry other than through the
// MAP's positional reads: an output coordinate or extent, a shifted or gathered input, an input's last-axis element,
// a reduced position. Each lane leaf addresses those against the plan's extents, so a MAP whose body holds one keeps
// its extents baked.
bool mapBodyReadsSpaceGeometry(const ExprGraph& graph) {
  const std::vector<ExprNode>& nodes = graph.nodes();
  for (size_t n = 0; n < nodes.size(); ++n) {
    switch (nodes[n].op) {
      case ExprOp::BOUNDED_LOOP:
        if (mapBodyReadsSpaceGeometry(graph.loopBody(static_cast<int32_t>(n)).body)) return true;
        break;
      case ExprOp::OUTPUT_COORD:
      case ExprOp::OUTPUT_EXTENT:
      case ExprOp::INPUT_SHIFTED:
      case ExprOp::INPUT_GATHER:
      case ExprOp::INPUT_LAST_AXIS_AT:
      case ExprOp::REDUCE_POSITION:
        return true;
      default:
        break;
    }
  }
  return false;
}

// ADR-0194 section 7 amendment (ruling 80608be6): whether `d` is a positions MAP that reads every extent it walks
// from its SHAPE_TABLE. It must be described for a device that declares the capability
// (DeviceProfile::mapExtentsFromShapeTable). Every output spans the index space and none is summed. It has no index
// read, no shifted read and no gathered or value-baked input. A per-axis map states each positional read
// (kernelExprReadAxes). Its body reads no geometry of its own (mapBodyReadsSpaceGeometry) and none of its scalars
// bakes a shape-dependent length ratio (ScalarParamSpec::lengthRatioNumeratorInput >= 0, e.g. reduce_mean_bp's 1/N
// or simpo_loss_bp's batch, which planKernelExprMap resolves from tensor shapes). Every other MAP keeps its extents
// baked and its kernel text.
bool mapReadsExtentsFromShapeTable(const RowDispatch& d) {
  if (!d.slot.device.mapExtentsFromShapeTable || d.kind != RowProgramKind::MAP || !d.map.admitted()) return false;
  const KernelSpec* spec = d.map.invocation.spec;
  if (spec == nullptr || d.map.indexRead.present || !d.shiftedReads.empty() || d.map.outputs.empty()) return false;
  for (const ScalarParamSpec& scalar : spec->scalars) {
    if (scalar.lengthRatioNumeratorInput >= 0) return false;
  }
  for (const KernelExprMapOutput& output : d.map.outputs)
    if (output.summed || output.shape != d.map.space) return false;
  for (const KernelExprMapInput& input : d.map.inputs) {
    // A FILLed tArg constant or a BOUND_WORDS word: one value at every position, no extent.
    if (input.bound) continue;
    if (input.valueBaked || input.gathered || input.stream < 0 ||
        static_cast<size_t>(input.stream) >= d.slot.inputs.size())
      return false;
    std::vector<int> axes;
    if (!kernelExprReadAxes(d.slot.inputs[static_cast<size_t>(input.stream)].shape, input.read, d.map.space, axes))
      return false;
  }
  return !mapBodyReadsSpaceGeometry(spec->body);
}

// ADR-0194 dynamic-spatial CONVOLUTION for device lanes that read runtime extents from
// SHAPE_TABLE (Vulkan): forward conv1d/conv2d/depthwise_conv2d and transposed deconv2d
// A device supports HALF operands in SHAPE_TABLE kernels when it holds HALF natively
// (shaderFloat16 + storageBuffer16BitAccess) OR legalizes HALF via TypeLegalization::FP16_WIDEN_NARROW
// (ADR-0184: packed 16-bit storage + exact bit-level f16 <-> f32 software conversions, e.g. Pi 4B V3D 4.2).
bool deviceSupportsHalfStorage(const DeviceProfile& device) {
  return (device.fp16 && device.storage16) || device.legalizes(TypeLegalization::FP16_WIDEN_NARROW);
}

// with fixed padding (non-SAME, or forward SAME with stride==1) and FLOAT32/HALF operands.
bool convolutionReadsExtentsFromShapeTable(const RowDispatch& d) {
  if (d.slot.device.hostMemory || !d.slot.device.mapExtentsFromShapeTable) return false;
  if (d.kind != RowProgramKind::CONVOLUTION || !d.convolution.supported() ||
      !d.convolution.bindings.supported() || d.convolution.temporalHistory ||
      d.convolution.activation != 0 || d.slot.outputs.size() != 1) {
    return false;
  }
  const ConvolutionContract& c = d.convolution;
  const bool isForward = c.expansion == ConvolutionExpansion::CONV_IM2COL_GEMM ||
                         c.expansion == ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM;
  const bool isDeconv = c.expansion == ConvolutionExpansion::DECONV_GEMM_COL2IM;
  if (!isForward && !isDeconv) return false;
  const int spatial = static_cast<int>(c.rank);
  if (spatial != 1 && spatial != 2) return false;
  if (c.wFormat < 0 || c.wFormat > 2) return false;
  if (c.padMode == ConvPadMode::CAUSAL) {
    return false;
  }
  const ConvolutionBindings& b = c.bindings;
  if (b.data < 0 || static_cast<size_t>(b.data) >= d.slot.inputs.size() ||
      b.weights < 0 || static_cast<size_t>(b.weights) >= d.slot.inputs.size()) {
    return false;
  }
  if (b.bias >= 0 && static_cast<size_t>(b.bias) >= d.slot.inputs.size()) return false;
  const auto isSupportedFloat = [&](DataType t) {
    if (t == DataType::FLOAT32) return true;
    if (t == DataType::HALF) return deviceSupportsHalfStorage(d.slot.device);
    return false;
  };
  const SlotOperand& xOp = d.slot.inputs[static_cast<size_t>(b.data)];
  const SlotOperand& wOp = d.slot.inputs[static_cast<size_t>(b.weights)];
  const SlotOperand& yOp = d.slot.outputs[0];
  if (xOp.empty() || wOp.empty() || yOp.empty()) return false;
  if (!isSupportedFloat(xOp.type) || !isSupportedFloat(wOp.type) || !isSupportedFloat(yOp.type)) return false;
  if (b.bias >= 0) {
    const SlotOperand& biasOp = d.slot.inputs[static_cast<size_t>(b.bias)];
    if (biasOp.empty() || !isSupportedFloat(biasOp.type)) return false;
  }
  const size_t expectedRank = static_cast<size_t>(2 + spatial);
  if (xOp.shape.size() != expectedRank || wOp.shape.size() != expectedRank || yOp.shape.size() != expectedRank) {
    return false;
  }
  return true;
}

bool isVulkanDynamicShapeTableScalarType(const DeviceProfile& device, DataType t, bool allowBool) {
  switch (t) {
    case DataType::FLOAT32:
    case DataType::INT32:
    case DataType::UINT32:
      return true;
    case DataType::HALF:
      return deviceSupportsHalfStorage(device);
    case DataType::INT64:
      return device.hasOrLegalizes(DeviceCapability::INT64);
    case DataType::BOOL:
      return allowBool;
    default:
      return false;
  }
}

bool operandPlainTypeSupported(const DeviceProfile& device, const SlotOperand& op, bool allowBool) {
  if (op.empty() || op.quantFormat != QuantFormat::NONE) return false;
  if (op.liveType != DataType::UNKNOWN && op.liveType != op.type) return false;
  return isVulkanDynamicShapeTableScalarType(device, op.type, allowBool);
}

// ADR-0194 dynamic-extent RANDOM_GENERATION (GAUSSIAN: random_normal / randomnormal)
// for device lanes that read runtime extents from SHAPE_TABLE (Vulkan): computes
// total = prod(yExt) and middle = (total + 1) / 2 at runtime and runs a compact
// 10-round Philox loop so one compiled SPIR-V pipeline serves all output shapes.
bool randomGaussianReadsExtentsFromShapeTable(const RowDispatch& d) {
  if (d.slot.device.hostMemory || !d.slot.device.mapExtentsFromShapeTable) return false;
  if (d.kind != RowProgramKind::RANDOM_GENERATION || !d.randomGeneration.ok() ||
      d.randomGeneration.kind != ConstantGenRngKind::GAUSSIAN) {
    return false;
  }
  const bool legacyPerElement =
      d.row != nullptr && d.row->identity == KernelIdentityKind::LEGACY &&
      !d.slot.inputs.empty() && DataTypeUtils::isR(operandLiveType(d.slot.inputs[0]));
  if (legacyPerElement || d.slot.inputs.size() > 1 ||
      d.slot.tArgs.size() < 2 || d.slot.outputs.size() != 1) {
    return false;
  }
  const SlotOperand& yOp = d.slot.outputs[0];
  if (yOp.empty() || yOp.shape.empty() || yOp.elements() <= 0 || yOp.quantFormat != QuantFormat::NONE) return false;
  if (yOp.liveType != DataType::UNKNOWN && yOp.liveType != yOp.type) return false;
  if (yOp.type == DataType::FLOAT32) return true;
  return yOp.type == DataType::HALF && deviceSupportsHalfStorage(d.slot.device);
}

// ADR-0194 dynamic-extent SHAPE_METADATA (shape_of): reads input 0's runtime
// extents directly from SHAPE_TABLE instead of baking shape constants per tensor.
bool shapeOfReadsExtentsFromShapeTable(const RowDispatch& d) {
  if (d.slot.device.hostMemory || !d.slot.device.mapExtentsFromShapeTable) return false;
  if (d.kind != RowProgramKind::SHAPE_METADATA || !d.shapeMetadata.ok() ||
      d.shapeMetadata.kind != ConstantGenIotaKind::SHAPE_OF) {
    return false;
  }
  if (d.slot.inputs.empty() || d.slot.outputs.size() != 1) return false;
  const size_t rank = d.slot.inputs[0].shape.size();
  const SlotOperand& yOp = d.slot.outputs[0];
  if (rank == 0 || yOp.empty() || yOp.shape.size() != 1 || yOp.shape[0] != static_cast<LongType>(rank)) return false;
  if (yOp.quantFormat != QuantFormat::NONE || (yOp.liveType != DataType::UNKNOWN && yOp.liveType != yOp.type)) {
    return false;
  }
  return yOp.type == DataType::INT32 ||
         (yOp.type == DataType::INT64 && d.slot.device.hasOrLegalizes(DeviceCapability::INT64));
}

// ADR-0194 dynamic-extent ARITHMETIC_SEQUENCE (range): reads runtime output length
// and stride from SHAPE_TABLE so one SPIR-V pipeline serves all sequence lengths.
bool rangeReadsExtentsFromShapeTable(const RowDispatch& d) {
  if (d.slot.device.hostMemory || !d.slot.device.mapExtentsFromShapeTable) return false;
  if (d.kind != RowProgramKind::ARITHMETIC_SEQUENCE || !d.arithmeticSequence.ok() ||
      d.slot.outputs.size() != 1) {
    return false;
  }
  const SlotOperand& yOp = d.slot.outputs[0];
  if (yOp.shape.size() != 1 || yOp.shape[0] <= 0 || !operandPlainTypeSupported(d.slot.device, yOp, /*allowBool=*/false)) {
    return false;
  }
  if (d.arithmeticSequence.startFromTensorInput) {
    if (d.slot.inputs.empty() || !operandPlainTypeSupported(d.slot.device, d.slot.inputs[0], /*allowBool=*/false)) {
      return false;
    }
  }
  if (d.arithmeticSequence.deltaFromTensorInput) {
    if (d.slot.inputs.size() <= 2 || !operandPlainTypeSupported(d.slot.device, d.slot.inputs[2], /*allowBool=*/false)) {
      return false;
    }
  }
  return true;
}

// ADR-0194 dynamic-extent FILL / SCALAR_FILL (create, zeroslike, ones_as, fill):
// reads output extents and strides from SHAPE_TABLE.
bool fillReadsExtentsFromShapeTable(const RowDispatch& d) {
  if (d.slot.device.hostMemory || !d.slot.device.mapExtentsFromShapeTable) return false;
  if ((d.kind != RowProgramKind::FILL && d.kind != RowProgramKind::SCALAR_FILL) || d.slot.outputs.size() != 1) {
    return false;
  }
  const SlotOperand& yOp = d.slot.outputs[0];
  if (yOp.shape.empty() || yOp.elements() <= 0 || !operandPlainTypeSupported(d.slot.device, yOp, /*allowBool=*/true)) {
    return false;
  }
  if (d.kind == RowProgramKind::SCALAR_FILL && d.scalarFill.tensorValueInput >= 0) {
    const size_t srcIdx = static_cast<size_t>(d.scalarFill.tensorValueInput);
    if (srcIdx >= d.slot.inputs.size() ||
        !operandPlainTypeSupported(d.slot.device, d.slot.inputs[srcIdx], /*allowBool=*/true)) {
      return false;
    }
  }
  return true;
}

// ADR-0194 dynamic-extent CAST (cast, identity, assign): single-pair cast reading
// input/output extents and strides from SHAPE_TABLE.
bool castReadsExtentsFromShapeTable(const RowDispatch& d) {
  if (d.slot.device.hostMemory || !d.slot.device.mapExtentsFromShapeTable) return false;
  if (d.kind != RowProgramKind::CAST || d.castPairs.size() != 1 || d.slot.outputs.size() != 1) return false;
  const int srcIdx = d.castPairs[0].source;
  if (srcIdx < 0 || static_cast<size_t>(srcIdx) >= d.slot.inputs.size()) return false;
  const SlotOperand& xOp = d.slot.inputs[static_cast<size_t>(srcIdx)];
  const SlotOperand& yOp = d.slot.outputs[0];
  if (xOp.shape.empty() || yOp.shape.empty() || yOp.elements() <= 0 || xOp.elements() != yOp.elements()) return false;
  return operandPlainTypeSupported(d.slot.device, xOp, /*allowBool=*/true) &&
         operandPlainTypeSupported(d.slot.device, yOp, /*allowBool=*/true);
}

// ADR-0194 dynamic-extent constant-mode PAD: reads input/output extents and
// strides from SHAPE_TABLE (after-paddings never appear in the kernel).
bool padReadsExtentsFromShapeTable(const RowDispatch& d) {
  if (d.slot.device.hostMemory || !d.slot.device.mapExtentsFromShapeTable) return false;
  if (d.kind != RowProgramKind::LAYOUT || !d.layout.supported()) return false;
  if (d.layout.expansion != LayoutExpansion::PAD ||
      d.layout.boundary != LayoutBoundaryRule::CONSTANT ||
      d.layout.padValueInput >= 0) {
    return false;
  }
  if (d.slot.inputs.size() < 2 || d.slot.outputs.size() != 1) return false;
  const SlotOperand& xOp = d.slot.inputs[0];
  const SlotOperand& yOp = d.slot.outputs[0];
  if (xOp.shape.empty() || xOp.shape.size() != yOp.shape.size() ||
      d.layout.padAxes.size() != xOp.shape.size() || yOp.elements() <= 0) {
    return false;
  }
  if (xOp.type != yOp.type) return false;
  return operandPlainTypeSupported(d.slot.device, xOp, /*allowBool=*/true) &&
         operandPlainTypeSupported(d.slot.device, yOp, /*allowBool=*/true);
}

// ADR-0194 dynamic-extent SPLIT / SPLIT_V: reads input/output extents, strides,
// and per-stage chunkOffset = sum_{j<stage} yExt[j][axis] from SHAPE_TABLE.
bool splitReadsExtentsFromShapeTable(const RowDispatch& d) {
  if (d.slot.device.hostMemory || !d.slot.device.mapExtentsFromShapeTable) return false;
  if (d.kind != RowProgramKind::LAYOUT || !d.layout.supported()) return false;
  if (d.layout.expansion != LayoutExpansion::SPLIT_V && d.layout.expansion != LayoutExpansion::SPLIT) {
    return false;
  }
  if (d.slot.inputs.empty() || d.slot.outputs.empty() || d.layout.dataSrcs.empty()) return false;
  const int dataIdx = d.layout.dataSrcs[0];
  if (dataIdx < 0 || static_cast<size_t>(dataIdx) >= d.slot.inputs.size()) return false;
  const SlotOperand& xOp = d.slot.inputs[static_cast<size_t>(dataIdx)];
  if (xOp.shape.empty() || d.layout.axis < 0 ||
      static_cast<size_t>(d.layout.axis) >= xOp.shape.size()) {
    return false;
  }
  if (!operandPlainTypeSupported(d.slot.device, xOp, /*allowBool=*/true)) return false;
  for (const SlotOperand& yOp : d.slot.outputs) {
    if (yOp.shape.size() != xOp.shape.size() || yOp.elements() <= 0 || yOp.type != xOp.type ||
        !operandPlainTypeSupported(d.slot.device, yOp, /*allowBool=*/true)) {
      return false;
    }
  }
  return true;
}

// ADR-0194 dynamic-extent MATMUL for non-GEMV / general-shape float matmuls
// (e.g. Piper VITS dynamic-T attention matmul) and 2D xw_plus_b projections
// (Kokoro/ALBERT/BERT/LLM linear layers). Preserves VulkanCoalescedMatmulToSpirv
// for LLM decode/MTP small-M GEMVs and large K-contiguous matmul projections.
bool matmulReadsExtentsFromShapeTable(const RowDispatch& d) {
  if (d.slot.device.hostMemory || !d.slot.device.mapExtentsFromShapeTable) return false;
  if (d.kind != RowProgramKind::MATMUL || !d.matmulParts.empty()) {
    return false;
  }
  const bool isMatmul = (d.slot.opName == "matmul");
  const bool isXwPlusB = (d.slot.opName == "xw_plus_b");
  if (!isMatmul && !isXwPlusB) return false;
  const MatmulAddressing& a = d.matmulAddressing;
  if (!a.supported() || !d.matmulProgram.passes.empty() || d.matmulProgram.hasLeftPrologue() ||
      a.rightInputs.size() != 1 || a.outputScratch >= 0) {
    return false;
  }
  if (d.matmul.alpha != 1.0 || d.matmul.beta != 0.0) {
    return false;
  }
  const bool hasBias = isXwPlusB && a.paramInputs.size() == 1;
  if (isMatmul) {
    if (!a.paramInputs.empty() || d.matmulProgram.epilogue.nodes().size() > 1) return false;
  } else {
    if (a.paramInputs.size() > 1) return false;
    if (!hasBias && d.matmulProgram.epilogue.nodes().size() > 1) return false;
  }
  if (d.compute != DataType::FLOAT32 ||
      (d.matmul.kind != MatmulProgramKind::TILED_DOT && d.matmul.kind != MatmulProgramKind::SERIAL_FMA)) {
    return false;
  }
  if (a.batch < 1 || a.m < 1 || a.n < 1 || a.k < 1) return false;
  if (d.slot.outputs.size() != 1 || a.leftInput < 0 ||
      static_cast<size_t>(a.leftInput) >= d.slot.inputs.size() ||
      a.rightInputs[0] < 0 || static_cast<size_t>(a.rightInputs[0]) >= d.slot.inputs.size()) {
    return false;
  }
  const SlotOperand& xOp = d.slot.inputs[static_cast<size_t>(a.leftInput)];
  const SlotOperand& wOp = d.slot.inputs[static_cast<size_t>(a.rightInputs[0])];
  const SlotOperand& yOp = d.slot.outputs[0];
  auto isSupportedFloat = [&](const SlotOperand& op) {
    if (op.empty() || op.quantFormat != QuantFormat::NONE) return false;
    if (op.liveType != DataType::UNKNOWN && op.liveType != op.type) return false;
    return op.type == DataType::FLOAT32 || (op.type == DataType::HALF && deviceSupportsHalfStorage(d.slot.device));
  };
  if (!isSupportedFloat(xOp) || !isSupportedFloat(wOp) || !isSupportedFloat(yOp)) return false;
  const size_t rank = yOp.shape.size();
  if (rank < 2 || xOp.shape.size() != rank || wOp.shape.size() != rank) return false;
  if (isXwPlusB && (rank != 2 || a.batch != 1 || a.m < 8)) return false;
  if (a.left.size() != rank || a.rights[0].size() != rank || a.output.size() != rank) return false;
  if (hasBias) {
    const int biasIdx = a.paramInputs[0];
    if (biasIdx < 0 || static_cast<size_t>(biasIdx) >= d.slot.inputs.size() || a.params.size() != 1) {
      return false;
    }
    const SlotOperand& biasOp = d.slot.inputs[static_cast<size_t>(biasIdx)];
    if (!isSupportedFloat(biasOp) || biasOp.shape.size() != 1 || a.params[0].size() != 1) {
      return false;
    }
    if (a.params[0][0].component != MatmulDim::N || a.params[0][0].divisor != 1 ||
        a.params[0][0].extent != a.n) {
      return false;
    }
  }

  // Verify simple 1-to-1 axis mapping: leading rank-2 batch axes (including extent-1
  // unit/broadcast batch axes, whose component is ZERO with at==0) + 1 M + 1 K in A,
  // leading rank-2 batch axes + 1 K + 1 N in B, leading rank-2 batch axes + 1 M + 1 N in C.
  auto isSimpleBatchAxis = [](const MatmulDim& dim) {
    return dim.component == MatmulDim::BATCH || (dim.component == MatmulDim::ZERO && dim.at == 0);
  };
  int aM = -1, aK = -1, bK = -1, bN = -1, cM = -1, cN = -1;
  for (size_t i = 0; i < rank; ++i) {
    if (i < rank - 2) {
      if (!isSimpleBatchAxis(a.left[i]) || !isSimpleBatchAxis(a.rights[0][i]) ||
          !isSimpleBatchAxis(a.output[i])) {
        return false;
      }
      if (xOp.shape[i] != yOp.shape[i] && xOp.shape[i] != 1) return false;
      if (wOp.shape[i] != yOp.shape[i] && wOp.shape[i] != 1) return false;
    } else {
      if (a.left[i].component == MatmulDim::M && a.left[i].divisor == 1 && a.left[i].extent == a.m) aM = static_cast<int>(i);
      else if (a.left[i].component == MatmulDim::K && a.left[i].divisor == 1 && a.left[i].extent == a.k) aK = static_cast<int>(i);
      else return false;

      if (a.rights[0][i].component == MatmulDim::K && a.rights[0][i].divisor == 1 && a.rights[0][i].extent == a.k) bK = static_cast<int>(i);
      else if (a.rights[0][i].component == MatmulDim::N && a.rights[0][i].divisor == 1 && a.rights[0][i].extent == a.n) bN = static_cast<int>(i);
      else return false;

      if (a.output[i].component == MatmulDim::M && a.output[i].divisor == 1 && a.output[i].extent == a.m) cM = static_cast<int>(i);
      else if (a.output[i].component == MatmulDim::N && a.output[i].divisor == 1 && a.output[i].extent == a.n) cN = static_cast<int>(i);
      else return false;
    }
  }
  if (aM < 0 || aK < 0 || bK < 0 || bN < 0 || cM < 0 || cN < 0) return false;

  if (isMatmul) {
    // Keep VulkanCoalescedMatmulToSpirv for small-M LLM decode/MTP GEMVs and large K-contiguous prefill GEMMs.
    if (a.batch == 1 && a.m <= 8 && a.k >= 32) return false;
    const bool bKContig = wOp.strides.size() == rank && wOp.strides[static_cast<size_t>(bK)] == 1 &&
                          wOp.strides[static_cast<size_t>(bN)] > 1;
    if (bKContig && a.k >= 128 && a.n >= 256) return false;
  }
  return yOp.elements() > 0;
}

// ADR-0194 dynamic-extent reductions for device lanes that read runtime extents
// from SHAPE_TABLE (Vulkan): single-stage workgroup-parallel tree reduction over
// dynamic input extents for BOOL (reduce::Any / reduce::All) and FP32/FP16 float
// reductions (reduce_mean, reduce_sum, mean_square, legacy Mean/Sum), eliminating
// per-length SPIR-V recompiles across variable-length TTS/audio graphs.
bool reduceReadsExtentsFromShapeTable(const RowDispatch& d) {
  if (d.slot.device.hostMemory || !d.slot.device.mapExtentsFromShapeTable) return false;
  if (d.kind != RowProgramKind::REDUCE || d.reduceOutputs.size() != 1 || d.slot.outputs.size() != 1) {
    return false;
  }
  if (d.row == nullptr || d.slot.inputs.empty()) return false;
  const ReduceContract& c = d.reduceOutputs[0];
  if (!c.supported() || c.identity || c.outputScratch >= 0 || c.inputViaOutput ||
      c.dataSrcs.size() != 1 || c.dataSrcs[0] != 0 || c.count <= 0 || c.axes.empty()) {
    return false;
  }
  const SlotOperand& xOp = d.slot.inputs[0];
  const SlotOperand& yOp = d.slot.outputs[0];
  if (xOp.empty() || xOp.shape.empty() || yOp.empty() || yOp.elements() <= 0) return false;
  if (xOp.strides.size() != xOp.shape.size() || yOp.strides.size() != yOp.shape.size()) return false;
  for (LongType s : xOp.strides) if (s < 0) return false;
  for (LongType s : yOp.strides) if (s < 0) return false;

  const bool isBoolAnyAll =
      d.row->legacyFamily == graph::LEGACY_REDUCE_BOOL &&
      (d.row->legacyOpNum == static_cast<int>(reduce::Any) ||
       d.row->legacyOpNum == static_cast<int>(reduce::All));
  if (isBoolAnyAll) {
    if (yOp.type != DataType::BOOL) return false;
    return operandPlainTypeSupported(d.slot.device, xOp, /*allowBool=*/true) &&
           operandPlainTypeSupported(d.slot.device, yOp, /*allowBool=*/true);
  }

  const bool isFloatReduce =
      d.compute == DataType::FLOAT32 &&
      (d.row->name == "reduce_mean" || d.row->name == "reduce_sum" || d.row->name == "mean_square" ||
       (d.row->legacyFamily == graph::LEGACY_REDUCE_FLOAT && d.row->legacyOpNum == static_cast<int>(reduce::Mean)) ||
       (d.row->legacyFamily == graph::LEGACY_REDUCE_SAME && d.row->legacyOpNum == static_cast<int>(reduce::Sum)));
  if (!isFloatReduce) return false;
  auto isSupportedFloat = [&](DataType dt) {
    return dt == DataType::FLOAT32 || (dt == DataType::HALF && deviceSupportsHalfStorage(d.slot.device));
  };
  return isSupportedFloat(xOp.type) && isSupportedFloat(yOp.type);
}

// ADR-0194 Wave 46: dynamic-extent BROADCAST (`broadcast_to`), axis GATHER
// (`gather` MAP indexRead), and last-axis NORM (`fused_layer_norm`, `rms_norm`,
// `skip_rms_norm`) reading extents/strides from SHAPE_TABLE on device lanes.
bool broadcastReadsExtentsFromShapeTable(const RowDispatch& d) {
  if (d.slot.device.hostMemory || !d.slot.device.mapExtentsFromShapeTable) return false;
  if (d.kind != RowProgramKind::LAYOUT || !d.layout.supported()) return false;
  if (d.layout.expansion != LayoutExpansion::BROADCAST || d.layout.fillValueSrc < 0) return false;
  const int dataIdx = dispatchInputOf(d, d.layout.fillValueSrc);
  if (dataIdx < 0 || static_cast<size_t>(dataIdx) >= d.slot.inputs.size() || d.slot.outputs.size() != 1) {
    return false;
  }
  const SlotOperand& xOp = d.slot.inputs[static_cast<size_t>(dataIdx)];
  const SlotOperand& yOp = d.slot.outputs[0];
  if (xOp.empty() || yOp.empty() || yOp.shape.empty() || yOp.elements() <= 0) return false;
  if (xOp.shape.size() > yOp.shape.size() || xOp.type != yOp.type) return false;
  if (xOp.strides.size() != xOp.shape.size() || yOp.strides.size() != yOp.shape.size()) return false;
  for (LongType s : xOp.strides) if (s < 0) return false;
  for (LongType s : yOp.strides) if (s < 0) return false;
  return operandPlainTypeSupported(d.slot.device, xOp, /*allowBool=*/true) &&
         operandPlainTypeSupported(d.slot.device, yOp, /*allowBool=*/true);
}

bool gatherReadsExtentsFromShapeTable(const RowDispatch& d) {
  if (d.slot.device.hostMemory || !d.slot.device.mapExtentsFromShapeTable) return false;
  if (d.kind != RowProgramKind::MAP || !d.map.admitted() || !d.map.indexRead.present) return false;
  if (d.row == nullptr || d.slot.outputs.size() != 1) return false;
  if (d.row->indexMovement.countIArg >= 0 || d.row->indexMovement.indexDepth > 0 ||
      d.row->indexMovement.stackedDataInputs) {
    return false;
  }
  const KernelExprIndexRead& r = d.map.indexRead;
  if (r.allZero || r.tableStreams.size() != 1 || r.idStream < 0 || r.idScales.size() != 1) return false;
  const int tableIdx = r.tableStreams[0];
  const int idIdx = r.idStream;
  if (tableIdx < 0 || static_cast<size_t>(tableIdx) >= d.slot.inputs.size() ||
      idIdx < 0 || static_cast<size_t>(idIdx) >= d.slot.inputs.size()) {
    return false;
  }
  const SlotOperand& tableOp = d.slot.inputs[static_cast<size_t>(tableIdx)];
  const SlotOperand& idOp = d.slot.inputs[static_cast<size_t>(idIdx)];
  const SlotOperand& yOp = d.slot.outputs[0];
  if (tableOp.empty() || tableOp.shape.empty() || idOp.empty() || yOp.empty() ||
      yOp.shape.empty() || yOp.elements() <= 0) {
    return false;
  }
  if (tableOp.type != yOp.type) return false;
  if (tableOp.shape.size() - 1u + idOp.shape.size() != yOp.shape.size()) return false;
  if (tableOp.strides.size() != tableOp.shape.size() ||
      idOp.strides.size() != idOp.shape.size() ||
      yOp.strides.size() != yOp.shape.size()) {
    return false;
  }
  for (LongType s : tableOp.strides) if (s < 0) return false;
  for (LongType s : idOp.strides) if (s < 0) return false;
  for (LongType s : yOp.strides) if (s < 0) return false;
  const bool idSupported =
      idOp.type == DataType::INT32 ||
      (idOp.type == DataType::INT64 && d.slot.device.hasOrLegalizes(DeviceCapability::INT64));
  if (!idSupported) return false;
  return operandPlainTypeSupported(d.slot.device, tableOp, /*allowBool=*/true) &&
         operandPlainTypeSupported(d.slot.device, yOp, /*allowBool=*/true);
}

bool normReadsExtentsFromShapeTable(const RowDispatch& d) {
  if (d.slot.device.hostMemory || !d.slot.device.mapExtentsFromShapeTable) return false;
  if (d.kind != RowProgramKind::NORM || d.row == nullptr || !d.norm.supported()) return false;
  const NormExpansion exp = d.row->normExpansion;
  const bool isLayerNorm = exp == NormExpansion::FUSED_LAYER_NORM;
  const bool isRms = exp == NormExpansion::RMS_NORM;
  const bool isSkipRms = exp == NormExpansion::SKIP_RMS_NORM;
  if (!isLayerNorm && !isRms && !isSkipRms) return false;
  const NormContract& c = d.norm;
  if (c.accumulatorType != DataType::FLOAT32 || c.axes.size() != 1 ||
      !c.paramOutSlots.empty() || c.scalars.empty()) {
    return false;
  }
  if (isLayerNorm && (c.params.size() > 2 || c.hiddenSlot >= 0)) return false;
  if (isRms && (c.params.size() > 1 || c.hiddenSlot >= 0)) return false;
  if (isSkipRms && (c.params.size() < 2 || c.params.size() > 3)) return false;
  const int xIdx = dispatchInputOf(d, c.dataSrc);
  const int outIdx = dispatchOutputOf(d, c.outSlot);
  if (xIdx < 0 || static_cast<size_t>(xIdx) >= d.slot.inputs.size() ||
      outIdx < 0 || static_cast<size_t>(outIdx) >= d.slot.outputs.size()) {
    return false;
  }
  const SlotOperand& xOp = d.slot.inputs[static_cast<size_t>(xIdx)];
  const SlotOperand& outOp = d.slot.outputs[static_cast<size_t>(outIdx)];
  const int rank = static_cast<int>(xOp.shape.size());
  if (rank < 1 || c.axes[0] != rank - 1 || xOp.empty() || outOp.empty() ||
      outOp.shape != xOp.shape || xOp.elements() <= 0 || xOp.shape.back() <= 0) {
    return false;
  }
  auto isSupportedFloat = [&](DataType dt) {
    return dt == DataType::FLOAT32 || (dt == DataType::HALF && deviceSupportsHalfStorage(d.slot.device));
  };
  auto checkNonNegStrides = [](const SlotOperand& op) {
    if (op.strides.size() != op.shape.size()) return false;
    for (LongType s : op.strides) if (s < 0) return false;
    return true;
  };
  if (!isSupportedFloat(xOp.type) || !isSupportedFloat(outOp.type) ||
      !checkNonNegStrides(xOp) || !checkNonNegStrides(outOp)) {
    return false;
  }
  const LongType cols = xOp.shape.back();
  if (isSkipRms) {
    const int skipIdx = dispatchInputOf(d, c.params[0].src);
    if (skipIdx < 0 || static_cast<size_t>(skipIdx) >= d.slot.inputs.size()) return false;
    const SlotOperand& sOp = d.slot.inputs[static_cast<size_t>(skipIdx)];
    if (sOp.shape != xOp.shape || !isSupportedFloat(sOp.type) || !checkNonNegStrides(sOp)) return false;
  }
  if (isSkipRms && c.hiddenSlot >= 0) {
    const int hIdx = dispatchOutputOf(d, c.hiddenSlot);
    if (hIdx < 0 || static_cast<size_t>(hIdx) >= d.slot.outputs.size()) return false;
    const SlotOperand& hOp = d.slot.outputs[static_cast<size_t>(hIdx)];
    if (hOp.shape != xOp.shape || !isSupportedFloat(hOp.type) || !checkNonNegStrides(hOp)) return false;
  }
  const size_t firstVecParam = isSkipRms ? 1u : 0u;
  for (size_t p = firstVecParam; p < c.params.size(); ++p) {
    if (c.params[p].axis != rank - 1) return false;
    const int pIdx = dispatchInputOf(d, c.params[p].src);
    if (pIdx < 0 || static_cast<size_t>(pIdx) >= d.slot.inputs.size()) return false;
    const SlotOperand& pOp = d.slot.inputs[static_cast<size_t>(pIdx)];
    if (pOp.shape.empty() || pOp.shape.back() != cols || pOp.elements() != cols ||
        !isSupportedFloat(pOp.type) || !checkNonNegStrides(pOp)) {
      return false;
    }
  }
  return true;
}

}  // namespace

// RUNTIME_STATE: the draw's generator words (section 2b) and the draws one
// execution consumes.
void describeRuntimeState(RowDispatch& d) {
  const SlotDescriptor& s = d.slot;
  bool draws = false;
  LongType count = s.outputs.empty() ? 0 : s.outputs.front().elements();
  if (d.kind == RowProgramKind::RANDOM_GENERATION) {
    draws = !d.stochasticBiasSum.ok() || !d.row->stochasticBiasSum || d.stochasticBiasSum.applyDropout;
    if (isRandomPermutationRow(d.row)) {
      const LongType rows = !s.inputs.empty() && !s.inputs[0].shape.empty() ? s.inputs[0].shape[0] : 1;
      count = s.inputs.size() == 1 && !s.inputs[0].empty() ? PermutationPlan(rows).steps() : 0;
    }
  }
  // Every RUNTIME_STATE operand gets its own id: kUnwiredOperand + 1 + its
  // operand index. The plan never wires these operands, so their ids sit in a
  // reserved range just above the unwired sentinel, which no plan identity
  // (>= 0), external input (-(index+1)) or ArgMapping source index reaches.
  // A lane that keys kernel arguments by operand id (CPU-MLIR's fused_kernel
  // argument map, StableHLO's SSA values) would otherwise collapse a dispatch's
  // operands onto one argument. token_sample carries STEP_SEED or GENERATOR
  // alongside GENERATED_OFFSET, and a shared sentinel made the seed read the
  // 4-byte offset buffer. Ids are unique within one dispatch. A stateful draw
  // is never fused with another member (planDispatchRange), so a kernel never
  // sees two dispatches' runtime operands.
  const auto appendState = [&](RuntimeStateContent content, DataType type, LongType elements) {
    SlotOperand state;
    state.id = SlotOperand::kUnwiredOperand + 1 + static_cast<LongType>(d.runtimeState.size());
    state.role = OperandRole::RUNTIME_STATE;
    state.type = type;
    state.shape = {elements};
    state.strides = {1};
    d.runtimeState.push_back(state);
    d.runtimeStateContents.push_back(content);
  };
  // ADR-0194 BOUND_WORDS: a MAP that reads tArg bounds as runtime words (KernelExprMapInput::boundWord) carries
  // one T[1] operand per word, in word order, and reads word k through stream tensors + shiftedReads + k
  // (bindMapStreams binds it to the operand; streams past the tensors below that are the shifted reads).
  if (d.kind == RowProgramKind::MAP) {
    int words = 0;
    for (const KernelExprMapInput& input : d.map.inputs) words = std::max(words, input.boundWord + 1);
    for (int word = 0; word < words; ++word) {
      DataType type = DataType::UNKNOWN;
      for (const KernelExprMapInput& input : d.map.inputs)
        if (input.boundWord == word) type = input.storage;
      if (type == DataType::UNKNOWN) THROW_EXCEPTION("describeRuntimeState: a MAP skips a BOUND_WORDS word");
      appendState(RuntimeStateContent::BOUND_WORDS, type, 1);
    }
    const int firstWordStream = static_cast<int>(s.inputs.size() + d.shiftedReads.size());
    for (KernelExprMapInput& input : d.map.inputs)
      if (input.boundWord >= 0) input.stream = firstWordStream + input.boundWord;
    // Ruling 4551550c: the runtime integral scalars ride as SHAPE_TABLE argument words, after the BOUND_WORDS operands
    // whose streams follow the tensors above. A lane reads them with readKernelShapeTable; one that has no table
    // reader declines SCALAR_INTEGRAL with its typed reason before it emits (ExprLaneTable::awaitsLaneBinding).
    // ADR-0194 section 7 amendment (ruling 80608be6): a positions MAP that reads its extents from the table carries
    // the same one table (its integral words included), classified with its stage row product, elementsOf(map.space),
    // as a derived count (section 4).
    d.mapReadsShapeTableExtents = mapReadsExtentsFromShapeTable(d);
    if (d.mapReadsShapeTableExtents)
      appendRuntimeShapeTable(d, {kernel_templates::elementsOf(d.map.space)});
    else if (gatherReadsExtentsFromShapeTable(d))
      appendRuntimeShapeTable(d, {d.slot.outputs[0].elements()});
    else if (!d.integralScalarSources.empty())
      appendRuntimeShapeTable(d);
  }
  // ADR-0194 dynamic-spatial CONVOLUTION: attach a SHAPE_TABLE holding input, weight,
  // bias, and output extents/strides plus runtime convolution iArgs so batch, spatial
  // lengths, kernel width, padding, and dilation (and 1D-lifted deconv2d strideW/padW)
  // stay runtime values while preserving exact forward stride for tiled vs general paths.
  if (d.kind == RowProgramKind::CONVOLUTION && convolutionReadsExtentsFromShapeTable(d)) {
    const LongType outElems = d.slot.outputs[0].elements();
    if (outElems > 0) {
      const ConvolutionContract& c = d.convolution;
      const bool isDeconv = c.expansion == ConvolutionExpansion::DECONV_GEMM_COL2IM;
      const int r = static_cast<int>(c.rank);
      if (!isDeconv && d.slot.iArgs.size() >= static_cast<size_t>(4 * r + 1)) {
        bool nonNegPads = true;
        for (int dim = 0; dim < r; ++dim) {
          if (d.slot.iArgs[static_cast<size_t>(2 * r + dim)] < 0) {
            nonNegPads = false;
            break;
          }
        }
        if (nonNegPads) {
          d.shapeTableIArgs.clear();
          d.shapeTableIArgs.reserve(static_cast<size_t>(2 * r));
          for (int dim = 0; dim < r; ++dim) d.shapeTableIArgs.push_back(2 * r + dim);  // pad
          for (int dim = 0; dim < r; ++dim) d.shapeTableIArgs.push_back(3 * r + dim);  // dilation
        }
      } else if (isDeconv && r == 2 && c.padMode == ConvPadMode::VALID && c.kernel[0] == 1 && c.stride[0] == 1 &&
                 c.dilation[0] == 1 && c.padBefore[0] == 0 && c.dilation[1] == 1 && c.stride[1] >= 1 &&
                 c.padBefore[1] >= 0 && d.slot.iArgs.size() >= 9u && d.slot.iArgs[3] >= 1 && d.slot.iArgs[5] >= 0) {
        d.shapeTableIArgs = {3, 5};  // sW, pW for 1D-lifted deconv2d
      }
      appendRuntimeShapeTable(d, {outElems});
    }
  }
  // ADR-0194 dynamic-extent SHAPE_OF, ARITHMETIC_SEQUENCE (range), FILL/SCALAR_FILL
  // (create/zeroslike/ones_as/fill), and single-pair CAST (cast/identity/assign).
  if (d.kind == RowProgramKind::SHAPE_METADATA && shapeOfReadsExtentsFromShapeTable(d)) {
    appendRuntimeShapeTable(d, {static_cast<LongType>(d.slot.inputs[0].shape.size())});
  }
  if (d.kind == RowProgramKind::ARITHMETIC_SEQUENCE && rangeReadsExtentsFromShapeTable(d)) {
    appendRuntimeShapeTable(d, {d.slot.outputs[0].shape[0]});
  }
  if ((d.kind == RowProgramKind::FILL || d.kind == RowProgramKind::SCALAR_FILL) &&
      fillReadsExtentsFromShapeTable(d)) {
    appendRuntimeShapeTable(d, {d.slot.outputs[0].elements()});
  }
  if (d.kind == RowProgramKind::CAST && castReadsExtentsFromShapeTable(d)) {
    appendRuntimeShapeTable(d, {d.slot.outputs[0].elements()});
  }
  // ADR-0194 Wave 5c dynamic-extent PAD, SPLIT/SPLIT_V, and general non-GEMV MATMUL.
  if (d.kind == RowProgramKind::LAYOUT && padReadsExtentsFromShapeTable(d)) {
    appendRuntimeShapeTable(d, {d.slot.outputs[0].elements()});
  }
  if (d.kind == RowProgramKind::LAYOUT && splitReadsExtentsFromShapeTable(d)) {
    std::vector<LongType> derived;
    derived.reserve(d.slot.outputs.size());
    for (const SlotOperand& yOp : d.slot.outputs) derived.push_back(yOp.elements());
    appendRuntimeShapeTable(d, derived);
  }
  if (d.kind == RowProgramKind::LAYOUT && broadcastReadsExtentsFromShapeTable(d)) {
    appendRuntimeShapeTable(d, {d.slot.outputs[0].elements()});
  }
  if (d.kind == RowProgramKind::MATMUL && matmulReadsExtentsFromShapeTable(d)) {
    appendRuntimeShapeTable(d, {d.slot.outputs[0].elements()});
  }
  if (d.kind == RowProgramKind::REDUCE && reduceReadsExtentsFromShapeTable(d)) {
    appendRuntimeShapeTable(d, {d.slot.outputs[0].elements()});
  }
  if (d.kind == RowProgramKind::NORM && normReadsExtentsFromShapeTable(d)) {
    const int xIdx = dispatchInputOf(d, d.norm.dataSrc);
    const LongType cols = d.slot.inputs[static_cast<size_t>(xIdx)].shape.back();
    const LongType rows = d.slot.inputs[static_cast<size_t>(xIdx)].elements() / cols;
    appendRuntimeShapeTable(d, {rows});
  }
  // ADR-0194 Wave 9: dynamic-extent Vulkan workgroup-parallel lstmLayer.
  if (d.kind == RowProgramKind::DENSE_RECURRENCE && !d.slot.device.hostMemory &&
      d.slot.device.mapExtentsFromShapeTable && d.denseRecurrence.supported() &&
      d.denseRecurrence.program.ok() &&
      d.denseRecurrence.program.kind == DenseRecurrenceOpKind::LSTM_LAYER &&
      d.denseRecurrence.program.numGates == 4 &&
      d.denseRecurrence.program.accumulatorType == DataType::FLOAT32) {
    const DenseRecurrenceContract& c = d.denseRecurrence;
    const int xIdx = dispatchInputOf(d, c.xSrc);
    const int wxIdx = dispatchInputOf(d, c.wxSrc);
    const int whIdx = dispatchInputOf(d, c.whSrc);
    const int bIdx = dispatchInputOf(d, c.bSrc);
    const int wpIdx = dispatchInputOf(d, c.wpSrc);
    const int hIIdx = dispatchInputOf(d, c.hISrc);
    const int cIIdx = dispatchInputOf(d, c.cISrc);
    const int slIdx = dispatchInputOf(d, c.seqLenMaskSrc);
    const int hSeqIdx = dispatchOutputOf(d, c.outSlot);
    const int hLastIdx = c.hasLastH ? dispatchOutputOf(d, c.lastHSlot) : -1;
    const int cLastIdx = c.hasLastC ? dispatchOutputOf(d, c.lastCSlot) : -1;
    const int cSeqIdx = c.hasCellOutput ? dispatchOutputOf(d, c.cellOutputSlot) : -1;
    auto isSupportedFloat = [&](const SlotOperand& op) {
      if (op.empty() || op.quantFormat != QuantFormat::NONE) return false;
      if (op.liveType != DataType::UNKNOWN && op.liveType != op.type) return false;
      return op.type == DataType::FLOAT32 || (op.type == DataType::HALF && deviceSupportsHalfStorage(d.slot.device));
    };
    const bool bidirectional = c.direction != DenseRecurrenceDirection::FORWARD &&
                               c.direction != DenseRecurrenceDirection::BACKWARD;
    const size_t dirRank = bidirectional ? 1u : 0u;
    bool ok = xIdx >= 0 && wxIdx >= 0 && whIdx >= 0 && cSeqIdx < 0 &&
              static_cast<size_t>(xIdx) < d.slot.inputs.size() &&
              static_cast<size_t>(wxIdx) < d.slot.inputs.size() &&
              static_cast<size_t>(whIdx) < d.slot.inputs.size() &&
              (hSeqIdx >= 0 || hLastIdx >= 0 || cLastIdx >= 0);
    if (ok) {
      const SlotOperand& xOp = d.slot.inputs[static_cast<size_t>(xIdx)];
      const SlotOperand& wxOp = d.slot.inputs[static_cast<size_t>(wxIdx)];
      const SlotOperand& whOp = d.slot.inputs[static_cast<size_t>(whIdx)];
      ok = isSupportedFloat(xOp) && isSupportedFloat(wxOp) && isSupportedFloat(whOp) &&
           xOp.shape.size() == 3u && wxOp.shape.size() == (2u + dirRank) &&
           whOp.shape.size() == (2u + dirRank);
    }
    if (ok && bIdx >= 0) {
      ok = static_cast<size_t>(bIdx) < d.slot.inputs.size() &&
           isSupportedFloat(d.slot.inputs[static_cast<size_t>(bIdx)]) &&
           d.slot.inputs[static_cast<size_t>(bIdx)].shape.size() == (1u + dirRank);
    }
    if (ok && wpIdx >= 0) {
      ok = static_cast<size_t>(wpIdx) < d.slot.inputs.size() &&
           isSupportedFloat(d.slot.inputs[static_cast<size_t>(wpIdx)]) &&
           d.slot.inputs[static_cast<size_t>(wpIdx)].shape.size() == (1u + dirRank);
    }
    if (ok && hIIdx >= 0) {
      ok = static_cast<size_t>(hIIdx) < d.slot.inputs.size() &&
           isSupportedFloat(d.slot.inputs[static_cast<size_t>(hIIdx)]) &&
           d.slot.inputs[static_cast<size_t>(hIIdx)].shape.size() == (2u + dirRank);
    }
    if (ok && cIIdx >= 0) {
      ok = static_cast<size_t>(cIIdx) < d.slot.inputs.size() &&
           isSupportedFloat(d.slot.inputs[static_cast<size_t>(cIIdx)]) &&
           d.slot.inputs[static_cast<size_t>(cIIdx)].shape.size() == (2u + dirRank);
    }
    if (ok && slIdx >= 0) {
      if (static_cast<size_t>(slIdx) >= d.slot.inputs.size()) {
        ok = false;
      } else {
        const SlotOperand& slOp = d.slot.inputs[static_cast<size_t>(slIdx)];
        const bool slTypeOk = slOp.type == DataType::INT32 ||
                              (slOp.type == DataType::INT64 && d.slot.device.int64) ||
                              slOp.type == DataType::FLOAT32 ||
                              (slOp.type == DataType::HALF && deviceSupportsHalfStorage(d.slot.device));
        ok = !slOp.empty() && slOp.quantFormat == QuantFormat::NONE && slOp.shape.size() == 1u && slTypeOk;
      }
    }
    if (ok && hSeqIdx >= 0) {
      const size_t expectedRank = c.direction == DenseRecurrenceDirection::BIDIRECTIONAL_EXTRA_DIM ? 4u : 3u;
      ok = static_cast<size_t>(hSeqIdx) < d.slot.outputs.size() &&
           isSupportedFloat(d.slot.outputs[static_cast<size_t>(hSeqIdx)]) &&
           d.slot.outputs[static_cast<size_t>(hSeqIdx)].shape.size() == expectedRank;
    }
    if (ok && hLastIdx >= 0) {
      ok = static_cast<size_t>(hLastIdx) < d.slot.outputs.size() &&
           isSupportedFloat(d.slot.outputs[static_cast<size_t>(hLastIdx)]) &&
           d.slot.outputs[static_cast<size_t>(hLastIdx)].shape.size() == (2u + dirRank);
    }
    if (ok && cLastIdx >= 0) {
      ok = static_cast<size_t>(cLastIdx) < d.slot.outputs.size() &&
           isSupportedFloat(d.slot.outputs[static_cast<size_t>(cLastIdx)]) &&
           d.slot.outputs[static_cast<size_t>(cLastIdx)].shape.size() == (2u + dirRank);
    }
    if (ok && d.denseRecurrence.program.outputType != DataType::FLOAT32 &&
        d.denseRecurrence.program.outputType != DataType::HALF) {
      ok = false;
    }
    if (ok) {
      appendRuntimeShapeTable(d);
    }
  }
  // A composite whose row-call parts read SCALAR_INTEGRAL values carries them in its own SHAPE_TABLE
  // (describeRowGraphNodes hoisted them; ruling a6ef380a), staged by every lane as any dispatch's table is.
  // A composite with a single RNG row-call part likewise hoists its GENERATOR operand onto the composite.
  if (d.kind == RowProgramKind::ROW_GRAPH) {
    if (!d.integralScalarSources.empty()) appendRuntimeShapeTable(d);
    if (d.randomStateSource != RowDispatch::RandomStateSource::NONE)
      appendState(RuntimeStateContent::GENERATOR, DataType::UINT32, 4);
  }
  // A positive per-step seed is not a generator root. Both it and the
  // stop-policy position are live scalar operands, even when their initial
  // values leave suppression closed. Only context draws consume a generator.
  if (d.kind == RowProgramKind::TOKEN_SAMPLER || d.kind == RowProgramKind::TOKEN_FILTER) {
    const bool sample = d.kind == RowProgramKind::TOKEN_SAMPLER;
    const auto expansion = sample && d.tokenSampler.row != nullptr
        ? d.tokenSampler.row->tokenSamplerExpansion : TokenSamplerExpansion::NONE;
    // The distribution row (token_sample_probabilities) draws nothing: no STEP_SEED
    // operand and no generator draw, whatever its parameters. The stored-rows readers
    // (probability_row_sample / speculative_verify) ALWAYS draw -- their uniforms are
    // the point of the row, from the ROOT_SEED IArg the dispatcher wires as the live
    // STEP_SEED operand (never a generator lease).
    const bool active = sample
        ? (expansion == TokenSamplerExpansion::TOKEN_SAMPLE
              ? d.tokenSampler.mode == TokenSamplerMode::SAMPLE
              : expansion == TokenSamplerExpansion::PROBABILITY_ROW_SAMPLE ||
                    expansion == TokenSamplerExpansion::SPECULATIVE_VERIFY)
        : d.tokenFilter.xtcActive;
    const auto source = sample ? d.tokenSampler.seedSource : d.tokenFilter.seedSource;
    const auto& stopIds = sample ? d.tokenSampler.policyStopIds : d.tokenFilter.policyStopIds;
    const int minNewTokens = sample ? d.tokenSampler.minNewTokens : d.tokenFilter.minNewTokens;
    // STEP_SEED is staged as the seed's two little-endian UINT32 words, lo then hi (ruling 9d1202aa): no lane splits a
    // 64-bit seed, so a lane without 64-bit integer arithmetic draws a FIXED seed too. The bytes are the INT64 seed's
    // own (RowDispatchRuntimeState.cpp scalarBytes).
    if (active && source == TokenSamplerSeedSource::FIXED)
      appendState(RuntimeStateContent::STEP_SEED, DataType::UINT32, 2);
    if (minNewTokens > 0 && !stopIds.empty())
      appendState(RuntimeStateContent::GENERATED_OFFSET, DataType::INT32, 1);
    if (sample) {
      if ((expansion == TokenSamplerExpansion::TOKEN_SAMPLE ||
           expansion == TokenSamplerExpansion::TOKEN_SAMPLE_PROBABILITIES) &&
          d.tokenSampler.mode == TokenSamplerMode::SAMPLE) {
        appendState(RuntimeStateContent::TOKEN_PARAMS, d.tokenSampler.accType, 4);
      }
    } else {
      const auto& fc = d.tokenFilter;
      if (fc.kind == TokenSamplerExpansion::PENALTIES && (fc.penaltiesActive || fc.minPActive)) {
        appendState(RuntimeStateContent::TOKEN_PARAMS, fc.accType, 4);
      } else if (fc.kind == TokenSamplerExpansion::TYPICAL_P && fc.typicalPActive) {
        appendState(RuntimeStateContent::TOKEN_PARAMS, fc.accType, 1);
      } else if (fc.kind == TokenSamplerExpansion::XTC && fc.xtcActive) {
        appendState(RuntimeStateContent::TOKEN_PARAMS, fc.accType, 2);
      }
    }
    draws = active && source == TokenSamplerSeedSource::CONTEXT_ROOT;
    count = static_cast<LongType>(ops::helpers::kTokenSampleContextSteps);
  }
  if (!draws) return;
  d.randomSeedArgument = describeRandomSeedArgument(d.row);
  d.randomStreamSource = describeRandomStreamSource(d.row);
  const int ordinal = d.randomStreamSource.isLocalRootSeed ? d.randomStreamSource.seedArgumentOrdinal
                      : d.randomSeedArgument.present        ? d.randomSeedArgument.ordinal
                                                            : -1;
  d.randomSeedValue = ordinal >= 0 && static_cast<size_t>(ordinal) < s.iArgs.size()
                          ? static_cast<int64_t>(s.iArgs[static_cast<size_t>(ordinal)])
                          : 0;
  d.randomStateSource = d.randomStreamSource.isLocalRootSeed ? RowDispatch::RandomStateSource::DERIVED
                        : d.randomSeedArgument.present && d.randomSeedValue != 0
                            ? RowDispatch::RandomStateSource::RESET
                            : RowDispatch::RandomStateSource::LIVE;
  appendState(RuntimeStateContent::GENERATOR, DataType::UINT32, 4);
  d.randomDrawCount = count;
  if (d.kind == RowProgramKind::RANDOM_GENERATION && randomGaussianReadsExtentsFromShapeTable(d)) {
    appendRuntimeShapeTable(d, {d.slot.outputs[0].elements()});
  }
}

// Every RowDispatch member is a value type whose supported() / ok() is
// "no reason recorded", so a member the dispatch never described would read
// as a supported, all-zero contract. Each member a dispatch's kind does not
// own records why it does not describe the slot; a reason an attempted
// describer already recorded is kept.
void markUndescribed(RowDispatch& d) {
  const RowProgramKind kind = d.kind;
  // Keep inactive contract reasons non-empty (so every contract's supported()
  // / reason.empty() invariant holds identically) using an SSO-fitting literal
  // (<= 15 bytes on both libstdc++ and libc++) so markUndescribed + ~RowDispatch
  // perform zero heap allocations/deallocations for the ~42 inactive variants.
  static constexpr const char kInactiveContractReason[] = "not active";
  const auto markIf = [&](std::string& reason, bool owned) {
    if (owned || !reason.empty()) return;
    reason.assign(kInactiveContractReason, sizeof(kInactiveContractReason) - 1);
  };
  const auto mark = [&](std::string& reason, RowProgramKind owner) {
    markIf(reason, kind == owner);
  };
  mark(d.map.rejection, RowProgramKind::MAP);
  mark(d.reduce.reason, RowProgramKind::REDUCE);
  mark(d.reduceProgram.error, RowProgramKind::REDUCE);
  if (kind != RowProgramKind::REDUCE) d.reduceOutputs.clear();
  mark(d.norm.reason, RowProgramKind::NORM);
  mark(d.normProgram.error, RowProgramKind::NORM);
  mark(d.loss.reason, RowProgramKind::LOSS_REDUCTION);
  mark(d.lossProgram.error, RowProgramKind::LOSS_REDUCTION);
  mark(d.matmul.reason, RowProgramKind::MATMUL);
  mark(d.matmulProgram.error, RowProgramKind::MATMUL);
  mark(d.matmulStrides.reason, RowProgramKind::MATMUL);
  mark(d.matmulMatrix.reason, RowProgramKind::MATMUL);
  mark(d.matmulContraction.reason, RowProgramKind::MATMUL);
  mark(d.matmulAddressing.reason, RowProgramKind::MATMUL);
  if (!stagesAsMatmul(kind)) d.matmulParts.clear();
  mark(d.order.reason, RowProgramKind::ORDER);
  mark(d.attention.reason, RowProgramKind::ATTENTION);
  mark(d.recurrentScan.reason, RowProgramKind::RECURRENT_SCAN);
  mark(d.scan.reason, RowProgramKind::SCAN);
  mark(d.arithmeticSequence.reason, RowProgramKind::ARITHMETIC_SEQUENCE);
  mark(d.rotation.reason, RowProgramKind::ROTATION);
  mark(d.positionBias.reason, RowProgramKind::POSITION_BIAS);
  mark(d.layout.reason, RowProgramKind::LAYOUT);
  mark(d.oneHot.reason, RowProgramKind::ONE_HOT);
  mark(d.eye.reason, RowProgramKind::EYE);
  mark(d.sequenceMask.reason, RowProgramKind::SEQUENCE_MASK);
  mark(d.linspace.reason, RowProgramKind::LINSPACE);
  mark(d.shapeMetadata.reason, RowProgramKind::SHAPE_METADATA);
  mark(d.broadcastShape.reason, RowProgramKind::BROADCAST_SHAPE);
  mark(d.reductionShape.reason, RowProgramKind::REDUCTION_SHAPE);
  mark(d.dtypeLimit.reason, RowProgramKind::DTYPE_LIMIT);
  mark(d.fill.reason, RowProgramKind::FILL);
  mark(d.scalarFill.reason, RowProgramKind::SCALAR_FILL);
  mark(d.tokenFilter.reason, RowProgramKind::TOKEN_FILTER);
  mark(d.tokenSampler.reason, RowProgramKind::TOKEN_SAMPLER);
  mark(d.attentionBp.reason, RowProgramKind::ATTENTION_BP);
  mark(d.convolution.reason, RowProgramKind::CONVOLUTION);
  mark(d.window.rejection, RowProgramKind::WINDOW);
  mark(d.einsum.reason, RowProgramKind::EINSUM);
  mark(d.triangularSolve.reason, RowProgramKind::TRIANGULAR_SOLVE);
  mark(d.denseRecurrence.reason, RowProgramKind::DENSE_RECURRENCE);
  mark(d.linalg.reason, RowProgramKind::LINALG);
  mark(d.ctc.reason, RowProgramKind::CTC);
  mark(d.spatialTransformer.reason, RowProgramKind::SPATIAL_TRANSFORM);
  mark(d.compaction.reason, RowProgramKind::COMPACTION);
  mark(d.scatterUpdate.reason, RowProgramKind::SCATTER_UPDATE);
  mark(d.kvCacheUpdate.reason, RowProgramKind::KV_CACHE_UPDATE);
  mark(d.kvScatter.reason, RowProgramKind::KV_SCATTER);
  if (kind != RowProgramKind::OPTIMIZER_UPDATER) d.optimizerUpdater.operands = 0;
  // RANDOM_GENERATION owns exactly one of its three programs: the dropout
  // family's, the stochastic bias-sum's, or the CONSTANT_GENERATION draw's.
  const bool dropoutOwner = kind == RowProgramKind::RANDOM_GENERATION && d.row != nullptr && isDropoutFamilyRow(d.row);
  const bool biasSumOwner =
      kind == RowProgramKind::RANDOM_GENERATION && d.row != nullptr && !dropoutOwner && d.row->stochasticBiasSum;
  markIf(d.dropout.reason, dropoutOwner);
  markIf(d.stochasticBiasSum.reason, biasSumOwner);
  markIf(d.randomGeneration.reason, kind == RowProgramKind::RANDOM_GENERATION && !dropoutOwner && !biasSumOwner);
}

}  // namespace

// RowProgramSelector.h: the selectors a row may declare, in the order selectProgram applies them.
// This table is the only statement of that order. A new selector is one entry here plus its arm in
// describeSelectedProgram; the catalog's PROGRAM_SELECTOR_OVERLAP report reads the same table.
const std::vector<RowProgramSelectorEntry>& rowProgramSelectors() {
  static const std::vector<RowProgramSelectorEntry> selectors = {
      {RowProgramSelector::COMPOSITE, "COMPOSITE", [](const KernelSpec& row) { return row.composite != nullptr; }},
      {RowProgramSelector::UPDATER, "UPDATER",
       [](const KernelSpec& row) { return row.updaterKind != OptimizerUpdaterKind::NONE; }},
      {RowProgramSelector::KV_CACHE, "KV_CACHE",
       [](const KernelSpec& row) { return row.kvCacheExpansion != KvCacheExpansion::NONE; }},
      {RowProgramSelector::KV_SCATTER_DYNAMIC, "KV_SCATTER_DYNAMIC",
       [](const KernelSpec& row) { return row.kvScatterDynamic; }},
      {RowProgramSelector::VISION_EMBEDDING_MERGE, "VISION_EMBEDDING_MERGE",
       [](const KernelSpec& row) { return row.visionEmbeddingMerge; }},
      {RowProgramSelector::TOKEN_SAMPLER, "TOKEN_SAMPLER",
       [](const KernelSpec& row) { return row.tokenSamplerExpansion != TokenSamplerExpansion::NONE; }},
      {RowProgramSelector::RECURRENT_SCAN, "RECURRENT_SCAN",
       [](const KernelSpec& row) { return row.recurrentScanExpansion != RecurrentScanExpansion::NONE; }},
      {RowProgramSelector::DENSE_RECURRENCE, "DENSE_RECURRENCE",
       [](const KernelSpec& row) { return row.denseRecurrenceExpansion != DenseRecurrenceExpansion::NONE; }},
      {RowProgramSelector::LINALG, "LINALG", [](const KernelSpec& row) { return row.linalgOp != LinalgOpKind::NONE; }},
      {RowProgramSelector::CTC, "CTC", [](const KernelSpec& row) { return row.ctcOp != CtcOpKind::NONE; }},
      {RowProgramSelector::SPATIAL_TRANSFORM, "SPATIAL_TRANSFORM",
       [](const KernelSpec& row) { return row.spatialTransformOp != SpatialTransformerKind::NONE; }},
      {RowProgramSelector::EINSUM, "EINSUM", [](const KernelSpec& row) { return row.einsumContraction; }},
      {RowProgramSelector::DROPOUT, "DROPOUT", [](const KernelSpec& row) { return isDropoutFamilyRow(&row); }},
      {RowProgramSelector::STOCHASTIC_BIAS_SUM, "STOCHASTIC_BIAS_SUM",
       [](const KernelSpec& row) { return row.stochasticBiasSum; }},
      {RowProgramSelector::SCATTER_UPDATE_TAD, "SCATTER_UPDATE_TAD",
       [](const KernelSpec& row) { return isScatterUpdateTadRow(&row); }},
      {RowProgramSelector::SCATTER_INDEX, "SCATTER_INDEX",
       [](const KernelSpec& row) { return isScatterIndexRow(&row); }},
  };
  return selectors;
}

std::vector<const RowProgramSelectorEntry*> declaredRowProgramSelectors(const KernelSpec& row) {
  std::vector<const RowProgramSelectorEntry*> declared;
  for (const RowProgramSelectorEntry& entry : rowProgramSelectors())
    if (entry.declares(row)) declared.push_back(&entry);
  return declared;
}

namespace {
LongType rowGraphElementsOf(const std::vector<LongType>& shape) {
  LongType total = 1;
  for (LongType dim : shape) total *= dim;
  return total;
}
}  // namespace

namespace {
// Node families describeRowGraph materializes, by the row's OWN declared
// KernelSpec properties -- never by comparing RowGraphNode::rowName against
// a literal.
enum class RowGraphNodeFamily { GEMM, REDUCE, ALIAS_RESHAPE, ROW_CALL, LOOP, STORE_AT, KEYED_FOLD };

// GEMM: the row is a plain GEMM whose iArgs are the GEMM flags -- the SAME decode
// MatmulContract.cpp's GEMM case uses (matmulGemmFlags): MatmulExpansion::GEMM
// and none of the argument conventions of its own (counted axes, operand lists,
// a bias, packed weights, a norm prologue, row dims, an einsum equation). The
// GEMM path below reads iArgs 0/1 as trans flags and the operands as equal-rank
// (batched) matrices, which is that contract and no other: tensormmul's iArgs
// are tensordot axes (moe_expert_ffn's 2,1,2,2,0,1 over [T,E,H] x [E,H,D]), so
// it and every other GEMM-expansion row with its own convention is a ROW_CALL
// running its own MATMUL program over its own operands.
// ALIAS_RESHAPE: the row's own coordinate remap is RESHAPE
// (KernelSpecOpTable.cpp's "reshape" row: layoutExpansion(LayoutExpansion::
// RESHAPE)) -- a C-order reinterpretation, never TRANSPOSE/PERMUTE (those
// fall through to ROW_CALL below, exactly as they already do today).
// REDUCE: the row's own category is REDUCTION -- a NECESSARY but not
// sufficient condition; call() (below) is where this node's resolved call
// (its own operand count, axis/keepDims iArgs/bArgs, and the row's own
// identity) actually asks the existing ReduceContract machinery
// (ReduceContract.h's describeReduceContractCore, reached through
// stagedReducePart's own dispatchSlot the same way stagedGemmPartFromCall
// already dispatches a GEMM node's row) whether THIS call can be described
// at all. Classification alone cannot decide that -- a REDUCTION-category
// row may still need more operands than a RowGraph node's single-stream
// call supplies (the 8 LEGACY_REDUCE3 identities' coequal (x, y) pair,
// ReduceContract.h's reduce3Pair doc) -- so this is a tentative, cheap,
// name-free pre-filter only; call() downgrades it to ROW_CALL, never a
// decline, when the real machinery cannot describe this node's call.
// Every other registered row -- the legacy scalar/pairwise/transform rows
// native's NDArray calls are ("add", "multiply", "divide", "mul_scalar",
// "add_scalar", "sqrt", "select", "gather", "scatter_add", "ones_as",
// "zeros_as", "subtract", ...), plus every TRANSPOSE/PERMUTE layout row --
// is ROW_CALL: a staged part running its own central program over its own
// operands (ADR-0156 4a). An unregistered rowName is also ROW_CALL; rowCallSlot
// (resolveRowCallShape, below) is the one place that rejects it, with its own
// reason, exactly as it already does for any row-call node today.
RowGraphNodeFamily classifyRowGraphNode(const std::string& rowName) {
  const KernelSpec* row = KernelSpecRegistry::getInstance().find(rowName);
  if (row == nullptr) return RowGraphNodeFamily::ROW_CALL;
  MatmulGemmFlags gemmFlags;
  if (matmulGemmFlags(row, nullptr, 0, nullptr, 0, gemmFlags)) return RowGraphNodeFamily::GEMM;
  // An alias is a C-order reinterpretation at the SAME dtype (its record takes its operand's type). A reinterpreting
  // RESHAPE row (bitcast, KernelSpec::layoutReinterpret: the bytes change dtype) is a ROW_CALL running its own
  // BUFFER_BYTES program (describeLayoutFamily / describeBitcastElementwise), so its result carries the row's own
  // dtype and a real output it writes is never reached through a converting copy. rowGraphScratchOrdinals
  // (RowGraph.cpp) reads the same predicate.
  if (row->layoutExpansion == LayoutExpansion::RESHAPE && !row->layoutReinterpret)
    return RowGraphNodeFamily::ALIAS_RESHAPE;
  if (row->category == KernelCategory::REDUCTION) return RowGraphNodeFamily::REDUCE;
  return RowGraphNodeFamily::ROW_CALL;
}

// Every row-call node's (generic rows, GEMM and REDUCE alike -- ADR-0156 4a)
// dispatch through the named row's own shape function: the ONE place a
// node's row is actually invoked to find its own result, shared across
// every family so a GEMM node's result shape (and later, in pass 2, its
// dispatched call descriptor) comes from the exact same resolution as every
// other row call, never a second, partial, hand-derived path.
bool resolveRowCallShape(const RowGraphNode& node, const std::vector<SlotOperand>& operands,
                         const RowGraphNodeArgs& resolved, SlotDescriptor& call,
                         std::vector<SlotOperand>& results, std::string& reason) {
  if (!rowCallSlot(node.rowName, resolved.iArgs, resolved.tArgs, resolved.bArgs, call, reason)) return false;
  // The call's traits at the node's own arity (OpTraitArity.h, the rule the DSP plan compilers apply
  // to a slot): a 3-operand ternary-elementwise call (Where cond ? x : y) is shape-static, whatever
  // its op's lower-arity form declares, and the call carries the resolved traits into pass 2.
  call.opTraits = ops::opTraitsAtArity(call.opTraits, static_cast<int>(operands.size()));
  if (!rowCallOutputs(call, operands, results, reason)) return false;
  // One result per node result: 1 + moreResults (ADR-0184 D2, the multi-result node).
  const size_t declared = 1 + node.moreResults.size();
  if (results.size() != declared) {
    reason = "a row-call node's row returns " + std::to_string(results.size()) + " results, the node declares " +
             std::to_string(declared) + " (RowGraphNode::moreResults)";
    return false;
  }
  return true;
}

// A RowGraphWalk.h Value: an operand's dense presentation plus the two
// encodings every staged part/combine already uses for it -- `role`, the
// EXTENDED-INDEX a staged part's own operand list reads it through: a real
// input's own index when `ordinal < 0` and `role < realInputs`, a scratch
// ordinal past that (matmulScratchEncode), or (ADR-0156 v3) a real output
// index past EVERY scratch ordinal (matmulRealOutputEncode) when a NODE
// operand names a producer bound to one of the row's own real outputs --
// RowGraphWalk.h records that producer's result either way (RowGraph.h's
// RowValue::Kind::NODE doc: "an earlier node's own (single) result", full
// stop), so a later node may read it exactly like any scratch-bound one.
// `ordinal`, its plan-owned scratch slot, stays -1 for a real input AND for
// a node that itself writes a real output (RowGraph.h's
// rowGraphScratchOrdinals gives such a node no ordinal; `role`'s real-output
// encoding is how a later NODE operand still finds it).
struct RowGraphOperandValue {
  SlotOperand operand;
  int role = -1;
  int ordinal = -1;
};

// Pass 1's per-node record, collected by RowGraphLoweringPolicy::call as
// walkRowGraph runs once in declared order; pass 2 (describeRowGraph's own
// loop, below) materializes every record into a `d.matmulParts` or
// `d.matmulCombines` entry without re-resolving anything.
struct RowGraphNodeRecord {
  RowGraphNodeFamily family = RowGraphNodeFamily::ROW_CALL;
  std::vector<SlotOperand> operands;
  std::vector<int> roles;
  std::vector<LongType> iArgs;
  std::vector<double> tArgs;
  std::vector<bool> bArgs;
  // GEMM only (ADR-0204 (f)): the real input whose element 0 is the node's alpha, read at run time; -1 for a
  // literal or parent-argument alpha. Pass 2 attaches it after the rebase (attachInputScalarAlpha).
  int alphaInput = -1;
  std::vector<LongType> shape;
  DataType type = DataType::UNKNOWN;
  // ALIAS_RESHAPE only: true for a pure scratch-to-scratch reinterpretation
  // (shares its source's own ordinal, no part/combine of its own); false
  // for a real input's, or a scratch source bound for a real output's,
  // dense copy (stagedRealInputCopy), which always runs its own combine.
  bool aliasNode = false;
  bool sourceIsRealInput = false;
  int sourceRole = -1;
  // ── The three ADR-0184 building blocks (U7 rowgraph-loop). Each carries
  // what pass 2 materializes; `family` above selects the materializer. ──
  // LOOP: the node's OWN body (owned, RowGraph.h), its carried/ordinal
  // ordinals, and the resolved trip bounds. Pass 2 lowers the body ONCE
  // through the lane's LOOP token (Emitter::loop / TensorOp::LOOP), the
  // carried state as the token's own carried values -- never per-round host
  // dispatch (the reference policy does that; the harness's self-proving
  // replay is its own path).
  RowGraph loopBody;
  int carriedInputs = 0;
  int carriedOutputs = 0;
  int ordinalInput = -1;
  LongType trips = 0;
  LongType maxTrips = 0;
  // STORE_AT: the resolved coordinates of the real output's element this
  // node writes (the walk already bounds-checked them against the output's
  // own shape). Pass 2 lowers the write through the staged part's own
  // output-write tail -- the same narrowing the native store performs.
  // When `storeUsesOrdinal` is true (ADR-0205), `storeSliceAxis` names the
  // slice axis bound to the enclosing LOOP's round ordinal.
  std::vector<LongType> storeCoords;
  int storeSliceAxis = -1;
  bool storeUsesOrdinal = false;
  // KEYED_FOLD: the resolved class count and key axis; the operands carry
  // {values, keys}. Option (S) (ADR-0204 (a)): pass 1 yields DOUBLE
  // (matching ReferenceLaneHarness.cpp), and pass 2 lowers rank-1
  // {values, keys} with keyAxis 0 onto the segment-SUM ScatterIndexProgram
  // with SegmentKeyDomain::DROP_OUTSIDE (multi-rank declines honestly).
  LongType keyClassCount = 0;
  LongType keyAxis = 0;
  // ADR-0184 D2: a multi-result node's results 1..R-1, each one's shape and type (result 0's are `shape` and
  // `type` above). Empty for every single-result node.
  std::vector<std::vector<LongType>> moreShapes;
  std::vector<DataType> moreTypes;
};

// The ONE implementation of RowGraph operand/argument resolution
// (RowGraphWalk.h's Policy contract), shared with the reference harness's
// NativeReplayPolicy: `shapeOf`/`outputShape`/`input` read straight off
// already-resolved values and the slot's own declared shapes, so every
// ArgBinding::SHAPE binding (a product over [loAxis,hiAxis), or every dim
// for an allDims/dimsOfOutput binding) resolves identically here and in the
// walker that calls them -- describeRowGraph keeps no resolveIntArg/
// appendIntArgs/namedShape of its own.
struct RowGraphLoweringPolicy {
  using Value = RowGraphOperandValue;
  const SlotDescriptor& s;
  RowDispatch& d;
  const KernelSpec* row;
  const std::vector<int>& scratchOrdinal;
  const size_t realInputs;
  // Fixed before any node's call (rowGraphScratchOrdinals runs once, before
  // the walk): the row's own total scratch-ordinal count, past which
  // `finish()` below encodes a real-output role (matmulRealOutputEncode,
  // RowDispatch.h) -- ADR-0156 v3.
  const size_t scratchCount;
  std::vector<SlotDescriptor>& nodeCalls;
  std::vector<RowGraphNodeRecord>& records;
  // A LOOP body's walk (U7 rowgraph-loop): the value each body real input is bound to -- the carried state's
  // scratch, the parent-passed values, the round ordinal's scratch (RowGraph.h's LOOP doc) -- instead of the
  // slot's own inputs. Null for the row's own graph. An entry with role -1 is bound to nothing.
  const std::vector<RowGraphOperandValue>* bound = nullptr;
  // ADR-0184 D2: the scratch ordinal of each multi-result node's result k >= 1 ([node][k - 1], -1 for a real
  // output; rowGraphMoreResultScratchOrdinals). Null only for a walk that reaches no multi-result node.
  const std::vector<std::vector<int>>* moreScratchOrdinal = nullptr;

  std::string label(size_t i, const RowGraphNode& node, const std::string& reason) const {
    return row->name + " node " + std::to_string(i) + " (" + node.rowName + "): " + reason;
  }

  bool input(int index, bool /*liftRank*/, Value& out, std::string& why) {
    if (bound != nullptr) {
      if (index < 0 || static_cast<size_t>(index) >= bound->size() || (*bound)[static_cast<size_t>(index)].role < 0) {
        why = "a LOOP body reads a real input its node binds no value to";
        return false;
      }
      out = (*bound)[static_cast<size_t>(index)];
      return true;
    }
    if (index < 0 || static_cast<size_t>(index) >= s.inputs.size()) {
      why = "an operand has no value yet";
      return false;
    }
    out.operand = s.inputs[static_cast<size_t>(index)];
    out.role = index;
    out.ordinal = -1;
    return true;
  }
  bool shapeOf(const Value& value, std::vector<LongType>& shape, std::string& why) {
    shape = value.operand.shape;
    return true;
  }
  bool outputShape(int output, std::vector<LongType>& shape, std::string& why) {
    if (bound != nullptr) {
      // A body's real outputs are its next carried state, held in scratch (describeRowGraphNodes rebinds them
      // to node results), never one of the slot's declared outputs.
      why = "a LOOP body names a real output's declared shape, which its rounds do not hold";
      return false;
    }
    if (output < 0 || static_cast<size_t>(output) >= s.outputs.size()) {
      why = "names a real output the slot does not wire";
      return false;
    }
    shape = s.outputs[static_cast<size_t>(output)].shape;
    return true;
  }

  // The shared tail every family below finishes through: a node writing a
  // real output must match that output's own declared shape, and (ADR-0156
  // v3) `result` is populated too -- a read of that SAME real output, at
  // its own declared type, so a later node's NODE operand naming this one
  // (RowGraphWalk.h now records it either way) observes the identical
  // value a real OUTPUT-kind read of it already would. No scratch ordinal:
  // rowGraphScratchOrdinals (RowGraph.h) still gives such a node none, and
  // `result.role`'s real-output encoding (matmulRealOutputEncode,
  // RowDispatch.h) is never confused with one -- it is checked before
  // every matmulOperandIsScratch read, past `scratchCount`. A node writing
  // scratch takes the ordinal rowGraphScratchOrdinals already assigned it
  // (the SAME ordinal a pure alias shares with its source node).
  bool finish(size_t i, int realOutput, const std::vector<LongType>& shape, DataType type, Value& result,
              std::string& why) const {
    return finishAt(realOutput, scratchOrdinal[i], shape, type, result, why);
  }
  // finish() for one result: its real output, or scratch ordinal `ordinal` (a node's own, or -- ADR-0184 D2 --
  // a multi-result node's later result's).
  bool finishAt(int realOutput, int ordinal, const std::vector<LongType>& shape, DataType type, Value& result,
                std::string& why) const {
    if (realOutput >= 0) {
      if (static_cast<size_t>(realOutput) >= s.outputs.size() ||
          s.outputs[static_cast<size_t>(realOutput)].shape != shape) {
        why = "the row's result shape is not its real output's";
        return false;
      }
      result.operand = s.outputs[static_cast<size_t>(realOutput)];
      result.ordinal = -1;
      result.role = matmulRealOutputEncode(realOutput, realInputs, scratchCount);
      return true;
    }
    result.operand = matmulScratchOperand(shape, type);
    result.ordinal = ordinal;
    result.role = matmulScratchEncode(ordinal, realInputs);
    return true;
  }

  bool call(size_t i, const RowGraphNode& node, const std::vector<Value>& operands, const RowGraphNodeArgs& resolved,
            int realOutput, Value& result, std::string& why) {
    RowGraphNodeRecord rec;
    rec.family = classifyRowGraphNode(node.rowName);
    rec.iArgs = resolved.iArgs;
    rec.tArgs = resolved.tArgs;
    rec.bArgs = resolved.bArgs;
    // ADR-0204 (f): a run-time input scalar tArg lowers only as a GEMM node's alpha (tArg 0), attached in pass 2 as
    // the part's device-read epilogue parameter (attachInputScalarAlpha). Anywhere else the node would run with
    // tArgInput's placeholder, so it declines.
    if (resolved.readsTArgInput()) {
      for (size_t k = 1; k < resolved.tArgInputs.size(); ++k)
        if (resolved.tArgInputs[k] >= 0) {
          why = "a run-time input scalar binds tArg " + std::to_string(k) +
                "; only a GEMM node's alpha (tArg 0) reads one (ADR-0204)";
          return false;
        }
      if (rec.family != RowGraphNodeFamily::GEMM) {
        why = "a run-time input scalar tArg lowers only as a GEMM node's alpha (ADR-0204)";
        return false;
      }
      rec.alphaInput = resolved.tArgInput(0);
    }
    rec.operands.reserve(operands.size());
    rec.roles.reserve(operands.size());
    for (const Value& v : operands) {
      rec.operands.push_back(v.operand);
      rec.roles.push_back(v.role);
    }
    std::vector<LongType> shape;
    DataType type = DataType::UNKNOWN;
    if (rec.family == RowGraphNodeFamily::GEMM) {
      if (operands.size() != 2 || resolved.iArgs.size() < 2) {
        why = "a matmul node needs 2 operands and 2 trans iArgs";
        return false;
      }
      const std::vector<LongType>& left = operands[0].operand.shape;
      const std::vector<LongType>& right = operands[1].operand.shape;
      // A batched GEMM's operands share their leading batch axes; the trans
      // flags apply to the trailing two (the matmul row's own contract).
      if (left.size() < 2 || left.size() != right.size()) {
        why = "GEMM operands are not matrices, or batches of matrices of one rank";
        return false;
      }
      const size_t batchAxes = left.size() - 2;
      for (size_t axis = 0; axis < batchAxes; ++axis)
        if (left[axis] != right[axis]) {
          why = "GEMM operands' batch axes differ";
          return false;
        }
      // The GEMM's own result shape -- including transOut's effect on which
      // axis comes out M vs N, and the contraction-dimension check -- comes
      // from the "matmul" row's own shape function, never hand-derived from
      // transLeft/transRight alone (that would silently ignore transOut).
      std::vector<SlotOperand> results;
      if (!resolveRowCallShape(node, rec.operands, resolved, nodeCalls[i], results, why)) return false;
      shape = results[0].shape;
      type = results[0].type;
    } else if (rec.family == RowGraphNodeFamily::REDUCE && operands.size() == 1 && !resolved.iArgs.empty() &&
               !resolved.bArgs.empty()) {
      // A single-stream call with an axis iArg and a keepDims bArg is the
      // shape every staged REDUCE part (stagedReducePart, pass 2 below)
      // needs; a REDUCTION-category row this node's call cannot supply
      // that to (a LEGACY_REDUCE3 identity's coequal (x, y) pair) falls
      // through to the shared ROW_CALL tail below instead, never a hard
      // reject -- classifyRowGraphNode's own doc.
      std::vector<SlotOperand> results;
      if (!resolveRowCallShape(node, rec.operands, resolved, nodeCalls[i], results, why)) return false;
      shape = results[0].shape;
      type = results[0].type;
    } else if (rec.family == RowGraphNodeFamily::ALIAS_RESHAPE) {
      // The reshape row's C-order reinterpretation: an earlier node's dense
      // scratch is aliased at the target shape; a real input (or a scratch
      // source bound for a real output) is copied in its own logical C
      // order (stagedRealInputCopy, pass 2 below).
      // The node must bind its target dims; the dims themselves may be none. A
      // rank-0 target (ArgBinding::dimsOfOutput of a scalar real output:
      // kMatmulBpBpEpsScalarVectorGraph's dEps) resolves to zero iArgs.
      if (operands.size() != 1 || node.iArgs.empty()) {
        why = "a reshape node needs 1 operand and its target dims";
        return false;
      }
      // An F-order reshape (the row's -102 order flag) reinterprets in F order: not this alias.
      if (!resolved.iArgs.empty() && resolved.iArgs.front() == -static_cast<LongType>('f')) {
        why = "an F-order reshape is not a C-order reinterpretation";
        return false;
      }
      // The target shape is the reshape row's own shape function's result -- its -1 sentinel, its
      // 0 (copy the input's extent) and its order flag resolved by the row, never read off the iArgs.
      std::vector<SlotOperand> results;
      if (!resolveRowCallShape(node, rec.operands, resolved, nodeCalls[i], results, why)) return false;
      shape = results[0].shape;
      if (rowGraphElementsOf(shape) != rowGraphElementsOf(operands[0].operand.shape)) {
        why = "the target shape does not hold the operand's elements";
        return false;
      }
      rec.sourceIsRealInput = operands[0].ordinal < 0;
      rec.sourceRole = rec.sourceIsRealInput ? operands[0].role : operands[0].ordinal;
      // A pure alias shares its source's ordinal (rowGraphScratchOrdinals gives it the same one). A reshape
      // of a scratch value it does NOT share an ordinal with -- a LOOP body's INPUT bound to carried or
      // parent scratch, which rowGraphScratchOrdinals cannot see through -- is a copy into its own ordinal.
      rec.aliasNode = !rec.sourceIsRealInput && realOutput < 0 && scratchOrdinal[i] == operands[0].ordinal;
      type = operands[0].operand.type;
    } else {
      // ADR-0156 4a: any other registered row -- the legacy scalar/
      // pairwise/transform rows native's NDArray calls are included -- is
      // called as a staged part running its own central program, its
      // result shape from the row's own shape function, rounded to its own
      // storage exactly as native materializes that call's NDArray. Also
      // reached by a REDUCTION-category row whose call the REDUCE branch
      // above declined to shape (classifyRowGraphNode's tentative
      // classification, downgraded here): shape resolution is already
      // identical either way (resolveRowCallShape), so this is the one
      // place `rec.family` itself is corrected before pass 2 reads it.
      if (rec.family == RowGraphNodeFamily::REDUCE) rec.family = RowGraphNodeFamily::ROW_CALL;
      std::vector<SlotOperand> results;
      if (!resolveRowCallShape(node, rec.operands, resolved, nodeCalls[i], results, why)) return false;
      shape = results[0].shape;
      type = results[0].type;
    }
    rec.shape = shape;
    rec.type = type;
    if (!finish(i, realOutput, shape, type, result, why)) return false;
    foldValues(node, rec, result);
    records[i] = std::move(rec);
    return true;
  }

  // ADR-0184 D2, the multi-result node: ONE row call returning 1 + moreResults results, each finished exactly as
  // a single result is -- its real output, or its own scratch ordinal (result 0 the node's, result k
  // moreScratchOrdinal's). Pass 2 materializes it as one row-call part writing every result. A GEMM or reshape row
  // returns one result, so naming more is a typed decline, never a partial call.
  bool callResults(size_t i, const RowGraphNode& node, const std::vector<Value>& operands,
                   const RowGraphNodeArgs& resolved, const std::vector<int>& realOutputs, std::vector<Value>& results,
                   std::string& why) {
    RowGraphNodeRecord rec;
    rec.family = classifyRowGraphNode(node.rowName);
    if (rec.family == RowGraphNodeFamily::GEMM || rec.family == RowGraphNodeFamily::ALIAS_RESHAPE) {
      why = std::string("a multi-result node calls a ") +
            (rec.family == RowGraphNodeFamily::GEMM ? "GEMM" : "reshape") + " row, which returns one result";
      return false;
    }
    rec.family = RowGraphNodeFamily::ROW_CALL;
    rec.iArgs = resolved.iArgs;
    rec.tArgs = resolved.tArgs;
    rec.bArgs = resolved.bArgs;
    rec.operands.reserve(operands.size());
    rec.roles.reserve(operands.size());
    for (const Value& v : operands) {
      rec.operands.push_back(v.operand);
      rec.roles.push_back(v.role);
    }
    std::vector<SlotOperand> shapes;
    if (!resolveRowCallShape(node, rec.operands, resolved, nodeCalls[i], shapes, why)) return false;
    if (shapes.size() != realOutputs.size()) {
      why = "the row returns " + std::to_string(shapes.size()) + " results, the node declares " +
            std::to_string(realOutputs.size());
      return false;
    }
    rec.shape = shapes[0].shape;
    rec.type = shapes[0].type;
    results.assign(shapes.size(), Value{});
    if (!finish(i, realOutputs[0], rec.shape, rec.type, results[0], why)) return false;
    for (size_t k = 1; k < shapes.size(); ++k) {
      const int ordinal = moreScratchOrdinal != nullptr && i < moreScratchOrdinal->size() &&
                                  k - 1 < (*moreScratchOrdinal)[i].size()
                              ? (*moreScratchOrdinal)[i][k - 1]
                              : -1;
      if (realOutputs[k] < 0 && ordinal < 0) {
        why = "result " + std::to_string(k) + " of a multi-result node holds no scratch ordinal";
        return false;
      }
      if (!finishAt(realOutputs[k], ordinal, shapes[k].shape, shapes[k].type, results[k], why)) return false;
      rec.moreShapes.push_back(shapes[k].shape);
      rec.moreTypes.push_back(shapes[k].type);
    }
    records[i] = std::move(rec);
    return true;
  }

  // Plan-time constant folding (U7 rowgraph-loop, ADR-0184 decision 3): a node's value joins the description
  // (SlotOperand::valuesKnown, the field a described constant already uses) when it follows from what the
  // description holds -- a shape-metadata row's value is its operand's static shape, resolved by the row's own
  // ShapeMetadataContract; a row over operands whose values are all known is evaluated on those values by the
  // reference lanes. Both go through foldOnReferenceLane, on the reference lanes' own device: host arithmetic on
  // described values, no array, no device, and no lane's device facts deciding it. A later node whose result shape
  // depends on operand values (range, fill) then has them (rowCallOutputs), and its staged part is described over
  // them. Only results of at most SD_MAX_RANK elements -- the size of a shape descriptor -- fold: a fold never
  // turns a tensor's data into described constants. The node's own part still runs on the lane; a value that does
  // not fold stays unknown, exactly as before.
  void foldValues(const RowGraphNode& node, const RowGraphNodeRecord& rec, Value& result) const {
    const LongType elements = rowGraphElementsOf(rec.shape);
    if (elements < 1 || elements > SD_MAX_RANK) return;
    if (rec.family == RowGraphNodeFamily::ALIAS_RESHAPE) {
      // A C-order reinterpretation holds its source's values in the same order.
      const SlotOperand& source = rec.operands.front();
      if (source.valuesKnown && static_cast<LongType>(source.values.size()) == elements) {
        result.operand.valuesKnown = true;
        result.operand.values = source.values;
      }
      return;
    }
    if (rec.family != RowGraphNodeFamily::ROW_CALL) return;
    const KernelSpec* called = KernelSpecRegistry::getInstance().find(node.rowName);
    if (called != nullptr && called->category == KernelCategory::CONSTANT_GENERATION &&
        metaConstantGenExpansion(called) == ConstantGenExpansion::RNG)
      return;
    const bool shapeMetadata = called != nullptr && metaConstantGenExpansion(called) == ConstantGenExpansion::IOTA &&
                               isConstantGenIotaShapeMetadata(metaConstantGenIotaKind(called));
    bool allKnown = !rec.operands.empty();
    for (const SlotOperand& operand : rec.operands)
      allKnown = allKnown && operand.valuesKnown && static_cast<LongType>(operand.values.size()) == operand.elements();
    if (!shapeMetadata && !allKnown) return;
    std::string why;
    SlotDescriptor call;
    if (!rowCallDescriptor(s.device, node, rec.iArgs, rec.tArgs, rec.bArgs, rec.operands, {result.operand}, call, why))
      return;
    std::vector<std::vector<double>> outputs;
    if (!reference::foldOnReferenceLane(call, outputs).empty() || outputs.size() != 1 ||
        static_cast<LongType>(outputs.front().size()) != elements)
      return;
    result.operand.valuesKnown = true;
    result.operand.values = std::move(outputs.front());
  }

  // ── The three building blocks' lowering hooks (U7 rowgraph-loop). Each
  // validates what pass 2 materializes and records the node; the walk has
  // already resolved the plan-time data (trips, coordinates, arity). ──

  bool loop(size_t i, const RowGraphNode& node, const RowGraph& body, const SlotDescriptor& /*call*/,
            const std::vector<Value>& operands, int carriedInputs, int carriedOutputs, int ordinalInput,
            LongType trips, LongType maxTrips, Value& result, std::string& why) {
    RowGraphNodeRecord rec;
    rec.family = RowGraphNodeFamily::LOOP;
    rec.loopBody = body;
    rec.carriedInputs = carriedInputs;
    rec.carriedOutputs = carriedOutputs;
    rec.ordinalInput = ordinalInput;
    rec.trips = trips;
    rec.maxTrips = maxTrips;
    rec.operands.reserve(operands.size());
    rec.roles.reserve(operands.size());
    for (const Value& v : operands) {
      rec.operands.push_back(v.operand);
      rec.roles.push_back(v.role);
    }
    // The node's result is the final carried state's FIRST value (the
    // reference hook's carried.front(), RowGraph.h's LOOP doc): each round's
    // output k feeds the next round's carried input k at the same shape and
    // type (pass 2 checks that), so the result mirrors carried seed 0.
    if (operands.empty() || carriedInputs < 1) {
      why = "a LOOP node carries no value";
      return false;
    }
    const Value& seed = operands[0];
    rec.shape = seed.operand.shape;
    rec.type = seed.operand.type;
    if (!finish(i, node.result.kind == RowValue::Kind::OUTPUT ? node.result.index : -1, rec.shape, rec.type, result,
                why))
      return false;
    records[i] = std::move(rec);
    return true;
  }

  bool storeAt(size_t i, const RowGraphNode& node, const Value& value, const std::vector<LongType>& coords,
               int realOutput, Value& written, std::string& why) {
    if (realOutput < 0 || static_cast<size_t>(realOutput) >= s.outputs.size()) {
      why = "names a real output the slot does not wire";
      return false;
    }
    RowGraphNodeRecord rec;
    rec.family = RowGraphNodeFamily::STORE_AT;
    rec.storeCoords = coords;
    rec.operands.push_back(value.operand);
    rec.roles.push_back(value.role);
    rec.shape = s.outputs[static_cast<size_t>(realOutput)].shape;
    rec.type = s.outputs[static_cast<size_t>(realOutput)].type;
    const std::vector<LongType> shape = rec.shape;
    const DataType type = rec.type;
    records[i] = std::move(rec);
    // The store's value is its real output, read by a later node exactly as a CALL's real-output result is.
    return finishAt(realOutput, -1, shape, type, written, why);
  }

  bool storeSliceAt(size_t i, const RowGraphNode& node, const Value& value, const std::vector<LongType>& coords,
                    int sliceAxis, int realOutput, Value& written, std::string& why) {
    (void)node;
    if (realOutput < 0 || static_cast<size_t>(realOutput) >= s.outputs.size()) {
      why = "names a real output the slot does not wire";
      return false;
    }
    const SlotOperand& target = s.outputs[static_cast<size_t>(realOutput)];
    if (coords.size() != target.shape.size()) {
      why = "a STORE_AT node's coordinates do not match the output's rank";
      return false;
    }
    if (!rowGraphSliceMatchesOutput(value.operand.shape, target.shape, sliceAxis)) {
      why = "a slice STORE_AT node's value shape does not match the output's slice on the ordinal axis";
      return false;
    }
    for (size_t a = 0; a < coords.size(); ++a) {
      if (static_cast<int>(a) != sliceAxis && coords[a] != 0) {
        why = "a slice STORE_AT node's non-ordinal coordinate must be 0 (full extent on every other axis)";
        return false;
      }
    }
    RowGraphNodeRecord rec;
    rec.family = RowGraphNodeFamily::STORE_AT;
    rec.storeCoords = coords;
    rec.storeSliceAxis = sliceAxis;
    rec.storeUsesOrdinal = true;
    rec.operands.push_back(value.operand);
    rec.roles.push_back(value.role);
    rec.shape = target.shape;
    rec.type = target.type;
    records[i] = std::move(rec);
    return finishAt(realOutput, -1, target.shape, target.type, written, why);
  }

  bool parentSliceOutput(int realOutput, Value& out, std::string& why) const {
    if (realOutput < 0 || static_cast<size_t>(realOutput) >= s.outputs.size()) {
      why = "names a real output the slot does not wire";
      return false;
    }
    out.operand = s.outputs[static_cast<size_t>(realOutput)];
    out.role = matmulRealOutputEncode(realOutput, realInputs, scratchCount);
    out.ordinal = -1;
    return true;
  }

  bool keyedFold(size_t i, const RowGraphNode& node, const std::vector<Value>& operands,
                 const RowGraphNodeArgs& resolved, Value& result, std::string& why) {
    if (operands.size() < 2 || resolved.iArgs.size() < 2) {
      why = "a KEYED_FOLD node needs its values, keys, class count and key axis";
      return false;
    }
    RowGraphNodeRecord rec;
    rec.family = RowGraphNodeFamily::KEYED_FOLD;
    rec.operands.reserve(operands.size());
    rec.roles.reserve(operands.size());
    for (const Value& v : operands) {
      rec.operands.push_back(v.operand);
      rec.roles.push_back(v.role);
    }
    rec.keyClassCount = resolved.iArgs[0];
    rec.keyAxis = resolved.iArgs[1];
    // The result: the values' shape with the folded (last) axis replaced by
    // the class count -- the row the caller then reshapes (RowGraph.h). The
    // values' last extent must match the key stream's key-axis extent (the
    // reference hook's own exactness rule).
    const std::vector<LongType>& values = operands.front().operand.shape;
    const std::vector<LongType>& keys = operands.back().operand.shape;
    if (values.empty() || keys.empty() || rec.keyAxis < 0 ||
        static_cast<size_t>(rec.keyAxis) >= keys.size() ||
        values.back() != keys[static_cast<size_t>(rec.keyAxis)]) {
      why = "a KEYED_FOLD node's values' last extent does not match its key stream";
      return false;
    }
    rec.shape = values;
    rec.shape.pop_back();
    rec.shape.push_back(rec.keyClassCount);
    // ADR-0204 (a) Option (S): the accumulator ReferenceLaneHarness.cpp's hook folds in, which is the result's type --
    // DOUBLE, which callers narrow through a cast node, or the one iArgs[2] states for values already of that type.
    rec.type = DataType::DOUBLE;
    if (operands.size() == 2 && resolved.iArgs.size() > 2) {
      rec.type = static_cast<DataType>(resolved.iArgs[2]);
      if (!rowGraphKeyedFoldAccumulator(rec.type)) {
        why = "a KEYED_FOLD node accumulates in DOUBLE, FLOAT32 or INT64, not " + DataTypeUtils::asString(rec.type);
        return false;
      }
      if (operands.front().operand.type != rec.type) {
        why = "a KEYED_FOLD node stating its accumulator (" + DataTypeUtils::asString(rec.type) +
              ") folds values of that type, not " + DataTypeUtils::asString(operands.front().operand.type);
        return false;
      }
    }
    if (!finish(i, node.result.kind == RowValue::Kind::OUTPUT ? node.result.index : -1, rec.shape, rec.type, result,
                why))
      return false;
    records[i] = std::move(rec);
    return true;
  }

  // INPUT_SCALAR on the lowering side: the describe-time lowering has no
  // run-time scalar to read -- the value exists only when the lane executes.
  // The honest answer is the typed decline (the walk names the missing
  // primitive on a policy without this hook; one WITH the hook states what it
  // needs): this policy does not lower a data-dependent trip count yet, so it
  // declines the call rather than fabricating a constant. Native runs the
  // row, exactly as any other declined graph does.
  bool scalarInput(int index, LongType& value, std::string& why) {
    (void)index;
    (void)value;
    why = "the describe-time lowering reads no run-time input scalar (a data-dependent trip count needs a "
          "runtime-scalar staged part, which this lowering does not build yet)";
    return false;
  }

  // ADR-0204 (f): a GEMM node's run-time alpha. The walk carries the placeholder 1.0, so the node's call dispatches
  // as the plain GEMM (matmulGemmProgram's alpha 1 is the identity epilogue); pass 2 attaches the input as the
  // part's device-read epilogue parameter (attachInputScalarAlpha). The element itself is never read here. call()
  // declines the binding on any node but a GEMM's tArg 0.
  bool tArgInput(int index, double& value, std::string& why) {
    if (bound != nullptr) {
      why = "a LOOP body's tArg reads a run-time input scalar, which the body lowering does not bind";
      return false;
    }
    if (index < 0 || static_cast<size_t>(index) >= s.inputs.size()) {
      why = "a run-time tArg names a real input the slot does not wire";
      return false;
    }
    const SlotOperand& operand = s.inputs[static_cast<size_t>(index)];
    if (!elementTypeInfo(operand.type).isFloat() && operand.type != DataType::INT64) {
      why = "a run-time tArg names an input that is neither floating nor INT64";
      return false;
    }
    if (operand.elements() != 1) {
      why = "a run-time tArg names an input holding " + std::to_string(operand.elements()) + " elements, not one";
      return false;
    }
    value = 1.0;
    return true;
  }
};
}  // namespace

// ADR-0156 composite-row-program, v3: the ONE generic materializer every row
// with a RowGraph (KernelSpec::composite) lowers through, whatever its
// category (selectProgram routes it here first). Each node names an
// EXISTING row (RowGraphNode::rowName); describeRowGraph classifies it by
// that row's own declared KernelSpec properties (classifyRowGraphNode,
// above), never by comparing rowName against a literal: a GEMM part
// (a plain GEMM row, matmulGemmFlags, via stagedGemmPartFromCall/
// rebaseStagedGemmPart, batched when its operands carry leading batch
// axes), a REDUCE part (category == KernelCategory::REDUCTION and
// dispatchSlot's own ReduceContract machinery can describe this node's
// resolved call, via stagedReducePart/rebaseStagedReducePart -- dispatched
// through the node's OWN row identity, e.g. "reduce_max", never a fixed
// "reduce_sum" proxy; a REDUCTION row whose contract does not resolve this
// way falls back to a row-call part instead, the same generic path any
// other row uses), an alias/copy
// (layoutExpansion == LayoutExpansion::RESHAPE -- a scratch alias, or a
// dense copy combine for a real input or a scratch source into either
// scratch or a real output), and every other row -- the legacy scalar/
// pairwise/transform rows native's NDArray calls are ("add", "multiply",
// "divide", "mul_scalar", "add_scalar", "sqrt", "select", "gather",
// "scatter_add", ...), plus every TRANSPOSE/PERMUTE layout row -- as a
// row-call part (stagedRowCallPart: the row's own central program over its
// own operands, mapped onto parent roles by RowDispatch::partInputRoles --
// ADR-0156 4a/4b). A row-call part rounds its result to its own storage,
// and that storage is exactly what its scratch ordinal is declared and
// allocated at (matmulScratchTypes below), so each node materializes
// exactly as the native NDArray it mirrors; no node's arithmetic, rounding
// or broadcast is restated here.
//
// Any node -- GEMM, REDUCE, alias/copy or row-call -- may write a real
// output directly (MatmulAddressing::outputIndex, a REDUCE part's included
// / MatmulScratchCombine::output's own >= 0 real-output encoding: the SAME
// kind-agnostic fields a staged part of any kind already carries). There is
// no "must write to an intermediate" rule left, and so no trailing identity
// `mul_scalar(x, 1.0)` relay node is ever needed just to cross one -- not
// even when a LATER node reads that SAME value again: a node bound to a
// real output still holds no scratch ordinal (rowGraphScratchOrdinals,
// RowGraph.h unchanged), but a later node's NODE operand naming it reads
// that real output directly instead (RowGraphOperandValue's own doc, just
// above; matmulRealOutputEncode, RowDispatch.h). kDoraMatmulBackwardGraph's
// gradDirection (impl/RowGraph.cpp) is the canonical example: node 19's
// result IS real output 1 AND is read again, by name, by two later GEMM
// nodes -- no relay between them.
//
// `graph.nodes` is declared in dependency order (RowGraph.h): walkRowGraph
// (RowGraphWalk.h) runs once, in that order, resolving every node's
// operands and ArgBindings through RowGraphLoweringPolicy (the ONE
// implementation of that resolution, shared with the reference harness's
// NativeReplayPolicy) and classifying/validating/shape-inferring each node
// into a per-node RowGraphNodeRecord (pass 1, folded into the walk); a
// second pass then materializes every record but a pure scratch alias into
// a `d.matmulParts` or `d.matmulCombines` entry, in that same order. The
// row's own execution order (`d.matmulSequence`) is this identical declared
// order, encoded per-kind the way RowDispatch.h requires -- left empty
// exactly when it already equals the default "every part, then every
// combine" order.
namespace {
// ── U7 rowgraph-loop (ADR-0184 decision 3): a LOOP node lowers to a repeated stage range ──
// The body's nodes materialize ONCE, as ordinary staged parts, and RowDispatch::matmulLoops names their
// step range and trip count; a stage-loop lane repeats the range (KernelStages::loops, stageLaunchOrder), so
// no module grows with the trip count. Every round binds the same scratch: the carried state lives in its own
// ordinals, each round's next state in the body's own node scratch, and the body's LAST steps copy it back
// (identity row calls, exact at every storage type). The round ordinal (RowGraph.h's LOOP doc: an INT64
// [1]-element value) is carried on the device the same way -- zeros_as seeds it, add advances it -- so no
// round writes anything from the host and a captured graph replays every round unchanged.
//
// One LOOP node's plan, made before any node is walked: scratch ordinals are row-wide, and a real-output
// role is encoded past EVERY ordinal (matmulRealOutputEncode), so the body's ordinals must be counted before
// the parent's walk encodes one.
struct RowGraphLoopLowering {
  bool isLoop = false;
  // The node's body with each real output rebound to the result of the node that writes it (a body's real
  // outputs are its next carried state, never the slot's outputs) and realOutputs 0.
  RowGraph body;
  // outputNodes[k]: the body node that writes body real output k.
  std::vector<int> outputNodes;
  // The body's own node ordinals, in the row's numbering.
  std::vector<int> bodyScratch;
  // The carried state's ordinals. carried[0] is the LOOP node's own ordinal when its result is a NODE value
  // (that value IS the final carried state 0).
  std::vector<int> carried;
  // The round ordinal, the constant 1 that advances it, and the advanced ordinal (-1 when the body reads
  // no ordinal).
  int ordinal = -1;
  int one = -1;
  int ordinalNext = -1;
  // One plan per body node (a nested LOOP's).
  std::vector<RowGraphLoopLowering> nested;
  // ADR-0184 D2: outputResults[k], which result of body node outputNodes[k] is body real output k (0 for a
  // single-result writer); bodyMoreScratch, the body's multi-result nodes' later results' ordinals in the row's
  // numbering ([node][k - 1], -1 for none).
  std::vector<int> outputResults;
  std::vector<std::vector<int>> bodyMoreScratch;
  // ADR-0205: parent real output indices written via slice STORE_AT inside this loop body.
  std::vector<int> sliceStoreOutputs;
};

std::string planRowGraphLoops(const RowGraph& graph, const std::vector<int>& ordinals, int& nextScratch,
                              std::vector<RowGraphLoopLowering>& plans, int parentRealOutputs) {
  plans.assign(graph.nodes.size(), RowGraphLoopLowering{});
  for (size_t i = 0; i < graph.nodes.size(); ++i) {
    const RowGraphNode& node = graph.nodes[i];
    if (node.nodeKind != RowGraphNode::Kind::LOOP) continue;
    const std::string where = "node " + std::to_string(i) + " (LOOP): ";
    if (node.loopBodies.size() != 1) return where + "a LOOP node must hold exactly one body";
    if (node.carriedInputs < 1 || node.carriedInputs != node.carriedOutputs)
      return where + "a LOOP node lowers when it carries at least one value and its body returns exactly the "
                     "values it carries (carriedInputs == carriedOutputs)";
    const RowGraph& declared = node.loopBodies[0];
    if (declared.realOutputs < node.carriedOutputs)
      return where + "its body declares fewer real outputs than the node carries";
    RowGraphLoopLowering& plan = plans[i];
    plan.isLoop = true;
    plan.body = declared;
    plan.outputNodes.assign(static_cast<size_t>(declared.realOutputs), -1);
    plan.outputResults.assign(static_cast<size_t>(declared.realOutputs), 0);
    for (size_t j = 0; j < plan.body.nodes.size(); ++j) {
      RowGraphNode& bodyNode = plan.body.nodes[j];
      for (RowValue& operand : bodyNode.operands) {
        if (operand.kind != RowValue::Kind::OUTPUT) continue;
        if (operand.index < 0 || operand.index >= declared.realOutputs ||
            plan.outputNodes[static_cast<size_t>(operand.index)] < 0)
          return where + "its body node " + std::to_string(j) + " reads a real output no earlier body node wrote";
        operand = RowValue::nodeResult(plan.outputNodes[static_cast<size_t>(operand.index)],
                                       plan.outputResults[static_cast<size_t>(operand.index)]);
      }
      // ADR-0184 D2: a multi-result body node's later result may be a body real output (the next carried state).
      for (size_t m = 0; m < bodyNode.moreResults.size(); ++m) {
        RowValue& extra = bodyNode.moreResults[m];
        if (extra.kind != RowValue::Kind::OUTPUT) continue;
        const int k = extra.index;
        if (k < 0 || k >= declared.realOutputs) return where + "its body writes a real output it does not declare";
        if (plan.outputNodes[static_cast<size_t>(k)] >= 0)
          return where + "its body writes real output " + std::to_string(k) + " twice";
        plan.outputNodes[static_cast<size_t>(k)] = static_cast<int>(j);
        plan.outputResults[static_cast<size_t>(k)] = static_cast<int>(m) + 1;
        extra = RowValue::nodeResult(static_cast<int>(j), static_cast<int>(m) + 1);
      }
      if (bodyNode.result.kind != RowValue::Kind::OUTPUT) continue;
      if (bodyNode.nodeKind == RowGraphNode::Kind::STORE_AT && !bodyNode.storeCoords.empty()) {
        // ADR-0205 Decision 2: a STORE_AT node inside a LOOP body naming a PARENT real output is a slice store
        // into that parent output, never carried state; leave its RowValue::OUTPUT result intact.
        const int k = bodyNode.result.index;
        if (k < 0 || k >= parentRealOutputs)
          return where + "its body's STORE_AT writes a parent real output it does not declare";
        plan.sliceStoreOutputs.push_back(k);
        continue;
      }
      const int k = bodyNode.result.index;
      if (k < 0 || k >= declared.realOutputs) return where + "its body writes a real output it does not declare";
      if (plan.outputNodes[static_cast<size_t>(k)] >= 0)
        return where + "its body writes real output " + std::to_string(k) + " twice";
      plan.outputNodes[static_cast<size_t>(k)] = static_cast<int>(j);
      bodyNode.result = RowValue::node(static_cast<int>(j));
    }
    for (int k = 0; k < node.carriedOutputs; ++k)
      if (plan.outputNodes[static_cast<size_t>(k)] < 0)
        return where + "its body never writes carried output " + std::to_string(k);
    plan.body.realOutputs = 0;
    int bodyCount = 0;
    plan.bodyScratch = rowGraphScratchOrdinals(plan.body, bodyCount);
    for (int& ordinal : plan.bodyScratch)
      if (ordinal >= 0) ordinal += nextScratch;
    nextScratch += bodyCount;
    plan.bodyMoreScratch = rowGraphMoreResultScratchOrdinals(plan.body, nextScratch);
    plan.carried.assign(static_cast<size_t>(node.carriedInputs), -1);
    for (int k = 0; k < node.carriedInputs; ++k)
      plan.carried[static_cast<size_t>(k)] =
          k == 0 && node.result.kind == RowValue::Kind::NODE && ordinals[i] >= 0 ? ordinals[i] : nextScratch++;
    if (node.ordinalInput >= 0) {
      plan.ordinal = nextScratch++;
      plan.one = nextScratch++;
      plan.ordinalNext = nextScratch++;
    }
    const std::string nested =
        planRowGraphLoops(plan.body, plan.bodyScratch, nextScratch, plan.nested, parentRealOutputs);
    if (!nested.empty()) return where + "its body's " + nested;
  }
  return "";
}

// Pass 2 of describeRowGraphNodes: every record of a graph (the row's own, or a LOOP body's) materialized in
// declared order into d.matmulParts / d.matmulCombines, each one execution step; a LOOP record into its
// body's steps plus the seed / advance / copy-back row calls around them.
struct RowGraphMaterializer {
  RowDispatch& d;
  const SlotDescriptor& s;
  const KernelSpec* row;
  const size_t realInputs;
  const size_t scratchCount;
  // The execution steps in order: {a combine, its index} (a part's index is final as it is appended; a
  // combine's extended index is matmulParts.size() + c, known only once every part is).
  std::vector<std::pair<bool, int>> steps;
  std::vector<LongType> scratchElements;
  std::vector<DataType> scratchTypes;
  int currentLoopOrdinal = -1;
  // Every row-call part's sources that read the composite's own iArg (RowCallParentSource), each under the part's
  // index in d.matmulParts. describeRowGraphNodes hoists them as the composite's own sources.
  std::vector<std::pair<size_t, RowCallParentSource>> parentSources;

  static std::string label(const std::string& where, size_t i, const RowGraphNode& node, const std::string& reason) {
    return where + "node " + std::to_string(i) + " (" + node.rowName + "): " + reason;
  }
  // Appends a row-call part as the next execution step and files the parent-argument sources stagedRowCallPart
  // found for it under its index.
  void appendRowCallPart(RowDispatch&& part, const std::vector<RowCallParentSource>& found) {
    d.matmulParts.push_back(std::move(part));
    const size_t index = d.matmulParts.size() - 1;
    for (const RowCallParentSource& source : found) parentSources.emplace_back(index, source);
    steps.emplace_back(false, static_cast<int>(index));
  }
  int encode(int ordinal) const { return matmulScratchEncode(ordinal, realInputs); }
  // The scratch ordinal a role reads, or -1 for a real input or a real output.
  int ordinalOfRole(int role) const {
    if (role < 0 || matmulOperandIsRealOutput(role, realInputs, scratchCount) || !matmulOperandIsScratch(role, realInputs))
      return -1;
    return matmulScratchOrdinal(role, realInputs);
  }
  bool typeScratch(int ordinal, const std::vector<LongType>& shape, DataType type) {
    if (ordinal < 0 || static_cast<size_t>(ordinal) >= scratchTypes.size()) return false;
    scratchElements[static_cast<size_t>(ordinal)] = rowGraphElementsOf(shape);
    scratchTypes[static_cast<size_t>(ordinal)] = type;
    return true;
  }
  // One call of registered row `rowName` as a row-call part (stagedRowCallPart): the loop machinery's own
  // steps are row calls like any node's, so each runs its row's own central program.
  std::string rowCall(const char* rowName, const std::vector<SlotOperand>& operands, const std::vector<int>& roles,
                      const SlotOperand& output, int outputScratch, int outputIndex) {
    RowGraphNode call;
    call.rowName = rowName;
    std::string reason;
    RowDispatch part = stagedRowCallPart(s, call, {}, {}, {}, operands, output, roles, outputScratch, reason);
    if (!part.hasProgram()) return std::string(rowName) + ": " + reason;
    if (outputIndex >= 0) part.matmulAddressing.outputIndex = outputIndex;
    d.matmulParts.push_back(std::move(part));
    steps.emplace_back(false, static_cast<int>(d.matmulParts.size()) - 1);
    return "";
  }

  // ADR-0205 Decision 5: lower a runtime-ordinal slice STORE_AT inside a LOOP body into an identity/cast
  // row-call part whose MatmulAddressing names the parent real output slice (`outputSliceAxis`, `outputSliceOrdinal`).
  std::string lowerSliceStoreAt(size_t i, const RowGraphNode& node, const RowGraphNodeRecord& rec,
                                const std::string& where) {
    if (currentLoopOrdinal < 0)
      return label(where, i, node, "a slice STORE_AT node with ROUND_ORDINAL has no enclosing LOOP ordinal");
    if (rec.storeSliceAxis < 0 || static_cast<size_t>(rec.storeSliceAxis) >= rec.storeCoords.size())
      return label(where, i, node, "a slice STORE_AT node has no valid slice axis");
    if (rec.storeCoords[static_cast<size_t>(rec.storeSliceAxis)] != 0)
      return label(where, i, node, "a slice STORE_AT node with a non-zero static offset lowers to no staged part yet");
    const SlotOperand& src = rec.operands[0];
    const SlotOperand& dst = s.outputs.at(static_cast<size_t>(node.result.index));
    RowGraphNode call;
    std::vector<LongType> iArgs;
    if (src.type == dst.type) {
      call.rowName = "identity";
    } else {
      call.rowName = "cast";
      iArgs.push_back(static_cast<LongType>(dst.type));
    }
    const SlotOperand sliceOut = matmulScratchOperand(src.shape, dst.type);
    std::string reason;
    RowDispatch part = stagedRowCallPart(s, call, iArgs, {}, {}, {src}, sliceOut, {rec.roles[0]}, -1, reason);
    if (!part.hasProgram()) return label(where, i, node, std::string(call.rowName) + ": " + reason);
    part.matmulAddressing.outputIndex = node.result.index;
    part.matmulAddressing.outputSliceAxis = rec.storeSliceAxis;
    part.matmulAddressing.outputSliceOrdinal = currentLoopOrdinal;
    d.matmulParts.push_back(std::move(part));
    steps.emplace_back(false, static_cast<int>(d.matmulParts.size()) - 1);
    return "";
  }

  std::string nodes(const RowGraph& graph, const std::vector<RowGraphNodeRecord>& records,
                    std::vector<SlotDescriptor>& nodeCalls, const std::vector<int>& scratchOrdinal,
                    const std::vector<std::vector<int>>& moreScratchOrdinal,
                    const std::vector<RowGraphLoopLowering>& plans, const std::string& where);
  std::string loop(size_t i, const RowGraphNode& node, const RowGraphNodeRecord& rec,
                   const RowGraphLoopLowering& plan, const std::string& where);
};

std::string RowGraphMaterializer::nodes(const RowGraph& graph, const std::vector<RowGraphNodeRecord>& records,
                                        std::vector<SlotDescriptor>& nodeCalls,
                                        const std::vector<int>& scratchOrdinal,
                                        const std::vector<std::vector<int>>& moreScratchOrdinal,
                                        const std::vector<RowGraphLoopLowering>& plans, const std::string& where) {
  std::string reason;
  const size_t n = graph.nodes.size();
  for (size_t i = 0; i < n; ++i) {
    const RowGraphNode& node = graph.nodes[i];
    const RowGraphNodeRecord& rec = records[i];
    const bool toOutput = node.result.kind == RowValue::Kind::OUTPUT;
    if (rec.family == RowGraphNodeFamily::LOOP) {
      const std::string why = loop(i, node, rec, plans.at(i), where);
      if (!why.empty()) return why;
      continue;
    }
    if (rec.family == RowGraphNodeFamily::STORE_AT) {
      if (!rec.storeUsesOrdinal) {
        return label(where, i, node,
                     "a STORE_AT node lowers to no staged part yet (ADR-0184 decision 3; U7c rowgraph-loop)");
      }
      const std::string why = lowerSliceStoreAt(i, node, rec, where);
      if (!why.empty()) return why;
      continue;
    }
    if (rec.family == RowGraphNodeFamily::KEYED_FOLD) {
      // ADR-0204 (a) Option (S): lower rank-1 {values, keys} with keyAxis 0 onto the segment-SUM ScatterIndexProgram
      // with SegmentKeyDomain::DROP_OUTSIDE (serial ascending, drops out-of-range keys, folding in the record's type:
      // the segment SUM of a DOUBLE, FLOAT32 or INT64 result accumulates in that type); multi-rank KEYED_FOLD declines
      // honestly until a consumer exists.
      if (rec.operands.size() != 2 || rec.operands[0].shape.size() != 1 || rec.operands[1].shape != rec.operands[0].shape ||
          rec.keyAxis != 0 || rec.keyClassCount <= 0 || rec.shape.size() != 1)
        return label(where, i, node,
                     "a KEYED_FOLD node lowers only rank-1 values and keys of one extent with keyAxis 0 and a resolved "
                     "class count (ADR-0204 (a); multi-rank keyed fold has no consumer yet)");
      SlotDescriptor foldSlot;
      foldSlot.opName = "keyed_fold";
      foldSlot.inputs = {rec.operands[0], rec.operands[1]};
      foldSlot.outputs = {toOutput ? s.outputs.at(static_cast<size_t>(node.result.index))
                                   : matmulScratchOperand(rec.shape, rec.type)};
      foldSlot.iArgs = {rec.keyClassCount};
      foldSlot.device = s.device;
      foldSlot.opTraits = s.opTraits;
      RowDispatch part;
      part.slot = std::move(foldSlot);
      part.row = KernelSpecRegistry::getInstance().find("unsorted_segment_sum");
      part.kind = RowProgramKind::SCATTER_INDEX;
      static const IndexMovement keyedFoldMovement = [] {
        IndexMovement m;
        m.direction = IndexDirection::SCATTER;
        m.monoid = IndexMonoid::REPLACE;
        m.indexOperand = 1;
        m.updatesOperand = 0;
        m.axis = 0;
        m.segment = SegmentReduction::SUM;
        m.keyDomain = SegmentKeyDomain::DROP_OUTSIDE;
        return m;
      }();
      part.movementOverride = &keyedFoldMovement;
      const ScatterIndexProgram program = dispatchScatterIndexProgram(part);
      if (!program.supported()) return label(where, i, node, program.reason);
      bindTypes(part, program.compute, program.storage);
      part.partInputRoles = rec.roles;
      part.partOutputScratch = toOutput ? -1 : scratchOrdinal[i];
      if (toOutput) part.matmulAddressing.outputIndex = node.result.index;
      d.matmulParts.push_back(std::move(part));
      steps.emplace_back(false, static_cast<int>(d.matmulParts.size()) - 1);
      continue;
    }
    if (!node.moreResults.empty()) {
      // ADR-0184 D2: one row-call part writing every result -- result 0 through partOutputScratch /
      // matmulAddressing.outputIndex like any row-call part, results 1..R-1 through partMoreResultSinks.
      if (rec.moreShapes.size() != node.moreResults.size() || rec.moreTypes.size() != node.moreResults.size() ||
          i >= moreScratchOrdinal.size() || moreScratchOrdinal[i].size() != node.moreResults.size())
        return label(where, i, node, "the multi-result node's results do not match its record");
      const SlotOperand first =
          toOutput ? s.outputs.at(static_cast<size_t>(node.result.index)) : matmulScratchOperand(rec.shape, rec.type);
      std::vector<SlotOperand> moreOutputs;
      std::vector<RowDispatch::PartResultSink> moreSinks;
      for (size_t k = 0; k < node.moreResults.size(); ++k) {
        RowDispatch::PartResultSink sink;
        if (node.moreResults[k].kind == RowValue::Kind::OUTPUT) {
          sink.realOutput = node.moreResults[k].index;
          moreOutputs.push_back(s.outputs.at(static_cast<size_t>(sink.realOutput)));
        } else {
          sink.scratch = moreScratchOrdinal[i][k];
          moreOutputs.push_back(matmulScratchOperand(rec.moreShapes[k], rec.moreTypes[k]));
        }
        moreSinks.push_back(sink);
      }
      std::vector<RowCallParentSource> parentArguments;
      RowDispatch part = stagedRowCallPart(s, node, rec.iArgs, rec.tArgs, rec.bArgs, rec.operands, first, rec.roles,
                                           toOutput ? -1 : scratchOrdinal[i], reason, moreOutputs, moreSinks,
                                           &parentArguments);
      if (!part.hasProgram()) return label(where, i, node, reason);
      if (toOutput) part.matmulAddressing.outputIndex = node.result.index;
      appendRowCallPart(std::move(part), parentArguments);
      continue;
    }
    if (rec.family == RowGraphNodeFamily::GEMM) {
      const SlotOperand& leftOperand = rec.operands[0];
      const SlotOperand& rightOperand = rec.operands[1];
      const SlotOperand outputOperand =
          toOutput ? s.outputs.at(static_cast<size_t>(node.result.index)) : matmulScratchOperand(rec.shape, rec.type);
      RowDispatch part = stagedGemmPartFromCall(s, nodeCalls[i], leftOperand, rightOperand, outputOperand, reason);
      if (part.kind != RowProgramKind::MATMUL || !part.hasProgram())
        return label(where, i, node, reason.empty() ? part.nativeReason : reason);
      // The parent row's own K association rides this node's program (ADR-0184 decision 5,
      // contractlanes-tree): the staged part is decoded as the plain "matmul" row, so the
      // composite row's descriptor never reaches it through that decode -- it is stated here,
      // VERBATIM, and the lowering resolves it at emission (the artifact's own device detail).
      // The per-format switch is pure call data (the parent's quantType iArg, read at the row's
      // packedWeightFormatIArg) and follows the format's block length, which picks the native
      // CUDA kernel (helpers/cuda/ggml_qmatmul.cu): every 32-element format (Q8_0's kernel and
      // the generic warp kernel) folds 32 chains through one warp's butterfly (elemsPerBlock 32
      // -- blockReduceSum's one-warp case, blockDim fixed 32); every 256-element format (the
      // Q4_K / Q6_K kernels and the generic block kernel) folds the blockDim chains of each
      // block through the two-level tree, blockDim resolved at emission from the SAME
      // LaunchDims key the native kernel itself reads (associationBlockDim 0 = read the key
      // then). A quantType naming no format was already declined by the weights extent.
      if (row->matmulArgs.contractLanes > 1 && !s.iArgs.empty()) {
        const size_t formatArg = static_cast<size_t>(
            row->matmulArgs.packedWeightFormatIArg >= 0 ? row->matmulArgs.packedWeightFormatIArg : 0);
        const LongType quantType = formatArg < s.iArgs.size() ? s.iArgs[formatArg] : 4;
        part.matmul.program.contractLanes = row->matmulArgs.contractLanes;
        part.matmul.program.associationTree = row->matmulArgs.associationTree;
        part.matmul.program.associationKey = row->matmulArgs.associationKey;
        part.matmul.program.associationBlockDim = row->matmulArgs.associationBlockDim;
        const bool warpFormat = quantType >= 0 && quantType <= 22 &&
                                ggml::blockElements(static_cast<int>(quantType)) == 32;
        part.matmul.program.associationElementsPerBlock =
            warpFormat ? row->matmulArgs.associationElementsPerBlock : 256;
      }
      const std::string rebased = rebaseStagedGemmPart(part, s, rec.roles[0], rec.roles[1], scratchOrdinal[i]);
      if (!rebased.empty()) return label(where, i, node, rebased);
      if (rec.alphaInput >= 0) {
        const std::string attached = attachInputScalarAlpha(part, s, rec.alphaInput);
        if (!attached.empty()) return label(where, i, node, attached);
      }
      if (toOutput) part.matmulAddressing.outputIndex = node.result.index;
      d.matmulParts.push_back(std::move(part));
      steps.emplace_back(false, static_cast<int>(d.matmulParts.size()) - 1);
    } else if (rec.family == RowGraphNodeFamily::REDUCE) {
      const SlotOperand& inOperand = rec.operands[0];
      const SlotOperand outOperand =
          toOutput ? s.outputs.at(static_cast<size_t>(node.result.index)) : matmulScratchOperand(rec.shape, rec.type);
      RowDispatch part = stagedReducePart(s, nodeCalls[i], inOperand, outOperand, reason);
      if (part.kind != RowProgramKind::REDUCE || !part.hasProgram()) {
        // classifyRowGraphNode's classification is tentative: the row's own
        // category is REDUCTION, but dispatchSlot's own describeReduceContract
        // declined THIS call (its own doc -- not every REDUCTION-category
        // row's contract stages this way). Fall back to the identical
        // row-call materialization the generic branch below takes for any
        // other row, never a decline.
        std::vector<RowCallParentSource> parentArguments;
        RowDispatch rowCall = stagedRowCallPart(s, node, rec.iArgs, rec.tArgs, rec.bArgs, rec.operands, outOperand,
                                                 rec.roles, toOutput ? -1 : scratchOrdinal[i], reason, {}, {},
                                                 &parentArguments);
        if (!rowCall.hasProgram()) return label(where, i, node, reason);
        if (toOutput) rowCall.matmulAddressing.outputIndex = node.result.index;
        d.matmulParts.push_back(std::move(rowCall));
        for (const RowCallParentSource& source : parentArguments)
          parentSources.emplace_back(d.matmulParts.size() - 1, source);
      } else {
        const std::string rebased = rebaseStagedReducePart(part, s, rec.roles[0], scratchOrdinal[i]);
        if (!rebased.empty()) return label(where, i, node, rebased);
        // A REDUCE part writing a real output names it through
        // MatmulAddressing::outputIndex, the kind-agnostic field the GEMM and
        // row-call branches here set too: the member wiring
        // (RowDispatchTemplates.h's matmulPartOf branch) maps the part's own
        // output 0 to wiring.outputs[outputIndex], and KernelSpecConsistency.cpp's
        // checkPart and outputStoreOf read the same field. ReduceContract::outSlot
        // stays in the part's own plan-slot numbering (rebaseStagedReducePart).
        // Setting outSlot to the real-output index instead left outputIndex -1,
        // so the wiring fell back to stage.part and the REDUCE emission resolved
        // outSlot to no output (composition_p7_matmul_reduce_max: REDUCE part 1
        // over one real output).
        if (toOutput) part.matmulAddressing.outputIndex = node.result.index;
        d.matmulParts.push_back(std::move(part));
      }
      steps.emplace_back(false, static_cast<int>(d.matmulParts.size()) - 1);
    } else if (rec.family == RowGraphNodeFamily::ALIAS_RESHAPE) {
      if (rec.aliasNode) continue;  // no step: it names another node's scratch
      const int dest = toOutput ? node.result.index : scratchOrdinal[i];
      d.matmulCombines.push_back(
          stagedRealInputCopy(rec.sourceRole, rec.sourceIsRealInput, dest, toOutput, rowGraphElementsOf(rec.shape)));
      steps.emplace_back(true, static_cast<int>(d.matmulCombines.size()) - 1);
    } else {
      // A node writing a real output stores it through that output's own
      // operand, named by matmulAddressing.outputIndex (the kind-agnostic
      // "this part's sequence index is not its real output index" field).
      const SlotOperand& result =
          toOutput ? s.outputs.at(static_cast<size_t>(node.result.index)) : matmulScratchOperand(rec.shape, rec.type);
      std::vector<RowCallParentSource> parentArguments;
      RowDispatch part = stagedRowCallPart(s, node, rec.iArgs, rec.tArgs, rec.bArgs, rec.operands, result, rec.roles,
                                           toOutput ? -1 : scratchOrdinal[i], reason, {}, {}, &parentArguments);
      if (!part.hasProgram()) return label(where, i, node, reason);
      if (toOutput) part.matmulAddressing.outputIndex = node.result.index;
      appendRowCallPart(std::move(part), parentArguments);
    }
  }
  for (size_t i = 0; i < n; ++i) {
    if (scratchOrdinal[i] >= 0 && !typeScratch(scratchOrdinal[i], records[i].shape, records[i].type))
      return where + "node " + std::to_string(i) + " names a scratch ordinal past the row's own";
    // ADR-0184 D2: each later result's scratch, at that result's own shape and type.
    if (i >= moreScratchOrdinal.size()) continue;
    for (size_t k = 0; k < moreScratchOrdinal[i].size(); ++k) {
      const int ordinal = moreScratchOrdinal[i][k];
      if (ordinal < 0) continue;
      if (k >= records[i].moreShapes.size() ||
          !typeScratch(ordinal, records[i].moreShapes[k], records[i].moreTypes[k]))
        return where + "node " + std::to_string(i) + " result " + std::to_string(k + 1) +
               " names a scratch ordinal past the row's own";
    }
  }
  return "";
}

std::string RowGraphMaterializer::loop(size_t i, const RowGraphNode& node, const RowGraphNodeRecord& rec,
                                       const RowGraphLoopLowering& plan, const std::string& where) {
  const auto fail = [&](const std::string& why) { return label(where, i, node, why); };
  if (!plan.isLoop) return fail("the LOOP node has no lowering plan");
  const size_t carried = static_cast<size_t>(rec.carriedInputs);
  if (carried < 1 || rec.operands.size() < carried || plan.carried.size() != carried)
    return fail("the LOOP node's carried values do not match its plan");
  std::string why;
  // Seed: each carried value is copied into its own scratch, so the body reads and the copy-back writes the
  // same ordinal every round, and a seed that is a real input or another node's value is never overwritten.
  std::vector<RowGraphOperandValue> bound;
  for (size_t k = 0; k < carried; ++k) {
    const SlotOperand& seed = rec.operands[k];
    const SlotOperand state = matmulScratchOperand(seed.shape, seed.type);
    if (!typeScratch(plan.carried[k], seed.shape, seed.type)) return fail("a carried value has no scratch ordinal");
    why = rowCall("identity", {seed}, {rec.roles[k]}, state, plan.carried[k], -1);
    if (!why.empty()) return fail("seeding carried value " + std::to_string(k) + ": " + why);
    bound.push_back(RowGraphOperandValue{state, encode(plan.carried[k]), plan.carried[k]});
  }
  for (size_t j = carried; j < rec.operands.size(); ++j)
    bound.push_back(RowGraphOperandValue{rec.operands[j], rec.roles[j], ordinalOfRole(rec.roles[j])});
  const SlotOperand counter = matmulScratchOperand({1}, DataType::INT64);
  if (rec.ordinalInput >= 0) {
    if (!typeScratch(plan.ordinal, {1}, DataType::INT64) || !typeScratch(plan.one, {1}, DataType::INT64) ||
        !typeScratch(plan.ordinalNext, {1}, DataType::INT64))
      return fail("the round ordinal has no scratch ordinal");
    // zeros_as / ones_as read only their operand's shape (fillAsRow: x contributes its shape, the body is a
    // constant), so the operand is the [1]-element INT64 slot the round's advance writes.
    why = rowCall("zeros_as", {counter}, {encode(plan.ordinalNext)}, counter, plan.ordinal, -1);
    if (why.empty()) why = rowCall("ones_as", {counter}, {encode(plan.ordinalNext)}, counter, plan.one, -1);
    if (!why.empty()) return fail("seeding the round ordinal: " + why);
    if (static_cast<size_t>(rec.ordinalInput) >= bound.size())
      bound.resize(static_cast<size_t>(rec.ordinalInput) + 1, RowGraphOperandValue{});
    bound[static_cast<size_t>(rec.ordinalInput)] = RowGraphOperandValue{counter, encode(plan.ordinal), plan.ordinal};
  }
  if (bound.size() < static_cast<size_t>(plan.body.realInputs))
    bound.resize(static_cast<size_t>(plan.body.realInputs), RowGraphOperandValue{});

  // The body's pass 1: the same lowering policy over the body's own nodes, its real inputs bound above.
  const size_t bodyNodes = plan.body.nodes.size();
  std::vector<SlotDescriptor> bodyCalls(bodyNodes);
  std::vector<RowGraphNodeRecord> bodyRecords(bodyNodes);
  RowGraphLoweringPolicy child{s, d, row, plan.bodyScratch, realInputs, scratchCount, bodyCalls, bodyRecords, &bound};
  child.moreScratchOrdinal = &plan.bodyMoreScratch;
  std::vector<RowGraphOperandValue> bodyOutputs;
  const RowGraphWalkResult walk = walkRowGraph(plan.body, s, child, bodyOutputs);
  if (!walk.ok()) return fail("its body " + walk.reason);
  for (size_t k = 0; k < carried; ++k) {
    const RowGraphNodeRecord& next = bodyRecords[static_cast<size_t>(plan.outputNodes[k])];
    // ADR-0184 D2: carried output k may be a multi-result body node's later result.
    const size_t result = static_cast<size_t>(plan.outputResults[k]);
    if (result > next.moreShapes.size() || result > next.moreTypes.size())
      return fail("its body's carried output " + std::to_string(k) + " names a result its node does not return");
    const std::vector<LongType>& nextShape = result == 0 ? next.shape : next.moreShapes[result - 1];
    const DataType nextType = result == 0 ? next.type : next.moreTypes[result - 1];
    if (nextShape != rec.operands[k].shape || nextType != rec.operands[k].type)
      return fail("its body's carried output " + std::to_string(k) +
                  " changes the carried value's shape or type (a round's state must feed the next round as is)");
  }

  // One round: the body's steps, the ordinal's advance, then every copy-back -- after the last reader of the
  // state it overwrites.
  const size_t first = steps.size();
  const int outerOrdinal = currentLoopOrdinal;
  currentLoopOrdinal = rec.ordinalInput >= 0 ? plan.ordinal : -1;
  why = nodes(plan.body, bodyRecords, bodyCalls, plan.bodyScratch, plan.bodyMoreScratch, plan.nested,
              where + "LOOP node " + std::to_string(i) + "'s body ");
  currentLoopOrdinal = outerOrdinal;
  if (!why.empty()) return why;
  if (rec.ordinalInput >= 0) {
    why = rowCall("add", {counter, counter}, {encode(plan.ordinal), encode(plan.one)}, counter, plan.ordinalNext, -1);
    if (!why.empty()) return fail("advancing the round ordinal: " + why);
  }
  for (size_t k = 0; k < carried; ++k) {
    const size_t writer = static_cast<size_t>(plan.outputNodes[k]);
    const size_t result = static_cast<size_t>(plan.outputResults[k]);
    const int next = result == 0 ? plan.bodyScratch[writer] : plan.bodyMoreScratch.at(writer).at(result - 1);
    const SlotOperand state = matmulScratchOperand(rec.operands[k].shape, rec.operands[k].type);
    why = rowCall("identity", {state}, {encode(next)}, state, plan.carried[k], -1);
    if (!why.empty()) return fail("carrying value " + std::to_string(k) + " to the next round: " + why);
  }
  if (rec.ordinalInput >= 0) {
    why = rowCall("identity", {counter}, {encode(plan.ordinalNext)}, counter, plan.ordinal, -1);
    if (!why.empty()) return fail("carrying the round ordinal: " + why);
  }
  d.matmulLoops.push_back(RowDispatch::StageLoop{static_cast<int>(first), static_cast<int>(steps.size() - first),
                                                 rec.trips});
  // A LOOP node whose result is a real output stores the final carried state 0 there.
  if (node.result.kind == RowValue::Kind::OUTPUT) {
    const SlotOperand state = matmulScratchOperand(rec.operands[0].shape, rec.operands[0].type);
    why = rowCall("identity", {state}, {encode(plan.carried[0])}, s.outputs.at(static_cast<size_t>(node.result.index)),
                  -1, node.result.index);
    if (!why.empty()) return fail("storing the final carried state: " + why);
  }
  return "";
}
}  // namespace

static void describeRowGraphNodes(RowDispatch& d, const KernelSpec* row, const RowGraph& graph,
                                  bool expandLargeIndexed = true) {
  // U7 rowgraph-loop (ADR-0184 decision 3): a composite whose graph carries a
  // LOOP lowers through the generic stage-loop materializer below
  // (RowGraphMaterializer::loop), like every other node -- ctc_loss's
  // kCtcLossGraph included (U7b), which no longer routes to the CTC carried
  // program. STORE_AT / KEYED_FOLD keep their typed pass-2 decline until
  // U7c lowers them.
  d.kind = RowProgramKind::ROW_GRAPH;
  const SlotDescriptor& s = d.slot;
  if (s.inputs.size() != static_cast<size_t>(graph.realInputs) ||
      s.outputs.size() != static_cast<size_t>(graph.realOutputs))
    return decline(d, row->name + ": needs " + std::to_string(graph.realInputs) + " inputs and " +
                   std::to_string(graph.realOutputs) + " outputs, the slot wires " +
                   std::to_string(s.inputs.size()) + " and " + std::to_string(s.outputs.size()));
  // RowValue::liftRank (RowGraph.h): a real input some node operand declares
  // liftable may arrive one rank below graph.rank (dora_matmul's magnitude,
  // native's own [out_features] or [out_features,1] contract). Collecting
  // the liftable ordinals from the graph's own node operands -- instead of
  // hardcoding one here -- keeps this a shared RowGraph facility, not a
  // dora-specific branch. The operand itself is NEVER reshaped: appending a
  // trailing unit axis to `shape` alone would desync it from `strides`
  // (SlotOperand's own "one per axis" contract) -- ADR-0141's
  // stridedElementOffset hard-requires equal rank (RowDispatchTemplates.h),
  // and IndexWidth.h treats a rank disagreement as unrepresentable -- and
  // from the live array's own native rank at replay (JitGraphBackendCommon.cu's
  // compiled-vs-live shape check). The graph instead reshapes it with a
  // "reshape" node, as native does (dora_matmul.cpp:87-90): the dense copy
  // reads the input in its own logical C order, and a dense [out] and
  // [out,1] buffer are bit-identical (RowValue::liftRank's own doc).
  // ADR-0184 P4: an iArg-guarded operand (RowValue::GuardSource::IARG) chooses only from an iArg the call gives;
  // native reads that iArg unconditionally, so a call without it is declined before any operand is resolved.
  for (const RowGraphNode& node : graph.nodes)
    for (const RowValue& operand : node.operands) {
      const std::string why = operand.guardRejection(s);
      if (!why.empty()) return decline(d, row->name + ": " + why);
    }
  std::vector<bool> liftable(s.inputs.size(), false);
  std::vector<bool> foldable(s.inputs.size(), false);
  for (const RowGraphNode& node : graph.nodes)
    for (const RowValue& operand : node.operands) {
      if (operand.kind != RowValue::Kind::INPUT) continue;
      const size_t idx = static_cast<size_t>(operand.resolveInputIndex(s));
      if (operand.liftRank) liftable.at(idx) = true;
      if (operand.foldLeadingRank) foldable.at(idx) = true;
    }
  if (!graph.inputRanks.empty() && graph.inputRanks.size() != s.inputs.size())
    return decline(d, row->name + ": the RowGraph declares " + std::to_string(graph.inputRanks.size()) +
                   " input ranks for " + std::to_string(s.inputs.size()) + " inputs");
  // RowGraph::rank == -1 (rank-free, RowGraph.h): every real input at the call's own rank -- real input 0's --
  // strictly. Per-input ranks and a liftRank/foldLeadingRank operand are each relative to a fixed rank the graph does
  // not have, so a rank-free graph that states one declines rather than guessing the rank it is relative to.
  const bool rankFree = graph.rank < 0;
  if (rankFree) {
    if (!graph.inputRanks.empty())
      return decline(d, row->name + ": a rank-free RowGraph (rank -1) declares per-input ranks");
    for (size_t idx = 0; idx < s.inputs.size(); ++idx)
      if (liftable[idx] || foldable[idx])
        return decline(d, row->name + ": a rank-free RowGraph (rank -1) lifts or folds real operand " +
                              std::to_string(idx) + ", which is relative to a fixed rank");
    for (int exempt : graph.anyRankInputs)
      if (exempt <= 0)
        return decline(d, row->name + ": a rank-free RowGraph exempts real input " + std::to_string(exempt) +
                              " from the call's rank, which input 0 defines");
  } else if (!graph.anyRankInputs.empty()) {
    return decline(d, row->name + ": a fixed-rank RowGraph declares any-rank inputs (rank-free graphs only)");
  }
  // RowGraph::anyRankInputs: a rank-free graph's real input taken at whatever rank the call wires.
  const auto anyRank = [&](size_t idx) {
    for (int exempt : graph.anyRankInputs)
      if (exempt >= 0 && static_cast<size_t>(exempt) == idx) return true;
    return false;
  };
  const int callRank = s.inputs.empty() ? 0 : static_cast<int>(s.inputs[0].shape.size());
  for (size_t idx = 0; idx < s.inputs.size(); ++idx) {
    if (rankFree && anyRank(idx)) continue;
    const int rank = static_cast<int>(d.slot.inputs[idx].shape.size());
    const int expected = rankFree ? callRank : graph.inputRanks.empty() ? graph.rank : graph.inputRanks[idx];
    if (rank == expected) continue;
    if (liftable[idx] && rank == expected - 1) continue;
    if (foldable[idx] && rank > expected) continue;
    return decline(d, row->name + ": a RowGraph lowering needs real operand " + std::to_string(idx) +
                   " at rank " + std::to_string(expected));
  }
  // The extent the graph's native op REQUIREs of its real inputs, and the domain the graph is native's program on,
  // which neither rank admission nor a node's own row states (RowGraph::operandExtent, OperandExtent.h). A reason
  // declines the call and native runs it, raising its own error where native raises. rowGraphOperandRejection
  // (impl/RowGraph.cpp) is the one evaluation; the reference harness's REFERENCE_GRAPH probe reads the same answer.
  const std::string extent = rowGraphOperandRejection(graph, s);
  if (!extent.empty()) return decline(d, row->name + "'s operands: " + extent);
  const std::string why = row->name + ": a RowGraph (ADR-0156) runs every node through its own row's "
                                      "central program (matmulParts)";
  d.matmul.reason = d.matmulAddressing.reason = d.matmulStrides.reason = d.matmulMatrix.reason =
      d.matmulContraction.reason = why;
  d.matmulProgram.error = why;
  const size_t realInputs = s.inputs.size();
  const DataType outType = outputTypeOf(s);
  const size_t n = graph.nodes.size();
  // RowGraph.h's one scratch-assignment rule, shared with the reference
  // harness's per-node comparison. Pure graph-DATA bookkeeping (no resolved
  // value needed), so it runs once, before the walk.
  int nextScratch = 0;
  const std::vector<int> scratchOrdinal = rowGraphScratchOrdinals(graph, nextScratch);
  // ADR-0184 D2: every multi-result node's later results, numbered after every result-0 ordinal, so a graph
  // with none keeps its numbering bit for bit.
  const std::vector<std::vector<int>> moreScratch = rowGraphMoreResultScratchOrdinals(graph, nextScratch);
  // Every LOOP node's body ordinals, carried state and round ordinal follow the graph's own (U7
  // rowgraph-loop), so the row's whole ordinal count is known before the walk encodes a real-output role.
  std::vector<RowGraphLoopLowering> loopPlans;
  const std::string loopPlan =
      planRowGraphLoops(graph, scratchOrdinal, nextScratch, loopPlans, static_cast<int>(s.outputs.size()));
  if (!loopPlan.empty()) return decline(d, row->name + " " + loopPlan);
  // Every entry is the node's own call, filled by RowGraphLoweringPolicy::
  // call/resolveRowCallShape/rowCallSlot during the walk; a GEMM node's
  // dispatched part (pass 2, below) reuses the exact same call its shape
  // came from, never a second call that could resolve a SHAPE-kind binding
  // differently once more scratch shapes are known.
  std::vector<SlotDescriptor> nodeCalls(n);
  std::vector<RowGraphNodeRecord> records(n);
  RowGraphLoweringPolicy policy{s, d, row, scratchOrdinal, realInputs, static_cast<size_t>(nextScratch), nodeCalls,
                                records};
  policy.moreScratchOrdinal = &moreScratch;
  std::vector<RowGraphOperandValue> walkOutputs;
  const RowGraphWalkResult walk = walkRowGraph(graph, s, policy, walkOutputs);
  if (!walk.ok()) return decline(d, row->name + " " + walk.reason);

  // If any KEYED_FOLD or single-output SCATTER_INDEX ROW_CALL node exceeds kScatterIndexOwnerWork,
  // splice its O(N log N) GPU RowGraph flat into this graph (back-to-front so earlier node indices stay
  // valid) and re-walk once.
  if (expandLargeIndexed) {
    std::optional<RowGraph> expanded;
    bool anyExpanded = false;
    for (size_t i = n; i-- > 0;) {
      const RowGraphNode& node = graph.nodes[i];
      const RowGraphNodeRecord& rec = records[i];
      if (!node.moreResults.empty()) continue;
      const bool toOutput = (node.result.kind == RowValue::Kind::OUTPUT);
      if (rec.family == RowGraphNodeFamily::KEYED_FOLD) {
        if (rec.operands.size() == 2 && rec.operands[0].shape.size() == 1 &&
            rec.operands[1].shape == rec.operands[0].shape && rec.keyAxis == 0 &&
            rec.keyClassCount > 0 && rec.shape.size() == 1) {
          const LongType rows = rec.operands[0].shape[0];
          const LongType classes = rec.keyClassCount;
          if (rows > 0 && classes > kScatterIndexOwnerWork / rows) {
            IndexMovement km;
            km.direction = IndexDirection::SCATTER;
            km.monoid = IndexMonoid::REPLACE;
            km.indexOperand = 1;
            km.updatesOperand = 0;
            km.axis = 0;
            km.segment = SegmentReduction::SUM;
            km.keyDomain = SegmentKeyDomain::DROP_OUTSIDE;
            const SlotOperand outOp = toOutput ? s.outputs.at(static_cast<size_t>(node.result.index))
                                               : matmulScratchOperand(rec.shape, rec.type);
            RowGraph sub;
            if (large_indexed::buildLargeSegmentRowGraph(rec.operands, outOp, km, rec.type, sub)) {
              if (!expanded) expanded = graph;
              *expanded = large_indexed::spliceSubgraphIntoRowGraph(*expanded, i, sub);
              anyExpanded = true;
            }
          }
        }
      } else if (rec.family == RowGraphNodeFamily::ROW_CALL) {
        const KernelSpec* nodeRow =
            nodeCalls[i].resolvedRow != nullptr ? nodeCalls[i].resolvedRow
                                                : KernelSpecRegistry::getInstance().find(node.rowName);
        if (nodeRow != nullptr && isScatterIndexRow(nodeRow)) {
          RowDispatch probe;
          probe.row = nodeRow;
          probe.slot.opName = nodeRow->name;
          probe.slot.inputs = rec.operands;
          probe.slot.outputs = {toOutput ? s.outputs.at(static_cast<size_t>(node.result.index))
                                         : matmulScratchOperand(rec.shape, rec.type)};
          probe.slot.iArgs = rec.iArgs;
          probe.slot.tArgs = rec.tArgs;
          probe.slot.bArgs.reserve(rec.bArgs.size());
          for (bool b : rec.bArgs) probe.slot.bArgs.push_back(b ? 1 : 0);
          probe.slot.device = s.device;
          probe.slot.opTraits = nodeCalls[i].opTraits;
          const ScatterIndexProgram prog = dispatchScatterIndexProgram(probe);
          if (!prog.supported() && prog.reason.find("past its bound of ") != std::string::npos) {
            RowGraph sub;
            if (large_indexed::buildLargeScatterIndexRowGraph(probe.slot, nodeRow->indexMovement, sub)) {
              if (!expanded) expanded = graph;
              *expanded = large_indexed::spliceSubgraphIntoRowGraph(*expanded, i, sub);
              anyExpanded = true;
            }
          }
        }
      }
    }
    if (anyExpanded) {
      describeRowGraphNodes(d, row, *expanded, /*expandLargeIndexed=*/false);
      return;
    }
  }

  // Pass 2: materialize every record in declared order -- a GEMM record as
  // a GEMM part, a REDUCE record as a REDUCE part, any other record
  // (ROW_CALL) as a row-call part running its own central program; an
  // ALIAS_RESHAPE record is an alias of its operand's scratch, or the one
  // copy combine (stagedRealInputCopy) for a real input or a scratch source
  // bound for a real output. Any record may write a real output directly.
  // A LOOP record materializes as its body's steps inside a matmulLoops range (RowGraphMaterializer::loop).
  RowGraphMaterializer materializer{d, s, row, realInputs, static_cast<size_t>(nextScratch), {}, {}, {}};
  materializer.scratchElements.assign(static_cast<size_t>(nextScratch), 0);
  materializer.scratchTypes.assign(static_cast<size_t>(nextScratch), DataType::UNKNOWN);
  d.matmulParts.reserve(n);
  const std::string unmaterialized =
      materializer.nodes(graph, records, nodeCalls, scratchOrdinal, moreScratch, loopPlans, row->name + " ");
  if (!unmaterialized.empty()) return decline(d, unmaterialized);
  d.matmulScratchElements = std::move(materializer.scratchElements);
  d.matmulScratchTypes = std::move(materializer.scratchTypes);
  // ADR-0194, ruling a6ef380a: each row-call part's SCALAR_INTEGRAL sources (rowCallPartStateRejection admitted only
  // plan-fixed ones) become the composite's own, in part order, so the composite carries them in its one SHAPE_TABLE
  // (describeRuntimeState). That is the table every lane already stages for a dispatch. A part reads its words at its
  // base (RowDispatch::partArgumentBase). The values are the call's, never the program's, so the part programs keep no
  // extent in their identity.
  for (size_t p = 0; p < d.matmulParts.size(); ++p) {
    RowDispatch& part = d.matmulParts[p];
    part.partArgumentBase = d.integralScalarSources.size();
    for (size_t k = 0; k < part.integralScalarSources.size(); ++k) {
      RowDispatch::IntegralScalarSource hoisted = part.integralScalarSources[k];
      hoisted.part = static_cast<int32_t>(p);
      // A part's iArg ordinal is the part's, never the composite's: no composite iArg leaves identity through it.
      hoisted.valueOnly = false;
      // A source the part's node binds to the composite's own iArg (rowCallPartStateRejection) is the composite's
      // source: its value is the execution's live argument, read at the composite's ordinal with the binding's
      // fallback. It keeps its position, so the part reads its word at its base like every other. The composite's
      // iArg stays in its identity (valueOnly false).
      for (const std::pair<size_t, RowCallParentSource>& filed : materializer.parentSources) {
        if (filed.first != p || filed.second.source != k) continue;
        hoisted.part = -1;
        hoisted.ordinal = filed.second.parentIArg;
        hoisted.hasDefault = true;
        hoisted.defaultValue = filed.second.fallback;
      }
      d.integralScalarSources.push_back(hoisted);
    }
    d.integralScalars.insert(d.integralScalars.end(), part.integralScalars.begin(), part.integralScalars.end());
  }
  // Hoist a single RNG part's GENERATOR runtime state onto the composite dispatch so every lane stages the generator
  // operand and advances the context generator after execution.
  bool sawGeneratorPart = false;
  for (size_t partIdx = 0; partIdx < d.matmulParts.size(); ++partIdx) {
    const RowDispatch& part = d.matmulParts[partIdx];
    bool partHasGenerator = false;
    for (size_t state = 0; state < part.runtimeState.size(); ++state) {
      if (runtimeStateContent(part, state) == RuntimeStateContent::GENERATOR) partHasGenerator = true;
    }
    if (!partHasGenerator) continue;
    if (sawGeneratorPart)
      return decline(d, row->name + ": row graph has more than one GENERATOR part");
    // A GENERATOR part inside a LOOP would read and advance the generator `trips` times instead of once;
    // a GENERATOR part outside every LOOP runs once per call and is valid.
    bool insideLoop = false;
    for (const RowDispatch::StageLoop& loop : d.matmulLoops) {
      for (int sIdx = loop.first; sIdx < loop.first + loop.count; ++sIdx) {
        if (sIdx >= 0 && static_cast<size_t>(sIdx) < materializer.steps.size() &&
            !materializer.steps[static_cast<size_t>(sIdx)].first &&
            materializer.steps[static_cast<size_t>(sIdx)].second == static_cast<int>(partIdx)) {
          insideLoop = true;
          break;
        }
      }
      if (insideLoop) break;
    }
    if (insideLoop)
      return decline(d, row->name + ": row graph cannot place a GENERATOR part inside a LOOP");
    sawGeneratorPart = true;
    d.randomStateSource = part.randomStateSource;
    d.randomDrawCount = part.randomDrawCount;
    d.randomSeedArgument = part.randomSeedArgument;
    d.randomStreamSource = part.randomStreamSource;
    d.randomSeedValue = part.randomSeedValue;
  }
  // A row-call part whose program claims the kernel status record (a checked index read, a checked scatter, a guarded
  // layout control: appendKernelStatusRecord on a lane binding device memory) emits that claim inside the composite's
  // one kernel, which binds the record only when the composite carries it (dispatchKernelOf). Each claim names its
  // own producer code; the composite's is the first claiming part's and states that the kernel binds the record.
  if (d.kernelStatusCode == KERNEL_STATUS_OK) {
    for (const RowDispatch& part : d.matmulParts) {
      if (part.kernelStatusCode == KERNEL_STATUS_OK) continue;
      appendKernelStatusRecord(d, part.kernelStatusCode);
      break;
    }
  }

  std::vector<int> sequence;
  sequence.reserve(materializer.steps.size());
  bool isDefault = true;
  for (const std::pair<bool, int>& step : materializer.steps) {
    const int index = step.first ? static_cast<int>(d.matmulParts.size()) + step.second : step.second;
    if (index != static_cast<int>(sequence.size())) isDefault = false;
    sequence.push_back(index);
  }
  if (!isDefault) d.matmulSequence = std::move(sequence);

  if (d.matmulParts.empty())
    return decline(d, row->name + ": a RowGraph lowers to at least one part");
  // compute is the widest compute any part or combine needs (DataTypeUtils::
  // pickPairwiseResultType, the same promotion MatmulContract.cpp's own
  // contraction compute already folds left/right through); storage is the
  // row's own real output 0, exactly as every other row binds it.
  // Every MatmulScratchCombine (e.g. stagedRealInputCopy for ALIAS_RESHAPE)
  // widens its operand into d.compute and narrows back out: fold each
  // combine's operand types (widening FP8 storage to FLOAT32) so an all-index
  // + FP8 STORAGE_COPY graph (e.g. csr_to_dense_bp / csc_to_dense_bp) never
  // leaves d.compute integral and truncates a floating combine operand.
  DataType compute = d.matmulParts[0].compute;
  for (size_t p = 1; p < d.matmulParts.size(); ++p)
    compute = DataTypeUtils::pickPairwiseResultType(compute, d.matmulParts[p].compute);
  const auto combineComputeType = [](DataType t) { return isFp8StorageType(t) ? DataType::FLOAT32 : t; };
  for (const MatmulScratchCombine& combine : d.matmulCombines) {
    const DataType leftType = combine.leftIsRealInput
        ? d.slot.inputs.at(static_cast<size_t>(combine.left)).type
        : d.matmulScratchTypes.at(static_cast<size_t>(combine.left));
    const DataType outCombineType = matmulCombineWritesScratch(combine.output)
        ? d.matmulScratchTypes.at(static_cast<size_t>(matmulCombineScratchOrdinal(combine.output)))
        : d.slot.outputs.at(static_cast<size_t>(combine.output)).type;
    compute = DataTypeUtils::pickPairwiseResultType(compute, combineComputeType(leftType));
    compute = DataTypeUtils::pickPairwiseResultType(compute, combineComputeType(outCombineType));
  }
  bindTypes(d, compute, outType);
  d.scalars = d.matmulParts[0].scalars;
}

const KernelSpec* internProgramSpec(const std::string& key, const KernelSpec& spec) {
  static std::mutex mutex;
  static std::map<std::string, KernelSpec*> interned;
  std::lock_guard<std::mutex> lock(mutex);
  auto found = interned.find(key);
  if (found != interned.end()) return found->second;
  KernelSpec* owned = new KernelSpec(spec);
  // ADR-0194 section 6d (R-1): `key` (spellKey) is the program's identity name. Registered inside this lock, so no
  // caller sees the program before it has its name; a name another program holds THROWs.
  try {
    registerProgramIdentity(owned, key);
  } catch (...) {
    delete owned;
    throw;
  }
  interned.emplace(key, owned);
  return owned;
}

namespace {

// Every program identity an owner registered (registerProgramIdentity), both ways. Never destroyed: a plan may name a
// program while static destructors run.
struct ProgramIdentities {
  std::mutex mutex;
  std::unordered_map<const KernelSpec*, std::string> byProgram;
  std::unordered_map<std::string, const KernelSpec*> byName;
};

ProgramIdentities& programIdentities() {
  static ProgramIdentities* const instance = new ProgramIdentities();
  return *instance;
}

}  // namespace

void registerProgramIdentity(const KernelSpec* program, const std::string& identity) {
  if (program == nullptr) THROW_EXCEPTION("registerProgramIdentity: a null program has no identity");
  if (identity.empty()) {
    const std::string message = "registerProgramIdentity: program '" + program->name + "' was given an empty identity";
    THROW_EXCEPTION(message.c_str());
  }
  const KernelSpec* root = resolvedRowByName(identity);
  if (root != nullptr && root != program) {
    const std::string message = "registerProgramIdentity: '" + identity +
                                "' names a registered or transient row, so it cannot also name program '" +
                                program->name + "'";
    THROW_EXCEPTION(message.c_str());
  }
  ProgramIdentities& table = programIdentities();
  std::lock_guard<std::mutex> lock(table.mutex);
  const auto named = table.byName.find(identity);
  if (named != table.byName.end() && named->second != program) {
    const std::string message = "registerProgramIdentity: '" + identity + "' already names another program than '" +
                                program->name + "'";
    THROW_EXCEPTION(message.c_str());
  }
  const auto held = table.byProgram.find(program);
  if (held != table.byProgram.end()) {
    if (held->second == identity) return;
    const std::string message = "registerProgramIdentity: program '" + program->name + "' is already named '" +
                                held->second + "', not '" + identity + "'";
    THROW_EXCEPTION(message.c_str());
  }
  table.byProgram.emplace(program, identity);
  table.byName.emplace(identity, program);
}

std::string programIdentityName(const KernelSpec* program) {
  if (program == nullptr) THROW_EXCEPTION("programIdentityName: a null program has no identity");
  {
    ProgramIdentities& table = programIdentities();
    std::lock_guard<std::mutex> lock(table.mutex);
    const auto found = table.byProgram.find(program);
    if (found != table.byProgram.end()) return found->second;
  }
  if (resolvedRowByName(program->name) == program) return program->name;
  const std::string message = "programIdentityName: program '" + program->name +
                              "' is neither a registered or transient row nor a program its owner registered "
                              "(registerProgramIdentity), and nothing may key a program by its address";
  THROW_EXCEPTION(message.c_str());
}

// The graph of this call, lowered. Native converts the op's VALUE inputs to
// OpDescriptor::valueInputComputeType before its body runs (ValueInputDtypeGuard,
// DeclarableOp::execute); the call's graph states each conversion as a leading
// "cast" node to that same type, with the call's DTYPE bindings bound first
// (rowGraphForCall, RowGraph.h -- the one statement of the call's graph the
// reference harness also replays), so every node after it computes in the type
// native computes in. A call whose inputs already have that type -- every call
// of an op that declares no VALUE input, too -- lowers the bound graph itself.
// The cast target must be the type the converted set is decided against: a cast
// to output 0's type where the widen-only join is wider leaves an input of output
// 0's type unconverted, and a converted row call (describeConvertedRowCall) would
// re-enter itself with the same slot without end.
// The graph rowGraphForCall returns is a local the walk only reads during this
// call (describeRowGraphNodes keeps no pointer to it).
void describeRowGraph(RowDispatch& d, const KernelSpec* row, const RowGraph& graph) {
  RowGraph owned;
  describeRowGraphNodes(d, row, rowGraphForCallRef(graph, d.slot, inputTypesOf(d.slot), outputTypeOf(d.slot), owned));
}

// dispatchSlot/dispatchRowGraph's shared tail, once `d.kind`/`d.nativeReason`
// are set by selectProgram or describeRowGraph: resolves NATIVE's own
// "declares no primitive program" default, demotes any declined describer
// back to NATIVE with its family named in the reason, describes runtime
// state for a successfully-described program, and marks every member this
// dispatch's own kind leaves undescribed.
RowDispatch finishDispatch(RowDispatch& d) {
  if (d.nativeReason.empty() && d.kind == RowProgramKind::NATIVE)
    d.nativeReason = d.row->name + ": the row declares no primitive program";
  // A declined describer leaves the slot NATIVE (RowProgramKind's contract);
  // its reason names the family that declined.
  if (!d.nativeReason.empty() && d.kind != RowProgramKind::NATIVE) {
    d.nativeReason = std::string(rowProgramKindName(d.kind)) + ": " + d.nativeReason;
    d.declinedFamily = d.kind;
    d.kind = RowProgramKind::NATIVE;
  }
  if (d.nativeReason.empty()) describeRuntimeState(d);
  markUndescribed(d);
  return std::move(d);
}

namespace {
// The slot-level refusals every dispatch shares, asked once before any row or
// lane is consulted: the describer's own slot.rejection, then a broadcast
// output view (broadcastOutputRejection, ADR-0141). A refused slot describes
// no program, so every lane declines it as NO_PROGRAM without reading its
// tables, and nativeRegionAdmission (which needs a program) never re-hosts it;
// admitDispatch no longer asks the broadcast question per lane (ADR-0201
// deletion log). True when `d` is refused, its reason set.
bool slotRefused(RowDispatch& d) {
  std::string reason = d.slot.rejection;
  if (reason.empty()) reason = broadcastOutputRejection(d);
  if (reason.empty()) return false;
  d.nativeReason = std::move(reason);
  markUndescribed(d);
  return true;
}

// A STORAGE_COPY FP8 call is native's call on byte views (DeclarableOp.cpp's Fp8LegalizationGuard::viewStorage): each
// FP8 DATA input and each FP8 output runs as a UINT8 view of its own bytes. The slot carries the same views
// (SlotOperand::liveType keeps the FP8 array type, as describeBitcastElementwise's views do), so admission, range
// planning and every lane's bind read the call native runs, and a lane moves native's exact bytes: an E5M2 NaN payload
// and a signalling NaN included, which a value round trip would change. A non-DATA FP8 input native reads as its
// FLOAT32 value (a conversion, not a view) stays as it is. Every other call is left unchanged.
void viewStorageCopyFp8Operands(SlotDescriptor& slot) {
  if (slotFp8CallMode(slot) != kFp8ModeStorageCopy) return;
  const auto viewAsBytes = [](SlotOperand& operand) {
    operand.liveType = operandLiveType(operand);
    operand.type = DataType::UINT8;
  };
  const int numInputs = static_cast<int>(slot.inputs.size());
  const int numIArgs = static_cast<int>(slot.iArgs.size());
  for (int i = 0; i < numInputs; ++i) {
    SlotOperand& input = slot.inputs[static_cast<size_t>(i)];
    if (!isFp8StorageType(operandLiveType(input))) continue;
    if (!::sd::ops::isDataRole(opInputRole(slot.opHash, i, numInputs, numIArgs, slot.bArgs))) continue;
    viewAsBytes(input);
  }
  for (SlotOperand& output : slot.outputs)
    if (isFp8StorageType(operandLiveType(output))) viewAsBytes(output);
}
void appendDeviceProfileBinaryKey_(std::string& out, const DeviceProfile& dev) {
  auto appendBytes = [&](const void* ptr, size_t n) { out.append(static_cast<const char*>(ptr), n); };
  auto appendPod = [&](const auto& v) { appendBytes(&v, sizeof(v)); };
  auto appendStr = [&](const std::string& s) {
    const uint32_t len = static_cast<uint32_t>(s.size());
    appendPod(len);
    if (len > 0) out.append(s.data(), len);
  };
  auto appendTypes = [&](const std::vector<DataType>& ts) {
    const uint32_t n = static_cast<uint32_t>(ts.size());
    appendPod(n);
    if (n > 0) appendBytes(ts.data(), n * sizeof(DataType));
  };
  appendStr(dev.engine);
  appendStr(dev.deviceId);
  appendStr(dev.acceleratorName);
  appendPod(dev.ordinal);
  appendTypes(dev.storageTypes);
  appendTypes(dev.computeTypes);
  const uint32_t capBits =
      (dev.fp16 ? (1u << 0) : 0u) | (dev.bf16 ? (1u << 1) : 0u) | (dev.fp8 ? (1u << 2) : 0u) |
      (dev.fp64 ? (1u << 3) : 0u) | (dev.int64 ? (1u << 4) : 0u) | (dev.int8 ? (1u << 5) : 0u) |
      (dev.storage16 ? (1u << 6) : 0u) | (dev.storage8 ? (1u << 7) : 0u) | (dev.int8Dot ? (1u << 8) : 0u) |
      (dev.subgroups ? (1u << 9) : 0u) | (dev.atomics ? (1u << 10) : 0u) | (dev.hostMemory ? (1u << 11) : 0u) |
      (dev.mapExtentsFromShapeTable ? (1u << 12) : 0u) |
      (dev.floatEnvironment.arithmeticPreservesSubnormals ? (1u << 13) : 0u) |
      (dev.floatEnvironment.comparisonsPreserveSubnormals ? (1u << 14) : 0u) |
      (dev.floatEnvironment.conversionsPreserveSubnormals ? (1u << 15) : 0u) |
      (dev.floatEnvironment.halfConversionsPreserveSubnormals ? (1u << 16) : 0u) |
      (dev.floatEnvironment.bfloat16ConversionsPreserveSubnormals ? (1u << 17) : 0u) |
      (dev.floatEnvironment.preservesSignedZero ? (1u << 18) : 0u) |
      (dev.floatEnvironment.preservesInfNan ? (1u << 19) : 0u);
  appendPod(capBits);
  appendPod(dev.subgroupSize);
  appendPod(dev.maxWorkgroupSize);
  appendPod(dev.maxGroupCountX);
  appendPod(dev.sharedMemoryBytes);
  appendPod(dev.fusedWorkingSetBytes);
  appendPod(dev.registerFileBytes);
  appendPod(dev.maxScanTileWidth);
  appendPod(dev.maxFusedOps);
  appendPod(dev.positionsPerProgram);
  appendTypes(dev.matrixUnitTypes);
  appendTypes(dev.atomicTypes);
  const uint32_t nQuant = static_cast<uint32_t>(dev.quantizedFormats.size());
  appendPod(nQuant);
  if (nQuant > 0) appendBytes(dev.quantizedFormats.data(), nQuant * sizeof(QuantFormat));
  const uint32_t nApis = static_cast<uint32_t>(dev.apis.size());
  appendPod(nApis);
  for (const DeviceApi& api : dev.apis) {
    appendStr(api.name);
    appendPod(api.revision);
  }
}

bool buildPureDispatchSlotKey_(const SlotDescriptor& sl, const KernelSpec* row, const DeviceProfile* activeDev,
                               std::string& keyOut) {
  if (row == nullptr || sl.resolvedRow != nullptr || !sl.rejection.empty() ||
      sl.opName == "fused_elementwise_chain" || sl.flags.ltEpilogueType != 0 || sl.flags.ltEpilogueMember != 0 ||
      sl.fusedChain.isFusedChainHead || sl.fusedChain.fusedChainLength != 0 || sl.fusedChain.isFusedChainTail) {
    return false;
  }
  size_t totalVals = 0;
  for (const SlotOperand& op : sl.inputs) {
    totalVals += op.values.size();
    if (totalVals > 64u) return false;
  }
  for (const SlotOperand& op : sl.outputs) {
    totalVals += op.values.size();
    if (totalVals > 64u) return false;
  }
  keyOut.clear();
  auto appendBytes = [&](const void* ptr, size_t n) { keyOut.append(static_cast<const char*>(ptr), n); };
  auto appendPod = [&](const auto& v) { appendBytes(&v, sizeof(v)); };
  auto appendDouble = [&](double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    appendPod(bits);
  };
  auto appendStr = [&](const std::string& str) {
    const uint32_t n = static_cast<uint32_t>(str.size());
    appendPod(n);
    if (n > 0) keyOut.append(str.data(), n);
  };
  // Canonicalize wired operand IDs into 1-based equivalence classes (0 for unwired) so
  // repeated transformer layers share the exact same key while preserving in-place aliasing
  // (e.g. x.id != kUnwiredOperand && x.id == z.id).
  LongType seenIds[64];
  int numSeen = 0;
  auto canonicalId = [&](LongType id) -> int {
    if (id == SlotOperand::kUnwiredOperand) return 0;
    for (int i = 0; i < numSeen; ++i)
      if (seenIds[i] == id) return i + 1;
    if (numSeen >= 64) return -1;
    seenIds[numSeen] = id;
    return ++numSeen;
  };
  auto appendOperand = [&](const SlotOperand& op) -> bool {
    const int cid = canonicalId(op.id);
    if (cid < 0) return false;
    appendPod(cid);
    appendPod(op.role);
    appendPod(op.inputRole);
    appendPod(op.type);
    appendPod(op.liveType);
    appendPod(op.offset);
    appendPod(op.order);
    appendPod(op.quantFormat);
    const uint8_t flags =
        (op.flaggedEmpty ? 1u : 0u) | (op.valuesKnown ? 2u : 0u) | (op.valuesKeyed ? 4u : 0u) |
        (op.valuesPending ? 8u : 0u) | (op.keyedRangeKnown ? 16u : 0u);
    appendPod(flags);
    const uint32_t nShape = static_cast<uint32_t>(op.shape.size());
    appendPod(nShape);
    if (nShape > 0) appendBytes(op.shape.data(), nShape * sizeof(LongType));
    const uint32_t nStrides = static_cast<uint32_t>(op.strides.size());
    appendPod(nStrides);
    if (nStrides > 0) appendBytes(op.strides.data(), nStrides * sizeof(LongType));
    const uint32_t nVals = static_cast<uint32_t>(op.values.size());
    appendPod(nVals);
    for (double v : op.values) appendDouble(v);
    if (op.keyedRangeKnown) {
      appendDouble(op.keyedMin);
      appendDouble(op.keyedMax);
    }
    return true;
  };
  appendPod(row);
  appendPod(sl.opHash);
  appendPod(sl.legacyFamily);
  appendPod(sl.legacyOpNum);
  appendPod(sl.opTraits);
  appendStr(sl.opName);
  const uint8_t flagBits =
      (sl.flags.outputShapeDependsOnInputValues ? 1u : 0u) | (sl.flags.needsIntLongSync ? 2u : 0u) |
      (sl.flags.isCustomOp ? 4u : 0u) | (sl.flags.inPlaceFused ? 8u : 0u) | (sl.flags.isDynamicShape ? 16u : 0u);
  appendPod(flagBits);
  appendPod(sl.flags.inPlaceFusedInputIdx);
  appendPod(sl.flags.structuralIArgCount);
  appendPod(sl.flags.priorOutputInputs);
  const uint32_t nOpt = static_cast<uint32_t>(sl.optionalOutputs.size());
  appendPod(nOpt);
  if (nOpt > 0) appendBytes(sl.optionalOutputs.data(), nOpt);
  const uint32_t nSame = static_cast<uint32_t>(sl.sameInputViews.size());
  appendPod(nSame);
  for (const auto& p : sl.sameInputViews) {
    appendPod(p.first);
    appendPod(p.second);
  }
  const uint32_t nI = static_cast<uint32_t>(sl.iArgs.size());
  appendPod(nI);
  if (nI > 0) appendBytes(sl.iArgs.data(), nI * sizeof(LongType));
  const uint32_t nT = static_cast<uint32_t>(sl.tArgs.size());
  appendPod(nT);
  for (double tv : sl.tArgs) appendDouble(tv);
  const uint32_t nB = static_cast<uint32_t>(sl.bArgs.size());
  appendPod(nB);
  if (nB > 0) appendBytes(sl.bArgs.data(), nB);
  const uint32_t nD = static_cast<uint32_t>(sl.dArgs.size());
  appendPod(nD);
  if (nD > 0) appendBytes(sl.dArgs.data(), nD * sizeof(DataType));
  const uint32_t nS = static_cast<uint32_t>(sl.sArgs.size());
  appendPod(nS);
  for (const std::string& sv : sl.sArgs) appendStr(sv);
  const uint32_t nIn = static_cast<uint32_t>(sl.inputs.size());
  appendPod(nIn);
  for (const SlotOperand& inOp : sl.inputs)
    if (!appendOperand(inOp)) return false;
  const uint32_t nOut = static_cast<uint32_t>(sl.outputs.size());
  appendPod(nOut);
  for (const SlotOperand& outOp : sl.outputs)
    if (!appendOperand(outOp)) return false;
  appendDeviceProfileBinaryKey_(keyOut, sl.device);
  const uint8_t hasActiveDev = activeDev != nullptr ? 1u : 0u;
  appendPod(hasActiveDev);
  if (activeDev != nullptr) appendDeviceProfileBinaryKey_(keyOut, *activeDev);
  return true;
}

void copyActivePureDispatch_(const RowDispatch& src, RowDispatch& dst) {
  const bool fastKind =
      src.kind == RowProgramKind::CAST || src.kind == RowProgramKind::MAP ||
      src.kind == RowProgramKind::REDUCE || src.kind == RowProgramKind::NORM ||
      src.kind == RowProgramKind::LAYOUT || src.kind == RowProgramKind::ROTATION ||
      src.kind == RowProgramKind::ATTENTION || src.kind == RowProgramKind::KV_CACHE_UPDATE ||
      src.kind == RowProgramKind::KV_SCATTER || src.kind == RowProgramKind::KV_SCATTER_DYNAMIC ||
      src.kind == RowProgramKind::FILL || src.kind == RowProgramKind::SCALAR_FILL ||
      src.kind == RowProgramKind::ARITHMETIC_SEQUENCE || src.kind == RowProgramKind::SHAPE_METADATA ||
      src.kind == RowProgramKind::POSITION_BIAS || src.kind == RowProgramKind::CONVOLUTION ||
      src.kind == RowProgramKind::DENSE_RECURRENCE || src.kind == RowProgramKind::RECURRENT_SCAN ||
      src.kind == RowProgramKind::SCAN || src.kind == RowProgramKind::ORDER ||
      src.kind == RowProgramKind::TOKEN_SAMPLER || src.kind == RowProgramKind::TOKEN_FILTER ||
      src.kind == RowProgramKind::ROW_GRAPH ||
      (src.kind == RowProgramKind::MATMUL && !src.matmul.arguments.operandLists);
  const bool fastEligible =
      dst.row == nullptr && dst.kind == RowProgramKind::NATIVE && src.hasProgram() &&
      src.declinedFamily == RowProgramKind::NATIVE &&
      src.compaction.kind == KernelSpec::CompactionKind::NONE && fastKind;
  if (!fastEligible) {
    dst = src;
    return;
  }
  dst.slot = src.slot;
  dst.row = src.row;
  dst.kind = src.kind;
  dst.movementOverride = src.movementOverride;
  dst.programSpec = src.programSpec;
  if (!src.shiftedReads.empty()) dst.shiftedReads = src.shiftedReads;
  if (!src.nativeReason.empty()) dst.nativeReason = src.nativeReason;
  dst.declinedFamily = src.declinedFamily;
  dst.compute = src.compute;
  dst.storage = src.storage;
  if (!src.scalars.empty()) dst.scalars = src.scalars;
  if (!src.integralScalars.empty()) dst.integralScalars = src.integralScalars;
  if (!src.integralScalarSources.empty()) dst.integralScalarSources = src.integralScalarSources;
  if (!src.runtimeState.empty()) dst.runtimeState = src.runtimeState;
  if (!src.runtimeStateContents.empty()) dst.runtimeStateContents = src.runtimeStateContents;
  dst.kernelStatus = src.kernelStatus;
  dst.kernelStatusCode = src.kernelStatusCode;
  if (!src.shapeTableIArgs.empty()) dst.shapeTableIArgs = src.shapeTableIArgs;
  dst.mapReadsShapeTableExtents = src.mapReadsShapeTableExtents;
  dst.randomDrawCount = src.randomDrawCount;
  dst.randomStateSource = src.randomStateSource;
  dst.randomSeedArgument = src.randomSeedArgument;
  dst.randomStreamSource = src.randomStreamSource;
  dst.randomSeedValue = src.randomSeedValue;
  dst.partOutputScratch = src.partOutputScratch;
  if (!src.partMoreResultSinks.empty()) dst.partMoreResultSinks = src.partMoreResultSinks;
  if (!src.partInputRoles.empty()) dst.partInputRoles = src.partInputRoles;
  dst.partArgumentBase = src.partArgumentBase;
  auto copyStagedMatmulFields = [&]() {
    if (!src.matmulParts.empty()) {
      dst.matmulParts.resize(src.matmulParts.size());
      for (size_t pi = 0; pi < src.matmulParts.size(); ++pi) {
        copyActivePureDispatch_(src.matmulParts[pi], dst.matmulParts[pi]);
      }
    }
    if (!src.matmulCombines.empty()) dst.matmulCombines = src.matmulCombines;
    if (!src.matmulScratchElements.empty()) dst.matmulScratchElements = src.matmulScratchElements;
    if (!src.matmulScratchTypes.empty()) dst.matmulScratchTypes = src.matmulScratchTypes;
    if (!src.matmulSequence.empty()) dst.matmulSequence = src.matmulSequence;
    if (!src.matmulLoops.empty()) dst.matmulLoops = src.matmulLoops;
  };
  switch (src.kind) {
    case RowProgramKind::CAST:
      dst.castPairs = src.castPairs;
      dst.layout = src.layout;
      break;
    case RowProgramKind::MAP: dst.map = src.map; break;
    case RowProgramKind::REDUCE:
      dst.reduce = src.reduce;
      dst.reduceOutputs = src.reduceOutputs;
      dst.reduceProgram = src.reduceProgram;
      break;
    case RowProgramKind::NORM:
      dst.norm = src.norm;
      dst.normProgram = src.normProgram;
      break;
    case RowProgramKind::LAYOUT: dst.layout = src.layout; break;
    case RowProgramKind::ROTATION: dst.rotation = src.rotation; break;
    case RowProgramKind::ATTENTION: dst.attention = src.attention; break;
    case RowProgramKind::KV_CACHE_UPDATE: dst.kvCacheUpdate = src.kvCacheUpdate; break;
    case RowProgramKind::KV_SCATTER: dst.kvScatter = src.kvScatter; break;
    case RowProgramKind::KV_SCATTER_DYNAMIC: dst.kvScatterDynamic = src.kvScatterDynamic; break;
    case RowProgramKind::FILL: dst.fill = src.fill; break;
    case RowProgramKind::SCALAR_FILL: dst.scalarFill = src.scalarFill; break;
    case RowProgramKind::ARITHMETIC_SEQUENCE: dst.arithmeticSequence = src.arithmeticSequence; break;
    case RowProgramKind::SHAPE_METADATA: dst.shapeMetadata = src.shapeMetadata; break;
    case RowProgramKind::POSITION_BIAS: dst.positionBias = src.positionBias; break;
    case RowProgramKind::CONVOLUTION: dst.convolution = src.convolution; break;
    case RowProgramKind::DENSE_RECURRENCE: dst.denseRecurrence = src.denseRecurrence; break;
    case RowProgramKind::RECURRENT_SCAN: dst.recurrentScan = src.recurrentScan; break;
    case RowProgramKind::SCAN: dst.scan = src.scan; break;
    case RowProgramKind::ORDER: dst.order = src.order; break;
    case RowProgramKind::TOKEN_SAMPLER: dst.tokenSampler = src.tokenSampler; break;
    case RowProgramKind::TOKEN_FILTER: dst.tokenFilter = src.tokenFilter; break;
    case RowProgramKind::ROW_GRAPH: copyStagedMatmulFields(); break;
    case RowProgramKind::MATMUL:
      dst.matmul = src.matmul;
      dst.matmulProgram = src.matmulProgram;
      dst.matmulStrides = src.matmulStrides;
      dst.matmulMatrix = src.matmulMatrix;
      dst.matmulContraction = src.matmulContraction;
      dst.matmulAddressing = src.matmulAddressing;
      copyStagedMatmulFields();
      break;
    default: dst = src; break;
  }
}

struct PureDispatchSlotCache {
  std::mutex mutex;
  std::unordered_map<std::string, RowDispatch> entries;
};

PureDispatchSlotCache& pureDispatchSlotCache_() {
  static auto* const instance = new PureDispatchSlotCache();
  return *instance;
}

}  // namespace

RowDispatch dispatchSlot(const SlotDescriptor& slot) {
  const KernelSpec* resolvedRow = (slot.resolvedRow == nullptr && slot.rejection.empty()) ? slotRow(slot) : nullptr;
  thread_local std::string tlsDispatchKey;
  const bool cacheEligible =
      resolvedRow != nullptr && buildPureDispatchSlotKey_(slot, resolvedRow, activeAdmissionDevice(), tlsDispatchKey);
  if (cacheEligible) {
    auto& cache = pureDispatchSlotCache_();
    std::lock_guard<std::mutex> lk(cache.mutex);
    auto it = cache.entries.find(tlsDispatchKey);
    if (it != cache.entries.end()) {
      RowDispatch out;
      copyActivePureDispatch_(it->second, out);
      for (size_t i = 0; i < slot.inputs.size() && i < out.slot.inputs.size(); ++i)
        out.slot.inputs[i].id = slot.inputs[i].id;
      for (size_t i = 0; i < slot.outputs.size() && i < out.slot.outputs.size(); ++i)
        out.slot.outputs[i].id = slot.outputs[i].id;
      out.slot.compilation = slot.compilation;
      return out;
    }
  }
  RowDispatch d;
  d.slot = slot;
  if (slotRefused(d)) return d;
  viewStorageCopyFp8Operands(d.slot);
  // Dispatch-by-row-pointer: a caller-resolved row bypasses metaOpRow's
  // registry lookup entirely (RowDispatch.h's SlotDescriptor::resolvedRow
  // doc comment) -- never consulted when set, so a transient row's default
  // opHash==0/legacyFamily==LEGACY_NOT_SET identity never risks resolving to
  // (or colliding with) an unrelated registered row.
  d.row = resolvedRow != nullptr ? resolvedRow : slotRow(slot);
  if (d.row == nullptr) {
    d.nativeReason = "no KernelSpec row describes " + (slot.opName.empty() ? std::string("the op") : slot.opName);
    markUndescribed(d);
    return d;
  }
  d.programSpec = d.row;
  selectProgram(d);
  applyRowTyping(d);
  RowDispatch result = finishDispatch(d);
  if (cacheEligible) {
    auto& cache = pureDispatchSlotCache_();
    std::lock_guard<std::mutex> lk(cache.mutex);
    if (cache.entries.size() >= 2048u) cache.entries.clear();
    auto [insIt, inserted] = cache.entries.emplace(std::piecewise_construct, std::forward_as_tuple(tlsDispatchKey),
                                                   std::forward_as_tuple());
    if (inserted) copyActivePureDispatch_(result, insIt->second);
  }
  return result;
}

RowDispatch dispatchRowGraph(const SlotDescriptor& slot, const KernelSpec& spec, const RowGraph& graph) {
  RowDispatch d;
  d.slot = slot;
  if (slotRefused(d)) return d;
  viewStorageCopyFp8Operands(d.slot);
  d.row = &spec;
  d.programSpec = &spec;
  describeRowGraph(d, &spec, graph);
  applyRowTyping(d);
  return finishDispatch(d);
}

}  // namespace kernelspec
}  // namespace sd
