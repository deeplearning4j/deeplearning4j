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

#include <graph/kernelspec/ElementwiseBinaryRegion.h>

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/CoordinateCompactionContract.h>
#include <graph/kernelspec/EpilogueDescriptor.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/TernarySelectRegion.h>

#include <algorithm>

namespace sd {
namespace kernelspec {

namespace {

// A resolved call's named attribute as the region decoders read it: the call's own attributes
// first, then its matched constraints, the first entry of a name in each. Searched in place. A
// call carries about twenty names and a decoder reads a handful, on every capability check and
// every run. Copying them into a std::map<std::string, ...> was most of the decode: 84% of
// decodeElementwiseBinaryRegion's samples on a lone eager add (CPU build 52) were the map's node
// allocations and key copies.
const ProgramAttribute* findCallAttribute(const ResolvedProgramCall& call, const char* name) {
  for (const auto& attribute : call.attributes)
    if (attribute.name == name) return &attribute;
  for (const auto& constraint : call.constraints)
    if (constraint.name == name) return &constraint;
  return nullptr;
}

// The first of the call's own attributes whose name an earlier attribute already carries, or null.
// A decoder rejects such a call: its attributes do not name one value each.
const ProgramAttribute* duplicateCallAttribute(const ResolvedProgramCall& call) {
  for (size_t i = 1; i < call.attributes.size(); ++i)
    for (size_t j = 0; j < i; ++j)
      if (call.attributes[j].name == call.attributes[i].name) return &call.attributes[i];
  return nullptr;
}

// The one derivation binary_policy's value (both the real region attribute,
// projectElementwiseBinaryRegion, and the mapping constraint it is matched
// against, binaryElementwiseMapping, compute it the same way) -- see the
// policy constants' own doc comment in ElementwiseBinaryRegion.h.
const char* classifyBinaryElementwisePolicy(ExprOp op, DataType compute) {
  switch (op) {
    case ExprOp::CMP_LT:
    case ExprOp::CMP_LE:
    case ExprOp::CMP_GT:
    case ExprOp::CMP_GE:
    case ExprOp::CMP_EQ:
    case ExprOp::CMP_NE:
      return kElementwiseComparePolicy;
    case ExprOp::AND:
    case ExprOp::OR:
      return kElementwiseTruthPolicy;
    case ExprOp::DIV:
      return DataTypeUtils::isZ(compute) ? kElementwiseIntegerQuotientPolicy : kElementwiseFloatPolicy;
    case ExprOp::ADD:
    case ExprOp::SUB:
    case ExprOp::MUL:
      return DataTypeUtils::isZ(compute) ? kElementwiseIntegerWrapPolicy : kElementwiseFloatPolicy;
    default:
      // POW, MIN, MAX: native picks or computes in the compute type with no
      // separate integer-wrap/quotient rule of its own.
      return kElementwiseFloatPolicy;
  }
}

// classifyBinaryElementwiseBody's own leaf recognizers: a plain top-level
// INPUT leaf (never a further composition, never precision-scoped or marked
// a non-contraction boundary -- the same exactness guard
// classifySelectCompareIdiom applies to its own SELECT/compare nodes), and,
// for AND/OR only, that leaf OR a TRUTH(leaf) wrapper (native's own raw
// truthiness read of a boolean operand).
int32_t elementwiseInputLeafOrdinal(const ExprGraph& graph, int32_t index) {
  const auto& nodes = graph.nodes();
  if (index < 0 || static_cast<size_t>(index) >= nodes.size()) return -1;
  const ExprNode& node = nodes[static_cast<size_t>(index)];
  if (node.op != ExprOp::INPUT || node.computeType != DataType::UNKNOWN || node.noContraction) return -1;
  return node.index;
}
int32_t elementwiseTruthOrInputLeafOrdinal(const ExprGraph& graph, int32_t index) {
  const int32_t direct = elementwiseInputLeafOrdinal(graph, index);
  if (direct >= 0) return direct;
  const auto& nodes = graph.nodes();
  if (index < 0 || static_cast<size_t>(index) >= nodes.size()) return -1;
  const ExprNode& node = nodes[static_cast<size_t>(index)];
  if (node.op != ExprOp::TRUTH || node.computeType != DataType::UNKNOWN || node.noContraction) return -1;
  return elementwiseInputLeafOrdinal(graph, node.a);
}

// classifyElementwisePlacement's own non-unit-extent sequence: the shape
// stripped of every size-1 axis, in order -- the same structural fact
// KernelExprEmitter.cpp's (file-local) nonUnitDims checks to tell a pure
// unit-dimension broadcast reshape apart from a regrouping one. Reimplemented
// here rather than exposed from there (see this file's completion report).
std::vector<LongType> elementwiseNonUnitExtents(const std::vector<LongType>& shape) {
  std::vector<LongType> values;
  for (LongType extent : shape)
    if (extent != 1) values.push_back(extent);
  return values;
}

// One operand's placement (ElementwisePlacement) against the region's index
// space `space`, plus the aligned shape (space-rank long) that placement
// implies -- the shape projectElementwiseBinaryRegion publishes as
// input_aligned_shape_<i>. `reason` is non-empty when `read` is none of
// FULL / BROADCAST / SINGLE_ELEMENT for `ownShape` over `space`.
struct ElementwiseOperandAlignment {
  std::string reason;
  ElementwisePlacement placement = ElementwisePlacement::FULL;
  std::vector<LongType> alignedShape;
  bool ok() const { return reason.empty(); }
};

ElementwiseOperandAlignment classifyElementwisePlacement(const std::vector<LongType>& ownShape,
                                                          const KernelExprRead& read,
                                                          const std::vector<LongType>& space) {
  ElementwiseOperandAlignment result;
  if (read.scales.size() != space.size()) {
    result.reason = "the elementwise-binary operand's read does not cover its own index space";
    return result;
  }
  // FULL: the same identity-read test ELEMENTWISE/1's single stream pins to
  // (RowDispatch.cpp's dispatchProgramMetadata MAP case).
  if (ownShape == space && kernelExprReadIsIndex(ownShape, read, space)) {
    result.placement = ElementwisePlacement::FULL;
    result.alignedShape = ownShape;
    return result;
  }
  // SINGLE_ELEMENT: every axis reads the same one element (every scale 0) --
  // kernelExprRead's own shape, with an all-size-1 aligned shape, produces
  // exactly this (it never sets a scale for a size-1 aligned axis).
  if (std::all_of(read.scales.begin(), read.scales.end(), [](LongType scale) { return scale == 0; })) {
    result.placement = ElementwisePlacement::SINGLE_ELEMENT;
    result.alignedShape.assign(space.size(), 1);
    return result;
  }
  // BROADCAST: `read` must equal kernelExprRead(ownShape, aligned, space) for
  // an `aligned` shape that only inserts or drops unit dimensions relative to
  // ownShape (never a regrouping reshape -- a lane holding one operand's
  // elements in a different grouping than the index space enumerates them is
  // not a vendor-primitive broadcast). Tried in the two forms
  // alignKernelExprOperands itself can produce (KernelExprEmitter.cpp): a
  // plain right-aligned pad of ownShape (trailing broadcast, numpy-style),
  // and the shape the read's own nonzero scales imply in order (a
  // LEADING/SHARED_AXES alignment rule that reads ownShape in its OWN
  // ordering rather than right-aligned against `space`).
  if (ownShape.size() > space.size()) {
    result.reason = "the elementwise-binary operand's own rank exceeds its index space's rank";
    return result;
  }
  const size_t pad = space.size() - ownShape.size();
  KernelExprAlignedOperand rightAligned;
  rightAligned.shape = ownShape;
  rightAligned.reshapeOrder = 'c';
  const KernelExprRead rightAlignedRead = kernelExprRead(ownShape, rightAligned, space);
  if (rightAlignedRead.scales == read.scales && rightAlignedRead.order == read.order) {
    result.placement = ElementwisePlacement::BROADCAST;
    result.alignedShape.assign(space.size(), 1);
    for (size_t a = 0; a < ownShape.size(); ++a) result.alignedShape[pad + a] = ownShape[a];
    return result;
  }
  const std::vector<LongType> nonUnit = elementwiseNonUnitExtents(ownShape);
  std::vector<LongType> implied(space.size(), 1);
  size_t cursor = 0;
  bool consistent = true;
  for (size_t d = 0; d < space.size() && consistent; ++d) {
    if (read.scales[d] == 0) continue;
    if (cursor >= nonUnit.size()) { consistent = false; break; }
    implied[d] = nonUnit[cursor++];
  }
  consistent = consistent && cursor == nonUnit.size();
  if (consistent) {
    KernelExprAlignedOperand impliedOperand;
    impliedOperand.shape = implied;
    impliedOperand.reshapeOrder = read.order;
    const KernelExprRead impliedRead = kernelExprRead(ownShape, impliedOperand, space);
    if (impliedRead.scales == read.scales && impliedRead.order == read.order) {
      result.placement = ElementwisePlacement::BROADCAST;
      result.alignedShape = implied;
      return result;
    }
  }
  result.reason = "the elementwise-binary operand's read is neither a FULL/SINGLE_ELEMENT read nor a pure "
                   "unit-dimension broadcast of its own shape";
  return result;
}

// ELEMENTWISE_BINARY/1's ACTIVATION_GRADIENT body shape (ElementwiseBinaryRegion.h's
// ElementwiseBody doc comment, ADR-0159 Section 5 item G2): `d`'s two tensor
// streams, in their FIXED (x, gradO) roles -- plan.inputs[0] is the forward
// activation's own input, plan.inputs[1] the incoming gradient, the SAME
// convention every activation backprop row in KernelSpecOpTable.cpp follows
// and activationGradientMapping's own operand order (0 = x, 1 = gradO)
// states. Never reordered to the classifier's own discretion:
// classifyActivationGradientBody PROVES the body reads INPUT(0)/INPUT(1) in
// exactly these roles (or declines), so this function never guesses which
// stream is which -- unlike BinaryElementwiseDescriptor's a/b, which name a
// SYMMETRIC binary op's two operands in whichever order the body itself
// holds them.
bool projectActivationGradientRegion(const RowDispatch& d, DispatchProgramMetadata& result) {
  const auto& plan = d.map;
  if (plan.inputs.size() < 2 || plan.inputs[0].bound || plan.inputs[0].viaOutput || plan.inputs[1].bound ||
      plan.inputs[1].viaOutput) {
    result.reason = "ELEMENTWISE_BINARY/1's activation-gradient body needs its (x, gradO) pair at INPUT ordinals "
                     "0 and 1, both unbound tensor streams";
    return false;
  }
  const auto& x = plan.inputs[0];
  const auto& gradO = plan.inputs[1];
  const KernelSpec* spec = plan.invocation.spec;
  if (spec == nullptr) {
    result.reason = "ELEMENTWISE_BINARY/1 has no admitted invocation body";
    return false;
  }
  // Every INPUT ordinal beyond the (x, gradO) pair the invocation binds as a
  // constant (lrelu_bp's/elu_bp's alpha tArg) is the classifier's bound
  // input, held in the element's storage exactly as classifyActivationDispatch
  // requires (EpilogueContracts.cpp).
  std::vector<std::pair<int, double>> bound;
  for (size_t i = 2; i < plan.inputs.size(); ++i) {
    if (!plan.inputs[i].bound) continue;
    const DataType held = i < plan.invocation.inputs.size() ? plan.invocation.inputs[i] : DataType::UNKNOWN;
    if (held != plan.invocation.storage) {
      result.reason = "the activation-gradient body binds input " + std::to_string(i) +
                       " outside the element's own storage type";
      return false;
    }
    bound.emplace_back(static_cast<int>(i), plan.inputs[i].constant);
  }
  const EpilogueDescriptor gradient = classifyActivationGradientBody(spec->body, d.scalars, bound);
  if (!gradient.recognised()) {
    result.reason = gradient.reason;
    return false;
  }
  // What the body is comes first, where its operands sit second: a body that is no activation
  // gradient says so at every operand placement, instead of naming the placement of whichever
  // registration probe form reached this check.
  if (!x.shapeKnown || !gradO.shapeKnown) {
    result.reason = "ELEMENTWISE_BINARY/1's activation-gradient body needs both (x, gradO) shapes known";
    return false;
  }
  // No real activation backprop row broadcasts x against gradO -- both are
  // read identically shaped over the full output space, the same identity
  // read ELEMENTWISE/1's own single stream requires (RowDispatch.cpp's
  // dispatchProgramMetadata MAP case).
  if (x.shape != plan.space || !kernelExprReadIsIndex(x.shape, x.read, plan.space) || gradO.shape != plan.space ||
      !kernelExprReadIsIndex(gradO.shape, gradO.read, plan.space)) {
    result.reason = "ELEMENTWISE_BINARY/1's activation-gradient body needs x and gradO placed elementwise, "
                     "identically shaped, over the full output space";
    return false;
  }
  result.semantic = "ELEMENTWISE_BINARY/1";
  result.inputs = {x.stream, gradO.stream};
  result.outputs = {0};
  result.attributes = {
      programInts("elementwise_body", {static_cast<LongType>(ElementwiseBody::ACTIVATION_GRADIENT)}),
      programInts("activation", {static_cast<LongType>(gradient.activation)}),
      programReals("activation_parameters", {gradient.activationScale, gradient.activationAlpha, gradient.clampLow,
                                             gradient.clampHigh, gradient.clampLowCompare,
                                             gradient.clampHighCompare}),
      programInts("clamp_nan", {static_cast<LongType>(gradient.clampNan)}),
      programInts("activation_numerics", {static_cast<LongType>(gradient.activationNumerics)})};
  return true;
}

}  // namespace

BinaryElementwiseDescriptor classifyBinaryElementwiseBody(const ExprGraph& graph) {
  BinaryElementwiseDescriptor result;
  const auto& nodes = graph.nodes();
  const int32_t rootIndex = graph.rootIndex();
  if (rootIndex < 0 || static_cast<size_t>(rootIndex) >= nodes.size()) {
    result.reason = "the elementwise-binary body has no root";
    return result;
  }
  const ExprNode& root = nodes[static_cast<size_t>(rootIndex)];
  if (root.computeType != DataType::UNKNOWN || root.noContraction) {
    result.reason = "the elementwise-binary body's root is precision-scoped or a non-contraction boundary";
    return result;
  }
  // Every op this classifier recognises binds `a`/`b` the SAME way: the
  // root's own two children, as plain INPUT leaves (AND/OR also accept
  // TRUTH(INPUT)). Never reordered to slot numbering -- see
  // BinaryElementwiseDescriptor's doc comment for why that is exactly what
  // makes rsub fall out for free.
  const auto bindOperands = [&](ExprOp op, int32_t childA, int32_t childB, bool allowTruth) -> bool {
    const int32_t a = allowTruth ? elementwiseTruthOrInputLeafOrdinal(graph, childA)
                                 : elementwiseInputLeafOrdinal(graph, childA);
    const int32_t b = allowTruth ? elementwiseTruthOrInputLeafOrdinal(graph, childB)
                                 : elementwiseInputLeafOrdinal(graph, childB);
    if (a < 0 || b < 0 || a == b) return false;
    result.op = op;
    result.a = a;
    result.b = b;
    return true;
  };
  switch (root.op) {
    case ExprOp::ADD:
    case ExprOp::SUB:
    case ExprOp::MUL:
    case ExprOp::DIV:
    case ExprOp::POW:
    case ExprOp::CMP_LT:
    case ExprOp::CMP_LE:
    case ExprOp::CMP_GT:
    case ExprOp::CMP_GE:
    case ExprOp::CMP_EQ:
    case ExprOp::CMP_NE:
      if (!bindOperands(root.op, root.a, root.b, /*allowTruth=*/false)) {
        result.reason = "the elementwise-binary body's two operands are not distinct INPUT leaves";
        return result;
      }
      result.pick = exprOpOrderedPick(root.op);  // unordered() for every op in this group
      return result;
    case ExprOp::AND:
    case ExprOp::OR:
      if (!bindOperands(root.op, root.a, root.b, /*allowTruth=*/true)) {
        result.reason = "the elementwise AND/OR body's two operands are not distinct INPUT (or TRUTH(INPUT)) leaves";
        return result;
      }
      return result;
    case ExprOp::MIN:
    case ExprOp::MAX:
      if (!bindOperands(root.op, root.a, root.b, /*allowTruth=*/false)) {
        result.reason = "the elementwise-binary MIN/MAX body's two operands are not distinct INPUT leaves";
        return result;
      }
      result.pick = exprOpOrderedPick(root.op);
      return result;
    case ExprOp::SELECT: {
      int32_t xIndex = -1, yIndex = -1;
      const SelectCompareIdiom idiom = classifySelectCompareIdiom(graph, rootIndex, xIndex, yIndex);
      if (idiom != SelectCompareIdiom::MAX && idiom != SelectCompareIdiom::MIN) {
        // MAX_SWAPPED (reluEquation's threshold select) and NONE both decline
        // here: MAX_SWAPPED is not a symmetric two-tensor binary op, and this
        // classifier never maps it (ElementwiseBinaryRegion.h's doc comment).
        result.reason = "the elementwise-binary body's SELECT is not the MIN/MAX compare idiom";
        return result;
      }
      if (!bindOperands(idiom == SelectCompareIdiom::MAX ? ExprOp::MAX : ExprOp::MIN, xIndex, yIndex,
                        /*allowTruth=*/false)) {
        result.reason = "the elementwise-binary MIN/MAX idiom's two operands are not distinct INPUT leaves";
        return result;
      }
      result.pick = selectIdiomOrderedPick(idiom);
      return result;
    }
    default:
      result.reason = "the elementwise-binary body's root op has no central binary-elementwise projection";
      return result;
  }
}

BinaryIdiomDescriptor classifyBinaryIdiomBody(const ExprGraph& graph) {
  BinaryIdiomDescriptor result;
  const auto& nodes = graph.nodes();
  // Every node looked through must be plain: never precision-scoped or a
  // non-contraction boundary (classifyBinaryElementwiseBody's exactness guard).
  const auto plain = [&](int32_t index) -> const ExprNode* {
    if (index < 0 || static_cast<size_t>(index) >= nodes.size()) return nullptr;
    const ExprNode& node = nodes[static_cast<size_t>(index)];
    return node.computeType != DataType::UNKNOWN || node.noContraction ? nullptr : &node;
  };
  const auto leaf = [&](int32_t index) { return elementwiseInputLeafOrdinal(graph, index); };
  const ExprNode* root = plain(graph.rootIndex());
  if (root == nullptr) {
    result.reason = "the idiom body has no plain root";
    return result;
  }
  // SQUARED_DIFFERENCE: MUL(n, n), n = STORAGE_ROUND(SUB(INPUT a, INPUT b)).
  if (root->op == ExprOp::MUL && root->a == root->b) {
    const ExprNode* rounded = plain(root->a);
    const ExprNode* difference = rounded != nullptr && rounded->op == ExprOp::STORAGE_ROUND ? plain(rounded->a) : nullptr;
    if (difference != nullptr && difference->op == ExprOp::SUB) {
      const int32_t a = leaf(difference->a), b = leaf(difference->b);
      if (a >= 0 && b >= 0 && a != b) {
        result.idiom = BinaryIdiom::SQUARED_DIFFERENCE;
        result.a = a;
        result.b = b;
        return result;
      }
    }
  }
  // PRELU: SELECT(CMP_LT(INPUT x, CONST_F 0), MUL(INPUT alpha, INPUT x), INPUT x).
  if (root->op == ExprOp::SELECT) {
    const ExprNode* compare = plain(root->a);
    const ExprNode* scaled = plain(root->b);
    const ExprNode* zero = compare != nullptr ? plain(compare->b) : nullptr;
    if (compare != nullptr && compare->op == ExprOp::CMP_LT && zero != nullptr && zero->op == ExprOp::CONST_F &&
        zero->f == 0.0 && scaled != nullptr && scaled->op == ExprOp::MUL) {
      const int32_t x = leaf(compare->a), alpha = leaf(scaled->a);
      if (x >= 0 && alpha >= 0 && alpha != x && leaf(scaled->b) == x && leaf(root->c) == x) {
        result.idiom = BinaryIdiom::PRELU;
        result.a = x;
        result.b = alpha;
        return result;
      }
    }
  }
  // AXPY: ADD(MUL(INPUT s, INPUT y), INPUT x).
  if (root->op == ExprOp::ADD) {
    const ExprNode* product = plain(root->a);
    if (product != nullptr && product->op == ExprOp::MUL) {
      const int32_t s = leaf(product->a), y = leaf(product->b), x = leaf(root->b);
      if (s >= 0 && y >= 0 && x >= 0 && s != y && s != x && x != y) {
        result.idiom = BinaryIdiom::AXPY;
        result.a = x;
        result.b = y;
        result.scalar = s;
        return result;
      }
    }
  }
  result.reason = "the body is not a recognised elementwise idiom (squared difference, prelu, axpy)";
  return result;
}

namespace {
// ELEMENTWISE_BINARY/1's IDIOM body shape: the two idiom operands as the
// region's (a, b) streams with BINARY_OP's placement rules, plus AXPY's
// scale -- a bound (tArg/default) value carried as `idiom_scalar`, or a third
// tensor operand that must read ONE element (`idiom_scalar_operand`).
// Reached from projectElementwiseBinaryRegion (two streams) and, for a
// tensor-scaled AXPY, from projectTernarySelectRegion (three streams, root not
// SELECT).
bool projectBinaryIdiomRegion(const RowDispatch& d, const BinaryIdiomDescriptor& idiom,
                              DispatchProgramMetadata& result) {
  const auto& plan = d.map;
  const auto inSlot = [&](int32_t ordinal) { return ordinal >= 0 && static_cast<size_t>(ordinal) < plan.inputs.size(); };
  if (!inSlot(idiom.a) || !inSlot(idiom.b) || (idiom.idiom == BinaryIdiom::AXPY && !inSlot(idiom.scalar))) {
    result.reason = "the idiom body reaches an INPUT ordinal outside the slot";
    return false;
  }
  const auto& inputA = plan.inputs[static_cast<size_t>(idiom.a)];
  const auto& inputB = plan.inputs[static_cast<size_t>(idiom.b)];
  for (const auto* input : {&inputA, &inputB}) {
    if (input->bound || input->viaOutput || input->rawTruthiness || !input->shapeKnown) {
      result.reason = "an ELEMENTWISE_BINARY/1 idiom operand is not an unbound tensor stream of known shape";
      return false;
    }
  }
  const ElementwiseOperandAlignment alignA = classifyElementwisePlacement(inputA.shape, inputA.read, plan.space);
  if (!alignA.ok()) {
    result.reason = alignA.reason;
    return false;
  }
  const ElementwiseOperandAlignment alignB = classifyElementwisePlacement(inputB.shape, inputB.read, plan.space);
  if (!alignB.ok()) {
    result.reason = alignB.reason;
    return false;
  }
  bool scalarOperand = false;
  double scalar = 0.0;
  int32_t scalarStream = -1;
  if (idiom.idiom == BinaryIdiom::AXPY) {
    const size_t s = static_cast<size_t>(idiom.scalar);
    const auto& scale = plan.inputs[s];
    if (scale.viaOutput) {
      result.reason = "the axpy idiom's scale is computed via the output";
      return false;
    }
    if (scale.bound) {
      // Bound from the tArg or the row default (bindKernelExprTArgInputs),
      // held in the element's storage like native's argumentsAsT<Z>.
      const DataType held = s < plan.invocation.inputs.size() ? plan.invocation.inputs[s] : DataType::UNKNOWN;
      if (held != plan.invocation.storage) {
        result.reason = "the axpy idiom's bound scale is held outside the element's storage type";
        return false;
      }
      scalar = scale.constant;
    } else {
      if (!scale.shapeKnown) {
        result.reason = "the axpy idiom's scale tensor has no known shape";
        return false;
      }
      const ElementwiseOperandAlignment alignS = classifyElementwisePlacement(scale.shape, scale.read, plan.space);
      if (!alignS.ok() || alignS.placement != ElementwisePlacement::SINGLE_ELEMENT) {
        result.reason = "the axpy idiom's scale tensor is not read as one element";
        return false;
      }
      scalarOperand = true;
      scalarStream = scale.stream;
    }
  }
  int32_t streamCount = 0;
  for (const auto& input : plan.inputs)
    if (!input.bound && !input.viaOutput) ++streamCount;
  if (streamCount != (scalarOperand ? 3 : 2)) {
    result.reason = "the ELEMENTWISE_BINARY/1 idiom reads a tensor stream outside its operands";
    return false;
  }
  ElementwisePlacements placements;
  placements.a = alignA.placement;
  placements.b = alignB.placement;
  const OrderedPick pick;

  result.semantic = "ELEMENTWISE_BINARY/1";
  result.inputs = {inputA.stream, inputB.stream};
  if (scalarOperand) result.inputs.push_back(scalarStream);
  result.outputs = {0};
  result.attributes = {
      programInts("elementwise_body", {static_cast<LongType>(ElementwiseBody::IDIOM)}),
      programInts("binary_idiom", {static_cast<LongType>(idiom.idiom)}),
      programText("binary_policy", kElementwiseIdiomPolicy),
      programInts("operand_reading", {static_cast<LongType>(inputA.read.order), static_cast<LongType>(inputB.read.order)}),
      programInts("pick", {static_cast<LongType>(pick.hazards), pick.nanWinner, pick.tieWinner}),
      programInts("broadcast", {static_cast<LongType>(placements.a), static_cast<LongType>(placements.b)}),
      programInts("input_aligned_shape_0", alignA.alignedShape), programInts("input_aligned_strides_0", inputA.read.scales),
      programInts("input_aligned_shape_1", alignB.alignedShape), programInts("input_aligned_strides_1", inputB.read.scales)};
  if (idiom.idiom == BinaryIdiom::AXPY) {
    result.attributes.push_back(programInts("idiom_scalar_operand", {scalarOperand ? 1 : 0}));
    if (!scalarOperand) result.attributes.push_back(programReals("idiom_scalar", {scalar}));
  }
  // The same value-stability fact BINARY_OP publishes (see below), for every
  // operand a vendor reads as one host element: a SINGLE_ELEMENT a/b, and
  // AXPY's scale tensor (API index 2).
  std::vector<LongType> stableApiIndices;
  const auto stable = [&](int32_t stream) {
    return stream >= 0 && static_cast<size_t>(stream) < d.slot.inputs.size() &&
           d.slot.inputs[static_cast<size_t>(stream)].valuesKeyed;
  };
  if (placements.a == ElementwisePlacement::SINGLE_ELEMENT && stable(inputA.stream)) stableApiIndices.push_back(0);
  if (placements.b == ElementwisePlacement::SINGLE_ELEMENT && stable(inputB.stream)) stableApiIndices.push_back(1);
  if (scalarOperand && stable(scalarStream)) stableApiIndices.push_back(2);
  if (!stableApiIndices.empty()) result.attributes.push_back(programInts("value_stable_inputs", stableApiIndices));
  return true;
}
}  // namespace

bool projectElementwiseBinaryRegion(const RowDispatch& d, DispatchProgramMetadata& result) {
  const auto& plan = d.map;
  if (!plan.admitted()) {
    result.reason = plan.rejection.empty() ? "the MAP body is not admitted" : plan.rejection;
    return false;
  }
  if (plan.indexRead.present) {
    result.reason = "an index-read MAP has no central ELEMENTWISE_BINARY/1 projection";
    return false;
  }
  if (plan.outputs.size() != 1) {
    result.reason = "ELEMENTWISE_BINARY/1 is a single-output per-element map";
    return false;
  }
  const auto& output = plan.outputs[0];
  if (output.summed) {
    result.reason = "a reduced MAP output has no central ELEMENTWISE_BINARY/1 projection";
    return false;
  }
  LongType outputElements = 1;
  for (LongType extent : output.shape) outputElements *= extent;
  if (outputElements == 0) {
    result.reason = "a zero-length MAP output has no central ELEMENTWISE_BINARY/1 projection";
    return false;
  }
  // Exactly two unbound, non-viaOutput tensor stream inputs -- or exactly one,
  // when the row's other classified operand is a bound tArg literal rather
  // than a stream (mul_scalar/add_scalar/sub_scalar/div_scalar/rdiv_scalar/
  // rsub_scalar/pow/MaxPairwise/MinPairwise and every *_scalar comparison):
  // the bound-operand branch below projects that shape by materializing the
  // literal centrally instead of teaching a vendor primitive a new attribute
  // (see the doc comment there). Any number of scalars are allowed either
  // way; the OUTPUT-compute rule (viaOutput) has no central projection, same
  // as ELEMENTWISE/1's single stream.
  int32_t streamCount = 0;
  for (const auto& input : plan.inputs)
    if (!input.bound && !input.viaOutput) ++streamCount;
  if (streamCount != 1 && streamCount != 2) {
    result.reason = "ELEMENTWISE_BINARY/1 admits exactly one or two tensor stream inputs";
    return false;
  }
  for (const auto& input : plan.inputs) {
    if (input.bound || input.viaOutput) continue;
    if (input.rawTruthiness) {
      result.reason = "a selection-condition MAP input has no central ELEMENTWISE_BINARY/1 projection";
      return false;
    }
    if (!input.shapeKnown) {
      result.reason = "ELEMENTWISE_BINARY/1 needs every tensor stream input's shape known";
      return false;
    }
  }
  const KernelSpec* spec = plan.invocation.spec;
  if (spec == nullptr) {
    result.reason = "ELEMENTWISE_BINARY/1 has no admitted invocation body";
    return false;
  }
  const BinaryElementwiseDescriptor descriptor = classifyBinaryElementwiseBody(spec->body);
  if (!descriptor.ok()) {
    // A two-tensor-stream MAP body this classifier does not recognise as
    // BINARY_OP may still be a legitimate ACTIVATION_GRADIENT body (relu_bp's
    // select(x > 0, gradO, 0), sigmoid_bp's gradO * sigmoidDerivativeEquation(x),
    // and their kin, ElementwiseBinaryRegion.h's ElementwiseBody doc comment):
    // the central activation classifier (EpilogueDescriptor.cpp's
    // classifyActivationGradientBody) proves that shape instead, structurally,
    // never from an op name and never from classifyBinaryElementwiseBody's own
    // more specific (and, for a real gradient body, misleading) decline reason.
    // A fixed two-stream composition (squared difference, prelu, axpy) is
    // proved first (classifyBinaryIdiomBody); no activation gradient has
    // any of those shapes.
    const BinaryIdiomDescriptor idiom = classifyBinaryIdiomBody(spec->body);
    if (idiom.ok()) return projectBinaryIdiomRegion(d, idiom, result);
    if (projectActivationGradientRegion(d, result)) return true;
    // Three classifiers declined. The last one's reason alone reads as if the row were a
    // gradient (floordiv, mod and truncatediv reported "the activation-gradient body's root
    // is ..."); state what the body was tried as and why each did not fit.
    result.reason = "the two-stream MAP body is no single binary op (" + descriptor.reason +
                    "), no fixed binary idiom (" + idiom.reason + ") and no activation gradient (" + result.reason +
                    ")";
    return false;
  }
  if (descriptor.a < 0 || static_cast<size_t>(descriptor.a) >= plan.inputs.size() || descriptor.b < 0 ||
      static_cast<size_t>(descriptor.b) >= plan.inputs.size()) {
    result.reason = "the elementwise-binary body reaches an INPUT ordinal outside the slot";
    return false;
  }
  const auto& inputA = plan.inputs[static_cast<size_t>(descriptor.a)];
  const auto& inputB = plan.inputs[static_cast<size_t>(descriptor.b)];
  if (inputA.viaOutput || inputB.viaOutput) {
    result.reason = "ELEMENTWISE_BINARY/1's classified operand is not an unbound tensor stream";
    return false;
  }
  // A legacy-scalar/comparison row (mul_scalar, add_scalar, sub_scalar, div_scalar, rdiv_scalar,
  // rsub_scalar, pow, MaxPairwise/MinPairwise, every *_scalar comparison) whose tArg-literal
  // operand resolves `bound` here is the SAME BINARY_OP body classifyBinaryElementwiseBody already
  // proves for two real tensor streams -- it is only missing a backing NDArray. Rather than
  // teaching every vendor primitive a new "bound scalar" attribute, this classifies the bound
  // operand's placement as SINGLE_ELEMENT -- exactly the placement a real one-element tensor
  // operand already gets (oneDNN's existing binary_mul_single/binary_add_single/binary_div_single
  // rows) -- and leaves it to the central delegation executor (DerivedDelegationHelper.cpp's
  // resolveDelegationCall) to materialize a genuine one-element array of the resolved
  // value/dtype before any vendor primitive ever runs, so every vendor's existing
  // SINGLE_ELEMENT-placement registration admits it with no code of its own.
  if (inputA.bound != inputB.bound) {
    const bool boundIsA = inputA.bound;
    const auto& bound = boundIsA ? inputA : inputB;
    const auto& stream = boundIsA ? inputB : inputA;
    if (!stream.shapeKnown) {
      result.reason = "ELEMENTWISE_BINARY/1 needs its one tensor stream operand's shape known";
      return false;
    }
    const ElementwiseOperandAlignment alignStream = classifyElementwisePlacement(stream.shape, stream.read, plan.space);
    if (!alignStream.ok()) {
      result.reason = alignStream.reason;
      return false;
    }
    const std::vector<LongType> boundAlignedShape(plan.space.size(), 1);
    const std::vector<LongType> boundAlignedStrides(plan.space.size(), 0);
    ElementwisePlacements placements;
    placements.a = boundIsA ? ElementwisePlacement::SINGLE_ELEMENT : alignStream.placement;
    placements.b = boundIsA ? alignStream.placement : ElementwisePlacement::SINGLE_ELEMENT;

    result.semantic = "ELEMENTWISE_BINARY/1";
    result.inputs = {boundIsA ? -1 : stream.stream, boundIsA ? stream.stream : -1};
    result.outputs = {0};
    const std::string streamShapeName = boundIsA ? "input_aligned_shape_1" : "input_aligned_shape_0";
    const std::string streamStrideName = boundIsA ? "input_aligned_strides_1" : "input_aligned_strides_0";
    const std::string boundShapeName = boundIsA ? "input_aligned_shape_0" : "input_aligned_shape_1";
    const std::string boundStrideName = boundIsA ? "input_aligned_strides_0" : "input_aligned_strides_1";
    result.attributes = {
        programInts("elementwise_body", {static_cast<LongType>(ElementwiseBody::BINARY_OP)}),
        programInts("binary_op", {static_cast<LongType>(descriptor.op)}),
        programText("binary_policy", classifyBinaryElementwisePolicy(descriptor.op, d.compute)),
        programInts("operand_reading", {static_cast<LongType>(boundIsA ? 0 : stream.read.order),
                     static_cast<LongType>(boundIsA ? stream.read.order : 0)}),
        programInts("pick", {static_cast<LongType>(descriptor.pick.hazards), descriptor.pick.nanWinner,
                     descriptor.pick.tieWinner}),
        programInts("broadcast", {static_cast<LongType>(placements.a), static_cast<LongType>(placements.b)}),
        programInts(boundShapeName, boundAlignedShape), programInts(boundStrideName, boundAlignedStrides),
        programInts(streamShapeName, alignStream.alignedShape), programInts(streamStrideName, stream.read.scales),
        // Central materialization fact, read only by the shared delegation executor (never a
        // vendor): which API operand position has no backing array (0 = a, 1 = b) and the value
        // to write into the one-element array materialized for it, already rounded to the row's
        // own storage type (bindKernelExprTArgInputs's roundToStorage). Deliberately NOT added to
        // "value_stable_inputs": a tArg literal is fixed for THIS call only, never proven stable
        // across a captured plan's replays, so the existing central valueBakedReplayRejection gate
        // (DelegationBackend.cpp) correctly keeps declining it for any vendor whose primitive
        // replays without re-running host code; a vendor that re-executes every call (oneDNN today)
        // is unaffected.
        programInts("materialized_scalar_inputs", {boundIsA ? 0 : 1}),
        programReals("materialized_scalar_values", {bound.constant})};
    return true;
  }
  if (!inputA.shapeKnown || !inputB.shapeKnown) {
    result.reason = "ELEMENTWISE_BINARY/1 needs both classified operands' shapes known";
    return false;
  }
  const ElementwiseOperandAlignment alignA = classifyElementwisePlacement(inputA.shape, inputA.read, plan.space);
  if (!alignA.ok()) {
    result.reason = alignA.reason;
    return false;
  }
  const ElementwiseOperandAlignment alignB = classifyElementwisePlacement(inputB.shape, inputB.read, plan.space);
  if (!alignB.ok()) {
    result.reason = alignB.reason;
    return false;
  }
  ElementwisePlacements placements;
  placements.a = alignA.placement;
  placements.b = alignB.placement;

  result.semantic = "ELEMENTWISE_BINARY/1";
  result.inputs = {inputA.stream, inputB.stream};
  result.outputs = {0};
  result.attributes = {
      programInts("elementwise_body", {static_cast<LongType>(ElementwiseBody::BINARY_OP)}),
      programInts("binary_op", {static_cast<LongType>(descriptor.op)}),
      programText("binary_policy", classifyBinaryElementwisePolicy(descriptor.op, d.compute)),
      // operand_reading: each operand's KernelExprRead::order ('c'/'f'), the
      // one per-operand reading fact `broadcast` (the placement pair, below)
      // does not carry -- needed by a lane that must itself walk an operand
      // in other than C order to reproduce the alignment this region proves.
      programInts("operand_reading", {static_cast<LongType>(inputA.read.order), static_cast<LongType>(inputB.read.order)}),
      programInts("pick", {static_cast<LongType>(descriptor.pick.hazards), descriptor.pick.nanWinner,
                   descriptor.pick.tieWinner}),
      programInts("broadcast", {static_cast<LongType>(placements.a), static_cast<LongType>(placements.b)}),
      programInts("input_aligned_shape_0", alignA.alignedShape), programInts("input_aligned_strides_0", inputA.read.scales),
      programInts("input_aligned_shape_1", alignB.alignedShape), programInts("input_aligned_strides_1", inputB.read.scales)};
  // ADR-0159 item E (value-stable fact): "broadcast" marks WHICH operand(s) a
  // vendor reads as a SINGLE_ELEMENT host value (pow's exponent); it says nothing about whether
  // that value is stable across the plan's lifetime. "value_stable_inputs" is that separate fact
  // (API input index space, 0/1 matching result.inputs/placements order), read from
  // SlotOperand::valuesKeyed -- the same frozen-constant-or-external-shape-control fact
  // RowDispatchDescribe.cpp's describeSlot already computes for every input. A capture-replaying
  // vendor (VendorPrimitive::replaysWithoutHostRerun) must decline a SINGLE_ELEMENT operand absent
  // from this list (DelegationBackend.cpp's valueBakedReplayRejection, run centrally); a vendor
  // that re-executes on every call (oneDNN today) never consults this at all, so admission for
  // every existing oneDNN POW call is unchanged.
  std::vector<LongType> stableApiIndices;
  if (placements.a == ElementwisePlacement::SINGLE_ELEMENT && static_cast<size_t>(inputA.stream) < d.slot.inputs.size() &&
      d.slot.inputs[static_cast<size_t>(inputA.stream)].valuesKeyed)
    stableApiIndices.push_back(0);
  if (placements.b == ElementwisePlacement::SINGLE_ELEMENT && static_cast<size_t>(inputB.stream) < d.slot.inputs.size() &&
      d.slot.inputs[static_cast<size_t>(inputB.stream)].valuesKeyed)
    stableApiIndices.push_back(1);
  if (!stableApiIndices.empty()) result.attributes.push_back(programInts("value_stable_inputs", stableApiIndices));
  return true;
}

ProgramApiMapping binaryElementwiseMapping(const char* api, const char* entry, int revision, ExprOp op,
                                           DataType storage, DataType compute, DataType result,
                                           ElementwisePlacements placements, bool approximateTranscendental) {
  ProgramApiMapping mapping;
  mapping.semantic = "ELEMENTWISE_BINARY/1";
  mapping.route = ProgramRoute::DELEGATE;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  mapping.operands = {0, 1};
  mapping.results = {0};
  mapping.computeTypes = {compute};
  mapping.storageTypes = {storage};
  mapping.approximateTranscendental = approximateTranscendental;
  const LongType storedIn = static_cast<LongType>(storage);
  const LongType storedOut = static_cast<LongType>(result);
  const LongType plain = static_cast<LongType>(QuantFormat::NONE);
  // The (op, placements) pair is the ONE pattern match (admission stack step
  // 3): the central classifier already proved the row's body IS exactly
  // `op` over two operands read as `placements` states, so a vendor entry
  // only pins which op/placement/dtype tuple its own primitive implements --
  // the same declarative shape reduceRegionMapping pins monoid+finalize+
  // storage and elementwiseRegionMapping pins activation+storage.
  // `broadcast` is both constrained (gates which mapping entry matches a
  // call's actual placement pair) AND projected below (decodeElementwiseBinaryRegion
  // must recover `placements` from the resolved call, the same dual role
  // elementwiseRegionMapping gives its own "activation" attribute).
  mapping.constraints = {programInts("elementwise_body", {static_cast<LongType>(ElementwiseBody::BINARY_OP)}),
                         programInts("binary_op", {static_cast<LongType>(op)}),
                         programText("binary_policy", classifyBinaryElementwisePolicy(op, compute)),
                         programInts("broadcast", {static_cast<LongType>(placements.a), static_cast<LongType>(placements.b)}),
                         programInts("compute_type", {static_cast<LongType>(compute)}),
                         programInts("storage_type", {static_cast<LongType>(storage)}),
                         programInts("input_storage_0", {storedIn, plain}), programInts("input_storage_1", {storedIn, plain}),
                         programInts("output_storage_0", {storedOut})};
  // Every other ELEMENTWISE_BINARY/1 attribute (the op/pick/placement-pair
  // themselves for decode, the classifier-derived per-operand aligned
  // shape/strides and reading order, and the two operands' plus the one
  // result's own shape/strides/order) passes through for the vendor's own
  // capability check (admission stack step 5) and build. "elementwise_body"
  // (oneDNN's pow-vs-*_bp discriminator) is read as a matched constraint
  // (ResolvedProgramCall::constraints), not projected.
  for (const char* name :
       {"binary_op", "operand_reading", "pick", "broadcast", "input_aligned_shape_0", "input_aligned_strides_0",
        "input_aligned_shape_1", "input_aligned_strides_1", "input_shape_0", "input_strides_0", "input_order_0",
        "input_shape_1", "input_strides_1", "input_order_1", "output_shape_0", "output_strides_0", "output_order_0"})
    mapping.attributes.push_back({name, name, ProgramAttribute{}});
  return mapping;
}

ElementwiseBinaryRegion decodeElementwiseBinaryRegion(const ResolvedProgramCall& call) {
  using Kind = ProgramAttribute::Kind;
  ElementwiseBinaryRegion region;
  if (const ProgramAttribute* duplicate = duplicateCallAttribute(call)) {
    region.reason = "the elementwise-binary region has a duplicate attribute " + duplicate->name;
    return region;
  }
  const auto find = [&](const char* name, Kind kind) -> const ProgramAttribute* {
    const ProgramAttribute* found = findCallAttribute(call, name);
    if (found == nullptr || found->kind != kind) {
      if (region.reason.empty())
        region.reason = std::string("the elementwise-binary region is missing central attribute ") + name;
      return nullptr;
    }
    return found;
  };
  const auto integers = [&](const char* name) -> std::vector<LongType> {
    const ProgramAttribute* attribute = find(name, Kind::INTEGERS);
    return attribute != nullptr ? attribute->integers : std::vector<LongType>{};
  };
  const std::vector<LongType> binaryOp = integers("binary_op");
  if (region.reason.empty() && binaryOp.size() != 1)
    region.reason = "the elementwise-binary region has no single-valued binary_op";
  if (!region.reason.empty()) return region;
  region.op = static_cast<ExprOp>(binaryOp[0]);
  // This decoder only ever decodes a BINARY_OP body -- a resolved
  // ACTIVATION_GRADIENT call has no "binary_op" attribute at all (it was
  // never projected or constrained for that body shape) and already failed
  // the `find` above. A lane mapping activationGradientMapping entries calls
  // decodeActivationGradientRegion instead (ElementwiseBinaryRegion.h's
  // ElementwiseBinaryRegion doc comment).
  region.body = ElementwiseBody::BINARY_OP;
  const std::vector<LongType> pick = integers("pick");
  if (region.reason.empty() && pick.size() != 3) region.reason = "the elementwise-binary region has no pick triple";
  if (!region.reason.empty()) return region;
  region.pick.hazards = static_cast<FusionHazardMask>(pick[0]);
  region.pick.nanWinner = static_cast<int>(pick[1]);
  region.pick.tieWinner = static_cast<int>(pick[2]);
  const std::vector<LongType> broadcast = integers("broadcast");
  if (region.reason.empty() && broadcast.size() != 2)
    region.reason = "the elementwise-binary region has no broadcast placement pair";
  if (!region.reason.empty()) return region;
  region.placements.a = static_cast<ElementwisePlacement>(broadcast[0]);
  region.placements.b = static_cast<ElementwisePlacement>(broadcast[1]);
  region.alignedShape0 = integers("input_aligned_shape_0");
  region.alignedStrides0 = integers("input_aligned_strides_0");
  region.alignedShape1 = integers("input_aligned_shape_1");
  region.alignedStrides1 = integers("input_aligned_strides_1");
  if (region.reason.empty() && (region.alignedShape0.size() != region.alignedStrides0.size() ||
                               region.alignedShape1.size() != region.alignedStrides1.size()))
    region.reason = "the elementwise-binary region's aligned shape and strides disagree in rank";
  return region;
}

ProgramApiMapping activationGradientMapping(const char* api, const char* entry, int revision, DataType storage,
                                            EpilogueActivation activation, bool approximateTranscendental) {
  ProgramApiMapping mapping;
  mapping.semantic = "ELEMENTWISE_BINARY/1";
  mapping.route = ProgramRoute::DELEGATE;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  mapping.operands = {0, 1};
  mapping.results = {0};
  mapping.computeTypes = mapping.storageTypes = {storage};
  mapping.approximateTranscendental = approximateTranscendental;
  const LongType stored = static_cast<LongType>(storage);
  const LongType plain = static_cast<LongType>(QuantFormat::NONE);
  // The (storage, activation) pair is the ONE pattern match (admission stack
  // step 3): the central classifier (classifyActivationGradientBody, called
  // from projectActivationGradientRegion above) already proved the row's
  // body IS exactly "gradI = gradO (op) f'(activation)(x)", so a vendor
  // entry only needs to pin which activation and which storage type its own
  // primitive implements -- mirroring elementwiseRegionMapping's own
  // (storage, activation) pair for ELEMENTWISE/1's forward body.
  mapping.constraints = {
      // Pins this entry to the ACTIVATION_GRADIENT body shape, never
      // BINARY_OP's -- see the enum's own doc comment (ElementwiseBinaryRegion.h)
      // for why this must be pinned.
      programInts("elementwise_body", {static_cast<LongType>(ElementwiseBody::ACTIVATION_GRADIENT)}),
      programInts("activation", {static_cast<LongType>(activation)}),
      programInts("compute_type", {stored}),
      programInts("storage_type", {stored}),
      // {type, quant format}: x's and gradO's own storage pair.
      programInts("input_storage_0", {stored, plain}),
      programInts("input_storage_1", {stored, plain}),
      programInts("output_storage_0", {stored})};
  // Every other ACTIVATION_GRADIENT attribute (the activation parameters/
  // clamp-NaN-rule/numerics the classifier derived, and x's/gradO's/gradI's
  // own shape/strides/order) passes through for the vendor's own capability
  // check (admission stack step 5) and build -- a vendor executor reads
  // these itself to pick its own algorithm. A constraint is only matched,
  // never carried into the resolved call's projected attributes, so the
  // pinned activation is projected too (the body shape is read as a matched
  // constraint, ResolvedProgramCall::constraints).
  for (const char* name :
       {"activation", "activation_parameters", "clamp_nan", "activation_numerics", "input_shape_0",
        "input_strides_0", "input_order_0", "input_shape_1", "input_strides_1", "input_order_1", "output_shape_0",
        "output_strides_0", "output_order_0"})
    mapping.attributes.push_back({name, name, ProgramAttribute{}});
  return mapping;
}

ProgramApiMapping binaryIdiomMapping(const char* api, const char* entry, int revision, BinaryIdiom idiom,
                                     DataType storage, ElementwisePlacements placements, bool scalarOperand) {
  ProgramApiMapping mapping;
  mapping.semantic = "ELEMENTWISE_BINARY/1";
  mapping.route = ProgramRoute::DELEGATE;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  const bool axpy = idiom == BinaryIdiom::AXPY;
  mapping.operands = axpy && scalarOperand ? std::vector<int>{0, 1, 2} : std::vector<int>{0, 1};
  mapping.results = {0};
  mapping.computeTypes = mapping.storageTypes = {storage};
  const LongType stored = static_cast<LongType>(storage);
  const LongType plain = static_cast<LongType>(QuantFormat::NONE);
  // (idiom, placements, storage) is the ONE pattern match: the classifier
  // proved the body IS this idiom over operands read as `placements` states.
  // Every constraint reaches the vendor as a matched constraint
  // (ResolvedProgramCall::constraints); none is also projected.
  mapping.constraints = {programInts("elementwise_body", {static_cast<LongType>(ElementwiseBody::IDIOM)}),
                         programInts("binary_idiom", {static_cast<LongType>(idiom)}),
                         programText("binary_policy", kElementwiseIdiomPolicy),
                         programInts("broadcast", {static_cast<LongType>(placements.a), static_cast<LongType>(placements.b)}),
                         programInts("compute_type", {stored}),
                         programInts("storage_type", {stored}),
                         programInts("input_storage_0", {stored, plain}),
                         programInts("input_storage_1", {stored, plain}),
                         programInts("output_storage_0", {stored})};
  if (axpy) {
    mapping.constraints.push_back(programInts("idiom_scalar_operand", {scalarOperand ? 1 : 0}));
    if (scalarOperand) mapping.constraints.push_back(programInts("input_storage_2", {stored, plain}));
  }
  std::vector<std::string> names = {"operand_reading", "pick", "input_aligned_shape_0", "input_aligned_strides_0",
                                    "input_aligned_shape_1", "input_aligned_strides_1", "input_shape_0",
                                    "input_strides_0", "input_order_0", "input_shape_1", "input_strides_1",
                                    "input_order_1", "output_shape_0", "output_strides_0", "output_order_0"};
  if (axpy && !scalarOperand) names.push_back("idiom_scalar");
  if (axpy && scalarOperand)
    for (const char* name : {"input_shape_2", "input_strides_2", "input_order_2"}) names.push_back(name);
  for (const std::string& name : names) mapping.attributes.push_back({name, name, ProgramAttribute{}});
  return mapping;
}

ElementwiseBinaryRegion decodeBinaryIdiomRegion(const ResolvedProgramCall& call) {
  using Kind = ProgramAttribute::Kind;
  ElementwiseBinaryRegion region;
  region.body = ElementwiseBody::IDIOM;
  if (const ProgramAttribute* duplicate = duplicateCallAttribute(call)) {
    region.reason = "the elementwise idiom region has a duplicate attribute " + duplicate->name;
    return region;
  }
  const auto find = [&](const char* name, Kind kind) -> const ProgramAttribute* {
    const ProgramAttribute* found = findCallAttribute(call, name);
    if (found == nullptr || found->kind != kind) {
      if (region.reason.empty())
        region.reason = std::string("the elementwise idiom region is missing central attribute ") + name;
      return nullptr;
    }
    return found;
  };
  const auto integers = [&](const char* name) -> std::vector<LongType> {
    const ProgramAttribute* attribute = find(name, Kind::INTEGERS);
    return attribute != nullptr ? attribute->integers : std::vector<LongType>{};
  };
  const std::vector<LongType> body = integers("elementwise_body");
  const std::vector<LongType> idiom = integers("binary_idiom");
  const std::vector<LongType> pick = integers("pick");
  const std::vector<LongType> broadcast = integers("broadcast");
  if (!region.reason.empty()) return region;
  if (body.size() != 1 || body[0] != static_cast<LongType>(ElementwiseBody::IDIOM) || idiom.size() != 1 ||
      pick.size() != 3 || broadcast.size() != 2) {
    region.reason = "the elementwise idiom region's body/idiom/pick/broadcast attributes are malformed";
    return region;
  }
  region.idiom = static_cast<BinaryIdiom>(idiom[0]);
  region.pick.hazards = static_cast<FusionHazardMask>(pick[0]);
  region.pick.nanWinner = static_cast<int>(pick[1]);
  region.pick.tieWinner = static_cast<int>(pick[2]);
  region.placements.a = static_cast<ElementwisePlacement>(broadcast[0]);
  region.placements.b = static_cast<ElementwisePlacement>(broadcast[1]);
  region.alignedShape0 = integers("input_aligned_shape_0");
  region.alignedStrides0 = integers("input_aligned_strides_0");
  region.alignedShape1 = integers("input_aligned_shape_1");
  region.alignedStrides1 = integers("input_aligned_strides_1");
  if (region.idiom == BinaryIdiom::AXPY) {
    const std::vector<LongType> operand = integers("idiom_scalar_operand");
    if (region.reason.empty() && operand.size() != 1)
      region.reason = "the axpy idiom region has no single-valued idiom_scalar_operand";
    if (!region.reason.empty()) return region;
    region.idiomScalarOperand = operand[0] != 0;
    if (!region.idiomScalarOperand) {
      const ProgramAttribute* scalar = find("idiom_scalar", Kind::REALS);
      if (scalar != nullptr && scalar->reals.size() == 1) {
        region.idiomScalar = scalar->reals[0];
      } else if (region.reason.empty()) {
        region.reason = "the axpy idiom region has no single idiom_scalar";
      }
    }
  }
  if (region.reason.empty() && (region.alignedShape0.size() != region.alignedStrides0.size() ||
                               region.alignedShape1.size() != region.alignedStrides1.size()))
    region.reason = "the elementwise idiom region's aligned shape and strides disagree in rank";
  return region;
}

ElementwiseBinaryRegion decodeActivationGradientRegion(const ResolvedProgramCall& call) {
  using Kind = ProgramAttribute::Kind;
  ElementwiseBinaryRegion region;
  region.body = ElementwiseBody::ACTIVATION_GRADIENT;
  if (const ProgramAttribute* duplicate = duplicateCallAttribute(call)) {
    region.reason = "the activation-gradient region has a duplicate attribute " + duplicate->name;
    return region;
  }
  const auto find = [&](const char* name, Kind kind) -> const ProgramAttribute* {
    const ProgramAttribute* found = findCallAttribute(call, name);
    if (found == nullptr || found->kind != kind) {
      if (region.reason.empty())
        region.reason = std::string("the activation-gradient region is missing central attribute ") + name;
      return nullptr;
    }
    return found;
  };
  const ProgramAttribute* activationAttr = find("activation", Kind::INTEGERS);
  if (activationAttr != nullptr && activationAttr->integers.size() != 1 && region.reason.empty())
    region.reason = "the activation-gradient region has no single-valued activation";
  if (!region.reason.empty()) return region;
  region.activation = static_cast<EpilogueActivation>(activationAttr->integers[0]);
  const ProgramAttribute* parameters = find("activation_parameters", Kind::REALS);
  if (parameters != nullptr && parameters->reals.size() != 6 && region.reason.empty())
    region.reason = "the activation-gradient region has no 6-valued activation_parameters";
  if (!region.reason.empty()) return region;
  // {activationScale, activationAlpha, clampLow, clampHigh, clampLowCompare,
  // clampHighCompare}, the same order ELEMENTWISE/1's own activation_parameters
  // attribute carries.
  region.activationScale = parameters->reals[0];
  region.activationAlpha = parameters->reals[1];
  region.clampLow = parameters->reals[2];
  region.clampHigh = parameters->reals[3];
  region.clampLowCompare = parameters->reals[4];
  region.clampHighCompare = parameters->reals[5];
  const ProgramAttribute* clampNanAttr = find("clamp_nan", Kind::INTEGERS);
  if (clampNanAttr != nullptr && clampNanAttr->integers.size() != 1 && region.reason.empty())
    region.reason = "the activation-gradient region has no single-valued clamp_nan";
  if (!region.reason.empty()) return region;
  region.clampNan = static_cast<EpilogueClampNaN>(clampNanAttr->integers[0]);
  const ProgramAttribute* numericsAttr = find("activation_numerics", Kind::INTEGERS);
  if (numericsAttr != nullptr && numericsAttr->integers.size() != 1 && region.reason.empty())
    region.reason = "the activation-gradient region has no single-valued activation_numerics";
  if (!region.reason.empty()) return region;
  region.activationNumerics = static_cast<uint32_t>(numericsAttr->integers[0]);
  return region;
}

// ── TERNARY_SELECT/1 (TernarySelectRegion.h, ADR-0159 G18) ──────────────────
// Implemented here, beside ELEMENTWISE_BINARY/1, so both regions share one
// leaf recognizer and one placement classifier (classifyElementwisePlacement).

namespace {

// The one TERNARY_SELECT/1 attribute set, in (condition, x, y) order, shared
// by the MAP and COMPACTION projections so both publish identical regions.
std::vector<ProgramAttribute> ternarySelectAttributes(DataType conditionStorage,
                                                      const std::vector<ElementwisePlacement>& placements,
                                                      const std::vector<LongType>& readingOrders,
                                                      const std::vector<std::vector<LongType>>& alignedShapes,
                                                      const std::vector<std::vector<LongType>>& alignedStrides) {
  std::vector<ProgramAttribute> attributes = {
      programText("select_policy", kTernarySelectPolicy),
      programInts("condition_storage", {static_cast<LongType>(conditionStorage)}),
      programInts("broadcast", {static_cast<LongType>(placements[0]), static_cast<LongType>(placements[1]),
                                static_cast<LongType>(placements[2])}),
      programInts("operand_reading", readingOrders)};
  for (size_t k = 0; k < 3; ++k) {
    attributes.push_back(programInts("input_aligned_shape_" + std::to_string(k), alignedShapes[k]));
    attributes.push_back(programInts("input_aligned_strides_" + std::to_string(k), alignedStrides[k]));
  }
  return attributes;
}

}  // namespace

TernarySelectDescriptor classifyTernarySelectBody(const ExprGraph& graph) {
  TernarySelectDescriptor result;
  const auto& nodes = graph.nodes();
  const int32_t rootIndex = graph.rootIndex();
  if (rootIndex < 0 || static_cast<size_t>(rootIndex) >= nodes.size()) {
    result.reason = "the ternary-select body has no root";
    return result;
  }
  const ExprNode& root = nodes[static_cast<size_t>(rootIndex)];
  if (root.op != ExprOp::SELECT) {
    result.reason = "the ternary-select body's root is not SELECT";
    return result;
  }
  if (root.computeType != DataType::UNKNOWN || root.noContraction) {
    result.reason = "the ternary-select body's root is precision-scoped or a non-contraction boundary";
    return result;
  }
  const int32_t condition = elementwiseTruthOrInputLeafOrdinal(graph, root.a);
  const int32_t x = elementwiseInputLeafOrdinal(graph, root.b);
  const int32_t y = elementwiseInputLeafOrdinal(graph, root.c);
  if (condition < 0 || x < 0 || y < 0) {
    result.reason = "the ternary-select body's condition is not an INPUT (or TRUTH(INPUT)) leaf, or a branch is "
                    "not an INPUT leaf";
    return result;
  }
  if (condition == x || condition == y || x == y) {
    result.reason = "the ternary-select body's three operands are not distinct inputs";
    return result;
  }
  result.condition = condition;
  result.x = x;
  result.y = y;
  return result;
}

bool projectTernarySelectRegion(const RowDispatch& d, DispatchProgramMetadata& result) {
  const auto& plan = d.map;
  if (!plan.admitted()) {
    result.reason = plan.rejection.empty() ? "the MAP body is not admitted" : plan.rejection;
    return false;
  }
  if (plan.indexRead.present) {
    result.reason = "an index-read MAP has no central TERNARY_SELECT/1 projection";
    return false;
  }
  if (plan.outputs.size() != 1 || plan.outputs[0].summed) {
    result.reason = "TERNARY_SELECT/1 is a single, unreduced per-element output";
    return false;
  }
  LongType outputElements = 1;
  for (LongType extent : plan.outputs[0].shape) outputElements *= extent;
  if (outputElements == 0) {
    result.reason = "a zero-length MAP output has no central TERNARY_SELECT/1 projection";
    return false;
  }
  const KernelSpec* spec = plan.invocation.spec;
  if (spec == nullptr) {
    result.reason = "TERNARY_SELECT/1 has no admitted invocation body";
    return false;
  }
  const TernarySelectDescriptor descriptor = classifyTernarySelectBody(spec->body);
  if (!descriptor.ok()) {
    // A three-stream body whose root is not a selection may be the axpy idiom
    // with its scale wired as a tensor (ElementwiseBinaryRegion.h's BinaryIdiom).
    const BinaryIdiomDescriptor idiom = classifyBinaryIdiomBody(spec->body);
    if (idiom.ok() && idiom.idiom == BinaryIdiom::AXPY) return projectBinaryIdiomRegion(d, idiom, result);
    result.reason = descriptor.reason;
    return false;
  }
  const int32_t ordinals[3] = {descriptor.condition, descriptor.x, descriptor.y};
  ElementwiseOperandAlignment alignments[3];
  for (int k = 0; k < 3; ++k) {
    if (ordinals[k] < 0 || static_cast<size_t>(ordinals[k]) >= plan.inputs.size()) {
      result.reason = "the ternary-select body reaches an INPUT ordinal outside the slot";
      return false;
    }
    const auto& input = plan.inputs[static_cast<size_t>(ordinals[k])];
    if (input.bound || input.viaOutput || input.valueBaked) {
      result.reason = "TERNARY_SELECT/1's classified operand is not an unbound tensor stream";
      return false;
    }
    if (!input.shapeKnown) {
      result.reason = "TERNARY_SELECT/1 needs every operand's shape known";
      return false;
    }
    // Only the condition is read by raw truthiness; a value branch read that
    // way would not be a copy.
    if (input.rawTruthiness != (k == 0)) {
      result.reason = k == 0 ? "TERNARY_SELECT/1's condition is not read by raw truthiness"
                             : "a TERNARY_SELECT/1 value branch is read by raw truthiness";
      return false;
    }
    alignments[k] = classifyElementwisePlacement(input.shape, input.read, plan.space);
    if (!alignments[k].ok()) {
      result.reason = alignments[k].reason;
      return false;
    }
  }
  const auto& condition = plan.inputs[static_cast<size_t>(descriptor.condition)];
  const auto& x = plan.inputs[static_cast<size_t>(descriptor.x)];
  const auto& y = plan.inputs[static_cast<size_t>(descriptor.y)];

  result.semantic = "TERNARY_SELECT/1";
  result.inputs = {condition.stream, x.stream, y.stream};
  result.outputs = {0};
  result.attributes = ternarySelectAttributes(
      condition.storage, {alignments[0].placement, alignments[1].placement, alignments[2].placement},
      {static_cast<LongType>(condition.read.order), static_cast<LongType>(x.read.order),
       static_cast<LongType>(y.read.order)},
      {alignments[0].alignedShape, alignments[1].alignedShape, alignments[2].alignedShape},
      {condition.read.scales, x.read.scales, y.read.scales});
  return true;
}

bool projectCompactionSelectRegion(const RowDispatch& d, DispatchProgramMetadata& result) {
  const CoordinateCompactionContract& c = d.compaction;
  if (!c.ok()) {
    result.reason = c.reason;
    return false;
  }
  if (c.row == nullptr || c.inputShapes.size() != 3 || c.outputShapes.size() != 1 || c.inputTypes.size() != 3 ||
      c.countOnly || c.replacement || c.rowSelection || c.scalarReplacement) {
    result.reason = "only a compaction row's three-input element selection projects onto TERNARY_SELECT/1";
    return false;
  }
  // The row's own body proves the selection is truth(input 0) ? input 1 : input 2.
  const TernarySelectDescriptor descriptor = classifyTernarySelectBody(c.row->body);
  if (!descriptor.ok()) {
    result.reason = descriptor.reason;
    return false;
  }
  if (descriptor.condition != 0 || descriptor.x != 1 || descriptor.y != 2) {
    result.reason = "the compaction row's selection body does not read (condition, x, y) as inputs (0, 1, 2)";
    return false;
  }
  const std::vector<LongType>& shape = c.outputShapes[0];
  for (const auto& inputShape : c.inputShapes) {
    if (inputShape != shape) {
      result.reason = "a broadcast three-input selection has no TERNARY_SELECT/1 placement projection";
      return false;
    }
  }
  LongType length = 1;
  for (LongType extent : shape) length *= extent;
  if (length == 0) {
    result.reason = "a zero-length selection has no central TERNARY_SELECT/1 projection";
    return false;
  }
  // FULL placements: each operand is read at the output's own C-order index,
  // the same identity read the MAP projection's kernelExprReadIsIndex proves.
  std::vector<LongType> dense(shape.size(), 1);
  for (size_t axis = shape.size(); axis-- > 1;) dense[axis - 1] = dense[axis] * shape[axis];
  const LongType cOrder = static_cast<LongType>('c');
  result.semantic = "TERNARY_SELECT/1";
  result.inputs = {0, 1, 2};
  result.outputs = {0};
  result.attributes = ternarySelectAttributes(
      c.inputTypes[0], {ElementwisePlacement::FULL, ElementwisePlacement::FULL, ElementwisePlacement::FULL},
      {cOrder, cOrder, cOrder}, {shape, shape, shape}, {dense, dense, dense});
  return true;
}

ProgramApiMapping ternarySelectMapping(const char* api, const char* entry, int revision, DataType valueStorage,
                                       DataType conditionStorage, TernarySelectPlacements placements) {
  ProgramApiMapping mapping;
  mapping.semantic = "TERNARY_SELECT/1";
  mapping.route = ProgramRoute::DELEGATE;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  mapping.operands = {0, 1, 2};
  mapping.results = {0};
  // The compute type the central program binds over `valueStorage` (bindTypes: FLOAT32 over
  // HALF / BFLOAT16, the storage type otherwise). A selection moves stored values and does no
  // arithmetic, so a vendor that selects in the storage type gives the same bits; the mapping
  // states the region's own compute type so the two can meet.
  const DataType compute = floatAccumulatorOf(valueStorage, FloatAccumulatorPolicy::WIDEN_HALF_BF16);
  mapping.computeTypes = {compute};
  mapping.storageTypes = {valueStorage};
  if (conditionStorage != valueStorage) mapping.storageTypes.push_back(conditionStorage);
  const LongType value = static_cast<LongType>(valueStorage);
  const LongType flag = static_cast<LongType>(conditionStorage);
  const LongType plain = static_cast<LongType>(QuantFormat::NONE);
  // The (value storage, condition storage, placements) tuple is the one
  // pattern match: the classifier already proved the body is exactly
  // truth(c) ? x : y over three streams read as `placements` states.
  // compute_type and storage_type are stated on every region by the projection's common tail
  // (dispatchProgramMetadata), so every mapping consumes them, as binaryElementwiseMapping does:
  // a mapping that leaves one unconsumed resolves no region at all.
  mapping.constraints = {programText("select_policy", kTernarySelectPolicy),
                         programInts("compute_type", {static_cast<LongType>(compute)}),
                         programInts("storage_type", {value}),
                         programInts("condition_storage", {flag}),
                         programInts("broadcast", {static_cast<LongType>(placements.condition),
                                                   static_cast<LongType>(placements.x),
                                                   static_cast<LongType>(placements.y)}),
                         programInts("input_storage_0", {flag, plain}),
                         programInts("input_storage_1", {value, plain}),
                         programInts("input_storage_2", {value, plain}),
                         programInts("output_storage_0", {value})};
  for (const char* name :
       {"condition_storage", "broadcast", "operand_reading", "input_aligned_shape_0", "input_aligned_strides_0",
        "input_aligned_shape_1", "input_aligned_strides_1", "input_aligned_shape_2", "input_aligned_strides_2",
        "input_shape_0", "input_strides_0", "input_order_0", "input_shape_1", "input_strides_1", "input_order_1",
        "input_shape_2", "input_strides_2", "input_order_2", "output_shape_0", "output_strides_0", "output_order_0"})
    mapping.attributes.push_back({name, name, ProgramAttribute{}});
  return mapping;
}

const std::vector<DataType>& ternarySelectTruthConditionStorages() {
  static const std::vector<DataType> storages = {
      DataType::FLOAT32, DataType::DOUBLE, DataType::HALF,   DataType::BFLOAT16, DataType::INT8,   DataType::INT16,
      DataType::INT32,   DataType::INT64,  DataType::UINT8,  DataType::UINT16,   DataType::UINT32, DataType::UINT64};
  return storages;
}

TernarySelectRegion decodeTernarySelectRegion(const ResolvedProgramCall& call) {
  using Kind = ProgramAttribute::Kind;
  TernarySelectRegion region;
  if (const ProgramAttribute* duplicate = duplicateCallAttribute(call)) {
    region.reason = "the ternary-select region has a duplicate attribute " + duplicate->name;
    return region;
  }
  const auto integers = [&](const std::string& name) -> std::vector<LongType> {
    const ProgramAttribute* found = findCallAttribute(call, name.c_str());
    if (found == nullptr || found->kind != Kind::INTEGERS) {
      if (region.reason.empty()) region.reason = "the ternary-select region is missing central attribute " + name;
      return {};
    }
    return found->integers;
  };
  const std::vector<LongType> broadcast = integers("broadcast");
  const std::vector<LongType> conditionStorage = integers("condition_storage");
  if (!region.reason.empty()) return region;
  if (broadcast.size() != 3 || conditionStorage.size() != 1) {
    region.reason = "the ternary-select region has no (condition, x, y) placement triple or condition storage";
    return region;
  }
  region.placements.condition = static_cast<ElementwisePlacement>(broadcast[0]);
  region.placements.x = static_cast<ElementwisePlacement>(broadcast[1]);
  region.placements.y = static_cast<ElementwisePlacement>(broadcast[2]);
  region.conditionStorage = static_cast<DataType>(conditionStorage[0]);
  for (int k = 0; k < 3; ++k) {
    region.alignedShape[k] = integers("input_aligned_shape_" + std::to_string(k));
    region.alignedStrides[k] = integers("input_aligned_strides_" + std::to_string(k));
    if (region.reason.empty() && region.alignedShape[k].size() != region.alignedStrides[k].size())
      region.reason = "the ternary-select region's aligned shape and strides disagree in rank";
  }
  return region;
}

}  // namespace kernelspec
}  // namespace sd
