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

#include <graph/kernelspec/ProgramIdioms.h>

namespace sd {
namespace kernelspec {

namespace {

const ExprNode* nodeAt(const ExprGraph& graph, int32_t index) {
  return index >= 0 && static_cast<size_t>(index) < graph.nodes().size() ? &graph.nodes()[static_cast<size_t>(index)]
                                                                         : nullptr;
}

// An unannotated node: no evaluation-scope override and no contraction
// boundary, so its structure is the whole of its meaning.
bool plain(const ExprNode* node) { return node != nullptr && node->computeType == DataType::UNKNOWN &&!node->noContraction; }

bool inputLeaf(const ExprNode* node) { return plain(node) && node->op == ExprOp::INPUT; }

bool constantLeaf(const ExprNode* node, double value) {
  return plain(node) && node->op == ExprOp::CONST_F && node->f == value;
}

bool parameterLeaf(const ExprNode* node) {
  return plain(node) && (node->op == ExprOp::SCALAR_PARAM || node->op == ExprOp::CONST_F);
}

const ExprGraph* mapBody(const RowDispatch& dispatch) {
  if (dispatch.kind != RowProgramKind::MAP || dispatch.programSpec == nullptr) return nullptr;
  const ExprGraph& body = dispatch.programSpec->body;
  if (body.empty() || body.rootIndex() < 0) return nullptr;
  return &body;
}

LongType inputSource(const RowDispatch& dispatch, int input) {
  if (input < 0 || static_cast<size_t>(input) >= dispatch.slot.inputs.size()) return SlotOperand::kUnwiredOperand;
  return dispatch.slot.inputs[static_cast<size_t>(input)].id;
}

bool wired(LongType source) { return source != SlotOperand::kUnwiredOperand; }

size_t memberIndex(const std::vector<RowDispatch>& members, const RowDispatch* member) {
  return static_cast<size_t>(member - members.data());
}

// The decomposed denominator chain sqrt(mean(x*x) + c) (when `reciprocal` is
// false, the producer of `source` is the SQRT row) or 1/sqrt(mean(x*x) + c)
// (when true, a mapIsReciprocalSqrt row). Returns x's source.
LongType rmsDenominatorData(const std::vector<RowDispatch>& members, LongType source, bool reciprocal,
                            std::vector<size_t>& rows) {
  const RowDispatch* root = producerOf(members, source);
  if (root == nullptr || root->slot.inputs.size() != 1) return SlotOperand::kUnwiredOperand;
  if (reciprocal ? !mapIsReciprocalSqrt(*root) : !mapIsUnaryOverInput(*root, ExprOp::SQRT))
    return SlotOperand::kUnwiredOperand;
  const RowDispatch* shift = producerOf(members, inputSource(*root, 0));
  int shifted = -1;
  const RowDispatch* mean = nullptr;
  if (shift != nullptr && shift->slot.inputs.size() == 1 && mapIsBinaryOverInputAndLeaf(*shift, ExprOp::ADD, shifted)) {
    mean = producerOf(members, inputSource(*shift, shifted));
  } else if (shift != nullptr && shift->slot.inputs.size() == 2 && mapIsBinaryOverInputs(*shift, ExprOp::ADD)) {
    // mean + eps where eps is its own (constant) tensor operand: whichever
    // operand the mean produces is the accumulated one.
    for (int i = 0; i < 2 && mean == nullptr; ++i) {
      const RowDispatch* candidate = producerOf(members, inputSource(*shift, i));
      if (candidate != nullptr && reduceIsMean(*candidate)) { mean = candidate; shifted = i; }
    }
  }
  if (mean == nullptr || !reduceIsMean(*mean) || mean->slot.inputs.empty()) return SlotOperand::kUnwiredOperand;
  const RowDispatch* square = producerOf(members, inputSource(*mean, 0));
  if (square == nullptr) return SlotOperand::kUnwiredOperand;
  const LongType data = squaredSource(*square);
  if (!wired(data)) return SlotOperand::kUnwiredOperand;
  for (const RowDispatch* row : {square, mean, shift, root}) rows.push_back(memberIndex(members, row));
  return data;
}

// The unscaled normalized value x / sqrt(mean(x*x) + c) or x * rsqrt(...)
// produced at `source`, or kind NONE.
NormalizationLineageMatch unscaledRms(const std::vector<RowDispatch>& members, LongType source) {
  NormalizationLineageMatch match;
  const RowDispatch* producer = producerOf(members, source);
  if (producer == nullptr) return match;
  const size_t producerIndex = memberIndex(members, producer);
  if (producer->kind == RowProgramKind::NORM && producer->row != nullptr &&
      (producer->row->normExpansion == NormExpansion::RMS_NORM ||
       producer->row->normExpansion == NormExpansion::SKIP_RMS_NORM)) {
    match.kind = NormalizationLineage::RMS;
    match.fusedRow = true;
    match.data = static_cast<LongType>(producer->norm.dataSrc);
    match.rows = {producerIndex};
    return match;
  }
  if (producer->slot.inputs.size() != 2) return match;
  std::vector<size_t> rows;
  if (mapIsBinaryOverInputs(*producer, ExprOp::DIV)) {
    const LongType data = rmsDenominatorData(members, inputSource(*producer, 1), false, rows);
    if (!wired(data) || data != inputSource(*producer, 0)) return match;
    match.data = data;
  } else if (mapIsBinaryOverInputs(*producer, ExprOp::MUL)) {
    for (int scale = 0; scale < 2 && !wired(match.data); ++scale) {
      rows.clear();
      const LongType data = rmsDenominatorData(members, inputSource(*producer, scale), true, rows);
      if (wired(data) && data == inputSource(*producer, 1 - scale)) match.data = data;
    }
    if (!wired(match.data)) return match;
  } else {
    return match;
  }
  match.kind = NormalizationLineage::RMS;
  rows.push_back(producerIndex);
  match.rows = std::move(rows);
  return match;
}

}  // namespace

const ExprNode* mapRootNode(const RowDispatch& dispatch) {
  const ExprGraph* body = mapBody(dispatch);
  return body == nullptr ? nullptr : nodeAt(*body, body->rootIndex());
}

bool mapIsBinaryOverInputs(const RowDispatch& dispatch, ExprOp op) {
  const ExprGraph* body = mapBody(dispatch);
  if (body == nullptr) return false;
  const ExprNode* root = nodeAt(*body, body->rootIndex());
  return plain(root) && root->op == op && inputLeaf(nodeAt(*body, root->a)) && inputLeaf(nodeAt(*body, root->b));
}

bool mapIsUnaryOverInput(const RowDispatch& dispatch, ExprOp op) {
  const ExprGraph* body = mapBody(dispatch);
  if (body == nullptr) return false;
  const ExprNode* root = nodeAt(*body, body->rootIndex());
  return plain(root) && root->op == op && inputLeaf(nodeAt(*body, root->a)) && root->b < 0;
}

bool mapIsBinaryOverInputAndLeaf(const RowDispatch& dispatch, ExprOp op, int& dataInput) {
  dataInput = -1;
  const ExprGraph* body = mapBody(dispatch);
  if (body == nullptr) return false;
  const ExprNode* root = nodeAt(*body, body->rootIndex());
  if (!plain(root) || root->op != op) return false;
  const ExprNode* a = nodeAt(*body, root->a);
  const ExprNode* b = nodeAt(*body, root->b);
  if (inputLeaf(a) && parameterLeaf(b)) dataInput = a->index;
  else if (parameterLeaf(a) && inputLeaf(b)) dataInput = b->index;
  return dataInput >= 0;
}

bool mapIsLogistic(const RowDispatch& dispatch) {
  const ExprGraph* body = mapBody(dispatch);
  if (body == nullptr) return false;
  int32_t xIndex = -1;
  if (classifyLogisticIdiom(*body, body->rootIndex(), xIndex) != LogisticIdiom::SIGMOID) return false;
  return inputLeaf(nodeAt(*body, xIndex));
}

bool mapIsReciprocalSqrt(const RowDispatch& dispatch) {
  const ExprGraph* body = mapBody(dispatch);
  if (body == nullptr) return false;
  const ExprNode* root = nodeAt(*body, body->rootIndex());
  if (!plain(root)) return false;
  if (root->op == ExprOp::DIV) {
    const ExprNode* denominator = nodeAt(*body, root->b);
    return constantLeaf(nodeAt(*body, root->a), 1.0) && plain(denominator) && denominator->op == ExprOp::SQRT &&
           inputLeaf(nodeAt(*body, denominator->a));
  }
  return root->op == ExprOp::POW && inputLeaf(nodeAt(*body, root->a)) && constantLeaf(nodeAt(*body, root->b), -0.5);
}

bool mapIsSquareOfInput(const RowDispatch& dispatch) {
  const ExprGraph* body = mapBody(dispatch);
  if (body == nullptr) return false;
  const ExprNode* root = nodeAt(*body, body->rootIndex());
  if (!plain(root)) return false;
  const ExprNode* a = nodeAt(*body, root->a);
  const ExprNode* b = nodeAt(*body, root->b);
  if (root->op == ExprOp::MUL) return inputLeaf(a) && inputLeaf(b) && a->index == b->index;
  return root->op == ExprOp::POW && inputLeaf(a) && constantLeaf(b, 2.0);
}

bool reduceIsMean(const RowDispatch& dispatch) {
  if (dispatch.kind != RowProgramKind::REDUCE || dispatch.reduceProgram.passes.size() != 1) return false;
  const ReducePass& pass = dispatch.reduceProgram.passes.front();
  if (pass.monoid != ReduceMonoid::SUM || !pass.extras.empty()) return false;
  if (!pass.map.empty()) {
    const ExprNode* map = nodeAt(pass.map, pass.map.rootIndex());
    if (!inputLeaf(map) || map->index != 0) return false;
  }
  if (pass.finalize.empty()) return false;
  const ExprNode* root = nodeAt(pass.finalize, pass.finalize.rootIndex());
  if (!plain(root) || root->op != ExprOp::DIV) return false;
  const ExprNode* sum = nodeAt(pass.finalize, root->a);
  const ExprNode* count = nodeAt(pass.finalize, root->b);
  return inputLeaf(sum) && sum->index == 0 && inputLeaf(count) && count->index == 1;
}

const RowDispatch* producerOf(const std::vector<RowDispatch>& members, LongType source) {
  if (!wired(source) || source < 0) return nullptr;
  for (size_t i = members.size(); i-- > 0;) {
    for (const SlotOperand& output : members[i].slot.outputs)
      if (output.id == source) return &members[i];
  }
  return nullptr;
}

LongType squaredSource(const RowDispatch& dispatch) {
  if (dispatch.slot.inputs.size() == 2 && mapIsBinaryOverInputs(dispatch, ExprOp::MUL)) {
    const LongType left = inputSource(dispatch, 0);
    return wired(left) && left == inputSource(dispatch, 1) ? left : SlotOperand::kUnwiredOperand;
  }
  if (!mapIsSquareOfInput(dispatch)) return SlotOperand::kUnwiredOperand;
  const ExprGraph* body = mapBody(dispatch);
  return inputSource(dispatch, nodeAt(*body, nodeAt(*body, body->rootIndex())->a)->index);
}

NormalizationLineageMatch classifyNormalizationLineage(const std::vector<RowDispatch>& members, LongType source) {
  NormalizationLineageMatch direct = unscaledRms(members, source);
  if (direct.kind != NormalizationLineage::NONE) return direct;
  // One trailing elementwise scale: normalized * gamma (either operand order).
  const RowDispatch* scale = producerOf(members, source);
  if (scale == nullptr || scale->slot.inputs.size() != 2 || !mapIsBinaryOverInputs(*scale, ExprOp::MUL)) return direct;
  for (int operand = 0; operand < 2; ++operand) {
    NormalizationLineageMatch inner = unscaledRms(members, inputSource(*scale, operand));
    if (inner.kind == NormalizationLineage::NONE) continue;
    inner.scaled = true;
    inner.rows.push_back(memberIndex(members, scale));
    return inner;
  }
  return direct;
}

}  // namespace kernelspec
}  // namespace sd
