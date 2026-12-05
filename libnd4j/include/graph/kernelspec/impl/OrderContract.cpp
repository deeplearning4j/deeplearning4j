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

#include <graph/kernelspec/OrderContract.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <algorithm>
#include <limits>

namespace sd {
namespace kernelspec {

namespace {
// a XOR b over two boolean Exprs. ExprOp has no boolean XOR node, and
// CMP_EQ/CMP_NE take comparable numeric operands, not booleans (KernelExpr.h:
// "Comparison / logical nodes ... may only feed AND / OR / NOT /
// SELECT-condition positions"), so this is built from AND/OR/NOT only.
Expr boolXor(Expr a, Expr b) { return logicalOr(logicalAnd(a, logicalNot(b)), logicalAnd(logicalNot(a), b)); }
}  // namespace

// Matches ops/declarable/helpers/top_k.h's legacySortComesBefore<T> body,
// case split for case split (see that header's doc comment and
// OrderContract.h's doc comment on OrderComparator above):
//
//   const bool aNaN = !(a == a);
//   const bool bNaN = !(b == b);
//   if (aNaN != bNaN) return descending ? aNaN : bNaN;
//   if (!aNaN && a != b) return descending ? (a > b) : (a < b);
//   return ia < ib;  // -- lives in indexBefore below, not here.
OrderComparator orderComesBeforeExpr(bool descending, KernelComputeType keyCompute) {
  OrderComparator result;
  result.keyCompute = keyCompute;

  {
    ExprGraph g;
    Expr a = g.input(0);
    Expr b = g.input(1);

    Expr aNaN = ne(a, a);
    Expr bNaN = ne(b, b);
    Expr nanDiffers = boolXor(aNaN, bNaN);
    Expr neitherNaN = logicalAnd(logicalNot(aNaN), logicalNot(bNaN));
    Expr keysUnequal = logicalAnd(neitherNaN, ne(a, b));
    Expr keyDecides = logicalOr(nanDiffers, keysUnequal);

    // descending resolves at contract-build time (see the doc comment on
    // orderComesBeforeExpr above), so the two branches below pick a fixed
    // sub-expression in C++, not a runtime kexpr branch node.
    Expr nanBefore = descending ? aNaN : bNaN;
    Expr keyCmpBefore = descending ? (a > b) : (a < b);
    Expr keyBefore = select(nanDiffers, nanBefore, keyCmpBefore);

    g.setRoot(keyDecides);
    g.addOutput(keyBefore);
    result.keyBefore = std::move(g);
  }

  {
    ExprGraph g;
    Expr ia = g.input(0);
    Expr ib = g.input(1);
    g.setRoot(ia < ib);
    result.indexBefore = std::move(g);
  }

  return result;
}

OrderContract describeOrderContract(const SlotDescriptor& slot) {
  OrderContract c;
  auto reject = [&](std::string reason) { c.reason = std::move(reason); return c; };
  const std::vector<LongType>& iArgs = slot.iArgs;
  const std::vector<uint8_t>& bArgs = slot.bArgs;
  const int n = static_cast<int>(slot.inputs.size());
  const int m = static_cast<int>(slot.outputs.size());
  c.row = slotRow(slot);
  if (c.row == nullptr || c.row->category != KernelCategory::ORDER)
    return reject("the KernelSpec row is not an ORDER program");
  c.kind = c.row->orderArgs.kind;
  const bool pair = c.kind == OrderKind::PAIR_SORT || c.kind == OrderKind::PAIR_TAD_SORT;
  const bool tad = c.kind == OrderKind::TAD_SORT || c.kind == OrderKind::PAIR_TAD_SORT;
  const bool top = c.kind == OrderKind::TOP_K;
  const bool membership = c.kind == OrderKind::IN_TOP_K;
  const int expectedInputs = pair || membership ? 2 : 1;
  const int expectedOutputs = pair || top ? 2 : 1;
  if (n < expectedInputs || n > expectedInputs + (top ? 1 : 0) || m != expectedOutputs)
    return reject("ORDER input/output wiring does not match its structural kind");
  const int keyInput = pair ? c.row->orderArgs.keyInput : 0;
  if (keyInput < 0 || keyInput >= expectedInputs) return reject("ORDER row has an invalid key operand");
  // Dispatch-local sources: input i is i, output k is n + k.
  c.dataSrc = keyInput;
  if (pair) c.pairSrc = 1 - keyInput;
  if (membership) c.targetSrc = 1;
  const SlotOperand& data = slot.inputs[static_cast<size_t>(keyInput)];
  const int rank = static_cast<int>(data.shape.size());
  c.inputShape = data.shape;
  c.inputType = operandLiveType(data);
  if ((kernelDTypeBit(c.inputType) & (membership ? KDT_FLOAT_TYPES : KDT_COMMON_TYPES)) == 0)
    return reject("ORDER key storage is outside its native dtype mask");
  const SlotOperand* companion =
      pair ? &slot.inputs[static_cast<size_t>(c.pairSrc)] : membership ? &slot.inputs[1] : nullptr;
  if (pair) {
    c.pairType = operandLiveType(*companion);
    if ((kernelDTypeBit(c.pairType) & KDT_COMMON_TYPES) == 0 || data.elements() != companion->elements())
      return reject("paired sort requires native common storage and equal operand lengths");
  }
  for (int o = 0; o < expectedOutputs; ++o) c.outSlots.push_back(n + o);  // Generic op output order, never key-normalized.
  c.outputShape = slot.outputs[static_cast<size_t>(pair ? keyInput : 0)].shape;
  c.descending = !bArgs.empty() && bArgs[0] != 0;
  if (tad) {
    if (iArgs.empty()) return reject("TAD sort requires at least one dimension");
    for (LongType axis : iArgs) {
      if (axis < 0) axis += rank;
      if (axis < 0 || axis >= rank) return reject("TAD sort dimension is outside input rank");
      c.dims.push_back(static_cast<int>(axis));
    }
    std::sort(c.dims.begin(), c.dims.end());
    if (std::adjacent_find(c.dims.begin(), c.dims.end()) != c.dims.end())
      return reject("TAD sort dimensions must be distinct");
    if (pair) {
      LongType keyWidth = 1, companionWidth = 1;
      for (int axis : c.dims) {
        if (axis >= static_cast<int>(companion->shape.size()))
          return reject("paired TAD dimension exceeds companion rank");
        keyWidth *= data.shape[static_cast<size_t>(axis)];
        companionWidth *= companion->shape[static_cast<size_t>(axis)];
      }
      if (keyWidth != companionWidth) return reject("paired TAD sort lines have unequal lengths");
    }
  }
  if (top || membership) {
    if (rank < 1) return reject("top-k needs a ranked input");
    c.dims = {rank - 1};
    c.descending = true;
    c.sorted = bArgs.empty() || bArgs[0] != 0;
    if (membership && iArgs.empty()) return reject("in_top_k requires k");
    c.k = !iArgs.empty() ? static_cast<int>(iArgs[0]) : 1;
    if (top && n == 2) {
      const SlotOperand& kOperand = slot.inputs[1];
      if (kOperand.elements() != 1) return reject("top_k scalar k input is unresolved");
      // top_k's shape function wrote k as the outputs' last extent; a k the
      // descriptor holds is validated against BOTH output shapes below.
      if (c.outputShape.empty()) return reject("top_k output must have a last dimension");
      c.k = kOperand.holdsValues() ? static_cast<int>(kOperand.values[0]) : static_cast<int>(c.outputShape.back());
    }
    if (top) {
      if (c.k <= 0 || c.k > c.inputShape.back()) return reject("top_k k is outside [1,last dimension]");
      auto expected = c.inputShape;
      expected.back() = c.k;
      for (int o = 0; o < 2; ++o) {
        const SlotOperand& output = slot.outputs[static_cast<size_t>(o)];
        if (output.shape != expected) return reject("top_k output dimensions disagree with k");
        const DataType type = operandLiveType(output);
        if ((o == 0 && type != c.inputType) || (o == 1 && type != DataType::INT32 && type != DataType::INT64))
          return reject("top_k needs input-typed values and INT32/INT64 indices");
      }
    } else {
      const SlotOperand& output = slot.outputs[0];
      if (rank != 2 || companion->shape.size() != 1 || companion->elements() != c.inputShape[0] ||
          (kernelDTypeBit(operandLiveType(*companion)) & KDT_INTEGER_TYPES) == 0 || output.shape.size() != 1 ||
          output.elements() != companion->elements() || operandLiveType(output) != DataType::BOOL)
        return reject("in_top_k needs rank-2 floating predictions, row-vector integer targets and BOOL output");
    }
  } else {
    for (int o = 0; o < expectedOutputs; ++o) {
      const SlotOperand& input = slot.inputs[static_cast<size_t>(o)];
      const SlotOperand& output = slot.outputs[static_cast<size_t>(o)];
      if (operandLiveType(input) != operandLiveType(output) || input.shape != output.shape)
        return reject("sort output must preserve its operand's shape and storage dtype");
    }
  }
  return c;
}

}  // namespace kernelspec
}  // namespace sd
