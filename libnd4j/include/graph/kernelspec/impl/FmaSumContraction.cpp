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

#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/NumericsPermission.h>
#include <stdexcept>
#include <utility>

namespace sd {
namespace kernelspec {

Expr materializedSum(Expr left, Expr right) {
  Expr sum = left + right;
  left.graph()->setNodePolicy(sum, DataType::UNKNOWN, true);
  return sum;
}

FmaSumWalk walkFmaSumProduct(const ExprGraph& graph, int32_t index, const FmaSumWalkPolicy& policy) {
  const auto& nodes = graph.nodes();
  FmaSumWalk product;
  while (index >= 0) {
    const ExprNode& node = nodes[static_cast<size_t>(index)];
    if (!policy.inScope(index, node)) return FmaSumWalk{};
    if (node.op == ExprOp::MUL) {
      if (policy.mulOperandsInScope && !policy.mulOperandsInScope(node.a, node.b)) return FmaSumWalk{};
      product.mul = index;
      return product;
    }
    if (node.op == ExprOp::NEG) {
      product.negated = !product.negated;
    } else if (node.op == ExprOp::STORAGE_ROUND) {
      if (!policy.storageRoundTransparent()) return FmaSumWalk{};
    } else {
      return FmaSumWalk{};
    }
    index = node.a;
  }
  return FmaSumWalk{};
}

std::string admitFmaSum(const ExprGraph& graph, const ExprNode& node, const FmaSumWalkPolicy& policy) {
  return admitFmaSum(&graph, node, policy);
}

std::string admitFmaSum(const ExprGraph* graph, const ExprNode& node, const FmaSumWalkPolicy& policy) {
  if (policy.nativeArithmetic == NativeFmaPolicy::UNSPECIFIED)
    return "lane has not declared its native arithmetic/contraction policy";
  if (node.noContraction || policy.nativeArithmetic == NativeFmaPolicy::SEPARATE) return "";
  // VENDOR_DECIDES admits every product-fed sum shape without walking the
  // operands (see the bound argument below), so it needs no bound graph or
  // width/storage policy -- those exist only for CONTRACT_ONE_PRODUCT's walk.
  if (policy.nativeArithmetic == NativeFmaPolicy::VENDOR_DECIDES) return "";
  if (!graph || !policy.inScope || !policy.storageRoundTransparent)
    return "contracting arithmetic requires a bound graph and width/storage policy";
  // The walk reads the node's operands through `graph`; a node of another
  // graph (a lane whose bound graph is not the one being walked) names
  // indices `graph` need not hold.
  const auto bound = static_cast<int32_t>(graph->nodes().size());
  if (node.a >= bound || node.b >= bound)
    return "the ADD/SUB node's operands lie outside the lane's bound graph";
  const bool leftProduct = walkFmaSumProduct(*graph, node.a, policy).mul >= 0;
  const bool rightProduct = walkFmaSumProduct(*graph, node.b, policy).mul >= 0;
  // A vendor-decided target may fuse any single product feeding the sum
  // into one fma, exactly native's own CONTRACT_ONE_PRODUCT contraction --
  // one rounding instead of two, bounded by construction well inside
  // NumericsPermission.h's declared FLOAT32/DOUBLE threshold
  // (kNotSignificantUlpWide) -- so that shape is admitted by default, the
  // same way a CONTRACT_ONE_PRODUCT lane's single-product sum always has
  // been (no permission check above). A two-product sum (a*b + c*d) is the
  // SAME difference class, not a different, uncertain one: the fma
  // primitive itself is ternary (two multiplicands plus one ALREADY-ROUNDED
  // add operand), so no target -- vendor-decided or not -- can ever fuse
  // BOTH products into one instruction; the achievable result is always
  // fma(a, b, round(c*d)) or fma(c, d, round(a*b)), one rounding fewer than
  // fully separate, the identical bound the single-product case above is
  // admitted under (kNotSignificantUlpWide). A wider-accumulator
  // reassociation can only be more accurate, never less. So every
  // VENDOR_DECIDES product-fed sum shape -- no product, one product, or
  // two -- is admitted unconditionally (the early return above).
  if (leftProduct && rightProduct) return "two-product sum lacks an explicit native arithmetic/materialization boundary";
  return "";
}

FmaPairing decideFmaPairing(const ExprGraph& graph, const ExprNode& node, const FmaSumWalkPolicy& policy) {
  const std::string reason = admitFmaSum(graph, node, policy);
  if (!reason.empty()) throw std::invalid_argument("FmaSumContraction: " + reason);
  FmaPairing result;
  // A vendor-decided lane emits the plain sum; the target, not the lane,
  // chooses any contraction.
  if (node.noContraction || policy.nativeArithmetic == NativeFmaPolicy::SEPARATE ||
      policy.nativeArithmetic == NativeFmaPolicy::VENDOR_DECIDES)
    return result;
  const FmaSumWalk left = walkFmaSumProduct(graph, node.a, policy);
  const FmaSumWalk right = walkFmaSumProduct(graph, node.b, policy);
  const bool difference = node.op == ExprOp::SUB;
  if (left.mul < 0 && right.mul < 0) return result;
  result.fma = true;
  result.productIsLeft = left.mul >= 0;
  const FmaSumWalk& product = result.productIsLeft ? left : right;
  result.mulIndex = product.mul;
  const ExprNode& mul = graph.nodes().at(static_cast<size_t>(product.mul));
  result.multiplicand = mul.a;
  result.multiplier = mul.b;
  result.negateMultiplicand = product.negated != (difference && !result.productIsLeft);
  result.negateAddend = difference && result.productIsLeft;
  return result;
}

bool storageRoundIsIdentity(int computeWidth, int storageBits) {
  return storageBits == 0 || computeWidth <= storageBits;
}

FmaSumWalkPolicy contractionWalkPolicy(NativeFmaPolicy native, DataType computeType,
                                       std::function<DataType()> scopeType,
                                       std::function<bool()> storageRoundIdentity, const ExprGraph* operandGraph) {
  const auto typeOf = [scopeType](const ExprNode& node) {
    return node.computeType != DataType::UNKNOWN ? node.computeType : scopeType();
  };
  FmaSumWalkPolicy policy;
  policy.nativeArithmetic = native;
  policy.inScope = [typeOf, computeType](int32_t, const ExprNode& node) {
    return !node.noContraction && typeOf(node) == computeType;
  };
  policy.storageRoundTransparent = std::move(storageRoundIdentity);
  // Reusing grandchildren must not bypass a conversion on either edge.
  if (operandGraph != nullptr)
    policy.mulOperandsInScope = [typeOf, computeType, operandGraph](int32_t a, int32_t b) {
      const auto& nodes = operandGraph->nodes();
      const auto inScope = [&](int32_t index) {
        return index < 0 || typeOf(nodes.at(static_cast<size_t>(index))) == computeType;
      };
      return inScope(a) && inScope(b);
    };
  return policy;
}

}  // namespace kernelspec
}  // namespace sd
