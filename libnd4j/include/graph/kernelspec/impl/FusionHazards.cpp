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

#include <graph/kernelspec/FusionHazards.h>

namespace sd {
namespace kernelspec {

namespace {

constexpr FusionHazardMask kPickHazards = FUSION_HAZARD_NAN_OPERAND_ORDER | FUSION_HAZARD_TIE_OPERAND_ORDER;

OrderedPick pick(int nanWinner, int tieWinner) {
  OrderedPick result;
  result.hazards = kPickHazards;
  result.nanWinner = nanWinner;
  result.tieWinner = tieWinner;
  return result;
}

}  // namespace

OrderedPick exprOpOrderedPick(ExprOp op) {
  // sd_max(a, b) = a > b ? a : b and sd_min(a, b) = a < b ? a : b: a NaN on
  // either side, or a zero of either sign against the other, yields b.
  if (op == ExprOp::MAX || op == ExprOp::MIN) return pick(1, 1);
  return OrderedPick();
}

OrderedPick selectIdiomOrderedPick(SelectCompareIdiom idiom) {
  switch (idiom) {
    // select(a > b, a, b) / select(a < b, a, b): the false branch, b.
    case SelectCompareIdiom::MAX:
    case SelectCompareIdiom::MIN:
      return pick(1, 1);
    // select(a < b, b, a) (scalar::RELU with a = x, b = threshold): the false
    // branch, a -- NaN and -0 pass through.
    case SelectCompareIdiom::MAX_SWAPPED:
      return pick(0, 0);
    default:
      return OrderedPick();
  }
}

FusionHazardMask exprGraphFusionHazards(const ExprGraph& graph) {
  // Every node, reachable or not: a hazard declaration is conservative.
  FusionHazardMask hazards = FUSION_HAZARD_NONE;
  const auto& nodes = graph.nodes();
  for (size_t i = 0; i < nodes.size(); ++i) {
    hazards |= exprOpOrderedPick(nodes[i].op).hazards;
    if (nodes[i].op == ExprOp::SELECT) {
      int32_t x = -1, y = -1;
      hazards |= selectIdiomOrderedPick(classifySelectCompareIdiom(graph, static_cast<int32_t>(i), x, y)).hazards;
    }
  }
  return hazards;
}

const char* vendorPickRuleName(VendorPickRule rule) {
  switch (rule) {
    case VendorPickRule::UNSPECIFIED: return "UNSPECIFIED";
    case VendorPickRule::RETURNS_FIRST_SLOT: return "RETURNS_FIRST_SLOT";
    case VendorPickRule::RETURNS_SECOND_SLOT: return "RETURNS_SECOND_SLOT";
    case VendorPickRule::PROPAGATES_NAN: return "PROPAGATES_NAN";
    case VendorPickRule::DROPS_NAN: return "DROPS_NAN";
  }
  return "UNSPECIFIED";
}

std::string orderedPickBindingRejection(const OrderedPick& native, const VendorPickContract& vendor,
                                        const PickOperandBinding operands[2]) {
  if (!native.ordered()) return std::string();
  const std::string name = vendor.primitive == nullptr ? std::string("vendor pick") : std::string(vendor.primitive);
  const auto slotRule = [](VendorPickRule rule) {
    return rule == VendorPickRule::RETURNS_FIRST_SLOT ? 0 : rule == VendorPickRule::RETURNS_SECOND_SLOT ? 1 : -1;
  };

  if ((native.hazards & FUSION_HAZARD_NAN_OPERAND_ORDER) != 0) {
    const int w = native.nanWinner;
    const int o = 1 - w;
    if (w < 0 || w > 1) return name + ": the native pick declares no NaN winner";
    const bool vacuous = operands[0].neverNaN && operands[1].neverNaN;
    bool honored = vacuous;
    switch (vendor.nan) {
      case VendorPickRule::RETURNS_FIRST_SLOT:
      case VendorPickRule::RETURNS_SECOND_SLOT:
        honored = honored || operands[w].vendorSlot == slotRule(vendor.nan);
        break;
      // NaN from either slot: equal to native only when the operand native
      // does NOT return can never be NaN.
      case VendorPickRule::PROPAGATES_NAN:
        honored = honored || operands[o].neverNaN;
        break;
      // The non-NaN operand: equal to native only when native's winner can
      // never be NaN.
      case VendorPickRule::DROPS_NAN:
        honored = honored || operands[w].neverNaN;
        break;
      case VendorPickRule::UNSPECIFIED:
        break;
    }
    if (!honored)
      return name + " (NaN rule " + vendorPickRuleName(vendor.nan) + ") does not return the operand native's pick " +
             "returns for a NaN (operand " + std::to_string(w) + ")";
  }

  if ((native.hazards & FUSION_HAZARD_TIE_OPERAND_ORDER) != 0) {
    const int w = native.tieWinner;
    if (w < 0 || w > 1) return name + ": the native pick declares no tie winner";
    // A tie can differ in bits only between +0 and -0.
    const bool vacuous = operands[0].neverSignedZero || operands[1].neverSignedZero;
    const int slot = slotRule(vendor.tie);
    if (!vacuous && (slot < 0 || operands[w].vendorSlot != slot))
      return name + " (tie rule " + vendorPickRuleName(vendor.tie) + ") does not return the operand native's pick " +
             "returns for +0 against -0 (operand " + std::to_string(w) + ")";
  }
  return std::string();
}

}  // namespace kernelspec
}  // namespace sd
