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

#ifndef LIBND4J_KERNELSPEC_FUSIONHAZARDS_H
#define LIBND4J_KERNELSPEC_FUSIONHAZARDS_H

#include <graph/kernelspec/KernelExpr.h>

#include <cstdint>
#include <string>

// Operand-order sensitivity of the central scalar tokens, stated once
// (ADR-0141 §4, "Fusion hazards" amendment).
//
// Some central programs pick one of two operands: native sd_max(a, b) is
// select(a > b, a, b), sd_min(a, b) is select(a < b, a, b), scalar::RELU is
// select(x < t, t, x), clipping is a select chain. Which operand such a pick
// returns when either operand is NaN, or when the comparison ties (+0 against
// -0), is fixed by the operand ORDER of the native formula -- not by "the
// maximum". A vendor primitive that implements a pick has its own rule (IEEE
// maxNum drops a NaN, fmaxf may return either zero, a oneDNN Maximum
// propagates NaN only from its second source), and a vendor fusion can move
// an operand into a different position (a post-op makes the in-partition
// producer its accumulator, i.e. its first source).
//
// This header is the one declaration of those rules. A vendor partitioner or
// fused epilogue that maps an ordered pick must prove, through
// orderedPickBindingRejection, that the operand native returns on a NaN and on
// a tie is the operand the vendor primitive returns in the position the
// fusion binds it to. It generalizes the oneDNN Graph window mapping's
// max_policy constraint and its "a fused post-op flips the tie/NaN winner"
// rule (OneDnnGraphKernelExprLane.cpp) to every vendor fusion.
namespace sd {
namespace kernelspec {

enum FusionHazardBit : uint32_t {
  FUSION_HAZARD_NONE = 0u,
  // The result for a NaN in either operand depends on operand position.
  FUSION_HAZARD_NAN_OPERAND_ORDER = 1u << 0,
  // The result for an equal compare (+0 against -0) depends on operand position.
  FUSION_HAZARD_TIE_OPERAND_ORDER = 1u << 1,
};
using FusionHazardMask = uint32_t;

// The native rule of one ordered pick over two operands, by position: 0 is the
// first compare operand (ExprNode::a of MIN/MAX, the condition's `a` of a
// SELECT idiom), 1 the second. -1 when the operation is not a pick.
struct OrderedPick {
  FusionHazardMask hazards = FUSION_HAZARD_NONE;
  int nanWinner = -1;  // operand position native returns when either operand is NaN
  int tieWinner = -1;  // operand position native returns when the compare ties
  bool ordered() const { return hazards != FUSION_HAZARD_NONE; }
};

// The per-ExprOp declaration: MIN and MAX are native sd_min/sd_max (second
// operand on NaN and on a tie); every other token is not an ordered pick.
OrderedPick exprOpOrderedPick(ExprOp op);

// The SELECT-compare idioms (KernelExpr.h classifySelectCompareIdiom): MAX and
// MIN return the second compare operand on NaN/tie, MAX_SWAPPED (scalar::RELU's
// select(x < t, t, x)) the first.
OrderedPick selectIdiomOrderedPick(SelectCompareIdiom idiom);

// The union of the hazards every reachable node of `graph` carries (MIN/MAX
// tokens and SELECT-compare idioms).
FusionHazardMask exprGraphFusionHazards(const ExprGraph& graph);

// What a vendor pick primitive returns, by its own operand slots.
enum class VendorPickRule : uint8_t {
  UNSPECIFIED = 0,      // undocumented or implementation-defined
  RETURNS_FIRST_SLOT,   // the value in slot 0
  RETURNS_SECOND_SLOT,  // the value in slot 1
  PROPAGATES_NAN,       // NaN whichever slot holds it (NaN rule only)
  DROPS_NAN,            // the non-NaN operand (IEEE maxNum; NaN rule only)
};

struct VendorPickContract {
  const char* primitive = "";
  VendorPickRule nan = VendorPickRule::UNSPECIFIED;
  VendorPickRule tie = VendorPickRule::UNSPECIFIED;
  // A vendor pick whose NaN/tie rule is undocumented (Apple's vDSP_vmax/vDSP_vmin, MPSGraph
  // convolution) keeps `nan`/`tie` UNSPECIFIED; its primitive completes every untrusted element with
  // the native fix-up (VendorNativeFixup.h) or a device-side finite flag, never a pre-call value
  // proof (ADR-0201 Decision 4).
};

// One native operand as the fusion binds it to the vendor primitive.
struct PickOperandBinding {
  int vendorSlot = -1;        // the vendor slot this native operand occupies
  bool neverNaN = false;      // provably not NaN (a finite constant)
  bool neverSignedZero = false;  // provably never +-0 (a nonzero constant)
};

// Empty when binding native operands {first, second} to the vendor slots in
// `operands` returns, for every NaN and tie input, the operand native returns;
// otherwise the rejection, naming `vendor.primitive`. A partitioner calls this
// for every ordered pick it fuses; it never decides locally.
std::string orderedPickBindingRejection(const OrderedPick& native, const VendorPickContract& vendor,
                                        const PickOperandBinding operands[2]);

const char* vendorPickRuleName(VendorPickRule rule);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_FUSIONHAZARDS_H
