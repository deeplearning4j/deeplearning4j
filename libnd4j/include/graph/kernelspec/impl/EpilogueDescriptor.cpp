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
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/EpilogueDescriptor.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/NumericsPermission.h>
#include <math/KernelMathConstants.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

bool positiveZero(double value) { return value == 0.0 && !std::signbit(value); }

// One clamp bound: a constant `value`, or (input >= 0) a value-baked input
// whose value is read only at call time (classifyActivationBody's
// valueBakedInputs). A value-baked input is never a constant, so it can never
// fold into arithmetic or reach any other activation's parameter; the clamp
// matcher alone accepts it, and only as the bare (storage-rounded) input.
struct ClampBound {
  double value = 0.0;
  int input = -1;
  // A constant the stage compares against instead of `value` (clipbyvalue's
  // tArg compare word, KernelSpec::scalarBoundCompareInputs); NaN: `value`.
  double compare = std::numeric_limits<double>::quiet_NaN();
};

// Structural walk over one epilogue graph. Evaluation-policy annotations
// (computeType / noContraction, MatmulProgram::enforceEpiloguePolicy) say how
// native rounds each node; a vendor epilogue runs each family member as its
// own operation, so the walk classifies the policy-free structure (a stripped
// copy) and the KernelExpr idioms apply unchanged.
class EpilogueWalk {
 public:
  EpilogueWalk(const ExprGraph& graph, const std::vector<double>& scalars,
               const std::vector<std::pair<int, double>>* boundInputs = nullptr,
               const std::vector<int>* valueBakedInputs = nullptr,
               const std::vector<std::pair<int, int>>* valueBakedAliases = nullptr)
      : graph_(graph),
        scalars_(scalars),
        boundInputs_(boundInputs),
        valueBakedInputs_(valueBakedInputs),
        valueBakedAliases_(valueBakedAliases) {
    for (size_t i = 0; i < graph_.nodes().size(); ++i) {
      const ExprNode& node = graph_.nodes()[i];
      if (node.computeType != DataType::UNKNOWN || node.noContraction)
        graph_.setNodePolicy(Expr(&graph_, static_cast<int32_t>(i)), DataType::UNKNOWN, false);
    }
  }

  const ExprGraph& graph() const { return graph_; }

  const ExprNode* at(int32_t index) const {
    const auto& nodes = graph_.nodes();
    return index >= 0 && static_cast<size_t>(index) < nodes.size() ? &nodes[static_cast<size_t>(index)] : nullptr;
  }

  // A value every invocation sees as the same constant: literals, bound
  // scalars, bound inputs, and arithmetic over them.
  bool constant(int32_t index, double& value) const {
    uint32_t rounds = 0;
    return constant(index, value, rounds);
  }

  // The same, recording in `rounds` whether native rounds the value to
  // storage on the way (a STORAGE_ROUND, or a bound input, which is held in
  // its storage type): the folded value here is the unrounded one.
  bool constant(int32_t index, double& value, uint32_t& rounds) const {
    const ExprNode* node = at(index);
    if (node == nullptr) return false;
    double a = 0.0, b = 0.0;
    switch (node->op) {
      case ExprOp::CONST_F:
        value = node->f;
        return true;
      case ExprOp::SCALAR_PARAM:
        if (node->index < 0 || static_cast<size_t>(node->index) >= scalars_.size()) return false;
        value = scalars_[static_cast<size_t>(node->index)];
        return true;
      case ExprOp::INPUT:
        if (boundInputs_ == nullptr) return false;
        for (const auto& bound : *boundInputs_) {
          if (bound.first != node->index) continue;
          value = bound.second;
          rounds |= EPILOGUE_STORAGE_ROUNDS;
          return true;
        }
        return false;
      case ExprOp::STORAGE_ROUND:
        rounds |= EPILOGUE_STORAGE_ROUNDS;
        return constant(node->a, value, rounds);
      case ExprOp::NEG:
        if (!constant(node->a, a, rounds)) return false;
        value = -a;
        return true;
      case ExprOp::SQRT:
        if (!constant(node->a, a, rounds)) return false;
        value = std::sqrt(a);
        return true;
      case ExprOp::ADD:
      case ExprOp::SUB:
      case ExprOp::MUL:
      case ExprOp::DIV:
        if (!constant(node->a, a, rounds) || !constant(node->b, b, rounds)) return false;
        value = node->op == ExprOp::ADD ? a + b : node->op == ExprOp::SUB ? a - b : node->op == ExprOp::MUL ? a * b : a / b;
        return true;
      default:
        return false;
    }
  }

  // Whether `index` (after peeling STORAGE_ROUND, as constant() above does) is a genuine runtime
  // SCALAR_PARAM -- structural, unlike constant() above, which folds both a SCALAR_PARAM and a
  // CONST_F literal to the same double and so cannot itself distinguish "a tArg that happens to
  // equal this literal" from "the row bakes this literal in". The MUL/logisticArgument match below
  // needs exactly that distinction: swish's beta vs gelu's fixed 1.702f / silu's fixed 1.
  bool isScalarParam(int32_t index) const {
    const ExprNode* node = at(index);
    while (node != nullptr && node->op == ExprOp::STORAGE_ROUND) node = at(node->a);
    return node != nullptr && node->op == ExprOp::SCALAR_PARAM;
  }

  bool condition(int32_t index, bool& value) const {
    const ExprNode* node = at(index);
    if (node == nullptr) return false;
    double a = 0.0, b = 0.0;
    bool x = false, y = false;
    switch (node->op) {
      case ExprOp::CMP_LT: case ExprOp::CMP_LE: case ExprOp::CMP_GT:
      case ExprOp::CMP_GE: case ExprOp::CMP_EQ: case ExprOp::CMP_NE:
        if (!constant(node->a, a) || !constant(node->b, b)) return false;
        value = node->op == ExprOp::CMP_LT ? a < b : node->op == ExprOp::CMP_LE ? a <= b :
                node->op == ExprOp::CMP_GT ? a > b : node->op == ExprOp::CMP_GE ? a >= b :
                node->op == ExprOp::CMP_EQ ? a == b : a != b;
        return true;
      case ExprOp::TRUTH:
        // Native truthiness of a bound constant: NaN true, +-0 false.
        if (!constant(node->a, a)) return false;
        value = a != 0.0;
        return true;
      case ExprOp::NOT:
        if (!condition(node->a, x)) return false;
        value = !x;
        return true;
      case ExprOp::AND:
      case ExprOp::OR:
        if (!condition(node->a, x) || !condition(node->b, y)) return false;
        value = node->op == ExprOp::AND ? (x && y) : (x || y);
        return true;
      default:
        return false;
    }
  }

  // Follows STORAGE_ROUND (recording it in `rounds`) and SELECTs whose
  // condition is a bound constant.
  int32_t through(int32_t index, uint32_t& rounds) const {
    for (int guard = 0; guard < 64; ++guard) {
      const ExprNode* node = at(index);
      if (node == nullptr) return index;
      if (node->op == ExprOp::STORAGE_ROUND) {
        rounds |= EPILOGUE_STORAGE_ROUNDS;
        index = node->a;
        continue;
      }
      bool chosen = false;
      if (node->op == ExprOp::SELECT && condition(node->a, chosen)) {
        index = chosen ? node->b : node->c;
        continue;
      }
      return index;
    }
    return index;
  }

  bool isInput(int32_t index, int ordinal, uint32_t& rounds) const {
    const ExprNode* node = at(through(index, rounds));
    return node != nullptr && node->op == ExprOp::INPUT && node->index == ordinal;
  }

  // clamp(x, lo, hi) = select(x > hi, hi, select(x < lo, lo, x)) over constant bounds.
  bool clampOf(int32_t index, int32_t& x, double& lo, double& hi) const {
    const ExprNode* outer = at(index);
    if (outer == nullptr || outer->op != ExprOp::SELECT) return false;
    const ExprNode* gt = at(outer->a);
    const ExprNode* inner = at(outer->c);
    if (gt == nullptr || gt->op != ExprOp::CMP_GT || gt->b != outer->b || inner == nullptr ||
        inner->op != ExprOp::SELECT)
      return false;
    const ExprNode* lt = at(inner->a);
    if (lt == nullptr || lt->op != ExprOp::CMP_LT || lt->b != inner->b || lt->a != inner->c || gt->a != inner->c)
      return false;
    if (!constant(outer->b, hi) || !constant(inner->b, lo)) return false;
    x = inner->c;
    return true;
  }

  // The LOG1P node of sd_log1p rooted at `index` (after `through`), or null:
  // a bare LOG1P, or KernelExpr's sdLog1p, select(a == -1, pole, log1p(a)),
  // whose pole branch substitutes log(SD_EPSILON) at a == -1. Every caller
  // feeds this an exp result (>= +0, or NaN), which never equals -1, so the
  // pole branch is unreachable there and the node is exactly log1p(a); a
  // caller must prove that of its own argument before accepting the match.
  const ExprNode* log1pOf(int32_t index, uint32_t& rounds) const {
    const ExprNode* node = at(through(index, rounds));
    if (node == nullptr) return nullptr;
    if (node->op == ExprOp::LOG1P) return node;
    if (node->op != ExprOp::SELECT) return nullptr;
    const ExprNode* eq = at(node->a);
    const ExprNode* log1p = at(through(node->c, rounds));
    double minusOne = 0.0;
    if (eq == nullptr || eq->op != ExprOp::CMP_EQ || !constant(eq->b, minusOne) || minusOne != -1.0 ||
        log1p == nullptr || log1p->op != ExprOp::LOG1P || root(eq->a) != root(log1p->a))
      return nullptr;
    return log1p;
  }

  // The argument of a logistic sigmoid rooted at `index`: KernelExpr's exact
  // idiom (classifyLogisticIdiom), or the same formula over sd_exp's clamped
  // argument, 1 / (1 + exp(clamp(-x, -88, 88))) (recorded as CLAMPED_EXP).
  bool logisticArgument(int32_t index, int32_t& argument, uint32_t& numerics) const {
    int32_t x = -1;
    if (classifyLogisticIdiom(graph_, index, x) == LogisticIdiom::SIGMOID) {
      argument = x;
      return true;
    }
    const ExprNode* div = at(index);
    if (div == nullptr || div->op != ExprOp::DIV) return false;
    double one = 0.0;
    if (!constant(div->a, one) || one != 1.0) return false;
    const ExprNode* add = at(div->b);
    if (add == nullptr || add->op != ExprOp::ADD) return false;
    int32_t expIndex = -1;
    if (constant(add->a, one) && one == 1.0) expIndex = add->b;
    else if (constant(add->b, one) && one == 1.0) expIndex = add->a;
    const ExprNode* exp = at(expIndex);
    if (exp == nullptr || exp->op != ExprOp::EXP) return false;
    int32_t clamped = -1;
    double lo = 0.0, hi = 0.0;
    int32_t negIndex = exp->a;
    if (clampOf(exp->a, clamped, lo, hi)) {
      if (lo != -88.0 || hi != 88.0) return false;
      numerics |= EPILOGUE_CLAMPED_EXP;
      negIndex = clamped;
    }
    const ExprNode* neg = at(negIndex);
    if (neg == nullptr || neg->op != ExprOp::NEG) return false;
    argument = neg->a;
    return true;
  }

  // One bound stage of a clamp at `index`: SELECT(v REL k, T, F) with REL a
  // strict compare of the value v against a constant k (either side), and
  // {T, F} = {v, k} (k by value: a lifted literal and a separate constant
  // node are the same bound). `lower`: the stage is max(v, k); `falseIsValue`:
  // a NaN or a +0/-0 tie (the compare is false) returns v rather than k.
  // A clamp bound at `index`: a constant, or a value-baked input read bare
  // (through storage rounds only -- it is held in its storage type, as a
  // bound input is).
  bool clampBound(int32_t index, ClampBound& bound, uint32_t& rounds) const {
    double value = 0.0;
    if (constant(index, value, rounds)) {
      bound = ClampBound{value, -1};
      return true;
    }
    if (valueBakedInputs_ == nullptr) return false;
    const ExprNode* node = at(index);
    while (node != nullptr && node->op == ExprOp::STORAGE_ROUND) node = at(node->a);
    if (node == nullptr || node->op != ExprOp::INPUT) return false;
    int read = node->index;
    if (valueBakedAliases_ != nullptr)
      for (const auto& alias : *valueBakedAliases_)
        if (alias.first == read) read = alias.second;
    for (int ordinal : *valueBakedInputs_) {
      if (ordinal != read) continue;
      bound = ClampBound{0.0, ordinal};
      rounds |= EPILOGUE_STORAGE_ROUNDS;
      return true;
    }
    return false;
  }

  bool boundLike(int32_t index) const {
    ClampBound ignored;
    uint32_t rounds = 0;
    return clampBound(index, ignored, rounds);
  }

  // The compare of a bound stage: v REL k with REL a strict compare and k a
  // clamp bound on either side. `valueBelow`: the compare reads "v < k".
  bool boundCompare(int32_t cmpIndex, int32_t& value, ClampBound& bound, bool& valueBelow, uint32_t& rounds) const {
    const ExprNode* cmp = at(cmpIndex);
    if (cmp == nullptr || (cmp->op != ExprOp::CMP_LT && cmp->op != ExprOp::CMP_GT)) return false;
    ClampBound k;
    uint32_t kRounds = 0;
    if (clampBound(cmp->b, k, kRounds) && !boundLike(cmp->a)) {
      value = cmp->a;
      valueBelow = cmp->op == ExprOp::CMP_LT;
    } else if (clampBound(cmp->a, k, kRounds) && !boundLike(cmp->b)) {
      value = cmp->b;
      valueBelow = cmp->op == ExprOp::CMP_GT;  // k > v
    } else {
      return false;
    }
    bound = k;
    rounds |= kRounds;
    return true;
  }

  // The same bound: the same value-baked input, or an equal constant.
  bool isBound(int32_t branch, const ClampBound& k) const {
    ClampBound b;
    uint32_t ignored = 0;
    if (!clampBound(branch, b, ignored)) return false;
    return k.input >= 0 ? b.input == k.input : b.input < 0 && b.value == k.value;
  }

  int32_t root(int32_t index) const {
    uint32_t ignored = 0;
    return through(index, ignored);
  }

  // A pick stage at `index`: SELECT(v REL k, T, F) with {T, F} = {v, k} (k
  // by value: a lifted literal and a separate constant node are the same
  // bound). `lower`: the stage is max(v, k); `falseIsValue`: a NaN or a
  // +0/-0 tie (the compare is false) returns v rather than k.
  bool boundStage(int32_t index, int32_t& value, ClampBound& bound, bool& lower, bool& falseIsValue,
                  uint32_t& rounds) const {
    const ExprNode* sel = at(index);
    if (sel == nullptr || sel->op != ExprOp::SELECT) return false;
    int32_t v = -1;
    ClampBound k;
    bool valueBelow = false;
    uint32_t r = 0;
    if (!boundCompare(sel->a, v, k, valueBelow, r)) return false;
    const int32_t vRoot = root(v);
    bool trueIsBound = false;
    if (isBound(sel->b, k) && root(sel->c) == vRoot) trueIsBound = true;
    else if (root(sel->b) == vRoot && isBound(sel->c, k)) trueIsBound = false;
    else return false;
    // v < k ? k : v and v > k ? v : k are max(v, k); the other two are min.
    lower = trueIsBound == valueBelow;
    falseIsValue = trueIsBound;
    value = v;
    bound = k;
    rounds |= r;
    return true;
  }

  // A guard stage at `index`: SELECT(v REL k, k, rest).
  bool guardStage(int32_t index, int32_t& value, ClampBound& bound, bool& lower, int32_t& rest,
                  uint32_t& rounds) const {
    const ExprNode* sel = at(index);
    if (sel == nullptr || sel->op != ExprOp::SELECT) return false;
    int32_t v = -1;
    ClampBound k;
    bool valueBelow = false;
    uint32_t r = 0;
    if (!boundCompare(sel->a, v, k, valueBelow, r)) return false;
    ClampBound picked = k;
    if (!isBound(sel->b, k)) {
      // A compare word (clip_bound_words.h): v REL c ? w : rest, comparing against one constant and returning
      // another -- both constants, so the vendor clamps to w and the compare stays exact information.
      uint32_t pickedRounds = 0;
      if (k.input >= 0 || !clampBound(sel->b, picked, pickedRounds) || picked.input >= 0) return false;
      picked.compare = k.value;
      r |= pickedRounds;
    }
    // v < k ? k : ... raises v to k (the lower bound); v > k ? k : ... caps it.
    lower = valueBelow;
    value = v;
    bound = picked;
    rest = sel->c;
    rounds |= r;
    return true;
  }

  // A clamp of x between two constant bounds, as native writes one: a guard
  // chain select(x REL k1, k1, select(x REL k2, k2, x)) (clip_by_value,
  // hardtanh: NaN and ties keep x), or nested picks pick(pick(x, k2), k1)
  // (relu6's select(r < 6, r, 6) over select(x < t, t, x)). Reports native's
  // NaN result and, per bound, whether a +0/-0 tie returns the element (0)
  // or the bound (1).
  bool clampForm(int32_t index, int32_t& x, ClampBound& lo, ClampBound& hi, EpilogueClampNaN& nan, int& tieLow,
                 int& tieHigh, uint32_t& rounds) const {
    {
      int32_t v1 = -1, v2 = -1, rest1 = -1, rest2 = -1;
      ClampBound k1, k2;
      bool lower1 = false, lower2 = false;
      uint32_t r = 0;
      if (guardStage(index, v1, k1, lower1, rest1, r) && guardStage(root(rest1), v2, k2, lower2, rest2, r) &&
          root(v1) == root(v2) && root(rest2) == root(v2) && lower1 != lower2) {
        x = v2;
        lo = lower1 ? k1 : k2;
        hi = lower1 ? k2 : k1;
        // Every compare is false for NaN and for a tie: x passes through. A compare word that differs from its
        // value (c != v, v the adjacent T value past c) returns the BOUND at x == v: the +0/-0 tie at a zero v.
        nan = EpilogueClampNaN::ELEMENT;
        tieLow = lo.compare == lo.compare && lo.compare != lo.value ? 1 : 0;
        tieHigh = hi.compare == hi.compare && hi.compare != hi.value ? 1 : 0;
        rounds |= r;
        return true;
      }
    }
    int32_t outerValue = -1, innerValue = -1;
    ClampBound outerBound, innerBound;
    bool outerLower = false, innerLower = false, outerFalseValue = false, innerFalseValue = false;
    uint32_t r = 0;
    if (!boundStage(index, outerValue, outerBound, outerLower, outerFalseValue, r)) return false;
    // Nested picks: the outer stage's value is the inner stage.
    if (!boundStage(root(outerValue), innerValue, innerBound, innerLower, innerFalseValue, r))
      return false;
    if (outerLower == innerLower) return false;
    x = innerValue;
    lo = outerLower ? outerBound : innerBound;
    hi = outerLower ? innerBound : outerBound;
    const EpilogueClampNaN innerBoundNan = innerLower ? EpilogueClampNaN::LOW_BOUND : EpilogueClampNaN::HIGH_BOUND;
    const EpilogueClampNaN outerBoundNan = outerLower ? EpilogueClampNaN::LOW_BOUND : EpilogueClampNaN::HIGH_BOUND;
    // The inner pick returns x (NaN) or its bound; a NaN reaching the outer
    // pick returns r (NaN) or the outer bound.
    nan = !innerFalseValue ? innerBoundNan : outerFalseValue ? EpilogueClampNaN::ELEMENT : outerBoundNan;
    const int innerTie = innerFalseValue ? 0 : 1;
    const int outerTie = outerFalseValue ? 0 : 1;
    tieLow = innerLower ? innerTie : outerTie;
    tieHigh = innerLower ? outerTie : innerTie;
    rounds |= r;
    return true;
  }

  // Synthesizes, for structural matching only, the node `1 / graph_[index]`
  // -- the MUL-rooted factor an activation-gradient row would carry if its
  // own author had written "gradO * (1/denom)" instead of "gradO / denom".
  // Lets classifyActivationGradient's DIV-rooted case reuse every existing
  // MUL-factor matcher (matchTanhDerivative .. matchSoftsignDerivative)
  // unchanged: a row written as upstream / boundedDenominator(x) (the form
  // that avoids ever materializing a standalone reciprocal that could
  // underflow to a subnormal a flushing device then zeroes before the
  // multiply) is otherwise invisible to matchers that all expect a literal
  // MUL at the body's root. The synthesized node is appended to this walk's
  // own private `graph_` copy (built fresh per classification call and never
  // read back into the real plan/lowering), so this never changes what is
  // actually emitted or executed -- only what the classifier's structural
  // walk sees. `graph_` is `mutable` solely to let this const-qualified
  // helper append to that private copy from the const matcher call chain.
  int32_t reciprocalOf(int32_t index) const {
    const Expr one = graph_.c(1.0);
    const Expr denom(&graph_, index);
    return graph_.binary(ExprOp::DIV, one, denom).index();
  }

 private:
  mutable ExprGraph graph_;
  const std::vector<double>& scalars_;
  const std::vector<std::pair<int, double>>* boundInputs_ = nullptr;
  const std::vector<int>* valueBakedInputs_ = nullptr;
  const std::vector<std::pair<int, int>>* valueBakedAliases_ = nullptr;
};

// The input x of sd_softplus<T, T> / softplus() (KernelExpr.cpp) rooted at the
// ADD node `index`, or -1: max(x, 0) + sd_log1p(sd_exp(-|x|)), with
// max(x,0) = select(x>0,x,0) and |x| = select(x<0,-x,x) -- native's own SELECT
// form, never a literal MAX/ABS ExprOp node (EpilogueDescriptor.h's doc
// comment on SOFTPLUS). sd_exp's clamp (sdExp(y) = exp(clamp(y,-88,88))) wraps
// its argument structurally, although softplus's -|x| <= 0 never reaches it;
// sd_log1p's pole select is unreachable over an exp result (log1pOf). The one
// recogniser for softplus, standalone (SOFTPLUS) and nested (MISH).
int32_t softplusArgument(const EpilogueWalk& walk, int32_t index, uint32_t& numerics) {
  const ExprNode* node = walk.at(index);
  if (node == nullptr || node->op != ExprOp::ADD) return -1;
  for (int side = 0; side < 2; ++side) {
    uint32_t maxRounds = 0, tailRounds = 0;
    const int32_t maxIndex = walk.through(side == 0 ? node->a : node->b, maxRounds);
    const int32_t tailIndex = walk.through(side == 0 ? node->b : node->a, tailRounds);
    const ExprNode* maxSel = walk.at(maxIndex);
    if (maxSel == nullptr || maxSel->op != ExprOp::SELECT) continue;
    const ExprNode* maxCmp = walk.at(maxSel->a);
    double maxZero = 1.0;
    uint32_t maxCmpRounds = 0;
    if (maxCmp == nullptr || maxCmp->op != ExprOp::CMP_GT || !walk.constant(maxCmp->b, maxZero, maxCmpRounds) ||
        maxZero != 0.0)
      continue;
    const int32_t x = walk.root(maxCmp->a);
    double maxFalseZero = 1.0;
    if (walk.root(maxSel->b) != x || !walk.constant(maxSel->c, maxFalseZero) || maxFalseZero != 0.0) continue;
    const ExprNode* log1p = walk.log1pOf(tailIndex, tailRounds);
    if (log1p == nullptr) continue;
    uint32_t expRounds = 0;
    const int32_t expIndex = walk.through(log1p->a, expRounds);
    const ExprNode* expNode = walk.at(expIndex);
    if (expNode == nullptr || expNode->op != ExprOp::EXP) continue;
    int32_t negIndexCandidate = expNode->a;
    int32_t clampedArg = -1;
    double clo = 0.0, chi = 0.0;
    if (walk.clampOf(expNode->a, clampedArg, clo, chi)) {
      if (clo != -88.0 || chi != 88.0) continue;
      expRounds |= EPILOGUE_CLAMPED_EXP;
      negIndexCandidate = clampedArg;
    }
    uint32_t negRounds = 0;
    const int32_t negIndex = walk.through(negIndexCandidate, negRounds);
    const ExprNode* negNode = walk.at(negIndex);
    if (negNode == nullptr || negNode->op != ExprOp::NEG) continue;
    uint32_t absRounds = 0;
    const int32_t absIndex = walk.through(negNode->a, absRounds);
    const ExprNode* absSel = walk.at(absIndex);
    if (absSel == nullptr || absSel->op != ExprOp::SELECT) continue;
    const ExprNode* absCmp = walk.at(absSel->a);
    double absZero = 1.0;
    uint32_t absCmpRounds = 0;
    if (absCmp == nullptr || absCmp->op != ExprOp::CMP_LT || !walk.constant(absCmp->b, absZero, absCmpRounds) ||
        absZero != 0.0 || walk.root(absCmp->a) != x)
      continue;
    uint32_t negBranchRounds = 0;
    const ExprNode* negBranchNode = walk.at(walk.through(absSel->b, negBranchRounds));
    if (negBranchNode == nullptr || negBranchNode->op != ExprOp::NEG || walk.root(negBranchNode->a) != x) continue;
    if (walk.root(absSel->c) != x) continue;
    numerics |= maxRounds | tailRounds | maxCmpRounds | expRounds | negRounds | absRounds | absCmpRounds |
                negBranchRounds;
    return x;
  }
  return -1;
}

// Peels the activation at `root`, leaving its input in `input`.
void classifyActivation(const EpilogueWalk& walk, int32_t root, EpilogueDescriptor& d, int32_t& input) {
  input = root;
  uint32_t rounds = 0;
  int32_t top = walk.through(root, rounds);
  const ExprNode* node = walk.at(top);
  if (node == nullptr) return;

  // expEquation (KernelSpecBuiltinRegistration.h): select(r == +inf, 65504, r)
  // over r = storageRound(sdExp(x)) -- sd_exp<float16>'s overflow cap. Peeled
  // here (recorded as EPILOGUE_HALF_OVERFLOW_CAP) so the EXP arm below sees the
  // exp itself; without this the top-level SELECT matched no activation and
  // Exp had no vendor row at all, even for storage types the cap never fires on.
  if (node->op == ExprOp::SELECT) {
    const ExprNode* isInf = walk.at(node->a);
    double inf = 0.0, cap = 0.0;
    uint32_t capRounds = 0;
    if (isInf != nullptr && isInf->op == ExprOp::CMP_EQ && walk.constant(isInf->b, inf) && std::isinf(inf) &&
        inf > 0.0 && walk.constant(node->b, cap, capRounds) && cap == 65504.0 &&
        walk.root(node->c) == walk.root(isInf->a)) {
      uint32_t valueRounds = 0;
      const int32_t value = walk.through(node->c, valueRounds);
      const ExprNode* capped = walk.at(value);
      if (capped != nullptr && capped->op == ExprOp::EXP) {
        rounds |= valueRounds | capRounds | EPILOGUE_HALF_OVERFLOW_CAP;
        top = value;
        node = capped;
      }
    }
  }

  if (node->op == ExprOp::SELECT) {
    int32_t x = -1, y = -1;
    const SelectCompareIdiom idiom = classifySelectCompareIdiom(walk.graph(), top, x, y);
    double threshold = 0.0;
    uint32_t thresholdRounds = 0;
    if (idiom == SelectCompareIdiom::MAX_SWAPPED && walk.constant(y, threshold, thresholdRounds)) {
      // scalar::RELU: select(x < t, t, x) = max(x, t). t == +0 is the vendor relu.
      if (positiveZero(threshold)) {
        d.activation = EpilogueActivation::RELU;
        d.activationPick = selectIdiomOrderedPick(idiom);
        d.activationNumerics |= rounds;
        input = x;
        return;
      }
      // x < NaN is false for every x: the select returns x unchanged, the identity, not a clamp (lo <= hi
      // fails, the same rule the clampForm branch below applies to constant bounds).
      if (std::isnan(threshold)) {
        d.reason = "relu threshold NaN selects x unchanged: not one clamp";
        return;
      }
      // Any other t (-0, a nonzero value, +-inf) is the one-sided clamp [t, +inf]: NaN and the tie x == t
      // both fail x < t and return the element (clampNan ELEMENT, tie winner 0 = the element, clampForm's
      // encoding). Every clamp-capable vendor implements this form, so it is never a decline.
      d.activation = EpilogueActivation::CLAMP;
      d.clampLow = threshold;
      d.clampHigh = std::numeric_limits<double>::infinity();
      d.clampNan = EpilogueClampNaN::ELEMENT;
      d.activationPick.hazards = FUSION_HAZARD_TIE_OPERAND_ORDER;
      d.activationPick.tieWinner = 0;
      d.activationNumerics |= rounds | thresholdRounds;
      input = x;
      return;
    }

    // HardSigmoid (ops.h) / hardSigmoid() (KernelExpr.cpp): sdMin(1,
    // sdMax(0, storageRound(storageRound(0.2f * x) + 0.5))) = SELECT(ONE <
    // innerMax, ONE, innerMax), innerMax = SELECT(ZERO > y, ZERO, y). Tried
    // BEFORE walk.clampForm below: that generic nested-pick recognizer would
    // otherwise match this exact shape too (its "clamped" value resolving to
    // y, not x), only to have classifyActivationBody's own final
    // walk.isInput(input, 0, ...) check reject it downstream -- a correct
    // but indirect decline this direct match preempts with the right
    // activation instead.
    {
      const ExprNode* outerCmp = walk.at(node->a);
      double one = 0.0;
      uint32_t hsRounds = 0;
      if (outerCmp != nullptr && outerCmp->op == ExprOp::CMP_LT && walk.constant(outerCmp->a, one, hsRounds) &&
          one == 1.0 && walk.root(outerCmp->b) == walk.root(node->c)) {
        double trueOne = 0.0;
        uint32_t trueRounds = 0;
        const int32_t innerIndex = walk.through(node->c, hsRounds);
        const ExprNode* innerSel = walk.at(innerIndex);
        if (walk.constant(node->b, trueOne, trueRounds) && trueOne == 1.0 && innerSel != nullptr &&
            innerSel->op == ExprOp::SELECT) {
          const ExprNode* innerCmp = walk.at(innerSel->a);
          double zeroBound = 1.0;
          uint32_t innerCmpRounds = 0;
          double falseZero = 1.0;
          uint32_t falseRounds = 0;
          if (innerCmp != nullptr && innerCmp->op == ExprOp::CMP_GT &&
              walk.constant(innerCmp->a, zeroBound, innerCmpRounds) && zeroBound == 0.0 &&
              walk.root(innerCmp->b) == walk.root(innerSel->c) && walk.constant(innerSel->b, falseZero, falseRounds) &&
              falseZero == 0.0) {
            uint32_t yRounds = 0;
            const int32_t yIndex = walk.through(innerSel->c, yRounds);
            const ExprNode* addNode = walk.at(yIndex);
            bool matched = false;
            uint32_t matchedRounds = 0;
            int32_t xIndex = -1;
            if (addNode != nullptr && addNode->op == ExprOp::ADD) {
              for (int side = 0; side < 2 && !matched; ++side) {
                double half = 0.0;
                uint32_t halfRounds = 0;
                if (!walk.constant(side == 0 ? addNode->a : addNode->b, half, halfRounds) || half != 0.5) continue;
                uint32_t scaledRounds = 0;
                const int32_t scaledIndex = walk.through(side == 0 ? addNode->b : addNode->a, scaledRounds);
                const ExprNode* mulNode = walk.at(scaledIndex);
                if (mulNode == nullptr || mulNode->op != ExprOp::MUL) continue;
                for (int mside = 0; mside < 2 && !matched; ++mside) {
                  double scale = 0.0;
                  uint32_t scaleRounds = 0;
                  const int32_t xSide = mside == 0 ? mulNode->b : mulNode->a;
                  if (!walk.constant(mside == 0 ? mulNode->a : mulNode->b, scale, scaleRounds) ||
                      scale != static_cast<double>(0.2f))
                    continue;
                  uint32_t xRounds = 0;
                  if (!walk.isInput(xSide, 0, xRounds)) continue;
                  matched = true;
                  xIndex = xSide;
                  matchedRounds = halfRounds | scaledRounds | scaleRounds | xRounds;
                }
              }
            }
            if (matched) {
              d.activation = EpilogueActivation::HARD_SIGMOID;
              d.activationNumerics |= rounds | hsRounds | trueRounds | innerCmpRounds | falseRounds | yRounds |
                                      matchedRounds;
              input = xIndex;
              return;
            }
          }
        }
      }
    }

    int32_t clamped = -1;
    ClampBound lo, hi;
    EpilogueClampNaN nan = EpilogueClampNaN::UNSPECIFIED;
    int tieLow = 0, tieHigh = 0;
    uint32_t boundRounds = 0;
    if (walk.clampForm(top, clamped, lo, hi, nan, tieLow, tieHigh, boundRounds)) {
      // Both bound orders agree only for lo <= hi (relu6 with a cutoff above
      // 6 is the constant 6, a guard chain with lo > hi is not a clamp). A
      // value-baked bound is known only at call time, where
      // valueBakedClampRejection (DelegationBackend.h) applies both checks.
      const bool constantBounds = lo.input < 0 && hi.input < 0;
      if (constantBounds && !(lo.value <= hi.value)) {
        d.reason = "clamp bounds " + std::to_string(lo.value) + " > " + std::to_string(hi.value) +
                   " are not one clamp";
        return;
      }
      // A clamp to [0, 0] ties at both bounds; it is one rule (tieWinner below) exactly when both stages
      // break the +0/-0 tie the same way -- the rule a value-baked pair that may both be zero obeys below.
      if (constantBounds && lo.value == 0.0 && hi.value == 0.0 && tieLow != tieHigh) {
        d.reason = "a clamp to [0, 0] whose two stages break the +0/-0 tie differently has no single tie rule";
        return;
      }
      // A +0/-0 tie happens only at a zero bound; with none the rule is
      // vacuous (admitEpilogue's neverSignedZero binding). A value-baked
      // bound may be zero at call time, so the rule is fixed here and must be
      // one rule for every bound that can be zero.
      const bool lowMayBeZero = lo.input >= 0 || lo.value == 0.0;
      const bool highMayBeZero = hi.input >= 0 || hi.value == 0.0;
      if (!constantBounds && lowMayBeZero && highMayBeZero && tieLow != tieHigh) {
        d.reason = "a value-baked clamp bound has no single +0/-0 tie rule";
        return;
      }
      d.activation = EpilogueActivation::CLAMP;
      // A value-baked bound's value is NaN until the call reads its input.
      d.clampLow = lo.input >= 0 ? std::numeric_limits<double>::quiet_NaN() : lo.value;
      d.clampHigh = hi.input >= 0 ? std::numeric_limits<double>::quiet_NaN() : hi.value;
      d.clampLowInput = lo.input;
      d.clampHighInput = hi.input;
      // Always filled for a constant bound (the value itself when the stage compares against it); a value-baked
      // bound's compare is its value, known only when resolveValueBakedClamp reads it.
      d.clampLowCompare = lo.input >= 0 ? std::numeric_limits<double>::quiet_NaN()
                                         : (lo.compare == lo.compare ? lo.compare : lo.value);
      d.clampHighCompare = hi.input >= 0 ? std::numeric_limits<double>::quiet_NaN()
                                          : (hi.compare == hi.compare ? hi.compare : hi.value);
      d.clampNan = nan;
      d.activationPick.hazards = FUSION_HAZARD_TIE_OPERAND_ORDER;
      d.activationPick.tieWinner = lowMayBeZero ? tieLow : highMayBeZero ? tieHigh : 0;
      d.activationNumerics |= rounds | boundRounds;
      input = clamped;
      return;
    }

    // thresholdRelu_ (helpers/activations.cpp) / thresholdedReluEquation:
    // x > (T)threshold ? x : 0, threshold a genuine row parameter (never a
    // fixed constant like RELU's own +0), read through the invocation's
    // bound scalar exactly as walk.constant's SCALAR_PARAM case already
    // resolves it. Never confused with RELU's own select(x < t, t, x)
    // MAX_SWAPPED idiom above: the false branch here is a FRESH constant 0,
    // not the same node as the compare's own threshold operand, so
    // classifySelectCompareIdiom never recognises this shape at all.
    {
      const ExprNode* trCmp = walk.at(node->a);
      double threshold = 0.0;
      uint32_t trRounds = 0;
      if (trCmp != nullptr && trCmp->op == ExprOp::CMP_GT && walk.constant(trCmp->b, threshold, trRounds)) {
        const int32_t x = walk.root(trCmp->a);
        double falseZero = 1.0;
        uint32_t falseRounds = 0;
        if (walk.root(node->b) == x && walk.constant(node->c, falseZero, falseRounds) && falseZero == 0.0) {
          d.activation = EpilogueActivation::THRESHOLDED_RELU;
          d.activationAlpha = threshold;
          d.activationNumerics |= rounds | trRounds | falseRounds;
          input = x;
          return;
        }
      }
    }

    // simdOps::SELU / seluEquation: x > 0 ? lambda * x : lambda *
    // storageRound(alpha * sd_expm1(x)), lambda/alpha each a fixed,
    // storage-rounded constant (EpilogueDescriptor.h's own doc comment).
    // Mirrors the ELU exp-cap/clamp handling just below for EXPM1 instead of
    // EXP.
    {
      const ExprNode* seluCmp = walk.at(node->a);
      double seluZero = 1.0;
      uint32_t seluCmpRounds = 0;
      if (seluCmp != nullptr && seluCmp->op == ExprOp::CMP_GT && walk.constant(seluCmp->b, seluZero, seluCmpRounds) &&
          seluZero == 0.0) {
        const int32_t x = walk.root(seluCmp->a);
        uint32_t trueRounds = 0;
        const ExprNode* trueMul = walk.at(walk.through(node->b, trueRounds));
        uint32_t falseRounds = 0;
        const ExprNode* falseMul = walk.at(walk.through(node->c, falseRounds));
        bool matched = false;
        double lambdaOut = 0.0;
        double alphaOut = 0.0;
        uint32_t matchedRounds = 0;
        int32_t xOut = -1;
        if (trueMul != nullptr && trueMul->op == ExprOp::MUL && falseMul != nullptr && falseMul->op == ExprOp::MUL) {
          for (int trueSide = 0; trueSide < 2 && !matched; ++trueSide) {
            double lambda1 = 0.0;
            uint32_t lambdaRounds = 0;
            if (!walk.constant(trueSide == 0 ? trueMul->a : trueMul->b, lambda1, lambdaRounds)) continue;
            if (walk.root(trueSide == 0 ? trueMul->b : trueMul->a) != x) continue;
            for (int falseSide = 0; falseSide < 2 && !matched; ++falseSide) {
              double lambda2 = 0.0;
              uint32_t lambda2Rounds = 0;
              if (!walk.constant(falseSide == 0 ? falseMul->a : falseMul->b, lambda2, lambda2Rounds) ||
                  lambda2 != lambda1)
                continue;
              uint32_t innerRounds = 0;
              const int32_t innerIndex = walk.through(falseSide == 0 ? falseMul->b : falseMul->a, innerRounds);
              const ExprNode* innerMul = walk.at(innerIndex);
              if (innerMul == nullptr || innerMul->op != ExprOp::MUL) continue;
              for (int alphaSide = 0; alphaSide < 2 && !matched; ++alphaSide) {
                double alpha = 0.0;
                uint32_t alphaRounds = 0;
                if (!walk.constant(alphaSide == 0 ? innerMul->a : innerMul->b, alpha, alphaRounds)) continue;
                uint32_t expRounds = 0;
                int32_t value = walk.through(alphaSide == 0 ? innerMul->b : innerMul->a, expRounds);
                const ExprNode* expm1 = walk.at(value);
                if (expm1 == nullptr || expm1->op != ExprOp::EXPM1) continue;
                int32_t argument = expm1->a;
                int32_t clampedArg = -1;
                double elo = 0.0, ehi = 0.0;
                if (walk.clampOf(expm1->a, clampedArg, elo, ehi)) {
                  if (elo != -88.0 || ehi != 88.0) continue;
                  expRounds |= EPILOGUE_CLAMPED_EXP;
                  argument = clampedArg;
                }
                if (walk.root(argument) != x) continue;
                matched = true;
                lambdaOut = lambda1;
                alphaOut = alpha;
                xOut = x;
                matchedRounds = lambdaRounds | lambda2Rounds | innerRounds | alphaRounds | expRounds;
              }
            }
          }
        }
        if (matched) {
          d.activation = EpilogueActivation::SELU;
          d.activationScale = lambdaOut;
          d.activationAlpha = alphaOut;
          d.activationNumerics |= rounds | seluCmpRounds | trueRounds | falseRounds | matchedRounds;
          input = xOut;
          return;
        }
      }
    }

    // scalar::LeakyRELU select(x < 0, alpha * x, x) and sd_elu
    // select(x >= 0, x, alpha * expm1(x)): a sign test on x whose one branch
    // is x and the other alpha times a function of x.
    const ExprNode* cmp = walk.at(node->a);
    double zero = 1.0;
    if (cmp != nullptr && (cmp->op == ExprOp::CMP_LT || cmp->op == ExprOp::CMP_GE) && walk.constant(cmp->b, zero) &&
        zero == 0.0) {
      const int32_t x = walk.root(cmp->a);
      const bool negativeFirst = cmp->op == ExprOp::CMP_LT;
      const int32_t identityBranch = negativeFirst ? node->c : node->b;
      const int32_t scaledBranch = negativeFirst ? node->b : node->c;
      uint32_t branchRounds = 0;
      const ExprNode* scaled = walk.at(walk.through(scaledBranch, branchRounds));
      if (walk.root(identityBranch) == x && scaled != nullptr && scaled->op == ExprOp::MUL) {
        for (int side = 0; side < 2; ++side) {
          double alpha = 0.0;
          uint32_t alphaRounds = 0;
          if (!walk.constant(side == 0 ? scaled->a : scaled->b, alpha, alphaRounds)) continue;
          const int32_t operand = side == 0 ? scaled->b : scaled->a;
          if (negativeFirst) {
            // x < 0 ? alpha * x : x
            if (walk.root(operand) != x) continue;
            d.activation = EpilogueActivation::LEAKY_RELU;
          } else {
            // x >= 0 ? x : alpha * expm1Equation(x), whose HALF overflow
            // cap select(r == inf, 65504, r) is dead on the x < 0 branch.
            uint32_t expRounds = 0;
            int32_t value = walk.through(operand, expRounds);
            const ExprNode* cap = walk.at(value);
            if (cap != nullptr && cap->op == ExprOp::SELECT) {
              const ExprNode* isInf = walk.at(cap->a);
              double inf = 0.0;
              if (isInf == nullptr || isInf->op != ExprOp::CMP_EQ || !walk.constant(isInf->b, inf) ||
                  !std::isinf(inf) || inf < 0.0 || walk.root(cap->c) != walk.root(isInf->a))
                continue;
              value = walk.through(cap->c, expRounds);
            }
            const ExprNode* expm1 = walk.at(value);
            if (expm1 == nullptr || expm1->op != ExprOp::EXPM1) continue;
            int32_t argument = expm1->a;
            int32_t clampedArg = -1;
            double lo = 0.0, hi = 0.0;
            if (walk.clampOf(argument, clampedArg, lo, hi)) {
              if (lo != -88.0 || hi != 88.0) continue;
              expRounds |= EPILOGUE_CLAMPED_EXP;
              argument = clampedArg;
            }
            if (walk.root(argument) != x) continue;
            d.activation = EpilogueActivation::ELU;
            branchRounds |= expRounds;
          }
          d.activationAlpha = alpha;
          d.activationNumerics |= rounds | branchRounds | alphaRounds;
          input = x;
          return;
        }
      }
    }
    return;
  }

  if (node->op == ExprOp::TANH) {
    // sd_tanh: the compute type's tanh, rounded to storage.
    d.activation = EpilogueActivation::TANH;
    d.activationNumerics |= rounds;
    input = node->a;
    return;
  }

  if (node->op == ExprOp::EXP) {
    // sd_exp: exp(clamp(x, -88, 88)). The clamp is the same nested-SELECT
    // shape walk.clampOf already proves for the sigmoid/ELU exp arguments
    // above; a plain, unclamped EXP (no wrapping SELECT pair) is still sd_exp
    // for a graph that never represents the clamp explicitly.
    int32_t clamped = -1;
    double lo = 0.0, hi = 0.0;
    int32_t argument = node->a;
    if (walk.clampOf(node->a, clamped, lo, hi)) {
      if (lo != -88.0 || hi != 88.0) {
        d.reason = "exp clamp [" + std::to_string(lo) + ", " + std::to_string(hi) + "] is not sd_exp's [-88, 88]";
        return;
      }
      rounds |= EPILOGUE_CLAMPED_EXP;
      argument = clamped;
    }
    d.activation = EpilogueActivation::EXP;
    d.activationNumerics |= rounds;
    input = argument;
    return;
  }

  if (node->op == ExprOp::NEG) {
    // simdOps::LogSigmoid: -sd_log1p(sd_exp(clamp(-x, -88, 88))).
    uint32_t log1pRounds = 0;
    const ExprNode* log1pNode = walk.log1pOf(node->a, log1pRounds);
    if (log1pNode != nullptr) {
      uint32_t expRounds = 0;
      const int32_t expIndex = walk.through(log1pNode->a, expRounds);
      const ExprNode* expNode = walk.at(expIndex);
      if (expNode != nullptr && expNode->op == ExprOp::EXP) {
        int32_t clamped = -1;
        double lo = 0.0, hi = 0.0;
        int32_t negArgument = expNode->a;
        uint32_t clampRounds = 0;
        if (walk.clampOf(expNode->a, clamped, lo, hi)) {
          if (lo != -88.0 || hi != 88.0) {
            d.reason = "log_sigmoid's exp clamp [" + std::to_string(lo) + ", " + std::to_string(hi) +
                      "] is not sd_exp's [-88, 88]";
            return;
          }
          clampRounds |= EPILOGUE_CLAMPED_EXP;
          negArgument = clamped;
        }
        uint32_t innerNegRounds = 0;
        const int32_t innerNegIndex = walk.through(negArgument, innerNegRounds);
        const ExprNode* innerNeg = walk.at(innerNegIndex);
        if (innerNeg != nullptr && innerNeg->op == ExprOp::NEG) {
          d.activation = EpilogueActivation::LOG_SIGMOID;
          d.activationNumerics |= rounds | log1pRounds | expRounds | clampRounds | innerNegRounds;
          input = innerNeg->a;
          return;
        }
      }
    }
    return;
  }

  if (node->op == ExprOp::ADD) {
    uint32_t softplusRounds = 0;
    const int32_t x = softplusArgument(walk, top, softplusRounds);
    if (x < 0) return;
    d.activation = EpilogueActivation::SOFTPLUS;
    d.activationNumerics |= rounds | softplusRounds;
    input = x;
    return;
  }

  if (node->op == ExprOp::DIV) {
    // transform::SoftSign / softSignEquation (KernelSpecBuiltinRegistration.h):
    // (T)x / ((T)1 + sd_abs(x)), the sum (not the division) the one
    // STORAGE_ROUND boundary; sd_abs is a literal ExprOp::ABS node here
    // (unlike softplus's own hand-rolled SELECT form above). Deliberately
    // falls through on a miss (no `return` here) rather than declining
    // outright: sd_sigmoid's own 1 / (1 + exp(...)) body is ALSO DIV-rooted,
    // and the dedicated, unconditional sigmoid check immediately below must
    // still run for it -- returning unconditionally here, as every other
    // node->op branch in this function does, would silently swallow every
    // bare SIGMOID row before that check ever sees it.
    const int32_t x = walk.root(node->a);
    uint32_t denomRounds = 0;
    const int32_t denomIndex = walk.through(node->b, denomRounds);
    const ExprNode* addNode = walk.at(denomIndex);
    if (addNode != nullptr && addNode->op == ExprOp::ADD) {
      for (int side = 0; side < 2; ++side) {
        double one = 0.0;
        uint32_t oneRounds = 0;
        if (!walk.constant(side == 0 ? addNode->a : addNode->b, one, oneRounds) || one != 1.0) continue;
        const ExprNode* absNode = walk.at(walk.through(side == 0 ? addNode->b : addNode->a, oneRounds));
        if (absNode == nullptr || absNode->op != ExprOp::ABS) continue;
        if (walk.root(absNode->a) != x) continue;
        d.activation = EpilogueActivation::SOFTSIGN;
        d.activationNumerics |= rounds | denomRounds | oneRounds;
        input = x;
        return;
      }
    }
  }

  {
    // sd_sigmoid: 1 / (1 + exp(clamp(-x, -88, 88))).
    int32_t argument = -1;
    uint32_t numerics = 0;
    if (walk.logisticArgument(top, argument, numerics)) {
      d.activation = EpilogueActivation::SIGMOID;
      d.activationNumerics |= rounds | numerics;
      input = argument;
      return;
    }
  }

  if (node->op == ExprOp::MUL) {
    // x * sigmoid(k * x) (gelu, k = 1.702f) or x * sigmoid(x) (silu), either
    // operand order, with storage rounds between the steps.
    for (int side = 0; side < 2; ++side) {
      const int32_t xSide = side == 0 ? node->a : node->b;
      const int32_t sSide = side == 0 ? node->b : node->a;
      uint32_t xRounds = 0, sRounds = 0;
      const int32_t x = walk.through(xSide, xRounds);
      const int32_t logistic = walk.through(sSide, sRounds);
      int32_t argument = -1;
      uint32_t numerics = 0;
      if (!walk.logisticArgument(logistic, argument, numerics)) continue;
      uint32_t argRounds = 0;
      const int32_t arg = walk.through(argument, argRounds);
      if (arg == x) {
        d.activation = EpilogueActivation::SILU;
        d.activationScale = 1.0;
      } else {
        const ExprNode* scaled = walk.at(arg);
        if (scaled == nullptr || scaled->op != ExprOp::MUL) continue;
        double k = 0.0;
        int32_t other = -1;
        bool scaleIsParam = false;
        if (walk.isScalarParam(scaled->a)) { scaleIsParam = true; other = scaled->b; }
        else if (walk.isScalarParam(scaled->b)) { scaleIsParam = true; other = scaled->a; }
        else if (walk.constant(scaled->a, k)) other = scaled->b;
        else if (walk.constant(scaled->b, k)) other = scaled->a;
        uint32_t otherRounds = 0;
        if (other < 0 || walk.through(other, otherRounds) != x) continue;
        if (scaleIsParam) {
          // swish(x, beta): beta is a genuine SCALAR_PARAM tArg, checked structurally above before
          // any folding, so a swish call whose beta happens to equal 1.702 or 1 at this particular
          // call is never mistaken for gelu's or silu's own fixed-constant shapes.
          const int32_t scaleIndex = other == scaled->b ? scaled->a : scaled->b;
          if (!walk.constant(scaleIndex, k)) continue;
          d.activation = EpilogueActivation::SWISH;
          d.activationAlpha = k;
        } else {
          if (k != static_cast<double>(math::kernel::kFastGeluScaleF32)) {
            d.reason = "sigmoid-gelu scale " + std::to_string(k) + " is not the 1.702f this framework's gelu uses";
            return;
          }
          d.activation = EpilogueActivation::GELU_SIGMOID;
          d.activationScale = k;
        }
        argRounds |= otherRounds;
      }
      d.activationNumerics |= rounds | xRounds | sRounds | argRounds | numerics;
      input = x;
      return;
    }

    // PreciseGELU: (x / 2) * (1 + tanh(sp * (x + c * x^3))) with
    // sp = sqrt(2 / pi) and c = 0.044715, native's storage rounds between
    // every step (preciseGeluEquation).
    for (int side = 0; side < 2; ++side) {
      uint32_t r = 0;
      const ExprNode* half = walk.at(walk.through(side == 0 ? node->a : node->b, r));
      const ExprNode* sum = walk.at(walk.through(side == 0 ? node->b : node->a, r));
      if (half == nullptr || sum == nullptr || sum->op != ExprOp::ADD) continue;
      double k = 0.0;
      int32_t x = -1;
      if (half->op == ExprOp::DIV && walk.constant(half->b, k, r) && k == 2.0) {
        x = walk.through(half->a, r);
      } else if (half->op == ExprOp::MUL && walk.constant(half->b, k, r) && k == 0.5) {
        x = walk.through(half->a, r);
      } else if (half->op == ExprOp::MUL && walk.constant(half->a, k, r) && k == 0.5) {
        x = walk.through(half->b, r);
      } else {
        continue;
      }
      double one = 0.0;
      int32_t tanhSide = -1;
      if (walk.constant(sum->a, one, r) && one == 1.0) tanhSide = sum->b;
      else if (walk.constant(sum->b, one, r) && one == 1.0) tanhSide = sum->a;
      const ExprNode* tanhNode = walk.at(walk.through(tanhSide, r));
      if (tanhNode == nullptr || tanhNode->op != ExprOp::TANH) continue;
      const ExprNode* scaled = walk.at(walk.through(tanhNode->a, r));
      if (scaled == nullptr || scaled->op != ExprOp::MUL) continue;
      double sp = 0.0;
      int32_t inner = -1;
      if (walk.constant(scaled->a, sp, r)) inner = scaled->b;
      else if (walk.constant(scaled->b, sp, r)) inner = scaled->a;
      if (inner < 0 || sp != std::sqrt(2.0 / math::kernel::kPi)) continue;
      const ExprNode* poly = walk.at(walk.through(inner, r));
      if (poly == nullptr || poly->op != ExprOp::ADD) continue;
      bool matched = false;
      for (int polySide = 0; polySide < 2 && !matched; ++polySide) {
        if (walk.through(polySide == 0 ? poly->a : poly->b, r) != x) continue;
        const ExprNode* cubic = walk.at(walk.through(polySide == 0 ? poly->b : poly->a, r));
        if (cubic == nullptr || cubic->op != ExprOp::MUL) continue;
        double c = 0.0;
        int32_t cube = -1;
        if (walk.constant(cubic->a, c, r)) cube = cubic->b;
        else if (walk.constant(cubic->b, c, r)) cube = cubic->a;
        if (cube < 0 || c != math::kernel::kTanhGeluCubic) continue;
        const ExprNode* power = walk.at(walk.through(cube, r));
        double three = 0.0;
        if (power == nullptr || power->op != ExprOp::POW || !walk.constant(power->b, three) || three != 3.0 ||
            walk.through(power->a, r) != x)
          continue;
        matched = true;
      }
      if (!matched) continue;
      d.activation = EpilogueActivation::GELU_TANH;
      d.activationNumerics |= rounds | r;
      input = x;
      return;
    }

    // simdOps::Mish: x * sd_tanh(sd_softplus(x)), sd_softplus(x) =
    // max(0, x) + sd_log1p(sd_exp(-|x|)), either multiply/add operand order.
    for (int side = 0; side < 2; ++side) {
      uint32_t xRounds = 0, tRounds = 0;
      const int32_t x = walk.through(side == 0 ? node->a : node->b, xRounds);
      const int32_t tanhIndex = walk.through(side == 0 ? node->b : node->a, tRounds);
      const ExprNode* tanhNode = walk.at(tanhIndex);
      if (tanhNode == nullptr || tanhNode->op != ExprOp::TANH) continue;
      uint32_t spRounds = 0;
      const int32_t spIndex = walk.through(tanhNode->a, spRounds);
      const ExprNode* softplus = walk.at(spIndex);
      if (softplus == nullptr || softplus->op != ExprOp::ADD) continue;
      bool matched = false;
      uint32_t matchedRounds = 0;
      // KernelExpr's mish() nests softplus() itself (the SELECT form the
      // standalone SOFTPLUS branch recognises); a literal MAX/ABS spelling of
      // the same formula is matched below.
      const int32_t softplusX = softplusArgument(walk, spIndex, matchedRounds);
      if (softplusX >= 0 && softplusX == walk.root(x)) matched = true;
      else matchedRounds = 0;
      for (int spSide = 0; spSide < 2 && !matched; ++spSide) {
        uint32_t maxRounds = 0, logRounds = 0;
        const int32_t maxIndex = walk.through(spSide == 0 ? softplus->a : softplus->b, maxRounds);
        const int32_t log1pIndex = walk.through(spSide == 0 ? softplus->b : softplus->a, logRounds);
        const ExprNode* maxNode = walk.at(maxIndex);
        if (maxNode == nullptr || maxNode->op != ExprOp::MAX) continue;
        double zero = 1.0;
        int32_t maxArgument = -1;
        if (walk.constant(maxNode->a, zero) && zero == 0.0) maxArgument = maxNode->b;
        else if (walk.constant(maxNode->b, zero) && zero == 0.0) maxArgument = maxNode->a;
        else continue;
        uint32_t maxArgRounds = 0;
        if (walk.through(maxArgument, maxArgRounds) != x) continue;
        const ExprNode* log1pNode = walk.log1pOf(log1pIndex, logRounds);
        if (log1pNode == nullptr) continue;
        uint32_t expRounds = 0;
        const int32_t expIndex = walk.through(log1pNode->a, expRounds);
        const ExprNode* expNode = walk.at(expIndex);
        if (expNode == nullptr || expNode->op != ExprOp::EXP) continue;
        uint32_t negRounds = 0;
        const int32_t negIndex = walk.through(expNode->a, negRounds);
        const ExprNode* negNode = walk.at(negIndex);
        if (negNode == nullptr || negNode->op != ExprOp::NEG) continue;
        uint32_t absRounds = 0;
        const int32_t absIndex = walk.through(negNode->a, absRounds);
        const ExprNode* absNode = walk.at(absIndex);
        if (absNode == nullptr || absNode->op != ExprOp::ABS) continue;
        uint32_t absArgRounds = 0;
        if (walk.through(absNode->a, absArgRounds) != x) continue;
        matched = true;
        matchedRounds = maxRounds | logRounds | maxArgRounds | expRounds | negRounds | absRounds | absArgRounds;
      }
      if (!matched) continue;
      d.activation = EpilogueActivation::MISH;
      d.activationNumerics |= rounds | xRounds | tRounds | spRounds | matchedRounds;
      input = x;
      return;
    }
  }
}

// ── activation-BACKWARD classification (ADR-0159 Section 5 item G2) ────────
// The gradient body's two tensor streams play FIXED, distinct roles (never
// discovered by search, always proved against this exact hypothesis -- see
// classifyActivationGradientBody's own doc comment): INPUT(0) is x, the
// forward activation's own input; INPUT(1) is gradO, the incoming gradient.
constexpr int kGradientXOrdinal = 0;
constexpr int kGradientGradOrdinal = 1;

// A gradient SELECT's scalar condition over x alone: a single strict compare
// x REL k (RELU's x > 0, LEAKY_RELU's x < 0), or AND of two STRICT compares
// (relu6_bp's 0 < x < 6, simdOps::RELU6's own OPEN-interval shape) forming
// [lo, hi]. The value side of every compare must be x itself, never a
// further function of it -- this is what correctly rejects squared_relu_bp's
// select(x > 0, dLdz * 2 * x, 0) and rectifiedtanh_bp's
// select(x > 0, dLdz * tanhDerivative(x), 0): their TRUE branches are not
// linear in gradO alone (gradientBranch below), but a body that somehow had
// x on both sides of an otherwise-matching select would still need to fail
// somewhere, and it fails here first for any condition that is not a bare
// compare against x. An AND condition is either relu6_bp's OPEN interval or
// hardtanh_bp's CLOSED one, and the clamp_nan value records which (HIGH_BOUND
// open, ELEMENT closed).
//
// The CLOSED interval AND(x >= lo, x <= hi) is that proof for hardtanh_bp's
// own row (KernelSpecOpTable.cpp: select(-1 <= x <= 1, dLdz, 0), the select
// both native helpers compute -- cpu legacy_helper.cpp hardTanhDerivative_,
// cuda legacy/tanh.cu HardTanhGrad -- so an out-of-range or NaN x gives +0
// whatever dLdz holds). closedInterval reports which form matched; the caller
// records it as clamp_nan ELEMENT (closed) or HIGH_BOUND (open), the encoding
// matchClampIndicatorFactor already uses for the MUL-of-indicator form. The
// two compare kinds must pair (GT with LT, GE with LE): a half-open interval
// is neither row's shape.
bool gradientCondition(const EpilogueWalk& walk, int32_t condIndex, bool& isInterval, bool& closedInterval,
                       ExprOp& relOp, double& bound, double& lo, double& hi, uint32_t& rounds) {
  const ExprNode* cond = walk.at(walk.through(condIndex, rounds));
  if (cond == nullptr) return false;
  if (cond->op == ExprOp::AND) {
    const ExprNode* left = walk.at(walk.through(cond->a, rounds));
    const ExprNode* right = walk.at(walk.through(cond->b, rounds));
    if (left == nullptr || right == nullptr) return false;
    const bool open = left->op == ExprOp::CMP_GT && right->op == ExprOp::CMP_LT;
    const bool closed = left->op == ExprOp::CMP_GE && right->op == ExprOp::CMP_LE;
    if (!open && !closed) return false;
    if (!walk.isInput(left->a, kGradientXOrdinal, rounds) || !walk.constant(left->b, lo, rounds)) return false;
    if (!walk.isInput(right->a, kGradientXOrdinal, rounds) || !walk.constant(right->b, hi, rounds)) return false;
    isInterval = true;
    closedInterval = closed;
    return true;
  }
  // CMP_GE/CMP_LE (elu_bp's x >= 0, mirrored here by CMP_LE for symmetry,
  // though no current row roots on it) alongside the original strict
  // CMP_LT/CMP_GT: ELU's/SELU's reformulated bodies (classifyActivationGradient's
  // own fallback below, matchDividedExpGradientBranch) now root directly on
  // this non-interval SELECT with a non-strict compare, instead of nesting
  // it inside an outer MUL's factor the way matchEluDerivative/
  // matchSeluDerivative still handle unchanged. Every existing dispatch
  // below this call keys on `relOp == CMP_GT` or `relOp == CMP_LT`
  // specifically, so widening the set this function accepts cannot change
  // which family a CMP_LT/CMP_GT-rooted row resolves to; it only lets a
  // CMP_GE/CMP_LE-rooted row reach that dispatch instead of being rejected
  // here before ever being tried.
  if (cond->op != ExprOp::CMP_LT && cond->op != ExprOp::CMP_GT && cond->op != ExprOp::CMP_GE &&
      cond->op != ExprOp::CMP_LE)
    return false;
  if (!walk.isInput(cond->a, kGradientXOrdinal, rounds) || !walk.constant(cond->b, bound, rounds)) return false;
  isInterval = false;
  closedInterval = false;
  relOp = cond->op;
  return true;
}

// A gradient SELECT branch: exactly `scale * gradO` (scale 1 read as gradO
// bare) or the constant 0. False for anything else, including a branch that
// also reads x (squared_relu_bp's, rectifiedtanh_bp's own scaled branches),
// which this classifier must never guess at.
bool gradientBranch(const EpilogueWalk& walk, int32_t branch, double& scale, uint32_t& rounds) {
  const int32_t peeled = walk.through(branch, rounds);
  const ExprNode* bn = walk.at(peeled);
  if (bn == nullptr) return false;
  if (bn->op == ExprOp::INPUT && bn->index == kGradientGradOrdinal) {
    scale = 1.0;
    return true;
  }
  double zero = 1.0;
  if (walk.constant(peeled, zero, rounds) && zero == 0.0) {
    scale = 0.0;
    return true;
  }
  if (bn->op == ExprOp::MUL) {
    for (int side = 0; side < 2; ++side) {
      double k = 0.0;
      if (!walk.constant(side == 0 ? bn->a : bn->b, k, rounds)) continue;
      if (!walk.isInput(side == 0 ? bn->b : bn->a, kGradientGradOrdinal, rounds)) continue;
      scale = k;
      return true;
    }
  }
  return false;
}

// TANH's own derivative, tanhDerivativeEquation(x): storageRound(1 -
// storageRound(t*t)), t = sdTanh(x) = storageRound(tanh(x)) (KernelExpr.cpp):
// the shared factor is the STORAGE_ROUND over the TANH node, peeled here as
// classifyActivation's own forward TANH recognizer peels it.
bool matchTanhDerivative(const EpilogueWalk& walk, int32_t factor, EpilogueDescriptor& d, uint32_t baseRounds) {
  const ExprNode* sub = walk.at(factor);
  if (sub == nullptr || sub->op != ExprOp::SUB) return false;
  double one = 0.0;
  uint32_t rounds = 0;
  if (!walk.constant(sub->a, one, rounds) || one != 1.0) return false;
  uint32_t sqRounds = 0;
  const int32_t sq = walk.through(sub->b, sqRounds);
  const ExprNode* mul = walk.at(sq);
  if (mul == nullptr || mul->op != ExprOp::MUL || mul->a != mul->b) return false;
  uint32_t tRounds = 0;
  const ExprNode* tanhNode = walk.at(walk.through(mul->a, tRounds));
  if (tanhNode == nullptr || tanhNode->op != ExprOp::TANH) return false;
  uint32_t xRounds = 0;
  if (!walk.isInput(tanhNode->a, kGradientXOrdinal, xRounds)) return false;
  d.activation = EpilogueActivation::TANH;
  d.activationNumerics |= baseRounds | rounds | sqRounds | tRounds | xRounds;
  return true;
}

// SIGMOID's own derivative, sigmoidDerivativeEquation(x): storageRound(s *
// storageRound(1 - s)), s = storageRound(sigmoid(x)) -- the SAME shared node
// at both occurrences (the equation's own `auto s = ...` reused by value), so
// the two sides must resolve to the literal same peeled index.
bool matchSigmoidDerivative(const EpilogueWalk& walk, int32_t factor, EpilogueDescriptor& d, uint32_t baseRounds) {
  const ExprNode* mul = walk.at(factor);
  if (mul == nullptr || mul->op != ExprOp::MUL) return false;
  for (int side = 0; side < 2; ++side) {
    const int32_t sSide = side == 0 ? mul->a : mul->b;
    const int32_t oneMinusSide = side == 0 ? mul->b : mul->a;
    uint32_t sRounds = 0;
    const int32_t s = walk.through(sSide, sRounds);
    uint32_t subRounds = 0;
    const int32_t sub = walk.through(oneMinusSide, subRounds);
    const ExprNode* subNode = walk.at(sub);
    if (subNode == nullptr || subNode->op != ExprOp::SUB) continue;
    double one = 0.0;
    uint32_t oneRounds = 0;
    if (!walk.constant(subNode->a, one, oneRounds) || one != 1.0) continue;
    uint32_t s2Rounds = 0;
    const int32_t s2 = walk.through(subNode->b, s2Rounds);
    if (s != s2) continue;
    int32_t argument = -1;
    uint32_t numerics = 0;
    if (!walk.logisticArgument(s, argument, numerics)) continue;
    uint32_t argRounds = 0;
    if (!walk.isInput(argument, kGradientXOrdinal, argRounds)) continue;
    d.activation = EpilogueActivation::SIGMOID;
    d.activationNumerics |= baseRounds | sRounds | subRounds | oneRounds | numerics | argRounds;
    return true;
  }
  return false;
}

// ELU's own derivative, eluDerivativeEquation(x, alpha): select(x >= 0, 1,
// alpha * sd_exp(x)), mirroring classifyActivation's own forward ELU branch
// (lines ~436-468 above) for the HALF-overflow cap select and the exp's own
// [-88, 88] clamp.
bool matchEluDerivative(const EpilogueWalk& walk, int32_t factor, EpilogueDescriptor& d, uint32_t baseRounds) {
  const ExprNode* sel = walk.at(factor);
  if (sel == nullptr || sel->op != ExprOp::SELECT) return false;
  const ExprNode* cmp = walk.at(sel->a);
  if (cmp == nullptr || cmp->op != ExprOp::CMP_GE) return false;
  uint32_t xRounds = 0;
  if (!walk.isInput(cmp->a, kGradientXOrdinal, xRounds)) return false;
  double zero = 1.0;
  if (!walk.constant(cmp->b, zero) || zero != 0.0) return false;
  double one = 0.0;
  uint32_t trueRounds = 0;
  if (!walk.constant(sel->b, one, trueRounds) || one != 1.0) return false;
  uint32_t falseRounds = 0;
  const int32_t falseSide = walk.through(sel->c, falseRounds);
  const ExprNode* mul = walk.at(falseSide);
  if (mul == nullptr || mul->op != ExprOp::MUL) return false;
  for (int side = 0; side < 2; ++side) {
    double alpha = 0.0;
    uint32_t alphaRounds = 0;
    const int32_t alphaSide = side == 0 ? mul->a : mul->b;
    const int32_t expSide = side == 0 ? mul->b : mul->a;
    if (!walk.constant(alphaSide, alpha, alphaRounds)) continue;
    uint32_t expRounds = 0;
    int32_t value = walk.through(expSide, expRounds);
    const ExprNode* cap = walk.at(value);
    if (cap != nullptr && cap->op == ExprOp::SELECT) {
      const ExprNode* isInf = walk.at(cap->a);
      double inf = 0.0;
      uint32_t capRounds = 0;
      if (isInf == nullptr || isInf->op != ExprOp::CMP_EQ || !walk.constant(isInf->b, inf) || !std::isinf(inf) ||
          inf < 0.0 || walk.through(cap->c, capRounds) != walk.through(isInf->a, capRounds))
        continue;
      expRounds |= capRounds;
      value = walk.through(cap->c, expRounds);
    }
    const ExprNode* expNode = walk.at(value);
    if (expNode == nullptr || expNode->op != ExprOp::EXP) continue;
    int32_t clampedArg = -1;
    double lo = 0.0, hi = 0.0;
    int32_t argument = expNode->a;
    if (walk.clampOf(expNode->a, clampedArg, lo, hi)) {
      if (lo != -88.0 || hi != 88.0) continue;
      expRounds |= EPILOGUE_CLAMPED_EXP;
      argument = clampedArg;
    }
    uint32_t argRounds = 0;
    if (!walk.isInput(argument, kGradientXOrdinal, argRounds)) continue;
    d.activation = EpilogueActivation::ELU;
    d.activationAlpha = alpha;
    d.activationNumerics |= baseRounds | xRounds | trueRounds | falseRounds | alphaRounds | expRounds | argRounds;
    return true;
  }
  return false;
}

// CLAMP's own derivative as a bare {1, 0} factor (hardtanh_bp's
// hardTanhDerivativeEquation(x) = select(x >= lo AND x <= hi, 1, 0),
// simdOps::HardTanhDerivative's own CLOSED-interval shape) -- the SAME
// indicator shape gradientCondition/gradientBranch recognise directly
// applied to gradO in the SELECT branch above (relu6_bp's OPEN interval),
// here appearing multiplied into gradO at the outer MUL instead, and with
// the OPPOSITE (closed, non-strict) compare kind -- this is what
// distinguishes hardtanh_bp's shape from relu6_bp's through this exact
// clamp_nan value (ELEMENT here, HIGH_BOUND for relu6_bp's shape). A
// scale other than exactly {1, 0} does not match here; hardsigmoid_bp's own
// {0.2, 0}, fixed-bound [-2.5, 2.5] variant of this same indicator shape has
// its own dedicated matchHardSigmoidDerivative below, tagging HARD_SIGMOID
// rather than CLAMP (ADR-0159 Section 5 item G3).
bool matchClampIndicatorFactor(const EpilogueWalk& walk, int32_t factor, EpilogueDescriptor& d, uint32_t baseRounds) {
  const ExprNode* sel = walk.at(factor);
  if (sel == nullptr || sel->op != ExprOp::SELECT) return false;
  uint32_t rounds = 0;
  const ExprNode* cond = walk.at(walk.through(sel->a, rounds));
  if (cond == nullptr || cond->op != ExprOp::AND) return false;
  const ExprNode* left = walk.at(walk.through(cond->a, rounds));
  const ExprNode* right = walk.at(walk.through(cond->b, rounds));
  if (left == nullptr || right == nullptr) return false;
  if (left->op != ExprOp::CMP_GE || right->op != ExprOp::CMP_LE) return false;
  double lo = 0.0, hi = 0.0;
  if (!walk.isInput(left->a, kGradientXOrdinal, rounds) || !walk.constant(left->b, lo, rounds)) return false;
  if (!walk.isInput(right->a, kGradientXOrdinal, rounds) || !walk.constant(right->b, hi, rounds)) return false;
  double trueValue = 0.0, falseValue = 1.0;
  if (!walk.constant(sel->b, trueValue, rounds) || trueValue != 1.0) return false;
  if (!walk.constant(sel->c, falseValue, rounds) || falseValue != 0.0) return false;
  d.activation = EpilogueActivation::CLAMP;
  d.clampNan = EpilogueClampNaN::ELEMENT;
  d.clampLow = lo;
  d.clampHigh = hi;
  d.activationNumerics |= baseRounds | rounds;
  return true;
}

// The logistic sigmoid's own structural shape (DIV(1, ADD(1, EXP(e)))),
// returning the EXP's raw argument `e` with any clamp[-88, 88] already
// peeled (recorded in `numerics`). A strict superset of KernelExpr.h's
// classifyLogisticIdiom / EpilogueWalk::logisticArgument, which both require
// `e` to be exactly NEG(x): fusedGeluSigmoid (fused_gelu_bp's forward
// counterpart) builds its own sigmoid by hand with the scale folded into a
// negative CONST_F before the multiply (MUL(CONST_F(-k), x)) rather than
// calling sigmoid()'s NEG(scaled x), so `e` here is returned RAW for the
// caller to decompose itself (matchScaledNegatedInput below).
bool rawLogisticExponent(const EpilogueWalk& walk, int32_t index, int32_t& exponent, uint32_t& numerics) {
  const ExprNode* div = walk.at(walk.through(index, numerics));
  if (div == nullptr || div->op != ExprOp::DIV) return false;
  double one = 0.0;
  if (!walk.constant(div->a, one) || one != 1.0) return false;
  const ExprNode* add = walk.at(walk.through(div->b, numerics));
  if (add == nullptr || add->op != ExprOp::ADD) return false;
  int32_t expIndex = -1;
  double addOne = 0.0;
  if (walk.constant(add->a, addOne) && addOne == 1.0) expIndex = add->b;
  else if (walk.constant(add->b, addOne) && addOne == 1.0) expIndex = add->a;
  else return false;
  const ExprNode* exp = walk.at(walk.through(expIndex, numerics));
  if (exp == nullptr || exp->op != ExprOp::EXP) return false;
  int32_t clamped = -1;
  double lo = 0.0, hi = 0.0;
  int32_t argument = exp->a;
  if (walk.clampOf(exp->a, clamped, lo, hi)) {
    if (lo != -88.0 || hi != 88.0) return false;
    numerics |= EPILOGUE_CLAMPED_EXP;
    argument = clamped;
  }
  exponent = argument;
  return true;
}

// `exponent` is exactly `-expectedScale * x`: either NEG(scale*x) (sigmoid()'s
// own construction, scale 1 read as a bare NEG(x)) or MUL(CONST_F(-scale), x)
// (fusedGeluSigmoid's hand-rolled one), `expectedScale` read positive
// regardless of which form built it.
bool matchScaledNegatedInput(const EpilogueWalk& walk, int32_t exponent, double expectedScale, uint32_t& rounds) {
  const int32_t peeled = walk.through(exponent, rounds);
  const ExprNode* node = walk.at(peeled);
  if (node == nullptr) return false;
  if (node->op == ExprOp::NEG) {
    const int32_t inner = walk.through(node->a, rounds);
    if (expectedScale == 1.0 && walk.isInput(inner, kGradientXOrdinal, rounds)) return true;
    const ExprNode* mul = walk.at(inner);
    if (mul != nullptr && mul->op == ExprOp::MUL) {
      for (int side = 0; side < 2; ++side) {
        double k = 0.0;
        if (!walk.constant(side == 0 ? mul->a : mul->b, k, rounds)) continue;
        if (!walk.isInput(side == 0 ? mul->b : mul->a, kGradientXOrdinal, rounds)) continue;
        if (k != expectedScale) continue;
        return true;
      }
    }
    return false;
  }
  if (node->op == ExprOp::MUL) {
    for (int side = 0; side < 2; ++side) {
      double k = 0.0;
      if (!walk.constant(side == 0 ? node->a : node->b, k, rounds)) continue;
      if (!walk.isInput(side == 0 ? node->b : node->a, kGradientXOrdinal, rounds)) continue;
      if (k != -expectedScale) continue;
      return true;
    }
  }
  return false;
}

// Flattens an ADD-chain rooted at `index` into its non-ADD leaves (through()
// applied at each step, so STORAGE_ROUND/bound-SELECT boundaries are
// transparent here exactly as everywhere else in this file). Needed by
// every caller that writes "2.0 + exp(a) + exp(b)" as ordinary left-to-right
// '+', which nests as ADD(ADD(2.0, exp(a)), exp(b)) rather than a single
// 3-ary ADD; flattening first keeps the matcher itself independent of that
// nesting shape/order. Moved ahead of matchSigmoidFactor/matchGeluSigmoidDerivative/
// matchSiluDerivative (its original position was below all three) because
// matchExpSumDenominator, used by matchGeluSigmoidDerivative's and
// matchSiluDerivative's own FTZ-safe factor below, needs it declared first.
void flattenAddChain(const EpilogueWalk& walk, int32_t index, std::vector<int32_t>& leaves, uint32_t& rounds) {
  const int32_t peeled = walk.through(index, rounds);
  const ExprNode* node = walk.at(peeled);
  if (node != nullptr && node->op == ExprOp::ADD) {
    flattenAddChain(walk, node->a, leaves, rounds);
    flattenAddChain(walk, node->b, leaves, rounds);
    return;
  }
  leaves.push_back(peeled);
}

// `index` is exactly `expectedScale * x` (either MUL operand order), or --
// when `expectedScale == 1.0` -- the bare x input itself. Unlike
// matchScaledNegatedInput just above, this is never negated: it recognises
// the Y in matchScaledSigmoidDerivativeDivProduct's own Y/(2+e^Y+e^-Y) (SILU's
// k=1, Y=x; GELU_SIGMOID's k=kFastGeluScale, Y=k*x), not a sigmoid exponent.
bool matchScaledInput(const EpilogueWalk& walk, int32_t index, double expectedScale, uint32_t& rounds) {
  const int32_t peeled = walk.through(index, rounds);
  if (expectedScale == 1.0 && walk.isInput(peeled, kGradientXOrdinal, rounds)) return true;
  const ExprNode* node = walk.at(peeled);
  if (node == nullptr || node->op != ExprOp::MUL) return false;
  for (int side = 0; side < 2; ++side) {
    double k = 0.0;
    if (!walk.constant(side == 0 ? node->a : node->b, k, rounds)) continue;
    if (!walk.isInput(side == 0 ? node->b : node->a, kGradientXOrdinal, rounds)) continue;
    if (k != expectedScale) continue;
    return true;
  }
  return false;
}

// Proves `denomIndex` is structurally `2 + exp(Y) + exp(-Y)` (sdExp's own
// [-88, 88] clamp accepted on either exp, as sigmoid_bp's own row builds it)
// for a single shared Y, discovered or checked one of two ways:
//   - `requireBareX = true` (sigmoid_bp's own top-level "gradO / denom" body,
//     matchSigmoidDerivativeDiv below): Y cannot be read off this DIV's
//     numerator (that numerator is gradO, not x), so Y is discovered here as
//     whichever leaf's (clamp-peeled) exp argument is the bare gradient-x
//     INPUT -- `fixedY` is ignored.
//   - `requireBareX = false` (matchScaledSigmoidDerivativeDivProduct below,
//     SILU's/GELU_SIGMOID's reformulated x*k*sig*(1-sig) subterm): the
//     caller already knows Y (its own DIV's numerator, a literal shared
//     Expr handle reused for both exp arguments -- the same "same node at
//     both occurrences" convention matchSigmoidDerivative's own `s`/`s2` and
//     matchTanhDerivative's own `mul->a`/`mul->b` already rely on), so this
//     only needs to check index equality against `fixedY`, never isInput.
// Either exp leaf may supply the positive or negated occurrence of Y, in
// either order (flattenAddChain's own leaf-order independence).
bool matchExpSumDenominator(const EpilogueWalk& walk, int32_t denomIndex, bool requireBareX, int32_t fixedY,
                             int32_t& yOut, uint32_t& rounds) {
  std::vector<int32_t> leaves;
  flattenAddChain(walk, denomIndex, leaves, rounds);
  if (leaves.size() != 3) return false;
  bool haveTwo = false, havePos = false, haveNeg = false;
  int32_t y = requireBareX ? -1 : fixedY;
  uint32_t twoRounds = 0, posRounds = 0, negRounds = 0;
  for (int32_t leaf : leaves) {
    if (!haveTwo) {
      double two = 0.0;
      uint32_t r = 0;
      if (walk.constant(leaf, two, r) && two == 2.0) {
        haveTwo = true;
        twoRounds = r;
        continue;
      }
    }
    const ExprNode* exp = walk.at(leaf);
    if (exp == nullptr || exp->op != ExprOp::EXP) continue;
    int32_t clamped = -1;
    double lo = 0.0, hi = 0.0;
    int32_t argument = exp->a;
    uint32_t expRounds = 0;
    if (walk.clampOf(exp->a, clamped, lo, hi)) {
      if (lo != -88.0 || hi != 88.0) continue;
      expRounds |= EPILOGUE_CLAMPED_EXP;
      argument = clamped;
    }
    if (!havePos) {
      uint32_t r = 0;
      const int32_t peeledArg = walk.through(argument, r);
      const ExprNode* argNode = walk.at(peeledArg);
      const bool matchesPos = requireBareX
                                   ? (argNode != nullptr && argNode->op == ExprOp::INPUT &&
                                      argNode->index == kGradientXOrdinal)
                                   : peeledArg == y;
      if (matchesPos) {
        y = peeledArg;
        havePos = true;
        posRounds = expRounds | r;
        continue;
      }
    }
    if (!haveNeg) {
      const ExprNode* neg = walk.at(argument);
      if (neg != nullptr && neg->op == ExprOp::NEG) {
        uint32_t r = 0;
        const int32_t inner = walk.through(neg->a, r);
        const bool matchesNeg = requireBareX
                                     ? (y != -1 ? inner == y
                                                 : (walk.at(inner) != nullptr &&
                                                    walk.at(inner)->op == ExprOp::INPUT &&
                                                    walk.at(inner)->index == kGradientXOrdinal))
                                     : inner == y;
        if (matchesNeg) {
          if (requireBareX && y == -1) y = inner;
          haveNeg = true;
          negRounds = expRounds | r;
          continue;
        }
      }
    }
  }
  if (!haveTwo || !havePos || !haveNeg) return false;
  yOut = y;
  rounds |= twoRounds | posRounds | negRounds;
  return true;
}

// SILU's/GELU_SIGMOID's own x*k*sig*(1-sig) subterm, rewritten as the single
// bounded division (k*x) / (2 + e^(k*x) + e^-(k*x)) -- the SAME identity
// matchSigmoidDerivativeDiv below already applies to sigmoid_bp's own
// full-body "gradO / (2+e^x+e^-x)" (sigmoidDerivativeEquation == s*(1-s) ==
// 1/(2+e^x+e^-x)), reused here with Y=k*x so the multiply by (k*x) happens
// INSIDE the single division instead of as a separate multiply of a
// materialized s*(1-s) reciprocal that rounds to a float32 subnormal near
// the sdExp clamp boundary and would flush to exactly 0 on a device that
// flushes subnormal arithmetic results, before the x* rescale that would
// otherwise restore it to its true normal magnitude ever runs -- see
// /tmp/ftz-silu-gelu-and-epilogue-unify.md for the full proof.
bool matchScaledSigmoidDerivativeDivProduct(const EpilogueWalk& walk, int32_t index, double expectedScale,
                                             uint32_t& rounds) {
  uint32_t divRounds = 0;
  const int32_t peeled = walk.through(index, divRounds);
  const ExprNode* div = walk.at(peeled);
  if (div == nullptr || div->op != ExprOp::DIV) return false;
  uint32_t numRounds = 0;
  const int32_t y = walk.through(div->a, numRounds);
  uint32_t scaleRounds = 0;
  if (!matchScaledInput(walk, y, expectedScale, scaleRounds)) return false;
  int32_t yOut = -1;
  uint32_t denomRounds = 0;
  if (!matchExpSumDenominator(walk, div->b, /*requireBareX=*/false, y, yOut, denomRounds)) return false;
  rounds |= divRounds | numRounds | scaleRounds | denomRounds;
  return true;
}

// A bare sigmoid(expectedScale * x) factor at `index`: SIGMOID itself (scale
// 1.0) or the logistic half of GELU_SIGMOID's/SILU's own product form.
bool matchSigmoidFactor(const EpilogueWalk& walk, int32_t index, double expectedScale, uint32_t& rounds) {
  int32_t exponent = -1;
  uint32_t numerics = 0;
  if (!rawLogisticExponent(walk, index, exponent, numerics)) return false;
  uint32_t scaleRounds = 0;
  if (!matchScaledNegatedInput(walk, exponent, expectedScale, scaleRounds)) return false;
  rounds |= numerics | scaleRounds;
  return true;
}

// GELU_SIGMOID's own derivative (fused_gelu_bp's fusedGELUBackward_): sig +
// x * k * sig * (1 - sig), sig = fusedGeluSigmoid(x) = 1/(1 + exp(-k*x)),
// k = math::kernel::kFastGeluScaleF32 -- tried over both ADD operand orders
// and both MUL operand orders at every step, since this hand-rolled formula
// (unlike sigmoidDerivativeEquation's shared `auto s`) gives no a-priori
// guarantee which side the Expr builder places sig/the product on.
bool matchGeluSigmoidDerivative(const EpilogueWalk& walk, int32_t factor, EpilogueDescriptor& d,
                                uint32_t baseRounds) {
  const ExprNode* add = walk.at(factor);
  if (add == nullptr || add->op != ExprOp::ADD) return false;
  // fused_gelu_bp's own fusedGeluSigmoid/fusedGELUBackward_ use the raw
  // double literal kFastGeluScale (1.702) directly, never storage-rounded --
  // a DIFFERENT representation from the legacy gelu row's own
  // kFastGeluScaleF32 (classifyActivation's forward GELU_SIGMOID branch,
  // fastGeluEquation's own storage-rounded float literal). Comparing against
  // the wrong one would silently never match (an exact `!=` on two close but
  // not bit-identical doubles), never silently MISmatch -- but using the
  // right one here is still the honest statement of fused_gelu_bp's own
  // constant, not fastGeluEquation's.
  const double scale = math::kernel::kFastGeluScale;
  for (int side = 0; side < 2; ++side) {
    const int32_t sigSide = side == 0 ? add->a : add->b;
    const int32_t prodSide = side == 0 ? add->b : add->a;
    uint32_t sigRounds = 0;
    const int32_t sigIndex = walk.through(sigSide, sigRounds);
    uint32_t sigFactorRounds = 0;
    if (!matchSigmoidFactor(walk, sigIndex, scale, sigFactorRounds)) continue;
    // FTZ-safe reformulation: x*k*sig*(1-sig) as the single bounded division
    // (k*x)/(2+e^(k*x)+e^-(k*x)) (matchScaledSigmoidDerivativeDivProduct's own
    // doc comment) instead of the OLD nested-MUL product matched below --
    // tried first; falls through to the OLD shape unchanged if it declines,
    // so a row still emitting the OLD shape keeps matching exactly as before.
    uint32_t divProdRounds = 0;
    if (matchScaledSigmoidDerivativeDivProduct(walk, prodSide, scale, divProdRounds)) {
      d.activation = EpilogueActivation::GELU_SIGMOID;
      d.activationScale = scale;
      d.activationNumerics |= baseRounds | sigRounds | sigFactorRounds | divProdRounds;
      return true;
    }
    uint32_t prodRounds = 0;
    const int32_t prod = walk.through(prodSide, prodRounds);
    const ExprNode* outerMul = walk.at(prod);
    if (outerMul == nullptr || outerMul->op != ExprOp::MUL) continue;
    bool matched = false;
    uint32_t matchedRounds = 0;
    for (int outerSide = 0; outerSide < 2 && !matched; ++outerSide) {
      uint32_t lRounds = 0, rRounds = 0;
      const int32_t lIndex = walk.through(outerSide == 0 ? outerMul->a : outerMul->b, lRounds);
      const int32_t rIndex = walk.through(outerSide == 0 ? outerMul->b : outerMul->a, rRounds);
      const ExprNode* subNode = walk.at(rIndex);
      if (subNode == nullptr || subNode->op != ExprOp::SUB) continue;
      double one = 0.0;
      uint32_t oneRounds = 0;
      if (!walk.constant(subNode->a, one, oneRounds) || one != 1.0) continue;
      uint32_t sigInSubRounds = 0;
      const int32_t sigInSub = walk.through(subNode->b, sigInSubRounds);
      if (sigInSub != sigIndex) continue;
      const ExprNode* innerMul = walk.at(lIndex);
      if (innerMul == nullptr || innerMul->op != ExprOp::MUL) continue;
      for (int innerSide = 0; innerSide < 2 && !matched; ++innerSide) {
        uint32_t sigInnerRounds = 0;
        const int32_t sigInner = walk.through(innerSide == 0 ? innerMul->a : innerMul->b, sigInnerRounds);
        if (sigInner != sigIndex) continue;
        uint32_t xkRounds = 0;
        const int32_t xkIndex = walk.through(innerSide == 0 ? innerMul->b : innerMul->a, xkRounds);
        const ExprNode* xkMul = walk.at(xkIndex);
        if (xkMul == nullptr || xkMul->op != ExprOp::MUL) continue;
        for (int xkSide = 0; xkSide < 2 && !matched; ++xkSide) {
          double k = 0.0;
          uint32_t kRounds = 0;
          if (!walk.constant(xkSide == 0 ? xkMul->a : xkMul->b, k, kRounds)) continue;
          if (k != scale) continue;
          uint32_t xRounds = 0;
          if (!walk.isInput(xkSide == 0 ? xkMul->b : xkMul->a, kGradientXOrdinal, xRounds)) continue;
          matched = true;
          matchedRounds =
              lRounds | rRounds | oneRounds | sigInSubRounds | sigInnerRounds | xkRounds | kRounds | xRounds;
        }
      }
    }
    if (!matched) continue;
    d.activation = EpilogueActivation::GELU_SIGMOID;
    d.activationScale = scale;
    d.activationNumerics |= baseRounds | sigRounds | sigFactorRounds | prodRounds | matchedRounds;
    return true;
  }
  return false;
}

// SILU's own derivative (silu_bp's NDArray chain): s + x * (s * (1 - s)),
// s = sigmoid(x) (scale 1, the plain NEG(x) construction) -- the EpilogueWalk
// constructor already strips silu_bp's own noContraction boundary on the
// x*sigmoidDerivative subterm (every node's policy is cleared up front), so
// this match needs no special handling for it. The FTZ-safe reformulation
// (x/(2+e^x+e^-x) in place of x*(s*(1-s)), tried first below) has no
// noContraction boundary to strip in the first place: there is no longer a
// MUL feeding the outer ADD for a contraction pass to fuse into an FMA, so
// native's own separate-multiply-then-add rounding is preserved either way.
bool matchSiluDerivative(const EpilogueWalk& walk, int32_t factor, EpilogueDescriptor& d, uint32_t baseRounds) {
  const ExprNode* add = walk.at(factor);
  if (add == nullptr || add->op != ExprOp::ADD) return false;
  for (int side = 0; side < 2; ++side) {
    const int32_t sigSide = side == 0 ? add->a : add->b;
    const int32_t prodSide = side == 0 ? add->b : add->a;
    uint32_t sigRounds = 0;
    const int32_t sigIndex = walk.through(sigSide, sigRounds);
    uint32_t sigFactorRounds = 0;
    if (!matchSigmoidFactor(walk, sigIndex, 1.0, sigFactorRounds)) continue;
    // FTZ-safe reformulation: x*(s*(1-s)) as the single bounded division
    // x/(2+e^x+e^-x) (matchScaledSigmoidDerivativeDivProduct's own doc
    // comment, scale=1 so Y=x) -- tried first; falls through to the OLD
    // nested-MUL shape unchanged if it declines.
    uint32_t divProdRounds = 0;
    if (matchScaledSigmoidDerivativeDivProduct(walk, prodSide, 1.0, divProdRounds)) {
      d.activation = EpilogueActivation::SILU;
      d.activationScale = 1.0;
      d.activationNumerics |= baseRounds | sigRounds | sigFactorRounds | divProdRounds;
      return true;
    }
    uint32_t prodRounds = 0;
    const int32_t prod = walk.through(prodSide, prodRounds);
    const ExprNode* xMul = walk.at(prod);
    if (xMul == nullptr || xMul->op != ExprOp::MUL) continue;
    bool matched = false;
    uint32_t matchedRounds = 0;
    for (int xSide = 0; xSide < 2 && !matched; ++xSide) {
      uint32_t xRounds = 0;
      if (!walk.isInput(xSide == 0 ? xMul->a : xMul->b, kGradientXOrdinal, xRounds)) continue;
      uint32_t derivRounds = 0;
      const int32_t derivIndex = walk.through(xSide == 0 ? xMul->b : xMul->a, derivRounds);
      const ExprNode* derivMul = walk.at(derivIndex);
      if (derivMul == nullptr || derivMul->op != ExprOp::MUL) continue;
      for (int dSide = 0; dSide < 2 && !matched; ++dSide) {
        uint32_t sigInDerivRounds = 0;
        const int32_t sigInDeriv = walk.through(dSide == 0 ? derivMul->a : derivMul->b, sigInDerivRounds);
        if (sigInDeriv != sigIndex) continue;
        uint32_t subRounds = 0;
        const int32_t subIndex = walk.through(dSide == 0 ? derivMul->b : derivMul->a, subRounds);
        const ExprNode* subNode = walk.at(subIndex);
        if (subNode == nullptr || subNode->op != ExprOp::SUB) continue;
        double one = 0.0;
        uint32_t oneRounds = 0;
        if (!walk.constant(subNode->a, one, oneRounds) || one != 1.0) continue;
        uint32_t sigInSubRounds = 0;
        const int32_t sigInSub = walk.through(subNode->b, sigInSubRounds);
        if (sigInSub != sigIndex) continue;
        matched = true;
        matchedRounds = xRounds | derivRounds | sigInDerivRounds | subRounds | oneRounds | sigInSubRounds;
      }
    }
    if (!matched) continue;
    d.activation = EpilogueActivation::SILU;
    d.activationScale = 1.0;
    d.activationNumerics |= baseRounds | sigRounds | sigFactorRounds | prodRounds | matchedRounds;
    return true;
  }
  return false;
}

// SELU's own derivative, seluDerivativeEquation(x): select(x > 0, lambda,
// storageRound(storageRound(alpha * lambda) * expEquation(x))) --
// SELU_LAMBDA/SELU_ALPHA the same constants as classifyActivation's own
// forward SELU branch (KernelSpecBuiltinRegistration.h's seluEquation,
// mirrored structurally here), and expEquation(x) the SAME HALF-overflow
// cap-select over sdExp(x) = exp(clamp(x, -88, 88)) that matchEluDerivative
// above already peels, reused verbatim.
bool matchSeluDerivative(const EpilogueWalk& walk, int32_t factor, EpilogueDescriptor& d, uint32_t baseRounds) {
  const ExprNode* sel = walk.at(factor);
  if (sel == nullptr || sel->op != ExprOp::SELECT) return false;
  const ExprNode* cmp = walk.at(sel->a);
  if (cmp == nullptr || cmp->op != ExprOp::CMP_GT) return false;
  uint32_t xRounds = 0;
  if (!walk.isInput(cmp->a, kGradientXOrdinal, xRounds)) return false;
  double zero = 1.0;
  if (!walk.constant(cmp->b, zero) || zero != 0.0) return false;
  double lambda = 0.0;
  uint32_t trueRounds = 0;
  if (!walk.constant(sel->b, lambda, trueRounds)) return false;
  uint32_t falseRounds = 0;
  const int32_t falseIndex = walk.through(sel->c, falseRounds);
  const ExprNode* outerMul = walk.at(falseIndex);
  if (outerMul == nullptr || outerMul->op != ExprOp::MUL) return false;
  for (int side = 0; side < 2; ++side) {
    uint32_t alRounds = 0;
    const int32_t alIndex = walk.through(side == 0 ? outerMul->a : outerMul->b, alRounds);
    const ExprNode* alMul = walk.at(alIndex);
    if (alMul == nullptr || alMul->op != ExprOp::MUL) continue;
    double alphaA = 0.0, alphaB = 0.0;
    uint32_t rA = 0, rB = 0;
    if (!walk.constant(alMul->a, alphaA, rA) || !walk.constant(alMul->b, alphaB, rB)) continue;
    double alpha = 0.0;
    if (alphaA == lambda) {
      alpha = alphaB;
    } else if (alphaB == lambda) {
      alpha = alphaA;
    } else {
      continue;
    }
    uint32_t expRounds = 0;
    int32_t value = walk.through(side == 0 ? outerMul->b : outerMul->a, expRounds);
    const ExprNode* cap = walk.at(value);
    if (cap != nullptr && cap->op == ExprOp::SELECT) {
      const ExprNode* isInf = walk.at(cap->a);
      double inf = 0.0;
      uint32_t capRounds = 0;
      if (isInf == nullptr || isInf->op != ExprOp::CMP_EQ || !walk.constant(isInf->b, inf) || !std::isinf(inf) ||
          inf < 0.0 || walk.through(cap->c, capRounds) != walk.through(isInf->a, capRounds))
        continue;
      expRounds |= capRounds;
      value = walk.through(cap->c, expRounds);
    }
    const ExprNode* expNode = walk.at(value);
    if (expNode == nullptr || expNode->op != ExprOp::EXP) continue;
    int32_t clampedArg = -1;
    double lo = 0.0, hi = 0.0;
    int32_t argument = expNode->a;
    if (walk.clampOf(expNode->a, clampedArg, lo, hi)) {
      if (lo != -88.0 || hi != 88.0) continue;
      expRounds |= EPILOGUE_CLAMPED_EXP;
      argument = clampedArg;
    }
    uint32_t argRounds = 0;
    if (!walk.isInput(argument, kGradientXOrdinal, argRounds)) continue;
    d.activation = EpilogueActivation::SELU;
    d.activationScale = lambda;
    d.activationAlpha = alpha;
    d.activationNumerics |=
        baseRounds | xRounds | trueRounds | falseRounds | alRounds | rA | rB | expRounds | argRounds;
    return true;
  }
  return false;
}

// SOFTPLUS's own derivative, softplus_bp's body (g.input(1) *
// storageRound(sigmoid(g.input(0)))): d/dx[softplus(x)] = sigmoid(x)
// EXACTLY -- a genuinely different fact from SIGMOID's own derivative
// (matchSigmoidDerivative's s*(1-s) MUL shape just above), so the two can
// never collide structurally: this factor is a bare DIV-rooted logistic
// node, never wrapped in the s*(1-s) product.
bool matchSoftplusDerivative(const EpilogueWalk& walk, int32_t factor, EpilogueDescriptor& d, uint32_t baseRounds) {
  int32_t argument = -1;
  uint32_t numerics = 0;
  if (!walk.logisticArgument(factor, argument, numerics)) return false;
  uint32_t argRounds = 0;
  if (!walk.isInput(argument, kGradientXOrdinal, argRounds)) return false;
  d.activation = EpilogueActivation::SOFTPLUS;
  d.activationNumerics |= baseRounds | numerics | argRounds;
  return true;
}

// HARD_SIGMOID's own derivative, hardSigmoidDerivativeEquation(x): select(x
// >= -2.5 AND x <= 2.5, storageRound(0.2f), 0) -- the SAME closed-interval
// indicator shape matchClampIndicatorFactor recognises for hardtanh_bp just
// above, but with scale {0.2, 0} instead of {1, 0} and FIXED bounds (the
// exact crossing points of 0.2x + 0.5 against [0, 1], not a free parameter
// of the activation), so this cannot be folded into matchClampIndicatorFactor
// without that function silently accepting an arbitrary scale.
bool matchHardSigmoidDerivative(const EpilogueWalk& walk, int32_t factor, EpilogueDescriptor& d,
                                uint32_t baseRounds) {
  const ExprNode* sel = walk.at(factor);
  if (sel == nullptr || sel->op != ExprOp::SELECT) return false;
  uint32_t rounds = 0;
  const ExprNode* cond = walk.at(walk.through(sel->a, rounds));
  if (cond == nullptr || cond->op != ExprOp::AND) return false;
  const ExprNode* left = walk.at(walk.through(cond->a, rounds));
  const ExprNode* right = walk.at(walk.through(cond->b, rounds));
  if (left == nullptr || right == nullptr) return false;
  if (left->op != ExprOp::CMP_GE || right->op != ExprOp::CMP_LE) return false;
  double lo = 0.0, hi = 0.0;
  if (!walk.isInput(left->a, kGradientXOrdinal, rounds) || !walk.constant(left->b, lo, rounds)) return false;
  if (!walk.isInput(right->a, kGradientXOrdinal, rounds) || !walk.constant(right->b, hi, rounds)) return false;
  if (lo != -2.5 || hi != 2.5) return false;
  double trueScale = 0.0, falseScale = 1.0;
  if (!walk.constant(sel->b, trueScale, rounds) || trueScale != static_cast<double>(0.2f)) return false;
  if (!walk.constant(sel->c, falseScale, rounds) || falseScale != 0.0) return false;
  d.activation = EpilogueActivation::HARD_SIGMOID;
  d.activationNumerics |= baseRounds | rounds;
  return true;
}

// SOFTSIGN's own derivative, softSignDerivativeEquation(x): y = storageRound(1
// + |x|); storageRound(1 / storageRound(y * y)) -- |x| a literal ExprOp::ABS
// node (unlike softplus's own hand-rolled SELECT form in matchSoftplusDerivative
// above, which has no literal ABS at all).
bool matchSoftsignDerivative(const EpilogueWalk& walk, int32_t factor, EpilogueDescriptor& d, uint32_t baseRounds) {
  const ExprNode* div = walk.at(factor);
  if (div == nullptr || div->op != ExprOp::DIV) return false;
  double one = 0.0;
  uint32_t rounds = 0;
  if (!walk.constant(div->a, one, rounds) || one != 1.0) return false;
  uint32_t sqRounds = 0;
  const int32_t sq = walk.through(div->b, sqRounds);
  const ExprNode* mul = walk.at(sq);
  if (mul == nullptr || mul->op != ExprOp::MUL) return false;
  uint32_t yRoundsA = 0, yRoundsB = 0;
  const int32_t yIndexA = walk.through(mul->a, yRoundsA);
  const int32_t yIndexB = walk.through(mul->b, yRoundsB);
  if (yIndexA != yIndexB) return false;
  const ExprNode* addNode = walk.at(yIndexA);
  if (addNode == nullptr || addNode->op != ExprOp::ADD) return false;
  for (int side = 0; side < 2; ++side) {
    double oneB = 0.0;
    uint32_t oneRounds = 0;
    if (!walk.constant(side == 0 ? addNode->a : addNode->b, oneB, oneRounds) || oneB != 1.0) continue;
    uint32_t absRounds = 0;
    const int32_t absIndex = walk.through(side == 0 ? addNode->b : addNode->a, absRounds);
    const ExprNode* absNode = walk.at(absIndex);
    if (absNode == nullptr || absNode->op != ExprOp::ABS) continue;
    if (!walk.isInput(absNode->a, kGradientXOrdinal, absRounds)) continue;
    d.activation = EpilogueActivation::SOFTSIGN;
    d.activationNumerics |= baseRounds | rounds | sqRounds | yRoundsA | yRoundsB | oneRounds | absRounds;
    return true;
  }
  return false;
}

// SIGMOID's own derivative, rewritten as the single bounded division gradO /
// (2 + exp(x) + exp(-x)) instead of gradO * (s * (1 - s))
// (matchSigmoidDerivative above): the identity s*(1-s) == 1/(2+e^x+e^-x)
// follows from (1+e^-x)(1+e^x) = 2+e^x+e^-x. sdExp's own [-88, 88] clamp
// keeps each exp term inside (0, ~1.65e38], and for any single x at most one
// of exp(x)/exp(-x) can be near that bound (they are reciprocals), so the
// sum is always inside [4, ~1.65e38] -- never zero, subnormal, or overflowing
// to infinity. Dividing gradO by that bounded sum reproduces native's
// inf-gradient propagation exactly (IEEE's inf / finite-nonzero == inf,
// computed as one atomic result, never by rounding a standalone "1/denom"
// reciprocal first), where the original gradO * (s * (1-s)) form can hit a
// s*(1-s) that rounds to a subnormal a flushing device zeroes before the
// multiply by an infinite upstream gradient ever sees it. The structural
// proof of the denominator's own shape is shared verbatim with
// matchScaledSigmoidDerivativeDivProduct's Y=k*x case via
// matchExpSumDenominator (requireBareX=true here: sigmoid_bp's DIV numerator
// is gradO, not x, so Y must be discovered from the denominator itself,
// unlike the Y=k*x case which already knows Y from its own numerator).
bool matchSigmoidDerivativeDiv(const EpilogueWalk& walk, int32_t denomIndex, EpilogueDescriptor& d,
                                uint32_t baseRounds) {
  int32_t y = -1;
  uint32_t rounds = 0;
  if (!matchExpSumDenominator(walk, denomIndex, /*requireBareX=*/true, -1, y, rounds)) return false;
  d.activation = EpilogueActivation::SIGMOID;
  d.activationNumerics |= baseRounds | rounds;
  return true;
}

// ELU's/SELU's own exp branch, rewritten as (gradO / exp(-x)) * constFactor
// (the rows' bodies: the quotient first, so a finite gradient never overflows
// in the product) or (gradO * constFactor) / exp(-x), instead of
// gradO * (constFactor * exp(x)) -- `divBranch` is one
// SELECT arm (the caller has already failed to match it as a plain
// scale*gradO branch via gradientBranch). `exp`'s argument here is -x, which
// is >= 0 throughout this branch's own domain (ELU: x < 0; SELU: x <= 0), so
// the divisor is always inside the normal, non-subnormal, non-overflowing
// [1, ~1.65e38] range (sdExp's own [-88, 88] clamp caps it there) -- unlike
// the ORIGINAL constFactor*exp(x) factor this replaces, whose own argument
// x <= 0 can legitimately round to a subnormal, which a device that flushes
// subnormal arithmetic results zeroes before the multiply by an infinite
// upstream gradient ever sees it. The divisor is sdExp(-x) itself, the
// accumulator's exp over the [-88, 88] clamp: elu_bp/selu_bp's row bodies
// and helpers::activation_gradient::elu / selu never round it to storage on
// its own, so there is no HALF-overflow cap to peel here (matchEluDerivative
// and matchSeluDerivative peel one because the forward derivative rows build
// their exp through expEquation).
bool matchDividedExpGradientBranch(const EpilogueWalk& walk, int32_t divBranch, double& constFactor,
                                    uint32_t& rounds) {
  uint32_t divRounds = 0;
  const int32_t peeled = walk.through(divBranch, divRounds);
  const ExprNode* div = walk.at(peeled);
  // (gradO / exp(-x)) * constFactor, the factor on either side: the quotient is this same shape at unit scale.
  if (div != nullptr && div->op == ExprOp::MUL) {
    for (int side = 0; side < 2; ++side) {
      double k = 0.0;
      uint32_t factorRounds = 0;
      if (!walk.constant(side == 0 ? div->a : div->b, k, factorRounds)) continue;
      double unit = 0.0;
      uint32_t quotientRounds = 0;
      if (!matchDividedExpGradientBranch(walk, side == 0 ? div->b : div->a, unit, quotientRounds) || unit != 1.0)
        continue;
      constFactor = k;
      rounds |= divRounds | factorRounds | quotientRounds;
      return true;
    }
    return false;
  }
  if (div == nullptr || div->op != ExprOp::DIV) return false;
  uint32_t numRounds = 0;
  const int32_t numIndex = walk.through(div->a, numRounds);
  const ExprNode* numNode = walk.at(numIndex);
  double scale = 0.0;
  bool haveScale = false;
  if (numNode != nullptr && numNode->op == ExprOp::INPUT && numNode->index == kGradientGradOrdinal) {
    scale = 1.0;
    haveScale = true;
  } else if (numNode != nullptr && numNode->op == ExprOp::MUL) {
    for (int side = 0; side < 2 && !haveScale; ++side) {
      double k = 0.0;
      uint32_t r = 0;
      if (walk.constant(side == 0 ? numNode->a : numNode->b, k, r) &&
          walk.isInput(side == 0 ? numNode->b : numNode->a, kGradientGradOrdinal, r)) {
        scale = k;
        haveScale = true;
        numRounds |= r;
      }
    }
  }
  if (!haveScale) return false;
  uint32_t denomRounds = 0;
  const ExprNode* expNode = walk.at(walk.through(div->b, denomRounds));
  if (expNode == nullptr || expNode->op != ExprOp::EXP) return false;
  int32_t clampedArg = -1;
  double lo = 0.0, hi = 0.0;
  int32_t argument = expNode->a;
  if (walk.clampOf(expNode->a, clampedArg, lo, hi)) {
    if (lo != -88.0 || hi != 88.0) return false;
    denomRounds |= EPILOGUE_CLAMPED_EXP;
    argument = clampedArg;
  }
  const ExprNode* neg = walk.at(argument);
  if (neg == nullptr || neg->op != ExprOp::NEG) return false;
  uint32_t argRounds = 0;
  if (!walk.isInput(neg->a, kGradientXOrdinal, argRounds)) return false;
  constFactor = scale;
  rounds |= divRounds | numRounds | denomRounds | argRounds;
  return true;
}

// The one canonical factor consumed by classifyActivationGradient's MUL-root
// and DIV-root cases alike, in the one fixed order: `factor` is already
// normalized to the "non-gradO multiplicand" shape by the caller (the MUL
// case's literal other operand, or the DIV case's synthesized
// reciprocalOf(denom) -- EpilogueWalk::reciprocalOf's own doc comment), so
// every matcher here is written once and stays entirely unaware of which
// algebraic root (MUL, or DIV canonicalized into a MUL-shaped reciprocal)
// produced it.
bool matchActivationGradientFactor(const EpilogueWalk& walk, int32_t factor, EpilogueDescriptor& d, uint32_t base) {
  if (matchTanhDerivative(walk, factor, d, base)) return true;
  if (matchSigmoidDerivative(walk, factor, d, base)) return true;
  if (matchEluDerivative(walk, factor, d, base)) return true;
  if (matchClampIndicatorFactor(walk, factor, d, base)) return true;
  if (matchGeluSigmoidDerivative(walk, factor, d, base)) return true;
  if (matchSiluDerivative(walk, factor, d, base)) return true;
  if (matchSeluDerivative(walk, factor, d, base)) return true;
  if (matchSoftplusDerivative(walk, factor, d, base)) return true;
  if (matchHardSigmoidDerivative(walk, factor, d, base)) return true;
  if (matchSoftsignDerivative(walk, factor, d, base)) return true;
  return false;
}

// Peels a per-element two-stream gradient body "gradI = gradO (op) f'(x)"
// into `d`, mirroring classifyActivation's structural style but keyed on
// BOTH streams (kGradientXOrdinal / kGradientGradOrdinal) instead of one.
// Declines (d.reason set, d.activation left NONE) for every shape none of
// the matchers above recognise.
void classifyActivationGradient(const EpilogueWalk& walk, int32_t rootIndex, EpilogueDescriptor& d) {
  uint32_t rounds = 0;
  const int32_t top = walk.through(rootIndex, rounds);
  const ExprNode* node = walk.at(top);
  if (node == nullptr) {
    d.reason = "the activation-gradient body has no root";
    return;
  }

  if (node->op == ExprOp::SELECT) {
    bool isInterval = false;
    bool closedInterval = false;
    ExprOp relOp = ExprOp::CMP_GT;
    double bound = 0.0, lo = 0.0, hi = 0.0;
    uint32_t condRounds = 0;
    if (!gradientCondition(walk, node->a, isInterval, closedInterval, relOp, bound, lo, hi, condRounds)) {
      d.reason = "the activation-gradient SELECT's condition is not a pure threshold test on x";
      return;
    }
    double trueScale = 0.0, falseScale = 0.0;
    uint32_t trueRounds = 0, falseRounds = 0;
    const bool trueOk = gradientBranch(walk, node->b, trueScale, trueRounds);
    const bool falseOk = gradientBranch(walk, node->c, falseScale, falseRounds);
    if (!trueOk || !falseOk) {
      // elu_bp's/selu_bp's own reformulated exp branch: exactly one side is
      // a plain scale*gradO (gradientBranch's own shape, just matched above)
      // and the other fuses gradO into a bounded division instead of
      // multiplying by a factor that can underflow to subnormal on a device
      // that flushes subnormal arithmetic results (matchDividedExpGradientBranch's
      // own doc comment). Never an AND-interval; both ELU's x >= 0 and SELU's
      // x > 0 compare against the literal 0.
      if (!isInterval && bound == 0.0) {
        double scaleSide = 0.0, factorSide = 0.0;
        uint32_t scaleRounds = 0, factorRounds = 0;
        bool matched = false;
        if (trueOk && !falseOk && matchDividedExpGradientBranch(walk, node->c, factorSide, factorRounds)) {
          scaleSide = trueScale;
          scaleRounds = trueRounds;
          matched = true;
        } else if (falseOk && !trueOk && matchDividedExpGradientBranch(walk, node->b, factorSide, factorRounds)) {
          scaleSide = falseScale;
          scaleRounds = falseRounds;
          matched = true;
        }
        if (matched) {
          if (relOp == ExprOp::CMP_GE && scaleSide == 1.0) {
            d.activation = EpilogueActivation::ELU;
            d.activationAlpha = factorSide;
            d.activationNumerics |= rounds | condRounds | scaleRounds | factorRounds;
            return;
          }
          if (relOp == ExprOp::CMP_GT && scaleSide != 0.0) {
            d.activation = EpilogueActivation::SELU;
            d.activationScale = scaleSide;
            d.activationAlpha = factorSide / scaleSide;
            d.activationNumerics |= rounds | condRounds | scaleRounds | factorRounds;
            return;
          }
        }
      }
      d.reason = "the activation-gradient SELECT's branches are not gradO itself, a constant times gradO, or 0";
      return;
    }
    if (isInterval) {
      if (trueScale == 1.0 && falseScale == 0.0) {
        // relu6_bp's OPEN-interval shape or hardtanh_bp's CLOSED one
        // (gradientCondition's own doc comment): relu6_bp-vs-hardtanh_bp is
        // told apart by exactly this clamp_nan value, so it must be reported
        // HIGH_BOUND (open) or ELEMENT (closed) here, never left
        // UNSPECIFIED/defaulted -- the SAME role clamp_nan plays for the
        // FORWARD CLAMP family (walk.clampForm's own nested-pick branch vs
        // guard-chain branch, lines ~309-352 above).
        d.activation = EpilogueActivation::CLAMP;
        d.clampLow = lo;
        d.clampHigh = hi;
        d.clampNan = closedInterval ? EpilogueClampNaN::ELEMENT : EpilogueClampNaN::HIGH_BOUND;
        d.activationNumerics |= rounds | condRounds | trueRounds | falseRounds;
        return;
      }
      d.reason = "the activation-gradient CLAMP indicator's branch scale is not {1, 0}";
      return;
    }
    if (relOp == ExprOp::CMP_GT && bound == 0.0 && trueScale == 1.0 && falseScale == 0.0) {
      d.activation = EpilogueActivation::RELU;
      d.activationNumerics |= rounds | condRounds | trueRounds | falseRounds;
      return;
    }
    // ADR-0159 Section 5 item G3: thresholdedrelu_bp's own SELECT
    // (select(x > theta, gradO, 0)) is the SAME shape as relu_bp's immediately
    // above, with theta a genuine variable threshold (g.scalarParam(0),
    // default 0) instead of a fixed 0 -- checked only once the RELU case
    // above has already failed to match, so `bound` here is guaranteed
    // nonzero (a zero threshold is RELU itself and already returned above).
    if (relOp == ExprOp::CMP_GT && trueScale == 1.0 && falseScale == 0.0) {
      d.activation = EpilogueActivation::THRESHOLDED_RELU;
      d.activationAlpha = bound;
      d.activationNumerics |= rounds | condRounds | trueRounds | falseRounds;
      return;
    }
    if (relOp == ExprOp::CMP_LT && bound == 0.0 && falseScale == 1.0) {
      d.activation = EpilogueActivation::LEAKY_RELU;
      d.activationAlpha = trueScale;
      d.activationNumerics |= rounds | condRounds | trueRounds | falseRounds;
      return;
    }
    d.reason =
        "the activation-gradient SELECT does not match a recognised "
        "RELU/THRESHOLDED_RELU/LEAKY_RELU/CLAMP indicator";
    return;
  }

  if (node->op == ExprOp::MUL) {
    for (int side = 0; side < 2; ++side) {
      const int32_t gradSide = side == 0 ? node->a : node->b;
      const int32_t factorSide = side == 0 ? node->b : node->a;
      uint32_t gradRounds = 0;
      if (!walk.isInput(gradSide, kGradientGradOrdinal, gradRounds)) continue;
      uint32_t factorRounds = 0;
      const int32_t factor = walk.through(factorSide, factorRounds);
      const uint32_t base = rounds | gradRounds | factorRounds;
      if (matchActivationGradientFactor(walk, factor, d, base)) return;
    }
    d.reason = "the activation-gradient MUL body's non-gradO factor is not a recognised activation derivative";
    return;
  }

  if (node->op == ExprOp::DIV) {
    // A row reformulated as "gradO / boundedDenominator(x)" instead of
    // "gradO * f'(x)" -- the form that avoids ever materializing a
    // standalone reciprocal/factor value that could underflow to a
    // subnormal a flushing device then zeroes before the multiply by an
    // infinite upstream gradient ever sees it (softplus_bp's own fix; see
    // EpilogueWalk::reciprocalOf's doc comment). `factor` canonicalizes the
    // denominator into the SAME MUL-rooted shape matchActivationGradientFactor's
    // matchers already expect (1/denom), so every one of them stays usable
    // unchanged; matchSigmoidDerivativeDiv recognises the one shape
    // (sigmoid_bp's own "2 + exp(x) + exp(-x)") that has no MUL-rooted
    // equivalent any existing matcher states, so it is tried directly
    // against the real denominator instead of the synthesized reciprocal.
    uint32_t gradRounds = 0;
    if (walk.isInput(node->a, kGradientGradOrdinal, gradRounds)) {
      uint32_t denomRounds = 0;
      const int32_t denom = walk.through(node->b, denomRounds);
      const int32_t factor = walk.reciprocalOf(denom);
      const uint32_t base = rounds | gradRounds | denomRounds;
      if (matchActivationGradientFactor(walk, factor, d, base)) return;
      if (matchSigmoidDerivativeDiv(walk, denom, d, base)) return;
      d.reason =
          "the activation-gradient DIV body's denominator is not a recognised activation derivative's bounded "
          "reciprocal";
      return;
    }
    d.reason = "the activation-gradient DIV body's numerator is not gradO";
    return;
  }

  d.reason = "the activation-gradient body's root is neither a recognised indicator SELECT nor gradO * f'(x)";
}

}  // namespace

EpilogueDescriptor EpilogueDescriptor::withLinear(double gemmAlpha, double gemmBeta) const {
  EpilogueDescriptor result = *this;
  result.alpha = gemmAlpha;
  // DSP pre-zeroes a matmul output whose beta is nonzero (ADR-0131), so the
  // beta term is beta * +0, folded exactly as MatmulContract folds it.
  if (gemmBeta != 0.0) {
    result.hasBetaTerm = true;
    result.betaTerm = gemmBeta * 0.0;
  }
  return result;
}

EpilogueFamily epilogueFamily(const EpilogueDescriptor& d) {
  if (!d.recognised()) return EpilogueFamily::NONE;
  switch (d.activation) {
    case EpilogueActivation::NONE:
      if (d.bias) return EpilogueFamily::BIAS;
      if (d.residual != EpilogueResidual::NONE) return EpilogueFamily::RESIDUAL;
      return d.linearIdentity() ? EpilogueFamily::NONE : EpilogueFamily::LINEAR;
    case EpilogueActivation::RELU: return d.bias ? EpilogueFamily::BIAS_RELU : EpilogueFamily::RELU;
    case EpilogueActivation::GELU_SIGMOID:
      return d.bias ? EpilogueFamily::BIAS_GELU_SIGMOID : EpilogueFamily::GELU_SIGMOID;
    case EpilogueActivation::SILU: return d.bias ? EpilogueFamily::BIAS_SILU : EpilogueFamily::SILU;
    case EpilogueActivation::CLAMP: return d.bias ? EpilogueFamily::BIAS_CLAMP : EpilogueFamily::CLAMP;
    case EpilogueActivation::LEAKY_RELU:
      return d.bias ? EpilogueFamily::BIAS_LEAKY_RELU : EpilogueFamily::LEAKY_RELU;
    case EpilogueActivation::SIGMOID: return d.bias ? EpilogueFamily::BIAS_SIGMOID : EpilogueFamily::SIGMOID;
    case EpilogueActivation::TANH: return d.bias ? EpilogueFamily::BIAS_TANH : EpilogueFamily::TANH;
    case EpilogueActivation::ELU: return d.bias ? EpilogueFamily::BIAS_ELU : EpilogueFamily::ELU;
    case EpilogueActivation::HARD_SWISH:
      return d.bias ? EpilogueFamily::BIAS_HARD_SWISH : EpilogueFamily::HARD_SWISH;
    case EpilogueActivation::GELU_ERF: return d.bias ? EpilogueFamily::BIAS_GELU_ERF : EpilogueFamily::GELU_ERF;
    case EpilogueActivation::GELU_TANH: return d.bias ? EpilogueFamily::BIAS_GELU_TANH : EpilogueFamily::GELU_TANH;
    // No vendor fuses these (no EpilogueConsumerProfile declares the bit):
    // standalone-only, central ELEMENTWISE/1 entries under the
    // approximate-transcendental permission. Explicit, never a fallthrough.
    case EpilogueActivation::MISH:
    case EpilogueActivation::LOG_SIGMOID:
    case EpilogueActivation::EXP:
    // ADR-0159 Section 5 item G3: SELU/SOFTPLUS/HARD_SIGMOID/SOFTSIGN/
    // THRESHOLDED_RELU are standalone-only too (EpilogueDescriptor.h's own
    // doc comment on each) -- same explicit NONE, never a fallthrough.
    case EpilogueActivation::SELU:
    case EpilogueActivation::SOFTPLUS:
    case EpilogueActivation::HARD_SIGMOID:
    case EpilogueActivation::SOFTSIGN:
    case EpilogueActivation::THRESHOLDED_RELU:
    // SWISH joins the same standalone-only set: no EpilogueConsumerProfile declares its bit (ACL/
    // oneDNN/cuDNN each wire it as a standalone ELEMENTWISE/1 activation, never a GEMM/conv/norm
    // fused epilogue member).
    case EpilogueActivation::SWISH:
      return EpilogueFamily::NONE;
  }
  return EpilogueFamily::NONE;
}

const char* epilogueFamilyName(EpilogueFamily family) {
  switch (family) {
    case EpilogueFamily::NONE: return "NONE";
    case EpilogueFamily::BIAS: return "BIAS";
    case EpilogueFamily::BIAS_RELU: return "BIAS_RELU";
    case EpilogueFamily::BIAS_GELU_SIGMOID: return "BIAS_GELU_SIGMOID";
    case EpilogueFamily::BIAS_SILU: return "BIAS_SILU";
    case EpilogueFamily::BIAS_CLAMP: return "BIAS_CLAMP";
    case EpilogueFamily::RELU: return "RELU";
    case EpilogueFamily::GELU_SIGMOID: return "GELU_SIGMOID";
    case EpilogueFamily::SILU: return "SILU";
    case EpilogueFamily::CLAMP: return "CLAMP";
    case EpilogueFamily::LINEAR: return "LINEAR";
    case EpilogueFamily::BIAS_LEAKY_RELU: return "BIAS_LEAKY_RELU";
    case EpilogueFamily::LEAKY_RELU: return "LEAKY_RELU";
    case EpilogueFamily::BIAS_SIGMOID: return "BIAS_SIGMOID";
    case EpilogueFamily::SIGMOID: return "SIGMOID";
    case EpilogueFamily::BIAS_TANH: return "BIAS_TANH";
    case EpilogueFamily::TANH: return "TANH";
    case EpilogueFamily::BIAS_ELU: return "BIAS_ELU";
    case EpilogueFamily::ELU: return "ELU";
    case EpilogueFamily::BIAS_HARD_SWISH: return "BIAS_HARD_SWISH";
    case EpilogueFamily::HARD_SWISH: return "HARD_SWISH";
    case EpilogueFamily::BIAS_GELU_ERF: return "BIAS_GELU_ERF";
    case EpilogueFamily::GELU_ERF: return "GELU_ERF";
    case EpilogueFamily::BIAS_GELU_TANH: return "BIAS_GELU_TANH";
    case EpilogueFamily::GELU_TANH: return "GELU_TANH";
    case EpilogueFamily::RESIDUAL: return "RESIDUAL";
  }
  return "NONE";
}

const char* epilogueActivationName(EpilogueActivation activation) {
  switch (activation) {
    case EpilogueActivation::NONE: return "NONE";
    case EpilogueActivation::RELU: return "RELU";
    case EpilogueActivation::GELU_SIGMOID: return "GELU_SIGMOID";
    case EpilogueActivation::SILU: return "SILU";
    case EpilogueActivation::CLAMP: return "CLAMP";
    case EpilogueActivation::LEAKY_RELU: return "LEAKY_RELU";
    case EpilogueActivation::SIGMOID: return "SIGMOID";
    case EpilogueActivation::TANH: return "TANH";
    case EpilogueActivation::ELU: return "ELU";
    case EpilogueActivation::HARD_SWISH: return "HARD_SWISH";
    case EpilogueActivation::GELU_ERF: return "GELU_ERF";
    case EpilogueActivation::GELU_TANH: return "GELU_TANH";
    case EpilogueActivation::MISH: return "MISH";
    case EpilogueActivation::LOG_SIGMOID: return "LOG_SIGMOID";
    case EpilogueActivation::EXP: return "EXP";
    case EpilogueActivation::SELU: return "SELU";
    case EpilogueActivation::SOFTPLUS: return "SOFTPLUS";
    case EpilogueActivation::HARD_SIGMOID: return "HARD_SIGMOID";
    case EpilogueActivation::SOFTSIGN: return "SOFTSIGN";
    case EpilogueActivation::THRESHOLDED_RELU: return "THRESHOLDED_RELU";
    case EpilogueActivation::SWISH: return "SWISH";
  }
  return "NONE";
}

const char* epilogueResidualName(EpilogueResidual residual) {
  switch (residual) {
    case EpilogueResidual::NONE: return "NONE";
    case EpilogueResidual::BEFORE_ACTIVATION: return "BEFORE_ACTIVATION";
    case EpilogueResidual::AFTER_ACTIVATION: return "AFTER_ACTIVATION";
  }
  return "NONE";
}

const char* epilogueClampNanName(EpilogueClampNaN clampNan) {
  switch (clampNan) {
    case EpilogueClampNaN::UNSPECIFIED: return "UNSPECIFIED";
    case EpilogueClampNaN::ELEMENT: return "ELEMENT";
    case EpilogueClampNaN::LOW_BOUND: return "LOW_BOUND";
    case EpilogueClampNaN::HIGH_BOUND: return "HIGH_BOUND";
  }
  return "UNSPECIFIED";
}

EpilogueDescriptor epilogueOfFamily(EpilogueFamily family, bool productStored) {
  EpilogueDescriptor d;
  const auto relu = [&d]() {
    d.activation = EpilogueActivation::RELU;
    d.activationPick = selectIdiomOrderedPick(SelectCompareIdiom::MAX_SWAPPED);
  };
  const auto gelu = [&d]() {
    d.activation = EpilogueActivation::GELU_SIGMOID;
    d.activationScale = static_cast<double>(math::kernel::kFastGeluScaleF32);
    // fastGeluEquation: storage rounds around the scale and the sigmoid, and
    // sd_exp's clamped argument.
    d.activationNumerics = EPILOGUE_STORAGE_ROUNDS | EPILOGUE_CLAMPED_EXP;
  };
  const auto silu = [&d]() {
    d.activation = EpilogueActivation::SILU;
    d.activationScale = 1.0;
    d.activationNumerics = EPILOGUE_STORAGE_ROUNDS | EPILOGUE_CLAMPED_EXP;
  };
  // The sigmoid row: 1 / (1 + exp(clamp(-x, -88, 88))), no interior round.
  const auto sigmoid = [&d]() {
    d.activation = EpilogueActivation::SIGMOID;
    d.activationNumerics = EPILOGUE_CLAMPED_EXP;
  };
  // The tanh row: storageRound(tanh(x)).
  const auto tanhActivation = [&d]() {
    d.activation = EpilogueActivation::TANH;
    d.activationNumerics = EPILOGUE_STORAGE_ROUNDS;
  };
  // PreciseGELU: every step rounded to storage.
  const auto geluTanh = [&d]() {
    d.activation = EpilogueActivation::GELU_TANH;
    d.activationNumerics = EPILOGUE_STORAGE_ROUNDS;
  };
  switch (family) {
    case EpilogueFamily::NONE: break;
    case EpilogueFamily::BIAS: d.bias = true; break;
    case EpilogueFamily::BIAS_RELU: d.bias = true; relu(); break;
    case EpilogueFamily::BIAS_GELU_SIGMOID: d.bias = true; gelu(); break;
    case EpilogueFamily::BIAS_SILU: d.bias = true; silu(); break;
    case EpilogueFamily::RELU: relu(); break;
    case EpilogueFamily::GELU_SIGMOID: gelu(); break;
    case EpilogueFamily::SILU: silu(); break;
    case EpilogueFamily::BIAS_SIGMOID: d.bias = true; sigmoid(); break;
    case EpilogueFamily::SIGMOID: sigmoid(); break;
    case EpilogueFamily::BIAS_TANH: d.bias = true; tanhActivation(); break;
    case EpilogueFamily::TANH: tanhActivation(); break;
    case EpilogueFamily::BIAS_GELU_TANH: d.bias = true; geluTanh(); break;
    case EpilogueFamily::GELU_TANH: geluTanh(); break;
    case EpilogueFamily::BIAS_CLAMP:
    case EpilogueFamily::CLAMP:
      d.reason = "a CLAMP family ordinal carries no bounds";
      break;
    case EpilogueFamily::BIAS_LEAKY_RELU:
    case EpilogueFamily::LEAKY_RELU:
    case EpilogueFamily::BIAS_ELU:
    case EpilogueFamily::ELU:
      d.reason = std::string("a ") + epilogueFamilyName(family) + " family ordinal carries no alpha";
      break;
    case EpilogueFamily::BIAS_HARD_SWISH:
    case EpilogueFamily::HARD_SWISH:
    case EpilogueFamily::BIAS_GELU_ERF:
    case EpilogueFamily::GELU_ERF:
      d.reason = std::string(epilogueFamilyName(family)) + " has no native definition to reconstruct";
      break;
    case EpilogueFamily::RESIDUAL:
      d.reason = "a RESIDUAL family ordinal carries no residual numerics";
      break;
    case EpilogueFamily::LINEAR:
      d.reason = "a LINEAR family ordinal carries no alpha/beta";
      break;
    default:
      d.reason = "unknown epilogue family ordinal " + std::to_string(static_cast<int>(family));
      break;
  }
  if (d.bias && productStored) d.numerics |= EPILOGUE_PRODUCT_STORED;
  return d;
}

bool epilogueFamilyReconstructs(const EpilogueDescriptor& d, bool productStored) {
  if (!d.recognised()) return false;
  // A prior-output (beta * C) descriptor is never a bare family: no family carries the caller's output.
  if (d.priorOutput) return false;
  const EpilogueDescriptor r = epilogueOfFamily(epilogueFamily(d), productStored);
  return r.recognised() && r.alpha == d.alpha && r.hasBetaTerm == d.hasBetaTerm && r.betaTerm == d.betaTerm &&
         r.bias == d.bias && r.activation == d.activation && r.activationScale == d.activationScale &&
         r.activationAlpha == d.activationAlpha && r.clampLow == d.clampLow && r.clampHigh == d.clampHigh &&
         epilogueClampLowCompare(r) == epilogueClampLowCompare(d) &&
         epilogueClampHighCompare(r) == epilogueClampHighCompare(d) &&
         r.clampNan == d.clampNan && r.residual == d.residual && r.residualNumerics == d.residualNumerics &&
         r.numerics == d.numerics && r.activationNumerics == d.activationNumerics &&
         r.activationPick.hazards == d.activationPick.hazards &&
         r.activationPick.nanWinner == d.activationPick.nanWinner &&
         r.activationPick.tieWinner == d.activationPick.tieWinner;
}

std::string epilogueDescriptorText(const EpilogueDescriptor& d) {
  std::ostringstream out;
  out << epilogueFamilyName(epilogueFamily(d)) << "{alpha=" << d.alpha;
  if (d.hasBetaTerm) out << ",betaTerm=" << d.betaTerm;
  if (d.priorOutput) out << ",prior=" << d.priorScale << "*C";
  out << ",bias=" << (d.bias ? 1 : 0) << ",act=" << epilogueActivationName(d.activation);
  if (d.activation == EpilogueActivation::GELU_SIGMOID || d.activation == EpilogueActivation::SILU)
    out << ",scale=" << d.activationScale;
  if (d.activation == EpilogueActivation::LEAKY_RELU || d.activation == EpilogueActivation::ELU)
    out << ",actAlpha=" << d.activationAlpha;
  if (d.activation == EpilogueActivation::CLAMP) {
    out << ",lo=" << d.clampLow << ",hi=" << d.clampHigh;
    if (epilogueClampLowCompare(d) != d.clampLow) out << ",loCmp=" << epilogueClampLowCompare(d);
    if (epilogueClampHighCompare(d) != d.clampHigh) out << ",hiCmp=" << epilogueClampHighCompare(d);
    out << ",nan=" << epilogueClampNanName(d.clampNan);
  }
  if (d.residual != EpilogueResidual::NONE)
    out << ",residual=" << epilogueResidualName(d.residual) << "/" << d.residualNumerics;
  out << ",numerics=" << d.numerics << "/" << d.activationNumerics << ",hazards=" << d.activationPick.hazards << "}";
  if (!d.recognised()) out << " unrecognised: " << d.reason;
  return out.str();
}

EpiloguePlanRecord epiloguePlanRecord(const EpilogueDescriptor& d) {
  // A plan pre-zeroes a matmul output whose beta is nonzero (ADR-0131), so no planned epilogue reads the
  // caller's output: a prior-output descriptor reaching here is a defect, never a silently dropped term.
  if (d.priorOutput)
    throw std::invalid_argument("epiloguePlanRecord: a plan never carries an eager prior-output (beta * C) epilogue");
  EpiloguePlanRecord r;
  r.bias = d.bias ? 1 : 0;
  r.activation = static_cast<uint8_t>(d.activation);
  r.residual = static_cast<uint8_t>(d.residual);
  r.clampNan = static_cast<uint8_t>(d.clampNan);
  r.alpha = d.alpha;
  r.hasBetaTerm = d.hasBetaTerm ? 1 : 0;
  r.betaTerm = d.betaTerm;
  r.activationScale = d.activationScale;
  r.activationAlpha = d.activationAlpha;
  r.clampLow = d.clampLow;
  r.clampHigh = d.clampHigh;
  r.clampLowCompare = d.clampLowCompare;
  r.clampHighCompare = d.clampHighCompare;
  r.numerics = d.numerics;
  r.activationNumerics = d.activationNumerics;
  r.residualNumerics = d.residualNumerics;
  r.pickHazards = d.activationPick.hazards;
  r.pickNanWinner = d.activationPick.nanWinner;
  r.pickTieWinner = d.activationPick.tieWinner;
  return r;
}

EpilogueDescriptor epilogueOfPlanRecord(const EpiloguePlanRecord& r) {
  EpilogueDescriptor d;
  if (r.activation >= kEpilogueActivationCount ||
      r.residual > static_cast<uint8_t>(EpilogueResidual::AFTER_ACTIVATION) ||
      r.clampNan > static_cast<uint8_t>(EpilogueClampNaN::HIGH_BOUND)) {
    d.reason = "the plan's epilogue record holds an out-of-range activation/residual/clamp ordinal";
    return d;
  }
  d.bias = r.bias != 0;
  d.activation = static_cast<EpilogueActivation>(r.activation);
  d.residual = static_cast<EpilogueResidual>(r.residual);
  d.clampNan = static_cast<EpilogueClampNaN>(r.clampNan);
  d.alpha = r.alpha;
  d.hasBetaTerm = r.hasBetaTerm != 0;
  d.betaTerm = r.betaTerm;
  d.activationScale = r.activationScale;
  d.activationAlpha = r.activationAlpha;
  d.clampLow = r.clampLow;
  d.clampHigh = r.clampHigh;
  d.clampLowCompare = r.clampLowCompare;
  d.clampHighCompare = r.clampHighCompare;
  d.numerics = r.numerics;
  d.activationNumerics = r.activationNumerics;
  d.residualNumerics = r.residualNumerics;
  d.activationPick.hazards = r.pickHazards;
  d.activationPick.nanWinner = r.pickNanWinner;
  d.activationPick.tieWinner = r.pickTieWinner;
  return d;
}

std::vector<EpilogueMember> epilogueChainOrder(const EpilogueDescriptor& d) {
  std::vector<EpilogueMember> order;
  if (!d.recognised()) return order;
  if (d.bias) order.push_back(EpilogueMember::BIAS);
  if (d.residual == EpilogueResidual::BEFORE_ACTIVATION) order.push_back(EpilogueMember::RESIDUAL);
  if (d.activation != EpilogueActivation::NONE) order.push_back(EpilogueMember::ACTIVATION);
  if (d.residual == EpilogueResidual::AFTER_ACTIVATION) order.push_back(EpilogueMember::RESIDUAL);
  return order;
}

EpilogueDescriptor epilogueChainPrefix(const EpilogueDescriptor& d, int members) {
  EpilogueDescriptor result = d;
  const std::vector<EpilogueMember> order = epilogueChainOrder(d);
  for (size_t i = members < 0 ? 0 : static_cast<size_t>(members); i < order.size(); ++i) {
    switch (order[i]) {
      case EpilogueMember::BIAS:
        result.bias = false;
        result.numerics = EPILOGUE_NUMERICS_NONE;
        break;
      case EpilogueMember::RESIDUAL:
        result.residual = EpilogueResidual::NONE;
        result.residualNumerics = EPILOGUE_NUMERICS_NONE;
        break;
      case EpilogueMember::ACTIVATION:
        result.activation = EpilogueActivation::NONE;
        result.activationScale = 0.0;
        result.activationAlpha = 0.0;
        result.clampLow = result.clampHigh = 0.0;
        result.clampLowCompare = result.clampHighCompare = std::numeric_limits<double>::quiet_NaN();
        result.clampNan = EpilogueClampNaN::UNSPECIFIED;
        result.activationNumerics = EPILOGUE_NUMERICS_NONE;
        result.activationPick = OrderedPick();
        break;
    }
  }
  return result;
}

EpilogueDescriptor classifyEpilogueGraph(const ExprGraph& graph, const EpilogueOperands& operands,
                                         const std::vector<double>& scalars) {
  EpilogueDescriptor d;
  if (graph.empty() || graph.rootIndex() < 0) {
    d.reason = "the epilogue graph has no root";
    return d;
  }
  if (graph.outputCount() != 1) {
    d.reason = "a multi-output epilogue is not one vendor epilogue";
    return d;
  }
  const EpilogueWalk walk(graph, scalars);
  int32_t value = graph.rootIndex();
  classifyActivation(walk, value, d, value);
  if (!d.recognised()) return d;

  // [+ bias]: the bias operand on either side of the outermost ADD.
  uint32_t rounds = 0;
  int32_t product = walk.through(value, rounds);
  d.numerics |= rounds;
  const ExprNode* add = walk.at(product);
  if (operands.bias >= 0 && add != nullptr && add->op == ExprOp::ADD) {
    for (int side = 0; side < 2 && !d.bias; ++side) {
      uint32_t biasRounds = 0;
      if (!walk.isInput(side == 0 ? add->b : add->a, operands.bias, biasRounds)) continue;
      d.bias = true;
      d.numerics |= biasRounds;
      product = side == 0 ? add->a : add->b;
      // The bias add reads the product rounded to storage (a separately
      // stored contraction): storageRound(acc) + bias.
      const ExprNode* stored = walk.at(product);
      if (stored != nullptr && stored->op == ExprOp::STORAGE_ROUND) d.numerics |= EPILOGUE_PRODUCT_STORED;
      uint32_t productRounds = 0;
      product = walk.through(product, productRounds);
    }
  }

  // [+ beta * C]: an eager GEMM's prior output read by beta (matmulGemmPriorOutputProgram), only when the
  // caller names that operand.
  const ExprNode* node = walk.at(product);
  if (operands.prior >= 0 && node != nullptr && node->op == ExprOp::ADD) {
    for (int side = 0; side < 2 && !d.priorOutput; ++side) {
      const ExprNode* scaled = walk.at(side == 0 ? node->b : node->a);
      if (scaled == nullptr || scaled->op != ExprOp::MUL) continue;
      double scale = 0.0;
      uint32_t priorRounds = 0;
      if ((walk.constant(scaled->a, scale) && walk.isInput(scaled->b, operands.prior, priorRounds)) ||
          (walk.constant(scaled->b, scale) && walk.isInput(scaled->a, operands.prior, priorRounds))) {
        d.priorOutput = true;
        d.priorScale = scale;
        d.numerics |= priorRounds;
        product = side == 0 ? node->a : node->b;
      }
    }
    if (!d.priorOutput) {
      d.reason = "the epilogue names a prior-output operand but is not alpha * acc + beta * C: " + graph.toString();
      return d;
    }
    node = walk.at(product);
  }

  // [+ betaTerm]: a constant addend.
  double term = 0.0;
  if (!d.priorOutput && node != nullptr && node->op == ExprOp::ADD) {
    if (walk.constant(node->b, term)) {
      d.hasBetaTerm = true;
      d.betaTerm = term;
      product = node->a;
    } else if (walk.constant(node->a, term)) {
      d.hasBetaTerm = true;
      d.betaTerm = term;
      product = node->b;
    }
  }

  // [alpha *] acc.
  uint32_t accRounds = 0;
  product = walk.through(product, accRounds);
  d.numerics |= accRounds;
  node = walk.at(product);
  double alpha = 0.0;
  if (node != nullptr && node->op == ExprOp::MUL) {
    uint32_t sideRounds = 0;
    if (walk.constant(node->b, alpha) && walk.isInput(node->a, operands.accumulator, sideRounds)) {
      d.alpha = alpha;
      d.numerics |= sideRounds;
      return d;
    }
    if (walk.constant(node->a, alpha) && walk.isInput(node->b, operands.accumulator, sideRounds)) {
      d.alpha = alpha;
      d.numerics |= sideRounds;
      return d;
    }
  }
  if (node != nullptr && node->op == ExprOp::INPUT && node->index == operands.accumulator) return d;
  d.reason = "the epilogue is not activation(alpha * acc + betaTerm + bias): " + graph.toString();
  return d;
}

EpilogueDescriptor classifyActivationBody(const ExprGraph& body, const std::vector<double>& scalars,
                                          const std::vector<std::pair<int, double>>& boundInputs,
                                          const std::vector<int>& valueBakedInputs,
                                          const std::vector<std::pair<int, int>>& valueBakedAliases) {
  EpilogueDescriptor d;
  if (body.empty() || body.rootIndex() < 0 || body.outputCount() != 1) {
    d.reason = "the body is not one single-output expression";
    return d;
  }
  // Value-baked inputs are never constants: only the clamp matcher accepts
  // one, as a bare bound (EpilogueWalk::clampBound), recording its ordinal in
  // clampLowInput/clampHighInput. planKernelExprMap keeps bound and
  // value-baked inputs disjoint.
  const EpilogueWalk walk(body, scalars, &boundInputs, &valueBakedInputs, &valueBakedAliases);
  int32_t input = -1;
  classifyActivation(walk, body.rootIndex(), d, input);
  if (!d.recognised()) return d;
  if (d.activation == EpilogueActivation::NONE) {
    d.reason = "the body is no vendor activation: " + body.toString();
    return d;
  }
  uint32_t rounds = 0;
  if (!walk.isInput(input, 0, rounds)) {
    d.reason = "the activation does not read the element (INPUT 0) directly: " + body.toString();
    d.activation = EpilogueActivation::NONE;
    return d;
  }
  d.activationNumerics |= rounds;
  return d;
}

EpilogueDescriptor classifyActivationGradientBody(const ExprGraph& body, const std::vector<double>& scalars,
                                                   const std::vector<std::pair<int, double>>& boundInputs) {
  EpilogueDescriptor d;
  if (body.empty() || body.rootIndex() < 0 || body.outputCount() != 1) {
    d.reason = "the body is not one single-output expression";
    return d;
  }
  const EpilogueWalk walk(body, scalars, &boundInputs);
  classifyActivationGradient(walk, body.rootIndex(), d);
  if (!d.recognised()) return d;
  if (d.activation == EpilogueActivation::NONE) {
    d.reason = "the body is no recognised activation gradient: " + body.toString();
    return d;
  }
  return d;
}

EpilogueAdmission admitEpilogue(const EpilogueDescriptor& offered, const EpilogueConsumerProfile& profile,
                                DataType storage) {
  EpilogueAdmission result;
  const std::string who = profile.consumer == nullptr ? std::string("consumer") : std::string(profile.consumer);
  if (!offered.recognised()) {
    result.reason = offered.reason;
    return result;
  }
  // A chain whose producer consumed its own bias operand (a convolution's or
  // xw_plus_b's bias input) starts at its next member.
  const std::vector<EpilogueMember> order = epilogueChainOrder(offered);
  if (order.empty()) {
    result.reason = "the chain has no epilogue member";
    return result;
  }
  if (offered.bias && !profile.bias) {
    result.reason = who + " applies no bias epilogue";
    return result;
  }
  // The beta * C term belongs to the linear part every later member reads, so a consumer that does not add
  // it applies no member at all.
  if (offered.priorOutput && !profile.priorOutput) {
    result.reason = who + " does not add the caller output's beta * C term as native evaluates it";
    return result;
  }
  if (std::find(profile.storage.begin(), profile.storage.end(), storage) == profile.storage.end()) {
    result.reason = who + " fuses no epilogue for " + DataTypeUtils::asString(storage) + " storage";
    return result;
  }
  if (!offered.linearIdentity() && !profile.appliesAfterLinear) {
    result.reason = who + " applies its epilogue before alpha/beta scaling, so only an identity linear part fuses";
    return result;
  }
  // The members' numerics bits (storage rounding, the stored product, sd_exp's HALF cap), the
  // clamp NaN result and the ordered-pick NaN/tie rules are report facts: a consumer that fuses the
  // member runs it at its own accuracy and convention, a parity tolerance, never a decline (user
  // ruling 2026-11-25). Only a member the consumer does not apply at all declines.
  const auto biasRejection = [&]() -> std::string { return std::string(); };
  const auto residualRejection = [&]() -> std::string {
    if ((profile.residualStages & epilogueResidualBit(offered.residual)) == 0)
      return who + " applies no residual add " + epilogueResidualName(offered.residual);
    return std::string();
  };
  const auto activationRejection = [&]() -> std::string {
    const char* name = epilogueActivationName(offered.activation);
    if ((profile.activations & epilogueActivationBit(offered.activation)) == 0)
      return who + " applies no " + name + " epilogue";
    if (profile.activationParameters != nullptr) {
      const std::string parameters = profile.activationParameters(offered);
      if (!parameters.empty()) return who + " " + name + ": " + parameters;
    }
    return std::string();
  };

  // The longest prefix of the chain order the consumer applies.
  int members = 0;
  for (const EpilogueMember member : order) {
    const std::string rejection = member == EpilogueMember::BIAS       ? biasRejection()
                                  : member == EpilogueMember::RESIDUAL ? residualRejection()
                                                                       : activationRejection();
    if (!rejection.empty()) {
      result.reason = rejection;
      break;
    }
    ++members;
  }
  result.members = members;
  if (members > 0) result.applied = epilogueChainPrefix(offered, members);
  return result;
}

}  // namespace kernelspec
}  // namespace sd
