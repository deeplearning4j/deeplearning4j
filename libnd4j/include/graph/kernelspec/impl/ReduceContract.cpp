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
#include <graph/LegacyOpTypeCodes.h>
#include <graph/kernelspec/ArtifactKind.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/ExprGraphLane.h>
#include <graph/kernelspec/ExprNodeCopy.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/NativeFloatStorage.h>
#include <graph/kernelspec/NumericsPermission.h>
#include <graph/kernelspec/OnlineSoftmaxTemplates.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/SlotDescriptor.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

#include "KernelSpecBuiltinRegistration.h"

namespace sd {
namespace kernelspec {

bool softmaxUsesFastExp() { return kCudaArtifact; }

const char* reduceMonoidName(ReduceMonoid m) {
  switch (m) {
    case ReduceMonoid::SUM: return "SUM";
    case ReduceMonoid::PROD: return "PROD";
    case ReduceMonoid::MAX: return "MAX";
    case ReduceMonoid::MIN: return "MIN";
    case ReduceMonoid::ARGMAX: return "ARGMAX";
    case ReduceMonoid::ARGMIN: return "ARGMIN";
    case ReduceMonoid::MOMENTS: return "MOMENTS";
    case ReduceMonoid::FIRST_MATCH: return "FIRST_MATCH";
    case ReduceMonoid::LAST_MATCH: return "LAST_MATCH";
    case ReduceMonoid::ONLINE_SOFTMAX: return "ONLINE_SOFTMAX";
  }
  return "?";
}

bool reduceMonoidIsIndex(ReduceMonoid m) {
  switch (m) {
    case ReduceMonoid::ARGMAX:
    case ReduceMonoid::ARGMIN:
    case ReduceMonoid::FIRST_MATCH:
    case ReduceMonoid::LAST_MATCH:
      return true;
    default:
      return false;
  }
}

IndexPick indexPickOf(ReduceMonoid m) {
  switch (m) {
    case ReduceMonoid::ARGMAX: return {true, false, false};
    case ReduceMonoid::ARGMIN: return {false, false, false};
    case ReduceMonoid::FIRST_MATCH: return {true, false, true};
    case ReduceMonoid::LAST_MATCH: return {true, true, true};
    default: THROW_EXCEPTION("kernelspec: only an index monoid picks a position"); return {};
  }
}

bool indexPickIsFirstExtreme(ReduceMonoid m) {
  if (!reduceMonoidIsIndex(m)) return false;
  const IndexPick pick = indexPickOf(m);
  return !pick.laterOnTie && !pick.noneUnlessPositive;
}

double indexFoldStart(ReduceMonoid m) {
  switch (m) {
    case ReduceMonoid::ARGMAX: return -std::numeric_limits<double>::infinity();
    case ReduceMonoid::ARGMIN: return std::numeric_limits<double>::infinity();
    // A non-match's 0, not a negative value an unsigned compute type would
    // hold as its maximum: a match's 1 beats it, and a partial still holding
    // it finishes as none found whichever position it keeps.
    case ReduceMonoid::FIRST_MATCH:
    case ReduceMonoid::LAST_MATCH: return 0.0;
    default: THROW_EXCEPTION("kernelspec: only an index monoid starts a position fold"); return 0.0;
  }
}

// INPUT(0) the kept value, INPUT(1) the candidate's. ADR-0182 NaN-first, the DSL mirror of the value arms of
// math::sd_nanFirstMax/MinIndexReplaces: the candidate beats the kept value when the kept one is not NaN and the
// candidate is NaN or compares past it. A NaN kept value is never beaten (the first NaN wins and stays). An
// integral or BOOL value is never NaN, so ne(v, v) is false there and this is today's strict compare.
ExprGraph indexBeatsOf(ReduceMonoid m) {
  const bool greater = indexPickOf(m).greater;
  return exprGraphOf([greater](ExprGraph& g) {
    const Expr kept = g.input(0);
    const Expr candidate = g.input(1);
    const Expr orders = greater ? candidate > kept : candidate < kept;
    return logicalAnd(logicalNot(ne(kept, kept)), logicalOr(ne(candidate, candidate), orders));
  });
}

// Equal values tie, and so do two NaNs: the position decides, exactly as for equal values (the lowest position
// keeps the first NaN). A NaN and a non-NaN never tie.
ExprGraph indexTiesOf() {
  return exprGraphOf([](ExprGraph& g) {
    const Expr kept = g.input(0);
    const Expr candidate = g.input(1);
    return logicalOr(eq(candidate, kept), logicalAnd(ne(kept, kept), ne(candidate, candidate)));
  });
}

ExprGraph indexHoldsOf() {
  return exprGraphOf([](ExprGraph& g) { return g.input(0) > g.c(0.0); });
}

ReducePass reducePass(ReduceMonoid monoid, double start, ExprGraph map, ExprGraph finalize, bool mapMaterialized) {
  ReducePass p;
  p.monoid = monoid;
  p.start = start;
  p.map = std::move(map);
  p.finalize = std::move(finalize);
  p.mapMaterialized = mapMaterialized;
  return p;
}

ReducePass momentsPass(ExprGraph finalize) {
  ReducePass pass = reducePass(ReduceMonoid::MOMENTS, 0.0, exprGraphOf([](ExprGraph& g) { return g.c(1.0); }),
                               std::move(finalize));
  pass.extras.push_back(ReduceExtra{ReduceMonoid::MOMENTS, 0.0, exprGraphOf([](ExprGraph& g) { return g.input(0); })});
  pass.extras.push_back(ReduceExtra{ReduceMonoid::MOMENTS, 0.0, exprGraphOf([](ExprGraph& g) { return g.input(0); })});
  return pass;
}

double reduceMonoidIdentity(ReduceMonoid m) {
  switch (m) {
    case ReduceMonoid::SUM: return 0.0;
    case ReduceMonoid::PROD: return 1.0;
    case ReduceMonoid::MAX: return -std::numeric_limits<double>::infinity();
    case ReduceMonoid::MIN: return std::numeric_limits<double>::infinity();
    case ReduceMonoid::MOMENTS:
      THROW_EXCEPTION("kernelspec: a MOMENTS pass's identity is the pair (mean = 0, M2 = 0) at n == 0, not a "
                       "single scalar -- callers thread nx/ny through momentsMergeMean/momentsMergeM2 instead of "
                       "reduceMonoidIdentity");
      return 0.0;
    case ReduceMonoid::ONLINE_SOFTMAX:
      THROW_EXCEPTION("kernelspec: an ONLINE_SOFTMAX pass's identity is the pair (max = softmaxMaskedScore(), "
                       "mass = 0) jointly, not a single scalar -- callers thread xMax/yMax through "
                       "onlineSoftmaxMergeMax/onlineSoftmaxMergeMass instead of reduceMonoidIdentity");
      return 0.0;
    default: THROW_EXCEPTION("kernelspec: an index monoid has no identity"); return 0.0;
  }
}

bool hasNativeMaxSeed(DataType type) {
  // Every dtype the element table knows (ElementTypeTable.h) except BOOL and
  // the two FP8 formats, which have no native max-seed constant below.
  const ElementTypeInfo& info = elementTypeInfo(type);
  return info.known() && !info.isBool() && !(info.isFloat() && info.storageBits == 8);
}

DataType momentsFoldAccumulator() { return DataType::DOUBLE; }

double nativeMaxSeed(DataType type) {
  // Native seeds a max with lowest<T>(), read here off the element table so every type states it
  // the same way. A native float's lowest<T>() is -max<T>(), the format's largest finite value
  // (2 - 2^-mantissaBits) * 2^bias with bias = 2^(exponentBits - 1) - 1: HALF -65504, BFLOAT16
  // -3.3895313892515355e38, FLOAT32 -FLT_MAX, DOUBLE -DBL_MAX, each exact in double. An
  // integer's is DataTypeUtils::min<T>(): -2^(valueBits - 1) signed, 0 unsigned, never -max<T>
  // (an unsigned type's "negative max" wraps, and a signed type's -max<T> is one more than its
  // true lowest value).
  const ElementTypeInfo& info = elementTypeInfo(type);
  if (isNativeFloatStorage(type))
    return -std::ldexp(2.0 - std::ldexp(1.0, -static_cast<int>(info.mantissaBits)),
                       (1 << (info.exponentBits - 1)) - 1);
  if (info.isInteger()) return info.isUnsignedInteger() ? 0.0 : -std::ldexp(1.0, info.valueBits - 1);
  THROW_EXCEPTION("kernelspec: no native max-pool/max-reduction seed for this storage type");
  return 0.0;
}

namespace {

// The extreme integer bit patterns of `info` (an integer or BOOL element).
uint64_t integralMinBits(const ElementTypeInfo& info) {
  if (info.isBool() || info.isUnsignedInteger()) return 0;
  return info.valueBits >= 64 ? (uint64_t{1} << 63) : (uint64_t{1} << (info.valueBits - 1));
}

uint64_t integralMaxBits(const ElementTypeInfo& info) {
  if (info.isBool()) return 1;
  if (info.isUnsignedInteger()) return info.valueBits >= 64 ? ~uint64_t{0} : ((uint64_t{1} << info.valueBits) - 1);
  return info.valueBits >= 64 ? ~(uint64_t{1} << 63) : ((uint64_t{1} << (info.valueBits - 1)) - 1);
}

uint64_t widthMask(int bits) { return bits >= 64 ? ~uint64_t{0} : ((uint64_t{1} << bits) - 1); }

// 0, 1, -inf, +inf in each IEEE format an accumulator can be.
struct FloatIdentityBits {
  uint64_t zero, one, negativeInfinity, positiveInfinity;
};

bool floatIdentityBits(DataType type, FloatIdentityBits& out) {
  if (!isNativeFloatStorage(type)) return false;
  const ElementTypeInfo& info = elementTypeInfo(type);
  // All-ones exponent field: infinity. The biased exponent of 1.0 is 2^(exponentBits - 1) - 1.
  // HALF 0x3C00 / 0x7C00, BFLOAT16 0x3F80 / 0x7F80, FLOAT32 0x3F800000 / 0x7F800000,
  // DOUBLE 0x3FF0000000000000 / 0x7FF0000000000000; -infinity adds the sign bit.
  const uint64_t infinity = ((uint64_t{1} << info.exponentBits) - 1) << info.mantissaBits;
  const uint64_t one = ((uint64_t{1} << (info.exponentBits - 1)) - 1) << info.mantissaBits;
  out = {0, one, (uint64_t{1} << (info.storageBits - 1)) | infinity, infinity};
  return true;
}

}  // namespace

uint64_t reduceMonoidIdentityBits(ReduceMonoid m, DataType type) {
  if (reduceMonoidIsIndex(m) || m == ReduceMonoid::MOMENTS || m == ReduceMonoid::ONLINE_SOFTMAX) {
    THROW_EXCEPTION("kernelspec: reduceMonoidIdentityBits: an index, MOMENTS or ONLINE_SOFTMAX monoid has no "
                     "scalar identity");
    return 0;
  }
  const ElementTypeInfo& info = elementTypeInfo(type);
  if (info.isFloat()) {
    FloatIdentityBits bits{};
    if (!floatIdentityBits(type, bits)) {
      THROW_EXCEPTION("kernelspec: reduceMonoidIdentityBits: an FP8 type is never a reduction accumulator");
      return 0;
    }
    switch (m) {
      case ReduceMonoid::SUM: return bits.zero;
      case ReduceMonoid::PROD: return bits.one;
      case ReduceMonoid::MAX: return bits.negativeInfinity;
      default: return bits.positiveInfinity;  // MIN
    }
  }
  if (!info.isInteger() && !info.isBool()) {
    THROW_EXCEPTION("kernelspec: reduceMonoidIdentityBits: the type has no element kind");
    return 0;
  }
  switch (m) {
    case ReduceMonoid::SUM: return 0;
    case ReduceMonoid::PROD: return 1;
    case ReduceMonoid::MAX: return integralMinBits(info);
    default: return integralMaxBits(info);  // MIN
  }
}

uint64_t integralConstantBits(double value, DataType type) {
  const ElementTypeInfo& info = elementTypeInfo(type);
  if (!info.isInteger() && !info.isBool()) {
    THROW_EXCEPTION("kernelspec: integralConstantBits needs an integer or BOOL type");
    return 0;
  }
  if (std::isnan(value)) {
    THROW_EXCEPTION("kernelspec: integralConstantBits: NaN has no integer value");
    return 0;
  }
  if (std::isinf(value)) return value < 0.0 ? integralMinBits(info) : integralMaxBits(info);
  if (info.isBool()) return value != 0.0 ? 1 : 0;
  if (info.isSigned()) {
    // static_cast<double>(INT64_MAX) rounds up to 2^63 (9223372036854775808.0); clamp to
    // INT64_MAX instead of wrapping through uint64_t into INT64_MIN.
    if (value >= 9223372036854775808.0) return integralMaxBits(info);
    if (value <= -9223372036854775808.0) return integralMinBits(info);
    return static_cast<uint64_t>(static_cast<int64_t>(value)) & widthMask(info.valueBits);
  }
  if (value >= 18446744073709551616.0) return integralMaxBits(info);
  const uint64_t bits = value >= 9223372036854775808.0 ? static_cast<uint64_t>(value)
                                                       : static_cast<uint64_t>(static_cast<int64_t>(value));
  return bits & widthMask(info.valueBits);
}

uint64_t reducePositionCarrierBits(double value) { return integralConstantBits(value, DataType::INT64); }

bool reduceMapDropsNaN(const ExprGraph& map) {
  const auto& nodes = map.nodes();
  const auto node = [&](int32_t i) -> const ExprNode* {
    return i >= 0 && static_cast<size_t>(i) < nodes.size() ? &nodes[static_cast<size_t>(i)] : nullptr;
  };
  // One value: the same node, or two reads of the same input.
  const auto sameValue = [&](int32_t i, int32_t j) {
    if (i == j) return i >= 0;
    const ExprNode* a = node(i);
    const ExprNode* b = node(j);
    return a != nullptr && b != nullptr && a->op == ExprOp::INPUT && b->op == ExprOp::INPUT && a->index == b->index;
  };
  const ExprNode* root = node(map.rootIndex());
  if (root == nullptr || root->op != ExprOp::SELECT) return false;
  const ExprNode* test = node(root->a);
  if (test == nullptr || (test->op != ExprOp::CMP_NE && test->op != ExprOp::CMP_EQ) || !sameValue(test->a, test->b))
    return false;
  // ne(v, v) holds for a NaN v alone, eq(v, v) fails for it alone.
  const bool nanTaken = test->op == ExprOp::CMP_NE;
  const ExprNode* replacement = node(nanTaken ? root->b : root->c);
  return sameValue(nanTaken ? root->c : root->b, test->a) && replacement != nullptr &&
         replacement->op == ExprOp::CONST_F && !std::isnan(replacement->f);
}

std::string reduceMonoidLegality(ReduceMonoid m, DataType accumulatorType, const LibraryReduceSemantics& semantics,
                                 bool nanFirst, bool mapDropsNaN) {
  const ElementTypeInfo& info = elementTypeInfo(accumulatorType);
  const std::string which = std::string("REDUCE ") + reduceMonoidName(m) + " over " + info.name;
  if (!info.known()) return which + ": the accumulator type has no element kind";
  switch (m) {
    case ReduceMonoid::MOMENTS:
      return which + ": MOMENTS folds (n, mean, M2) jointly; no single library reduction reproduces it";
    case ReduceMonoid::ONLINE_SOFTMAX:
      return which + ": ONLINE_SOFTMAX folds (max, mass) jointly; no single library reduction reproduces it";
    case ReduceMonoid::FIRST_MATCH:
    case ReduceMonoid::LAST_MATCH:
      return which + ": a match position folds only through the expanded template";
    case ReduceMonoid::SUM:
    case ReduceMonoid::PROD:
      // A library that folds a floating SUM / PROD in its own order (LIBRARY_ORDER) runs it: fold order is
      // a tolerance a parity test applies (NumericsPermission.h), never a decline.
      if (info.isInteger() && !semantics.integerWraps)
        return which + ": the library does not wrap integer overflow modulo 2^bits as native does";
      return "";
    case ReduceMonoid::MAX:
    case ReduceMonoid::MIN:
      // A nanFirst pass mirrors a NaN-first native op (ADR-0182): the library must keep the FIRST NaN with its exact
      // bits, and the earlier element of a +0 / -0 tie. Any other MAX / MIN pass (softmax / attention row maxes) folds
      // with the skip update, so the library's skip is exactly its rule. A library whose own reduce propagates a NaN
      // that is not provably the first, skips it, or is unproven reaches FIRST_NAN_EXACT only through a native fix-up
      // it attaches and declares (oneDNN Graph's first-NaN / zero-tie refold, OneDnnGraphKernelExprLane.cpp). The
      // index reductions below keep the first-NaN position requirement (INC-513).
      // A skip pass whose map replaces every NaN (mapDropsNaN, reduceMapDropsNaN) folds no NaN, so a FIRST_NAN_EXACT
      // library is its skip update exactly: in both the strictly greater (smaller) element wins and a tie keeps the
      // earlier one (native's sdMax(element, acc)), and an all-NaN row folds the replacement constant. PROPAGATES and
      // UNPROVEN stay declined there: neither proves the tie rule.
      if (info.isFloat() && nanFirst && semantics.nan != LibraryNanRule::FIRST_NAN_EXACT)
        return which + ": native lets the FIRST NaN element win; the library's NaN rule is " +
               (semantics.nan == LibraryNanRule::SKIPS_TO_IDENTITY ? "to skip it"
                : semantics.nan == LibraryNanRule::PROPAGATES      ? "to propagate a NaN (not provably the first)"
                                                                    : "unproven") +
               ", and the lane attaches no native fix-up that declares FIRST_NAN_EXACT";
      if (info.isFloat() && !nanFirst && semantics.nan != LibraryNanRule::SKIPS_TO_IDENTITY &&
          !(mapDropsNaN && semantics.nan == LibraryNanRule::FIRST_NAN_EXACT))
        return which + ": this pass folds with the skip update (a NaN element never displaces a non-NaN accumulator); the library's NaN rule is " +
               (semantics.nan == LibraryNanRule::PROPAGATES    ? "to propagate a NaN"
                : semantics.nan == LibraryNanRule::FIRST_NAN_EXACT ? "to keep the first NaN"
                                                                    : "unproven");
      return "";
    case ReduceMonoid::ARGMAX:
    case ReduceMonoid::ARGMIN:
      if (info.isFloat() && semantics.nan != LibraryNanRule::FIRST_NAN_EXACT)
        return which + ": native picks the position of the FIRST NaN element (an all-NaN slice is position 0); the library's NaN rule is " +
               (semantics.nan == LibraryNanRule::PROPAGATES         ? "to propagate a NaN (not provably the first)"
                : semantics.nan == LibraryNanRule::SKIPS_TO_IDENTITY ? "to skip it"
                                                                      : "unproven");
      if (semantics.tie != LibraryTieRule::FIRST)
        return which + ": native keeps the lowest position on a tie; the library's tie rule is " +
               (semantics.tie == LibraryTieRule::LAST ? "the last position" : "unproven");
      return "";
  }
  return which + ": unknown monoid";
}

namespace {

// True when the subtree of g at node `root` reads INPUT(input).
bool subtreeReads(const ExprGraph& g, int32_t root, int32_t input) {
  const auto& nodes = g.nodes();
  std::vector<char> reached(static_cast<size_t>(root) + 1, 0);
  reached[static_cast<size_t>(root)] = 1;
  for (int32_t i = root; i >= 0; --i) {
    if (!reached[static_cast<size_t>(i)]) continue;
    const ExprNode& n = nodes[static_cast<size_t>(i)];
    if (n.op == ExprOp::INPUT && n.index == input) return true;
    for (int32_t child : {n.a, n.b, n.c})
      if (child >= 0) reached[static_cast<size_t>(child)] = 1;
  }
  return false;
}

}  // namespace

// The subtree of `src` at node `root`, rebuilt in `out` with each INPUT(i)
// leaf renumbered to INPUT(inputMap[i]); the copy's root. Not anonymous
// (unlike subtreeReads/copySubtree around it): reduceStepOf below calls it
// from this same TU as always, but KernelTemplates.h's
// onlineSoftmaxPassGraphs() also needs it, from a different TU entirely --
// its mass slot folds a row-specific scoreMap, and reduceStepOf's own
// (monoid, map, mySlot, totalSlots) signature has no way to express
// ONLINE_SOFTMAX's coupled update (reduceUpdate throws for it; see its doc
// comment), so that caller shifts the map's inputs itself instead of going
// through reduceStepOf. Declared in ReduceContract.h.
Expr copySubtreeInto(ExprGraph& out, const ExprGraph& src, int32_t root, const std::vector<int32_t>& inputMap) {
  const auto& nodes = src.nodes();
  std::vector<char> reached(static_cast<size_t>(root) + 1, 0);
  reached[static_cast<size_t>(root)] = 1;
  for (int32_t i = root; i >= 0; --i) {
    if (!reached[static_cast<size_t>(i)]) continue;
    const ExprNode& n = nodes[static_cast<size_t>(i)];
    for (int32_t child : {n.a, n.b, n.c})
      if (child >= 0) reached[static_cast<size_t>(child)] = 1;
    // Operands that live in the node's aux table rather than a / b / c.
    if (n.op == ExprOp::INPUT_GATHER)
      for (int32_t axisNode : src.gatherInfo(i).axisValues) reached[static_cast<size_t>(axisNode)] = 1;
    if (n.op == ExprOp::BOUNDED_LOOP)
      for (int32_t initial : src.loopBody(i).initialValues) reached[static_cast<size_t>(initial)] = 1;
  }
  std::vector<Expr> copied(static_cast<size_t>(root) + 1);
  for (int32_t i = 0; i <= root; ++i) {
    if (!reached[static_cast<size_t>(i)]) continue;
    const ExprNode& n = nodes[static_cast<size_t>(i)];
    // Tensor-input ordinals are renumbered into the subtree's own operand
    // list, loop bodies included; every payload (the position-carrier tag
    // matchPositionProgram decides once, REDUCE_POSITION, CONVERT's target)
    // is the shared copy's.
    const std::function<int32_t(int32_t)> inputOf = [&inputMap](int32_t k) {
      return inputMap.at(static_cast<size_t>(k));
    };
    const Expr e = copyExprNode(
        out, src, i, [&copied](int32_t k) { return copied[static_cast<size_t>(k)]; },
        [&inputOf](const ExprGraph& body) { return renumberExprInputs(body, inputOf); }, inputOf);
    copied[static_cast<size_t>(i)] = e;
  }
  return copied[static_cast<size_t>(root)];
}

namespace {

// The subtree of `src` at node `root`, rebuilt in a graph of its own.
ExprGraph copySubtree(const ExprGraph& src, int32_t root, const std::vector<int32_t>& inputMap) {
  ExprGraph out;
  out.setRoot(copySubtreeInto(out, src, root, inputMap));
  return out;
}

// The update of a floating MAX/MIN under ADR-0182 (NaN-first): once the accumulator holds a NaN it is never displaced (the
// FIRST NaN of the slice wins, with its exact bits); a NaN element replaces a non-NaN accumulator; otherwise the compare is
// strict, so the earlier element keeps a tie (and the first zero of {+0, -0}). NaN is tested as x != x. The same graph merges
// two partials, `lower` holding the earlier positions for a contiguous association. For an integer / BOOL compute type
// ne(x, x) is constantly false, so the graph is exactly sdMax / sdMin.
Expr nanFirstExtreme(Expr acc, Expr m, bool greater) {
  const Expr beats = greater ? (m > acc) : (m < acc);
  return select(ne(acc, acc), acc, select(logicalOr(ne(m, m), beats), m, acc));
}

// The monoid's update of `acc` with `m` (DECLARE_REDUCE_OP's update: Sum,
// Prod, Max and Min). `mapMaterialized` (ReducePass::mapMaterialized's own
// doc) routes a SUM update through kernelspec::materializedSum instead of a
// plain operator+ when native's own reference folds an already-materialized
// array (a separate multiply kernel's output), not a fused product --
// materializedSum tags the resulting node noContraction = true, which every
// lane's own fma-walk honors ahead of its own contraction policy.
// `nanFirst` (ReducePass::nanFirst) selects the ADR-0182 MAX/MIN update.
Expr reduceUpdate(ReduceMonoid monoid, Expr acc, Expr m, bool mapMaterialized, bool nanFirst) {
  switch (monoid) {
    case ReduceMonoid::SUM: return mapMaterialized ? materializedSum(acc, m) : (acc + m);
    case ReduceMonoid::PROD: return acc * m;
    case ReduceMonoid::MAX: return nanFirst ? nanFirstExtreme(acc, m, true) : sdMax(m, acc);
    case ReduceMonoid::MIN: return nanFirst ? nanFirstExtreme(acc, m, false) : sdMin(m, acc);
    case ReduceMonoid::MOMENTS:
      THROW_EXCEPTION("kernelspec: a MOMENTS pass has no single acc (+) map(element) update -- its accumulator is "
                       "the pair (mean, M2); callers fold it with momentsStepMean/momentsStepM2 (one element) or "
                       "merge it with momentsMergeMean/momentsMergeM2 (two partials), never reduceUpdate");
      return acc;
    case ReduceMonoid::ONLINE_SOFTMAX:
      THROW_EXCEPTION("kernelspec: an ONLINE_SOFTMAX pass has no single acc (+) map(element) update -- its "
                       "accumulator is the pair (max, mass); callers fold one element through the sequential "
                       "onlineSoftmaxFrame/onlineSoftmaxBlend chain (KernelTemplates.h onlineSoftmaxPassGraphs) or "
                       "merge two partials with onlineSoftmaxMergeMax/onlineSoftmaxMergeMass, never reduceUpdate");
      return acc;
    default: THROW_EXCEPTION("kernelspec: an index monoid folds positions, not values"); return acc;
  }
}

// SummaryStatsVariance / SummaryStatsStandardDeviation (reduce_variance,
// reduce_stdev, the legacy STATS rows and reduce_moments): one MOMENTS pass,
// native's own online (n, mean, M2) association -- see ReduceMonoid::MOMENTS
// and momentsUpdateMean/momentsUpdateM2's doc comments. Slot 0 (the pass's
// own accumulator) is n, folded as an ordinary SUM-of-1s pass; slots 1 and 2
// (its extras) are mean and M2, coupled to slot 0 and to each other through
// KernelTemplates.h's momentsPassGraphs(). All three start at the identity
// SummaryStatsData::initialize() gives n = mean = M2: 0.0.
ReduceProgram momentsVarianceProgram(bool standardDeviation) {
  ReduceProgram program;
  program.passes.push_back(momentsPass(momentsFinalize(standardDeviation)));
  return program;
}

// reduce_logsumexp: pass 1 computes the raw NaN-first max m = max(x) (starting at -inf);
// pass 2 shifts by finite m (or 0 when m is non-finite) for expEquation(x - shift), then
// returns m directly whenever m is non-finite (-inf -> -inf, +inf -> +inf, NaN -> NaN) and
// log(sum(sd_exp(x - m))) + m when m is finite. An empty slice (count == 0) returns -inf.
ReduceProgram logSumExpProgram() {
  ReduceProgram program;
  const double inf = std::numeric_limits<double>::infinity();
  program.passes.push_back(reducePass(ReduceMonoid::MAX, -inf, exprGraphOf([](ExprGraph& g) { return g.input(0); }),
                                exprGraphOf([](ExprGraph& g) { return g.input(0); })));
  // The native op calls reduce::Max, which is NaN-first under ADR-0182: the shift pass folds the same way.
  program.passes.back().nanFirst = true;
  program.passes.push_back(reducePass(ReduceMonoid::SUM, 0.0,
                                exprGraphOf([inf](ExprGraph& g) {
                                  auto m = g.input(1);
                                  auto shift = select(abs(m) < inf, m, g.c(0.0));
                                  return expEquation(storageRound(g.input(0) - shift));
                                }),
                                exprGraphOf([inf](ExprGraph& g) {
                                  auto m = g.input(2);
                                  auto logSum = storageRound(logEquation(storageRound(g.input(0))));
                                  auto finiteRes = storageRound(logSum + m);
                                  return select(g.input(1) < 0.5, g.c(-inf), select(abs(m) < inf, finiteRes, m));
                                })));
  return program;
}

// The index monoid an index expansion folds. FIRST_MATCH/LAST_MATCH are not
// index expansions any more (matchPositionProgram below folds them as plain
// MIN/MAX passes over a mapped position instead), so they are not cases here.
ReduceMonoid indexExpansionMonoid(ReduceExpansion expansion) {
  switch (expansion) {
    case ReduceExpansion::ARGMAX: return ReduceMonoid::ARGMAX;
    case ReduceExpansion::ARGMIN: return ReduceMonoid::ARGMIN;
    default: THROW_EXCEPTION("kernelspec: not an index expansion"); return ReduceMonoid::ARGMAX;
  }
}

// One index pass over the row's indexMap (the element itself when empty):
// argmax / argmin's first extreme, argamax / argamin's over |x|. The position
// is tracked by the generic fold (KernelTemplates.h foldStart / foldStep /
// foldMerge through indexPickOf), not by the finalize graph.
ReduceProgram indexProgram(const KernelSpec& row) {
  ReduceProgram program;
  const ExprGraph& rowMap = row.reduceArgs.indexMap;
  ExprGraph mapGraph = rowMap.empty() ? exprGraphOf([](ExprGraph& g) { return g.input(0); }) : rowMap;
  program.passes.push_back(reducePass(indexExpansionMonoid(row.reduceArgs.expansion), 0.0, std::move(mapGraph),
                                      exprGraphOf([](ExprGraph& g) { return g.input(0); })));
  return program;
}

// FirstIndex/LastIndex's central expansion (ReduceContract.h's doc comment on ReduceMonoid::FIRST_MATCH/
// LAST_MATCH): a plain MIN/MAX pass over a map built from the row's own condition
// (row.reduceArgs.indexMap, the SAME 0/1 predicate indexProgram's index-monoid form above reads) combined
// with ExprOp::REDUCE_POSITION. FIRST_MATCH is MIN over select(cond <= 0, +inf, position); LAST_MATCH is
// MAX over select(cond <= 0, -inf, position). Each pass starts at its monoid's own mathematical identity
// (+inf for MIN, -inf for MAX -- reduceMonoidIdentity, matched exactly so admitPasses's identityStart
// stays true and no extra merge-with-start step runs), so an empty slice (nothing folds at all) and a
// non-empty slice with no match (every element maps to the same sentinel) both leave the accumulator at
// that same sentinel; either finalize remaps it to -1, the shared "no match" answer this row's contract
// (ReduceContract.h above) and the old index-pair fold both already give. This retires FIRST_MATCH/
// LAST_MATCH's dependence on indexExpansionMonoid's (value, position) index-pair fold (indexProgram
// above, indexPickOf's first-extreme tie-break), which only an EXPAND lane's own per-element loop can
// thread: a lane that presents a reduction whole and emits a native MIN/MAX reduce primitive (every
// REDUCE lane maps MIN/MAX; no lane has a native first/last-match primitive) can now admit these two rows
// too, once it maps the one REDUCE_POSITION leaf -- never a per-lane re-implementation of the match
// semantics, only this one shared map/finalize pair.
//
// Every CONST_F literal this pairs directly with the INT64 position carrier -- the map's own
// sentinel beside REDUCE_POSITION, the finalize's threshold the folded accumulator compares
// against, and the finalize's -1 no-match result selected against that accumulator -- is tagged here, once, with ExprGraph::markPositionCarrierConst (KernelExpr.h). That
// is the ONLY place this pairing's type is ever decided (ReduceContract.h's
// positionCarrierConstantBits reads the tag back): every lane's own CONST_F statement renders the
// tagged literal at the position carrier's own INT64 width directly, so no lane's SELECT/CMP_*
// statement ever sees a width mismatch to detect or re-derive.
ReduceProgram matchPositionProgram(const KernelSpec& row) {
  ReduceProgram program;
  const ExprGraph& rowMap = row.reduceArgs.indexMap;
  const ExprGraph condGraph = rowMap.empty() ? exprGraphOf([](ExprGraph& g) { return g.input(0); }) : rowMap;
  const bool first = row.reduceArgs.expansion == ReduceExpansion::FIRST_MATCH;
  const ReduceMonoid monoid = first ? ReduceMonoid::MIN : ReduceMonoid::MAX;
  const double sentinel = reduceMonoidIdentity(monoid);
  ExprGraph map = exprGraphOf([&](ExprGraph& g) {
    const Expr cond = copySubtreeInto(g, condGraph, condGraph.rootIndex(), {0});
    const Expr sentinelConst = g.c(sentinel);
    g.markPositionCarrierConst(sentinelConst);
    // The predicate is 0 or 1, tested against an exact 0: a fractional threshold renders
    // truncated at an INTEGRAL compute type (0.5 -> 0), so every element would match.
    return select(cond <= 0.0, sentinelConst, g.reducePosition());
  });
  ExprGraph finalize = exprGraphOf([first](ExprGraph& g) {
    const Expr threshold = g.c(first ? std::numeric_limits<double>::infinity() : 0.0);
    g.markPositionCarrierConst(threshold);
    const Expr noMatch = g.c(-1.0);
    g.markPositionCarrierConst(noMatch);
    const Expr matched = first ? g.input(0) < threshold : g.input(0) >= threshold;
    return select(matched, g.input(0), noMatch);
  });
  ReducePass pass = reducePass(monoid, sentinel, std::move(map), std::move(finalize));
  pass.needsReducePosition = true;
  program.passes.push_back(std::move(pass));
  return program;
}

}  // namespace

ExprGraph reduceStepOf(ReduceMonoid monoid, const ExprGraph& map, int mySlot, int totalSlots, bool mapMaterialized,
                       bool nanFirst) {
  ExprGraph g;
  std::vector<Expr> state(static_cast<size_t>(totalSlots));
  for (int i = 0; i < totalSlots; ++i) state[static_cast<size_t>(i)] = g.input(i);
  const Expr acc = state[static_cast<size_t>(mySlot)];
  // The map's streams and earlier values follow the whole state tuple,
  // whatever their count -- this shift is arity-generic, so a multi-stream
  // map (or an extra's own map) needs no change here.
  std::vector<int32_t> shifted(static_cast<size_t>(map.inputArity()));
  for (size_t i = 0; i < shifted.size(); ++i) shifted[i] = static_cast<int32_t>(i) + totalSlots;
  const Expr m = copySubtreeInto(g, map, map.rootIndex(), shifted);
  g.setRoot(reduceUpdate(monoid, acc, m, mapMaterialized, nanFirst));
  return g;
}

ExprGraph reduceStepOf(ReduceMonoid monoid, const ExprGraph& map) { return reduceStepOf(monoid, map, 0, 1); }

ExprGraph reduceStepOf(const ReducePass& pass) {
  return reduceStepOf(pass.monoid, pass.map, 0, 1, pass.mapMaterialized, pass.nanFirst);
}

ExprGraph reduceMergeOf(ReduceMonoid monoid, int mySlot, int totalSlots, bool nanFirst) {
  ExprGraph g;
  std::vector<Expr> lower(static_cast<size_t>(totalSlots)), upper(static_cast<size_t>(totalSlots));
  for (int i = 0; i < totalSlots; ++i) lower[static_cast<size_t>(i)] = g.input(i);
  for (int i = 0; i < totalSlots; ++i) upper[static_cast<size_t>(i)] = g.input(totalSlots + i);
  // Never materialized: lower/upper are opaque accumulator leaves here, not a
  // reconstructed map subtree, so no MUL is ever visible to a fma-walk at a
  // merge node regardless -- passing false keeps that explicit rather than
  // relying on the absence of a product to make it moot.
  g.setRoot(reduceUpdate(monoid, lower[static_cast<size_t>(mySlot)], upper[static_cast<size_t>(mySlot)], false, nanFirst));
  return g;
}

ExprGraph reduceMergeOf(ReduceMonoid monoid) { return reduceMergeOf(monoid, 0, 1); }

// MOMENTS (see ReduceContract.h's doc comment on ReduceMonoid::MOMENTS and on
// momentsUpdateMean/momentsUpdateM2 below for the exact native source and the
// short circuits' semantics). nx/ny are Expr -- FoldState a caller reads off
// whichever positions its own graph's INPUT convention binds them to -- so
// update()'s x.n == 0 / y.n == 0 branches are runtime select()s here: the
// discarded branch's own general-formula value (0 * inf / 0 at an
// identity-start leaf merged against an Inf/NaN operand) never reaches the
// result, so this stays exact while still handling a lane whose real folded
// element count is only known once the fold runs (an EXPAND geometry's
// padded tail, admitGeometry's PassGeometry::padded).
Expr momentsUpdateMean(Expr nx, Expr xMean, Expr ny, Expr yMean) {
  const Expr delta = yMean - xMean;
  // x.mean + delta * y.n / n, native's own left-to-right grouping.
  const Expr merged = xMean + delta * ny / (nx + ny);
  return select(logicalAnd(nx >= 0.5, ny < 0.5), xMean,
         select(logicalAnd(nx < 0.5, ny >= 0.5), yMean, merged));
}

Expr momentsUpdateM2(Expr nx, Expr xMean, Expr xM2, Expr ny, Expr yMean, Expr yM2) {
  const Expr delta = yMean - xMean;
  // (x.M2 + y.M2) first, left to right, then += delta * delta * x.n * y.n / n
  // -- native's own statement order and left-associated product/division
  // chain, reproduced term for term so no rounding step is reordered.
  const Expr merged = (xM2 + yM2) + delta * delta * nx * ny / (nx + ny);
  return select(logicalAnd(nx >= 0.5, ny < 0.5), xM2,
         select(logicalAnd(nx < 0.5, ny >= 0.5), yM2, merged));
}

namespace {
// softmaxExp for the two ONLINE_SOFTMAX merge functions below -- the same
// one-line ExprGraphLane extension AttentionBpTemplates.h's
// AttentionBpSoftmaxExprLane already adds for attention's backward lane.
// ONLINE_SOFTMAX is lane-generic (softmax/log_softmax/logsumexp rows besides
// attention; see ReduceContract.h's doc comment on the monoid), so this gets
// its own copy here rather than this central REDUCE file reaching into an
// attention-named header for it. No separate CLAMP branch: a REDUCE
// tree-merge's exponent argument is always <= 0 (rescaling the smaller side
// toward whichever max wins), so the extra ±88 clamp sdExp applies for a
// CUDA+DOUBLE accumulator (AttentionBpSoftmaxExprLane's own clampExp split)
// never changes the result here and is not replicated. The FAST_EXP-vs-EXP
// choice below is a separate, orthogonal decision (hardware fast exp vs exact
// exp, independent of any clamp) and applies here exactly as it does there.
struct OnlineSoftmaxExprLane : ExprGraphLane {
  explicit OnlineSoftmaxExprLane(ExprGraph& graph) : ExprGraphLane{graph} {}
  // FAST_EXP exactly when the native build itself uses the fast softmax
  // exponential (kernelspec::softmaxUsesFastExp, OnlineSoftmaxTemplates.h) --
  // matches FlashAttentionHelper.cu's flashExp<AccT>/sd_fast_exp contract, which
  // this REDUCE path's native CUDA execution shares (this file's own doc
  // comment: "the SAME shared templates native's fusedGQADecodeKernel calls").
  Expr softmaxExp(Expr x) const {
    return sd::kernelspec::softmaxUsesFastExp() ? sd::kernelspec::fastExp(x) : sd::kernelspec::exp(x);
  }
};
}  // namespace

// ONLINE_SOFTMAX (see ReduceContract.h's doc comment on ReduceMonoid::
// ONLINE_SOFTMAX). OnlineSoftmaxTemplates.h's onlineSoftmaxFrame/
// onlineSoftmaxBlend fold strictly sequentially -- one running (max, mass)
// accumulator absorbing one freshly-computed tile, so only the accumulator
// side is ever rescaled (the tile's own mass is already computed against the
// tile's own max before the blend). A REDUCE tree-merge instead combines two
// already-complete, independent partials symmetrically, so both sides must
// rescale toward whichever max wins. Both functions below are built by
// calling the SAME shared templates native's fusedGQADecodeKernel calls
// (kernelspec::softmaxRowMax, kernelspec::onlineSoftmaxFrame), never a
// restatement of their algebra, so any change to either stays single-
// sourced.
Expr onlineSoftmaxMergeMax(Expr xMax, Expr yMax) {
  const OnlineSoftmaxExprLane lane{*xMax.graph()};
  return softmaxRowMax(lane, xMax, yMax);
}

// onlineSoftmaxFrame's own `rescale` field is exactly this ratio (its
// runningMax/tileMax are this function's side/newMax): exp(side - newMax),
// except when `side` is still the masked score (-inf, nothing folded into it
// yet) or already equals newMax, where it is the literal 1.0 -- the same
// guard that keeps a sequential fold's own rescale from ever evaluating
// exp(-inf - -inf) = NaN when every key folded so far is masked. Reusing the
// frame here (rather than reproducing just that guard) means a merge and a
// sequential fold that both rescale `side` toward the same `newMax` compute
// bit-identical factors.
Expr onlineSoftmaxRescaleToward(Expr side, Expr newMax) {
  const OnlineSoftmaxExprLane lane{*side.graph()};
  return onlineSoftmaxFrame(lane, side, lane.constant(0.0), newMax).rescale;
}

// mergedMass = xMass * rescale(xMax -> newMax) + yMass * rescale(yMax ->
// newMax) -- the symmetric, commutative, associative combination of two
// complete (max, mass) partials that a REDUCE tree-merge needs. Native never
// runs this exact call (fusedGQADecodeKernel folds sequentially through
// onlineSoftmaxFrame/onlineSoftmaxBlend, never pairwise-merges two complete
// partials), but it is the unique generalization of that sequential fold to
// a commutative merge: setting yMass = 0 and yMax = -inf (an empty/identity
// partial) reduces this exactly to rescaling xMass toward max(xMax, -inf) ==
// xMax, i.e. a no-op, matching onlineSoftmaxFrame's own "nothing new yet"
// case.
//
// Both xFrame.mass and yFrame.mass are themselves products (a running/tile
// mass times its own rescale factor), so their sum is the two-product shape
// FmaSumContraction.cpp's admitFmaSum declines on a CONTRACT_ONE_PRODUCT lane
// (none is declared today; every lane is SEPARATE) without an explicit boundary -- the same shape
// rms_norm_bp's dx states (NormContract.cpp's rmsNormBpProgram). Native's own
// sequential fold (FlashAttentionHelper.cu's fusedGQADecodeKernel, every
// variant) never evaluates this two-product shape at all: Step 3 rescales the
// OLD running mass alone (one product) and stores it through a __syncthreads
// round-trip -- a real materialization boundary, not a compiler --fmad
// choice -- before Step 4's blend adds the tile's own mass (already a plain
// SUM of per-key weights, no further multiply) on top of that reloaded,
// already-rounded value. This call's single-element STEP use (slot 1's
// isMass branch, onlineSoftmaxPassGraphs below) reproduces that exact
// boundary: yMass is always 0.0/1.0 (`live`) there, so yFrame.mass is bit-
// identical to native's plain softmaxWeight either way (1 times a value is
// that value, exactly, in every IEEE case; 0 times it is exactly 0), and
// materializedSum's single rounding of the two already-complete products
// reproduces native's round(globalSum_old * rescale) folded into a
// subsequent plain add bit-for-bit. This call's parallel MERGE use (two
// genuine, already-accumulated partials, not a single live-weighted element)
// has no native call to match bit-for-bit -- materializedSum is this row's
// own stated, deterministic authority for that case, exactly as
// rmsNormBpProgram states one for dx with no per-lane vendor latitude either.
Expr onlineSoftmaxMergeMass(Expr xMax, Expr xMass, Expr yMax, Expr yMass) {
  const Expr newMax = onlineSoftmaxMergeMax(xMax, yMax);
  const OnlineSoftmaxExprLane lane{*xMax.graph()};
  const auto xFrame = onlineSoftmaxFrame(lane, xMax, xMass, newMax);
  const auto yFrame = onlineSoftmaxFrame(lane, yMax, yMass, newMax);
  return materializedSum(xFrame.mass, yFrame.mass);
}

Expr momentsVariance(ExprGraph& g, const Expr& n, const Expr& mean, const Expr& m2, const Expr& biasCorrected) {
  const double inf = std::numeric_limits<double>::infinity();
  // A direct port of SummaryStatsData::variance() / varianceBiasCorrected():
  // n == 0 -> NaN (checked first, so it wins even though n == 0 also
  // satisfies n <= 1 below); mean not finite -> NaN regardless of n (an
  // Inf/NaN element was folded); n <= 1 -> the literal 0.0 (M2 is exactly
  // 0.0 there unless the non-finite-mean branch above already caught it,
  // so returning the literal changes no bit versus M2 / divisor); else
  // M2 / divisor. Both NaNs are built by an actual 0.0 / 0.0, never a
  // literal CONST_F NaN -- KernelExpr.cpp's validate() rejects a NaN
  // constant outright.
  const Expr zeroOverZero = g.c(0.0) / g.c(0.0);
  auto varianceOver = [&](const Expr& divisor) {
    return select(n < 0.5, zeroOverZero,
                  select(abs(mean) < inf, select(n < 1.5, g.c(0.0), m2 / divisor), zeroOverZero));
  };
  const Expr variance = varianceOver(n);         // SummaryStatsData::variance()
  const Expr varianceBC = varianceOver(n - 1.0);  // ::varianceBiasCorrected()
  // SummaryStatsVariance::getValue: ret = (Z) varianceBiasCorrected(); ret
  // < 0 falls back to variance(); else ret stands. Not bias-corrected:
  // variance() directly -- no ret, no fallback.
  const Expr ret = storageRound(varianceBC);
  const Expr biasedResult = select(ret < 0.0, variance, ret);
  return select(biasCorrected > 0.5, biasedResult, variance);
}

ExprGraph momentsFinalize(bool standardDeviation) {
  return exprGraphOf([standardDeviation](ExprGraph& g) {
    // INPUT(0), the MOMENTS pass's own slot 0 (n again), is deliberately
    // unread: INPUT(1) below is the geometry count, the same value once
    // every real element has been folded, and referencing INPUT(1..3) here
    // already fixes this graph's arity at 4 (inputArity() is the highest
    // INPUT index any node in the graph references, plus one), so INPUT(0)
    // needs no throwaway read of its own to reserve its position.
    const Expr value = momentsVariance(g, g.input(1), g.input(2), g.input(3), g.scalarParam(0));
    if (!standardDeviation) return value;
    // SummaryStatsStandardDeviation::getValue: sd_sqrt<double, Z> of ret when
    // the bias-corrected ret stood, else of variance(). sd_sqrt<X, Z>
    // (templatemath.h) evaluates in math_eval_t<double, Z> = double and rounds
    // the root to Z once: variance() is rooted unrounded, while ret is already
    // a Z (getValue's own cast), whose root taken in double and stored as Z
    // equals Z's correctly rounded root (double's 53 bits >= 2p + 2 for every
    // float storage Z).
    return sqrt(value);
  });
}

// Pattern-matches combine = acc (+) m: acc + m, acc * m, or the native max /
// min update sd_max(m, acc) = select(m > acc, m, acc), which keeps the
// accumulator for a NaN element. Shared by a triple's primary combine and
// each of its extras (reduce3Pair, ADR-0141 extension) -- every one of them
// uses the same INPUT(0) = accumulator convention and the same three shapes.
// Returns the monoid and the "mapped" subtree root; mapped < 0 means no shape
// matched (or the mapped subtree still reads the accumulator), with `error`
// set to the same message reduceProgramOfTriple has always returned.
struct DecodedCombine {
  ReduceMonoid monoid = ReduceMonoid::SUM;
  int32_t mapped = -1;
  // True when the combine was the sdMax / sdMin select(gt/lt) idiom: the value MAX/MIN rows (reduce_max / reduce_min /
  // reduce_amax / reduce_amin / reduce_norm_max) declare it, and their native ops follow ADR-0182's NaN-first rule, so the
  // decoded pass carries ReducePass::nanFirst. The direct MAX/MIN node (reduce_bool predicate rows) and the boolean fold
  // idiom stay false.
  bool selectIdiom = false;
  std::string error;
};

// `combine` is mutated in place for the boolean-fold branch below, which
// synthesizes one new SELECT node from pieces that already exist in the
// graph (copySubtree only ever replays an *existing* index, so a pattern
// whose "mapped" value isn't already one native node has nowhere else to
// come from). Every local that survives past the mutating `ternary()` call
// is captured by value first -- `combine.nodes()` is a reference into a
// vector that call can reallocate, so holding onto `root`/`compare`/`nodes`
// across it would dangle.
DecodedCombine decodeCombineMonoid(ExprGraph& combine) {
  DecodedCombine out;
  const auto& nodes = combine.nodes();
  const ExprNode& root = nodes[static_cast<size_t>(combine.rootIndex())];
  auto isAccumulator = [&nodes](int32_t i) {
    return i >= 0 && nodes[static_cast<size_t>(i)].op == ExprOp::INPUT && nodes[static_cast<size_t>(i)].index == 0;
  };
  switch (root.op) {
    case ExprOp::ADD:
    case ExprOp::MUL:
      out.mapped = isAccumulator(root.a) ? root.b : isAccumulator(root.b) ? root.a : -1;
      out.monoid = root.op == ExprOp::ADD ? ReduceMonoid::SUM : ReduceMonoid::PROD;
      break;
    // Native MAX/MIN. sdMax/sdMin are the select(gt/lt) idiom and are recognized
    // through the SELECT case below; the reduce_bool predicate rows (and any row
    // that wants the backend's own max/min primitive rather than a compare+select)
    // compose the MIN/MAX node directly, which folds exactly as PROD folds for AND
    // in a {0,1} carrier. Omitting these left every reduce_bool row's combine
    // unrecognizable, which failed builtin registration for the whole catalog.
    case ExprOp::MAX:
    case ExprOp::MIN:
      out.mapped = isAccumulator(root.a) ? root.b : isAccumulator(root.b) ? root.a : -1;
      out.monoid = root.op == ExprOp::MAX ? ReduceMonoid::MAX : ReduceMonoid::MIN;
      break;
    case ExprOp::SELECT: {
      const ExprNode& compare = nodes[static_cast<size_t>(root.a)];
      if ((compare.op == ExprOp::CMP_GT || compare.op == ExprOp::CMP_LT) && compare.a == root.b &&
          compare.b == root.c && isAccumulator(root.c)) {
        out.mapped = root.b;
        out.monoid = compare.op == ExprOp::CMP_GT ? ReduceMonoid::MAX : ReduceMonoid::MIN;
        out.selectIdiom = true;
      } else if (compare.op == ExprOp::AND || compare.op == ExprOp::OR) {
        // Boolean fold idiom native's All/Any-family reduce_bool rows use:
        // select(logicalAnd(a, b), T, F) or select(logicalOr(a, b), T, F)
        // where exactly one of a/b reads the accumulator (the "is the
        // accumulator truthy" leg) and the other -- `cond` -- is the
        // per-element predicate. This is a provable fold given the standing
        // invariant that this accumulator only ever holds exactly T or F
        // (its init is one, and every application of this same select
        // produces the other): with the acc leg true (acc == T),
        // AND(true, cond) == cond, matching PROD-fold(T=1, select(cond,T,F));
        // with the acc leg false (acc == F), AND(false, cond) == false ==
        // F's own branch, matching PROD-fold(F=0, anything) == F. OR/MAX is
        // the same proof with T and F's roles swapped (OR's identity is
        // MAX's F=0, AND's is PROD's T=1). Both proofs need T/F to be
        // exactly {1.0, 0.0} -- checked below, never assumed.
        const bool isAnd = compare.op == ExprOp::AND;
        const bool aReadsAcc = subtreeReads(combine, compare.a, 0);
        const bool bReadsAcc = subtreeReads(combine, compare.b, 0);
        const ExprNode& t = nodes[static_cast<size_t>(root.b)];
        const ExprNode& f = nodes[static_cast<size_t>(root.c)];
        const bool boolDomain = t.op == ExprOp::CONST_F && f.op == ExprOp::CONST_F && t.f == 1.0 && f.f == 0.0;
        if (aReadsAcc != bReadsAcc && boolDomain) {
          const int32_t condIdx = aReadsAcc ? compare.b : compare.a;
          const int32_t trueIdx = root.b;
          const int32_t falseIdx = root.c;
          const int32_t newIdx =
              combine.ternary(ExprOp::SELECT, Expr(&combine, condIdx), Expr(&combine, trueIdx),
                               Expr(&combine, falseIdx))
                  .index();
          out.mapped = newIdx;
          out.monoid = isAnd ? ReduceMonoid::PROD : ReduceMonoid::MAX;
        }
      }
      break;
    }
    default: break;
  }
  if (out.mapped < 0 || subtreeReads(combine, out.mapped, 0)) {
    out.mapped = -1;
    out.error = "the combine is not acc + m, acc * m, sdMax(m, acc), sdMin(m, acc), or a boolean "
                "select(logicalAnd/logicalOr(acc, m), 1.0, 0.0) fold of a mapped element m";
  }
  return out;
}

ReduceProgram reduceProgramOfTriple(const ReductionTripleSpec& triple) {
  ReduceProgram program;
  if (!triple.present) {
    program.error = "the row has no reduction triple";
    return program;
  }
  // combine's INPUT(0) = accumulator, INPUT(1..dataStreams) = one element per
  // bound data stream (dataStreams == 1 for every row but REDUCE3, whose two
  // coequal streams are x and y). The extracted map subgraph renumbers those
  // to its own INPUT(0..dataStreams-1); the accumulator leaf never survives
  // into the map (decodeCombineMonoid's subtreeReads check rejects a combine
  // whose mapped subtree still reads it), so it maps to the sentinel -1.
  const int32_t streams = triple.dataStreams;
  std::vector<int32_t> remap(static_cast<size_t>(streams) + 1, -1);
  for (int32_t s = 0; s < streams; ++s) remap[static_cast<size_t>(s) + 1] = s;

  // decodeCombineMonoid mutates its argument (the boolean-fold branch above
  // appends one node), so it gets a private copy -- triple.combine is never
  // touched, and copySubtree below replays out of this same mutated copy so
  // the synthesized node is there to find.
  ExprGraph combine = triple.combine;
  const DecodedCombine decoded = decodeCombineMonoid(combine);
  if (decoded.mapped < 0) {
    program.error = decoded.error;
    return program;
  }
  const ExprNode& init = triple.init.nodes()[static_cast<size_t>(triple.init.rootIndex())];
  if (init.op != ExprOp::CONST_F) {
    program.error = "the init is not a constant";
    return program;
  }
  ReducePass pass =
      reducePass(decoded.monoid, init.f, copySubtree(combine, decoded.mapped, remap), triple.finalize);
  // ADR-0182: the select(gt/lt) MAX/MIN idiom of a value reduce row folds NaN-first. Extras never carry the flag.
  pass.nanFirst = decoded.selectIdiom;
  // Extras (reduce3Pair): additional accumulators folded in the same sweep as
  // the primary combine above, decoded by the identical pattern match and the
  // identical stream remap -- CosineSimilarity/CosineDistance's sum(x*x) and
  // sum(y*y) beside the primary sum(x*y); JaccardDistance's max(x,y) beside
  // the primary min(x,y).
  for (const auto& extraSpec : triple.extras) {
    if (!extraSpec.present) continue;
    ExprGraph extraCombine = extraSpec.combine;
    const DecodedCombine extraDecoded = decodeCombineMonoid(extraCombine);
    const size_t e = pass.extras.size();
    if (extraDecoded.mapped < 0) {
      program.error = "extras[" + std::to_string(e) + "]: " + extraDecoded.error;
      return program;
    }
    const ExprNode& extraInit = extraSpec.init.nodes()[static_cast<size_t>(extraSpec.init.rootIndex())];
    if (extraInit.op != ExprOp::CONST_F) {
      program.error = "extras[" + std::to_string(e) + "]: the init is not a constant";
      return program;
    }
    ReduceExtra extra;
    extra.monoid = extraDecoded.monoid;
    extra.start = extraInit.f;
    extra.map = copySubtree(extraCombine, extraDecoded.mapped, remap);
    pass.extras.push_back(std::move(extra));
  }
  program.passes.push_back(std::move(pass));
  return program;
}

ReduceProgram reduceProgramOf(const KernelSpec& row) {
  if (!row.reduceOutputRows.empty()) {
    ReduceProgram program;
    program.error = row.name + " is a multi-output reduction row (reduceOutputRows); each output has its own "
                                "program through the named member row -- resolve it and call reduceProgramOf "
                                "on the member, or use describeReduceOutputContract";
    return program;
  }
  switch (row.reduceArgs.expansion) {
    case ReduceExpansion::NONE: break;
    case ReduceExpansion::VARIANCE: return momentsVarianceProgram(false);
    case ReduceExpansion::STANDARD_DEVIATION: return momentsVarianceProgram(true);
    case ReduceExpansion::LOG_SUM_EXP: return logSumExpProgram();
    case ReduceExpansion::ARGMAX:
    case ReduceExpansion::ARGMIN: return indexProgram(row);
    case ReduceExpansion::FIRST_MATCH:
    case ReduceExpansion::LAST_MATCH: return matchPositionProgram(row);
  }
  if (row.reduction.present) {
    ReduceProgram program = reduceProgramOfTriple(row.reduction);
    // A count compares in the row's compute type and counts in INT64: its map yields the INT64 position carrier
    // (KernelSpecOpTable.cpp's countIndicator; a sum of such indicators stays one), so its fold, merge and finalize
    // run in the position region (needsReducePosition), exactly as FIRST_MATCH's do. That is a fact of the map, not
    // of a legacy family: a declarable that counts in sd::LongType (bits_hamming_distance) reaches it the same way.
    // A LEGACY_REDUCE_LONG row always counts, so its map must yield the carrier.
    if (program.ok()) {
      for (ReducePass& pass : program.passes) {
        const ExprWalkPlan walk = planExprWalk(pass.map);
        const size_t root = static_cast<size_t>(pass.map.rootIndex());
        const bool carrier = walk.ok() && root < walk.positionValue.size() && walk.positionValue[root] != 0 &&
                             walk.nodeType.at(root) == DataType::INT64;
        if (!carrier) {
          if (row.legacyFamily != graph::LEGACY_REDUCE_LONG) continue;
          program.error = row.name + " counts, but its map does not yield the INT64 position carrier "
                                     "(tag the indicator's 1 / 0 with markPositionCarrierConst)";
          return program;
        }
        pass.needsReducePosition = true;
      }
    }
    return program;
  }
  ReduceProgram program;
  program.error = row.name + " has no reduction triple or expansion";
  return program;
}

namespace {

// SUM -> MAX, PROD -> MIN under a BOOL accumulator; every other monoid
// (MAX, MIN, ARGMAX, ARGMIN, MOMENTS) is unchanged. See ReduceContract.h's
// doc comment on the contract-taking reduceProgramOf overload.
ReduceMonoid resolveBoolAccumulatorMonoid(ReduceMonoid m) {
  switch (m) {
    case ReduceMonoid::SUM: return ReduceMonoid::MAX;
    case ReduceMonoid::PROD: return ReduceMonoid::MIN;
    default: return m;
  }
}

// Resolves one pass's (or extra's) monoid/start in place for a BOOL
// accumulator. Returns a non-empty error, and leaves monoid/start untouched,
// when a SUM/PROD pass's start is not already that monoid's identity (no
// such row exists today, so this is a truthful program error, never actually
// reached). A monoid resolveBoolAccumulatorMonoid leaves unchanged (MAX,
// MIN, ARGMAX, ARGMIN, MOMENTS) never calls reduceMonoidIdentity here, so an
// index or MOMENTS pass is untouched without needing its own carve-out --
// reduceMonoidIdentity throws for MOMENTS and has no meaning for an index
// monoid, and both are skipped by the `resolved == monoid` check below.
std::string resolveBoolAccumulatorMonoidStart(ReduceMonoid& monoid, double& start) {
  const ReduceMonoid resolved = resolveBoolAccumulatorMonoid(monoid);
  if (resolved == monoid) return "";
  if (start != reduceMonoidIdentity(monoid)) {
    return std::string("a BOOL-accumulator ") + reduceMonoidName(monoid) + " pass starts at " +
           std::to_string(start) + ", not its identity (" + std::to_string(reduceMonoidIdentity(monoid)) +
           ") -- reduceProgramOf(contract) only rewrites an identity start to the resolved monoid's";
  }
  start = reduceMonoidIdentity(resolved);
  monoid = resolved;
  return "";
}

}  // namespace

DataType reduceAmbientCompute(const ReduceContract& contract) {
  // A BOOL fold carrier over a non-BOOL input (a predicate fold): the map phase evaluates the
  // predicate on the input's own value, in the one accumulator-property source's compute type for
  // it (ADR-0166: narrow integers widen by signedness, HALF/BF16/FP8 to FLOAT32, DOUBLE stays).
  if (contract.accumulatorType == DataType::BOOL && contract.inputType != DataType::BOOL)
    return DataTypeUtils::accumulatorType(contract.inputType);
  return contract.accumulatorType;
}

ReduceProgram reduceProgramOf(const ReduceContract& contract) {
  ReduceProgram program = reduceProgramOf(*contract.row);
  if (!program.ok() || contract.accumulatorType != DataType::BOOL) return program;
  for (size_t p = 0; p < program.passes.size(); ++p) {
    ReducePass& pass = program.passes[p];
    // A position pass (an index monoid's, or a needsReducePosition pass's --
    // FirstIndex/LastIndex, and a count's SUM over BOOL storage) folds in the
    // INT64 position region, never in the BOOL accumulator: its monoid stays
    // (a count is a SUM, not an OR) and its finalize is the INT64 answer
    // itself, never a truth value -- exactly what admitPasses admits it as.
    if (reduceMonoidIsIndex(pass.monoid) || pass.needsReducePosition) continue;
    std::string illegal = resolveBoolAccumulatorMonoidStart(pass.monoid, pass.start);
    if (!illegal.empty()) {
      program.error = contract.row->name + ": " + illegal;
      return program;
    }
    for (ReduceExtra& extra : pass.extras) {
      illegal = resolveBoolAccumulatorMonoidStart(extra.monoid, extra.start);
      if (!illegal.empty()) {
        program.error = contract.row->name + ": " + illegal;
        return program;
      }
    }
    // A BOOL-accumulator fold's plain (non reduce_bool-family) finalize is
    // still whatever reduceProgramOf(row) built for a numeric accumulator --
    // for a row with no finalize of its own, a bare INPUT(0) passthrough,
    // whose planExprWalk INPUT case (KernelExprEmitter.cpp) never sets
    // booleanValue. admitPasses's finalizeIsPredicate (KernelTemplates.h,
    // driven by contract.outputType == DataType::BOOL) requires the LAST
    // pass's finalize to report boolean, which that bare INPUT node never
    // does, declining a numerically-correct fold as a type mismatch (e.g.
    // reduce_sum's BOOL-accumulator OR-monoid rewrite above, finalized
    // through the unmodified SUM row's identity finalize). Wrap only the
    // last pass's finalize in the same truthy() every BOOL-output MAP body
    // already uses (KernelExpr.cpp's `graphOf(x)->unary(ExprOp::TRUTH, x)`),
    // via the same copySubtreeInto idiom matchPositionProgram's finalize
    // graphs use above, so admission sees the lane's own boolean instead.
    // Exactly the passes admitPasses admits as a predicate: a BOOL output
    // whose last pass yields a value (position passes are skipped above).
    //
    // A row with its OWN declared finalize (reduce_bool/Any|All's
    // predicateFold, KernelSpecOpTable.cpp) already ends in `truthy(...)` --
    // its accumulator is the predicate fold's own {0.0,1.0} numeric carrier,
    // never a bare passthrough -- so its root already reports boolean
    // (exprOpIsBooleanProducing, matching planExprWalk's booleanValue pass
    // for TRUTH/comparisons/AND/OR/NOT). Wrapping an already-boolean root in
    // a second truthy() built TRUTH(TRUTH(...)): the ExprGraph validator
    // correctly rejects that inner TRUTH's result as a non-numeric operand
    // to the outer one. This is exactly the reduce_bool/Any|All central
    // defect: this whole function only runs when contract.accumulatorType
    // == DataType::BOOL (guarded above), which describeReduceContractCore
    // now reports for every reduce_bool-family row regardless of inputType
    // (ReduceContract.cpp's own accumulatorType resolution), so the
    // double-wrap would fire for a finalize that never needed it at any
    // input dtype. Skip the wrap whenever the finalize's own root is
    // already boolean-producing.
    const auto& finalizeNodes = pass.finalize.nodes();
    const bool finalizeAlreadyBoolean = pass.finalize.rootIndex() >= 0 &&
        exprOpIsBooleanProducing(finalizeNodes.at(static_cast<size_t>(pass.finalize.rootIndex())).op);
    if (p + 1 == program.passes.size() && contract.outputType == DataType::BOOL && !finalizeAlreadyBoolean) {
      ExprGraph wrapped = exprGraphOf([&pass](ExprGraph& g) {
        return truthy(copySubtreeInto(g, pass.finalize, pass.finalize.rootIndex(), {0}));
      });
      pass.finalize = std::move(wrapped);
    }
  }
  return program;
}

bool reduceMonoidAssociationSensitive(ReduceMonoid monoid, DataType accumulatorType) {
  switch (monoid) {
    case ReduceMonoid::MAX:
    case ReduceMonoid::MIN:
    case ReduceMonoid::ARGMAX:
    case ReduceMonoid::ARGMIN:
    case ReduceMonoid::FIRST_MATCH:
    case ReduceMonoid::LAST_MATCH:
      return false;
    case ReduceMonoid::MOMENTS:
    case ReduceMonoid::ONLINE_SOFTMAX:
      // Not classified here -- see the declaration doc. Every lane's own
      // unconditional MOMENTS/ONLINE_SOFTMAX-needs-native-supply check
      // already routes it (RowDispatch.h's expanded-REDUCE admission; a
      // delegation lane's own coupled-monoid NeedsNativeSupply check).
      return false;
    case ReduceMonoid::SUM:
    case ReduceMonoid::PROD:
      return DataTypeUtils::isR(accumulatorType);
  }
  return false;
}

bool reduceAssociationSensitive(const std::vector<ReducePass>& passes, DataType accumulatorType) {
  for (const ReducePass& pass : passes) {
    if (reduceMonoidAssociationSensitive(pass.monoid, accumulatorType)) return true;
    for (const ReduceExtra& extra : pass.extras) {
      if (reduceMonoidAssociationSensitive(extra.monoid, accumulatorType)) return true;
    }
  }
  return false;
}

// Empty when input 1 would be read as the axes and, if so, its values are held
// by the descriptor -- the same decision describeReduceContract's readAxesInput
// makes, factored out so backend admission can ask it without a bound array.
std::string reduceAxesAdmissionReason(const SlotDescriptor& slot) {
  const KernelSpec* row = slotRow(slot);
  if (!row || row->category != KernelCategory::REDUCTION) return "the op has no REDUCTION row";
  const ReduceArgSpec& spec = row->reduceArgs;
  const int n = static_cast<int>(slot.inputs.size());
  if (n < 1 || static_cast<int>(slot.outputs.size()) != reduceOutputCount(*row))
    return "a reduction has a data input and " + std::to_string(reduceOutputCount(*row)) + " output(s)";

  const int family = slot.legacyFamily;
  const bool legacyReduce = (family >= graph::LEGACY_REDUCE_FLOAT && family <= graph::LEGACY_REDUCE_LONG) ||
                            family == graph::LEGACY_INDEX_REDUCE;
  const bool legacyStats = family == graph::LEGACY_STATS;
  if (family != 0 && !legacyReduce && !legacyStats)
    return "a legacy family " + std::to_string(family) + " invocation is not a reduction";

  const std::vector<LongType>& iArgs = slot.iArgs;
  bool readsInput = false;
  if (legacyStats) {
    readsInput = n > 1;
  } else if (legacyReduce) {
    readsInput = n > 1;
  } else {
    switch (spec.axes) {
      case ReduceAxesArg::INPUT_THEN_IARGS: readsInput = n > 1; break;
      case ReduceAxesArg::IARGS_THEN_INPUT: readsInput = iArgs.empty() && n > 1; break;
      case ReduceAxesArg::LAST_AXIS: readsInput = false; break;
      case ReduceAxesArg::ALL_AXES: readsInput = false; break;
    }
  }
  if (!readsInput) return "";
  // Input 1 holds its values when it is a constant or a keyed shape control the
  // descriptor read: a runtime placeholder, or a value computed by an earlier
  // slot, does not hold them.
  if (!slot.inputs[1].holdsValues())
    return "the axes input is a runtime or computed value whose values the descriptor does not hold";
  return "";
}

// Mirrors how each invocation family reads its axes and flags:
//  - a declarable reduction: the row's ReduceArgSpec;
//  - a legacy reduce / index-reduce wrapper (LegacyReduce*Op,
//    LegacyIndexReduceOp): the axes are the iArgs (block.getAxis()) with one
//    input, else input 1's values, where an empty input 1 is the identity;
//    keepDims is bArg 0;
//  - a legacy STATS wrapper (LegacyStatsOp): biasCorrected is iArg 0 > 0 and the
//    axes are the iArgs after it; no further iArg, or only the INT_MAX sentinel,
//    reduces every axis; keepDims is bArg 0.
int reduceOutputCount(const KernelSpec& row) {
  // A loss-reduction-authored row (LossReductionAuthoredSpec, mutually
  // exclusive with reduceOutputRows per its own doc comment) states its own
  // arity directly -- 1 for a forward row, 3 (dLdp, dLdw, dLdl) for the
  // paired _grad row -- since both share one LossElementProgram builder and
  // so cannot be told apart by reduceOutputRows (always empty for this
  // family) or by name.
  if (row.lossReductionAuthored.present()) return row.lossReductionAuthored.outputCount;
  return row.reduceOutputRows.empty() ? 1 : static_cast<int>(row.reduceOutputRows.size());
}

// The storage type native holds a reduction's tArg-backed scalars in: a legacy
// wrapper hands its tArgs to the functor as extraParams through
// ExtraArguments::argumentsAsT, converted to Z for REDUCE_FLOAT/REDUCE_SAME
// (LegacyReduceFloatOp/LegacyReduceSameOp) and to X for REDUCE_BOOL/
// REDUCE_LONG/INDEX_REDUCE, whose Z is a bool/count/index type. A declarable
// row's scalars live in its value storage (admitKernelExpr's valueStorage):
// the output's, or the compared input's for an index reduction.
static DataType reduceScalarStorage(int family, bool indexReduction, DataType inputType, DataType outputType) {
  if (family == graph::LEGACY_REDUCE_BOOL || family == graph::LEGACY_REDUCE_LONG ||
      family == graph::LEGACY_INDEX_REDUCE || indexReduction)
    return inputType;
  return outputType;
}

// True when the row's signature covering (inputType) -> outputType computes in
// DOUBLE: the reduction triple is then evaluated, and accumulated, in double
// whatever the output stores (NormP over an integer input, whose ops.h
// InterType is double for integral X).
static bool reduceSignatureComputesDouble(const KernelSpec& row, DataType inputType, DataType outputType) {
  for (const KernelTypeSignature& signature : row.signatures)
    if (signatureCovers(signature, {inputType}, outputType)) return signature.compute == KernelComputeType::DOUBLE;
  return false;
}

// True when the row's signature covering (inputType) -> outputType computes in the OUTPUT type and the input is of
// another type: native converts each element to Z's storage before it reduces it (NormMax's static_cast<Z>(x), ops.h
// positionalNormMaxValue), so the contract reads every element that way (ReduceContract::inputViaOutput).
static bool reduceSignatureConvertsInputToOutput(const KernelSpec& row, DataType inputType, DataType outputType) {
  if (inputType == outputType) return false;
  for (const KernelTypeSignature& signature : row.signatures)
    if (signatureCovers(signature, {inputType}, outputType)) return signature.compute == KernelComputeType::OUTPUT;
  return false;
}

// Shared decode behind describeReduceContract and describeReduceOutputContract.
// argsRow supplies axes/keepDims/bias decode (always the row the slot
// resolves to -- the multi-output row itself for moments, the row for
// every ordinary reduction). programRow supplies the reduce program,
// accumulator type and output dtype via describeReduceContractCore (the
// resolved member row for moments output `output`, argsRow otherwise).
// output selects which of the slot's outputs this contract describes; it is
// always 0 for an ordinary single-output row.
static ReduceContract describeReduceContractFor(const SlotDescriptor& slot, int output, const KernelSpec* argsRow,
                                                 const KernelSpec* programRow) {
  ReduceContract c;
  auto reject = [&c](std::string why) {
    c.reason = std::move(why);
    return c;
  };
  c.row = programRow;
  const ReduceArgSpec& spec = argsRow->reduceArgs;
  const bool index = reduceExpansionIsIndex(spec.expansion);
  const int n = static_cast<int>(slot.inputs.size());
  const int outputCount = reduceOutputCount(*argsRow);
  const int family = slot.legacyFamily;
  const bool legacyReduce = (family >= graph::LEGACY_REDUCE_FLOAT && family <= graph::LEGACY_REDUCE_LONG) ||
                            family == graph::LEGACY_INDEX_REDUCE;
  const bool legacyStats = family == graph::LEGACY_STATS;
  // REDUCE3 binds two coequal data streams (x, y) in the same two wired
  // inputs every other reduction row uses for one data operand plus an
  // optional axes input -- its axes come only from iArgs (reduce3Pair,
  // ADR-0141 extension: LegacyReduce3Op.cpp's allDimsReduction /
  // block.getAxis() convention), never from a second wired input the way
  // legacyReduce's axes-input branch below reads one.
  const bool legacyReduce3 = family == graph::LEGACY_REDUCE3;
  if (family != 0 && !legacyReduce && !legacyStats && !legacyReduce3)
    return reject("a legacy family " + std::to_string(family) + " invocation is not a reduction");
  // The coequal data streams the program's map reads (ReductionTripleSpec::dataStreams), bound in the first wired
  // inputs: REDUCE3's (x, y), and a declarable's own two-stream triple (reduction3: simpo_loss's chosen / rejected,
  // bits_hamming_distance's x / y). Keyed on the program row's triple, never on a legacy family, which a declarable
  // does not have.
  const int declaredStreams = programRow->reduction.present ? programRow->reduction.dataStreams : 1;
  const int streams = legacyReduce3 ? 2 : (declaredStreams > 1 ? declaredStreams : 1);
  // A declarable's input 1 is then its second stream, never an axes list: only ALL_AXES states that.
  if (!legacyReduce3 && streams > 1 && spec.axes != ReduceAxesArg::ALL_AXES)
    return reject("a two-stream reduction reads input 1 as data, so its axes cannot come from an axes input");
  const int minInputs = streams;
  if (n < minInputs || static_cast<int>(slot.outputs.size()) != outputCount)
    return reject("a reduction has a data input and " + std::to_string(outputCount) + " output(s)");
  // Dispatch-local sources: input i is source i, output k is source n + k.
  // dataSrcs.size() == 1 for every single-stream row; a multi-stream row's
  // coequal streams all bind here, and ReduceProgram's passes/extras read them
  // by stream index (ReduceContract.h's INPUT(s) convention).
  const SlotOperand& data = slot.inputs[0];
  c.dataSrcs.clear();
  for (int s = 0; s < streams; ++s) c.dataSrcs.push_back(s);
  c.outSlot = n + output;
  const SlotOperand& out = slot.outputs[output];

  const std::vector<LongType>& inputShape = data.shape;
  const int rank = static_cast<int>(inputShape.size());
  c.inputType = operandLiveType(data);
  c.inputShapes = {inputShape};
  for (int s = 1; s < streams; ++s) {
    const SlotOperand& stream = slot.inputs[static_cast<size_t>(s)];
    if (legacyReduce3) {
      if (stream.shape != inputShape) return reject("reduce3's x and y inputs must share the same shape");
    } else {
      // Every stream is read at stream 0's coordinates in stream 0's type: a declarable whose native op accepts
      // streams of another shape (equal length only) or another type runs those calls itself.
      if (stream.shape != inputShape) return reject("the coequal data streams must share one shape");
      if (operandLiveType(stream) != c.inputType) return reject("the coequal data streams must share one storage type");
    }
    c.inputShapes.push_back(stream.shape);
  }

  // The raw axes and whether an empty list reduces every axis or is the identity.
  std::vector<LongType> raw;
  bool emptyIsIdentity = false;
  // Every lane builds the reduction over its axes, so they must be values every
  // later execution shares: a constant or a keyed shape control, which
  // SlotOperand::holdsValues certifies.
  auto readAxesInput = [&]() -> std::string {
    const std::string sourceReason = reduceAxesAdmissionReason(slot);
    if (!sourceReason.empty()) return sourceReason;
    const SlotOperand& axes = slot.inputs[1];
    const DataType axesType = operandLiveType(axes);
    if (!DataTypeUtils::isZ(axesType) && !DataTypeUtils::isR(axesType) && axesType != DataType::BOOL)
      return "the axes input is not a numeric or boolean array";
    c.axesFromInput = true;
    c.axesSrc = 1;
    if (axes.empty()) return "";
    for (double v : axes.values) raw.push_back(static_cast<LongType>(v));
    return "";
  };
  const std::vector<LongType>& iArgs = slot.iArgs;
  const bool bArg0 = !slot.bArgs.empty() && slot.bArgs[0] != 0;
  bool lastAxis = false;
  bool biasCorrected = false;
  if (legacyStats) {
    biasCorrected = !iArgs.empty() && iArgs[0] > 0;
    if (n > 1) {
      const std::string why = readAxesInput();
      if (!why.empty()) return reject(why);
      emptyIsIdentity = true;
      c.keepDims = bArg0;
    } else {
      if (iArgs.size() > 1 && !(iArgs.size() == 2 && iArgs[1] == DataTypeUtils::max<int>()))
        raw.assign(iArgs.begin() + 1, iArgs.end());
      c.keepDims = raw.empty() ? false : bArg0;
    }
  } else if (legacyReduce3) {
    // LegacyReduce3Op.cpp's allDimsReduction: no iArgs, the {INT_MAX}
    // sentinel, or iArgs covering every rank of x all mean "reduce every
    // axis" -- describeReduceContractCore already reads that as an empty
    // `raw` (emptyIsIdentity stays false, its default), so the sentinel
    // collapses to the same empty list rather than a literal INT_MAX axis.
    if (!(iArgs.size() == 1 && iArgs[0] == DataTypeUtils::max<int>())) raw = iArgs;
    c.keepDims = bArg0;
  } else if (legacyReduce) {
    if (n > 1) {
      const std::string why = readAxesInput();
      if (!why.empty()) return reject(why);
      emptyIsIdentity = family != graph::LEGACY_INDEX_REDUCE;
      if (raw.empty() && !emptyIsIdentity) return reject("an empty axes input to a legacy index reduction");
      // With the INT_MAX iArg the wrapper reduces every axis into an output
      // its shape function shaped by the axes input.
      if (iArgs.size() == 1 && iArgs[0] == DataTypeUtils::max<int>() && !raw.empty() &&
          raw.size() != static_cast<size_t>(rank))
        return reject("the legacy INT_MAX iArg reduces every axis into an output shaped by the axes input");
    } else {
      raw = iArgs;
    }
    c.keepDims = bArg0;
  } else {
    switch (spec.axes) {
      case ReduceAxesArg::INPUT_THEN_IARGS:
        if (n > 1) {
          const std::string why = readAxesInput();
          if (!why.empty()) return reject(why);
          emptyIsIdentity = spec.emptyAxesIsIdentity;
        } else {
          raw = iArgs;
        }
        break;
      case ReduceAxesArg::IARGS_THEN_INPUT:
        if (!iArgs.empty()) {
          raw = iArgs;
        } else if (n > 1) {
          const std::string why = readAxesInput();
          if (!why.empty()) return reject(why);
        }
        break;
      case ReduceAxesArg::LAST_AXIS:
        if (rank < 1) return reject("a last-axis reduction of a scalar");
        raw = {rank - 1};
        lastAxis = true;
        break;
      case ReduceAxesArg::ALL_AXES:
        // No axes operand at all, regardless of n: input 1+ are extra data operands (never an
        // axes list) a row like distillation_kl_loss wires alongside the reduced one. `raw` stays
        // empty with emptyIsIdentity false, so describeReduceContractCore's `all` branch reduces
        // every axis -- the only shape describeReduceContractFor can state when a row's native
        // shape function always collapses to a scalar independent of rank/axis.
        break;
    }
    switch (spec.keepDims) {
      case ReduceKeepDimsArg::BARG_THEN_TARG:
        c.keepDims = !slot.bArgs.empty() ? bArg0 : !slot.tArgs.empty() && slot.tArgs[0] != 0.0;
        break;
      case ReduceKeepDimsArg::TARG: c.keepDims = !slot.tArgs.empty() && slot.tArgs[0] != 0.0; break;
      case ReduceKeepDimsArg::BARG: c.keepDims = bArg0; break;
      case ReduceKeepDimsArg::IARG_DEFAULT_TRUE: c.keepDims = iArgs.empty() || iArgs[0] != 0; break;
    }
    // reduceVariance.cpp / reduceStDev.cpp: any bArgs are {keepDims, biasCorrected}
    // and tArgs are then ignored, so one bArg leaves biasCorrected false.
    if (spec.biasCorrectedArg) {
      if (!slot.bArgs.empty())
        biasCorrected = slot.bArgs.size() >= 2 && slot.bArgs[1] != 0;
      else if (slot.tArgs.size() >= 2)
        biasCorrected = slot.tArgs[1] != 0.0;
    }
  }

  // Everything past this point -- axis normalization, the output shape/count
  // derivation and the scalar params -- reads only the data operand's
  // resolved type/shape, the raw axes already read above, the flags just
  // derived and the output's resolved type/shape/length: describeReduceContractCore
  // is the slot-free core that does it, so a lane with the identical resolved
  // values but no slot descriptor in scope (a Vulkan MLIR pass reading its own
  // stamped attributes) builds the same contract through it directly.
  DataType expectedIndexType = DataType::INT64;
  if (family == 0 && !slot.dArgs.empty()) expectedIndexType = slot.dArgs[0];
  const LongType outLength = out.empty() ? 0 : out.elements();
  ReduceContract core =
      describeReduceContractCore(programRow, c.inputType, inputShape, raw, emptyIsIdentity, c.keepDims,
                                  biasCorrected, index, legacyStats, lastAxis, expectedIndexType,
                                  operandLiveType(out), out.shape, outLength);
  if (core.supported() && !core.identity && data.flaggedEmpty && core.count > 0) {
    // A rank-0 ARRAY_EMPTY input (Nd4j.empty) has empty shape {} whose extent product is 1,
    // but holds 0 elements; reducing it must fold 0 elements to the monoid identity.
    core.count = 0;
    const ReduceExpansion exp = programRow->reduceArgs.expansion;
    if (index || reduceExpansionIsIndex(exp)) {
      const bool matchFold = exp == ReduceExpansion::FIRST_MATCH || exp == ReduceExpansion::LAST_MATCH;
      if (outLength > 0 && !matchFold) return reject("the native index reduction fails on an empty slice");
    }
  }
  core.dataSrcs = c.dataSrcs;
  core.outSlot = c.outSlot;
  core.axesFromInput = c.axesFromInput;
  core.axesSrc = c.axesSrc;
  core.inputShapes = c.inputShapes;
  // The row's scalars take this invocation's binding (resolveScalarParam) in
  // place of the declared defaults describeReduceContractCore seeded, held as
  // native holds its extraParams.
  const ReduceExpansion programExpansion = programRow->reduceArgs.expansion;
  if (core.supported() && !core.identity && !legacyStats && programExpansion != ReduceExpansion::VARIANCE &&
      programExpansion != ReduceExpansion::STANDARD_DEVIATION) {
    // A condition count's compare / eps / mode over BOOL x live in FLOAT32 (graph::legacyParamStorage).
    const DataType storage =
        graph::legacyParamStorage(programRow->legacyFamily, programRow->legacyOpNum,
                                  reduceScalarStorage(family, index, core.inputType, core.outputType));
    for (size_t s = 0; s < programRow->scalars.size(); ++s) {
      const ScalarParamSpec& param = programRow->scalars[s];
      double value = 0.0;
      std::string unbound;
      if (!resolveScalarParam(param, slot.tArgs.data(), static_cast<int>(slot.tArgs.size()), value, unbound))
        return reject(programRow->name + " " + unbound);
      core.scalars[s] = roundToStorage(value, storage);
    }
  }
  return core;
}

ReduceContract describeReduceContract(const SlotDescriptor& slot) {
  const KernelSpec* row = slotRow(slot);
  if (!row || row->category != KernelCategory::REDUCTION) {
    ReduceContract c;
    c.reason = "the op has no REDUCTION row";
    return c;
  }
  if (!row->reduceOutputRows.empty()) {
    ReduceContract c;
    c.reason = row->name + " is a multi-output reduction row (reduceOutputRows); use "
                            "describeReduceOutputContract for each output instead";
    return c;
  }
  return describeReduceContractFor(slot, 0, row, row);
}

ReduceContract describeReduceOutputContract(const SlotDescriptor& slot, int output) {
  const KernelSpec* row = slotRow(slot);
  if (!row || row->category != KernelCategory::REDUCTION) {
    ReduceContract c;
    c.reason = "the op has no REDUCTION row";
    return c;
  }
  if (row->reduceOutputRows.empty()) {
    if (output != 0) {
      ReduceContract c;
      c.reason = row->name + " has only one output";
      return c;
    }
    return describeReduceContractFor(slot, 0, row, row);
  }
  if (output < 0 || static_cast<size_t>(output) >= row->reduceOutputRows.size()) {
    ReduceContract c;
    c.reason = row->name + ": no such output " + std::to_string(output);
    return c;
  }
  const KernelSpec* member = KernelSpecRegistry::getInstance().find(row->reduceOutputRows[output]);
  if (!member || member->category != KernelCategory::REDUCTION) {
    ReduceContract c;
    c.reason = row->name + ": reduceOutputRows member '" + row->reduceOutputRows[output] +
               "' is not a registered REDUCTION row";
    return c;
  }
  return describeReduceContractFor(slot, output, row, member);
}

ReduceContract describeReduceContractCore(const KernelSpec* row, DataType inputType,
                                          const std::vector<LongType>& inputShape,
                                          const std::vector<LongType>& rawAxes, bool emptyIsIdentity,
                                          bool keepDims, bool biasCorrected, bool indexReduction,
                                          bool legacyStats, bool lastAxis, DataType declaredIndexOutputType,
                                          DataType outputType, const std::vector<LongType>& outputShape,
                                          LongType outputLength) {
  ReduceContract c;
  auto reject = [&c](std::string why) {
    c.reason = std::move(why);
    return c;
  };
  if (!row || row->category != KernelCategory::REDUCTION) return reject("the op has no REDUCTION row");
  c.row = row;
  c.inputType = inputType;
  const int rank = static_cast<int>(inputShape.size());
  const ReduceArgSpec& spec = row->reduceArgs;

  if (rawAxes.empty() && emptyIsIdentity) {
    c.identity = true;
    c.outputShape = inputShape;
    c.outputType = outputType;
    c.accumulatorType = outputType;
    c.count = 1;
    if (c.outputType != c.inputType) return reject("the identity's output type differs from its input's");
    if (outputShape != inputShape) return reject("the identity's output shape differs from its input's");
    return c;
  }

  // An index reduction's INT_MAX sentinel, alone, reduces every axis into a
  // scalar whatever keepDims says, as an empty axis list does.
  bool all = rawAxes.empty();
  if (indexReduction && rawAxes.size() == 1 && rawAxes[0] == DataTypeUtils::max<int>()) all = true;
  if (all) {
    for (int a = 0; a < rank; a++) c.axes.push_back(a);
    c.keepDims = (indexReduction || legacyStats) ? false : keepDims;
  } else {
    for (LongType a : rawAxes) {
      if (a < -rank || a >= rank)
        return reject("axis " + std::to_string(a) + " is out of range for rank " + std::to_string(rank));
      c.axes.push_back(static_cast<int>(a < 0 ? a + rank : a));
    }
    std::sort(c.axes.begin(), c.axes.end());
    if (std::adjacent_find(c.axes.begin(), c.axes.end()) != c.axes.end()) return reject("an axis repeats");
    c.keepDims = keepDims;
  }

  c.count = 1;
  for (int a = 0; a < rank; a++) {
    const LongType dim = inputShape[static_cast<size_t>(a)];
    if (std::binary_search(c.axes.begin(), c.axes.end(), a)) {
      c.count *= dim;
      if (c.keepDims) c.outputShape.push_back(1);
    } else {
      c.outputShape.push_back(dim);
    }
  }
  // mean_square's value of a rank-1 input without keepDims is [1], not a scalar.
  if (lastAxis && c.outputShape.empty()) c.outputShape = {1};

  // The framework output is the authority on the value's layout: the native
  // shape functions disagree on unit dimensions (a rank-1 reduction without
  // keepDims), never on the element count.
  LongType decodedLength = 1;
  for (LongType d : c.outputShape) decodedLength *= d;
  if (outputLength != decodedLength)
    return reject("the output holds " + std::to_string(outputLength) + " elements, the reduction yields " +
                  std::to_string(decodedLength));
  c.outputShape = outputShape;
  c.outputType = outputType;
  // The search-value accumulator for an index reduction (ARGMAX/ARGMIN and
  // kin): distinct from the index reduction's own per-result output dtype,
  // which is validated below against declaredIndexOutputType and is never
  // widened by this policy.
  // Native's reduce families fold in InterType = AggregateType<T>::type
  // (op_macros_reduce.h), which widens a <32-bit integer to its 32-bit
  // integer as well as HALF/BFLOAT16 to FLOAT32: ASum of INT8 sums |x| in
  // INT32 before its abs post-process, so an INT8 fold wraps differently.
  const auto aggregate = [](DataType t) { return floatAccumulatorOf(t, FloatAccumulatorPolicy::NATIVE_AGGREGATE); };
  if (legacyStats || spec.expansion == ReduceExpansion::VARIANCE ||
      spec.expansion == ReduceExpansion::STANDARD_DEVIATION)
    c.accumulatorType = momentsFoldAccumulator();
  else if (indexReduction || reduceExpansionIsIndex(spec.expansion))
    // FirstIndex / LastIndex over BOOL x decide MatchConditionBool in FLOAT32, as native does (ops.h
    // conditionHoldsAt, graph::legacyParamStorage); every other index row and dtype keeps x's aggregate.
    c.accumulatorType = aggregate(graph::legacyParamStorage(row->legacyFamily, row->legacyOpNum, inputType));
  else if (outputType == DataType::BOOL && row->legacyFamily == graph::LEGACY_REDUCE_BOOL)
    // A genuine predicate fold (reduce_bool family: Any/All/IsFinite/
    // IsInfOrNan/IsNan/IsInf/IsPositive/IsNegative, KernelSpecOpTable.cpp's
    // predicateFold) evaluates its predicate against the ORIGINAL numeric
    // value (contract.inputType feeds that map phase untouched -- see
    // runStreamedPasses's separate inputType argument), but the value it
    // folds with MIN/MAX is ALWAYS the predicate's {0.0, 1.0} indicator
    // (`select(predicate(x), 1.0, 0.0)` in predicateFold's update, matching
    // native's "converts each mapped value to BOOL before its fold"), never
    // the original magnitude. That indicator's value domain is {0,1}
    // regardless of inputType, so the accumulator needs no input-width-
    // dependent carrier -- aggregate(inputType) wrongly sized it to the
    // INPUT's own (promoted) type, which (a) desynced accumulatorType from
    // native's real BOOL accumulator whenever inputType wasn't already BOOL,
    // mis-triggering/missing this function's own BOOL-accumulator finalize
    // rewrite below depending on input dtype, and (b) made OpenVINO's
    // foldCarrierRejection (KernelTemplates.h, foldsThrough(FLOAT32)) compute
    // an exactness bound from the INPUT type's full magnitude (e.g. INT32's
    // 2^31) instead of the indicator's actual {0,1} range, declining a MAX/
    // MIN fold that only ever holds 0 or 1 and so is always exact in FLOAT32.
    c.accumulatorType = DataType::BOOL;
  else if (outputType == DataType::BOOL)
    // A same-mode SUM/PROD/MAX/MIN directly over BOOL storage (not a
    // predicate fold) is the other BOOL-output case reaching here: its
    // accumulator genuinely is (a promoted form of) the input value itself,
    // matching native AggregateType<bool>'s promote-then-truncate semantics
    // -- aggregate(BOOL) is already BOOL (AggregateType<bool> is the
    // identity), so this is unchanged from before.
    c.accumulatorType = aggregate(inputType);
  else if (row->legacyFamily == graph::LEGACY_REDUCE_LONG)
    // A count compares in X's aggregate, as native's MatchCondition op does; its SUM folds in the
    // INT64 position region (reduceProgramOf), so no element is truncated to the INT64 output first.
    // A condition count over BOOL x compares in FLOAT32 (ops.h conditionHoldsAt, legacyParamStorage).
    c.accumulatorType = aggregate(graph::legacyParamStorage(row->legacyFamily, row->legacyOpNum, inputType));
  else
    c.accumulatorType = aggregate(outputType);
  const bool moments =
      legacyStats || spec.expansion == ReduceExpansion::VARIANCE || spec.expansion == ReduceExpansion::STANDARD_DEVIATION;
  const bool positional = indexReduction || reduceExpansionIsIndex(spec.expansion);
  if (!moments && !positional && reduceSignatureComputesDouble(*row, inputType, outputType))
    c.accumulatorType = DataType::DOUBLE;
  // The fold still accumulates in aggregate(outputType); only each element's read changes.
  if (!moments && !positional) c.inputViaOutput = reduceSignatureConvertsInputToOutput(*row, inputType, outputType);
  // The row's tArg-backed scalars (KernelSpecBuilder::scalar) at their declared
  // defaults; describeReduceContractFor replaces each with the invocation's
  // bound tArg. The moments programs read only their bias correction below.
  if (!moments) {
    const DataType storage = graph::legacyParamStorage(
        row->legacyFamily, row->legacyOpNum, reduceScalarStorage(row->legacyFamily, indexReduction, inputType, outputType));
    for (const ScalarParamSpec& param : row->scalars)
      c.scalars.push_back(roundToStorage(param.defaultValue, storage));
  }
  if (indexReduction) {
    if (c.outputType != declaredIndexOutputType)
      return reject("the index output is " + DataTypeUtils::asString(c.outputType) + ", the op writes " +
                    DataTypeUtils::asString(declaredIndexOutputType));
    // A match fold's empty slice holds no match: native writes -1 there
    // (IndexReduce's EMPTY input stores startingIndexValue's index).
    // FIRST_MATCH/LAST_MATCH fold via matchPositionProgram, not indexProgram
    // (see indexExpansionMonoid's comment above), so their monoid must come
    // from the expansion directly rather than through indexExpansionMonoid,
    // which throws for them. ARGMAX/ARGMIN's indexPickOf noneUnlessPositive
    // is false for both, so matchFold is false for them too.
    const bool matchFold =
        spec.expansion == ReduceExpansion::FIRST_MATCH || spec.expansion == ReduceExpansion::LAST_MATCH;
    if (c.count == 0 && outputLength > 0 && !matchFold)
      return reject("the native index reduction fails on an empty slice");
  }
  if (spec.expansion == ReduceExpansion::VARIANCE || spec.expansion == ReduceExpansion::STANDARD_DEVIATION)
    c.scalars.push_back(biasCorrected ? 1.0 : 0.0);
  return c;
}

}  // namespace kernelspec
}  // namespace sd
