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

#ifndef LIBND4J_KERNELSPEC_ONLINESOFTMAXTEMPLATES_H
#define LIBND4J_KERNELSPEC_ONLINESOFTMAXTEMPLATES_H

#include <array/DataTypeUtils.h>
#include <system/common.h>

// ADR-0141: the ATTENTION composite's softmax arithmetic lives ONCE here, as
// `template <typename Lane>` code over lane primitives. Native CUDA
// (helpers/cuda/FlashAttentionHelper.cu), the Triton attention emitters and
// the Vulkan attention lowerings all instantiate it; none may restate the
// running max, the masked weight, the max-frame rescale, the per-tile blend
// or the empty-row inverse. Tiling, reductions, loads/stores, barriers and
// the order a lane visits keys in stay lane-local.
//
// Per row, a two-pass softmax is
//   m = fold softmaxRowMax over the scores (from softmaxMaskedScore);
//   w_k = softmaxWeight(s_k, m); l = Σ w_k;
//   p_k = softmaxProbability(s_k, m, softmaxInverseMass(l)).
// Its backward, given dP_k and rowDot = Σ p_k dP_k, is
//   dS_k = softmaxGradient(p_k, dP_k, rowDot).
// An online (flash) softmax folds tiles into the (max, mass) frame:
//   frame = onlineSoftmaxFrame(m, l, tileMax);
//   w_k = softmaxWeight(s_k, frame.max); tileMass = Σ w_k;
//   blend = onlineSoftmaxBlend(frame, tileMass, normalizeBeforePv);
//   acc = acc * blend.accumulatorWeight + Σ (w_k * blend.weightScale) V_k;
//   m = frame.max; l = blend.mass;
// and after the last tile out = acc * onlineSoftmaxOutputScale(l, ...).
// normalizeBeforePv is kernelspec::attentionNormalizeBeforePv (native
// FlashNormalizeBeforePv<T>): only a HALF row defers the reciprocal.
//
// Required Lane primitives (duck-typed, no base class); a predicate is any
// type select accepts:
//   using Value = <lane's float value type>;
//   Value constant(double) const;                 // literal in the lane's type
//   Value negativeInfinity() const;               // IEEE -inf in the lane's type
//   Value add(Value, Value) const;
//   Value subtract(Value, Value) const;
//   Value multiply(Value, Value) const;
//   Value divide(Value, Value) const;
//   Value softmaxExp(Value) const;                // native flashExp: __expf for f32, sd_exp otherwise
//   Pred greater(Value, Value) const;             // C++ `a > b`: false on a NaN either side
//   Pred equal(Value, Value) const;               // C++ `a == b`
//   Pred logicalOr(Pred, Pred) const;
//   Value select(Pred, Value onTrue, Value onFalse) const;

namespace sd {
namespace kernelspec {

// Whether an emitted (ExprGraph) softmax body's exp step is ExprOp::FAST_EXP
// (native flashExp<AccT>) rather than the exact ExprOp::EXP: true exactly on a
// CUDA build, whose native softmax runs FlashAttentionHelper.cu's flashExp.
// FAST_EXP's composition owns the width split (sdExp at 64-bit, __expf below),
// so this is one build-configuration fact, not a per-row width check.
// Defined in ReduceContract.cpp.
bool softmaxUsesFastExp();

// The score a masked key carries: causal/window exclusion, a key past the
// row's bound, or an additive bias of -inf. Every lane masks with this value
// and starts its running max from it.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value softmaxMaskedScore(const Lane& lane) {
  return lane.negativeInfinity();
}

// sd::math::sd_max(a, b) = `a > b ? a : b`: a NaN on either side yields b.
// Lanes fold scores, combine reduction partials and merge frames through it.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value softmaxRowMax(const Lane& lane, typename Lane::Value a,
                                                  typename Lane::Value b) {
  return lane.select(lane.greater(a, b), a, b);
}

// sd_exp's lower domain edge. A softmax shift (score - rowMax) is never positive, so sd_exp's clamp
// at +88 never acts on one; below -88 the clamp would hold the weight at sd_exp(-88) (6.05e-39 in
// FLOAT32) where exp underflows. A weight whose shift falls below this edge is exactly 0.
constexpr double kSoftmaxExpDomain = 88.0;

// The one softmax weight rule every softmax in kernelspec shares (this file's attention softmax,
// RowSoftmaxTemplates.h's softmax and log_softmax), given the lane's own exponential of the shift:
//   0           for a masked score (-inf: causal/window exclusion, an additive -inf mask) and for
//               a shift below -kSoftmaxExpDomain;
//   1           at the row max: exp(0), and the limit where score == rowMax == +inf (score - rowMax
//               is NaN there);
//   expOfShift  otherwise.
// A NaN score weighs NaN, so its row's mass, and every output of the row, are NaN whatever order a
// lane folds the max in. The masked zero also keeps a key weightless while rowMax is still the
// masked score, where -inf - -inf would be NaN. `shift < -kSoftmaxExpDomain` is written as
// greater(-kSoftmaxExpDomain, shift) so no lane needs a `less` primitive.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value softmaxWeightRule(const Lane& lane, typename Lane::Value score,
                                                      typename Lane::Value rowMax, typename Lane::Value shift,
                                                      typename Lane::Value expOfShift) {
  const auto vanishes = lane.logicalOr(lane.equal(score, softmaxMaskedScore(lane)),
                                       lane.greater(lane.constant(-kSoftmaxExpDomain), shift));
  return lane.select(vanishes, lane.constant(0.0),
                     lane.select(lane.equal(score, rowMax), lane.constant(1.0), expOfShift));
}

// The attention softmax's weight: softmaxWeightRule over the lane's softmaxExp.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value softmaxWeight(const Lane& lane, typename Lane::Value score,
                                                  typename Lane::Value rowMax) {
  const auto shift = lane.subtract(score, rowMax);
  return softmaxWeightRule(lane, score, rowMax, shift, lane.softmaxExp(shift));
}

// 1 / mass, or 0 for a row with no mass: a row that sees no key outputs zeros.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value softmaxInverseMass(const Lane& lane, typename Lane::Value mass) {
  const auto zero = lane.constant(0.0);
  return lane.select(lane.greater(mass, zero), lane.divide(lane.constant(1.0), mass), zero);
}

// A two-pass softmax output: the key's weight times the row's inverse mass.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value softmaxProbability(const Lane& lane, typename Lane::Value score,
                                                       typename Lane::Value rowMax,
                                                       typename Lane::Value inverseMass) {
  return lane.multiply(softmaxWeight(lane, score, rowMax), inverseMass);
}

// The softmax backward on one key: dS = P * (dP - rowDot), rowDot = Σ_j P_j dP_j
// over the row. softmax_bp's NormProgram (NormContract.cpp's softmaxBpProgram)
// is the same identity with native's storage rounding between the steps; the
// attention backwards, whose row state stays in AccT, take it from here.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value softmaxGradient(const Lane& lane, typename Lane::Value probability,
                                                    typename Lane::Value probabilityGrad,
                                                    typename Lane::Value rowDot) {
  return lane.multiply(probability, lane.subtract(probabilityGrad, rowDot));
}

template <typename V>
struct OnlineSoftmaxFrame {
  V max;      // running max after this tile
  V mass;     // running mass rescaled into the new max frame (this tile not added yet)
  V rescale;  // exp(oldMax - newMax), exactly 1 when nothing moves
};

// Moves the running (max, mass) frame to this tile's max. Before any finite
// score (runningMax is still the masked score) and when the max does not move
// there is nothing to rescale, so the factor is exactly 1. A move of more than
// kSoftmaxExpDomain takes the factor to exactly 0, as softmaxWeightRule takes a
// weight that far below the max.
template <typename Lane>
SD_HOST_DEVICE OnlineSoftmaxFrame<typename Lane::Value> onlineSoftmaxFrame(const Lane& lane,
                                                                           typename Lane::Value runningMax,
                                                                           typename Lane::Value runningMass,
                                                                           typename Lane::Value tileMax) {
  const auto newMax = softmaxRowMax(lane, runningMax, tileMax);
  const auto unchanged =
      lane.logicalOr(lane.equal(runningMax, softmaxMaskedScore(lane)), lane.equal(newMax, runningMax));
  const auto move = lane.subtract(runningMax, newMax);
  const auto rescale = lane.select(
      unchanged, lane.constant(1.0),
      lane.select(lane.greater(lane.constant(-kSoftmaxExpDomain), move), lane.constant(0.0), lane.softmaxExp(move)));
  return {newMax, lane.multiply(runningMass, rescale), rescale};
}

template <typename V>
struct OnlineSoftmaxBlend {
  V mass;               // running mass with this tile added
  V accumulatorWeight;  // factor on the previous accumulator
  V weightScale;        // factor on each of this tile's weights before P@V
};

// Folds a tile of total weight tileMass into the frame. Deferred (HALF): the
// accumulator is the unnormalized numerator, rescaled into the new max frame.
// Normalized (every other dtype): the accumulator is the running mean, so the
// old part keeps mass/newMass of it and the tile's weights come in divided by
// newMass -- no reciprocal ever meets an unnormalized numerator.
template <typename Lane>
SD_HOST_DEVICE OnlineSoftmaxBlend<typename Lane::Value> onlineSoftmaxBlend(
    const Lane& lane, const OnlineSoftmaxFrame<typename Lane::Value>& frame, typename Lane::Value tileMass,
    bool normalizeBeforePv) {
  const auto mass = lane.add(frame.mass, tileMass);
  if (!normalizeBeforePv) return {mass, frame.rescale, lane.constant(1.0)};
  const auto inverse = softmaxInverseMass(lane, mass);
  return {mass, lane.multiply(frame.mass, inverse), inverse};
}

// The factor the accumulator takes after the last tile.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value onlineSoftmaxOutputScale(const Lane& lane, typename Lane::Value mass,
                                                             bool normalizeBeforePv) {
  return normalizeBeforePv ? lane.constant(1.0) : softmaxInverseMass(lane, mass);
}

// The Exp of a scalar lane that only runs exp-free templates (softmaxGradient):
// softmaxExp is never instantiated for it.
struct NoSoftmaxExp {};

// Scalar host/device lane: native CPU and CUDA kernels instantiate the
// templates above through it, with AccT the kernel's accumulator (float or
// double). Exp is the kernel's own softmax exponential (CUDA flashExp, the
// CPU attention helper's std::exp), passed in as a functor.
template <typename AccT, typename Exp = NoSoftmaxExp>
struct ScalarSoftmaxLane {
  using Value = AccT;
  Exp exp;
  SD_HOST_DEVICE Value constant(double v) const { return static_cast<AccT>(v); }
  SD_HOST_DEVICE Value negativeInfinity() const { return -DataTypeUtils::infinityOrMax<AccT>(); }
  SD_HOST_DEVICE Value add(Value a, Value b) const { return a + b; }
  SD_HOST_DEVICE Value subtract(Value a, Value b) const { return a - b; }
  SD_HOST_DEVICE Value multiply(Value a, Value b) const { return a * b; }
  SD_HOST_DEVICE Value divide(Value a, Value b) const { return a / b; }
  SD_HOST_DEVICE Value softmaxExp(Value x) const { return exp(x); }
  SD_HOST_DEVICE bool greater(Value a, Value b) const { return a > b; }
  SD_HOST_DEVICE bool equal(Value a, Value b) const { return a == b; }
  SD_HOST_DEVICE bool logicalOr(bool a, bool b) const { return a || b; }
  SD_HOST_DEVICE Value select(bool condition, Value onTrue, Value onFalse) const {
    return condition ? onTrue : onFalse;
  }
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ONLINESOFTMAXTEMPLATES_H
