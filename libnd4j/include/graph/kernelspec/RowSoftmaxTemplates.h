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

#ifndef LIBND4J_KERNELSPEC_ROWSOFTMAXTEMPLATES_H
#define LIBND4J_KERNELSPEC_ROWSOFTMAXTEMPLATES_H

#include <graph/kernelspec/OnlineSoftmaxTemplates.h>
#include <math/templatemath.h>
#include <system/common.h>

// ADR-0141: the row softmax and log_softmax -- the softmax op's row and every
// helper that softmaxes a row or a segment -- live ONCE here, as
// `template <typename Lane>` code over lane primitives. NormContract.cpp's
// SOFTMAX / LOG_SOFTMAX programs instantiate it through ExprGraphLane (so
// every compiled lane runs it); the CPU row (helpers/cpu/SoftmaxNumerics.h),
// the CUDA softmax kernel (helpers/cuda/activations.cu) and the segment_softmax,
// csr_row_softmax, center_and_sharpen and two_way_cross_attention helpers
// instantiate it through ScalarRowSoftmaxLane<AccT>. None may restate a step.
// The order a lane visits elements in, the reductions, loads and stores stay
// lane-local; the max monoid's identity is the -inf a fold starts from.
//
// softmax, per row in AccT:
//   m   = rowSoftmaxMax(fold rowSoftmaxMaxCombine over rowSoftmaxMaxCandidate(x));
//   e   = rowSoftmaxExponential(x, m);
//   sum = rowSoftmaxSumFloor(Σ e);
//   p   = rowSoftmaxProbability(e, sum).
// The max is over every element but NaN (so +inf is the max of a row holding
// it). Each exponential is OnlineSoftmaxTemplates.h's softmaxWeightRule over
// sd_exp, the one weight rule the attention softmax shares: 0 for -inf (a
// mask) and for a shift below sd_exp's -88 domain edge, 1 at the max (the
// limit for +inf), sd_exp(x - m) otherwise -- so sd_exp's clamp never acts.
// A NaN element weighs NaN, so its row is NaN. A row with an unmasked element
// sums to at least 1; a fully masked row sums to 0, the floor holds it at
// 1e-6, and the row's probabilities are 0, as an attention row that sees no
// key outputs zeros.
// log_softmax, per row in AccT:
//   m   = logSoftmaxMax(fold rowSoftmaxMaxCombine over x);
//   sum = rowSoftmaxSumFloor(Σ logSoftmaxExponential(x, m));
//   lp  = logSoftmaxOutput(x, m, logSoftmaxLogSum(sum)).
// (x - m) - log(sum) keeps logits far below the max exact, where
// log(exp(x - m) / sum) would vanish with their weights. A masked element's
// lp is -inf; a NaN row's is NaN.
//
// Required Lane primitives (duck-typed, no base class); a predicate is any
// type select accepts:
//   using Value = <lane's float value type>;
//   Value constant(double) const;
//   Value negativeInfinity() const;
//   Value positiveInfinity() const;
//   Value subtract(Value, Value) const;
//   Value divide(Value, Value) const;
//   Value absolute(Value) const;
//   Pred greater(Value, Value) const;      // C++ `a > b`
//   Pred less(Value, Value) const;         // C++ `a < b`
//   Pred equal(Value, Value) const;        // C++ `a == b`
//   Pred notEqual(Value, Value) const;     // C++ `a != b`
//   Pred logicalOr(Pred, Pred) const;
//   Value select(Pred, Value onTrue, Value onFalse) const;
//   Value sdExp(Value) const;              // sd::math::sd_exp: kernelspec::expEquation, clamp included
//   Value logarithm(Value) const;          // natural log; only ever applied to a floored sum, where
//                                          // sd::math::sd_log and log agree

namespace sd {
namespace kernelspec {

// The sum floor, sd_max(sum, (AccT) 1e-6f) for every reachable sum.
constexpr double kRowSoftmaxSumFloor = static_cast<double>(1.e-6f);

template <typename Lane>
SD_HOST_DEVICE auto rowSoftmaxIsFinite(const Lane& lane, typename Lane::Value x) {
  return lane.less(lane.absolute(x), lane.positiveInfinity());
}

// sd::math::sd_max(running, candidate) = `running > candidate ? running : candidate`.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value rowSoftmaxMaxCombine(const Lane& lane, typename Lane::Value running,
                                                         typename Lane::Value candidate) {
  return lane.select(lane.greater(running, candidate), running, candidate);
}

// The max folds every element but NaN: a NaN candidate is -inf, so the max is the same in every
// fold order. The NaN still reaches the row through its own weight (softmaxWeightRule).
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value rowSoftmaxMaxCandidate(const Lane& lane, typename Lane::Value x) {
  return lane.select(lane.notEqual(x, x), lane.negativeInfinity(), x);
}

// The folded max as the weights read it: -inf for a row of masked or NaN elements, whose weights
// softmaxWeightRule settles without it.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value rowSoftmaxMax(const Lane& lane, typename Lane::Value folded) {
  return folded;
}

template <typename Lane>
SD_HOST_DEVICE typename Lane::Value rowSoftmaxExponential(const Lane& lane, typename Lane::Value x,
                                                          typename Lane::Value rowMax) {
  const auto shift = lane.subtract(x, rowMax);
  return softmaxWeightRule(lane, x, rowMax, shift, lane.sdExp(shift));
}

// Whether a conventional max-shifted softmax (what a vendor computes) can differ from this one on a
// row holding x, judged at the row's finite max: x is non-finite (the rule's +inf limit, its masked
// zero, a NaN the vendor's max drops), or x - rowMax falls below sd_exp's domain edge, where the
// rule writes 0 and a vendor exp may hold a subnormal. A row with no such element is the same
// softmax either way; a vendor row holding one is completed by this one. Over the finite elements
// x - rowMax rounds monotonically, so the row's smallest finite element is the only one whose shift
// can fall below the edge.
template <typename Lane>
SD_HOST_DEVICE auto rowSoftmaxExponentialIsBounded(const Lane& lane, typename Lane::Value x,
                                                   typename Lane::Value rowMax) {
  const auto shift = lane.subtract(x, rowMax);
  return lane.logicalOr(lane.greater(lane.absolute(shift), lane.constant(kSoftmaxExpDomain)),
                        lane.notEqual(shift, shift));
}

// sum < F ? F : sum -- a NaN sum stays NaN.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value rowSoftmaxSumFloor(const Lane& lane, typename Lane::Value sum) {
  const typename Lane::Value floor = lane.constant(kRowSoftmaxSumFloor);
  return lane.select(lane.less(sum, floor), floor, sum);
}

template <typename Lane>
SD_HOST_DEVICE typename Lane::Value rowSoftmaxProbability(const Lane& lane, typename Lane::Value exponential,
                                                          typename Lane::Value flooredSum) {
  return lane.divide(exponential, flooredSum);
}

// log_softmax's max folds every element; a row of -inf takes 0. A NaN the fold keeps or drops
// changes no output: the NaN element's own weight makes the row NaN either way.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value logSoftmaxMax(const Lane& lane, typename Lane::Value folded) {
  return lane.select(lane.equal(folded, lane.negativeInfinity()), lane.constant(0.0), folded);
}

// The same weight softmax takes, so the two share one sum.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value logSoftmaxExponential(const Lane& lane, typename Lane::Value x,
                                                          typename Lane::Value rowMax) {
  return rowSoftmaxExponential(lane, x, rowMax);
}

template <typename Lane>
SD_HOST_DEVICE typename Lane::Value logSoftmaxLogSum(const Lane& lane, typename Lane::Value sum) {
  return lane.logarithm(rowSoftmaxSumFloor(lane, sum));
}

// (x - m) - logSum; at the max, 0 - logSum, which is the same bits for a finite max and the limit
// log(1 / count) for x == m == +inf, where x - m is NaN.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value logSoftmaxOutput(const Lane& lane, typename Lane::Value x,
                                                     typename Lane::Value rowMax, typename Lane::Value logSum) {
  return lane.select(lane.equal(x, rowMax), lane.subtract(lane.constant(0.0), logSum),
                     lane.subtract(lane.subtract(x, rowMax), logSum));
}

// Scalar host/device lane: native CPU and CUDA kernels instantiate the
// templates above through it, with AccT the kernel's accumulator.
template <typename AccT>
struct ScalarRowSoftmaxLane : ScalarSoftmaxLane<AccT> {
  SD_HOST_DEVICE AccT positiveInfinity() const { return DataTypeUtils::infinityOrMax<AccT>(); }
  SD_HOST_DEVICE AccT absolute(AccT x) const { return sd::math::sd_abs<AccT, AccT>(x); }
  SD_HOST_DEVICE bool less(AccT a, AccT b) const { return a < b; }
  SD_HOST_DEVICE bool notEqual(AccT a, AccT b) const { return a != b; }
  SD_HOST_DEVICE AccT sdExp(AccT x) const { return sd::math::sd_exp<AccT, AccT>(x); }
  SD_HOST_DEVICE AccT logarithm(AccT x) const { return sd::math::sd_log<AccT, AccT>(x); }
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ROWSOFTMAXTEMPLATES_H
