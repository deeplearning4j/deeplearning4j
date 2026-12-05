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

#ifndef LIBND4J_KERNELSPEC_DISTILLATIONKLTEMPLATES_H
#define LIBND4J_KERNELSPEC_DISTILLATIONKLTEMPLATES_H

#include <graph/kernelspec/OnlineSoftmaxTemplates.h>
#include <graph/kernelspec/RowSoftmaxTemplates.h>
#include <math/templatemath.h>
#include <system/common.h>

// ADR-0141: distillation_kl_loss(_grad)'s arithmetic lives ONCE here, as
// `template <typename Lane>` code over lane primitives. The CPU helper
// (helpers/cpu/distillation_kl_loss.cpp), the CUDA kernels
// (helpers/cuda/distillation_kl_loss.cu) and the Vulkan KD_ROWS/KD_LOSS/KD_GRAD
// stages all instantiate it; none may restate a step. Row tiling, the
// reductions, loads/stores, the label decode and the loop order stay
// lane-local.
//
// rows = the logits' leading dims flattened, classes = the last dim. Per row,
// for the student s and teacher t at temperature T (and the student at T = 1
// for the hard-label term):
//   z      = distillationTemperedLogit(x, T);
//   m      = fold softmaxRowMax(z, m) from softmaxMaskedScore;
//   lse    = distillationLogPartition(Σ distillationPartitionTerm(z, m));
//   lp     = distillationLogProbability(z, m, lse);
//   p      = distillationProbability(z, m, lse);
//   kl_r   = Σ distillationKlTerm(pt, lpt, lps);       KL(teacher || student)
//   ce_r   = distillationCrossEntropyTerm(valid, lp1[label]);
// and over the batch
//   loss   = distillationLoss(Σ kl_r, Σ ce_r, rows, alpha, T);
//   dS     = distillationStudentGradient(ps, pt,
//              distillationCrossEntropyGradient(valid, p1, isTarget, alpha),
//              alpha, T, rows);
//   dT     = distillationTeacherGradient(pt, lpt, lps, kl_r, alpha, T, rows).
// A label is valid inside [0, classes) after truncation toward zero (the CPU
// e<LongType>() read); the CE terms apply only when alpha < 1 and labels are
// given.
//
// Every product and sum is associated the way the CPU helper (the semantic
// reference) writes it, so a lane computing in the same accumulator type is
// bit-identical to it.
//
// Required Lane primitives (duck-typed, no base class): the ones of
// OnlineSoftmaxTemplates.h that softmaxMaskedScore and softmaxRowMax use
// (negativeInfinity, greater, select), plus
//   Value constant(double) const;
//   Value add/subtract/multiply/divide(Value, Value) const;
//   Pred less(Value, Value) const;   // C++ `a < b` (rowSoftmaxSumFloor)
//   Value sdExp(Value) const;   // sd::math::sd_exp: kernelspec::expEquation, clamp included
//   Value sdLog(Value) const;   // sd::math::sd_log: kernelspec::logEquation

namespace sd {
namespace kernelspec {

// The per-row statistics a lane carries from its row pass to the loss fold and
// the gradient pass, in this order.
enum DistillationRowStat : int {
  kDistillationStudentMax = 0,   // max(s / T)
  kDistillationStudentLse = 1,   // log Σ exp(s / T - max)
  kDistillationTeacherMax = 2,   // max(t / T)
  kDistillationTeacherLse = 3,   // log Σ exp(t / T - max)
  kDistillationRowKl = 4,        // kl_r
  kDistillationHardMax = 5,      // max(s), the T = 1 distribution
  kDistillationHardLse = 6,      // log Σ exp(s - max)
  kDistillationRowCe = 7,        // ce_r
  kDistillationRowStats = 8
};

template <typename Lane>
SD_HOST_DEVICE typename Lane::Value distillationTemperedLogit(const Lane& lane, typename Lane::Value logit,
                                                              typename Lane::Value temperature) {
  return lane.divide(logit, temperature);
}

// The distributions are softmax(z) (RowSoftmaxTemplates.h): the same weights, the same sum, the
// same probabilities, so a -inf logit (a mask) and one more than sd_exp's domain below the max weigh
// exactly 0, a NaN logit makes its row NaN, and +inf takes the limit. The row max a lane folds
// (softmaxRowMax from softmaxMaskedScore, which drops NaN) reads as log_softmax's (logSoftmaxMax: 0
// for a fully masked row).

// One class's term of the row's partition sum: softmax's weight of z.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value distillationPartitionTerm(const Lane& lane, typename Lane::Value tempered,
                                                              typename Lane::Value rowMax) {
  return rowSoftmaxExponential(lane, tempered, logSoftmaxMax(lane, rowMax));
}

template <typename Lane>
SD_HOST_DEVICE typename Lane::Value distillationLogPartition(const Lane& lane, typename Lane::Value partition) {
  return lane.sdLog(partition);
}

// log_softmax: (z - m) - lse (logSoftmaxOutput).
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value distillationLogProbability(const Lane& lane, typename Lane::Value tempered,
                                                               typename Lane::Value rowMax,
                                                               typename Lane::Value logPartition) {
  return logSoftmaxOutput(lane, tempered, logSoftmaxMax(lane, rowMax), logPartition);
}

// softmax: the weight over the row's sum (rowSoftmaxProbability), the sum read back from the row's
// log partition and floored as softmax floors it.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value distillationProbability(const Lane& lane, typename Lane::Value tempered,
                                                            typename Lane::Value rowMax,
                                                            typename Lane::Value logPartition) {
  return rowSoftmaxProbability(lane, distillationPartitionTerm(lane, tempered, rowMax),
                               rowSoftmaxSumFloor(lane, lane.sdExp(logPartition)));
}

// One class's KL(teacher || student) term, pt * (lpt - lps), and 0 where pt is 0 (p log p -> 0):
// a masked teacher class has lpt = -inf.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value distillationKlTerm(const Lane& lane, typename Lane::Value teacherProbability,
                                                       typename Lane::Value teacherLogProbability,
                                                       typename Lane::Value studentLogProbability) {
  const typename Lane::Value zero = lane.constant(0.0);
  return lane.select(lane.equal(teacherProbability, zero), zero,
                     lane.multiply(teacherProbability, lane.subtract(teacherLogProbability, studentLogProbability)));
}

// The row's hard-label term: -log_softmax(s)[label], 0 for an invalid label.
template <typename Lane, typename Pred>
SD_HOST_DEVICE typename Lane::Value distillationCrossEntropyTerm(const Lane& lane, Pred validLabel,
                                                                 typename Lane::Value labelLogProbability) {
  const typename Lane::Value zero = lane.constant(0.0);
  return lane.select(validLabel, lane.subtract(zero, labelLogProbability), zero);
}

// klScale * (Σ kl / rows) + ceScale * (Σ ce / rows), the loss's one formula over the three
// factors a call fixes as lane values: a scalar lane holds them as constants (distillationLoss,
// below), a program graph reads them as the contract's scalar parameters (NormContract.cpp's
// distillationProgram). rows == 0 gives 0 / 0 = NaN.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value distillationLossOf(const Lane& lane, typename Lane::Value klSum,
                                                       typename Lane::Value ceSum, typename Lane::Value rows,
                                                       typename Lane::Value klScale, typename Lane::Value ceScale) {
  return lane.add(lane.multiply(klScale, lane.divide(klSum, rows)), lane.multiply(ceScale, lane.divide(ceSum, rows)));
}

// alpha * T^2 * (Σ kl / rows) + (1 - alpha) * (Σ ce / rows). rows == 0 gives
// 0 / 0 = NaN.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value distillationLoss(const Lane& lane, typename Lane::Value klSum,
                                                     typename Lane::Value ceSum, double rows, double alpha,
                                                     double temperature) {
  return distillationLossOf(lane, klSum, ceSum, lane.constant(rows), lane.constant(alpha * temperature * temperature),
                            lane.constant(1.0 - alpha));
}

// One class's hard-label gradient: ceScale * (softmax(s)_c - [c == label]), 0 for an invalid label, the
// scale the lane value (1 - alpha) a call fixes: a scalar lane holds it as a constant
// (distillationCrossEntropyGradient, below), a program graph reads it as the contract's scalar parameter
// (NormContract.cpp's distillationBackwardProgram).
template <typename Lane, typename Pred>
SD_HOST_DEVICE typename Lane::Value distillationCrossEntropyGradientOf(const Lane& lane, Pred validLabel,
                                                                       typename Lane::Value hardProbability,
                                                                       Pred isTarget,
                                                                       typename Lane::Value ceScale) {
  const typename Lane::Value zero = lane.constant(0.0);
  const typename Lane::Value target = lane.select(isTarget, lane.constant(1.0), zero);
  return lane.select(validLabel, lane.multiply(ceScale, lane.subtract(hardProbability, target)), zero);
}

// (1 - alpha) * (softmax(s)_c - [c == label]), 0 for an invalid label.
template <typename Lane, typename Pred>
SD_HOST_DEVICE typename Lane::Value distillationCrossEntropyGradient(const Lane& lane, Pred validLabel,
                                                                     typename Lane::Value hardProbability,
                                                                     Pred isTarget, double alpha) {
  return distillationCrossEntropyGradientOf(lane, validLabel, hardProbability, isTarget, lane.constant(1.0 - alpha));
}

// dL/ds_c = (klScale * (ps - pt) + crossEntropyGradient) * inverseRows, over the two factors a call fixes
// as lane values (klScale = alpha * T, inverseRows = 1 / rows).
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value distillationStudentGradientOf(const Lane& lane,
                                                                  typename Lane::Value studentProbability,
                                                                  typename Lane::Value teacherProbability,
                                                                  typename Lane::Value crossEntropyGradient,
                                                                  typename Lane::Value klScale,
                                                                  typename Lane::Value inverseRows) {
  const typename Lane::Value kl = lane.multiply(klScale, lane.subtract(studentProbability, teacherProbability));
  return lane.multiply(lane.add(kl, crossEntropyGradient), inverseRows);
}

// dL/ds_c = (alpha * T * (ps - pt) + crossEntropyGradient) / rows.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value distillationStudentGradient(const Lane& lane,
                                                                typename Lane::Value studentProbability,
                                                                typename Lane::Value teacherProbability,
                                                                typename Lane::Value crossEntropyGradient,
                                                                double alpha, double temperature, double rows) {
  return distillationStudentGradientOf(lane, studentProbability, teacherProbability, crossEntropyGradient,
                                       lane.constant(alpha * temperature), lane.constant(1.0 / rows));
}

// dL/dt_c = klScale * pt * ((lpt - lps) - kl_r) * inverseRows: the softmax backward
// (softmaxGradient's P * (dP - rowDot)) of the KL term with dP = lpt - lps and
// rowDot = kl_r, scaled by alpha * T / rows (the two factors a call fixes as lane values).
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value distillationTeacherGradientOf(const Lane& lane,
                                                                  typename Lane::Value teacherProbability,
                                                                  typename Lane::Value teacherLogProbability,
                                                                  typename Lane::Value studentLogProbability,
                                                                  typename Lane::Value rowKl,
                                                                  typename Lane::Value klScale,
                                                                  typename Lane::Value inverseRows) {
  const typename Lane::Value zero = lane.constant(0.0);
  const typename Lane::Value grad =
      lane.multiply(lane.multiply(klScale, teacherProbability),
                    lane.subtract(lane.subtract(teacherLogProbability, studentLogProbability), rowKl));
  // 0 where pt is 0, as distillationKlTerm: the class carries no mass, whatever its log.
  return lane.select(lane.equal(teacherProbability, zero), zero, lane.multiply(grad, inverseRows));
}

// dL/dt_c = alpha * T * pt * ((lpt - lps) - kl_r) / rows.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value distillationTeacherGradient(const Lane& lane,
                                                                typename Lane::Value teacherProbability,
                                                                typename Lane::Value teacherLogProbability,
                                                                typename Lane::Value studentLogProbability,
                                                                typename Lane::Value rowKl, double alpha,
                                                                double temperature, double rows) {
  return distillationTeacherGradientOf(lane, teacherProbability, teacherLogProbability, studentLogProbability, rowKl,
                                       lane.constant(alpha * temperature), lane.constant(1.0 / rows));
}

// Scalar host/device lane: the native CPU helper and CUDA kernels instantiate
// the templates above through it, with AccT the kernel's accumulator.
template <typename AccT>
struct ScalarDistillationLane : ScalarSoftmaxLane<AccT> {
  SD_HOST_DEVICE bool less(AccT a, AccT b) const { return a < b; }
  SD_HOST_DEVICE AccT sdExp(AccT x) const { return sd::math::sd_exp<AccT, AccT>(x); }
  SD_HOST_DEVICE AccT sdLog(AccT x) const { return sd::math::sd_log<AccT, AccT>(x); }
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_DISTILLATIONKLTEMPLATES_H
