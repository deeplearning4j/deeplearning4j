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

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_mean_sqerr_loss) || NOT_EXCLUDED(OP_absolute_difference_loss) || NOT_EXCLUDED(OP_hinge_loss) || \
    NOT_EXCLUDED(OP_huber_loss) || NOT_EXCLUDED(OP_log_loss) || NOT_EXCLUDED(OP_log_poisson_loss) ||                \
    NOT_EXCLUDED(OP_mean_pairwssqerr_loss) || NOT_EXCLUDED(OP_sigm_cross_entropy_loss) ||                           \
    NOT_EXCLUDED(OP_softmax_cross_entropy_loss) || NOT_EXCLUDED(OP_cosine_distance_loss)

#include <array/DataTypeUtils.h>
#include <helpers/ShapeUtils.h>
#include <ops/BroadcastOpsTuple.h>
#include <ops/declarable/helpers/LossReduceFold.h>

// The mean reductions of the weighted losses (ADR-0173). Every scalar they need -- the weight sum,
// the count of non-zero weights, the loss sum -- stays on the device and every division is a
// DivideNoNan: a host read (e<T>()) of a device scalar inside a CUDA graph capture skips the D2H,
// returns the stale host copy and bakes the branch it chose into every replay (the losses then
// replayed as 0). DivideNoNan by a zero denominator gives 0, the value the former host branches
// wrote. The divisions run in the accumulator type of the loss (FLOAT32 for HALF/BFLOAT16/FLOAT32,
// DOUBLE for DOUBLE), so a large weight count stays exact for half-precision losses.
// Backend-neutral: only NDArray operations, executed by the backend's own executioner.
namespace sd {
namespace ops {
namespace helpers {

void lossMeanDenominator(int reductionMode, NDArray* weights, NDArray* weightsBroad, LongType numLosses,
                         NDArray* denominator) {
  const bool scalarLikeWeight = weights->lengthOf() == 1;
  if (reductionMode == 2 && !scalarLikeWeight) {
    NDArray weightSum(weightsBroad->dataType(), weightsBroad->getContext());
    lossReduceSum(weightsBroad, &weightSum);
    weightSum.applyTransform(transform::Assign, denominator);
    return;
  }
  if (reductionMode == 2) {
    weights->applyTransform(transform::Assign, denominator);
  } else {
    NDArray count(DataType::INT64, weightsBroad->getContext());
    lossReduceCountNonZero(weightsBroad, &count);
    count.applyTransform(transform::Assign, denominator);
  }
  // Mode 2 read the single element from `weights`; mode 3 counted weightsBroad, which holds that
  // single copy only while it has not been tiled to the losses.
  const bool singleCopy = reductionMode == 2 ? scalarLikeWeight : weightsBroad->lengthOf() == 1;
  if (singleCopy) denominator->applyScalar(scalar::Multiply, static_cast<double>(numLosses), denominator);
}

void lossWeightedMean(int reductionMode, NDArray* weightedLosses, NDArray* weights, NDArray* weightsBroad,
                      NDArray* output) {
  LaunchContext* context = output->getContext();
  const DataType divisionType = DataTypeUtils::accumulatorType(output->dataType());

  NDArray lossSum(weightedLosses->dataType(), context);
  lossReduceSum(weightedLosses, &lossSum);
  NDArray mean(divisionType, context);
  lossSum.applyTransform(transform::Assign, &mean);

  NDArray denominator(divisionType, context);
  lossMeanDenominator(reductionMode, weights, weightsBroad, weightedLosses->lengthOf(), &denominator);
  mean.applyScalarArr(scalar::DivideNoNan, &denominator, &mean);
  mean.applyTransform(transform::Assign, output);
}

void lossMeanGradient(int reductionMode, NDArray* losses, NDArray* weights, NDArray* weightsBroad,
                      const std::vector<NDArray*>& derivatives, NDArray* dLdw) {
  LaunchContext* context = losses->getContext();
  const DataType divisionType = DataTypeUtils::accumulatorType(DataTypeUtils::pickFloatingType(losses->dataType()));

  NDArray denominator(divisionType, context);
  lossMeanDenominator(reductionMode, weights, weightsBroad, losses->lengthOf(), &denominator);

  // The weighted sum's derivatives, scaled by weightsBroad / denominator. The scale is brought to each
  // derivative's own type first: the broadcast executor is not mixed-type safe.
  NDArray scale(weightsBroad->shapeInfo(), divisionType, false, context);
  weightsBroad->applyTransform(transform::Assign, &scale);
  scale.applyScalarArr(scalar::DivideNoNan, &denominator, &scale);
  for (NDArray* derivative : derivatives) {
    NDArray typedScale(scale.shapeInfo(), derivative->dataType(), false, context);
    scale.applyTransform(transform::Assign, &typedScale);
    NDArray scaled(derivative->shapeInfo(), false, context);
    derivative->applyTrueBroadcast(BroadcastOpsTuple::Multiply(), &typedScale, &scaled, false);
    derivative->assign(&scaled);
  }

  // dL/dweights. Mode 2 with one weight shared by every loss: sum(E * w) / (w * N) does not depend on w.
  if (reductionMode == 2 && weights->isScalar()) {
    double zero = 0.;
    dLdw->assign(zero);
    return;
  }

  NDArray perLoss(losses->shapeInfo(), divisionType, false, context);
  losses->applyTransform(transform::Assign, &perLoss);
  if (reductionMode == 2) {
    // d/dw_i [sum(E * w) / S] = (E_i * S - sum(E * w)) / S^2
    NDArray typedWeights(weightsBroad->shapeInfo(), divisionType, false, context);
    weightsBroad->applyTransform(transform::Assign, &typedWeights);
    NDArray weighted(perLoss.shapeInfo(), false, context);
    perLoss.applyTrueBroadcast(BroadcastOpsTuple::Multiply(), &typedWeights, &weighted, false);
    NDArray weightedSum(divisionType, context);
    lossReduceSum(&weighted, &weightedSum);

    NDArray denominatorSquared(divisionType, context);
    denominator.applyPairwiseTransform(pairwise::Multiply, &denominator, &denominatorSquared);
    perLoss.applyScalarArr(scalar::Multiply, &denominator, &perLoss);
    perLoss.applyScalarArr(scalar::Subtract, &weightedSum, &perLoss);
    perLoss.applyScalarArr(scalar::DivideNoNan, &denominatorSquared, &perLoss);
  } else {
    // d/dw_i [sum(E * w) / C] = E_i / C (C does not change under a small change of a non-zero weight)
    perLoss.applyScalarArr(scalar::DivideNoNan, &denominator, &perLoss);
  }

  if (weights->isScalar()) {
    NDArray total(divisionType, context);
    lossReduceSum(&perLoss, &total);
    total.applyTransform(transform::Assign, dLdw);
  } else if (weights->isSameShape(&perLoss)) {
    perLoss.applyTransform(transform::Assign, dLdw);
  } else {
    std::vector<LongType> axesToReduceAlong =
        ShapeUtils::evalBroadcastBackwardAxis(weights->shapeInfo(), weightsBroad->shapeInfo());
    NDArray reduced(weights->shapeInfo(), divisionType, false, context);
    perLoss.reduceAlongDimension(reduce::Sum, &reduced, &axesToReduceAlong, true);
    reduced.applyTransform(transform::Assign, dLdw);
  }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
