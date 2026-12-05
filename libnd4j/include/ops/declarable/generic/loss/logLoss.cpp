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

//
// @author Yurii Shyrma (iuriish@yahoo.com), created on 23.11.2017
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_log_loss)

#include <array/NDArrayFactory.h>
#include <ops/declarable/headers/loss.h>
#include <ops/declarable/helpers/LossReduceFold.h>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(log_loss, 3, 1, false, 1, 1) {
  auto predictions = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto labels = INPUT_VARIABLE(2);

  auto output = OUTPUT_VARIABLE(0);

  int reductionMode =
      INT_ARG(0);  // 0 - "none"; 1 - "weighted_sum";  2 - "weighted_mean";  3 - "weighted_sum_by_nonzero_weights"
  double epsilon = T_ARG(0);

  // input validation
  REQUIRE_TRUE(
      labels->isSameShape(predictions), 0,
      "LOG_LOSS OP: labels and predictions arrays must have the same shapes, but got %s and %s correspondingly !",
      ShapeUtils::shapeAsString(labels).c_str(), ShapeUtils::shapeAsString(predictions).c_str());
  // weights array can be single scalar or has the same rank as labels, and must be broadcastable to labels
  REQUIRE_TRUE(weights->lengthOf() == 1 || weights->rankOf() == labels->rankOf(), 0,
               "LOG_LOSS OP: weights array should hold one element or have the same rank as labels array, but got %i and %i "
               "correspondingly!",
               weights->rankOf(), labels->rankOf());
  // check whether broadcast operation is possible for weights array
  REQUIRE_TRUE(weights->lengthOf() == 1 || ShapeUtils::areShapesBroadcastable(*weights, *labels), 0,
               "LOG_LOSS OP: shapes of weights and labels arrays should be broadcastable, but got weights = %s and "
               "labels = %s instead!",
               ShapeUtils::shapeAsString(weights).c_str(), ShapeUtils::shapeAsString(labels).c_str());
  // only 4 possible reduction modes exist
  REQUIRE_TRUE(
      reductionMode == 0 || reductionMode == 1 || reductionMode == 2 || reductionMode == 3, 0,
      "LOG_LOSS OP: reduction mode value is not acceptable, possible values are 0, 1, 2, 3, but got %i instead!",
      reductionMode);

  // E is held in the output's floating type (LossReductionContract): integer or bool predictions/labels are
  // widened before the same-type kernels, never combined in their own storage.
  const DataType lossType = DataTypeUtils::pickFloatingType(predictions->dataType());
  NDArray* const predictionsIn = predictions;
  NDArray* const labelsIn = labels;
  if (predictions->dataType() != lossType) predictions = predictions->cast(lossType);
  if (labels->dataType() != lossType) labels = labels->cast(lossType);

  // weights is only ever consumed through applyTrueBroadcast(Multiply, ...) against E/EWeighted, both
  // held in lossType. The broadcast executor dispatches its kernel template from X's dtype alone and
  // reinterprets Y's raw bytes as that same type when Y's actual dtype differs (see
  // NativeOpExecutioner::execBroadcast) -- it is not mixed-dtype safe. Widen weights the same way
  // predictions/labels are widened above, or an un-cast integer/BOOL weights array corrupts EWeighted.
  NDArray* const weightsIn = weights;
  if (weights->dataType() != lossType) weights = weights->cast(lossType);
  NDArray* const weightsOwnRank = weights;
  weights = sd::ops::helpers::lossScalarWeights(weights, block.launchContext());

  // perform weights broadcasting/tile to predictions if needed
  auto weightsBroad = weights;
  if (!weights->isScalar() && !weights->isSameShape(predictions))
    weightsBroad = new NDArray(weights->tileToShape(predictions->shapeInfo()));

  // E = -labels * log(predictions + epsilon) - (1 - labels) * log(1 + epsilon - predictions)
  // All intermediates are stack-allocated using the same shapeInfo as predictions.
  auto ctx = block.launchContext();
  NDArray predPlusEps(predictions->shapeInfo(), false, ctx);
  NDArray logPredPlusEps(predictions->shapeInfo(), false, ctx);
  NDArray negLabels(predictions->shapeInfo(), false, ctx);
  NDArray term1(predictions->shapeInfo(), false, ctx);
  NDArray oneMinusLabels(predictions->shapeInfo(), false, ctx);
  NDArray epsMinusPred(predictions->shapeInfo(), false, ctx);
  NDArray logOnePlusEpsMinusPred(predictions->shapeInfo(), false, ctx);
  NDArray term2(predictions->shapeInfo(), false, ctx);
  NDArray E(predictions->shapeInfo(), false, ctx);

  // predPlusEps = predictions + epsilon
  predictions->applyScalar(scalar::Add, epsilon, &predPlusEps);
  // logPredPlusEps = log(predictions + epsilon)
  predPlusEps.applyTransform(transform::Log, &logPredPlusEps);
  // negLabels = -labels
  labels->applyTransform(transform::Neg, &negLabels);
  // term1 = -labels * log(predictions + epsilon)
  negLabels.applyPairwiseTransform(pairwise::Multiply, &logPredPlusEps, &term1);
  // oneMinusLabels = 1 - labels
  labels->applyScalar(scalar::ReverseSubtract, 1.0, &oneMinusLabels);
  // epsMinusPred = epsilon - predictions
  predictions->applyScalar(scalar::ReverseSubtract, epsilon, &epsMinusPred);
  // logOnePlusEpsMinusPred = log1p(epsilon - predictions): forming 1 + epsilon - p first
  // rounds a small prediction (and epsilon itself) away before the log sees it
  epsMinusPred.applyTransform(transform::Log1p, &logOnePlusEpsMinusPred);
  // term2 = (1 - labels) * log(1 + epsilon - predictions)
  oneMinusLabels.applyPairwiseTransform(pairwise::Multiply, &logOnePlusEpsMinusPred, &term2);
  // E = term1 - term2
  term1.applyPairwiseTransform(pairwise::Subtract, &term2, &E);

  // multiply E by weights
  {
    NDArray EWeighted(E.shapeInfo(), false, block.launchContext());
    E.applyTrueBroadcast(BroadcastOpsTuple::Multiply(), weightsBroad, &EWeighted, false);
    E.assign(&EWeighted);
  }

  switch (reductionMode) {
    case 0: {  // 0 - "none", un-reduced weighted losses with the same shape as labels.
      output->assign(&E);
      break;
    }
    case 1: {  // 1 - "weighted_sum", output is scalar and equal to sum of all elements of E array
      sd::ops::helpers::lossReduceSum(&E, output);
      break;
    }
    case 2:    // 2 - "weighted_mean": sum(E) / sum(weights), 0 when the weights sum to 0
    case 3: {  // 3 - "weighted_sum_by_nonzero_weights": sum(E) / count_nonzero(weights)
      sd::ops::helpers::lossWeightedMean(reductionMode, &E, weights, weightsBroad, output);
      break;
    }
  }

  if (weightsBroad != weights) delete weightsBroad;
  if (weights != weightsOwnRank) delete weights;
  if (weightsOwnRank != weightsIn) delete weightsOwnRank;
  if (predictions != predictionsIn) delete predictions;
  if (labels != labelsIn) delete labels;

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
DECLARE_TYPES(log_loss) {
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING);
   getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS}); }

//////////////////////////////////////////////////////////////////////////
DECLARE_SHAPE_FN(log_loss) {
  auto predictionsShapeInfo = inputShape->at(0);
  auto weightsShapeInfo = inputShape->at(1);
  auto labelsShapeInfo = inputShape->at(2);

  // labels and predictions must have the same shapes
  REQUIRE_TRUE(
      shape::shapeEquals(labelsShapeInfo, predictionsShapeInfo), 0,
      "LOG_LOSS OP: labels and predictions arrays must have the same shapes, but got %s and %s correspondingly !",
      ShapeUtils::shapeAsString(labelsShapeInfo).c_str(), ShapeUtils::shapeAsString(predictionsShapeInfo).c_str());
  // weights array can be single scalar or has the same rank as labels, and must be broadcastable to labels
  REQUIRE_TRUE(shape::length(weightsShapeInfo) == 1 || shape::rank(weightsShapeInfo) == shape::rank(labelsShapeInfo), 0,
               "LOG_LOSS OP: weights array should hold one element or have the same rank as labels array, but got %i and %i "
               "correspondingly!",
               shape::rank(weightsShapeInfo), shape::rank(labelsShapeInfo));
  // check whether broadcast operation is possible for weights array
  REQUIRE_TRUE(
      shape::length(weightsShapeInfo) == 1 || ShapeUtils::areShapesBroadcastable(weightsShapeInfo, labelsShapeInfo), 0,
      "LOG_LOSS OP: shapes of weights and labels arrays should be broadcastable, but got weights = %s and labels = %s "
      "instead!",
      ShapeUtils::shapeAsString(weightsShapeInfo).c_str(), ShapeUtils::shapeAsString(labelsShapeInfo).c_str());

  DataType outType = DataTypeUtils::pickFloatingType(ArrayOptions::dataType(predictionsShapeInfo));
  LongType* outShapeInfo = nullptr;

  if (INT_ARG(0) != 0)  // in this case output is scalar
    outShapeInfo = ConstantShapeHelper::getInstance().scalarShapeInfo(outType);
  else {  // in this case output has the same shape as labels and predictions
    outShapeInfo = ConstantShapeHelper::getInstance()
                       .bufferForShapeInfo(outType, shape::order(labelsShapeInfo), shape::rank(labelsShapeInfo),
                                           shape::shapeOf(labelsShapeInfo))
                       ->primary();
  }
  return SHAPELIST(outShapeInfo);
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(log_loss_grad, 3, 3, false, 1, 1) {
  auto predictions = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto labels = INPUT_VARIABLE(2);

  auto dLdp = OUTPUT_VARIABLE(0);  // dL/dpredictions
  auto dLdw = OUTPUT_VARIABLE(1);  // dL/dweights
  auto dLdl = OUTPUT_VARIABLE(2);  // dL/dlabels

  int reductionMode =
      INT_ARG(0);  // 0 - "none"; 1 - "weighted_sum";  2 - "weighted_mean";  3 - "weighted_sum_by_nonzero_weights"
  // take into account Alex's proposition to treat "none" the same as "weighted_sum" mode when calculating gradients
  if (reductionMode == 0) reductionMode = 1;

  double epsilon = T_ARG(0);

  // input validation
  REQUIRE_TRUE(
      labels->isSameShape(predictions), 0,
      "LOG_LOSS_GRAD OP: labels and predictions arrays must have the same shapes, but got %s and %s correspondingly !",
      ShapeUtils::shapeAsString(labels).c_str(), ShapeUtils::shapeAsString(predictions).c_str());
  // weights array can be single scalar or has the same rank as labels, and must be broadcastable to labels
  REQUIRE_TRUE(weights->lengthOf() == 1 || weights->rankOf() == labels->rankOf(), 0,
               "LOG_LOSS_GRAD OP: weights array should hold one element or have the same rank as labels array, but got %i and "
               "%i correspondingly!",
               weights->rankOf(), labels->rankOf());
  // check whether broadcast operation is possible for weights array
  REQUIRE_TRUE(weights->lengthOf() == 1 || ShapeUtils::areShapesBroadcastable(*weights, *labels), 0,
               "LOG_LOSS_GRAD OP: shapes of weights and labels arrays should be broadcastable, but got weights = %s "
               "and labels = %s instead!",
               ShapeUtils::shapeAsString(weights).c_str(), ShapeUtils::shapeAsString(labels).c_str());
  // only 4 possible reduction modes exist
  REQUIRE_TRUE(
      reductionMode == 0 || reductionMode == 1 || reductionMode == 2 || reductionMode == 3, 0,
      "LOG_LOSS_GRAD OP: reduction mode value is not acceptable, possible values are 0, 1, 2, 3, but got %i instead!",
      reductionMode);

  // weightsBroad broadcasts against dLdp/E below, both held in predictions' floating loss type. The
  // broadcast executor is not mixed-dtype safe (it dispatches from X's dtype alone and reinterprets
  // Y's raw bytes when Y differs), so weights must be widened the same way the forward op widens it.
  const DataType lossType = DataTypeUtils::pickFloatingType(predictions->dataType());
  NDArray* const weightsIn = weights;
  if (weights->dataType() != lossType) weights = weights->cast(lossType);
  // One weight shared by every loss is a rank-0 scalar below, and so is its gradient until it is
  // assigned to dLdw, which keeps the shape the weights were passed in (ADR-0173).
  NDArray* const weightsOwnRank = weights;
  weights = sd::ops::helpers::lossScalarWeights(weights, block.launchContext());
  NDArray* const dLdwOwnRank = dLdw;
  if (weights != weightsOwnRank) dLdw = new NDArray(dLdw->dataType(), block.launchContext());

  // perform weights broadcasting/tile to labels if needed
  auto weightsBroad = weights;
  if (!weights->isScalar() && !weights->isSameShape(predictions))
    weightsBroad = new NDArray(weights->tileToShape(predictions->shapeInfo()));

  auto ctx = block.launchContext();

  // Stack-allocated intermediates shaped like predictions
  NDArray predictPlusEps(predictions->shapeInfo(), false, ctx);
  NDArray oneMinusLabels(predictions->shapeInfo(), false, ctx);
  NDArray onePlusEpsMinusPredict(predictions->shapeInfo(), false, ctx);

  // predictPlusEps = predictions + epsilon
  predictions->applyScalar(scalar::Add, epsilon, &predictPlusEps);
  // oneMinusLabels = 1 - labels
  labels->applyScalar(scalar::ReverseSubtract, 1.0, &oneMinusLabels);
  // onePlusEpsMinusPredict = (1 + epsilon) - predictions
  predictions->applyScalar(scalar::ReverseSubtract, (1.0 + epsilon), &onePlusEpsMinusPredict);

  // dE_i/dp_i = (1-y_i)/(1-p_i+eps) - y_i/(p_i+eps)
  {
    NDArray oneMinusDiv(predictions->shapeInfo(), false, ctx);
    NDArray labelsDiv(predictions->shapeInfo(), false, ctx);
    oneMinusLabels.applyPairwiseTransform(pairwise::Divide, &onePlusEpsMinusPredict, &oneMinusDiv);
    labels->applyPairwiseTransform(pairwise::Divide, &predictPlusEps, &labelsDiv);
    oneMinusDiv.applyPairwiseTransform(pairwise::Subtract, &labelsDiv, dLdp);
  }

  // dE_i/dy_i = log((1+2eps)/(p_i+eps) - 1)
  {
    double onePlus2Eps = 1. + 2. * epsilon;
    NDArray ratio(predictions->shapeInfo(), false, ctx);
    NDArray ratioMinus1(predictions->shapeInfo(), false, ctx);
    predictPlusEps.applyScalar(scalar::ReverseDivide, onePlus2Eps, &ratio);
    ratio.applyScalar(scalar::Subtract, 1.0, &ratioMinus1);
    ratioMinus1.applyTransform(transform::Log, dLdl);
  }

  // Compute E for gradient calculations
  // E = -labels * log(predictions + epsilon) - (1 - labels) * log(1 + epsilon - predictions)
  NDArray E(predictions->shapeInfo(), false, ctx);
  {
    NDArray logPredPlusEps(predictions->shapeInfo(), false, ctx);
    NDArray logOnePlusEpsMinusPred(predictions->shapeInfo(), false, ctx);
    NDArray negLabels(predictions->shapeInfo(), false, ctx);
    NDArray term1(predictions->shapeInfo(), false, ctx);
    NDArray term2(predictions->shapeInfo(), false, ctx);

    predictPlusEps.applyTransform(transform::Log, &logPredPlusEps);
    // log1p(epsilon - p), as in the forward op
    predictions->applyScalar(scalar::ReverseSubtract, epsilon, &logOnePlusEpsMinusPred);
    logOnePlusEpsMinusPred.applyTransform(transform::Log1p, &logOnePlusEpsMinusPred);
    labels->applyTransform(transform::Neg, &negLabels);
    negLabels.applyPairwiseTransform(pairwise::Multiply, &logPredPlusEps, &term1);
    oneMinusLabels.applyPairwiseTransform(pairwise::Multiply, &logOnePlusEpsMinusPred, &term2);
    term1.applyPairwiseTransform(pairwise::Subtract, &term2, &E);
  }

  // process 3 possible reduction modes below
  switch (reductionMode) {
    case 1: {  // 1 - "none" and "weighted_sum", output is scalar and equal to sum of all elements of E array

      {
        NDArray dLdpW(dLdp->shapeInfo(), false, ctx);
        dLdp->applyTrueBroadcast(BroadcastOpsTuple::Multiply(), weightsBroad, &dLdpW, false);
        dLdp->assign(&dLdpW);
        NDArray dLdlW(dLdl->shapeInfo(), false, ctx);
        dLdl->applyTrueBroadcast(BroadcastOpsTuple::Multiply(), weightsBroad, &dLdlW, false);
        dLdl->assign(&dLdlW);
      }

      if (weights->isScalar()) {
        NDArray eSum(dLdw->dataType(), ctx);
        sd::ops::helpers::lossReduceSum(&E, &eSum);
        dLdw->assign(&eSum);
      } else if (weights != weightsBroad) {
        std::vector<LongType> axesToReduceAlong =
            ShapeUtils::evalBroadcastBackwardAxis(weights->shapeInfo(), weightsBroad->shapeInfo());
        E.reduceAlongDimension(reduce::Sum, dLdw, &axesToReduceAlong, true);
      } else {
        dLdw->assign(&E);
      }

      break;
    }
    case 2:    // 2 - "weighted_mean": sum(E * w) / sum(weights), 0 when the weights sum to 0
    case 3: {  // 3 - "weighted_sum_by_nonzero_weights": sum(E * w) / count_nonzero(weights)
      sd::ops::helpers::lossMeanGradient(reductionMode, &E, weights, weightsBroad, {dLdp, dLdl}, dLdw);
      break;
    }
  }

  if (weightsBroad != weights) delete weightsBroad;
  if (weights != weightsOwnRank) delete weights;
  if (weightsOwnRank != weightsIn) delete weightsOwnRank;
  if (dLdw != dLdwOwnRank) {
    dLdwOwnRank->assign(dLdw);
    delete dLdw;
  }

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
DECLARE_TYPES(log_loss_grad) {
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
  // Every operand admits numeric/BOOL (plus legalized FP8), as in log_loss. predictions (0) and labels (2) are VALUE inputs:
  // DeclarableOp::execute converts them to dLdp's floating type before the body runs (ADR-0131).
  // weights (1) keeps its own body cast.
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->setValueInputs({0, 2});
}

//////////////////////////////////////////////////////////////////////////
DECLARE_SHAPE_FN(log_loss_grad) {
  auto predictionsShapeInfo = inputShape->at(0);
  auto weightsShapeInfo = inputShape->at(1);
  auto labelsShapeInfo = inputShape->at(2);

  // labels and predictions must have the same shapes
  REQUIRE_TRUE(
      shape::shapeEquals(labelsShapeInfo, predictionsShapeInfo), 0,
      "LOG_LOSS_GRAD OP: labels and predictions arrays must have the same shapes, but got %s and %s correspondingly !",
      ShapeUtils::shapeAsString(labelsShapeInfo).c_str(), ShapeUtils::shapeAsString(predictionsShapeInfo).c_str());
  // weights array can be single scalar or has the same rank as labels, and must be broadcastable to labels
  REQUIRE_TRUE(shape::length(weightsShapeInfo) == 1 || shape::rank(weightsShapeInfo) == shape::rank(labelsShapeInfo), 0,
               "LOG_LOSS_GRAD OP: weights array should hold one element or have the same rank as labels array, but got %i and "
               "%i correspondingly!",
               shape::rank(weightsShapeInfo), shape::rank(labelsShapeInfo));
  // check whether broadcast operation is possible for weights array
  REQUIRE_TRUE(
      shape::length(weightsShapeInfo) == 1 || ShapeUtils::areShapesBroadcastable(weightsShapeInfo, labelsShapeInfo), 0,
      "LOG_LOSS_GRAD OP: shapes of weights and labels arrays should be broadcastable, but got weights = %s and labels "
      "= %s instead!",
      ShapeUtils::shapeAsString(weightsShapeInfo).c_str(), ShapeUtils::shapeAsString(labelsShapeInfo).c_str());

  DataType outType = DataTypeUtils::pickFloatingType(ArrayOptions::dataType(predictionsShapeInfo));

  auto dLdpShapeInfo = ShapeBuilders::copyShapeInfoAndType(predictionsShapeInfo, outType, false, block.getWorkspace());
  auto dLdwShapeInfo = ShapeBuilders::copyShapeInfoAndType(weightsShapeInfo, outType, false, block.getWorkspace());
  auto dLdlShapeInfo = ShapeBuilders::copyShapeInfoAndType(labelsShapeInfo, outType, false, block.getWorkspace());

  auto dLdpResult = CONSTANT(dLdpShapeInfo);
  auto dLdwResult = CONSTANT(dLdwShapeInfo);
  auto dLdlResult = CONSTANT(dLdlShapeInfo);
  delete[] dLdpShapeInfo;
  delete[] dLdwShapeInfo;
  delete[] dLdlShapeInfo;
  return SHAPELIST(dLdpResult, dLdwResult, dLdlResult);
}

}  // namespace ops
}  // namespace sd

#endif
