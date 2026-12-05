#pragma clang diagnostic push
#pragma ide diagnostic ignored "cert-err58-cpp"

/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// @author Yurii Shyrma (iuriish@yahoo.com), created on 24.11.2017
// @author Paul Dubs
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_mean_pairwssqerr_loss)

#include <array/NDArrayFactory.h>
#include <ops/declarable/headers/loss.h>
#include <ops/declarable/helpers/LossReduceFold.h>

#include <numeric>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
// SAFETY NOTE: NDArray binary operators (operator*, operator-, etc.) return NDArray*.
// The rvalue (&&) overloads do in-place operations and return the INPUT pointer.
// This means: `NDArray* result = (*ptr) * scalar;` when ptr is dereferenced
// produces an rvalue, and `result == ptr`. Deleting both causes double-free.
//
// SAFE PATTERN: Use applyScalar/applyPairwiseTransform/reduceAlongDimension
// with explicit output arrays. Never use binary operators on heap-allocated arrays.
// All these methods take NDArray* (pointers), not NDArray& (references).

CUSTOM_OP_IMPL(mean_pairwssqerr_loss, 3, 1, false, 0, 1) {
  auto predictions = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto labels = INPUT_VARIABLE(2);

  auto output = OUTPUT_VARIABLE(0);

  int reductionMode =
      INT_ARG(0);  // 0 - "none"; 1 - "weighted_sum";  2 - "weighted_mean";  3 - "weighted_sum_by_nonzero_weights"

  // input validation
  REQUIRE_TRUE(labels->isSameShape(predictions), 0,
               "MEAN_PAIRWSSQERR_LOSS OP: labels and predictions arrays must have the same shapes, but got %s and %s "
               "correspondingly !",
               ShapeUtils::shapeAsString(labels).c_str(), ShapeUtils::shapeAsString(predictions).c_str());
  REQUIRE_TRUE(reductionMode == 0 || reductionMode == 1 || reductionMode == 2 || reductionMode == 3, 0,
               "MEAN_PAIRWSSQERR_LOSS OP: reduction mode value is not acceptable, possible values are 0, 1, 2, 3, but "
               "got %i instead!",
               reductionMode);

  if (labels->rankOf() == 1) {
    double zero = 0.0;
    output->assign(zero);
    return Status::OK;
  }

  std::vector<LongType> zero = {0};
  auto reductionIdx = ShapeUtils::evalDimsToExclude(labels->rankOf(), 1, zero.data());

  // The pairs are formed inside one example over every element of it: [batch, d0, ..., dN] data has
  // n = d0 * ... * dN, the element count the sums below (every axis but the batch axis) run over.
  auto n = double(labels->sizeAt(0) == 0 ? 0 : labels->lengthOf() / labels->sizeAt(0));

  // diffs = predictions - labels (stack-allocated, we own it)
  NDArray diffs(predictions->shapeInfo(), false, block.launchContext());
  predictions->applyPairwiseTransform(pairwise::Subtract, labels, &diffs);

  // diffsSquared = diffs * diffs
  NDArray diffsSquared(diffs.shapeInfo(), false, block.launchContext());
  diffs.applyPairwiseTransform(pairwise::Multiply, &diffs, &diffsSquared);

  // sumOfSquares = sum(diffsSquared, reductionIdx, keepDims=true)
  auto sumOfSquaresPtr = diffsSquared.reduceAlongDimension(reduce::Sum, reductionIdx, true);

  // squareOfSum = (sum(diffs, reductionIdx, keepDims=true))^2
  auto squareOfSumPtr = diffs.reduceAlongDimension(reduce::Sum, reductionIdx, true);
  squareOfSumPtr->applyScalar(scalar::Pow, 2, squareOfSumPtr);

  delete reductionIdx;

  // E is the mean over the n(n-1)/2 unordered pairs i<j of ((p_i - p_j) - (l_i - l_j))^2.
  // With d = p - l, sum_{i<j} (d_i - d_j)^2 = n*sum(d^2) - sum(d)^2, so
  // E = ((sumOfSquares * n) - squareOfSum) * (2 / (n * (n - 1)))
  // Step 1: sumOfSquaresTimesN = sumOfSquares * n
  NDArray sumOfSquaresTimesN(sumOfSquaresPtr->shapeInfo(), false, block.launchContext());
  sumOfSquaresPtr->applyScalar(scalar::Multiply, n, &sumOfSquaresTimesN);
  delete sumOfSquaresPtr;

  // Step 2: numerator = sumOfSquaresTimesN - squareOfSum
  NDArray numerator(sumOfSquaresTimesN.shapeInfo(), false, block.launchContext());
  sumOfSquaresTimesN.applyPairwiseTransform(pairwise::Subtract, squareOfSumPtr, &numerator);
  delete squareOfSumPtr;

  // Step 3: E = numerator * (2 / (n * (n - 1))). An example of one element has no pair and loss 0 (TF's
  // div_no_nan); 2 / (n * (n - 1)) would be +inf there and E = 0 * inf = NaN.
  const double pairScale = n > 1.0 ? 2.0 / (n * (n - 1.0)) : 0.0;
  NDArray E(numerator.shapeInfo(), false, block.launchContext());
  numerator.applyScalar(scalar::Multiply, pairScale, &E);

  // weights validation
  REQUIRE_TRUE(weights->lengthOf() == 1 || weights->rankOf() == E.rankOf(), 0,
               "MEAN_PAIRWSSQERR_LOSS OP: weights array should hold one element or have the same rank as results array, "
               "but got %i and %i correspondingly!",
               weights->rankOf(), E.rankOf());
  REQUIRE_TRUE(weights->lengthOf() == 1 || ShapeUtils::areShapesBroadcastable(*weights, E), 0,
               "MEAN_PAIRWSSQERR_LOSS OP: shapes of weights and labels arrays should be broadcastable, but got "
               "weights = %s and results = %s instead!",
               ShapeUtils::shapeAsString(weights).c_str(), ShapeUtils::shapeAsString(&E).c_str());

  // E is held in the loss type; the broadcast executor is not mixed-type safe, so weights of another
  // type are widened to it before they multiply E (ADR-0173).
  NDArray* const weightsIn = weights;
  if (weights->dataType() != E.dataType()) weights = weights->cast(E.dataType());

  // perform weights broadcasting/tile to labels if needed
  NDArray* const weightsOwnRank = weights;
  weights = sd::ops::helpers::lossScalarWeights(weights, block.launchContext());
  NDArray* weightsBroad = weights;
  bool ownWeightsBroad = false;
  if (!weights->isScalar() && !weights->isSameShape(E)) {
    weightsBroad = new NDArray(weights->tileToShape(E.shapeInfo()));
    ownWeightsBroad = true;
  }

  {
    NDArray EWeighted(E.shapeInfo(), false, block.launchContext());
    E.applyTrueBroadcast(BroadcastOpsTuple::Multiply(), weightsBroad, &EWeighted, false);
    E.assign(&EWeighted);
  }

  switch (reductionMode) {
    case 0:  // "none"
      output->assign(&E);
      break;

    case 1: {  // "weighted_sum"
      sd::ops::helpers::lossReduceSum(&E, output);
      break;
    }
    case 2:    // "weighted_mean": sum(E) / sum(weights), 0 when the weights sum to 0 (E is weighted above)
    case 3: {  // "weighted_sum_by_nonzero_weights": sum(E) / count_nonzero(weights)
      sd::ops::helpers::lossWeightedMean(reductionMode, &E, weights, weightsBroad, output);
      break;
    }
  }

  if (ownWeightsBroad) delete weightsBroad;
  if (weights != weightsOwnRank) delete weights;
  if (weightsOwnRank != weightsIn) delete weightsOwnRank;

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
DECLARE_TYPES(mean_pairwssqerr_loss) {
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING);
  // predictions (0), weights (1), and labels (2) are VALUE inputs: ValueInputDtypeGuard widens integer/bool
  // and mixed-float operands to the floating compute join before the body runs, preventing integer truncation
  // of pairScale and narrowing of wider weights/labels.
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->setValueInputs({0, 1, 2});
}

//////////////////////////////////////////////////////////////////////////
DECLARE_SHAPE_FN(mean_pairwssqerr_loss) {
  auto predictionsShapeInfo = inputShape->at(0);
  auto weightsShapeInfo = inputShape->at(1);
  auto labelsShapeInfo = inputShape->at(2);

  REQUIRE_TRUE(shape::shapeEquals(labelsShapeInfo, predictionsShapeInfo), 0,
               "MEAN_PAIRWSSQERR_LOSS OP: labels and predictions arrays must have the same shapes, but got %s and %s "
               "correspondingly !",
               ShapeUtils::shapeAsString(labelsShapeInfo).c_str(),
               ShapeUtils::shapeAsString(predictionsShapeInfo).c_str());
  DataType outType = DataTypeUtils::pickFloatingType(ArrayOptions::dataType(predictionsShapeInfo));
  LongType  *outShapeInfo = nullptr;

  if (INT_ARG(0) != 0)  // in this case output is scalar
    outShapeInfo = ConstantShapeHelper::getInstance().scalarShapeInfo(outType);
  else {  // one loss per example: every axis but the batch axis is reduced and kept as 1, as the op's own E is
    // ([batch, 1] for rank-2 data, which is what dropping the last axis as an old-style vector gave too)
    const int rank = shape::rank(predictionsShapeInfo);
    std::vector<LongType> dimensions = {-1};
    if (rank > 1) {
      dimensions.resize(rank - 1);
      std::iota(dimensions.begin(), dimensions.end(), 1);
    }
    outShapeInfo = ShapeUtils::evalReduceShapeInfo(shape::order(predictionsShapeInfo), &dimensions, predictionsShapeInfo,
                                                   outType, rank > 1, rank == 1, block.getWorkspace());

    REQUIRE_TRUE(shape::length(weightsShapeInfo) == 1 || shape::rank(weightsShapeInfo) == shape::rank(outShapeInfo), 0,
                 "MEAN_PAIRWSSQERR_LOSS OP: weights array should hold one element or have the same rank as output array, but "
                 "got %i and %i correspondingly!",
                 shape::rank(weightsShapeInfo), shape::rank(outShapeInfo));
    REQUIRE_TRUE(
        shape::length(weightsShapeInfo) == 1 || ShapeUtils::areShapesBroadcastable(weightsShapeInfo, outShapeInfo), 0,
        "MEAN_PAIRWSSQERR_LOSS OP: shapes of weights and output arrays should be broadcastable, but got weights = %s "
        "and output = %s instead!",
        ShapeUtils::shapeAsString(weightsShapeInfo).c_str(), ShapeUtils::shapeAsString(outShapeInfo).c_str());
  }

  return SHAPELIST(outShapeInfo);
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(mean_pairwssqerr_loss_grad, 3, 3, false, 0, 1) {
  auto predictions = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto labels = INPUT_VARIABLE(2);

  auto dLdp = OUTPUT_VARIABLE(0);  // dL/dpredictions
  auto dLdw = OUTPUT_VARIABLE(1);  // dL/dweights
  auto dLdl = OUTPUT_VARIABLE(2);  // dL/dlabels

  int reductionMode =
      INT_ARG(0);  // 0 - "none"; 1 - "weighted_sum";  2 - "weighted_mean";  3 - "weighted_sum_by_nonzero_weights"
  if (reductionMode == 0) reductionMode = 1;

  REQUIRE_TRUE(labels->isSameShape(predictions), 0,
               "MEAN_PAIRWSSQERR_LOSS_GRAD OP: labels and predictions arrays must have the same shapes, but got %s and "
               "%s correspondingly !",
               ShapeUtils::shapeAsString(labels).c_str(), ShapeUtils::shapeAsString(predictions).c_str());
  REQUIRE_TRUE(reductionMode == 0 || reductionMode == 1 || reductionMode == 2 || reductionMode == 3, 0,
               "MEAN_PAIRWSSQERR_LOSS_GRAD OP: reduction mode value is not acceptable, possible values are 0, 1, 2, 3, "
               "but got %i instead!",
               reductionMode);

  // Rank-1 data has no example axis: the forward op's loss is the constant 0, so are its derivatives.
  if (labels->rankOf() == 1) {
    double zero = 0.0;
    dLdp->assign(zero);
    dLdw->assign(zero);
    dLdl->assign(zero);
    return Status::OK;
  }

  // The pairs are formed inside one example over every element of it: [batch, d0, ..., dN] data has
  // n = d0 * ... * dN, the element count the sums below (every axis but the batch axis) run over.
  auto n = double(labels->sizeAt(0) == 0 ? 0 : labels->lengthOf() / labels->sizeAt(0));
  // An example of one element has no pair: its loss and derivatives are 0 (TF's div_no_nan), where
  // 2 / (n * (n - 1)) would be +inf.
  const double pairScale = n > 1.0 ? 2.0 / (n * (n - 1.0)) : 0.0;

  // diffs = predictions - labels
  NDArray diffs(predictions->shapeInfo(), false, block.launchContext());
  predictions->applyPairwiseTransform(pairwise::Subtract, labels, &diffs);

  std::vector<LongType> dims2 = {0};
  auto reductionIdx = ShapeUtils::evalDimsToExclude(labels->rankOf(), 1, dims2.data());

  // diffsSquared = diffs * diffs
  NDArray diffsSquared(diffs.shapeInfo(), false, block.launchContext());
  diffs.applyPairwiseTransform(pairwise::Multiply, &diffs, &diffsSquared);

  // sumOfSquares
  auto sumOfSquaresPtr = diffsSquared.reduceAlongDimension(reduce::Sum, reductionIdx, true);

  // squareOfSum = (sum(diffs))^2
  auto squareOfSumPtr = diffs.reduceAlongDimension(reduce::Sum, reductionIdx, true);
  squareOfSumPtr->applyScalar(scalar::Pow, 2, squareOfSumPtr);

  // E = ((sumOfSquares * n) - squareOfSum) * (2 / (n * (n - 1))), the mean over unordered pairs
  NDArray sumOfSquaresTimesN(sumOfSquaresPtr->shapeInfo(), false, block.launchContext());
  sumOfSquaresPtr->applyScalar(scalar::Multiply, n, &sumOfSquaresTimesN);
  delete sumOfSquaresPtr;

  NDArray eTerm1(sumOfSquaresTimesN.shapeInfo(), false, block.launchContext());
  sumOfSquaresTimesN.applyPairwiseTransform(pairwise::Subtract, squareOfSumPtr, &eTerm1);
  delete squareOfSumPtr;

  NDArray E(eTerm1.shapeInfo(), false, block.launchContext());
  eTerm1.applyScalar(scalar::Multiply, pairScale, &E);

  // Compute gradients for predictions
  auto sumPredPtr = predictions->reduceAlongDimension(reduce::Sum, reductionIdx, true);
  auto sumLabelPtr = labels->reduceAlongDimension(reduce::Sum, reductionIdx, true);

  delete reductionIdx;

  // dLdpTemp = dE/dp = ((diffs * n) - sumDiff) * (4 / (n * (n - 1)))
  // where sumDiff = sumPred - sumLabel (broadcast [batch,1] -> [batch,features])
  // Use applyTrueBroadcast since sumPredPtr/sumLabelPtr are [batch,1] and diffs is [batch,features]
  NDArray diffsTimesN(diffs.shapeInfo(), false, block.launchContext());
  diffs.applyScalar(scalar::Multiply, n, &diffsTimesN);

  // sumDiff = sumPred - sumLabel  (both [batch,1])
  NDArray sumDiff(sumPredPtr->shapeInfo(), false, block.launchContext());
  sumPredPtr->applyPairwiseTransform(pairwise::Subtract, sumLabelPtr, &sumDiff);
  delete sumPredPtr;
  delete sumLabelPtr;

  // term = diffsTimesN - sumDiff (broadcast sumDiff from [batch,1] to [batch,features])
  NDArray term2(diffsTimesN.shapeInfo(), false, block.launchContext());
  diffsTimesN.applyTrueBroadcast(BroadcastOpsTuple::Subtract(), &sumDiff, &term2, false);

  term2.applyScalar(scalar::Multiply, 2.0 * pairScale, dLdp);

  // weights validation
  REQUIRE_TRUE(weights->lengthOf() == 1 || weights->rankOf() == E.rankOf(), 0,
               "MEAN_PAIRWSSQERR_LOSS_GRAD OP: weights array should hold one element or have the same rank as results array, "
               "but got %i and %i correspondingly!",
               weights->rankOf(), E.rankOf());
  REQUIRE_TRUE(weights->lengthOf() == 1 || ShapeUtils::areShapesBroadcastable(*weights, E), 0,
               "MEAN_PAIRWSSQERR_LOSS_GRAD OP: shapes of weights and labels arrays should be broadcastable, but got "
               "weights = %s and results = %s instead!",
               ShapeUtils::shapeAsString(weights).c_str(), ShapeUtils::shapeAsString(&E).c_str());

  // E and dLdp are held in the loss type; weights of another type are widened to it before they
  // multiply them (the broadcast executor is not mixed-type safe).
  NDArray* const weightsIn = weights;
  if (weights->dataType() != E.dataType()) weights = weights->cast(E.dataType());

  // perform weights broadcasting/tile to labels if needed
  // One weight shared by every loss is a rank-0 scalar below, and so is its gradient until it is
  // assigned to dLdw, which keeps the shape the weights were passed in (ADR-0173).
  NDArray* const weightsOwnRank = weights;
  weights = sd::ops::helpers::lossScalarWeights(weights, block.launchContext());
  NDArray* const dLdwOwnRank = dLdw;
  if (weights != weightsOwnRank) dLdw = new NDArray(dLdw->dataType(), block.launchContext());
  NDArray* weightsBroad = weights;
  bool ownWeightsBroad = false;
  if (!weights->isScalar() && !weights->isSameShape(E)) {
    weightsBroad = new NDArray(weights->tileToShape(E.shapeInfo()));
    ownWeightsBroad = true;
  }

  switch (reductionMode) {
    case 1: {  // "none" and "weighted_sum"
      {
        NDArray dLdpW(dLdp->shapeInfo(), false, block.launchContext());
        dLdp->applyTrueBroadcast(BroadcastOpsTuple::Multiply(), weightsBroad, &dLdpW, false);
        dLdp->assign(&dLdpW);
      }

      if (weights->isScalar()) {
        NDArray eSum(dLdw->dataType(), block.launchContext());
        sd::ops::helpers::lossReduceSum(&E, &eSum);
        dLdw->assign(&eSum);
      } else if (weights != weightsBroad) {
        auto axesToReduceAlong =
            ShapeUtils::evalBroadcastBackwardAxis(weights->shapeInfo(), weightsBroad->shapeInfo());
        E.reduceAlongDimension(reduce::Sum, dLdw, &axesToReduceAlong, true);
      } else
        dLdw->assign(&E);
      break;
    }
    case 2:    // "weighted_mean"
    case 3: {  // "weighted_sum_by_nonzero_weights"
      // dLdp scaled by weightsBroad / sum(weights) (or / count_nonzero(weights)); dLdw from E.
      // dLdl follows from dLdp after the switch.
      sd::ops::helpers::lossMeanGradient(reductionMode, &E, weights, weightsBroad, {dLdp}, dLdw);
      break;
    }
  }

  // dLdl = -dLdp
  dLdp->applyTransform(transform::Neg, dLdl);

  if (ownWeightsBroad) delete weightsBroad;
  if (weights != weightsOwnRank) delete weights;
  if (weightsOwnRank != weightsIn) delete weightsOwnRank;
  if (dLdw != dLdwOwnRank) {
    dLdwOwnRank->assign(dLdw);
    delete dLdw;
  }

  return Status::OK;
}

DECLARE_TYPES(mean_pairwssqerr_loss_grad) {
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
  // predictions (0), weights (1), and labels (2) are VALUE inputs (same widening contract as mean_pairwssqerr_loss).
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->setValueInputs({0, 1, 2});
}

DECLARE_SHAPE_FN(mean_pairwssqerr_loss_grad) {
  auto predictionsShapeInfo = inputShape->at(0);
  auto weightsShapeInfo = inputShape->at(1);
  auto labelsShapeInfo = inputShape->at(2);

  REQUIRE_TRUE(shape::shapeEquals(labelsShapeInfo, predictionsShapeInfo), 0,
               "MEAN_PAIRWSSQERR_LOSS_GRAD OP: labels and predictions arrays must have the same shapes, but got %s and "
               "%s correspondingly !",
               ShapeUtils::shapeAsString(labelsShapeInfo).c_str(),
               ShapeUtils::shapeAsString(predictionsShapeInfo).c_str());
  REQUIRE_TRUE(shape::length(weightsShapeInfo) == 1 || shape::rank(weightsShapeInfo) == shape::rank(labelsShapeInfo), 0,
               "MEAN_PAIRWSSQERR_LOSS_GRAD OP: weights array should hold one element or have the same rank as labels array, "
               "but got %i and %i correspondingly!",
               shape::rank(weightsShapeInfo), shape::rank(labelsShapeInfo));
  REQUIRE_TRUE(
      shape::length(weightsShapeInfo) == 1 || ShapeUtils::areShapesBroadcastable(weightsShapeInfo, labelsShapeInfo), 0,
      "MEAN_PAIRWSSQERR_LOSS_GRAD OP: shapes of weights and labels arrays should be broadcastable, but got weights = "
      "%s and labels = %s instead!",
      ShapeUtils::shapeAsString(weightsShapeInfo).c_str(), ShapeUtils::shapeAsString(labelsShapeInfo).c_str());

  DataType outType = DataTypeUtils::pickFloatingType(ArrayOptions::dataType(predictionsShapeInfo));

  LongType *dLdpShapeInfo =
      ShapeBuilders::copyShapeInfoAndType(predictionsShapeInfo, outType, false, block.getWorkspace());
  LongType *dLdwShapeInfo = ShapeBuilders::copyShapeInfoAndType(weightsShapeInfo, outType, false, block.getWorkspace());
  LongType *dLdlShapeInfo =
      ShapeBuilders::copyShapeInfoAndType(labelsShapeInfo, outType, false, block.getWorkspace());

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
#pragma clang diagnostic pop
