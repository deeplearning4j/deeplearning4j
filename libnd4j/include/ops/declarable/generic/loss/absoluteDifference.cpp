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
// Created by Yurii Shyrma on 20.11.2017.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_absolute_difference_loss)
#include <array/NDArrayFactory.h>
#include <ops/declarable/headers/loss.h>
#include <ops/declarable/helpers/LossReduceFold.h>

namespace sd {
namespace ops {

// SAFETY NOTE: NDArray binary operators (operator*, operator-, etc.) return NDArray*.
// The rvalue (&&) overloads do in-place operations and return the INPUT pointer.
// This means: `NDArray* result = (*ptr) * scalar;` when ptr is dereferenced
// produces an rvalue, and `result == ptr`. Deleting both causes double-free.
//
// SAFE PATTERN: Use applyScalar/applyPairwiseTransform/reduceAlongDimension
// with explicit output arrays. Never use binary operators on heap-allocated arrays.
// All these methods take NDArray* (pointers), not NDArray& (references).

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(absolute_difference_loss, 3, 1, false, 0, 1) {
  auto predictions = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto labels = INPUT_VARIABLE(2);

  auto output = OUTPUT_VARIABLE(0);

  int reductionMode =
      INT_ARG(0);  // 0 - "none"; 1 - "weighted_sum";  2 - "weighted_mean";  3 - "weighted_sum_by_nonzero_weights"

  // input validation
  REQUIRE_TRUE(labels->isSameShape(predictions), 0,
               "ABSOLUTE_DIFFERENCE_LOSS OP: labels and predictions arrays must have the same shapes, but got %s and "
               "%s correspondingly !",
               ShapeUtils::shapeAsString(labels).c_str(), ShapeUtils::shapeAsString(predictions).c_str());
  // weights array can be single scalar or has the same rank as labels, and must be broadcastable to labels
  REQUIRE_TRUE(weights->lengthOf() == 1 || weights->rankOf() == labels->rankOf(), 0,
               "ABSOLUTE_DIFFERENCE_LOSS OP: weights array should hold one element or have the same rank as labels array, but "
               "got %i and %i correspondingly!",
               weights->rankOf(), labels->rankOf());
  // check whether broadcast operation is possible for weights array
  REQUIRE_TRUE(weights->lengthOf() == 1 || ShapeUtils::areShapesBroadcastable(*weights, *labels), 0,
               "ABSOLUTE_DIFFERENCE_LOSS OP: shapes of weights and labels arrays should be broadcastable, but got "
               "weights = %s and labels = %s instead!",
               ShapeUtils::shapeAsString(weights).c_str(), ShapeUtils::shapeAsString(labels).c_str());
  // only 4 possible reduction modes exist
  REQUIRE_TRUE(reductionMode == 0 || reductionMode == 1 || reductionMode == 2 || reductionMode == 3, 0,
               "ABSOLUTE_DIFFERENCE_LOSS OP: reduction mode value is not acceptable, possible values are 0, 1, 2, 3, "
               "but got %i instead!",
               reductionMode);

  // E is held in the output's floating type (LossReductionContract): integer or bool predictions/labels are
  // widened before the same-type pairwise kernel, never subtracted in their own storage.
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

  // perform weights broadcasting/tile to labels if needed
  auto weightsBroad = weights;
  bool ownWeightsBroad = false;
  if (!weights->isScalar() && !weights->isSameShape(predictions)) {
    weightsBroad = new NDArray(weights->tileToShape(predictions->shapeInfo()));
    ownWeightsBroad = true;
  }

  // diff = predictions - labels, then E = |diff|
  NDArray diff(predictions->shapeInfo(), false, block.launchContext());
  predictions->applyPairwiseTransform(pairwise::Subtract, labels, &diff);
  NDArray E(diff.shapeInfo(), false, block.launchContext());
  diff.applyTransform(transform::Abs, &E);

  // EWeighted = E * weightsBroad
  NDArray EWeighted(E.shapeInfo(), false, block.launchContext());
  E.applyTrueBroadcast(BroadcastOpsTuple::Multiply(), weightsBroad, &EWeighted, false);

  switch (reductionMode) {
    case 0:  // 0 - "none", un-reduced weighted losses with the same shape as labels.
      output->assign(&EWeighted);
      break;

    case 1: {  // 1 - "weighted_sum", output is scalar and equal to sum of all elements of E array
      sd::ops::helpers::lossReduceSum(&EWeighted, output);
      break;
    }
    case 2:    // 2 - "weighted_mean": sum(EWeighted) / sum(weights), 0 when the weights sum to 0
    case 3: {  // 3 - "weighted_sum_by_nonzero_weights": sum(EWeighted) / count_nonzero(weights)
      sd::ops::helpers::lossWeightedMean(reductionMode, &EWeighted, weights, weightsBroad, output);
      break;
    }
  }

  if (ownWeightsBroad) delete weightsBroad;
  if (weights != weightsOwnRank) delete weights;
  if (weightsOwnRank != weightsIn) delete weightsOwnRank;
  if (predictions != predictionsIn) delete predictions;
  if (labels != labelsIn) delete labels;

  return Status::OK;
}

DECLARE_TYPES(absolute_difference_loss) {
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(absolute_difference_loss) {
  auto predictionsShapeInfo = inputShape->at(0);
  auto weightsShapeInfo = inputShape->at(1);
  auto labelsShapeInfo = inputShape->at(2);



  // labels and predictions must have the same shapes
  REQUIRE_TRUE(shape::shapeEquals(labelsShapeInfo, predictionsShapeInfo), 0,
               "ABSOLUTE_DIFFERENCE_LOSS OP: labels and predictions arrays must have the same shapes, but got %s and "
               "%s correspondingly !",
               ShapeUtils::shapeAsString(labelsShapeInfo).c_str(),
               ShapeUtils::shapeAsString(predictionsShapeInfo).c_str());
  // weights array can be single scalar or has the same rank as labels, and must be broadcastable to labels
  REQUIRE_TRUE(shape::length(weightsShapeInfo) == 1 || shape::rank(weightsShapeInfo) == shape::rank(labelsShapeInfo), 0,
               "ABSOLUTE_DIFFERENCE_LOSS OP: weights array should hold one element or have the same rank as labels array, but "
               "got %i and %i correspondingly!",
               shape::rank(weightsShapeInfo), shape::rank(labelsShapeInfo));
  // check whether broadcast operation is possible for weights array
  REQUIRE_TRUE(
      shape::length(weightsShapeInfo) == 1 || ShapeUtils::areShapesBroadcastable(weightsShapeInfo, labelsShapeInfo), 0,
      "ABSOLUTE_DIFFERENCE_LOSS OP: shapes of weights and labels arrays should be broadcastable, but got weights = %s "
      "and labels = %s instead!",
      ShapeUtils::shapeAsString(weightsShapeInfo).c_str(), ShapeUtils::shapeAsString(labelsShapeInfo).c_str());


  DataType outType = DataTypeUtils::pickFloatingType(ArrayOptions::dataType(predictionsShapeInfo));
  LongType * outShapeInfo = nullptr;

  if (INT_ARG(0) != 0) {  // in this case output is scalar
    outShapeInfo = ConstantShapeHelper::getInstance().scalarShapeInfo(outType);
  } else {  // in this case output has the same shape as labels and predictions
    outShapeInfo = ConstantShapeHelper::getInstance().bufferForShapeInfo(outType, shape::order(labelsShapeInfo),
                                                                         shape::rank(labelsShapeInfo),
                                                                         shape::shapeOf(labelsShapeInfo))->primary();
  }

  return SHAPELIST(outShapeInfo);
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(absolute_difference_loss_grad, 3, 3, false, 0, 1) {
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

  // inputs validation
  REQUIRE_TRUE(labels->isSameShape(predictions), 0,
               "ABSOLUTE_DIFFERENCE_LOSS OP: labels and predictions arrays must have the same shapes, but got %s and "
               "%s correspondingly !",
               ShapeUtils::shapeAsString(labels).c_str(), ShapeUtils::shapeAsString(predictions).c_str());
  // weights array can be single scalar or has the same rank as labels, and must be broadcastable to labels
  REQUIRE_TRUE(weights->lengthOf() == 1 || weights->rankOf() == labels->rankOf(), 0,
               "ABSOLUTE_DIFFERENCE_LOSS OP: weights array should hold one element or have the same rank as labels array, but "
               "got %i and %i correspondingly!",
               weights->rankOf(), labels->rankOf());
  // check whether broadcast operation is possible for weights array
  REQUIRE_TRUE(weights->lengthOf() == 1 || ShapeUtils::areShapesBroadcastable(*weights, *labels), 0,
               "ABSOLUTE_DIFFERENCE_LOSS OP: shapes of weights and labels arrays should be broadcastable, but got "
               "weights = %s and labels = %s instead!",
               ShapeUtils::shapeAsString(weights).c_str(), ShapeUtils::shapeAsString(labels).c_str());
  // only 4 possible reduction modes exist
  REQUIRE_TRUE(reductionMode == 0 || reductionMode == 1 || reductionMode == 2 || reductionMode == 3, 0,
               "ABSOLUTE_DIFFERENCE_LOSS OP: reduction mode value is not acceptable, possible values are 0, 1, 2, 3, "
               "but got %i instead!",
               reductionMode);

  // weightsBroad broadcasts against dLdp/E/ETimesWeights below, all held in predictions' floating loss
  // type (see absolute_difference_loss's lossType). The broadcast executor is not mixed-dtype safe (it
  // dispatches from X's dtype alone and reinterprets Y's raw bytes when Y differs), so weights must be
  // widened the same way the forward op widens it.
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
  bool ownWeightsBroad = false;
  if (!weights->isScalar() && !weights->isSameShape(predictions)) {
    weightsBroad = new NDArray(weights->tileToShape(predictions->shapeInfo()));
    ownWeightsBroad = true;
  }

  // E = predictions - labels (used for sign and abs)
  NDArray E(predictions->shapeInfo(), false, block.launchContext());
  predictions->applyPairwiseTransform(pairwise::Subtract, labels, &E);

  // dE_i/dp_i = sign(p_i - y_i)
  E.applyTransform(transform::Sign, dLdp);  // dE/dp

  // E = |predictions - labels|
  E.applyTransform(transform::Abs, &E);

  switch (reductionMode) {
    case 1: {  // 1 - "none" and "weighted_sum", output is scalar and equal to sum of all elements of E array

      // dLdp = sign(p - y) * weightsBroad
      NDArray dLdpWeighted(dLdp->shapeInfo(), false, block.launchContext());
      dLdp->applyTrueBroadcast(BroadcastOpsTuple::Multiply(), weightsBroad, &dLdpWeighted, false);
      dLdp->assign(&dLdpWeighted);

      if (weights->isScalar()) {
        NDArray sumE(dLdw->dataType(), block.launchContext());
        sd::ops::helpers::lossReduceSum(&E, &sumE);
        dLdw->assign(&sumE);
      } else if (weights != weightsBroad) {
        std::vector<LongType> axesToReduceAlong =
            ShapeUtils::evalBroadcastBackwardAxis(weights->shapeInfo(), weightsBroad->shapeInfo());
        E.reduceAlongDimension(reduce::Sum, dLdw, &axesToReduceAlong, true);
      } else
        dLdw->assign(&E);
      break;
    }
    case 2:    // 2 - "weighted_mean"
    case 3: {  // 3 - "weighted_sum_by_nonzero_weights"
      // dLdp = sign(p - y) * weightsBroad / sum(weights) (or / count_nonzero(weights)); dLdw from E = |p - y|.
      // dLdl follows from dLdp after the switch.
      sd::ops::helpers::lossMeanGradient(reductionMode, &E, weights, weightsBroad, {dLdp}, dLdw);
      break;
    }
  }

  // dL/dlabels = -dL/dpredictions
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

DECLARE_TYPES(absolute_difference_loss_grad) {
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
  // Every operand admits numeric/BOOL (plus legalized FP8), as in absolute_difference_loss. predictions (0) and labels (2) are VALUE
  // inputs: DeclarableOp::execute converts them to dLdp's floating type before the body runs (ADR-0131), so
  // E, allocated on predictions' shapeInfo, is floating. weights (1) keeps its own body cast.
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->setValueInputs({0, 2});
}

DECLARE_SHAPE_FN(absolute_difference_loss_grad) {
  auto predictionsShapeInfo = inputShape->at(0);
  auto weightsShapeInfo = inputShape->at(1);
  auto labelsShapeInfo = inputShape->at(2);

  // labels and predictions must have the same shapes
  REQUIRE_TRUE(shape::shapeEquals(labelsShapeInfo, predictionsShapeInfo), 0,
               "ABSOLUTE_DIFFERENCE_LOSS OP: labels and predictions arrays must have the same shapes, but got %s and "
               "%s correspondingly !",
               ShapeUtils::shapeAsString(labelsShapeInfo).c_str(),
               ShapeUtils::shapeAsString(predictionsShapeInfo).c_str());
  // weights array can be single scalar or has the same rank as labels, and must be broadcastable to labels
  REQUIRE_TRUE(shape::length(weightsShapeInfo) == 1 || shape::rank(weightsShapeInfo) == shape::rank(labelsShapeInfo), 0,
               "ABSOLUTE_DIFFERENCE_LOSS OP: weights array should hold one element or have the same rank as labels array, but "
               "got %i and %i correspondingly!",
               shape::rank(weightsShapeInfo), shape::rank(labelsShapeInfo));
  // check whether broadcast operation is possible for weights array
  REQUIRE_TRUE(
      shape::length(weightsShapeInfo) == 1 || ShapeUtils::areShapesBroadcastable(weightsShapeInfo, labelsShapeInfo), 0,
      "ABSOLUTE_DIFFERENCE_LOSS OP: shapes of weights and labels arrays should be broadcastable, but got weights = %s "
      "and labels = %s instead!",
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
