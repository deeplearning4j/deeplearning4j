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
//  @author raver119@gmail.com
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_log_poisson_loss)

#include <array/NDArrayFactory.h>
#include <ops/declarable/headers/loss.h>
#include <ops/declarable/helpers/LossReduceFold.h>

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(log_poisson_loss, 3, 1, true, 0, 1) {
 auto log_predictions = INPUT_VARIABLE(0);
 auto weights = INPUT_VARIABLE(1);
 auto labels = INPUT_VARIABLE(2);

 auto output = OUTPUT_VARIABLE(0);

 int reductionMode =
     INT_ARG(0);  // 0 - "none"; 1 - "weighted_sum";  2 - "weighted_mean";  3 - "weighted_sum_by_nonzero_weights"

 bool computeFullLoss = false;
 if (block.numI() > 1) computeFullLoss = INT_ARG(1) != 0;

 // inputs validation
 REQUIRE_TRUE(labels->isSameShape(log_predictions), 0,
              "LOG_POISSON_LOSS OP: labels and log_predictions arrays must have the same shapes, but got %s and %s "
              "correspondingly !",
              ShapeUtils::shapeAsString(labels).c_str(), ShapeUtils::shapeAsString(log_predictions).c_str());
 // weights array can be single scalar or has the same rank as labels, and must be broadcastable to labels
 REQUIRE_TRUE(weights->lengthOf() == 1 || weights->rankOf() == labels->rankOf(), 0,
              "LOG_POISSON_LOSS OP: weights array should hold one element or have the same rank as labels array, but got %i "
              "and %i correspondingly!",
              weights->rankOf(), labels->rankOf());
 // check whether broadcast operation is possible for weights array
 REQUIRE_TRUE(weights->lengthOf() == 1 || ShapeUtils::areShapesBroadcastable(*weights, *labels), 0,
              "LOG_POISSON_LOSS OP: shapes of weights and labels arrays should be broadcastable, but got weights = %s "
              "and labels = %s instead!",
              ShapeUtils::shapeAsString(weights).c_str(), ShapeUtils::shapeAsString(labels).c_str());
 // only 4 possible reduction modes exist
 REQUIRE_TRUE(reductionMode == 0 || reductionMode == 1 || reductionMode == 2 || reductionMode == 3, 0,
              "LOG_POISSON_LOSS OP: reduction mode value is not acceptable, possible values are 0, 1, 2, 3, but got "
              "%i instead!",
              reductionMode);

 // log_predictions and labels are VALUE inputs (DECLARE_TYPES): they arrive in output 0's float type, so E,
 // allocated on labels' shapeInfo, is floating. weightsBroad multiplies E below and the broadcast executor is not
 // mixed-dtype safe, so weights are converted to that type here, as mean_sqerr_loss does.
 NDArray* const weightsIn = weights;
 if (weights->dataType() != output->dataType()) weights = weights->cast(output->dataType());

 // perform weights broadcasting/tile to labels if needed
 NDArray* const weightsOwnRank = weights;
 weights = sd::ops::helpers::lossScalarWeights(weights, block.launchContext());
 auto weightsBroad = weights;
 if (!weights->isScalar() && !weights->isSameShape(log_predictions))
   weightsBroad = new NDArray(weights->tileToShape(log_predictions->shapeInfo()));

 NDArray E(labels->shapeInfo(), block.getWorkspace());
 if (computeFullLoss)
   labels->applyPairwiseTransform(pairwise::LogPoissonLossFull, log_predictions, &E);
 else
   labels->applyPairwiseTransform(pairwise::LogPoissonLoss, log_predictions, &E);

 // multiply E on weights
 NDArray EWeighted(E.shapeInfo(), false, block.launchContext());
 E.applyTrueBroadcast(BroadcastOpsTuple::Multiply(), weightsBroad, &EWeighted, false);
 E.assign(&EWeighted);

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

 return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
DECLARE_TYPES(log_poisson_loss) {
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING);
 // Every operand admits numeric/BOOL (plus legalized FP8). log_predictions (0), weights (1), and labels (2) are VALUE inputs:
 // ValueInputDtypeGuard widens integer/bool and mixed-float operands to their floating compute join before the
 // body runs instead of narrowing wider weights down to output 0's type.
 getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
 getOpDescriptor()->setValueInputs({0, 1, 2});
}

//////////////////////////////////////////////////////////////////////////
DECLARE_SHAPE_FN(log_poisson_loss) {
 auto predictionsShapeInfo = inputShape->at(0);
 auto weightsShapeInfo = inputShape->at(1);
 auto labelsShapeInfo = inputShape->at(2);

 // labels and predictions must have the same shapes
 REQUIRE_TRUE(shape::shapeEquals(labelsShapeInfo, predictionsShapeInfo), 0,
              "LOG_POISSON_LOSS OP: labels and predictions arrays must have the same shapes, but got %s and %s "
              "correspondingly !",
              ShapeUtils::shapeAsString(labelsShapeInfo).c_str(),
              ShapeUtils::shapeAsString(predictionsShapeInfo).c_str());
 // weights array can be single scalar or has the same rank as labels, and must be broadcastable to labels
 REQUIRE_TRUE(shape::length(weightsShapeInfo) == 1 || shape::rank(weightsShapeInfo) == shape::rank(labelsShapeInfo), 0,
              "LOG_POISSON_LOSS OP: weights array should hold one element or have the same rank as labels array, but got %i "
              "and %i correspondingly!",
              shape::rank(weightsShapeInfo), shape::rank(labelsShapeInfo));
 // check whether broadcast operation is possible for weights array
 REQUIRE_TRUE(
     shape::length(weightsShapeInfo) == 1 || ShapeUtils::areShapesBroadcastable(weightsShapeInfo, labelsShapeInfo), 0,
     "LOG_POISSON_LOSS OP: shapes of weights and labels arrays should be broadcastable, but got weights = %s and "
     "labels = %s instead!",
     ShapeUtils::shapeAsString(weightsShapeInfo).c_str(), ShapeUtils::shapeAsString(labelsShapeInfo).c_str());

 DataType outType = DataTypeUtils::pickFloatingType(ArrayOptions::dataType(predictionsShapeInfo));
 LongType* outShapeInfo = nullptr;

 if (INT_ARG(0) != 0)  // in this case output is scalar
   outShapeInfo = ConstantShapeHelper::getInstance().scalarShapeInfo(outType);
 else {  // in this case output has the same shape as labels and predictions
   outShapeInfo = ConstantShapeHelper::getInstance().bufferForShapeInfo(outType, shape::order(labelsShapeInfo),
                                                                       shape::rank(labelsShapeInfo),
                                                                       shape::shapeOf(labelsShapeInfo))->primary();
 }
 return SHAPELIST(outShapeInfo);
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(log_poisson_loss_grad, 3, 3, false, 0, 1) {
 auto log_predictions = INPUT_VARIABLE(0);
 auto weights = INPUT_VARIABLE(1);
 auto labels = INPUT_VARIABLE(2);

 auto dLdp = OUTPUT_VARIABLE(0);  // dL/dpredictions
 auto dLdw = OUTPUT_VARIABLE(1);  // dL/dweights
 auto dLdl = OUTPUT_VARIABLE(2);  // dL/dlabels

 int reductionMode =
     INT_ARG(0);  // 0 - "none"; 1 - "weighted_sum";  2 - "weighted_mean";  3 - "weighted_sum_by_nonzero_weights"
 // take into account Alex's proposition to treat "none" the same as "weighted_sum" mode when calculating gradients
 if (reductionMode == 0) reductionMode = 1;

 bool computeFullLoss = false;
 if (block.numI() > 1) computeFullLoss = INT_ARG(1) != 0;

 // inputs validation
 REQUIRE_TRUE(labels->isSameShape(log_predictions), 0,
              "LOG_POISSON_LOSS_GRAD OP: labels and log_predictions arrays must have the same shapes, but got %s and "
              "%s correspondingly !",
              ShapeUtils::shapeAsString(labels).c_str(), ShapeUtils::shapeAsString(log_predictions).c_str());
 // weights array can be single scalar or has the same rank as labels, and must be broadcastable to labels
 REQUIRE_TRUE(weights->lengthOf() == 1 || weights->rankOf() == labels->rankOf(), 0,
              "LOG_POISSON_LOSS_GRAD OP: weights array should hold one element or have the same rank as labels array, but "
              "got %i and %i correspondingly!",
              weights->rankOf(), labels->rankOf());
 // check whether broadcast operation is possible for weights array
 REQUIRE_TRUE(weights->lengthOf() == 1 || ShapeUtils::areShapesBroadcastable(*weights, *labels), 0,
              "LOG_POISSON_LOSS_GRAD OP: shapes of weights and labels arrays should be broadcastable, but got weights "
              "= %s and labels = %s instead!",
              ShapeUtils::shapeAsString(weights).c_str(), ShapeUtils::shapeAsString(labels).c_str());
 // only 4 possible reduction modes exist
 REQUIRE_TRUE(reductionMode == 0 || reductionMode == 1 || reductionMode == 2 || reductionMode == 3, 0,
              "LOG_POISSON_LOSS_GRAD OP: reduction mode value is not acceptable, possible values are 0, 1, 2, 3, but "
              "got %i instead!",
              reductionMode);

 // Widen: an integer or bool input (DECLARE_TYPES admits ANY) is converted once to the gradients' float type, so
 // every intermediate below (E, expLogPred, the Neg into dLdl) runs in a float type. A float input is used as is.
 const DataType gradType = dLdp->dataType();
 NDArray* widenedPredictions = nullptr;
 NDArray* widenedLabels = nullptr;
 NDArray* widenedWeights = nullptr;
 if (!DataTypeUtils::isR(log_predictions->dataType())) {
   widenedPredictions = log_predictions->cast(gradType);
   log_predictions = widenedPredictions;
 }
 if (!DataTypeUtils::isR(labels->dataType())) {
   widenedLabels = labels->cast(gradType);
   labels = widenedLabels;
 }
 if (!DataTypeUtils::isR(weights->dataType())) {
   widenedWeights = weights->cast(gradType);
   weights = widenedWeights;
 }

 // perform weights broadcasting/tile to labels if needed
 // One weight shared by every loss is a rank-0 scalar below, and so is its gradient until it is
 // assigned to dLdw, which keeps the shape the weights were passed in (ADR-0173).
 NDArray* const weightsOwnRank = weights;
 weights = sd::ops::helpers::lossScalarWeights(weights, block.launchContext());
 NDArray* const dLdwOwnRank = dLdw;
 if (weights != weightsOwnRank) dLdw = new NDArray(dLdw->dataType(), block.launchContext());
 auto weightsBroad = weights;
 if (!weights->isScalar() && !weights->isSameShape(log_predictions))
   weightsBroad = new NDArray(weights->tileToShape(log_predictions->shapeInfo()));

 NDArray E(labels->shapeInfo(), block.getWorkspace());
 if (computeFullLoss) {
   labels->applyPairwiseTransform(pairwise::LogPoissonLossFull, log_predictions, &E);

   // dLdl = step(z - 1) * (0.5/z + log(z)) - log_predictions. The Stirling term (ops.h
   // LogPoissonLossFull) applies only for z > 1, so its z-derivative 0.5/z + log(z) is masked by
   // step(z - 1); it is evaluated at zc = max(z, 1) so the masked-out lanes, z = 0 included, stay
   // finite instead of 0 * inf.
   NDArray zc(labels->shapeInfo(), block.getWorkspace());
   labels->applyScalar(scalar::MaxPairwise, 1.0f, &zc);

   NDArray rDiv(labels->shapeInfo(), block.getWorkspace());
   zc.applyScalar(scalar::ReverseDivide, 0.5f, &rDiv);

   NDArray logLabels(labels->shapeInfo(), block.getWorkspace());
   zc.applyTransform(transform::Log, &logLabels);

   NDArray stirlingGrad(labels->shapeInfo(), block.getWorkspace());
   rDiv.applyPairwiseTransform(pairwise::Add, &logLabels, &stirlingGrad);

   NDArray stirlingMask(labels->shapeInfo(), block.getWorkspace());
   labels->applyScalar(scalar::Step, 1.0f, &stirlingMask);

   NDArray maskedStirlingGrad(labels->shapeInfo(), block.getWorkspace());
   stirlingGrad.applyPairwiseTransform(pairwise::Multiply, &stirlingMask, &maskedStirlingGrad);

   maskedStirlingGrad.applyPairwiseTransform(pairwise::Subtract, log_predictions, dLdl);
 } else {
   labels->applyPairwiseTransform(pairwise::LogPoissonLoss, log_predictions, &E);

   // For dLdl - second case: dLdl = -log_predictions
   log_predictions->applyTransform(transform::Neg, dLdl);
 }

 // For dLdp: dLdp = exp(log_predictions) - labels
 NDArray expLogPred(labels->shapeInfo(), block.getWorkspace());
 log_predictions->applyTransform(transform::Exp, &expLogPred);
 expLogPred.applyPairwiseTransform(pairwise::Subtract, labels, dLdp);

 switch (reductionMode) {
   case 1: {  // 1 - "none" and "weighted_sum", output is scalar and equal to sum of all elements of E array

     {
       NDArray dLdpW(dLdp->shapeInfo(), false, block.launchContext());
       dLdp->applyTrueBroadcast(BroadcastOpsTuple::Multiply(), weightsBroad, &dLdpW, false);
       dLdp->assign(&dLdpW);
       NDArray dLdlW(dLdl->shapeInfo(), false, block.launchContext());
       dLdl->applyTrueBroadcast(BroadcastOpsTuple::Multiply(), weightsBroad, &dLdlW, false);
       dLdl->assign(&dLdlW);
     }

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
   case 2:    // 2 - "weighted_mean": sum(E * w) / sum(weights), 0 when the weights sum to 0
   case 3: {  // 3 - "weighted_sum_by_nonzero_weights": sum(E * w) / count_nonzero(weights)
     sd::ops::helpers::lossMeanGradient(reductionMode, &E, weights, weightsBroad, {dLdp, dLdl}, dLdw);
     break;
   }
 }

 if (weightsBroad != weights) delete weightsBroad;
 if (weights != weightsOwnRank) delete weights;
 if (dLdw != dLdwOwnRank) {
   dLdwOwnRank->assign(dLdw);
   delete dLdw;
 }
 delete widenedPredictions;
 delete widenedLabels;
 delete widenedWeights;

 return Status::OK;
}

DECLARE_TYPES(log_poisson_loss_grad) {
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
 // log_predictions (0), weights (1), and labels (2) are VALUE inputs: ValueInputDtypeGuard widens integer/bool
 // and mixed-float operands to their floating compute join so mixed-float calls do not reach same-type
 // pairwise/broadcast kernels with mismatched buffers.
 getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
 getOpDescriptor()->setValueInputs({0, 1, 2});
}

DECLARE_SHAPE_FN(log_poisson_loss_grad) {
 auto predictionsShapeInfo = inputShape->at(0);
 auto weightsShapeInfo = inputShape->at(1);
 auto labelsShapeInfo = inputShape->at(2);

 // labels and predictions must have the same shapes
 REQUIRE_TRUE(shape::shapeEquals(labelsShapeInfo, predictionsShapeInfo), 0,
              "LOG_POISSON_LOSS_GRAD OP: labels and predictions arrays must have the same shapes, but got %s and %s "
              "correspondingly !",
              ShapeUtils::shapeAsString(labelsShapeInfo).c_str(),
              ShapeUtils::shapeAsString(predictionsShapeInfo).c_str());
 // weights array can be single scalar or has the same rank as labels, and must be broadcastable to labels
 REQUIRE_TRUE(shape::length(weightsShapeInfo) == 1 || shape::rank(weightsShapeInfo) == shape::rank(labelsShapeInfo), 0,
              "LOG_POISSON_LOSS_GRAD OP: weights array should hold one element or have the same rank as labels array, but "
              "got %i and %i correspondingly!",
              shape::rank(weightsShapeInfo), shape::rank(labelsShapeInfo));
 // check whether broadcast operation is possible for weights array
 REQUIRE_TRUE(
     shape::length(weightsShapeInfo) == 1 || ShapeUtils::areShapesBroadcastable(weightsShapeInfo, labelsShapeInfo), 0,
     "LOG_POISSON_LOSS_GRAD OP: shapes of weights and labels arrays should be broadcastable, but got weights = %s and "
     "labels = %s instead!",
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
