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
#if NOT_EXCLUDED(OP_hinge_loss)

#include <array/NDArrayFactory.h>
#include <ops/declarable/headers/loss.h>
#include <ops/declarable/helpers/LossReduceFold.h>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(hinge_loss, 3, 1, false, 0, 1) {
  auto logits = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto labels = INPUT_VARIABLE(2);

  auto output = OUTPUT_VARIABLE(0);

  int reductionMode =
      INT_ARG(0);  // 0 - "none"; 1 - "weighted_sum";  2 - "weighted_mean";  3 - "weighted_sum_by_nonzero_weights"

  // input validation
  REQUIRE_TRUE(labels->isSameShape(logits), 0,
               "HINGE_LOSS OP: labels and logits arrays must have the same shapes, but got %s and %s correspondingly !",
               ShapeUtils::shapeAsString(labels).c_str(), ShapeUtils::shapeAsString(logits).c_str());
  // weights array can be single scalar or has the same rank as labels, and must be broadcastable to labels
  REQUIRE_TRUE(weights->lengthOf() == 1 || weights->rankOf() == labels->rankOf(), 0,
               "HINGE_LOSS OP: weights array should hold one element or have the same rank as labels array, but "
               "got %i and %i correspondingly!",
               weights->rankOf(), labels->rankOf());
  // check whether broadcast operation is possible for weights array
  REQUIRE_TRUE(weights->lengthOf() == 1 || ShapeUtils::areShapesBroadcastable(*weights, *labels), 0,
               "HINGE_LOSS OP: shapes of weights and labels arrays should be broadcastable, but got "
               "weights = %s and labels = %s instead!",
               ShapeUtils::shapeAsString(weights).c_str(), ShapeUtils::shapeAsString(labels).c_str());
  // only 4 possible reduction modes exist
  REQUIRE_TRUE(
      reductionMode == 0 || reductionMode == 1 || reductionMode == 2 || reductionMode == 3, 0,
      "HINGE_LOSS OP: reduction mode value is not acceptable, possible values are 0, 1, 2, 3, "
      "but got %i instead!",
      reductionMode);

  // E is held in the output's floating type (LossReductionContract): integer or bool logits/labels are widened
  // before the same-type kernels, never scaled in their own storage.
  const DataType lossType = DataTypeUtils::pickFloatingType(logits->dataType());
  NDArray* const logitsIn = logits;
  NDArray* const labelsIn = labels;
  if (logits->dataType() != lossType) logits = logits->cast(lossType);
  if (labels->dataType() != lossType) labels = labels->cast(lossType);

  // weights is only ever consumed through applyTrueBroadcast(Multiply, ...) against E/EWeighted, both
  // held in lossType. The broadcast executor dispatches its kernel template from X's dtype alone and
  // reinterprets Y's raw bytes as that same type when Y's actual dtype differs (see
  // NativeOpExecutioner::execBroadcast) -- it is not mixed-dtype safe. Widen weights the same way
  // logits/labels are widened above, or an un-cast integer/BOOL weights array corrupts EWeighted.
  NDArray* const weightsIn = weights;
  if (weights->dataType() != lossType) weights = weights->cast(lossType);
  NDArray* const weightsOwnRank = weights;
  weights = sd::ops::helpers::lossScalarWeights(weights, block.launchContext());

  // perform weights broadcasting/tile to logits if needed
  auto weightsBroad = weights;
  if (!weights->isScalar() && !weights->isSameShape(logits))
    weightsBroad = new NDArray(weights->tileToShape(logits->shapeInfo()));

  auto ctx = block.launchContext();

  // labelsScaled = labels * 2
  NDArray labelsScaled(labels->shapeInfo(), false, ctx);
  labels->applyScalar(scalar::Multiply, 2.0, &labelsScaled);

  // labelsTransformed = labelsScaled - 1  (i.e. 2*labels - 1, maps {0,1} -> {-1,1})
  NDArray labelsTransformed(labels->shapeInfo(), false, ctx);
  labelsScaled.applyScalar(scalar::Subtract, 1.0, &labelsTransformed);

  // logitsScaled = labelsTransformed * logits
  NDArray logitsScaled(logits->shapeInfo(), false, ctx);
  labelsTransformed.applyPairwiseTransform(pairwise::Multiply, logits, &logitsScaled);

  // E = 1 - logitsScaled, then RELU(E)
  NDArray E(logits->shapeInfo(), false, ctx);
  logitsScaled.applyScalar(scalar::ReverseSubtract, 1.0, &E);
  E.applyScalar(scalar::RELU, 0.0, &E);

  // EWeighted = E * weightsBroad
  NDArray EWeighted(logits->shapeInfo(), false, ctx);
  E.applyTrueBroadcast(BroadcastOpsTuple::Multiply(), weightsBroad, &EWeighted, false);

  switch (reductionMode) {
    case 0: {  // 0 - "none", un-reduced weighted losses with the same shape as labels.
      output->assign(&EWeighted);
      break;
    }
    case 1: {  // 1 - "weighted_sum", output is scalar and equal to sum of all elements of EWeighted array
      sd::ops::helpers::lossReduceSum(&EWeighted, output);
      break;
    }
    case 2:    // 2 - "weighted_mean": sum(EWeighted) / sum(weights), 0 when the weights sum to 0
    case 3: {  // 3 - "weighted_sum_by_nonzero_weights": sum(EWeighted) / count_nonzero(weights)
      sd::ops::helpers::lossWeightedMean(reductionMode, &EWeighted, weights, weightsBroad, output);
      break;
    }
  }

  if (weightsBroad != weights) delete weightsBroad;
  if (weights != weightsOwnRank) delete weights;
  if (weightsOwnRank != weightsIn) delete weightsOwnRank;
  if (logits != logitsIn) delete logits;
  if (labels != labelsIn) delete labels;

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
DECLARE_TYPES(hinge_loss) {
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
}

//////////////////////////////////////////////////////////////////////////
DECLARE_SHAPE_FN(hinge_loss) {
  auto logitsShapeInfo = inputShape->at(0);
  auto weightsShapeInfo = inputShape->at(1);
  auto labelsShapeInfo = inputShape->at(2);

  // labels and predictions must have the same shapes
  REQUIRE_TRUE(
      shape::shapeEquals(labelsShapeInfo, logitsShapeInfo), 0,
      "HINGE_LOSS OP: labels and predictions arrays must have the same shapes, but got %s and %s correspondingly !",
      ShapeUtils::shapeAsString(labelsShapeInfo).c_str(), ShapeUtils::shapeAsString(logitsShapeInfo).c_str());
  // weights array can be single scalar or has the same rank as labels, and must be broadcastable to labels
  REQUIRE_TRUE(shape::length(weightsShapeInfo) == 1 || shape::rank(weightsShapeInfo) == shape::rank(labelsShapeInfo), 0,
               "HINGE_LOSS OP: weights array should hold one element or have the same rank as labels array, but got %i and %i "
               "correspondingly!",
               shape::rank(weightsShapeInfo), shape::rank(labelsShapeInfo));
  // check whether broadcast operation is possible for weights array
  REQUIRE_TRUE(
      shape::length(weightsShapeInfo) == 1 || ShapeUtils::areShapesBroadcastable(weightsShapeInfo, labelsShapeInfo), 0,
      "HINGE_LOSS OP: shapes of weights and labels arrays should be broadcastable, but got weights = %s and labels = "
      "%s instead!",
      ShapeUtils::shapeAsString(weightsShapeInfo).c_str(), ShapeUtils::shapeAsString(labelsShapeInfo).c_str());

  DataType outType = DataTypeUtils::pickFloatingType(ArrayOptions::dataType(logitsShapeInfo));
  LongType  *outShapeInfo = nullptr;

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
CUSTOM_OP_IMPL(hinge_loss_grad, 3, 3, false, 0, 1) {
  auto logits = INPUT_VARIABLE(0);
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
  REQUIRE_TRUE(
      labels->isSameShape(logits), 0,
      "HINGE_LOSS_GRAD OP: labels and logits arrays must have the same shapes, but got %s and %s correspondingly !",
      ShapeUtils::shapeAsString(labels).c_str(), ShapeUtils::shapeAsString(logits).c_str());
  // weights array can be single scalar or has the same rank as labels, and must be broadcastable to labels
  REQUIRE_TRUE(weights->lengthOf() == 1 || weights->rankOf() == labels->rankOf(), 0,
               "HINGE_LOSS_GRAD OP: weights array should hold one element or have the same rank as labels array, but got %i "
               "and %i correspondingly!",
               weights->rankOf(), labels->rankOf());
  // check whether broadcast operation is possible for weights array
  REQUIRE_TRUE(weights->lengthOf() == 1 || ShapeUtils::areShapesBroadcastable(*weights, *labels), 0,
               "HINGE_LOSS_GRAD OP: shapes of weights and labels arrays should be broadcastable, but got weights = %s "
               "and labels = %s instead!",
               ShapeUtils::shapeAsString(weights).c_str(), ShapeUtils::shapeAsString(labels).c_str());
  // only 4 possible reduction modes exist
  REQUIRE_TRUE(
      reductionMode == 0 || reductionMode == 1 || reductionMode == 2 || reductionMode == 3, 0,
      "HINGE_LOSS_GRAD OP: reduction mode value is not acceptable, possible values are 0, 1, 2, 3, but got %i instead!",
      reductionMode);

  // weightsBroad broadcasts against dLdp/E below, both held in logits' floating loss type. The
  // broadcast executor is not mixed-dtype safe (it dispatches from X's dtype alone and reinterprets
  // Y's raw bytes when Y differs), so weights must be widened the same way the forward op widens it.
  const DataType lossType = DataTypeUtils::pickFloatingType(logits->dataType());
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
  if (!weights->isScalar() && !weights->isSameShape(logits))
    weightsBroad = new NDArray(weights->tileToShape(logits->shapeInfo()));

  auto ctx = block.launchContext();

  // labelsScaled = labels * 2
  NDArray labelsScaled(labels->shapeInfo(), false, ctx);
  labels->applyScalar(scalar::Multiply, 2.0, &labelsScaled);

  // z = labelsScaled - 1  (maps {0,1} -> {-1,1})
  NDArray z(labels->shapeInfo(), false, ctx);
  labelsScaled.applyScalar(scalar::Subtract, 1.0, &z);

  // logitsScaled = z * logits
  NDArray logitsScaled(logits->shapeInfo(), false, ctx);
  z.applyPairwiseTransform(pairwise::Multiply, logits, &logitsScaled);

  // E = 1 - logitsScaled, then RELU(E)
  NDArray E(logits->shapeInfo(), false, ctx);
  logitsScaled.applyScalar(scalar::ReverseSubtract, 1.0, &E);
  E.applyScalar(scalar::RELU, 0.0, &E);

  // gradient mask: sign(E)  — nonzero where hinge loss is active
  NDArray gradientMask(E.shapeInfo(), false, ctx);
  E.applyTransform(transform::Sign, &gradientMask);

  // dLdp = -z * gradientMask
  NDArray negZ(z.shapeInfo(), false, ctx);
  z.applyTransform(transform::Neg, &negZ);
  negZ.applyPairwiseTransform(pairwise::Multiply, &gradientMask, dLdp);

  // dLdl = -(logits * 2) * gradientMask = -logits*2 * gradientMask
  NDArray logitsTimes2(logits->shapeInfo(), false, ctx);
  logits->applyScalar(scalar::Multiply, 2.0, &logitsTimes2);
  NDArray dLdlTemp(logits->shapeInfo(), false, ctx);
  logitsTimes2.applyPairwiseTransform(pairwise::Multiply, &gradientMask, &dLdlTemp);
  dLdlTemp.applyTransform(transform::Neg, dLdl);

  switch (reductionMode) {
    case 1: {  // 1 - "none" and "weighted_sum"

      // dLdp *= weightsBroad
      NDArray dLdpWeighted(dLdp->shapeInfo(), false, ctx);
      dLdp->applyTrueBroadcast(BroadcastOpsTuple::Multiply(), weightsBroad, &dLdpWeighted, false);
      dLdp->assign(&dLdpWeighted);

      // dLdl *= weightsBroad
      NDArray dLdlWeighted(dLdl->shapeInfo(), false, ctx);
      dLdl->applyTrueBroadcast(BroadcastOpsTuple::Multiply(), weightsBroad, &dLdlWeighted, false);
      dLdl->assign(&dLdlWeighted);

      if (weights->isScalar()) {
        sd::ops::helpers::lossReduceSum(&E, dLdw);
      } else if (weights != weightsBroad) {
        std::vector<LongType> axesToReduceAlong =
            ShapeUtils::evalBroadcastBackwardAxis(weights->shapeInfo(), weightsBroad->shapeInfo());
        E.reduceAlongDimension(reduce::Sum, dLdw, &axesToReduceAlong, true);
      } else {
        dLdw->assign(&E);
      }
      break;
    }
    case 2:    // 2 - "weighted_mean"
    case 3: {  // 3 - "weighted_sum_by_nonzero_weights"
      // dLdp, dLdl scaled by weightsBroad / sum(weights) (or / count_nonzero(weights)); dLdw from E.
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

DECLARE_TYPES(hinge_loss_grad) {
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
  // Every operand admits numeric/BOOL (plus legalized FP8), as in hinge_loss. logits (0) and labels (2) are VALUE inputs:
  // DeclarableOp::execute converts them to dLdp's floating type before the body runs (ADR-0131), so
  // negZ/gradientMask are floating. weights (1) keeps its own body cast.
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->setValueInputs({0, 2});
}

DECLARE_SHAPE_FN(hinge_loss_grad) {
  auto predictionsShapeInfo = inputShape->at(0);
  auto weightsShapeInfo = inputShape->at(1);
  auto labelsShapeInfo = inputShape->at(2);

  // labels and predictions must have the same shapes
  REQUIRE_TRUE(shape::shapeEquals(labelsShapeInfo, predictionsShapeInfo), 0,
               "HINGE_LOSS_GRAD OP: labels and predictions arrays must have the same shapes, but got %s and %s "
               "correspondingly !",
               ShapeUtils::shapeAsString(labelsShapeInfo).c_str(),
               ShapeUtils::shapeAsString(predictionsShapeInfo).c_str());
  // weights array can be single scalar or has the same rank as labels, and must be broadcastable to labels
  REQUIRE_TRUE(shape::length(weightsShapeInfo) == 1 || shape::rank(weightsShapeInfo) == shape::rank(labelsShapeInfo), 0,
               "HINGE_LOSS_GRAD OP: weights array should hold one element or have the same rank as labels array, but got %i "
               "and %i correspondingly!",
               shape::rank(weightsShapeInfo), shape::rank(labelsShapeInfo));
  // check whether broadcast operation is possible for weights array
  REQUIRE_TRUE(
      shape::length(weightsShapeInfo) == 1 || ShapeUtils::areShapesBroadcastable(weightsShapeInfo, labelsShapeInfo), 0,
      "HINGE_LOSS_GRAD OP: shapes of weights and labels arrays should be broadcastable, but got weights = %s and "
      "labels = %s instead!",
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
