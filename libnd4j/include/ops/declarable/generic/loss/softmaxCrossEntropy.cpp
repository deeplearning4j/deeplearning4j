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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 25.11.2017.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_softmax_cross_entropy_loss)

#include <ops/declarable/headers/loss.h>
#include <ops/declarable/helpers/LossReduceFold.h>

namespace sd {
namespace ops {

namespace {
// The reduction scalars of modes 2 and 3 stay on the device. A host read (e<T>()) during CUDA graph
// capture skips the D2H, returns the stale host copy and bakes it into every replay: DSP training
// reported loss 0 from the first replay on. The denominators and the divisions use FLOAT32 (DOUBLE for
// DOUBLE losses), so a large non-zero weight count stays exact for HALF/BFLOAT16 losses, as it did when
// the division ran in double on the host.
// ADR-0166: this is exactly DataTypeUtils::accumulatorType's float-kind contract (FLOAT32 for
// HALF/BFLOAT16/FLOAT32, DOUBLE for DOUBLE) restated as a local comparison; lossType is always
// float-kind here (the loss value itself), so the two are equivalent for every reachable input.
DataType lossDivisionType(DataType lossType) { return DataTypeUtils::accumulatorType(lossType); }

// The mode 2/3 denominators come from helpers::lossMeanDenominator (LossReduceFold.h), shared by every
// loss op. Mode 3 counts over weightsBroad, which holds the single copy only while normalizeLossWeights
// has not tiled it to the losses: a rank-0 weight and a flattened [1, 1] weight are not tiled, a [1]
// weight against [N] losses is, and its count is already N.

struct LossWeightBroadcast {
  NDArray* values;
  bool flattenedVector;
};

// The softmax-cross-entropy loss reduces its class axis before applying weights. A row or column
// vector with a singleton dimension therefore names per-example weights and must be flattened to
// that reduced shape before broadcasting. Keep this normalization shared by forward and gradient;
// otherwise an input admitted by lossShapeInfo validation can be tiled with a different rank in
// the gradient path. The returned array is borrowed only when it is exactly the original weights.
LossWeightBroadcast normalizeLossWeights(NDArray* weights, NDArray* perLossValues) {
  if (weights->isScalar() || weights->isSameShape(perLossValues)) return {weights, false};

  if (perLossValues->rankOf() == 1 && weights->isVector() && weights->rankOf() > 1) {
    std::vector<LongType> vectorShape = {weights->lengthOf()};
    return {weights->reshape(weights->ordering(), vectorShape), true};
  }

  return {new NDArray(weights->tileToShape(perLossValues->shapeInfo())), false};
}

// Map a per-loss derivative back to the caller's weight shape. A normalized row/column vector
// represents the same per-example weights, so reduce only if broadcasting actually expanded it,
// then reshape the result (without changing its logical order) to the original metadata shape.
void assignLossWeightGradient(NDArray* perLossGradient, NDArray* weights, const LossWeightBroadcast& normalized,
                              NDArray* output) {
  if (normalized.flattenedVector) {
    NDArray* normalizedGradient = perLossGradient;
    NDArray* ownedNormalizedGradient = nullptr;
    if (!normalized.values->isSameShape(perLossGradient)) {
      std::vector<LongType> axesToReduceAlong =
          ShapeUtils::evalBroadcastBackwardAxis(normalized.values->shapeInfo(), perLossGradient->shapeInfo());
      ownedNormalizedGradient = new NDArray(normalized.values->shapeInfo(), output->dataType(), false,
                                            output->getContext());
      perLossGradient->reduceAlongDimension(reduce::Sum, ownedNormalizedGradient, &axesToReduceAlong, true);
      normalizedGradient = ownedNormalizedGradient;
    }

    std::vector<LongType> originalShape(weights->rankOf());
    for (int axis = 0; axis < weights->rankOf(); axis++) originalShape[axis] = weights->sizeAt(axis);
    NDArray* originalShapeGradient = normalizedGradient->reshape(weights->ordering(), originalShape);
    output->assign(originalShapeGradient);
    delete originalShapeGradient;
    delete ownedNormalizedGradient;
    return;
  }

  if (weights != normalized.values) {
    // The broadcast-backward axes name axes of the per-loss shape, and weights may have LOWER rank
    // (e.g. [C1] weights against a [N, C1] per-loss shape of rank-3 logits). A keepDims reduction
    // would yield [1, C1] there, not the weights' own [C1]. Reduce away the broadcast axes, then
    // reshape to the weights' metadata shape: the lengths always agree, since exactly the axes the
    // weights were broadcast along are removed. Same contract as the flattened branch above.
    std::vector<LongType> axesToReduceAlong =
        ShapeUtils::evalBroadcastBackwardAxis(weights->shapeInfo(), normalized.values->shapeInfo());
    NDArray* reduced = perLossGradient->reduceAlongDimension(reduce::Sum, &axesToReduceAlong, false);
    std::vector<LongType> weightShape(weights->rankOf());
    for (int axis = 0; axis < weights->rankOf(); axis++) weightShape[axis] = weights->sizeAt(axis);
    NDArray* weightShapeGradient = reduced->reshape(weights->ordering(), weightShape);
    output->assign(weightShapeGradient);
    delete weightShapeGradient;
    delete reduced;
  } else {
    output->assign(perLossGradient);
  }
}
}  // namespace

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(softmax_cross_entropy_loss, 3, 1, false, 1, 1) {
  auto logits = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto labels = INPUT_VARIABLE(2);
  auto output = OUTPUT_VARIABLE(0);

  int reductionMode =
      INT_ARG(0);  // 0 - "none"; 1 - "weighted_sum";  2 - "weighted_mean";  3 - "weighted_sum_by_nonzero_weights"
  double labelsSmoothing = T_ARG(0);

  // input validation
  REQUIRE_TRUE(labels->isSameShape(logits), 0,
               "SOFTMAX_CROSS_ENTROPY_LOSS OP: labels and logits arrays must have the same shapes, but got %s and %s "
               "correspondingly !",
               ShapeUtils::shapeAsString(labels).c_str(), ShapeUtils::shapeAsString(logits).c_str());
  // only 4 possible reduction modes exist
  REQUIRE_TRUE(reductionMode == 0 || reductionMode == 1 || reductionMode == 2 || reductionMode == 3, 0,
               "SOFTMAX_CROSS_ENTROPY_LOSS OP: reduction mode value is not acceptable, possible values are 0, 1, 2, 3, "
               "but got %i instead!",
               reductionMode);
  // smoothing is possible for rank of logits/labels > 1
  REQUIRE_TRUE(labels->rankOf() > 1 || (labels->rankOf() == 1 && labelsSmoothing == 0.), 0,
               "SOFTMAX_CROSS_ENTROPY_LOSS OP: smoothing is not possible when rank of labels/ logits = 1 !");

  if (!output->isScalar()) {
    // As in the reduced modes and in the gradient op, any weights that broadcast to the per-example loss are
    // accepted: one element of any rank, a per-example vector, or an array of the loss's rank (ADR-0173).
    REQUIRE_TRUE(weights->lengthOf() == 1 || ShapeUtils::areShapesBroadcastable(*weights, *output), 0,
                 "SOFTMAX_CROSS_ENTROPY_LOSS OP: shapes of weights and output arrays should be broadcastable, but got "
                 "weights = %s and output = %s instead!",
                 ShapeUtils::shapeAsString(weights).c_str(), ShapeUtils::shapeAsString(labels).c_str());
  }

  auto ctx = block.launchContext();

  // The loss is held in the logits' floating type: labels and weights of another type are converted to
  // it before they meet the logits terms in a same-type kernel (ADR-0173).
  const DataType lossType = logits->dataType();
  NDArray* const weightsIn = weights;
  if (weights->dataType() != lossType) weights = weights->cast(lossType);

  // If label_smoothing is nonzero, smooth the labels towards 1/num_classes.
  // cLabels is heap-allocated by cast(); newLabels may also be heap-allocated.
  NDArray* cLabels = labels->cast(lossType);
  NDArray* newLabels = cLabels;
  if (labelsSmoothing != 0.) {
    newLabels = new NDArray(cLabels->shapeInfo(), false, ctx);
    // newLabels = (1 - labelsSmoothing) * cLabels + (labelsSmoothing / numClasses)
    cLabels->applyScalar(scalar::Multiply, (1.0 - labelsSmoothing), newLabels);
    double addVal = labelsSmoothing / cLabels->sizeAt(1);
    newLabels->applyScalar(scalar::Add, addVal, newLabels);
  }

  std::vector<LongType> dimensions = {-1};

  // maxLogits: heap (reduceAlongDimension)
  NDArray* maxLogits = logits->reduceAlongDimension(reduce::Max, &dimensions, true);

  // shiftedLogits = logits - maxLogits  (stack)
  // maxLogits has shape [...,1] (keepDims); logits has shape [...,C] → must use broadcast subtract
  NDArray shiftedLogits(logits->shapeInfo(), logits->dataType(), false, ctx);
  logits->applyTrueBroadcast(BroadcastOpsTuple::Subtract(), maxLogits, &shiftedLogits, false);

  // expShifted = exp(shiftedLogits)  (stack)
  NDArray expShifted(shiftedLogits.shapeInfo(), false, ctx);
  shiftedLogits.applyTransform(transform::Exp, &expShifted);

  // sumExp: heap (reduceAlongDimension)
  NDArray* sumExp = expShifted.reduceAlongDimension(reduce::Sum, &dimensions, true);

  // logSumExp = log(sumExp)  (stack, same shape as sumExp)
  NDArray logSumExp(sumExp->shapeInfo(), false, ctx);
  sumExp->applyTransform(transform::Log, &logSumExp);

  // diff = logSumExp - shiftedLogits  (stack, same shape as logits)
  // logSumExp has shape [...,1]; shiftedLogits has shape [...,C] → must use broadcast subtract
  NDArray diff(logits->shapeInfo(), logits->dataType(), false, ctx);
  logSumExp.applyTrueBroadcast(BroadcastOpsTuple::Subtract(), &shiftedLogits, &diff, false);

  // product = newLabels * diff  (stack)
  NDArray product(logits->shapeInfo(), false, ctx);
  newLabels->applyPairwiseTransform(pairwise::Multiply, &diff, &product);

  // E: heap (reduceAlongDimension, no keepDims)
  NDArray* E = product.reduceAlongDimension(reduce::Sum, &dimensions);

  // Normalize weights once against the reduced per-example loss shape.
  LossWeightBroadcast normalizedWeights = normalizeLossWeights(weights, E);
  NDArray* weightsBroad = normalizedWeights.values;

  // multiply E on weights (original approach — in-place pairwise multiply)
  *E *= *weightsBroad;

  switch (reductionMode) {
    case 0:  // 0 - "none", un-reduced weighted losses with the same shape as labels.
      output->assign(E);
      break;

    case 1: {  // 1 - "weighted_sum", output is scalar and equal to sum of all elements of E array
      sd::ops::helpers::lossReduceSum(E, output);
      break;
    }
    case 2:    // 2 - "weighted_mean": sum(E) / sum(weights)
    case 3: {  // 3 - "weighted_sum_by_nonzero_weights": sum(E) / count_nonzero(weights)
      // A zero denominator yields 0 (DivideNoNan), as the former host branch did.
      const DataType divType = lossDivisionType(E->dataType());
      NDArray eSum(E->dataType(), ctx);
      sd::ops::helpers::lossReduceSum(E, &eSum);
      NDArray loss(divType, ctx);
      eSum.applyTransform(transform::Assign, &loss);
      NDArray denominator(divType, ctx);
      sd::ops::helpers::lossMeanDenominator(reductionMode, weights, weightsBroad, E->lengthOf(), &denominator);
      loss.applyScalarArr(scalar::DivideNoNan, &denominator, &loss);
      loss.applyTransform(transform::Assign, output);
      break;
    }
  }

  // Clean up heap-allocated intermediates
  delete maxLogits;
  delete sumExp;
  delete E;
  if (weightsBroad != weights) delete weightsBroad;
  if (weights != weightsIn) delete weights;
  if (newLabels != cLabels) delete newLabels;
  delete cLabels;

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
DECLARE_TYPES(softmax_cross_entropy_loss) {
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING);
  // logits (0), weights (1), and labels (2) are VALUE inputs: ValueInputDtypeGuard widens integer/bool and
  // mixed-float operands to their floating compute join before the body runs instead of narrowing wider
  // weights/labels down to logits' type.
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(2, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->setValueInputs({0, 1, 2});
}

//////////////////////////////////////////////////////////////////////////
DECLARE_SHAPE_FN(softmax_cross_entropy_loss) {
  auto logitsShapeInfo = inputShape->at(0);
  auto weightsShapeInfo = inputShape->at(1);
  auto labelsShapeInfo = inputShape->at(2);

  // labels and logits must have the same shapes
  REQUIRE_TRUE(shape::shapeEquals(logitsShapeInfo, labelsShapeInfo), 0,
               "SOFTMAX_CROSS_ENTROPY_LOSS OP: labels and logits arrays must have the same shapes, but got %s and %s "
               "correspondingly!",
               ShapeUtils::shapeAsString(labelsShapeInfo).c_str(), ShapeUtils::shapeAsString(logitsShapeInfo).c_str());

  DataType outType = DataTypeUtils::pickFloatingType(ArrayOptions::dataType(logitsShapeInfo));
  LongType* outShapeInfo = nullptr;

  if (INT_ARG(0) != 0)  // in this case output is scalar
    outShapeInfo = ConstantShapeHelper::getInstance().scalarShapeInfo(outType);
  else {  // in this case output has the shape as labels and logits minus last dimension
    std::vector<LongType> dimensions = {-1};
    outShapeInfo = ShapeUtils::evalReduceShapeInfo(shape::order(logitsShapeInfo), &dimensions, logitsShapeInfo, outType,
                                                   false, true, block.getWorkspace());

    // weights must broadcast to the per-example loss (one element of any rank included), as in the
    // reduced modes and in the gradient op
    REQUIRE_TRUE(
        shape::length(weightsShapeInfo) == 1 || ShapeUtils::areShapesBroadcastable(weightsShapeInfo, outShapeInfo), 0,
        "SOFTMAX_CROSS_ENTROPY_LOSS OP: shapes of weights and output arrays should be broadcastable, but got weights = "
        "%s and output = %s instead!",
        ShapeUtils::shapeAsString(weightsShapeInfo).c_str(), ShapeUtils::shapeAsString(outShapeInfo).c_str());
  }

  return SHAPELIST(outShapeInfo);
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(softmax_cross_entropy_loss_grad, 3, 3, false, 1, 1) {
  auto logits = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto labels = INPUT_VARIABLE(2);

  auto dLdp = OUTPUT_VARIABLE(0);  // dL/dlogits
  auto dLdw = OUTPUT_VARIABLE(1);  // dL/dweights
  auto dLdl = OUTPUT_VARIABLE(2);  // dL/dlabels

  auto labelsSmoothing = T_ARG(0);

  int reductionMode =
      INT_ARG(0);  // 0 - "none"; 1 - "weighted_sum";  2 - "weighted_mean";  3 - "weighted_sum_by_nonzero_weights"
  // take into account Alex's proposition to treat "none" the same as "weighted_sum" mode when calculating gradients
  if (reductionMode == 0) reductionMode = 1;

  std::vector<LongType> *dimensions = new std::vector<LongType>({-1});

  // input validation
  REQUIRE_TRUE(labels->isSameShape(logits), 0,
               "SOFTMAX_CROSS_ENTROPY_LOSS_GRAD OP: labels and logits arrays must have the same shapes, but got %s and "
               "%s correspondingly !",
               ShapeUtils::shapeAsString(labels).c_str(), ShapeUtils::shapeAsString(logits).c_str());
  REQUIRE_TRUE(reductionMode == 0 || reductionMode == 1 || reductionMode == 2 || reductionMode == 3, 0,
               "SOFTMAX_CROSS_ENTROPY_LOSS_GRAD OP: reduction mode value is not acceptable, possible values are 0, 1, "
               "2, 3, but got %i instead!",
               reductionMode);
 auto lossShapeInfo = ShapeUtils::evalReduceShapeInfo(logits->ordering(), dimensions, logits->shapeInfo(), false,
                                                      false, block.getWorkspace());
  // Any weights broadcastable to the loss shape are accepted: a [1,1] (or otherwise
  // lower/equal-rank) per-example weight vector broadcasts to the per-row loss exactly like a
  // scalar does, and every branch below tiles weights through weightsBroad already.
  REQUIRE_TRUE(weights->isScalar() || ShapeUtils::areShapesBroadcastable(weights->shapeInfo(), lossShapeInfo), 0,
               "SOFTMAX_CROSS_ENTROPY_LOSS_GRAD OP: shapes of weights and loss arrays should be broadcastable, but got "
               "weights = %s and loss = %s instead!",
               ShapeUtils::shapeAsString(weights).c_str(), ShapeUtils::shapeAsString(lossShapeInfo).c_str());
  REQUIRE_TRUE(labels->rankOf() > 1 || (labels->rankOf() == 1 && labelsSmoothing == 0.), 0,
               "SOFTMAX_CROSS_ENTROPY_LOSS_GRAD OP: smoothing is not possible when rank of labels/ logits = 1 !");

  auto ctx = block.launchContext();

  // The loss is held in the logits' floating type: labels and weights of another type are converted to
  // it before they meet the logits terms in a same-type kernel (ADR-0173).
  const DataType lossType = logits->dataType();
  NDArray* const weightsIn = weights;
  if (weights->dataType() != lossType) weights = weights->cast(lossType);

  // If label_smoothing is nonzero, smooth the labels towards 1/num_classes.
  NDArray* cLabels = labels->cast(lossType);
  NDArray* newLabels = cLabels;
  if (labelsSmoothing != 0.) {
    newLabels = new NDArray(cLabels->shapeInfo(), false, ctx);
    // newLabels = (1 - labelsSmoothing) * cLabels + (labelsSmoothing / numClasses)
    cLabels->applyScalar(scalar::Multiply, (1.0 - labelsSmoothing), newLabels);
    double addVal = labelsSmoothing / cLabels->sizeAt(1);
    newLabels->applyScalar(scalar::Add, addVal, newLabels);
  }

  // Compute softmax
  // maxLogits: heap
  NDArray* maxLogits = logits->reduceAlongDimension(reduce::Max, dimensions, true);

  // shiftedLogits = logits - maxLogits  (stack)
  // maxLogits has shape [...,1] (keepDims); logits has shape [...,C] → must use broadcast subtract
  NDArray shiftedLogits(logits->shapeInfo(), logits->dataType(), false, ctx);
  logits->applyTrueBroadcast(BroadcastOpsTuple::Subtract(), maxLogits, &shiftedLogits, false);

  // expShifted = exp(shiftedLogits)  (stack)
  NDArray expShifted(shiftedLogits.shapeInfo(), false, ctx);
  shiftedLogits.applyTransform(transform::Exp, &expShifted);

  // sumExp: heap
  NDArray* sumExp = expShifted.reduceAlongDimension(reduce::Sum, dimensions, true);

  // softmax = expShifted / sumExp  (stack)
  // sumExp has shape [...,1] (keepDims); expShifted has shape [...,C] → must use broadcast divide
  NDArray softmax(expShifted.shapeInfo(), expShifted.dataType(), false, ctx);
  expShifted.applyTrueBroadcast(BroadcastOpsTuple::Divide(), sumExp, &softmax, false);

  // dEdp = softmax * sum_i(labels_i) - newLabels
  // labelSum: heap
  NDArray* labelSum = newLabels->reduceAlongDimension(reduce::Sum, dimensions, true);

  // softmaxTimesLabelSum = softmax * labelSum  (stack)
  // labelSum has shape [...,1] (keepDims); softmax has shape [...,C] → must use broadcast multiply
  NDArray softmaxTimesLabelSum(softmax.shapeInfo(), softmax.dataType(), false, ctx);
  softmax.applyTrueBroadcast(BroadcastOpsTuple::Multiply(), labelSum, &softmaxTimesLabelSum, false);

  // dLdp = softmaxTimesLabelSum - newLabels  (write directly to output)
  softmaxTimesLabelSum.applyPairwiseTransform(pairwise::Subtract, newLabels, dLdp);

  // dEdl = -(1 - labelsSmoothing) * log(softmax)
  // logSoftmax = log(softmax)  (stack)
  NDArray logSoftmax(softmax.shapeInfo(), false, ctx);
  softmax.applyTransform(transform::Log, &logSoftmax);

  // negLogSoftmax = -logSoftmax  (stack)
  NDArray negLogSoftmax(logSoftmax.shapeInfo(), false, ctx);
  logSoftmax.applyTransform(transform::Neg, &negLogSoftmax);

  // dLdl = negLogSoftmax * (1 - labelsSmoothing)
  negLogSoftmax.applyScalar(scalar::Multiply, (1.0 - labelsSmoothing), dLdl);

  // Recompute E for gradient weight calculations
  // maxLogits2: heap
  NDArray* maxLogits2 = logits->reduceAlongDimension(reduce::Max, dimensions, true);

  // shiftedLogits2 = logits - maxLogits2  (stack)
  // maxLogits2 has shape [...,1] (keepDims); logits has shape [...,C] → must use broadcast subtract
  NDArray shiftedLogits2(logits->shapeInfo(), logits->dataType(), false, ctx);
  logits->applyTrueBroadcast(BroadcastOpsTuple::Subtract(), maxLogits2, &shiftedLogits2, false);

  // expShifted2 = exp(shiftedLogits2)  (stack)
  NDArray expShifted2(shiftedLogits2.shapeInfo(), false, ctx);
  shiftedLogits2.applyTransform(transform::Exp, &expShifted2);

  // sumExp2: heap
  NDArray* sumExp2 = expShifted2.reduceAlongDimension(reduce::Sum, dimensions, true);

  // logSumExp = log(sumExp2)  (stack)
  NDArray logSumExp(sumExp2->shapeInfo(), false, ctx);
  sumExp2->applyTransform(transform::Log, &logSumExp);

  // diff = logSumExp - shiftedLogits2  (stack)
  // logSumExp has shape [...,1]; shiftedLogits2 has shape [...,C] → must use broadcast subtract
  NDArray diff(logits->shapeInfo(), logits->dataType(), false, ctx);
  logSumExp.applyTrueBroadcast(BroadcastOpsTuple::Subtract(), &shiftedLogits2, &diff, false);

  // product = newLabels * diff  (stack)
  NDArray product(logits->shapeInfo(), false, ctx);
  newLabels->applyPairwiseTransform(pairwise::Multiply, &diff, &product);

  // E: heap
  NDArray* E = product.reduceAlongDimension(reduce::Sum, dimensions);

  // Use the same reduced-loss weight shape as the forward op. In particular, flatten admitted
  // rank-2 row/column vectors before tiling to the rank-1 per-example loss.
  LossWeightBroadcast normalizedWeights = normalizeLossWeights(weights, E);
  auto weightsBroad = normalizedWeights.values;

  // Also tile weights to dLdp shape for logit/label gradient scaling.
  // dLdp has shape [..., numClasses] while weightsBroad has shape [...] (1 fewer dim).
  // For perExample [N]: reshape to [N,1] then tile to [N,C] for row-wise scaling.
  // For perOutput [N,C]: same shape as dLdp, no tiling needed.
  auto weightsBroadFull = weights;
  if (!weights->isScalar() && !weights->isSameShape(dLdp)) {
    if (weightsBroad->rankOf() < dLdp->rankOf()) {
      // weightsBroad has shape [...] (e.g. [N]); dLdp has shape [..., C] (e.g. [N, C]).
      // Append a trailing 1 to weightsBroad's shape, then tile to dLdp's shape.
      // This gives row-wise scaling: result[i,j] = weightsBroad[i] for all j.
      std::vector<LongType> wColShape(weightsBroad->rankOf() + 1);
      for (int _d = 0; _d < weightsBroad->rankOf(); _d++) wColShape[_d] = weightsBroad->sizeAt(_d);
      wColShape[weightsBroad->rankOf()] = 1;
      NDArray* wbColPtr = weightsBroad->reshape('c', wColShape);
      weightsBroadFull = new NDArray(wbColPtr->tileToShape(dLdp->shapeInfo()));
      delete wbColPtr;
    } else {
      weightsBroadFull = new NDArray(weightsBroad->tileToShape(dLdp->shapeInfo()));
    }
  }

  auto excludeDims = ShapeUtils::evalDimsToExclude(dLdp->rankOf(), dimensions->size(), dimensions->data());

  // Every scalar below stays on the device, as in the forward op. The scalar kernel writes its output as
  // the input's dtype, so each applyScalarArr target has the dtype of the array it is called on.
  switch (reductionMode) {
    case 1: {  // 1 - "none" and "weighted_sum"
      if (weights->isScalar() || weights->lengthOf() == 1) {
        NDArray eSum(E->dataType(), ctx);
        sd::ops::helpers::lossReduceSum(E, &eSum);
        dLdw->assign(&eSum);
        dLdp->applyScalarArr(scalar::Multiply, weights, dLdp);
        dLdl->applyScalarArr(scalar::Multiply, weights, dLdl);
      } else {
        dLdp->applyBroadcast(broadcast::Multiply, excludeDims, weightsBroad, dLdp);
        dLdl->applyBroadcast(broadcast::Multiply, excludeDims, weightsBroad, dLdl);

        assignLossWeightGradient(E, weights, normalizedWeights, dLdw);
      }
      break;
    }
    case 2: {  // 2 - "weighted_mean"
      // A zero sum of weights gives zero gradients (DivideNoNan), as the former host branch did.
      NDArray sumW(lossDivisionType(E->dataType()), ctx);
      sd::ops::helpers::lossMeanDenominator(2, weights, weightsBroad, E->lengthOf(), &sumW);
      if (weights->isScalar() || weights->lengthOf() == 1) {
        // dLdp *= weights / sumW
        NDArray wDivSum(weights->shapeInfo(), sumW.dataType(), false, ctx);
        weights->applyTransform(transform::Assign, &wDivSum);
        wDivSum.applyScalarArr(scalar::DivideNoNan, &sumW, &wDivSum);
        dLdp->applyScalarArr(scalar::Multiply, &wDivSum, dLdp);
        dLdl->applyScalarArr(scalar::Multiply, &wDivSum, dLdl);
        double zero = 0.0;
        dLdw->assign(zero);
      } else {
        // Scale dLdp and dLdl by (w / sumW) row-wise.
        // weightsBroadFull has shape matching dLdp (tiled in the setup above).
        NDArray wbDivSum(weightsBroadFull->shapeInfo(), false, ctx);
        weightsBroadFull->applyScalarArr(scalar::DivideNoNan, &sumW, &wbDivSum);
        dLdp->applyPairwiseTransform(pairwise::Multiply, &wbDivSum, dLdp);
        dLdl->applyPairwiseTransform(pairwise::Multiply, &wbDivSum, dLdl);

        // dLdw = (E * sumW - sum(E * weightsBroad)) / sumW^2
        NDArray ETimesSum(E->shapeInfo(), false, ctx);
        E->applyScalarArr(scalar::Multiply, &sumW, &ETimesSum);

        // ETimesWeights = E * weightsBroad  (stack)
        NDArray ETimesWeights(E->shapeInfo(), false, ctx);
        E->applyPairwiseTransform(pairwise::Multiply, weightsBroad, &ETimesWeights);
        NDArray ETimesWeightsSum(E->dataType(), ctx);
        sd::ops::helpers::lossReduceSum(&ETimesWeights, &ETimesWeightsSum);

        // Dividing by sumW twice keeps a HALF sumW^2 from overflowing to infinity.
        NDArray result(E->shapeInfo(), false, ctx);
        ETimesSum.applyScalarArr(scalar::Subtract, &ETimesWeightsSum, &result);
        result.applyScalarArr(scalar::DivideNoNan, &sumW, &result);
        result.applyScalarArr(scalar::DivideNoNan, &sumW, &result);

        assignLossWeightGradient(&result, weights, normalizedWeights, dLdw);
      }
      break;
    }
    case 3: {  // 3 - "weighted_sum_by_nonzero_weights"
      // No non-zero weight gives zero gradients (DivideNoNan), as the former host branch did.
      NDArray count(lossDivisionType(E->dataType()), ctx);
      sd::ops::helpers::lossMeanDenominator(3, weights, weightsBroad, E->lengthOf(), &count);
      if (weights->isScalar() || weights->lengthOf() == 1) {
        NDArray wDivNum(weights->shapeInfo(), count.dataType(), false, ctx);
        weights->applyTransform(transform::Assign, &wDivNum);
        wDivNum.applyScalarArr(scalar::DivideNoNan, &count, &wDivNum);
        dLdp->applyScalarArr(scalar::Multiply, &wDivNum, dLdp);
        dLdl->applyScalarArr(scalar::Multiply, &wDivNum, dLdl);

        // dLdw = sum(E) / count
        NDArray eSum(E->dataType(), ctx);
        sd::ops::helpers::lossReduceSum(E, &eSum);
        NDArray eSumDivNum(count.dataType(), ctx);
        eSum.applyTransform(transform::Assign, &eSumDivNum);
        eSumDivNum.applyScalarArr(scalar::DivideNoNan, &count, &eSumDivNum);
        dLdw->assign(&eSumDivNum);
      } else {
        // Scale dLdp and dLdl by (w / numNonZeroWeights) row-wise.
        // weightsBroadFull has shape matching dLdp (tiled in the setup above).
        NDArray wbDivNum(weightsBroadFull->shapeInfo(), false, ctx);
        weightsBroadFull->applyScalarArr(scalar::DivideNoNan, &count, &wbDivNum);
        dLdp->applyPairwiseTransform(pairwise::Multiply, &wbDivNum, dLdp);
        dLdl->applyPairwiseTransform(pairwise::Multiply, &wbDivNum, dLdl);

        // eDivNum = E / numOfNonZeroWeights  (stack)
        NDArray eDivNum(E->shapeInfo(), false, ctx);
        E->applyScalarArr(scalar::DivideNoNan, &count, &eDivNum);
        assignLossWeightGradient(&eDivNum, weights, normalizedWeights, dLdw);
      }
      break;
    }
  }

  // Clean up heap-allocated intermediates
  delete maxLogits;
  delete sumExp;
  delete labelSum;
  delete maxLogits2;
  delete sumExp2;
  delete E;
  if (weightsBroad != weights) delete weightsBroad;
  if (weightsBroadFull != weights && weightsBroadFull != weightsBroad) delete weightsBroadFull;
  if (weights != weightsIn) delete weights;
  if (newLabels != cLabels) delete newLabels;
  delete cLabels;
  delete dimensions;
  delete excludeDims;

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
DECLARE_TYPES(softmax_cross_entropy_loss_grad) {
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
  // logits (0), weights (1), and labels (2) are VALUE inputs (same widening contract as softmax_cross_entropy_loss).
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(2, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(3, {ALL_FLOATS})
      ->setAllowedInputTypes(4, {ALL_FLOATS})
      ->setAllowedInputTypes(5, {ALL_FLOATS})
      ->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->setValueInputs({0, 1, 2});
}

//////////////////////////////////////////////////////////////////////////
DECLARE_SHAPE_FN(softmax_cross_entropy_loss_grad) {
  auto logitsShapeInfo = inputShape->at(0);
  auto weightsShapeInfo = inputShape->at(1);
  auto labelsShapeInfo = inputShape->at(2);

  std::vector<LongType> dimensions = {-1};

  // labels and logits must have the same shapes
  REQUIRE_TRUE(shape::shapeEquals(logitsShapeInfo, labelsShapeInfo), 0,
               "SOFTMAX_CROSS_ENTROPY_LOSS_GRAD OP: labels and logits arrays must have the same shapes, but got %s and "
               "%s correspondingly!",
               ShapeUtils::shapeAsString(labelsShapeInfo).c_str(), ShapeUtils::shapeAsString(logitsShapeInfo).c_str());
 auto lossShapeInfo = ShapeUtils::evalReduceShapeInfo(shape::order(logitsShapeInfo), &dimensions, logitsShapeInfo,
                                                      false, false, block.getWorkspace());
  // weights array must be broadcastable to the loss shape (scalars and lower-rank per-example
  // vectors included); the implementation tiles through weightsBroad already.
  REQUIRE_TRUE(shape::isScalar(weightsShapeInfo) || ShapeUtils::areShapesBroadcastable(weightsShapeInfo, lossShapeInfo),
               0,
               "SOFTMAX_CROSS_ENTROPY_LOSS_GRAD OP: shapes of weights and loss arrays should be broadcastable, but got "
               "weights = %s and loss = %s instead!",
               ShapeUtils::shapeAsString(weightsShapeInfo).c_str(), ShapeUtils::shapeAsString(lossShapeInfo).c_str());

  auto outType = DataTypeUtils::pickFloatingType(ArrayOptions::dataType(logitsShapeInfo));

  auto dLdpShapeInfo = ConstantShapeHelper::getInstance().bufferForShapeInfo(outType, shape::order(logitsShapeInfo),
                                                                             shape::rank(logitsShapeInfo),
                                                                             shape::shapeOf(logitsShapeInfo))->primary();

  auto dLdwShapeInfo = ConstantShapeHelper::getInstance().bufferForShapeInfo(outType, shape::order(weightsShapeInfo),
                                                                             shape::rank(weightsShapeInfo),
                                                                             shape::shapeOf(weightsShapeInfo))->primary();

  auto dLdlShapeInfo = ConstantShapeHelper::getInstance().bufferForShapeInfo(outType, shape::order(labelsShapeInfo),
                                                                             shape::rank(labelsShapeInfo),
                                                                             shape::shapeOf(labelsShapeInfo))->primary();
  return SHAPELIST(dLdpShapeInfo, dLdwShapeInfo, dLdlShapeInfo);
}

}  // namespace ops
}  // namespace sd

#endif
