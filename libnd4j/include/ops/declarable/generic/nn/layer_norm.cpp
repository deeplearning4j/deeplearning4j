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
// @author Paul Dubs
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_layer_norm)

#include <ops/declarable/headers/nn.h>
#include <ops/declarable/headers/transforms.h>
#include <ops/declarable/helpers/addBias.h>
#include <ops/declarable/helpers/reverse.h>
#include <ops/declarable/helpers/layer_norm.h>
#include <helpers/ShapeUtils.h>

namespace sd {
namespace ops {

CONFIGURABLE_OP_IMPL(layer_norm, 2, 1, false, 0, -1) {
  auto input = INPUT_VARIABLE(0);
  auto gain = INPUT_VARIABLE(1);
  auto output = OUTPUT_VARIABLE(0);

  // Handle empty input gracefully - nothing to normalize
  if (input->isEmpty() || input->lengthOf() == 0) {
    return sd::Status::OK;
  }

  std::vector<sd::LongType> axis = *block.getIArguments();

  const bool isNCHW = block.getBArguments()->size() > 0 ? B_ARG(0) : true;  // 0-NCHW,  1-NHWC
  const int dimC = isNCHW ? 1 : input->rankOf() - 1;

  REQUIRE_TRUE(gain->rankOf() == 1 && gain->sizeAt(0) == input->sizeAt(dimC), 0,
               "LAYER_NORM OP: wrong shape of gain array, expected is {%i}, but got %s instead !", input->sizeAt(dimC),
               ShapeUtils::shapeAsString(gain).c_str());

  NDArray *bias = nullptr;
  if (block.width() > 2) {
    bias = INPUT_VARIABLE(2);
    REQUIRE_TRUE(bias->rankOf() == 1 && bias->sizeAt(0) == input->sizeAt(dimC), 0,
                 "LAYER_NORM OP: wrong shape of bias array, expected is {%i}, but got %s instead !",
                 input->sizeAt(dimC), ShapeUtils::shapeAsString(bias).c_str());
  }

  std::vector<sd::LongType> longAxis = ArrayUtils::toLongVector(axis);
  shape::checkDimensions(input->rankOf(), &longAxis);

  // Trailing axis (the common BERT case: [batch, seq, hidden] normalized over
  // hidden), with the channel axis (dimC) that same axis since the row kernels
  // index gain and bias by the normalized column: the helper computes the
  // LAYER_NORM program (KernelSpec NormContract.cpp, LayerNormTemplates.h's
  // STORED form) for every floating input, gain and bias, each addressed as the
  // view it is. CUDA's row kernel is the one the Triton lane replays bit-exactly.
  const int rank = input->rankOf();
  const bool lastDimNorm = longAxis.size() == 1 && longAxis[0] == rank - 1 && dimC == rank - 1;
  if (lastDimNorm) {
    helpers::layerNorm(input, gain, bias, output, longAxis, 1e-5, helpers::LayerNormValue::STORED,
                       block.launchContext());
    return sd::Status::OK;
  }

  // General path: normalization over other axes.

  // Pre-compute shape for mean/stdev with keepDims=true for broadcasting
  auto reducedShapeInfo = ShapeUtils::evalReduceShapeInfo('c', &longAxis, input->shapeInfo(), true, false, block.getWorkspace());

  // Create mean and stdev arrays on stack with pre-computed shape
  NDArray means(reducedShapeInfo, true, block.launchContext());
  NDArray stdev(reducedShapeInfo, true, block.launchContext());

  // Compute mean directly into pre-allocated array
  input->reduceAlongDimension(reduce::Mean, &means, &longAxis, true, false);

  // Compute variance directly into stdev array (we'll transform it to stdev in-place)
  input->varianceAlongDimension(variance::SummaryStatsVariance, stdev, false, &longAxis);

  // stdev = sqrt(variance + epsilon)
  stdev.applyScalar(scalar::Add, 1e-5, &stdev);
  stdev.applyTransform(transform::Sqrt, &stdev);

  // output = (input - mean) / stdev.
  // Use a temporary for (input - mean) to avoid read/write aliasing in the Divide broadcast.
  NDArray inputMinusMean(input->shapeInfo(), false, block.launchContext());
  input->applyTrueBroadcast(sd::BroadcastOpsTuple::Subtract(), &means, &inputMinusMean, false);
  inputMinusMean.applyTrueBroadcast(sd::BroadcastOpsTuple::Divide(), &stdev, output, false);

  // Apply gain and bias
  std::vector<sd::LongType> dimcVec = {dimC};
  output->applyBroadcast(sd::broadcast::Multiply, &dimcVec, gain, output);
  if (bias != nullptr) {
    helpers::addBias(block, *output, *bias, *output, isNCHW);
  }

  return sd::Status::OK;
}

DECLARE_TYPES(layer_norm) {
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
  getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING);
}

CUSTOM_OP_IMPL(layer_norm_bp, 3, -1, false, 0, -1) {
  auto input = INPUT_VARIABLE(0);
  auto gain = INPUT_VARIABLE(1);
  auto bias = block.width() == 4 ? INPUT_VARIABLE(2) : nullptr;
  auto eps = block.width() == 4 ? INPUT_VARIABLE(3) : INPUT_VARIABLE(2);

  auto dLdx = OUTPUT_VARIABLE(0);
  auto dLdg = OUTPUT_VARIABLE(1);
  auto dLdb = block.width() == 4 ? OUTPUT_VARIABLE(2) : nullptr;

  // Handle empty input gracefully - nothing to backpropagate
  if (input->isEmpty() || input->lengthOf() == 0) {
    return sd::Status::OK;
  }

  const bool isNCHW = block.getBArguments()->size() > 0 ? B_ARG(0) : true;  //  0-NCHW,  1-NHWC
  const int dimC = isNCHW ? 1 : input->rankOf() - 1;

  REQUIRE_TRUE(gain->rankOf() == 1 && gain->sizeAt(0) == input->sizeAt(dimC), 0,
               "LAYER_NORM_BP OP: wrong shape of gain array, expected is {%i}, but got %s instead !",
               input->sizeAt(dimC), ShapeUtils::shapeAsString(gain).c_str());

  std::vector<sd::LongType> axis = *block.getIArguments();

  std::vector<sd::LongType> longAxis = ArrayUtils::toLongVector(axis);

  if (bias != nullptr) {
    REQUIRE_TRUE(bias->rankOf() == 1 && bias->sizeAt(0) == input->sizeAt(dimC), 0,
                 "LAYER_NORM_BP OP: wrong shape of bias array, expected is {%i}, but got %s instead !",
                 input->sizeAt(dimC), ShapeUtils::shapeAsString(bias).c_str());
    std::vector<sd::LongType> dimCVector = {dimC};
    auto vec = ShapeUtils::evalDimsToExclude(input->rankOf(),1,dimCVector.data());
    eps->reduceAlongDimension(sd::reduce::Sum, dLdb, vec);
    delete vec;
  }

  const double epsilon = 1e-5;

  // Compute mean and inverse standard deviation WITH epsilon — must match the forward pass exactly.
  // The forward computes: output = (input - mean) / sqrt(var + eps) * gain + bias
  // Using standardize_bp (which divides by sqrt(var), no epsilon) produces systematically
  // wrong gradients, especially when variance is near zero (testLayerNormNoDeviation).
  auto reducedShapeInfo = ShapeUtils::evalReduceShapeInfo('c', &longAxis, input->shapeInfo(), true, false, block.getWorkspace());
  NDArray means(reducedShapeInfo, true, block.launchContext());
  NDArray invStd(reducedShapeInfo, true, block.launchContext());

  input->reduceAlongDimension(reduce::Mean, &means, &longAxis, true, false);
  input->varianceAlongDimension(variance::SummaryStatsVariance, invStd, false, &longAxis);
  invStd.applyScalar(scalar::Add, epsilon, &invStd);
  invStd.applyTransform(transform::Sqrt, &invStd);

  // standardized = (input - mean) / sqrt(var + eps), matching forward exactly.
  // Compute in two steps using a separate temporary to avoid read/write aliasing
  // in the Divide broadcast (source == target on CUDA can produce wrong results).
  NDArray inputMinusMean(input->shapeInfo(), false, block.launchContext());
  input->applyTrueBroadcast(sd::BroadcastOpsTuple::Subtract(), &means, &inputMinusMean, false);
  NDArray standardized(input->shapeInfo(), false, block.launchContext());
  inputMinusMean.applyTrueBroadcast(sd::BroadcastOpsTuple::Divide(), &invStd, &standardized, false);

  // dLdg = sum(eps_upstream * standardized, over all dims except dimC)
  NDArray epsTimesStd(input->shapeInfo(), false, block.launchContext());
  standardized.applyPairwiseTransform(sd::pairwise::Multiply, eps, &epsTimesStd);
  std::vector<sd::LongType> dimCVector = {dimC};
  auto vec = ShapeUtils::evalDimsToExclude(input->rankOf(), 1, dimCVector.data());
  epsTimesStd.reduceAlongDimension(sd::reduce::Sum, dLdg, vec);
  delete vec;

  // dLdx: analytical gradient of layer_norm w.r.t. input
  //
  // layer_norm(x) = (x - mean) / sqrt(var + eps) * g + b
  // Let xhat = (x - mean) / sqrt(var + eps),  dL/d(xhat) = eps_upstream * g
  //
  // dL/dx = (1/sqrt(var+eps)) * (dLdxhat - mean(dLdxhat) - xhat * mean(dLdxhat * xhat))
  //
  // where mean(...) is the mean over the normalization axes.
  //
  // Implementation note: all intermediate results are written to DISTINCT output arrays
  // (no read-write aliasing) to ensure correctness on CUDA where the same device
  // buffer appearing in both dX and dZ of a broadcast kernel can produce wrong results
  // when the broadcast shape info is non-trivial.

  // Step 1: dLdxHat = eps_upstream * gain (broadcast gain along dimC)
  //         Use a separate array; dLdx is written last to avoid read/write aliasing.
  NDArray dLdxHat(input->shapeInfo(), false, block.launchContext());
  std::vector<sd::LongType> dimvC = {dimC};
  eps->applyBroadcast(sd::broadcast::Multiply, &dimvC, gain, &dLdxHat);

  // Step 2: mean(dLdxHat) over normalization axes, keepDims=true for broadcasting
  NDArray dLdxHatMean(reducedShapeInfo, true, block.launchContext());
  dLdxHat.reduceAlongDimension(reduce::Mean, &dLdxHatMean, &longAxis, true, false);

  // Step 3: mean(dLdxHat * xhat) over normalization axes, keepDims=true
  NDArray dLdxHatTimesXhat(input->shapeInfo(), false, block.launchContext());
  dLdxHat.applyPairwiseTransform(sd::pairwise::Multiply, &standardized, &dLdxHatTimesXhat);
  NDArray dLdxHatTimesXhatMean(reducedShapeInfo, true, block.launchContext());
  dLdxHatTimesXhat.reduceAlongDimension(reduce::Mean, &dLdxHatTimesXhatMean, &longAxis, true, false);

  // Step 4: term = xhat * mean(dLdxHat * xhat)  [broadcast reducedShape → inputShape]
  NDArray term(input->shapeInfo(), false, block.launchContext());
  standardized.applyTrueBroadcast(sd::BroadcastOpsTuple::Multiply(), &dLdxHatTimesXhatMean, &term, false);

  // Step 5: numerator = dLdxHat - mean(dLdxHat)  [broadcast subtract, distinct source/target]
  NDArray numerator(input->shapeInfo(), false, block.launchContext());
  dLdxHat.applyTrueBroadcast(sd::BroadcastOpsTuple::Subtract(), &dLdxHatMean, &numerator, false);

  // Step 6: numerator2 = numerator - term  [elementwise subtract, distinct target]
  NDArray numerator2(input->shapeInfo(), false, block.launchContext());
  numerator.applyPairwiseTransform(sd::pairwise::Subtract, &term, &numerator2);

  // Step 7: dLdx = numerator2 / invStd  [broadcast divide; writes to output, no aliasing]
  numerator2.applyTrueBroadcast(sd::BroadcastOpsTuple::Divide(), &invStd, dLdx, false);

  return sd::Status::OK;
}

DECLARE_TYPES(layer_norm_bp) {
  getOpDescriptor()->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
  getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(layer_norm_bp) {
  if (inputShape->size() > 3) {
    return SHAPELIST(CONSTANT(inputShape->at(0)), CONSTANT(inputShape->at(1)), CONSTANT(inputShape->at(2)));
  }
  return SHAPELIST(CONSTANT(inputShape->at(0)), CONSTANT(inputShape->at(1)));
}

}  // namespace ops
}  // namespace sd

#endif
