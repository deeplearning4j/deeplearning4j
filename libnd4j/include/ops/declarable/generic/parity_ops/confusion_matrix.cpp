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
// @author @cpuheater
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_confusion_matrix)

#include <array/NDArray.h>
#include <array/NDArrayList.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/confusion.h>

#include <array>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(confusion_matrix, 2, 1, false, 0, -2) {
  auto labels = INPUT_VARIABLE(0);
  auto predictions = INPUT_VARIABLE(1);
  NDArray *weights = nullptr;
  if (block.width() > 2) {
    weights = INPUT_VARIABLE(2);
    REQUIRE_TRUE(weights->isSameShape(predictions), 0,
                 "CONFUSION_MATRIX: Weights and predictions should have equal shape");
  }
  auto output = OUTPUT_NULLIFIED(0);

  auto* minPredictionArr = predictions->reduceNumber(reduce::Min);
  int minPrediction = minPredictionArr->e<int>(0);
  delete minPredictionArr;
  
  auto* minLabelArr = labels->reduceNumber(reduce::Min);
  int minLabel = minLabelArr->e<int>(0);
  delete minLabelArr;

  REQUIRE_TRUE(minLabel >= 0, 0, "CONFUSION_MATRIX: Labels contains negative values !");
  REQUIRE_TRUE(minPrediction >= 0, 0, "CONFUSION_MATRIX: Predictions contains negative values !");
  REQUIRE_TRUE(labels->isVector(), 0, "CONFUSION_MATRIX: Labels input should be a Vector, but got %iD instead",
               labels->rankOf());
  REQUIRE_TRUE(predictions->isVector(), 0, "CONFUSION_MATRIX: Predictions input should be Vector, but got %iD instead",
               predictions->rankOf());
  REQUIRE_TRUE(labels->isSameShape(predictions), 0, "CONFUSION_MATRIX: Labels and predictions should have equal shape");

  // A label or prediction indexes a row or column of the output: one past the number of
  // classes (given as an argument) would write outside it.
  auto* maxPredictionArr = predictions->reduceNumber(reduce::Max);
  const LongType maxPrediction = maxPredictionArr->e<LongType>(0);
  delete maxPredictionArr;
  auto* maxLabelArr = labels->reduceNumber(reduce::Max);
  const LongType maxLabel = maxLabelArr->e<LongType>(0);
  delete maxLabelArr;
  const LongType numClasses = output->sizeAt(0);
  REQUIRE_TRUE(maxLabel < numClasses && maxPrediction < numClasses, 0,
               "CONFUSION_MATRIX: labels and predictions must be below the number of classes %lld, "
               "but the largest label is %lld and the largest prediction %lld",
               (long long)numClasses, (long long)maxLabel, (long long)maxPrediction);

  helpers::confusionFunctor(block.launchContext(), labels, predictions, weights, output);

  return sd::Status::OK;
}

DECLARE_SHAPE_FN(confusion_matrix) {
  auto labels = INPUT_VARIABLE(0);
  auto predictions = INPUT_VARIABLE(1);
  auto dtype = block.numD() ? D_ARG(0) : sd::DataType::INT64;
  int numClasses = 0;

  if (block.getIArguments()->size() > 0) {
    numClasses = INT_ARG(0);
  } else {
    auto* maxPredictionArr = predictions->reduceNumber(reduce::Max);
    int maxPrediction = maxPredictionArr->e<int>(0);
    delete maxPredictionArr;
    
    auto* maxLabelArr = labels->reduceNumber(reduce::Max);
    int maxLabel = maxLabelArr->e<int>(0);
    delete maxLabelArr;
    
    numClasses = (maxPrediction >= maxLabel) ? maxPrediction + 1 : maxLabel + 1;
  }

  std::array<sd::LongType, 2> shape = {{numClasses, numClasses}};
  auto newShape = ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c', 2, shape.data(),0);
  return SHAPELIST(newShape);
}

DECLARE_TYPES(confusion_matrix) {
  // DYNAMIC_OUTPUT_SIZE: without an iArg, numClasses is a Max reduction over the FULL labels/
  // predictions content (not a tiny control -- those tensors are the main payload), so the
  // output shape cannot be known without running the shape fn against current device data.
  // Unconditional: OpDescriptor traits are static per-op, and the no-iArg call is the one that
  // needs this; the iArg-supplied call is simply never cached, which costs nothing it needed.
  getOpDescriptor()->addTraits(OP_TRAIT_CONSTANT_GENERATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE | OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_DYNAMIC_OUTPUT_SIZE);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_INDICES})
      ->setAllowedInputTypes(1, {ALL_INDICES})
      ->setAllowedInputTypes(2, {ALL_INTS, ALL_FLOATS})
      ->setAllowedOutputTypes(0, {ALL_INTS, ALL_FLOATS});
  // Shape fn reads max(labels)/max(predictions) values from INPUT_VARIABLE(0,1) when no iArg
  // supplies numClasses directly.
  getOpDescriptor()->setShapeValueInputs({0, 1});
  // Weights are read by the kernel from device memory.
  getOpDescriptor()->setHostReadInputs({});
}

}  // namespace ops
}  // namespace sd

#endif
