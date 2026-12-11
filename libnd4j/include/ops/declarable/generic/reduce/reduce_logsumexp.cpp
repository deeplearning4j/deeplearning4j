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
// Created by george@skymind.io on 11/13/2018.
//

#include <array/DataTypeUtils.h>

#include <cmath>
#include <limits>
#include <numeric>
#include <ops/declarable/headers/boolean.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/axis.h>
namespace sd {
namespace ops {
#if NOT_EXCLUDED(OP_reduce_logsumexp)

CUSTOM_OP_IMPL(reduce_logsumexp, -1, 1, false, 0, -2) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  std::vector<sd::LongType> axes;
  if (block.width() > 1) {
    auto axisVector = INPUT_VARIABLE(1);
    helpers::adjustAxis(input->rankOf(), axisVector, axes);
    // TF semantics: empty axis input means no reduction (return input unchanged)
    if (axes.empty()) {
      output->assign(input);
      return sd::Status::OK;
    }
  } else if (block.getIArguments()->size() > 0) {
    axes = *block.getIArguments();
  }

  for (const auto& item : axes)
    REQUIRE_TRUE(
        item >= -input->shapeInfo()[0] && item < input->shapeInfo()[0], 0,
        "REDUCE_LOGSUMEXP: the input dimension to reduce along must be in range [-%i, %i), but got %i instead !",
        input->rankOf(), input->rankOf(), item);

  const bool keepDims = block.getTArguments()->size() > 0 ? (bool)T_ARG(0) : false;

  // An empty slice sums no exponentials: log(0) = -inf. The output is empty too when a kept axis
  // is empty.
  if (input->isEmpty()) {
    if (!output->isEmpty()) {
      double negInf = -std::numeric_limits<double>::infinity();
      output->assign(negInf);
    }
    return sd::Status::OK;
  }

  // An integer input reduces in the output's float type: the Max below is a same-type reduction.
  NDArray *castedInput = nullptr;
  if (!input->isR()) {
    castedInput = input->cast(output->dataType());
    input = castedInput;
  }

  // A full reduction (no axes) reduces over every axis on the same device path: the max shift and the
  // sum never come back to the host, so a captured graph replays with each execution's own values.
  if (axes.empty()) {
    axes.resize(input->rankOf());
    std::iota(axes.begin(), axes.end(), 0);
  }
  {
    // log(sum(exp(x))) = max(x) + log(sum(exp(x - max(x)))), along the axes.
    auto rawMaxPtr = input->reduceAlongDimension(reduce::Max, &axes, true);
    NDArray maxVals(rawMaxPtr->shapeInfo(), false, block.launchContext());
    maxVals.assign(rawMaxPtr);
    // TF semantics (see the full-reduction branch): replace a non-finite shift with 0, on device,
    // so (x - shift) avoids (+inf)-(+inf) / (-inf)-(-inf) NaNs. Because transform::Exp clamps to
    // [-88, 88], sd_exp(-inf) != 0 and sd_exp(+inf) != +inf; after the finite shift-and-add path
    // we restore rawMax wherever rawMax is non-finite (-inf -> -inf, +inf -> +inf, NaN -> NaN).
    if (maxVals.isR()) {
      NDArray nonFinite(maxVals.shapeInfo(), false, block.launchContext());
      maxVals.applyPairwiseTransform(sd::pairwise::Subtract, &maxVals, &nonFinite);
      maxVals.applyPairwiseTransform(sd::pairwise::Add, &nonFinite, &maxVals);
      maxVals.applyScalar(sd::scalar::ReplaceNans, 0.0, &maxVals);
    }

    NDArray internal(input->shapeInfo(), false, block.launchContext());
    input->applyTrueBroadcast(sd::BroadcastOpsTuple::Subtract(), &maxVals, &internal, false);
    internal.applyTransform(transform::Exp, &internal);
    internal.reduceAlongDimension(reduce::Sum, output, &axes, keepDims);
    // transform::Log uses p_log(0) = log(SD_EPSILON) rather than IEEE log(0) = -inf.
    // A zero sum occurs only when every element in the slice is -inf (any finite element
    // contributes exp(0) = 1 at the max shift), so restore -inf on device without host sync.
    auto zeroMaskShape = ConstantShapeHelper::getInstance().createShapeInfo(DataType::BOOL, output->shapeInfo());
    NDArray isZeroSum(zeroMaskShape, false, block.launchContext());
    output->applyScalar(scalar::EqualTo, 0.0, &isZeroSum);
    NDArray logVals(output->shapeInfo(), false, block.launchContext());
    output->applyTransform(transform::Log, &logVals);
    NDArray negInfArr(output->shapeInfo(), false, block.launchContext());
    double negInf = -std::numeric_limits<double>::infinity();
    negInfArr.assign(negInf);
    sd::ops::select selectOp;
    selectOp.execute({&isZeroSum, &negInfArr, &logVals}, {output}, {}, {}, {});

    // Add max back - need to handle keepDims for broadcasting, then restore non-finite rawMax on device.
    ExtraArguments notFinite({0.0, 0.0, 0.0, 15.0});
    if (keepDims) {
      output->applyPairwiseTransform(sd::pairwise::Add, &maxVals, output);
      if (rawMaxPtr->isR()) {
        output->applyPairwiseTransform(sd::pairwise::CompareAndSet, rawMaxPtr, output, &notFinite);
      }
    } else {
      // maxVals has keepDims=true shape, need to squeeze for broadcasting
      auto outputShapePtr = output->getShapeAsVector();
      auto maxValsSqueezedPtr = maxVals.reshape(maxVals.ordering(), *outputShapePtr);
      output->applyPairwiseTransform(sd::pairwise::Add, maxValsSqueezedPtr, output);
      delete maxValsSqueezedPtr;
      if (rawMaxPtr->isR()) {
        auto rawMaxSqueezedPtr = rawMaxPtr->reshape(rawMaxPtr->ordering(), *outputShapePtr);
        output->applyPairwiseTransform(sd::pairwise::CompareAndSet, rawMaxSqueezedPtr, output, &notFinite);
        delete rawMaxSqueezedPtr;
      }
      delete outputShapePtr;
    }
    delete rawMaxPtr;
  }
  delete castedInput;
  return sd::Status::OK;
}
DECLARE_TYPES(reduce_logsumexp) {
  getOpDescriptor()->setAllowedInputTypes({ALL_INTS, ALL_FLOATS})->setAllowedOutputTypes({ALL_FLOATS})->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  // Shape fn reads INPUT_VARIABLE(1) (axes) values via adjustAxis when wired (block.width() > 1);
  // natural numInputs gating excludes it for the width==1 (iArgs-only) invocation.
  getOpDescriptor()->setShapeValueInputs({1});
}
DECLARE_SHAPE_FN(reduce_logsumexp) {
  const bool keepDims = block.getTArguments()->size() > 0 ? (bool)T_ARG(0) : false;

  std::vector<sd::LongType> axes;  // = *block.getIArguments();
  if (block.width() > 1) {
    auto axisVector = INPUT_VARIABLE(1);
    helpers::adjustAxis(shape::rank(inputShape->at(0)), axisVector, axes);
    // TF semantics: empty axis input means no reduction (return input shape unchanged)
    if (axes.empty()) {
      return SHAPELIST(CONSTANT(inputShape->at(0)));
    }
  } else if (block.getIArguments()->size() > 0) {
    axes = *block.getIArguments();
  }

  auto outShapeInfo = ShapeUtils::evalReduceShapeInfo(
      shape::order(inputShape->at(0)), &axes, inputShape->at(0),
      DataTypeUtils::pickFloatingType(ArrayOptions::dataType(inputShape->at(0))),
      keepDims, false, block.getWorkspace());

  return SHAPELIST(outShapeInfo);
}
#endif
}  // namespace ops
}  // namespace sd
