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
#if NOT_EXCLUDED(OP_cumsum)

#include <ops/declarable/headers/transforms.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/helpers/prefix.h>
#include <ops/declarable/helpers/operand_gradient_type.h>

namespace sd {
namespace ops {

CONFIGURABLE_OP_IMPL(cumsum, 1, 1, true, 0, 2) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  const bool exclusive = INT_ARG(0) == 1;
  const bool reverse = INT_ARG(1) == 1;

  // The input and output types are independent (DECLARE_TYPES below): the scan converts each element into the
  // output's accumulator by native's conversion rule and accumulates there (helpers/prefix.h).
  if (input->isEmpty()) {
    // No-op
    return sd::Status::OK;
  }

  if (block.getIArguments()->size() == 2 && block.width() == 1) {
    // all at once case
    sd::ops::helpers::prefix(block.launchContext(), scalar::Add, input, output, exclusive, reverse);
  } else {
    std::vector<sd::LongType> dims(block.numI() - 2);

    if (block.width() == 1) {
      for (size_t e = 0; e < block.numI() - 2; e++) dims[e] = INT_ARG(e + 2);
    } else {
      auto ax = INPUT_VARIABLE(1);
      dims = ax->template asVectorT<sd::LongType>();
    }

    for (size_t e = 0; e < dims.size(); e++)
      if (dims[e] < 0) dims[e] += input->rankOf();

    sd::ops::helpers::prefix(block.launchContext(), scalar::Add, input, output, dims, exclusive, reverse);
  }

  return sd::Status::OK;
}
DECLARE_TYPES(cumsum) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS})
      ->setAllowedInputTypes(1, {ALL_FLOATS,ALL_INTS})
      // Every (input, output) pair of SD_COMMON_TYPES: the helpers convert each input element into the output's
      // accumulator (sd_cast: a float into an integer saturates, NaN -> 0) and scan there.
      ->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS})
      ->setSameMode(false);
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING |
                               OP_TRAIT_HOST_READBACK | OP_TRAIT_OPTIONAL_HOST_TENSOR);
}

CUSTOM_OP_IMPL(cumsum_bp, 2, -1, true, 0, 2) {
  auto input = INPUT_VARIABLE(0);
  auto axis = block.width() == 3 ? INPUT_VARIABLE(1) : nullptr;
  auto gradOut = block.width() == 3 ? INPUT_VARIABLE(2) : INPUT_VARIABLE(1);
  auto output = OUTPUT_VARIABLE(0);
  const bool exclusive = INT_ARG(0) == 1;
  const bool reverse = INT_ARG(1) == 1;

  std::vector<sd::LongType> dims;

  if (block.width() > 2) {
    dims = axis->template asVectorT<sd::LongType>();
    // The axis is a discrete argument: its gradient is zero.
    OUTPUT_VARIABLE(1)->nullify();
  } else if (int newSize = (block.numI() - 2)) {
    dims.resize(newSize);

    for (int e = 0; e < newSize; e++) dims[e] = INT_ARG(e + 2);
  }

  // Normalize negative axes and validate them before the backward scan below indexes `dims`.
  for (size_t e = 0; e < dims.size(); e++) {
    if (dims[e] < 0) dims[e] += input->rankOf();
    REQUIRE_TRUE(dims[e] >= 0 && dims[e] < input->rankOf(), 0, "CumSumBp: axis must be within the input rank");
  }

  // dL/dx_k sums g_i over every i the forward scan reaches from k: the same scan run in the
  // opposite direction with the same exclusivity.
  // prefix scans one storage (its input and output share a dtype, helpers/cpu/prefix.cpp), so the scan runs in the
  // join of the gradient's type and dL/dz's: dL/dz converts to it when narrower, and a gradient narrower than it (a
  // HALF x's under a FLOAT dL/dz, the mixed-precision contract) takes one store at the end. A same-type call scans
  // dL/dz straight into the output, as before. The temporaries are retired behind their last reader on the stream
  // (MmulHelper::deleteTemporary), so the call stays free of synchronization.
  const DataType computeType = DataTypeUtils::resultType(output->dataType(), gradOut->dataType());
  NDArray* gradCompute = gradOut->dataType() == computeType ? gradOut : gradOut->cast(computeType);
  NDArray* scanOut = output->dataType() == computeType ? output : gradCompute->dup();
  sd::ops::helpers::prefix(block.launchContext(), scalar::Add, gradCompute, scanOut, dims, exclusive, !reverse);
  if (scanOut != output) {
    output->assign(scanOut);
    MmulHelper::deleteTemporary(scanOut);
  }
  if (gradCompute != gradOut) MmulHelper::deleteTemporary(gradCompute);

  return sd::Status::OK;
}
DECLARE_TYPES(cumsum_bp) {
  getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS});
  getOpDescriptor()->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS});  // axes can be set as the second param
  // dL/dz is input 2 when the axes are an input: any type it may be at input 1. dL/dx takes operandGradientType of x
  // and dL/dz (operand_gradient_type.h), integer for an integer scan, which is exact as the forward cumsum's.
  getOpDescriptor()->setAllowedInputTypes(2, {ALL_FLOATS, ALL_INTS});
  getOpDescriptor()->setAllowedOutputTypes(0, {ALL_FLOATS, ALL_INTS});
  getOpDescriptor()->addShapeValueInputs({1}, 3);
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD |
                               OP_TRAIT_HOST_READBACK | OP_TRAIT_OPTIONAL_HOST_TENSOR |
                               OP_TRAIT_VALUE_DEPENDENT_SHAPE);
}

DECLARE_SHAPE_FN(cumsum_bp) {
  // dL/dx has x's shape and operandGradientType of x and dL/dz (operand_gradient_type.h): a floating x's own type,
  // otherwise the join with dL/dz, so a FLOAT dL/dz beside an integer x is not truncated. dL/dz is input 2 when the
  // axes are input 1, whose (zero) gradient keeps the axes' shape and type.
  auto inp = inputShape->at(0);
  const bool axisInput = inputShape->size() == 3;
  const DataType own = ArrayOptions::dataType(inp);
  const DataType gradientType =
      helpers::operandGradientType(own, ArrayOptions::dataType(inputShape->at(axisInput ? 2 : 1)));
  auto gradient = gradientType == own ? CONSTANT(inp) : ConstantShapeHelper::getInstance().createShapeInfo(gradientType, inp);
  if (!axisInput) return SHAPELIST(gradient);
  return SHAPELIST(gradient, CONSTANT(inputShape->at(1)));
}
}  // namespace ops
}  // namespace sd

#endif
