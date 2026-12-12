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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 22.01.2018
//
#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_eye)

#include <ops/declarable/headers/transforms.h>
#include <ops/declarable/helpers/transforms.h>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(eye, -2, 1, false, -2, -2) {
  helpers::eye(block.launchContext(), *OUTPUT_VARIABLE(0));

  return Status::OK;
}

DECLARE_TYPES(eye) {
  // FP8 (ADR-0166): the identity is written into a FLOAT32 output and rounded once into an FP8 one (0 and 1 are exact
  // in both formats). FP8 is admitted by the legalization, never named here (OpDescriptor::validateFp8Legalization).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);

  getOpDescriptor()->setAllowedInputTypes(0, {ALL_INTS});
  getOpDescriptor()->setAllowedInputTypes(1, {INT32, INT64});
  // Every common type (TF eye / ONNX EyeLike accept integer and bool): the CPU helper dispatches
  // SD_COMMON_TYPES, as CUDA's NDArray::setIdentity does.
  getOpDescriptor()->setAllowedOutputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL});
  getOpDescriptor()->addTraits(OP_TRAIT_CONSTANT_GENERATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE | OP_TRAIT_DATA_DEPENDENT);
  // Shape fn loops over every wired input (block.width()), reading each one's values as
  // size/order params; declare the full SD_MAX_RANK span since arity is variable.
  getOpDescriptor()->setShapeValueInputs({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                                          17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31});
}

DECLARE_SHAPE_FN(eye) {
  std::vector<LongType> params;

  DataType dtype = !block.getDArguments()->empty()
                       ? block.getDArguments()->at(0)
                       : (block.getTArguments()->empty() ? FLOAT32 : DataTypeUtils::fromInt(T_ARG(0)));

  if (block.width() == 0) {
    params = *block.getIArguments();
  } else {
    for (size_t i = 0; i < block.width(); i++) {
      auto input = INPUT_VARIABLE(i);
      // Size/order params arrive as rank-1 vectors or as rank-0 scalars (e.g. an SDVariable
      // holding a single runtime size); both carry their values the same way.
      REQUIRE_TRUE(input->rankOf() <= 1, 0, "Inputs to eye should be scalars or 1D");

      for (int e = 0; e < input->lengthOf(); e++) params.emplace_back(input->e<LongType>(e));
    }
  }

  REQUIRE_TRUE(params.size() > 0, 0, "Size is not provided for eye op.");

  const bool ordered = (params[0] == -99 || params[0] == -102);  // -99 :'c', -102 : 'f'
  if (!ordered) params.insert(params.begin(), -99);

  REQUIRE_TRUE(params.size() > 1, 0, "Size is not provided for eye op.");

  std::vector<LongType> shapeVec;
  char order = static_cast<char>(-params[0]);

  const int size = params.size();

  switch (size) {
    case 2:
      shapeVec = {params[1], params[1]};
      break;

    case 3:
      shapeVec = {params[1], params[2]};
      break;

    default:
      int rank = size - 1;
      shapeVec.resize(rank);
      shapeVec[rank - 2] = params[1];
      shapeVec[rank - 1] = params[2];
      for (int i = 0; i < rank - 2; ++i) shapeVec[i] = params[i + 3];
      break;
  }

  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(dtype, order, shapeVec));
}

}  // namespace ops
}  // namespace sd

#endif
