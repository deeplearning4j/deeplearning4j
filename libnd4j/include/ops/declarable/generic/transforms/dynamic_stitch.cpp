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
//  @author GS <sgazeos@gmail.com>
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_dynamic_stitch)

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/dynamic.h>
#include <ops/declarable/helpers/string_dynamic.h>

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(dynamic_stitch, 2, 1, false, 0, 0) {
  int numOfData = block.width();
  //        int k = 0;
  // checking input data size
  REQUIRE_TRUE(numOfData % 2 == 0, 0,
               "dynamic_stitch: The input params should contains"
               " both indeces and data lists with same length.");
  // split input data list on two equal parts
  numOfData /= 2;

  // form input lists to use with helpers - both indices and float data inputs
  auto output = OUTPUT_VARIABLE(0);
  std::vector<NDArray*> inputs(numOfData);
  std::vector<NDArray*> indices(numOfData);

  for (int e = 0; e < numOfData; e++) {
    auto data = INPUT_VARIABLE(numOfData + e);
    auto index = INPUT_VARIABLE(e);

    // the data has the shape of its indices followed by the dimensions of a row of the output
    REQUIRE_TRUE(data->rankOf() >= index->rankOf(), 0,
                 "dynamic_stitch: data tensor rank should be non-lesser than indices\' tensor, but %i < %i given for "
                 "input %i",
                 data->rankOf(), index->rankOf(), e);
    for (int dim = 0; dim < index->rankOf(); dim++) {
      REQUIRE_TRUE(data->sizeAt(dim) == index->sizeAt(dim), 0,
                   "dynamic_stitch: dimensions should be equals for data and indices tensors, but at axis[%i] %i != %i "
                   "given for input %i",
                   dim, (int)data->sizeAt(dim), (int)index->sizeAt(dim), e);
    }

    inputs[e] = data;
    indices[e] = index;
  }
  // Strings and numbers do not convert into each other (as cast): every data input and the output are strings, or
  // none is. Data inputs in other string dtypes than the output's are transcoded into it.
  bool anyString = output->isS();
  for (auto data : inputs) anyString = anyString || data->isS();
  if (anyString) {
    REQUIRE_TRUE(output->isS(), 0, "dynamic_stitch: string data needs a string output, but the output is %s",
                 DataTypeUtils::asString(output->dataType()).c_str());
    for (int e = 0; e < numOfData; e++) {
      REQUIRE_TRUE(inputs[e]->isS(), 0, "dynamic_stitch: a string output needs string data, but data input %i is %s",
                   e, DataTypeUtils::asString(inputs[e]->dataType()).c_str());
    }
    helpers::stitchStrings(inputs, indices, *output);
    return sd::Status::OK;
  }
  // run helper
  return helpers::dynamicStitchFunctor(block.launchContext(), inputs, indices, output);
}

DECLARE_TYPES(dynamic_stitch) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  // A stitch moves elements: every numeric storage type, FP8 and BOOL included (helpers/dynamic: FP8 bit-exact over
  // UINT8 views; a data input of another dtype than the output is converted into it), and UTF8/UTF16/UTF32 strings
  // whole (helpers/string_dynamic: string data into a string output, transcoded between string dtypes).
  getOpDescriptor()->setAllowedInputTypes(sd::DataType::ANY)->setAllowedOutputTypes(
      {ALL_INTS, ALL_FLOATS, sd::DataType::BOOL, sd::DataType::FLOAT8, sd::DataType::FLOAT8_E5M2, sd::DataType::UTF8,
       sd::DataType::UTF16, sd::DataType::UTF32});
  // DYNAMIC_OUTPUT_SIZE: output dim0 is reduceNumber(Max) + 1 over every index input -- a full
  // scan of the main index payloads (not a tiny control) -- so the output size is genuine
  // runtime-data sizing, never shape-cacheable, never CUDA-graph capturable.
  // Inputs 0..numPartitions-1 hold the partition indices whose max determines output dim 0;
  // index p is an index input iff numInputs >= 2 * (p + 1).
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_DYNAMIC_OUTPUT_SIZE);
  getOpDescriptor()->setShapeValueInputs({0});
  for (int p = 1; p < 16; ++p) {
    getOpDescriptor()->addShapeValueInputs({p}, 2 * (p + 1));
  }
}

DECLARE_SHAPE_FN(dynamic_stitch) {
  sd::LongType maxValue = 0;
  auto numOfData = block.width();
  numOfData /= 2;  // only index part it's needed to review
  auto restShape = inputShape->at(numOfData);
  auto firstShape = inputShape->at(0);
  // check up inputs to avoid non-int indices and calculate max value from indices to output shape length
  for (size_t i = 0; i < numOfData; i++) {
    auto input = INPUT_VARIABLE(i);
    REQUIRE_TRUE(input->isZ(), 0, "dynamic_stitch: Indices should be integer, but %d type given.",
                 (int)input->dataType());
    // a partition that got no slice has no indices to find a maximum of
    if (input->lengthOf() == 0) continue;
    auto maxV = input->reduceNumber(reduce::Max);
    if (maxV->e<sd::LongType>(0) > maxValue) maxValue = maxV->e<sd::LongType>(0);
    delete maxV;
  }
  // calculate output rank - difference between indices shape and data shape
  int outRank = shape::rank(restShape) - shape::rank(firstShape) + 1;  // at least 1D tensor
  std::vector<sd::LongType> outShape(outRank);
  // fill up output shape template: the first to max index, and rests - to vals from the first data input beyond the
  // dimensions of its indices
  outShape[0] = maxValue + 1;
  for (sd::LongType i = 1; i < outRank; ++i) outShape[i] = shape::sizeAt(restShape, shape::rank(firstShape) + i - 1);

  auto ret = SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(ArrayOptions::dataType(restShape),
                                                                             shape::order(firstShape),
                                                                             outShape)->primary());
  return ret;
}
}  // namespace ops
}  // namespace sd

#endif
