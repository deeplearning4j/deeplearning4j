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
// Created by raver119 on 24.11.17.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_scatter_update)

#include <helpers/ConstantTadHelper.h>
#include <ops/declarable/headers/transforms.h>
#include <ops/declarable/helpers/transforms.h>

namespace sd {
namespace ops {
/**
 * scatter update operation
 *
 * IArgs map:
 * IArgs[0] - update operation: 0 - add; 1 - sub; 2 - mul; 3 - div; 4 - rsub; 5 - rdiv; 6 - assign
 * IArgs[1] - number of dimensions
 * IArgs[...] - dimensions
 * IArgs[...] - number of indices
 * IArgs[...] - indices
 *
 * The contract (CUDA helpers/cuda/scatter_update.cu is the reference; CPU and Vulkan match it):
 *  - the TAD dimensions are resolved per operand by ConstantTadHelper::tadForDimensions: no
 *    dimensions or the lone -1 / SD_MAX_INT sentinel = the whole array (one TAD); a negative
 *    dimension counts from the end of THAT operand's rank; repeats collapse; a rank-0 operand
 *    is one scalar TAD; TADs are numbered in C order over the remaining (outer) dimensions;
 *  - entry e applies updates TAD e to operand TAD indices[e], element k of one paired with
 *    element k of the other in C order over each TAD's own shape (shapes may differ when the
 *    lengths agree); one target's entries apply in ascending entry order;
 *  - a declared index count <= 0, an unknown op code or a TAD length mismatch leaves z = operand;
 *  - malformed IArgs, an empty operand, an index outside [0, operand TADs) or more indices than
 *    update TADs raise before anything is written, so a rejected call leaves z untouched.
 */
CONFIGURABLE_OP_IMPL(scatter_update, -2, 1, true, 0, -2) {
  //NOTE: DO NOT USE. USE scatter_upd instead.
  auto operand = INPUT_VARIABLE(0);
  auto updates = INPUT_VARIABLE(1);
  auto output = OUTPUT_VARIABLE(0);

  // No updates: z is the operand alone (the op runs on empty inputs, EMPTY_EXECUTE; an empty z
  // has nothing to write). An empty operand with non-empty updates still raises below.
  if (updates->isEmpty()) {
    if (!block.isInplace() && !output->isEmpty()) output->assign(operand);
    return Status::OK;
  }

  const std::vector<LongType>* intArgs = block.getIArguments();
  const LongType numArgs = static_cast<LongType>(intArgs->size());
  REQUIRE_TRUE(numArgs >= 2, 0,
               "SCATTER_UPDATE OP: IArgs need an op code and a TAD dimension count, but got %lld IArgs !",
               static_cast<long long>(numArgs));
  const LongType numOfDims = (*intArgs)[1];
  REQUIRE_TRUE(numOfDims >= 0 && numOfDims <= numArgs - 3, 0,
               "SCATTER_UPDATE OP: IArgs declare %lld TAD dimensions but do not hold them and the index count "
               "(%lld IArgs) !",
               static_cast<long long>(numOfDims), static_cast<long long>(numArgs));
  REQUIRE_TRUE(updates->dataType() == operand->dataType(), 0,
               "SCATTER_UPDATE OP: updates and operand must have one data type, but got %s and %s !",
               DataTypeUtils::asString(updates->dataType()).c_str(),
               DataTypeUtils::asString(operand->dataType()).c_str());
  REQUIRE_TRUE(!operand->isEmpty(), 0, "SCATTER_UPDATE OP: the operand is empty but the updates are not !");

  std::vector<LongType> tadDimensions(intArgs->begin() + 2, intArgs->begin() + 2 + numOfDims);
  // tadForDimensions raises for a dimension outside an operand's rank.
  auto packX = ConstantTadHelper::getInstance().tadForDimensions(operand->shapeInfo(), &tadDimensions);
  auto packY = ConstantTadHelper::getInstance().tadForDimensions(updates->shapeInfo(), &tadDimensions);

  const LongType numOfInd = (*intArgs)[2 + numOfDims];
  if (numOfInd > 0) {
    REQUIRE_TRUE(numOfInd <= numArgs - 3 - numOfDims, 0,
                 "SCATTER_UPDATE OP: scatterUpdate: IArgs hold fewer indices than declared (%lld) !",
                 static_cast<long long>(numOfInd));
    REQUIRE_TRUE(packY->numberOfTads() >= numOfInd, 0,
                 "SCATTER_UPDATE OP: scatterUpdate: updates have fewer sub-arrays (%lld) than indices (%lld) !",
                 static_cast<long long>(packY->numberOfTads()), static_cast<long long>(numOfInd));
    const LongType xTads = packX->numberOfTads();
    for (LongType e = 0; e < numOfInd; e++) {
      const LongType index = (*intArgs)[3 + numOfDims + e];
      REQUIRE_TRUE(index >= 0 && index < xTads, 0,
                   "SCATTER_UPDATE OP: scatterUpdate: index %lld is outside the operand's sub-array range [0, %lld) !",
                   static_cast<long long>(index), static_cast<long long>(xTads));
    }
  }

  // Validated: seed z with the operand, then apply the updates to z. The operand itself is
  // never modified out of place.
  if (!block.isInplace()) output->assign(operand);
  if (numOfInd > 0) helpers::scatterUpdate(block.launchContext(), *output, *updates, intArgs);

  return Status::OK;
}
DECLARE_SYN(scatterupdate, scatter_update);

DECLARE_TYPES(scatter_update) { getOpDescriptor()->setAllowedInputTypes(ANY)->setSameMode(true);  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT); }
}  // namespace ops
}  // namespace sd

#endif
