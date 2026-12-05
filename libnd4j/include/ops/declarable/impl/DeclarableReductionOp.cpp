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
// Created by raver119 on 07.10.2017.
//
#include <array/DataTypeUtils.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/ShapeUtils.h>

#include <ops/declarable/DeclarableOp.h>
#include <ops/declarable/DeclarableReductionOp.h>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
DeclarableReductionOp::DeclarableReductionOp(int numInputs, int numOutputs, const char* opName, bool allowsInplace,
                                             int tArgs, int iArgs)
    : DeclarableOp(numInputs, numOutputs, opName, allowsInplace, tArgs, iArgs) {
  _descriptor->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING);
}

ShapeList* DeclarableReductionOp::calculateOutputShape(ShapeList* inputShape, Context& block) {
  std::vector<LongType> dims;
  if (inputShape->size() > 1) {
    // the second argument is axis
    auto axis = INPUT_VARIABLE(1);
    for (int e = 0; e < axis->lengthOf(); e++) dims.push_back(axis->e<int>(e));
  } else if (block.getIArguments()->size())
    for (size_t e = 0; e < block.getIArguments()->size(); e++) dims.push_back(INT_ARG(e));
  else if (block.getAxis()->size()) {
    dims = *block.getAxis();
  }

  if (dims.size() > 1) std::sort(dims.begin(), dims.end());

  // The output's type, as the op's own descriptor admits it: the call's -- its dtype dArg 0 when it passes one, else
  // input 0's -- on both branches, so an axes reduction honors the dArg a scalar one reads -- unless the descriptor
  // does not allow that type as an output, when it is the floating type pickFloatingType picks for it, as
  // reduce_norm1's shape function does. norm (ALL_FLOATS) reduces an integer or bool x into the default float type: an
  // x-typed integer output is one DeclarableOp's own output check rejects ("failed check for output [0]") and
  // reduceAlongDimension's float reductions cannot write.
  initializeDescriptor();
  const DataType requestedOutputType =
      block.numD() > 0 ? block.getDArguments()->at(0) : ArrayOptions::dataType(inputShape->at(0));
  const DataType outputType = _descriptor->checkOutputMatch(0, requestedOutputType)
                                  ? requestedOutputType
                                  : DataTypeUtils::pickFloatingType(requestedOutputType);

  // special case - output is scalar
  if (dims.size() == 0 || (dims.size() == 1 && dims.at(0) == DataTypeUtils::max<int>())) {
    auto newShape = ConstantShapeHelper::getInstance().scalarShapeInfo(outputType);
    return SHAPELIST(newShape);
  }

  auto newShape = ShapeUtils::evalReduceShapeInfo('c', &dims, inputShape->at(0), outputType, false, false,
                                                  block.getWorkspace());
  return SHAPELIST(newShape);
}
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
