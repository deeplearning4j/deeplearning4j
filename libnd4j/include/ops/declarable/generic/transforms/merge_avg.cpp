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
#if NOT_EXCLUDED(OP_mergeavg)

#include <ops/declarable/headers/transforms.h>
#include <ops/declarable/helpers/transforms.h>
#include <ops/declarable/helpers/value_input_stage.h>

namespace sd {
namespace ops {

OP_IMPL(mergeavg, -1, 1, false) {
  REQUIRE_OK(this->validateInputDimensionsMatch(block));

  auto output = OUTPUT_VARIABLE(0);
  if (output->isEmpty()) {
    return Status::OK;
  }

  int nonEmpty = 0;
  for (size_t i = 0; i < block.width(); i++)
    if (!INPUT_VARIABLE(i)->isEmpty()) nonEmpty++;

  std::vector<NDArray*> inArrs(nonEmpty);
  int numNonEmptyAdded = 0;
  if(nonEmpty > 0)
  for (size_t i = 0; i < block.width(); ++i) if(!INPUT_VARIABLE(i)->isEmpty())inArrs[numNonEmptyAdded++] = INPUT_VARIABLE(i);

  helpers::mergeAvg(block.launchContext(), inArrs, *output);

  return Status::OK;
}

// Every operand of the variadic mean (and of its gradient) is a VALUE input: the fold reads them all at the
// output's type.
static bool mergeAvgValueInputs(int index, const std::vector<bool>& bArgs) {
  (void)index;
  (void)bArgs;
  return true;
}

// mergeavg is a per-element N-ary fold (output[i] = mean over inputs of
// input_k[i], same position in every operand, shape-preserving) -- not an
// axis reduction. See merge_add.cpp's DECLARE_TYPES(mergeadd) comment.
// A mean is floating: any input type is admitted and DeclarableOp::execute converts every input to the floating
// output before the SD_FLOAT_TYPES helpers run (ADR-0131); an integer input 0 gives the default floating output.
DECLARE_TYPES(mergeavg) {
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_VARIADIC_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setValueInputFn(&mergeAvgValueInputs);
}

CUSTOM_OP_IMPL(mergeavg_bp, 2, 1, false, 0, 0) {
  auto inSize = block.width() - 1;

  REQUIRE_OK(this->validateInputDimensionsMatch(block));

  const auto gradient = INPUT_VARIABLE(inSize);

  // helpers::mergeAvgBp writes every output in the gradient's storage type (one T, bufferAsT<T> of every buffer, and
  // SD_FLOAT_TYPES). Output i has its own floating type (the shape function), so the gradient is staged into the
  // floating join of its type and every output's: outputs of that type are written directly, every other output
  // through a staged array and one converting store (ValueInputStage: its temporaries are retired behind their last
  // reader on the stream, never by a plain delete under an async kernel). The helper divides by N once for all of
  // them and fully writes every output. A call whose outputs all have the gradient's floating type stages nothing.
  DataType computeType = DataTypeUtils::pickFloatingType(gradient->dataType());
  for (size_t i = 0; i < inSize; ++i)
    computeType = DataTypeUtils::resultType(computeType, OUTPUT_VARIABLE(i)->dataType());
  helpers::ValueInputStage stage(computeType, block.launchContext());

  std::vector<NDArray*> outArrs(inSize);
  for (size_t i = 0; i < inSize; ++i) outArrs[i] = stage.output(OUTPUT_VARIABLE(i));
  helpers::mergeAvgBp(block.launchContext(), *stage.input(gradient), outArrs);
  stage.commit();
  return Status::OK;
}

// mergeavg_bp divides the incoming gradient by N and broadcasts it to every
// output unchanged (helpers::mergeAvgBp) -- a per-position scatter, not an
// axis reduction. A mean's gradient is floating: each output keeps a floating
// forward input's type, and an integer or bool forward input's gradient takes
// the incoming gradient's floating type (shape function below). No input is a
// VALUE input: the body reads only the gradient, and converting it to output
// 0's type (ADR-0131) would round it for a wider output 1; the body stages it
// into the floating join of every output's type instead.
DECLARE_TYPES(mergeavg_bp) {
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  // Per position over a variadic operand list, as the forward mergeavg: elementwise, never an axis reduction.
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_VARIADIC_ELEMENTWISE | OP_TRAIT_FULLY_WRITING |
                               OP_TRAIT_BACKWARD);
}
DECLARE_SHAPE_FN(mergeavg_bp) {
  const int numOfInArrs = block.width() - 1;
  const DataType gradientType = DataTypeUtils::pickFloatingType(ArrayOptions::dataType(inputShape->at(numOfInArrs)));

  auto shapeList = SHAPELIST();

  for (int e = 0; e < numOfInArrs; e++) {
    auto inShape = inputShape->at(e);
    const DataType inType = ArrayOptions::dataType(inShape);
    shapeList->push_back(ConstantShapeHelper::getInstance().bufferForShapeInfo(DataTypeUtils::isR(inType) ? inType
                                                                                                      : gradientType,
                                                                               shape::order(inShape),
                                                                               shape::rank(inShape),
                                                                               shape::shapeOf(inShape))->primary());
  }

  return shapeList;
}

}  // namespace ops
}  // namespace sd

#endif
