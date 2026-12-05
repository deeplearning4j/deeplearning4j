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
#if NOT_EXCLUDED(OP_mergemax)

#include <ops/declarable/headers/transforms.h>
#include <ops/declarable/helpers/transforms.h>
#include <ops/declarable/helpers/operand_gradient_type.h>
#include <ops/declarable/helpers/value_input_stage.h>

namespace sd {
namespace ops {

OP_IMPL(mergemax, -1, 1, false) {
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

  helpers::mergeMax(block.launchContext(), inArrs, *output);

  return Status::OK;
}
DECLARE_SYN(MergeMax, mergemax);

// mergemax is a per-element N-ary fold (output[i] = max over inputs of
// input_k[i], same position in every operand, shape-preserving) -- not an
// axis reduction. See merge_add.cpp's DECLARE_TYPES(mergeadd) comment for the
// full rationale (same KernelSpecPilots.cpp clip-row precedent for category
// independent of literal operand arity). The dtype set is mergeMax_'s SD_COMMON_TYPES
// instantiation on both backends, which the KernelSpec row's mask states too.
// Every input is a VALUE input, as mergeadd's: helpers::mergeMax reads every buffer as the output's type (one T,
// bufferAsT<T>), so an input of another type converts to it before the body instead of being reinterpreted (ADR-0131).
static bool mergeMaxValueInputs(int index, const std::vector<bool>& bArgs) {
  (void)index;
  (void)bArgs;
  return true;
}

DECLARE_TYPES(mergemax) {
  getOpDescriptor()
      ->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS, BOOL});
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_VARIADIC_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setValueInputFn(&mergeMaxValueInputs);
}

CUSTOM_OP_IMPL(mergemax_bp, 2, 1, false, 0, 0) {
  auto inSize = block.width();

  REQUIRE_OK(this->validateInputDimensionsMatch(block));

  const size_t numArgs = inSize - 1;
  std::vector<NDArray*> inArrs(inSize);
  std::vector<NDArray*> outArrs(numArgs);

  for (size_t i = 0; i < inSize; ++i) inArrs[i] = INPUT_VARIABLE(i);

  for (size_t i = 0; i < numArgs; ++i) {
    outArrs[i] = OUTPUT_NULLIFIED(i);
  }

  // helpers::mergeMaxBp reads every input and the gradient and writes every output in ONE storage type (output 0's,
  // bufferAsT<T> of every buffer). A call whose arrays all share it runs as it always has.
  const DataType storage = outArrs[0]->dataType();
  bool oneStorage = true;
  for (NDArray* array : inArrs) oneStorage = oneStorage && array->dataType() == storage;
  for (NDArray* array : outArrs) oneStorage = oneStorage && array->dataType() == storage;
  if (oneStorage) {
    helpers::mergeMaxBp(block.launchContext(), inArrs, outArrs);
    return Status::OK;
  }

  // Otherwise the routing and the values are separated, so neither is rounded.
  // Pass 1 finds the max position exactly. Comparing in one storage type is not exact: an integer and a float join to
  // the float unchanged, where INT32 2^24 and 2^24 + 1 tie, and an INT64 beside a float has no exact common type at all
  // (ADR-0203 section 3). helpers::mergeMaxIndex reads every forward input in its own type and compares through the
  // exact cross-type order (helpers/merge_exact_order.h) under the forward's NaN-first winner rule, so the gradient
  // goes to the input that truly holds the max. Indicator i holds 1 where input i is the max and 0 elsewhere, exactly
  // one 1 per element.
  // Pass 2 routes the gradient by the indicators (the max is the marked input) in the join of the gradient's and every
  // output's type, and each output of another type takes its value through one converting store.
  // Every temporary is retired behind its last reader on the stream: conversions and staged outputs through
  // ValueInputStage, the winners and the indicators through MmulHelper::deleteTemporary. A plain delete could recycle
  // storage under a mergeMaxIndex, scalar or mergeMaxBp kernel still running.
  std::vector<NDArray*> owned;
  std::vector<NDArray*> forwardInputs(inArrs.begin(), inArrs.begin() + numArgs);
  std::vector<LongType> positionShape(inArrs[0]->shapeOf(), inArrs[0]->shapeOf() + inArrs[0]->rankOf());
  NDArray* winners = new NDArray(inArrs[0]->ordering(), positionShape, INT64, block.launchContext());
  owned.push_back(winners);
  helpers::mergeMaxIndex(block.launchContext(), forwardInputs, *winners);
  std::vector<NDArray*> indicators(numArgs);
  for (size_t i = 0; i < numArgs; ++i) {
    indicators[i] = new NDArray(inArrs[0]->ordering(), positionShape, BOOL, block.launchContext());
    owned.push_back(indicators[i]);
    winners->applyScalar<LongType>(scalar::EqualTo, static_cast<LongType>(i), indicators[i]);
  }

  DataType computeType = inArrs[numArgs]->dataType();
  for (NDArray* out : outArrs) computeType = DataTypeUtils::resultType(computeType, out->dataType());
  helpers::ValueInputStage computeStage(computeType, block.launchContext());
  std::vector<NDArray*> passTwoIn(inSize);
  std::vector<NDArray*> passTwoOut(numArgs);
  for (size_t i = 0; i < numArgs; ++i) passTwoIn[i] = computeStage.input(indicators[i]);
  passTwoIn[numArgs] = computeStage.input(inArrs[numArgs]);
  // The outputs are nullified; a staged output starts zeroed the same way.
  for (size_t i = 0; i < numArgs; ++i) {
    passTwoOut[i] = computeStage.output(outArrs[i]);
    if (passTwoOut[i] != outArrs[i]) passTwoOut[i]->nullify();
  }
  helpers::mergeMaxBp(block.launchContext(), passTwoIn, passTwoOut);
  computeStage.commit();

  for (NDArray* array : owned) MmulHelper::deleteTemporary(array);
  return Status::OK;
}

// mergemax_bp routes the incoming gradient to whichever input held the max at
// each position (helpers::mergeMaxBp), zero elsewhere -- a per-position,
// data-dependent select/scatter, not an axis reduction.
DECLARE_TYPES(mergemax_bp) {
  getOpDescriptor()
      ->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS, BOOL});
  // Per position over a variadic operand list, as the forward mergemax: elementwise, never an axis reduction.
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_VARIADIC_ELEMENTWISE | OP_TRAIT_FULLY_WRITING |
                               OP_TRAIT_BACKWARD);
}
DECLARE_SHAPE_FN(mergemax_bp) {
  // Gradient i is dL/dz routed to input i, in input i's type widened where that type would truncate or wrap it
  // (operand_gradient_type.h).
  const int numOfInArrs = block.width() - 1;
  const DataType gradientType = ArrayOptions::dataType(inputShape->at(numOfInArrs));

  auto shapeList = SHAPELIST();

  for (int e = 0; e < numOfInArrs; e++) {
    auto inShape = inputShape->at(e);
    const DataType type = helpers::operandGradientType(ArrayOptions::dataType(inShape), gradientType);
    shapeList->push_back(ConstantShapeHelper::getInstance().bufferForShapeInfo(type,
                                                                               shape::order(inShape),
                                                                               shape::rank(inShape),
                                                                               shape::shapeOf(inShape))->primary());
  }

  return shapeList;
}

}  // namespace ops
}  // namespace sd

#endif
