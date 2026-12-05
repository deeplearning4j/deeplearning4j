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
#if NOT_EXCLUDED(OP_mergeadd)

#include <ops/declarable/headers/transforms.h>
#include <ops/declarable/helpers/operand_gradient_type.h>
#include <ops/declarable/helpers/transforms.h>

namespace sd {
namespace ops {

OP_IMPL(mergeadd, -1, 1, false) {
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
  for (size_t i = 0; i < block.width(); ++i) {
     if(!INPUT_VARIABLE(i)->isEmpty())inArrs[numNonEmptyAdded++] = INPUT_VARIABLE(i);
  }

  helpers::mergeAdd(block.launchContext(), inArrs, *output);

  return Status::OK;
}

DECLARE_SYN(mergesum, mergeadd);
DECLARE_SYN(add_n, mergeadd);
DECLARE_SYN(addn, mergeadd);
DECLARE_SYN(accumulaten, mergeadd);
DECLARE_SYN(accumulate_n, mergeadd);

// mergeadd is a per-element N-ary fold (output[i] = sum over inputs of
// input_k[i], same position in every operand, shape-preserving) -- not an
// axis reduction. OP_TRAIT_BINARY_ELEMENTWISE states the truthful per-element
// MAP category (precedent: a KernelCategory-per-element row does not require
// literal 2-operand arity, see KernelSpecPilots.cpp's clip row). OP_TRAIT_
// VARIADIC_ELEMENTWISE records that the body folds a variadic (N>=2) list of
// same-position inputs via KernelSpec::variadicFold(), not a fixed arity.
// Both native helpers (helpers/cpu/merge.cpp mergeAdd_, helpers/cuda/merge.cu
// mergeAdd_/its BUILD_SINGLE_TEMPLATE) select over SD_COMMON_TYPES: a BOOL sum
// is the logical OR (bool +=, numpy's add over bool). Every input is a VALUE
// input: the fold reads them all at the output's type, so an input of another
// type converts before the body instead of being reinterpreted (ADR-0131).
static bool mergeAddValueInputs(int index, const std::vector<bool>& bArgs) {
  (void)index;
  (void)bArgs;
  return true;
}

DECLARE_TYPES(mergeadd) {
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS, BOOL});
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_VARIADIC_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setValueInputFn(&mergeAddValueInputs);
}

CUSTOM_OP_IMPL(mergeadd_bp, 2, 1, false, 0, 0) {
  auto inSize = block.width() - 1;

  REQUIRE_OK(this->validateInputDimensionsMatch(block));

  const auto gradient = INPUT_VARIABLE(inSize);

  // helpers::mergeAddBp writes every output in the gradient's storage type (one T, bufferAsT<T> of every buffer).
  // Output i has its own type (the shape function), so only the outputs of the gradient's type go to the fused
  // helper; every other output takes the gradient through one converting assign instead of having T-typed values
  // written into its buffer.
  std::vector<NDArray*> outArrs;
  outArrs.reserve(inSize);
  for (size_t i = 0; i < inSize; ++i) {
    NDArray* out = OUTPUT_VARIABLE(i);
    if (out->dataType() == gradient->dataType())
      outArrs.push_back(out);
    else
      out->assign(gradient);
  }
  if (!outArrs.empty()) helpers::mergeAddBp(block.launchContext(), *gradient, outArrs);

  return Status::OK;
}

// mergeadd_bp broadcasts the single incoming gradient to every one of its N
// outputs unchanged (helpers::mergeAddBp) -- a per-position scatter, not an
// axis reduction (shape-preserving per output, nothing is collapsed).
// mergeadd's own domain (DECLARE_TYPES(mergeadd) above), BOOL included:
// helpers::mergeAddBp (CPU and CUDA) selects over SD_COMMON_TYPES.
DECLARE_TYPES(mergeadd_bp) { getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS, BOOL});  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD); }
DECLARE_SHAPE_FN(mergeadd_bp) {
  // Gradient i is dL/dz in input i's type, widened where that type would truncate or wrap it (an integer input under a
  // FLOAT dL/dz): operand_gradient_type.h.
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
