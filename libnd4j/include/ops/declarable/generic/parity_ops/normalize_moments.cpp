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
// Created by george@skymind.io on 26.01.2018.
//

#include <system/op_boilerplate.h>
#include <array/NDArrayFactory.h>
#if NOT_EXCLUDED(OP_normalize_moments)

#include <ops/declarable/headers/parity_ops.h>

namespace sd {
namespace ops {
// shift is optional (0 when absent, below): the T argument count is -2, never a required 1.
CUSTOM_OP_IMPL(normalize_moments, 3, 2, false, -2, 0) {
  auto counts = INPUT_VARIABLE(0);
  auto means = INPUT_VARIABLE(1);
  auto variances = INPUT_VARIABLE(2);

  auto resMeans = OUTPUT_VARIABLE(0);
  auto resVariances = OUTPUT_VARIABLE(1);

  NDArray *shift = NDArrayFactory::create<double>(0., block.launchContext());

  if (block.getTArguments()->size() > 0) {
    shift->assign(T_ARG(0));
  }

  // counts is TF's "count of data" operand: usually a true scalar, but
  // distributed-combiner callers may pass it pre-broadcast to means'/
  // variances' own shape (this op's own KernelSpec row and DECLARE_TYPES
  // both admit it at ANY/KDT_COMMON_TYPES, not a scalar-only mask).
  // applyScalarArr hard-requires a literal scalar operand and throws
  // "operand is not a scalar!" the moment a same-shape counts array is
  // used -- applyTrueBroadcast covers both the scalar and the same-shape
  // case through ordinary broadcast rules (transforms/standardize.cpp's
  // own stdev divide is the same idiom).
  means->applyTrueBroadcast(BroadcastOpsTuple::Divide(), counts, resMeans, false);

  NDArray *squareMeans = resMeans->dup('c', false);
  NDArray *tempVariances = resVariances->dup('c', false);

  squareMeans->applyTransform(transform::Square, squareMeans, nullptr);
  variances->applyTrueBroadcast(BroadcastOpsTuple::Divide(), counts, tempVariances, false);
  tempVariances->applyPairwiseTransform(pairwise::Subtract, squareMeans, resVariances);

  if (shift->e<double>(0) != 0) {
    resMeans->applyScalarArr(scalar::Add, shift, resMeans);
  }

  delete squareMeans;
  delete tempVariances;
  delete shift;
  return Status::OK;
}

DECLARE_SHAPE_FN(normalize_moments) {
  auto in = inputShape->at(1);

  LongType* meanShape = nullptr;
  LongType* varianceShape = nullptr;

  COPY_SHAPE_EX(in, meanShape, block.getWorkspace());
  COPY_SHAPE_EX(in, varianceShape, block.getWorkspace());
  // The central output rule (DataTypeAdmission.h): the sums' own type when the descriptor's
  // output mask admits it, else the floating type the VALUE inputs are converted to.
  ArrayOptions::setDataType(meanShape,
                            sd::ops::pickOutputDataType(*this->getOpDescriptor(), 0, ArrayOptions::dataType(in)));
  ArrayOptions::setDataType(varianceShape,
                            sd::ops::pickOutputDataType(*this->getOpDescriptor(), 1, ArrayOptions::dataType(in)));

  auto meanResult = CONSTANT(meanShape);
  auto varianceResult = CONSTANT(varianceShape);
  delete[] meanShape;
  delete[] varianceShape;

  auto shapeList = SHAPELIST();
  shapeList->push_back(meanResult);
  shapeList->push_back(varianceResult);

  return shapeList;
}

DECLARE_TYPES(normalize_moments) {
  // Elementwise over (counts, means, variances); the two outputs share means' shape.
  getOpDescriptor()->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_TERNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  // counts, mean sums and variance sums are all values of the quotients: each is converted to
  // the floating output type before the broadcast divides read it (ADR-0131).
  getOpDescriptor()->setValueInputs({0, 1, 2});
}
}  // namespace ops

}  // namespace sd

#endif
