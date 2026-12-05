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
// Created by raver119 on 01.11.2017.
// Modified by GS <sgazeos@gmail.com> 4/5/2018.

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_argmin)

#include <helpers/ConstantTadHelper.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/axis.h>
#include <ops/declarable/helpers/reductions.h>

namespace sd {
namespace ops {

DECLARE_TYPES(argmin) {
  // BOOL input too, as argmax: helpers/cpu/indexReductions.cpp dispatches argMin_ over SD_COMMON_TYPES and the CUDA
  // helper runs indexreduce::IndexMin; the row declares reduceIndexBoolSignature.
  // Any output type, as argmax: helpers/{cpu,cuda}/indexReductions argIndexInto folds the position as INT64 and stores
  // it into whatever type the call's output holds (static_cast<Z>(position); BOOL is position != 0).
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ANY})->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  // Shape fn reads INPUT_VARIABLE(1) (axes) values when iArgs are empty and width() > 1;
  // natural numInputs gating excludes it for the width==1 invocation.
  getOpDescriptor()->setShapeValueInputs({1});
}

CUSTOM_OP_IMPL(argmin, 1, 1, false, 0, -2) {
  auto input = INPUT_VARIABLE(0);
  auto axis = *block.getIArguments();

  auto output = OUTPUT_VARIABLE(0);

  if (output->isEmpty()) return Status::OK;

  // axis might be dynamic (i.e. tf mode)
  if (block.width() > 1 && axis.size() == 0) {
    auto axisVector = INPUT_VARIABLE(1);
    helpers::adjustAxis(input->rankOf(), axisVector, axis);
    helpers::argMin(*input, *output, axis);
  } else {
    helpers::adjustAxis(input->rankOf(), axis);
    helpers::argMin(*input, *output, axis);
  }

  STORE_RESULT(output);

  return Status::OK;
}

DECLARE_SHAPE_FN(argmin) {
  auto firstInputShape = inputShape->at(0);
  if(shape::isScalar(firstInputShape)) {
    return SHAPELIST(ConstantShapeHelper::getInstance().scalarShapeInfo(DataType::INT64));
  }

  std::vector<LongType> dims;

  // Precedence must match the exec (CUSTOM_OP_IMPL) path above: iArgs win whenever
  // they are non-empty; the second tensor input is only a fallback for genuinely
  // dynamic axis (TF import leaves iArgs empty and passes axis as input(1)).
  auto iargs = *block.getIArguments();
  if (block.width() > 1 && iargs.size() == 0) {
    auto y = INPUT_VARIABLE(1);
    dims = y->template asVectorT<LongType>();
  } else {
    dims = iargs;
  }



  auto keepDims = block.numB() ? B_ARG(0) : false;
  auto dtype = block.numD() ? D_ARG(0) : INT64;

  // we're resolving negative axis here
  helpers::adjustAxis(shape::rank(inputShape->at(0)), dims);

  auto in = inputShape->at(0);



  for (auto d : dims) {
    // we have special case here
    if (d == DataTypeUtils::max<int>()) continue;

    REQUIRE_TRUE(d < shape::rank(in), 0, "ArgMin: axis can't be above rank")
    REQUIRE_TRUE(in[d + 1] != 0, 0, "ArgMin: you can't reduce along axis with 0 in shape");
  }

  // special case - output is scalar
  if (dims.empty() || (dims.size() == 1 && dims.at(0) == DataTypeUtils::max<int>())) {
    return SHAPELIST(ConstantShapeHelper::getInstance().scalarShapeInfo(dtype));
  }

  return SHAPELIST(
      ShapeUtils::evalReduceShapeInfo('c', &dims, inputShape->at(0), dtype, keepDims, false, block.getWorkspace()));
}

}  // namespace ops
}  // namespace sd

#endif
