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
// @author sgazeos@gmail.com
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_lin_space)

#include <ops/declarable/headers/parity_ops.h>

namespace sd {
namespace ops {

// Output dtype and arithmetic contract:
//  - The output dtype is D_ARG(0) when present (any operand arity), else start's dtype with tensor operands,
//    else FLOAT32 (see the shape function).
//  - start, step and the element index are combined in DOUBLE and cast ONCE to the output dtype when stored
//    (NDArray::linspace; the single-element branch goes through assign(double), which casts the same way).
//    For an integer output that cast truncates toward zero -- numpy's linspace(..., dtype=int).astype semantics
//    before numpy 2.0 (2.0 floors instead; the two differ only for negative non-integral values). It never rounds
//    to nearest, and the graph-backend lowerings (ConstantGenerationContract.h LinspaceContract) mirror this
//    exactly; changing it is a cross-lane contract change.
CUSTOM_OP_IMPL(lin_space, 0, 1, false, 0, 0) {
  auto output = OUTPUT_VARIABLE(0);

  const int nInputs = block.width();
  bool bInputs = (3 == nInputs || 3 == block.numI() || (2 == block.numT() && block.numI() > 0));
  auto endSpecified = block.numB() > 0 ? B_ARG(0) : nInputs >= 2;
  REQUIRE_TRUE(bInputs, 0,
               "lin_space OP: Have to be supplied correct inputs, input size or T_ARG size have to be equal 3, but got "
               "inputs - %i, T_ARGS - %i!",
               nInputs, block.numT());

  auto start = (nInputs > 0) ? INPUT_VARIABLE(0)->e<double>(0) : static_cast<double>(T_ARG(0));
  auto stepOrEndNum = (nInputs > 1) ? INPUT_VARIABLE(1)->e<double>(0) : static_cast<double>(T_ARG(1));
  auto numOfElements = (nInputs > 2) ? INPUT_VARIABLE(2)->e<LongType>(0) : static_cast<LongType>(I_ARG(0));

  if (numOfElements == 1) {
    output->assign(start);
    return Status::OK;
  }

  //end specified convert to step
  if (endSpecified) {
    stepOrEndNum = (stepOrEndNum - start) / (numOfElements - 1.0);
  }

  output->linspace(start, stepOrEndNum);
  return Status::OK;
}

DECLARE_SHAPE_FN(lin_space) {
  const int nInputs = block.width();
  bool bInputs = (3 == nInputs || 3 == block.numI() || (2 == block.numT() && block.numI() > 0));
  REQUIRE_TRUE(bInputs, 0,
               "lin_space OP: Have to be supplied correct inputs, input size or T_ARG size have to be equal 3, but got "
               "inputs - %i, T_ARGS - %i!",
               nInputs, block.numT());

  // Output dtype: D_ARG(0) whenever it is present, whatever the operand arity -- the descriptor admits every
  // float and integer output, so a 3-tensor-input call must be able to ask for a dtype other than start's.
  // Without a D_ARG the long-standing defaults stay: start's dtype with tensor operands, FLOAT32 without.
  DataType dataType;
  if (block.numD() > 0) {
    dataType = static_cast<DataType>(D_ARG(0));
    REQUIRE_TRUE(DataTypeUtils::isR(dataType) || DataTypeUtils::isIntegerType(dataType), 0,
                 "lin_space OP: D_ARG(0) must be a floating-point or integer data type, but got %s!",
                 DataTypeUtils::asString(dataType).c_str());
  } else {
    dataType = (nInputs > 0) ? ArrayOptions::dataType(inputShape->at(0)) : FLOAT32;
  }

  // Same operand rule as the op body: the count is input 2 only when a third operand exists, else I_ARG(0).
  LongType steps = (nInputs > 2) ? INPUT_VARIABLE(2)->e<LongType>(0) : static_cast<LongType>(I_ARG(0));
  REQUIRE_TRUE(steps >= 0, 0, "lin_space OP: the number of elements must be non-negative, but got %lld!",
               static_cast<long long>(steps));

  return SHAPELIST(ConstantShapeHelper::getInstance().vectorShapeInfo(steps, dataType));
}

DECLARE_TYPES(lin_space) {
  // FP8 (ADR-0166): start + i * step is computed in DOUBLE (NDArray::linspace) into a FLOAT32 output and rounded once
  // into an FP8 one. FP8 is admitted by the legalization, never named here (OpDescriptor::validateFp8Legalization).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);

  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS})
      ->setAllowedInputTypes(2, {ALL_INTS})
      ->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS});
  getOpDescriptor()->addTraits(OP_TRAIT_CONSTANT_GENERATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE | OP_TRAIT_DATA_DEPENDENT);
  // Shape fn reads the steps count from INPUT_VARIABLE(2) only when a third operand exists; otherwise I_ARG(0).
  getOpDescriptor()->setShapeValueInputs({2});
  // start and stop are read on the host and handed to the fill kernel as scalars.
  getOpDescriptor()->setHostReadInputs({0, 1});
}
}  // namespace ops
}  // namespace sd

#endif
