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

#include <ops/declarable/headers/nn.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/joined_floating_output_type.h>
#if NOT_EXCLUDED(OP_relu_layer)
namespace sd {
namespace ops {
CUSTOM_OP_IMPL(relu_layer, 3, 1, false, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  auto w = INPUT_VARIABLE(1);
  auto b = INPUT_VARIABLE(2);

  REQUIRE_TRUE(x->isMatrix(), 0, "relu_layer: x argument should be a 2D tensor, but got rank %i instead!", x->rankOf());
  REQUIRE_TRUE(w->isMatrix(), 0, "relu_layer: weights argument should be a 2D tensor, but got rank %i instead!",
               w->rankOf());
  REQUIRE_TRUE(b->isVector(), 0, "relu_layer: biases argument should be a 1D tensor, but got rank %i instead!",
               b->rankOf());
  REQUIRE_TRUE(b->lengthOf() == w->sizeAt(1), 0,
               "relu_layer: biases array length should match to columns of weights matrix, however got length = %i and "
               "columns = %i!",
               b->lengthOf(), w->sizeAt(1));
  REQUIRE_TRUE(x->sizeAt(1) == w->sizeAt(0), 0,
               "relu_layer: number of x columns should match to row number of weights matrix, but got x_columns = %i "
               "and weights_rows = %i!",
               x->sizeAt(1), w->sizeAt(0));

  auto output = OUTPUT_VARIABLE(0);

  sd::ops::xw_plus_b op;
  auto status = op.execute({x, w, b}, {output});
  REQUIRE_TRUE(sd::Status::OK == status, 0, "relu_layer: xw_plus_b op failed on input data.");

  auto scalar = block.numT() > 0 ? block.getTArguments()->at(0) : 0.0;

  output->applyScalar(sd::scalar::RELU, scalar, output);

  return sd::Status::OK;
}

DECLARE_SHAPE_FN(relu_layer) {
  auto inShape = inputShape->at(0);
  auto weightsShape = inputShape->at(1);
  const DataType outType = joinedFloatingOutputType(*this->getOpDescriptor(), *inputShape);
  auto outputShape = ShapeUtils::matrixProductShape(inShape, weightsShape, false, false,
                                                    outType, block.getWorkspace());

  return SHAPELIST(outputShape);
}

DECLARE_TYPES(relu_layer) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the GEMM and the activation select no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  // Not OP_TRAIT_UNARY_ELEMENTWISE: relu(x * w + b) takes three required inputs and its output [m, k] has the matrix
  // product's shape, not x's [m, n] (DECLARE_SHAPE_FN above). Read as a same-position map it would be fused into an
  // elementwise run and aliased in place onto x -- a GEMM writing into its own operand. ACTIVATION stays: it is what
  // makes input 0 this op's VALUE input (OpDescriptor::isValueInput). MATMUL: its first stage is the xw_plus_b
  // contraction.
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION | OP_TRAIT_MATMUL);
  getOpDescriptor()->setValueInputs({0, 1, 2});
  getOpDescriptor()
      ->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})
      //                  ->setAllowedInputTypes(1, {ALL_FLOATS})
      ->setAllowedOutputTypes({ALL_FLOATS});
}
}  // namespace ops
}  // namespace sd
#endif
