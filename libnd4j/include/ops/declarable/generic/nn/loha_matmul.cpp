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
// LoHa (Low-Rank Hadamard Product) fused matrix multiplication operation.
// Computes: output = input @ weight^T + scaling * input @ ((B1 @ A1) ⊙ (B2 @ A2))^T
//
// @author Adam Gibson
//

#include <system/op_boilerplate.h>
#include <array/NDArrayFactory.h>
#if NOT_EXCLUDED(OP_loha_matmul)

#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/headers/blas.h>
#include <ops/declarable/helpers/joined_floating_output_type.h>
#include <ops/declarable/helpers/matmul.h>
#include <ops/declarable/helpers/widened_gradient_operands.h>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(loha_matmul, 6, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);   // [batch, in_features]
  auto weight = INPUT_VARIABLE(1);  // [out_features, in_features]
  auto lohaA1 = INPUT_VARIABLE(2);  // [dim, in_features]
  auto lohaB1 = INPUT_VARIABLE(3);  // [out_features, dim]
  auto lohaA2 = INPUT_VARIABLE(4);  // [dim, in_features]
  auto lohaB2 = INPUT_VARIABLE(5);  // [out_features, dim]
  auto output = OUTPUT_VARIABLE(0); // [batch, out_features]

  if (input->isEmpty() || weight->isEmpty()) {
    return Status::OK;
  }

  double scaling = block.getTArguments()->size() > 0 ? T_ARG(0) : 1.0;
  bool transposeWeight = block.getBArguments()->size() > 0 ? B_ARG(0) : true;

  REQUIRE_TRUE(input->rankOf() == 2, 0,
               "loha_matmul: Input should have rank 2, got %i", input->rankOf());

  // Step 1: Compute base output: input @ weight^T
  auto baseOutput = output->ulike();  // returns NDArray*
  {
    sd::ops::matmul mmulOp;
    std::vector<double> tArgs;
    std::vector<sd::LongType> iArgs = {0, transposeWeight ? 1 : 0};
    std::vector<bool> bArgs;
    std::vector<NDArray*> inputs = {input, weight};
    std::vector<NDArray*> outputs = {baseOutput};
    mmulOp.execute(inputs, outputs, tArgs, iArgs, bArgs);
  }

  // Step 2: Compute LoHa products. The delta is [out_features, in_features] in either weight
  // layout: weight is [out, in] when transposeWeight, [in, out] otherwise.
  auto outFeatures = transposeWeight ? weight->sizeAt(0) : weight->sizeAt(1);
  auto inFeatures = transposeWeight ? weight->sizeAt(1) : weight->sizeAt(0);

  std::vector<sd::LongType> prodShape = {outFeatures, inFeatures};
  auto prod1 = NDArrayFactory::create('c', prodShape, input->dataType(), input->getContext());
  auto prod2 = NDArrayFactory::create('c', prodShape, input->dataType(), input->getContext());

  {
    sd::ops::matmul mmulOp;
    std::vector<NDArray*> inputs = {lohaB1, lohaA1};
    std::vector<NDArray*> outputs = {prod1};
    mmulOp.execute(inputs, outputs);
  }
  {
    sd::ops::matmul mmulOp;
    std::vector<NDArray*> inputs = {lohaB2, lohaA2};
    std::vector<NDArray*> outputs = {prod2};
    mmulOp.execute(inputs, outputs);
  }

  // Step 3: Hadamard product: lohaDelta = prod1 * prod2
  auto lohaDelta = (*prod1) * (*prod2);

  // Step 4: Compute LoHa output: input @ lohaDelta^T
  auto lohaOutput = output->ulike();  // returns NDArray*
  {
    sd::ops::matmul mmulOp;
    std::vector<double> tArgs;
    std::vector<sd::LongType> iArgs = {0, 1};
    std::vector<bool> bArgs;
    std::vector<NDArray*> inputs = {input, lohaDelta};
    std::vector<NDArray*> outputs = {lohaOutput};
    mmulOp.execute(inputs, outputs, tArgs, iArgs, bArgs);
  }

  // Step 5: Combine: output = base_output + scaling * loha_output
  if (std::abs(scaling - 1.0) < 1e-9) {
    auto combined = (*baseOutput) + (*lohaOutput);
    output->assign(combined);
    MmulHelper::deleteTemporary(combined);
  } else {
    lohaOutput->applyScalar(scalar::Multiply, scaling, lohaOutput);
    auto combined = (*baseOutput) + (*lohaOutput);
    output->assign(combined);
    MmulHelper::deleteTemporary(combined);
  }

  // The matmuls and the assign above read these temporaries asynchronously on the op's stream: each is retired
  // behind that work by MmulHelper::deleteTemporary instead of a plain delete (a view only loses its object).
  MmulHelper::deleteTemporary(prod1);
  MmulHelper::deleteTemporary(prod2);
  MmulHelper::deleteTemporary(lohaDelta);
  MmulHelper::deleteTemporary(baseOutput);
  MmulHelper::deleteTemporary(lohaOutput);

  return Status::OK;
}

DECLARE_SHAPE_FN(loha_matmul) {
  auto inShapeInfo = inputShape->at(0);
  auto wShapeInfo = inputShape->at(1);

  bool transposeWeight = block.getBArguments()->size() > 0 ? B_ARG(0) : true;

  sd::LongType batch = shape::sizeAt(inShapeInfo, static_cast<sd::LongType>(0));
  sd::LongType outFeatures = transposeWeight ?
      shape::sizeAt(wShapeInfo, static_cast<sd::LongType>(0)) :
      shape::sizeAt(wShapeInfo, static_cast<sd::LongType>(1));

  std::vector<sd::LongType> outputShape = {batch, outFeatures};
  // The join of the floating input types, or the central output rule's floating type when no
  // input is floating (joined_floating_output_type.h). Every input is converted to it.
  const sd::DataType outputType = sd::ops::joinedFloatingOutputType(*this->getOpDescriptor(), *inputShape);
  auto outputShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(outputType, 'c', outputShape);

  return SHAPELIST(outputShapeInfo);
}

DECLARE_TYPES(loha_matmul) {
  getOpDescriptor()->addTraits(OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  // Every input is a value of the product: each is converted to the floating output type before
  // the body runs (ADR-0131), so the body computes in that one type.
  getOpDescriptor()->setValueInputs({0, 1, 2, 3, 4, 5});
}

CUSTOM_OP_IMPL(loha_matmul_bp, 7, 6, false, 0, 0) {
  // A call whose gradients all keep their operands' types computes on the operands as given; one that widens computes
  // with each non-floating operand converted to the joined floating type (widened_gradient_operands.h).
  const std::vector<NDArray*> given = {INPUT_VARIABLE(0), INPUT_VARIABLE(1), INPUT_VARIABLE(2), INPUT_VARIABLE(3),
                                       INPUT_VARIABLE(4), INPUT_VARIABLE(5), INPUT_VARIABLE(6)};
  helpers::WidenedGradientOperands operands(
      *this->getOpDescriptor(), given, helpers::rejectsAGradientOperandType(given, 6),
      block.launchContext());
  auto input = operands[0];   // [batch, in_features]
  auto weight = operands[1];  // [out_features, in_features]
  auto lohaA1 = operands[2];  // [dim, in_features]
  auto lohaB1 = operands[3];  // [out_features, dim]
  auto lohaA2 = operands[4];  // [dim, in_features]
  auto lohaB2 = operands[5];  // [out_features, dim]
  auto dLdOut = operands[6];  // [batch, out_features]

  auto dLdInput = OUTPUT_VARIABLE(0);
  auto dLdWeight = OUTPUT_VARIABLE(1);
  auto dLdLohaA1 = OUTPUT_VARIABLE(2);
  auto dLdLohaB1 = OUTPUT_VARIABLE(3);
  auto dLdLohaA2 = OUTPUT_VARIABLE(4);
  auto dLdLohaB2 = OUTPUT_VARIABLE(5);

  if (input->isEmpty() || dLdOut->isEmpty()) {
    return Status::OK;
  }

  double scaling = block.getTArguments()->size() > 0 ? T_ARG(0) : 1.0;
  bool transposeWeight = block.getBArguments()->size() > 0 ? B_ARG(0) : true;

  // Compute products ([out_features, in_features] in either weight layout, as in the forward)
  auto outFeatures = transposeWeight ? weight->sizeAt(0) : weight->sizeAt(1);
  auto inFeatures = transposeWeight ? weight->sizeAt(1) : weight->sizeAt(0);

  std::vector<sd::LongType> prodShape = {outFeatures, inFeatures};
  auto prod1 = NDArrayFactory::create('c', prodShape, input->dataType(), input->getContext());
  auto prod2 = NDArrayFactory::create('c', prodShape, input->dataType(), input->getContext());

  {
    sd::ops::matmul mmulOp;
    std::vector<NDArray*> inputs = {lohaB1, lohaA1};
    std::vector<NDArray*> outputs = {prod1};
    mmulOp.execute(inputs, outputs);
  }
  {
    sd::ops::matmul mmulOp;
    std::vector<NDArray*> inputs = {lohaB2, lohaA2};
    std::vector<NDArray*> outputs = {prod2};
    mmulOp.execute(inputs, outputs);
  }

  auto lohaDelta = (*prod1) * (*prod2);

  // Gradient w.r.t. input (BASE term): must mirror the forward's own transposeWeight
  // branch (forward: input @ weight^T when transposeWeight, input @ weight otherwise),
  // i.e. dLdOut @ weight when transposeWeight, dLdOut @ weight^T otherwise.
  {
    sd::ops::matmul mmulOp;
    std::vector<double> tArgs;
    std::vector<sd::LongType> iArgs = {0, transposeWeight ? 0 : 1};
    std::vector<bool> bArgs;
    std::vector<NDArray*> inputs = {dLdOut, weight};
    std::vector<NDArray*> outputs = {dLdInput};
    mmulOp.execute(inputs, outputs, tArgs, iArgs, bArgs);
  }
  auto dLdInputLoha = dLdInput->ulike();
  {
    sd::ops::matmul mmulOp;
    std::vector<NDArray*> inputs = {dLdOut, lohaDelta};
    std::vector<NDArray*> outputs = {dLdInputLoha};
    mmulOp.execute(inputs, outputs);
  }
  dLdInputLoha->applyScalar(scalar::Multiply, scaling, dLdInputLoha);
  *dLdInput += *dLdInputLoha;
  MmulHelper::deleteTemporary(dLdInputLoha);

  // Gradient w.r.t. LoHa components
  auto dLdOutTimesInput = NDArrayFactory::create('c', prodShape, input->dataType(), input->getContext());
  {
    auto dLdOutT = dLdOut->transpose();
    sd::ops::matmul mmulOp;
    std::vector<NDArray*> inputs = {dLdOutT, input};
    std::vector<NDArray*> outputs = {dLdOutTimesInput};
    mmulOp.execute(inputs, outputs);
    MmulHelper::deleteTemporary(dLdOutT);
  }

  // Gradient w.r.t. weight from base path: dLdOutTimesInput = dLdOutᵀ@input is already
  // [outFeatures, inFeatures], i.e. exactly dLdWeight's layout when transposeWeight; otherwise
  // weight is [inFeatures, outFeatures] so dLdWeight is its transpose. Unlike gradProd1/gradProd2
  // below, dLdOutTimesInput itself is never scaled (the base path is unscaled in the forward).
  if (transposeWeight) {
    dLdWeight->assign(dLdOutTimesInput);
  } else {
    auto dLdOutTimesInputT = dLdOutTimesInput->transpose();
    dLdWeight->assign(dLdOutTimesInputT);
    MmulHelper::deleteTemporary(dLdOutTimesInputT);
  }

  auto gradProd1 = (*dLdOutTimesInput) * (*prod2);
  gradProd1->applyScalar(scalar::Multiply, scaling, gradProd1);
  auto gradProd2 = (*dLdOutTimesInput) * (*prod1);
  gradProd2->applyScalar(scalar::Multiply, scaling, gradProd2);

  // dLdA1 = B1^T @ gradProd1
  {
    auto lohaB1T = lohaB1->transpose();
    sd::ops::matmul mmulOp;
    std::vector<NDArray*> inputs = {lohaB1T, gradProd1};
    std::vector<NDArray*> outputs = {dLdLohaA1};
    mmulOp.execute(inputs, outputs);
    MmulHelper::deleteTemporary(lohaB1T);
  }

  // dLdB1 = gradProd1 @ A1^T
  {
    auto lohaA1T = lohaA1->transpose();
    sd::ops::matmul mmulOp;
    std::vector<NDArray*> inputs = {gradProd1, lohaA1T};
    std::vector<NDArray*> outputs = {dLdLohaB1};
    mmulOp.execute(inputs, outputs);
    MmulHelper::deleteTemporary(lohaA1T);
  }

  // dLdA2 = B2^T @ gradProd2
  {
    auto lohaB2T = lohaB2->transpose();
    sd::ops::matmul mmulOp;
    std::vector<NDArray*> inputs = {lohaB2T, gradProd2};
    std::vector<NDArray*> outputs = {dLdLohaA2};
    mmulOp.execute(inputs, outputs);
    MmulHelper::deleteTemporary(lohaB2T);
  }

  // dLdB2 = gradProd2 @ A2^T
  {
    auto lohaA2T = lohaA2->transpose();
    sd::ops::matmul mmulOp;
    std::vector<NDArray*> inputs = {gradProd2, lohaA2T};
    std::vector<NDArray*> outputs = {dLdLohaB2};
    mmulOp.execute(inputs, outputs);
    MmulHelper::deleteTemporary(lohaA2T);
  }

  // Retired behind the asynchronous matmuls and assigns that read them (see the forward op)
  MmulHelper::deleteTemporary(prod1);
  MmulHelper::deleteTemporary(prod2);
  MmulHelper::deleteTemporary(lohaDelta);
  MmulHelper::deleteTemporary(dLdOutTimesInput);
  MmulHelper::deleteTemporary(gradProd1);
  MmulHelper::deleteTemporary(gradProd2);

  return Status::OK;
}

DECLARE_SHAPE_FN(loha_matmul_bp) {
  // Gradient i is operand i's: its shape info and type as before whenever that type is floating, and the operands'
  // joined floating type for an integer or boolean operand (widened_gradient_operands.h).
  return helpers::widenedOperandGradientShapes(*this->getOpDescriptor(), *inputShape, 6);
}

DECLARE_TYPES(loha_matmul_bp) {
  // Each gradient keeps its input's type (the shape function), so FP8 operands give FP8 gradients, which compute in
  // FLOAT32 and round once (ADR-0166).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
}

}  // namespace ops
}  // namespace sd

#endif
