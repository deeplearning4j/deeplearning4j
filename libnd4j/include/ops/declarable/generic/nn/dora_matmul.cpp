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
// DoRA (Weight-Decomposed Low-Rank Adaptation) fused matrix multiplication.
// Computes: output = input @ (m * (W + scaling * B @ A) / ||W + scaling * B @ A||)^T
//
// DoRA decomposes weight updates into magnitude and direction components.
//
// @author Adam Gibson
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_dora_matmul)

#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/headers/blas.h>
#include <ops/declarable/helpers/joined_floating_output_type.h>
#include <ops/declarable/helpers/matmul.h>
#include <ops/declarable/helpers/widened_gradient_operands.h>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(dora_matmul, 5, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);      // [batch, in_features]
  auto weight = INPUT_VARIABLE(1);     // [out_features, in_features]
  auto loraA = INPUT_VARIABLE(2);      // [r, in_features]
  auto loraB = INPUT_VARIABLE(3);      // [out_features, r]
  auto magnitude = INPUT_VARIABLE(4);  // [out_features] or [out_features, 1]
  auto output = OUTPUT_VARIABLE(0);    // [batch, out_features]

  if (input->isEmpty() || weight->isEmpty()) {
    return Status::OK;
  }

  double scaling = block.getTArguments()->size() > 0 ? T_ARG(0) : 1.0;
  double eps = block.getTArguments()->size() > 2 ? T_ARG(2) : 1e-8;

  REQUIRE_TRUE(input->rankOf() == 2, 0,
               "dora_matmul: Input should have rank 2, got %i", input->rankOf());

  auto outFeatures = weight->sizeAt(0);
  auto inFeatures = weight->sizeAt(1);

  // Step 1: Compute LoRA delta: scaling * B @ A
  auto loraDelta = weight->ulike();  // [out_features, in_features]
  {
    sd::ops::matmul mmulOp;
    auto status = mmulOp.execute({loraB, loraA}, {loraDelta});
    if (status != Status::OK) {
      MmulHelper::deleteTemporary(loraDelta);
      return status;
    }
  }
  loraDelta->applyScalar(scalar::Multiply, scaling, loraDelta);

  // Step 2: Compute effective weight: W + scaling * B @ A
  auto wEff = (*weight) + (*loraDelta);

  // Step 3: Compute column-wise L2 norm
  auto wEffSquared = (*wEff) * (*wEff);
  std::vector<sd::LongType> sumDims = {1};
  auto normSquared = wEffSquared->reduceAlongDimension(reduce::Sum, &sumDims, true);  // returns NDArray*
  normSquared->applyScalar(scalar::Add, eps, normSquared);
  auto norm = normSquared->transform(transform::Sqrt);  // returns NDArray*

  // Step 4: Normalize: direction = W_eff / ||W_eff||
  auto direction = (*wEff) / (*norm);

  // Step 5: Apply magnitude
  NDArray* magExpanded = nullptr;
  bool deleteMag = false;
  if (magnitude->rankOf() == 1) {
    std::vector<sd::LongType> magShape = {outFeatures, 1};
    magExpanded = magnitude->reshape('c', magShape);
    deleteMag = true;
  } else {
    magExpanded = magnitude;
  }

  // Final weight: m * direction
  auto finalWeight = (*direction) * (*magExpanded);

  // Step 6: Compute output: input @ finalWeight^T
  {
    sd::ops::matmul mmulOp;
    std::vector<double> tArgs;
    std::vector<sd::LongType> iArgs = {0, 1};  // transA=0, transB=1
    auto status = mmulOp.execute({input, finalWeight}, {output}, tArgs, iArgs);
    if (status != Status::OK) {
      MmulHelper::deleteTemporary(loraDelta);
      MmulHelper::deleteTemporary(wEff);
      MmulHelper::deleteTemporary(wEffSquared);
      MmulHelper::deleteTemporary(normSquared);
      MmulHelper::deleteTemporary(norm);
      MmulHelper::deleteTemporary(direction);
      MmulHelper::deleteTemporary(finalWeight);
      if (deleteMag) MmulHelper::deleteTemporary(magExpanded);
      return status;
    }
  }

  // Cleanup
  MmulHelper::deleteTemporary(loraDelta);
  MmulHelper::deleteTemporary(wEff);
  MmulHelper::deleteTemporary(wEffSquared);
  MmulHelper::deleteTemporary(normSquared);
  MmulHelper::deleteTemporary(norm);
  MmulHelper::deleteTemporary(direction);
  MmulHelper::deleteTemporary(finalWeight);
  if (deleteMag) MmulHelper::deleteTemporary(magExpanded);

  return Status::OK;
}

DECLARE_SHAPE_FN(dora_matmul) {
  auto inShapeInfo = inputShape->at(0);
  auto wShapeInfo = inputShape->at(1);

  sd::LongType batch = shape::sizeAt(inShapeInfo, static_cast<sd::LongType>(0));
  sd::LongType outFeatures = shape::sizeAt(wShapeInfo, static_cast<sd::LongType>(0));

  std::vector<sd::LongType> outShape = {batch, outFeatures};
  // The join of the floating input types, or the central output rule's floating type when no
  // input is floating (joined_floating_output_type.h). Every input is converted to it.
  const sd::DataType outputType = sd::ops::joinedFloatingOutputType(*this->getOpDescriptor(), *inputShape);
  auto outputShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(outputType, 'c', outShape);

  return SHAPELIST(outputShapeInfo);
}

DECLARE_TYPES(dora_matmul) {
  getOpDescriptor()->addTraits(OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  // Every input is a value of the product: each is converted to the floating output type before
  // the body runs (ADR-0131), so the body computes in that one type.
  getOpDescriptor()->setValueInputs({0, 1, 2, 3, 4});
}

CUSTOM_OP_IMPL(dora_matmul_bp, 6, 5, false, 0, 0) {
  // A call whose gradients all keep their operands' types computes on the operands as given; one that widens computes
  // with each non-floating operand converted to the joined floating type (widened_gradient_operands.h).
  const std::vector<NDArray*> given = {INPUT_VARIABLE(0), INPUT_VARIABLE(1), INPUT_VARIABLE(2),
                                       INPUT_VARIABLE(3), INPUT_VARIABLE(4), INPUT_VARIABLE(5)};
  helpers::WidenedGradientOperands operands(
      *this->getOpDescriptor(), given, helpers::rejectsAGradientOperandType(given, 5),
      block.launchContext());
  auto input = operands[0];      // [batch, in_features]
  auto weight = operands[1];     // [out_features, in_features]
  auto loraA = operands[2];      // [r, in_features]
  auto loraB = operands[3];      // [out_features, r]
  auto magnitude = operands[4];  // [out_features]
  auto dLdOut = operands[5];     // [batch, out_features]

  auto dLdInput = OUTPUT_VARIABLE(0);     // [batch, in_features]
  auto dLdWeight = OUTPUT_VARIABLE(1);    // [out_features, in_features]
  auto dLdLoraA = OUTPUT_VARIABLE(2);     // [r, in_features]
  auto dLdLoraB = OUTPUT_VARIABLE(3);     // [out_features, r]
  auto dLdMagnitude = OUTPUT_VARIABLE(4); // [out_features]

  if (input->isEmpty() || dLdOut->isEmpty()) {
    return Status::OK;
  }

  double scaling = block.getTArguments()->size() > 0 ? T_ARG(0) : 1.0;
  double eps = block.getTArguments()->size() > 2 ? T_ARG(2) : 1e-8;

  auto outFeatures = weight->sizeAt(0);
  auto inFeatures = weight->sizeAt(1);

  // Recompute forward pass intermediates
  auto loraDelta = weight->ulike();
  {
    sd::ops::matmul mmulOp;
    mmulOp.execute({loraB, loraA}, {loraDelta});
  }
  loraDelta->applyScalar(scalar::Multiply, scaling, loraDelta);

  auto wEff = (*weight) + (*loraDelta);
  auto wEffSquared = (*wEff) * (*wEff);
  std::vector<sd::LongType> sumDims = {1};
  auto normSquared = wEffSquared->reduceAlongDimension(reduce::Sum, &sumDims, true);  // returns NDArray*
  normSquared->applyScalar(scalar::Add, eps, normSquared);
  auto norm = normSquared->transform(transform::Sqrt);  // returns NDArray*
  auto direction = (*wEff) / (*norm);

  NDArray* magExpanded = nullptr;
  bool deleteMag = false;
  if (magnitude->rankOf() == 1) {
    std::vector<sd::LongType> magShape = {outFeatures, 1};
    magExpanded = magnitude->reshape('c', magShape);
    deleteMag = true;
  } else {
    magExpanded = magnitude;
  }

  auto finalWeight = (*direction) * (*magExpanded);

  // Gradient w.r.t. input
  {
    sd::ops::matmul mmulOp;
    mmulOp.execute({dLdOut, finalWeight}, {dLdInput});
  }

  // Gradient w.r.t. magnitude
  auto dLdOutT = dLdOut->transpose();
  auto dLdOutTimesInput = weight->ulike();
  {
    sd::ops::matmul mmulOp;
    mmulOp.execute({dLdOutT, input}, {dLdOutTimesInput});
  }

  auto gradMagTemp = (*dLdOutTimesInput) * (*direction);
  auto gradMag = gradMagTemp->reduceAlongDimension(reduce::Sum, &sumDims, false);  // returns NDArray*
  dLdMagnitude->assign(gradMag);

  // dL/d(wEff) through the row normalization: with G = dLdOut^T @ input and
  // finalWeight_i = m_i * wEff_i / n_i, n_i = sqrt(|wEff_i|^2 + eps),
  //   dL/d(wEff_i) = (m_i / n_i) * (G_i - direction_i * <direction_i, G_i>).
  // <direction_i, G_i> is the row sum gradMagTemp already holds.
  auto gradMagKeep = gradMagTemp->reduceAlongDimension(reduce::Sum, &sumDims, true);  // [out_features, 1]
  auto projection = (*direction) * (*gradMagKeep);
  auto tangent = (*dLdOutTimesInput) - (*projection);
  auto gradDirectionTemp = (*tangent) * (*magExpanded);
  auto gradDirection = (*gradDirectionTemp) / (*norm);

  // wEff = weight + scaling*(B@A), so dWeff/dWeight = I and dLdWeight is dL/d(wEff) itself.
  dLdWeight->assign(gradDirection);

  // dLdA = scaling * B^T @ gradDirection
  {
    auto loraBT = loraB->transpose();
    sd::ops::matmul mmulOp;
    mmulOp.execute({loraBT, gradDirection}, {dLdLoraA});
    MmulHelper::deleteTemporary(loraBT);
  }
  dLdLoraA->applyScalar(scalar::Multiply, scaling, dLdLoraA);

  // dLdB = scaling * gradDirection @ A^T
  {
    auto loraAT = loraA->transpose();
    sd::ops::matmul mmulOp;
    mmulOp.execute({gradDirection, loraAT}, {dLdLoraB});
    MmulHelper::deleteTemporary(loraAT);
  }
  dLdLoraB->applyScalar(scalar::Multiply, scaling, dLdLoraB);

  // Cleanup
  MmulHelper::deleteTemporary(loraDelta);
  MmulHelper::deleteTemporary(wEff);
  MmulHelper::deleteTemporary(wEffSquared);
  MmulHelper::deleteTemporary(normSquared);
  MmulHelper::deleteTemporary(norm);
  MmulHelper::deleteTemporary(direction);
  MmulHelper::deleteTemporary(finalWeight);
  MmulHelper::deleteTemporary(dLdOutT);
  MmulHelper::deleteTemporary(dLdOutTimesInput);
  MmulHelper::deleteTemporary(gradMagTemp);
  MmulHelper::deleteTemporary(gradMag);
  MmulHelper::deleteTemporary(gradMagKeep);
  MmulHelper::deleteTemporary(projection);
  MmulHelper::deleteTemporary(tangent);
  MmulHelper::deleteTemporary(gradDirectionTemp);
  MmulHelper::deleteTemporary(gradDirection);
  if (deleteMag) MmulHelper::deleteTemporary(magExpanded);

  return Status::OK;
}

DECLARE_SHAPE_FN(dora_matmul_bp) {
  // Gradient i is operand i's: its shape info and type as before whenever that type is floating, and the operands'
  // joined floating type for an integer or boolean operand (widened_gradient_operands.h).
  return helpers::widenedOperandGradientShapes(*this->getOpDescriptor(), *inputShape, 5);
}

DECLARE_TYPES(dora_matmul_bp) {
  // Each gradient keeps its input's type (the shape function), so FP8 operands give FP8 gradients, which compute in
  // FLOAT32 and round once (ADR-0166).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
}

}  // namespace ops
}  // namespace sd

#endif
