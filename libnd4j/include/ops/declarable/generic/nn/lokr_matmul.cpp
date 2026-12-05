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
// LoKr (Low-Rank Kronecker Product) fused matrix multiplication operation.
// Computes: output = input @ weight^T + scaling * input @ (C ⊗ (B @ A))^T
//
// @author Adam Gibson
//

#include <system/op_boilerplate.h>
#include <array/NDArrayFactory.h>
#if NOT_EXCLUDED(OP_lokr_matmul)

#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/headers/blas.h>
#include <ops/declarable/helpers/joined_floating_output_type.h>
#include <ops/declarable/helpers/matmul.h>
#include <ops/declarable/helpers/value_input_stage.h>
#include <ops/declarable/helpers/widened_gradient_operands.h>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(lokr_matmul, 5, 1, false, 0, 2) {
  auto input = INPUT_VARIABLE(0);   // [batch, in_features]
  auto weight = INPUT_VARIABLE(1);  // [out_features, in_features]
  auto lokrC = INPUT_VARIABLE(2);   // [f1, f2]
  auto lokrA = INPUT_VARIABLE(3);   // [dim, d2]
  auto lokrB = INPUT_VARIABLE(4);   // [d1, dim]
  auto output = OUTPUT_VARIABLE(0); // [batch, out_features]

  if (input->isEmpty() || weight->isEmpty()) {
    return Status::OK;
  }

  double scaling = block.getTArguments()->size() > 0 ? T_ARG(0) : 1.0;
  bool transposeWeight = block.getBArguments()->size() > 0 ? B_ARG(0) : true;

  int factor1 = INT_ARG(0);  // f1
  int factor2 = INT_ARG(1);  // f2

 REQUIRE_TRUE(input->rankOf() == 2, 0,
              "lokr_matmul: Input should have rank 2, got %i", input->rankOf());

  // The weight layout follows transposeWeight exactly as the shape function does: [out, in]
  // when the base output is input @ weight^T, [in, out] when it is input @ weight.
  auto outFeatures = transposeWeight ? weight->sizeAt(0) : weight->sizeAt(1);
  auto inFeatures = transposeWeight ? weight->sizeAt(1) : weight->sizeAt(0);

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

  // Step 2: Compute BA product: [d1, d2]
  auto d1 = lokrB->sizeAt(0);
  auto d2 = lokrA->sizeAt(1);
  std::vector<sd::LongType> baShape = {d1, d2};
  auto ba = NDArrayFactory::create('c', baShape, input->dataType(), input->getContext());
  {
    sd::ops::matmul mmulOp;
    std::vector<NDArray*> inputs = {lokrB, lokrA};
    std::vector<NDArray*> outputs = {ba};
    mmulOp.execute(inputs, outputs);
  }

  // Step 3: Compute Kronecker product C ⊗ BA
  std::vector<sd::LongType> baReshapeShape = {1, 1, d1, d2};
  auto baReshaped = ba->reshape('c', baReshapeShape);  // returns NDArray*

  std::vector<sd::LongType> cReshapeShape = {factor1, factor2, 1, 1};
  auto cReshaped = lokrC->reshape('c', cReshapeShape);  // returns NDArray*

  auto kronecker = (*baReshaped) * (*cReshaped);

  MmulHelper::deleteTemporary(baReshaped);
  MmulHelper::deleteTemporary(cReshaped);

  std::vector<sd::LongType> permuteDims = {0, 2, 1, 3};
  auto permuted = kronecker->permute(permuteDims, false, false);  // returns NDArray*

  std::vector<sd::LongType> lokrDeltaShape = {outFeatures, inFeatures};
  auto lokrDelta = permuted->reshape('c', lokrDeltaShape);  // returns NDArray*

  // Step 4: Compute LoKr output: input @ lokrDelta^T
  auto lokrOutput = output->ulike();  // returns NDArray*
  {
    sd::ops::matmul mmulOp;
    std::vector<double> tArgs;
    std::vector<sd::LongType> iArgs = {0, 1};
    std::vector<bool> bArgs;
    std::vector<NDArray*> inputs = {input, lokrDelta};
    std::vector<NDArray*> outputs = {lokrOutput};
    mmulOp.execute(inputs, outputs, tArgs, iArgs, bArgs);
  }

  // Step 5: Combine: output = base_output + scaling * lokr_output
  if (std::abs(scaling - 1.0) < 1e-9) {
    auto combined = (*baseOutput) + (*lokrOutput);
    output->assign(combined);
    MmulHelper::deleteTemporary(combined);
  } else {
    lokrOutput->applyScalar(scalar::Multiply, scaling, lokrOutput);
    auto combined = (*baseOutput) + (*lokrOutput);
    output->assign(combined);
    MmulHelper::deleteTemporary(combined);
  }

  // The matmuls and the assign above read these temporaries asynchronously on the op's stream: each is retired
  // behind that work by MmulHelper::deleteTemporary instead of a plain delete (a view only loses its object). A view
  // goes before the array whose storage it shares.
  MmulHelper::deleteTemporary(lokrDelta);
  MmulHelper::deleteTemporary(permuted);
  MmulHelper::deleteTemporary(kronecker);
  MmulHelper::deleteTemporary(ba);
  MmulHelper::deleteTemporary(baseOutput);
  MmulHelper::deleteTemporary(lokrOutput);

  return Status::OK;
}

DECLARE_SHAPE_FN(lokr_matmul) {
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

DECLARE_TYPES(lokr_matmul) {
  getOpDescriptor()->addTraits(OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  // Every input is a value of the product: each is converted to the floating output type before
  // the body runs (ADR-0131), so the body computes in that one type.
  getOpDescriptor()->setValueInputs({0, 1, 2, 3, 4});
}

CUSTOM_OP_IMPL(lokr_matmul_bp, 6, 5, false, 0, 2) {
  // A call whose gradients all keep their operands' types computes on the operands as given; one that widens computes
  // with each non-floating operand converted to the joined floating type (widened_gradient_operands.h).
  const std::vector<NDArray*> given = {INPUT_VARIABLE(0), INPUT_VARIABLE(1), INPUT_VARIABLE(2),
                                       INPUT_VARIABLE(3), INPUT_VARIABLE(4), INPUT_VARIABLE(5)};
  helpers::WidenedGradientOperands operands(
      *this->getOpDescriptor(), given, helpers::rejectsAGradientOperandType(given, 5),
      block.launchContext());
  // Every operand is floating here, but a mixed-precision call (a HALF input with FLOAT factors) still carries several
  // floating types, while the Kronecker multiply, the matmuls and += below need one storage. The body computes in the
  // operands' type-promotion join (value_input_stage.h), so no operand narrows, and each gradient of another type
  // rounds into its own type once, at commit. Every gradient below is fully written (matmul or assign).
  std::vector<DataType> operandTypes;
  for (size_t i = 0; i < given.size(); ++i) operandTypes.push_back(operands[i]->dataType());
  helpers::ValueInputStage stage(helpers::valueInputJoinType(operandTypes), block.launchContext());
  auto input = stage.input(operands[0]);   // [batch, in_features]
  auto weight = stage.input(operands[1]);  // [out_features, in_features]
  auto lokrC = stage.input(operands[2]);   // [f1, f2]
  auto lokrA = stage.input(operands[3]);   // [dim, d2]
  auto lokrB = stage.input(operands[4]);   // [d1, dim]
  auto dLdOut = stage.input(operands[5]);  // [batch, out_features]

  auto dLdInput = stage.output(OUTPUT_VARIABLE(0));
  auto dLdWeight = stage.output(OUTPUT_VARIABLE(1));
  auto dLdLokrC = stage.output(OUTPUT_VARIABLE(2));
  auto dLdLokrA = stage.output(OUTPUT_VARIABLE(3));
  auto dLdLokrB = stage.output(OUTPUT_VARIABLE(4));

  if (input->isEmpty() || dLdOut->isEmpty()) {
    return Status::OK;
  }

  double scaling = block.getTArguments()->size() > 0 ? T_ARG(0) : 1.0;
  bool transposeWeight = block.getBArguments()->size() > 0 ? B_ARG(0) : true;

  int factor1 = INT_ARG(0);
  int factor2 = INT_ARG(1);

  // Same layout rule as the forward op: outFeatures/inFeatures follow transposeWeight, so the
  // recomputed lokrDelta (and the gradient shapes derived from it) match the weight's layout.
  auto outFeatures = transposeWeight ? weight->sizeAt(0) : weight->sizeAt(1);
  auto inFeatures = transposeWeight ? weight->sizeAt(1) : weight->sizeAt(0);

  // Recompute lokrDelta
  auto d1 = lokrB->sizeAt(0);
  auto d2 = lokrA->sizeAt(1);
  std::vector<sd::LongType> baShape = {d1, d2};
  auto ba = NDArrayFactory::create('c', baShape, input->dataType(), input->getContext());
  {
    sd::ops::matmul mmulOp;
    std::vector<NDArray*> inputs = {lokrB, lokrA};
    std::vector<NDArray*> outputs = {ba};
    mmulOp.execute(inputs, outputs);
  }

  std::vector<sd::LongType> baReshapeShape = {1, 1, d1, d2};
  auto baReshaped = ba->reshape('c', baReshapeShape);  // returns NDArray*
  std::vector<sd::LongType> cReshapeShape = {factor1, factor2, 1, 1};
  auto cReshaped = lokrC->reshape('c', cReshapeShape);  // returns NDArray*
  auto kronecker = (*baReshaped) * (*cReshaped);
  MmulHelper::deleteTemporary(baReshaped);
  MmulHelper::deleteTemporary(cReshaped);
  std::vector<sd::LongType> permuteDims = {0, 2, 1, 3};
  auto permuted = kronecker->permute(permuteDims, false, false);  // returns NDArray*
  std::vector<sd::LongType> lokrDeltaShape = {outFeatures, inFeatures};
  auto lokrDelta = permuted->reshape('c', lokrDeltaShape);  // returns NDArray*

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
  auto dLdInputLokr = dLdInput->ulike();
  {
    sd::ops::matmul mmulOp;
    std::vector<NDArray*> inputs = {dLdOut, lokrDelta};
    std::vector<NDArray*> outputs = {dLdInputLokr};
    mmulOp.execute(inputs, outputs);
  }
  dLdInputLokr->applyScalar(scalar::Multiply, scaling, dLdInputLokr);
  *dLdInput += *dLdInputLokr;
  MmulHelper::deleteTemporary(dLdInputLokr);

  // ── Gradient w.r.t. weight from base path ───────────────────────────────────
  // Mirrors the BASE term above: dLdWeight = dOutᵀ@input (transposeWeight) or
  // inputᵀ@dOut (otherwise); dLdWeight always has the same shape as weight.
  if (transposeWeight) {
    sd::ops::matmul mmulOp;
    std::vector<double> tArgs;
    std::vector<sd::LongType> iArgs = {1, 0};  // transposeA on dLdOut
    std::vector<bool> bArgs;
    std::vector<NDArray*> inputs  = {dLdOut, input};
    std::vector<NDArray*> outputs = {dLdWeight};
    mmulOp.execute(inputs, outputs, tArgs, iArgs, bArgs);
  } else {
    sd::ops::matmul mmulOp;
    std::vector<double> tArgs;
    std::vector<sd::LongType> iArgs = {1, 0};  // transposeA on input
    std::vector<bool> bArgs;
    std::vector<NDArray*> inputs  = {input, dLdOut};
    std::vector<NDArray*> outputs = {dLdWeight};
    mmulOp.execute(inputs, outputs, tArgs, iArgs, bArgs);
  }

  // Gradients for the LoKr components (lokrC, lokrA, lokrB), via the Kronecker-product
  // chain: lokrDelta = reshape(permute(reshape(lokrB@lokrA, [1,1,d1,d2])
  // * reshape(lokrC, [f1,f2,1,1]), [0,2,1,3]), [outFeatures, inFeatures]).
  // dL/d(lokrDelta) = scaling * dLdOut^T @ input (lokrDelta plays the role of a plain
  // matmul "weight" in lokrOutput = input @ lokrDelta^T).
  auto dLdLokrDelta = lokrDelta->ulike();
  {
    sd::ops::matmul mmulOp;
    std::vector<double> tArgs;
    std::vector<sd::LongType> iArgs = {1, 0};
    std::vector<bool> bArgs;
    std::vector<NDArray*> inputs = {dLdOut, input};
    std::vector<NDArray*> outputs = {dLdLokrDelta};
    mmulOp.execute(inputs, outputs, tArgs, iArgs, bArgs);
  }
  dLdLokrDelta->applyScalar(scalar::Multiply, scaling, dLdLokrDelta);

  // Undo reshape -> permute (self-inverse, swaps axes 1 and 2) to recover dL/d(kronecker).
  std::vector<sd::LongType> permutedShape = {factor1, d1, factor2, d2};
  auto dLdPermuted = dLdLokrDelta->reshape('c', permutedShape);
  auto dLdKronecker = dLdPermuted->permute(permuteDims, false, false);

  // kronecker = baReshaped[1,1,d1,d2] * cReshaped[f1,f2,1,1] (broadcast multiply).
  auto baReshapedBp = ba->reshape('c', baReshapeShape);
  auto cReshapedBp = lokrC->reshape('c', cReshapeShape);

  // dL/d(ba) = sum over (f1,f2) of dL/d(kronecker) * lokrC.
  auto dLdKroneckerTimesC = (*dLdKronecker) * (*cReshapedBp);
  std::vector<sd::LongType> sumAxesBa = {0, 1};
  auto dLdBaReshaped = dLdKroneckerTimesC->reduceAlongDimension(reduce::Sum, &sumAxesBa, true);
  auto dLdBa = dLdBaReshaped->reshape('c', baShape);

  // dL/d(lokrC) = sum over (d1,d2) of dL/d(kronecker) * ba.
  auto dLdKroneckerTimesBa = (*dLdKronecker) * (*baReshapedBp);
  std::vector<sd::LongType> sumAxesC = {2, 3};
  auto dLdCReshaped = dLdKroneckerTimesBa->reduceAlongDimension(reduce::Sum, &sumAxesC, true);
  std::vector<sd::LongType> cShape = {factor1, factor2};
  auto dLdCFinal = dLdCReshaped->reshape('c', cShape);
  dLdLokrC->assign(dLdCFinal);

  // ba = lokrB @ lokrA  ->  dL/d(lokrB) = dL/d(ba) @ lokrA^T ; dL/d(lokrA) = lokrB^T @ dL/d(ba).
  {
    sd::ops::matmul mmulOp;
    std::vector<double> tArgs;
    std::vector<sd::LongType> iArgs = {0, 1};
    std::vector<bool> bArgs;
    std::vector<NDArray*> inputs = {dLdBa, lokrA};
    std::vector<NDArray*> outputs = {dLdLokrB};
    mmulOp.execute(inputs, outputs, tArgs, iArgs, bArgs);
  }
  {
    sd::ops::matmul mmulOp;
    std::vector<double> tArgs;
    std::vector<sd::LongType> iArgs = {1, 0};
    std::vector<bool> bArgs;
    std::vector<NDArray*> inputs = {lokrB, dLdBa};
    std::vector<NDArray*> outputs = {dLdLokrA};
    mmulOp.execute(inputs, outputs, tArgs, iArgs, bArgs);
  }

  // Retired behind the asynchronous matmuls, reductions and assigns that read them (see the forward op); each view
  // goes before the array whose storage it shares.
  MmulHelper::deleteTemporary(dLdKronecker);
  MmulHelper::deleteTemporary(dLdPermuted);
  MmulHelper::deleteTemporary(dLdLokrDelta);
  MmulHelper::deleteTemporary(baReshapedBp);
  MmulHelper::deleteTemporary(cReshapedBp);
  MmulHelper::deleteTemporary(dLdKroneckerTimesC);
  MmulHelper::deleteTemporary(dLdBa);
  MmulHelper::deleteTemporary(dLdBaReshaped);
  MmulHelper::deleteTemporary(dLdKroneckerTimesBa);
  MmulHelper::deleteTemporary(dLdCFinal);
  MmulHelper::deleteTemporary(dLdCReshaped);

  MmulHelper::deleteTemporary(lokrDelta);
  MmulHelper::deleteTemporary(permuted);
  MmulHelper::deleteTemporary(kronecker);
  MmulHelper::deleteTemporary(ba);

  stage.commit();
  return Status::OK;
}

DECLARE_SHAPE_FN(lokr_matmul_bp) {
  // Gradient i is operand i's: its shape info and type as before whenever that type is floating, and the operands'
  // joined floating type for an integer or boolean operand (widened_gradient_operands.h).
  return helpers::widenedOperandGradientShapes(*this->getOpDescriptor(), *inputShape, 5);
}

DECLARE_TYPES(lokr_matmul_bp) {
  // Each gradient keeps its input's type (the shape function), so FP8 operands give FP8 gradients, which compute in
  // FLOAT32 and round once (ADR-0166).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
}

}  // namespace ops
}  // namespace sd

#endif
