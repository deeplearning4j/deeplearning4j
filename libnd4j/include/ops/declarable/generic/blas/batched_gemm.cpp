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
//  @author raver119@gmail.com
//   @author Adam Gibson
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_batched_gemm)

#include <ops/declarable/headers/blas.h>
#include <ops/declarable/helpers/batched_gemm.h>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(batched_gemm, -1, -1, false, 0, 2) {
  // Only require 2 IArgs: transposeA, transposeB
  // Everything else will be inferred from the input matrices
  int transA = INT_ARG(0);
  int transB = INT_ARG(1);
  
  // Get alpha and beta
  auto alpha = INPUT_VARIABLE(0);
  auto beta = INPUT_VARIABLE(1);
  
  // Calculate batch size from number of inputs
  // Total inputs = alpha + beta + batchSize*A + batchSize*B
  // So batchSize = (total - 2) / 2
  int batchSize = (block.width() - 2) / 2;
  
  REQUIRE_TRUE(batchSize > 0, 0, "BatchedGemm: Invalid batch size calculated: %d", batchSize);
  REQUIRE_TRUE((block.width() - 2) % 2 == 0, 0, "BatchedGemm: Number of matrix inputs must be even");
  
  // Get first matrices to infer dimensions
  auto firstA = INPUT_VARIABLE(2);
  auto firstB = INPUT_VARIABLE(2 + batchSize);
  
  REQUIRE_TRUE(firstA->rankOf() == 2, 0, "BatchedGemm: A matrices must be rank 2");
  REQUIRE_TRUE(firstB->rankOf() == 2, 0, "BatchedGemm: B matrices must be rank 2");
  
  // Infer dimensions from first matrices
  int M = transA ? firstA->sizeAt(1) : firstA->sizeAt(0);
  int K = transA ? firstA->sizeAt(0) : firstA->sizeAt(1);
  int N = transB ? firstB->sizeAt(0) : firstB->sizeAt(1);
  int K_B = transB ? firstB->sizeAt(1) : firstB->sizeAt(0);
  
  REQUIRE_TRUE(K == K_B, 0, "BatchedGemm: Incompatible dimensions - K from A is %d, K from B is %d", K, K_B);
  
  // Infer leading dimensions
  int ldA = firstA->sizeAt(0);
  int ldB = firstB->sizeAt(0);
  int ldC = M;
  
  // Validate leading dimensions
  if(transA == 0) {
    int ldaComp = M > 1 ? M : 1;
    if(ldA < ldaComp) THROW_EXCEPTION("LDA must be >= max(1,m) when transa == false");
  } else {
    int ldaComp = K > 1 ? K : 1;
    if(ldA < ldaComp)
      THROW_EXCEPTION("LDA must be >= max(1,k) when transa == true");
  }

  if(transB == 0) {
    int ldBComp = K > 1 ? K : 1;
    if(ldB < ldBComp) {
      THROW_EXCEPTION("LDB must be >= max(1,k) when transb == false");
    }
  } else {
    int ldbComp = N > 1 ? N : 1;
    if(ldB < ldbComp)
      THROW_EXCEPTION("LDB must be >= max(1,N) when transb == true");
  }

  int ldcComp = M > 1 ? M : 1;
  if(ldC < ldcComp) {
    THROW_EXCEPTION("LDC must be >= max(1,M)");
  }

  // Convert transpose flags to BLAS format
  int transABlas = transA ? 112 : 111;  // 112 = CblasTrans, 111 = CblasNoTrans
  int transBBlas = transB ? 112 : 111;

  REQUIRE_TRUE((transA == 0 || transA == 1) && (transB == 0 || transB == 1), 0,
               "BatchedGemm: valid values for transA and transB are: 0/1 for NoTrans/Trans respectively")
  REQUIRE_TRUE(M > 0 && N > 0 && K > 0 && ldA > 0 && ldB > 0 && ldC > 0, 0, 
               "BatchedGemm: Invalid dimensions M=%d, N=%d, K=%d, ldA=%d, ldB=%d, ldC=%d", M, N, K, ldA, ldB, ldC);

  // alpha and beta: one value for every batch entry, or one value per entry; the helpers broadcast a
  // single value themselves (an empty array means the BLAS defaults 1 and 0)
  REQUIRE_TRUE(alpha->lengthOf() <= 1 || alpha->lengthOf() == batchSize, 0,
               "BatchedGemm: alpha must hold one value or one value per batch entry (%i), got %i values", batchSize,
               (int)alpha->lengthOf());
  REQUIRE_TRUE(beta->lengthOf() <= 1 || beta->lengthOf() == batchSize, 0,
               "BatchedGemm: beta must hold one value or one value per batch entry (%i), got %i values", batchSize,
               (int)beta->lengthOf());

  std::vector<NDArray*> vA(batchSize);
  std::vector<NDArray*> vB(batchSize);
  std::vector<NDArray*> vC(batchSize);

  // Check data types - matrices should all match, alpha/beta can be different
  auto firstMatrixType = firstA->dataType();
  for (int e = 0; e < batchSize; e++) {
    vA[e] = INPUT_VARIABLE(e + 2);
    vB[e] = INPUT_VARIABLE(e + 2 + batchSize);
    vC[e] = OUTPUT_VARIABLE(e);

    REQUIRE_TRUE(firstMatrixType == vA[e]->dataType(), 0, 
                 "BatchedGemm: all A matrices must have same data type");
    REQUIRE_TRUE(firstMatrixType == vB[e]->dataType(), 0, 
                 "BatchedGemm: all B matrices must have same data type");
    REQUIRE_TRUE(firstMatrixType == vC[e]->dataType(), 0, 
                 "BatchedGemm: all output matrices must have same data type as input matrices");
    
    REQUIRE_TRUE(vA[e]->rankOf() == 2, 0, "BatchedGemm: batch %i, rank of A should be equal to 2", e);
    REQUIRE_TRUE(vB[e]->rankOf() == 2, 0, "BatchedGemm: batch %i, rank of B should be equal to 2", e);
    REQUIRE_TRUE(vC[e]->rankOf() == 2, 0, "BatchedGemm: batch %i, rank of C should be equal to 2", e);

    // Verify dimensions are consistent across batch
    int currM = transABlas == 111 ? vA[e]->sizeAt(0) : vA[e]->sizeAt(1);
    int currK_A = transABlas == 111 ? vA[e]->sizeAt(1) : vA[e]->sizeAt(0);
    int currK_B = transBBlas == 111 ? vB[e]->sizeAt(0) : vB[e]->sizeAt(1);
    int currN = transBBlas == 111 ? vB[e]->sizeAt(1) : vB[e]->sizeAt(0);
    
    REQUIRE_TRUE(currM == M, 0, "BatchedGemm: batch %i, inconsistent M dimension: expected %d, got %d", e, M, currM);
    REQUIRE_TRUE(currK_A == K, 0, "BatchedGemm: batch %i, inconsistent K dimension in A: expected %d, got %d", e, K, currK_A);
    REQUIRE_TRUE(currK_B == K, 0, "BatchedGemm: batch %i, inconsistent K dimension in B: expected %d, got %d", e, K, currK_B);
    REQUIRE_TRUE(currN == N, 0, "BatchedGemm: batch %i, inconsistent N dimension: expected %d, got %d", e, N, currN);
  }

  // batched_gemm has no C input: each output starts as an implicit zero C, with beta kept as a
  // real operand (the Vulkan lowering's contract; the op is fully writing). The BLAS helpers
  // read C whenever beta is nonzero, and a framework-allocated output holds whatever its buffer
  // held before.
  for (auto* c : vC) c->nullify();

  helpers::bgemm(vA, vB, vC, alpha, beta, transABlas, transBBlas, M, N, K, ldA, ldB, ldC);

  return Status::OK;
};

DECLARE_SHAPE_FN(batched_gemm) {
  // Only require 2 IArgs: transposeA, transposeB
  int transA = INT_ARG(0);
  int transB = INT_ARG(1);
  
  // Calculate batch size from inputs
  int batchSize = (block.width() - 2) / 2;
  
  if (batchSize <= 0) {
    auto shapeList = SHAPELIST();
    shapeList->push_back(
        ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(inputShape->at(0)), 'c', {1, 1}));
    return shapeList;
  }
  
  // Get dimensions from first matrices
  auto firstA = inputShape->at(2);
  auto firstB = inputShape->at(2 + batchSize);
  
  int M = transA ? shape::sizeAt(firstA, 1) : shape::sizeAt(firstA, 0);
  int N = transB ? shape::sizeAt(firstB, 0) : shape::sizeAt(firstB, 1);
  
  // Get data type from first matrix, not from alpha/beta
  auto firstMatrixType = ArrayOptions::dataType(firstA);
  
  // Check that all matrices have the same type (skip alpha and beta)
  for (int e = 2; e < block.width(); e++) {
    REQUIRE_TRUE(firstMatrixType == ArrayOptions::dataType(inputShape->at(e)), 0,
                 "BatchedGemm: all matrices must have same data type");
  }

  auto shapeList = SHAPELIST();
  std::vector<LongType> shape({M, N});

  for (int e = 0; e < batchSize; e++) {
    auto newShape =
        ConstantShapeHelper::getInstance().createShapeInfo(firstMatrixType, 'f', shape);
    shapeList->push_back(newShape);
  }

  return shapeList;
}

DECLARE_TYPES(batched_gemm) {
  getOpDescriptor()->addTraits(OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()
      ->setAllowedInputTypes({ALL_FLOATS})
      ->setAllowedOutputTypes({ALL_FLOATS});
}



CUSTOM_OP_IMPL(batched_gemm_bp, -1, -1, false, 0, 2) {
  // Only require 2 IArgs: transposeA, transposeB
  const int transA = INT_ARG(0);
  const int transB = INT_ARG(1);
  REQUIRE_TRUE((transA == 0 || transA == 1) && (transB == 0 || transB == 1), 0,
               "BatchedGemmBp: valid values for transA and transB are: 0/1 for NoTrans/Trans respectively");

  // Inputs: alpha, beta, batchSize*A, batchSize*B, batchSize*dLdC
  // Outputs: dLdAlpha, dLdBeta, batchSize*dLdA, batchSize*dLdB
  REQUIRE_TRUE(block.width() > 2 && (block.width() - 2) % 3 == 0, 0,
               "BatchedGemmBp: expected alpha, beta and three equally long lists of A, B and dLdC, got %i inputs",
               (int)block.width());
  const int batchSize = (block.width() - 2) / 3;

  auto alpha = INPUT_VARIABLE(0);
  auto beta = INPUT_VARIABLE(1);
  auto dLdAlpha = OUTPUT_VARIABLE(0);
  auto dLdBeta = OUTPUT_VARIABLE(1);
  REQUIRE_TRUE(alpha->lengthOf() <= 1 || alpha->lengthOf() == batchSize, 0,
               "BatchedGemmBp: alpha must hold one value or one value per batch entry (%i), got %i values", batchSize,
               (int)alpha->lengthOf());
  REQUIRE_TRUE(beta->lengthOf() <= 1 || beta->lengthOf() == batchSize, 0,
               "BatchedGemmBp: beta must hold one value or one value per batch entry (%i), got %i values", batchSize,
               (int)beta->lengthOf());

  std::vector<NDArray *> matricesA, matricesB, dLdC, dLdA, dLdB;
  for (int e = 0; e < batchSize; e++) {
    matricesA.push_back(INPUT_VARIABLE(e + 2));
    matricesB.push_back(INPUT_VARIABLE(e + 2 + batchSize));
    dLdC.push_back(INPUT_VARIABLE(e + 2 + batchSize * 2));
    dLdA.push_back(OUTPUT_VARIABLE(e + 2));
    dLdB.push_back(OUTPUT_VARIABLE(e + 2 + batchSize));
  }

  const int rowsA = matricesA[0]->sizeAt(0);
  const int rowsB = matricesB[0]->sizeAt(0);
  const int M = transA ? matricesA[0]->sizeAt(1) : rowsA;
  const int K = transA ? rowsA : matricesA[0]->sizeAt(1);
  const int N = transB ? rowsB : matricesB[0]->sizeAt(1);
  for (int e = 0; e < batchSize; e++) {
    REQUIRE_TRUE(matricesA[e]->isSameShape(matricesA[0]) && matricesB[e]->isSameShape(matricesB[0]), 0,
                 "BatchedGemmBp: batch %i, every A and every B must have the shape of the first", e);
    REQUIRE_TRUE(dLdC[e]->rankOf() == 2 && dLdC[e]->sizeAt(0) == M && dLdC[e]->sizeAt(1) == N, 0,
                 "BatchedGemmBp: batch %i, dLdC must be the forward output shape [%i, %i]", e, M, N);
    REQUIRE_TRUE(dLdA[e]->isSameShape(matricesA[e]) && dLdB[e]->isSameShape(matricesB[e]), 0,
                 "BatchedGemmBp: batch %i, the A/B gradients must have the shapes of A/B", e);
  }

  // Forward: C = alpha * op(A) op(B) (+ beta * the output's prior content, which no input carries).
  // dL/dop(A) = alpha * dLdC op(B)^T and dL/dop(B) = alpha * op(A)^T dLdC; a transposed operand gets the
  // transpose of that. The gradient GEMMs scale by alpha and overwrite their outputs (beta 0).
  constexpr int noTrans = 111, trans = 112;  // CblasNoTrans, CblasTrans
  if (transA == 0)  // dLdA [M, K] = alpha * dLdC [M, N] x op(B)^T [N, K]
    helpers::bgemm(dLdC, matricesB, dLdA, alpha, nullptr, noTrans, transB ? noTrans : trans, M, K, N, M, rowsB, M);
  else  // dLdA [K, M] = alpha * op(B) [K, N] x dLdC^T [N, M]
    helpers::bgemm(matricesB, dLdC, dLdA, alpha, nullptr, transB ? trans : noTrans, trans, K, M, N, rowsB, M, K);

  if (transB == 0)  // dLdB [K, N] = alpha * op(A)^T [K, M] x dLdC [M, N]
    helpers::bgemm(matricesA, dLdC, dLdB, alpha, nullptr, transA ? noTrans : trans, noTrans, K, N, M, rowsA, M, K);
  else  // dLdB [N, K] = alpha * dLdC^T [N, M] x op(A) [M, K]
    helpers::bgemm(dLdC, matricesA, dLdB, alpha, nullptr, trans, transA ? trans : noTrans, N, K, M, M, rowsA, N);

  // dL/dalpha = <dLdC, op(A) op(B)> for each entry, summed over the entries when they share one alpha.
  if (dLdAlpha->lengthOf() > 0) {
    const auto matrixType = matricesA[0]->dataType();
    std::vector<LongType> productShape = {M, N};
    std::vector<LongType> sumsShape = {batchSize};
    std::vector<NDArray *> products(batchSize);
    for (int e = 0; e < batchSize; e++)
      products[e] = new NDArray('f', productShape, matrixType, block.launchContext());
    helpers::bgemm(matricesA, matricesB, products, nullptr, nullptr, transA ? trans : noTrans,
                   transB ? trans : noTrans, M, N, K, rowsA, rowsB, M);

    NDArray sums('c', sumsShape, matrixType, block.launchContext());
    for (int e = 0; e < batchSize; e++) {
      products[e]->applyPairwiseTransform(pairwise::Multiply, dLdC[e], products[e]);
      NDArray *entry = sums({e, e + 1}, true);
      products[e]->reduceNumber(reduce::Sum, entry);
      delete entry;
      delete products[e];
    }

    if (dLdAlpha->lengthOf() == 1) {
      NDArray *total = sums.reduceNumber(reduce::Sum);
      dLdAlpha->assign(total);
      delete total;
    } else {
      std::vector<LongType> *alphaShape = dLdAlpha->getShapeAsVector();
      NDArray *shaped = sums.reshape('c', *alphaShape, false);
      dLdAlpha->assign(shaped);
      delete shaped;
      delete alphaShape;
    }
  }

  // dL/dbeta = 0: beta scales the output's prior content, which is no input of the op.
  if (dLdBeta->lengthOf() > 0) dLdBeta->nullify();

  return Status::OK;
};

DECLARE_SHAPE_FN(batched_gemm_bp) {
  const int batchSize = (block.width() - 2) / 3;

  // each gradient has the shape and dtype of the input it belongs to: alpha, beta, every A, every B
  auto ret = SHAPELIST();
  ret->push_back(CONSTANT(inputShape->at(0)));
  ret->push_back(CONSTANT(inputShape->at(1)));
  for (int i = 0; i < 2 * batchSize; i++) {
    ret->push_back(CONSTANT(inputShape->at(2 + i)));
  }
  return ret;
}

DECLARE_TYPES(batched_gemm_bp) {
  getOpDescriptor()->addTraits(OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
  getOpDescriptor()
      ->setAllowedInputTypes({ALL_FLOATS})
      ->setAllowedOutputTypes({ALL_FLOATS});
}

}  // namespace ops
}  // namespace sd

#endif