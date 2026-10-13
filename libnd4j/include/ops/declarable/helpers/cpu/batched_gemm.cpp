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
//
#include <execution/Threads.h>
#include <helpers/BlasHelper.h>
#include <ops/declarable/helpers/batched_gemm.h>
#include <system/env_functions.h>
#include <system/op_boilerplate.h>
#include <types/float16.h>
#include <indexing/NDIndexUtils.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/ops.h>

#if NOT_EXCLUDED(OP_batched_gemm)
namespace sd {
namespace ops {
namespace helpers {


void bgemm(NDArray *a,  NDArray *b,  NDArray *c,   NDArray *alphas,   NDArray *betas,
           int transA, int transB, int M, int N, int K,  int lda,  int ldb,  int ldc,
           NDArray *all) {
  // a caller-supplied index belongs to the caller; only the one created here is deleted
  const bool ownsAllIndex = all == nullptr;
  NDArray *allIndex = ownsAllIndex ? NDIndexUtils::createAll() : all;

  int batchSize = a->sizeAt(0);
  std::vector<NDArray *>inputs;
  std::vector<NDArray *> bInputs;
  std::vector<NDArray *> outputs;

  ops::create_view createView;

  for(int i = 0; i < batchSize; i++) {
    auto point = NDIndexUtils::createPoint(i);
    auto aSlice = createView.evaluate({a,point,allIndex,allIndex},{},{});
    auto bSlice = createView.evaluate({b,point,allIndex,allIndex},{},{});
    auto outSlice = createView.evaluate({c,point,allIndex,allIndex},{},{});
    // the slices are used after these ResultSets go out of scope, so take them over and delete them below
    aSlice.setNonRemovable();
    bSlice.setNonRemovable();
    outSlice.setNonRemovable();
    inputs.push_back(aSlice.at(0));
    bInputs.push_back(bSlice.at(0));
    outputs.push_back(outSlice.at(0));
    delete point;
  }

  if (ownsAllIndex) delete allIndex;

  bgemm(inputs, bInputs,outputs,alphas,betas,transA,transB,M,N,K,lda,ldb,ldc);

  for (auto slice : inputs) delete slice;
  for (auto slice : bInputs) delete slice;
  for (auto slice : outputs) delete slice;
}

// Every operand is read as a column-major matrix whose leading dimension is its row count (the
// callers pass ld = sizeAt(0)). An operand is used in place only when its strides already give
// that layout; any other layout (C order, a stepped or transposed view) goes through an F-order
// copy, and a copied C is assigned back afterwards - the contract the CUDA helper keeps with dup('f').
static bool isColumnMajorWithRowLd(NDArray *arr) {
  const LongType rows = arr->sizeAt(0);
  const LongType cols = arr->sizeAt(1);
  return (rows == 1 || arr->strideAt(0) == 1) && (cols == 1 || arr->strideAt(1) == rows);
}

static NDArray *columnMajorOperand(NDArray *arr, std::vector<NDArray *> &copies) {
  if (isColumnMajorWithRowLd(arr)) return arr;
  NDArray *copy = arr->dup('f');
  copies.push_back(copy);
  return copy;
}

// alpha/beta come as one value or one value per batch entry, in their own dtype; empty means the default
template <typename S>
static std::vector<S> gemmScalars(NDArray *values, int batchSize, S defaultValue, const char *name) {
  std::vector<S> result(batchSize, defaultValue);
  if (values == nullptr || values->lengthOf() == 0) return result;
  if (values->lengthOf() != 1 && values->lengthOf() != batchSize) {
    std::string msg = std::string("batched_gemm: ") + name + " must hold one value or one value per batch entry (" +
                      std::to_string(batchSize) + "), got " + std::to_string(values->lengthOf()) + " values";
    THROW_EXCEPTION(msg.c_str());
  }
  for (int e = 0; e < batchSize; e++) result[e] = values->e<S>(values->lengthOf() == 1 ? 0 : e);
  return result;
}

template <typename T>
static void bgemm_( std::vector<NDArray *> &vA,  std::vector<NDArray *> &vB, std::vector<NDArray *> &vC,
                    NDArray *alphas,  NDArray *betas, int transA, int transB, int M, int N, int K,
                    int lda,  int ldb,  int ldc) {
  int batchSize = vA.size();

  if (lda != vA[0]->sizeAt(0) || ldb != vB[0]->sizeAt(0) || ldc != vC[0]->sizeAt(0))
    THROW_EXCEPTION("batched_gemm: the leading dimensions must be the row counts of the column-major operands");

  std::vector<NDArray *> copies;
  std::vector<NDArray *> pA(batchSize), pB(batchSize), pC(batchSize);
  for (int e = 0; e < batchSize; e++) {
    pA[e] = columnMajorOperand(vA[e], copies);
    pB[e] = columnMajorOperand(vB[e], copies);
    pC[e] = columnMajorOperand(vC[e], copies);
  }

  // Use batched BLAS only when: 1) batched GEMM is available AND 2) BLAS is enabled AND 3) the call
  // below exists for T. hasBatchedGEMM<float16/bfloat16>() can be true under MKL, but only the
  // sgemm/dgemm batch entry points are wired here: HALF and BFLOAT16 take the AccT loop.
  constexpr bool blasCallable = std::is_same<T, float>::value || std::is_same<T, double>::value;
  if (blasCallable && BlasHelper::getInstance().hasBatchedGEMM<T>() && sd::env_isEnableBlas()) {
    auto arr = pA.at(0);
    CBLAS_TRANSPOSE *tA, *tB;
    int *tM, *tN, *tK, *tldA, *tldB, *tldC, *tsize;
    // mkl requires mnk etc as arrays, cuda doesn't
    ALLOCATE(tA, arr->getContext()->getWorkspace(), batchSize, CBLAS_TRANSPOSE);
    ALLOCATE(tB, arr->getContext()->getWorkspace(), batchSize, CBLAS_TRANSPOSE);
    ALLOCATE(tM, arr->getContext()->getWorkspace(), batchSize, int);
    ALLOCATE(tN, arr->getContext()->getWorkspace(), batchSize, int);
    ALLOCATE(tK, arr->getContext()->getWorkspace(), batchSize, int);
    ALLOCATE(tldA, arr->getContext()->getWorkspace(), batchSize, int);
    ALLOCATE(tldB, arr->getContext()->getWorkspace(), batchSize, int);
    ALLOCATE(tldC, arr->getContext()->getWorkspace(), batchSize, int);
    ALLOCATE(tsize, arr->getContext()->getWorkspace(), batchSize, int);

    shape::fill(tA, (CBLAS_TRANSPOSE)transA, batchSize);
    shape::fill(tB, (CBLAS_TRANSPOSE)transB, batchSize);

    shape::fill(tM, M, batchSize);
    shape::fill(tN, N, batchSize);
    shape::fill(tK, K, batchSize);
    shape::fill(tldA, lda, batchSize);
    shape::fill(tldB, ldb, batchSize);
    shape::fill(tldC, ldc, batchSize);
    shape::fill(tsize, 1, batchSize);

    std::vector<T *> buffersA;
    std::vector<T *> buffersB;
    std::vector<T *> buffersC;
    // one alpha and one beta per GEMM group, in the GEMM's own type (the inputs may be another dtype)
    std::vector<T> alphaValues = gemmScalars<T>(alphas, batchSize, static_cast<T>(1), "alpha");
    std::vector<T> betaValues = gemmScalars<T>(betas, batchSize, static_cast<T>(0), "beta");

    for (int e = 0; e < batchSize; e++) {
      buffersA.push_back(reinterpret_cast<T *>(pA[e]->buffer()));
      buffersB.push_back(reinterpret_cast<T *>(pB[e]->buffer()));
      buffersC.push_back(reinterpret_cast<T *>(pC[e]->buffer()));
    }

    // Acquire BLAS lock to prevent OpenBLAS TLS corruption and race conditions
    auto blasLock = BlasHelper::getInstance().lockBlas();

    // Inside BLAS block, only check type - BLAS enablement was already verified in outer condition
    if (std::is_same<T, double>::value) {
      BlasHelper::getInstance().dgemmBatched()(CblasColMajor, tA, tB, tM, tN, tK, (double *)alphaValues.data(),
                                               (double **)buffersA.data(), tldA, (double **)buffersB.data(), tldB,
                                               (double *)betaValues.data(), (double **)buffersC.data(), tldC,
                                               batchSize, tsize);
    } else if (std::is_same<T, float>::value) {
      BlasHelper::getInstance().sgemmBatched()(
          CblasColMajor, tA, tB, tM, tN, tK, (float *)alphaValues.data(), (float **)buffersA.data(), tldA,
          (float **)buffersB.data(), tldB, (float *)betaValues.data(), (float **)buffersC.data(), tldC, batchSize,
          tsize);
    }



    // release temporary arrays
    RELEASE(tA, arr->getContext()->getWorkspace());
    RELEASE(tB, arr->getContext()->getWorkspace());
    RELEASE(tM, arr->getContext()->getWorkspace());
    RELEASE(tN, arr->getContext()->getWorkspace());
    RELEASE(tK, arr->getContext()->getWorkspace());
    RELEASE(tldA, arr->getContext()->getWorkspace());
    RELEASE(tldB, arr->getContext()->getWorkspace());
    RELEASE(tldC, arr->getContext()->getWorkspace());
    RELEASE(tsize, arr->getContext()->getWorkspace());
  } else {

    // products and the alpha/beta combination accumulate in AccT (FLOAT for HALF/BFLOAT16) and are
    // rounded to T once, at the store
    using AccT = typename simdOps::AggregateType<T>::type;
    CBLAS_TRANSPOSE tA = (CBLAS_TRANSPOSE)transA;
    CBLAS_TRANSPOSE tB = (CBLAS_TRANSPOSE)transB;
    const std::vector<AccT> alphaValues = gemmScalars<AccT>(alphas, batchSize, static_cast<AccT>(1), "alpha");
    const std::vector<AccT> betaValues = gemmScalars<AccT>(betas, batchSize, static_cast<AccT>(0), "beta");
    auto func = PRAGMA_THREADS_FOR {
      for (auto p = start; p < stop; p++) {
        auto A = reinterpret_cast<T *>(pA.at(p)->buffer());
        auto B = reinterpret_cast<T *>(pB.at(p)->buffer());
        auto C = reinterpret_cast<T *>(pC.at(p)->buffer());
        const AccT alpha = alphaValues[p];
        const AccT beta = betaValues[p];
        // reference BLAS semantics, which the batched BLAS path above follows: A and B are not read
        // when alpha is zero, and C is not read when beta is zero (a fresh output may hold anything,
        // NaN included)
        for (int m = 0; m < M; m++) {
          for (int n = 0; n < N; n++) {
            AccT value = static_cast<AccT>(0);
            if (alpha != static_cast<AccT>(0)) {
              AccT acc = static_cast<AccT>(0);
              PRAGMA_OMP_SIMD_ARGS(reduction(+ : acc))
              for (int k = 0; k < K; k++) {
                acc += static_cast<AccT>(A[tA == CblasNoTrans ? (m + k * lda) : (m * lda + k)]) *
                       static_cast<AccT>(B[tB == CblasNoTrans ? (k + n * ldb) : (k * ldb + n)]);
              }
              value = alpha * acc;
            }
            if (beta != static_cast<AccT>(0)) value += beta * static_cast<AccT>(C[m + n * ldc]);
            C[m + n * ldc] = static_cast<T>(value);
          }
        }
      }
    };

    samediff::Threads::parallel_tad(func, 0, batchSize);

  }

  for (int e = 0; e < batchSize; e++)
    if (pC[e] != vC[e]) vC[e]->assign(pC[e]);
  for (auto copy : copies) delete copy;
}

void bgemm( std::vector<NDArray *> &vA,  std::vector<NDArray *> &vB, std::vector<NDArray *> &vC,
            NDArray *alphas,  NDArray *betas, int transA, int transB, int M, int N, int K,  int lda,
            int ldb,  int ldc) {
  auto xType = vA.at(0)->dataType();
  BUILD_SINGLE_SELECTOR(xType, bgemm_, (vA, vB, vC, alphas, betas, transA, transB, M, N, K, lda, ldb, ldc),
                        SD_FLOAT_TYPES);
}

BUILD_SINGLE_TEMPLATE( void bgemm_,
                      ( std::vector<NDArray *> &vA,  std::vector<NDArray *> &vB, std::vector<NDArray *> &vC,
                          NDArray *alphas,  NDArray *betas, int transA, int transB, int M, int N, int K,
                          int lda,  int ldb,  int ldc),
                      SD_FLOAT_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif