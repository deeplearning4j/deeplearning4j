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
#include <ops/op_types.h>
#include <system/env_functions.h>
#include <system/op_boilerplate.h>
#include <types/float16.h>
#include <indexing/NDIndexUtils.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/ops.h>

#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

#if NOT_EXCLUDED(OP_batched_gemm)
namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
template <typename Fn>
static void bgemmRunSpinOrParallel_(LongType numItems, LongType workOps, Fn&& runRange) {
  if (numItems <= 0) return;
  if (numItems == 1 || workOps < 2048) {
    runRange(0, numItems);
    return;
  }
  const int maxW = (workOps >= 65536) ? 16 : 8;
  const int nW = static_cast<int>(std::min<LongType>(numItems, maxW));
  if (nW >= 2) {
    struct Ctx {
      LongType n;
      int nw;
      Fn* fn;
    } ctx{numItems, nW, &runRange};
    auto spinFn = [](int tid, void* raw) {
      auto* c = static_cast<Ctx*>(raw);
      const LongType s = (c->n * tid) / c->nw;
      const LongType e = (c->n * (tid + 1)) / c->nw;
      if (s < e) (*c->fn)(s, e);
    };
    const bool ran = (maxW > 8) ? sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx)
                                : sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
    if (ran) return;
  }
  auto func = PRAGMA_THREADS_FOR { runRange(static_cast<LongType>(start), static_cast<LongType>(stop)); };
  samediff::Threads::parallel_for(func, 0, numItems, 1);
}
}  // namespace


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

// Whether m lies column-major and dense, as BLAS reads it with leading dimension m's row count.
static bool isColumnMajorDense(NDArray *m) {
  return m->rankOf() == 2 && m->ordering() == 'f' && m->strideAt(0) == 1 && m->strideAt(1) == m->sizeAt(0);
}

// Whether the double v survives a round trip through float unchanged. NaN and +-inf narrow to
// themselves; a finite value outside the float range is tested before the cast, which would be
// undefined for it.
static bool exactlyRepresentableInFloat(double v) {
  if (v != v || std::isinf(v)) return true;
  if (std::fabs(v) > static_cast<double>(std::numeric_limits<float>::max())) return false;
  return static_cast<double>(static_cast<float>(v)) == v;
}

// The single narrowing of a batched_gemm result to the output type. A double that overflows float rounds
// to +-inf (FLT_MAX plus half an ulp, 2^103, is the round-to-nearest threshold) without relying on the
// out-of-range double-to-float conversion; every other pair is the type's own conversion.
template <typename T, typename ScaleT>
static inline T narrowAtStore(ScaleT value) {
  if (std::is_same<T, float>::value && std::is_same<ScaleT, double>::value) {
    const double wide = static_cast<double>(value);
    if (std::fabs(wide) >= 3.4028235677973366e38)
      return static_cast<T>(wide > 0 ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity());
  }
  return static_cast<T>(value);
}

// The scaled-accumulation loop: the dot product accumulates in AccT, then alpha and beta apply in ScaleT
// (promote(AccT, the scalars' dtype): DOUBLE scalars over narrower matrices scale in DOUBLE), and the result
// narrows to T once, at the store. alpha == 0 forms no product (A and B are not read); C is not read when
// beta == 0 (a fresh output may hold anything, NaN included), as in reference BLAS.
template <typename T, typename AccT, typename ScaleT>
static void bgemmScaledLoop_(std::vector<NDArray *> &pA, std::vector<NDArray *> &pB, std::vector<NDArray *> &pC,
                             const std::vector<double> &alphaValues, const std::vector<double> &betaValues,
                             int transA, int transB, int M, int N, int K, int lda, int ldb, int ldc, int batchSize) {
  if (batchSize <= 0 || M <= 0 || N <= 0) return;
  const CBLAS_TRANSPOSE tA = (CBLAS_TRANSPOSE)transA;
  const CBLAS_TRANSPOSE tB = (CBLAS_TRANSPOSE)transB;
  const LongType totalCols = static_cast<LongType>(batchSize) * static_cast<LongType>(N);
  const LongType workOps = totalCols * static_cast<LongType>(M) * std::max<LongType>(1, K);

  bgemmRunSpinOrParallel_(totalCols, workOps, [&](LongType startCol, LongType endCol) {
    for (LongType colIdx = startCol; colIdx < endCol; ++colIdx) {
      const int p = static_cast<int>(colIdx / N);
      const int n = static_cast<int>(colIdx % N);
      const T *A = reinterpret_cast<const T *>(pA.at(p)->buffer());
      const T *B = reinterpret_cast<const T *>(pB.at(p)->buffer());
      T *cCol = reinterpret_cast<T *>(pC.at(p)->buffer()) + static_cast<LongType>(n) * ldc;
      // every scalar was read as double, exact for each float dtype; ScaleT is never narrower than the dtype
      const ScaleT alpha = static_cast<ScaleT>(alphaValues[p]);
      const ScaleT beta = static_cast<ScaleT>(betaValues[p]);
      const bool hasAlpha = (alpha != static_cast<ScaleT>(0));
      const bool hasBeta = (beta != static_cast<ScaleT>(0));

      if (!hasAlpha) {
        if (!hasBeta) {
          for (int m = 0; m < M; ++m) cCol[m] = narrowAtStore<T, ScaleT>(static_cast<ScaleT>(0));
        } else {
          for (int m = 0; m < M; ++m) {
            const ScaleT value = beta * static_cast<ScaleT>(static_cast<AccT>(cCol[m]));
            cCol[m] = narrowAtStore<T, ScaleT>(value);
          }
        }
        continue;
      }

      if (tA == CblasNoTrans) {
        // Column-major A[m + k * lda] and C[m + n * ldc] are both unit-stride along m.
        // Process 8 contiguous rows at a time in exact ascending-k order (0-ULP bit-identical
        // to the scalar k=0..K-1 loop) so each B[k, n] load is reused across 8 rows.
        int m = 0;
        for (; m + 8 <= M; m += 8) {
          AccT acc0 = static_cast<AccT>(0);
          AccT acc1 = static_cast<AccT>(0);
          AccT acc2 = static_cast<AccT>(0);
          AccT acc3 = static_cast<AccT>(0);
          AccT acc4 = static_cast<AccT>(0);
          AccT acc5 = static_cast<AccT>(0);
          AccT acc6 = static_cast<AccT>(0);
          AccT acc7 = static_cast<AccT>(0);
          if (tB == CblasNoTrans) {
            const T *bCol = B + static_cast<LongType>(n) * ldb;
            for (int k = 0; k < K; ++k) {
              const AccT bkn = static_cast<AccT>(bCol[k]);
              const T *aCol = A + static_cast<LongType>(k) * lda + m;
              acc0 += static_cast<AccT>(aCol[0]) * bkn;
              acc1 += static_cast<AccT>(aCol[1]) * bkn;
              acc2 += static_cast<AccT>(aCol[2]) * bkn;
              acc3 += static_cast<AccT>(aCol[3]) * bkn;
              acc4 += static_cast<AccT>(aCol[4]) * bkn;
              acc5 += static_cast<AccT>(aCol[5]) * bkn;
              acc6 += static_cast<AccT>(aCol[6]) * bkn;
              acc7 += static_cast<AccT>(aCol[7]) * bkn;
            }
          } else {
            const T *bRow = B + n;
            for (int k = 0; k < K; ++k) {
              const AccT bkn = static_cast<AccT>(bRow[static_cast<LongType>(k) * ldb]);
              const T *aCol = A + static_cast<LongType>(k) * lda + m;
              acc0 += static_cast<AccT>(aCol[0]) * bkn;
              acc1 += static_cast<AccT>(aCol[1]) * bkn;
              acc2 += static_cast<AccT>(aCol[2]) * bkn;
              acc3 += static_cast<AccT>(aCol[3]) * bkn;
              acc4 += static_cast<AccT>(aCol[4]) * bkn;
              acc5 += static_cast<AccT>(aCol[5]) * bkn;
              acc6 += static_cast<AccT>(aCol[6]) * bkn;
              acc7 += static_cast<AccT>(aCol[7]) * bkn;
            }
          }
          const AccT accs[8] = {acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7};
          if (hasBeta) {
            for (int r = 0; r < 8; ++r) {
              const ScaleT value = alpha * static_cast<ScaleT>(accs[r]) +
                                   beta * static_cast<ScaleT>(static_cast<AccT>(cCol[m + r]));
              cCol[m + r] = narrowAtStore<T, ScaleT>(value);
            }
          } else {
            for (int r = 0; r < 8; ++r) {
              cCol[m + r] = narrowAtStore<T, ScaleT>(alpha * static_cast<ScaleT>(accs[r]));
            }
          }
        }
        for (; m < M; ++m) {
          AccT acc = static_cast<AccT>(0);
          if (tB == CblasNoTrans) {
            const T *bCol = B + static_cast<LongType>(n) * ldb;
            for (int k = 0; k < K; ++k) {
              acc += static_cast<AccT>(A[m + static_cast<LongType>(k) * lda]) * static_cast<AccT>(bCol[k]);
            }
          } else {
            const T *bRow = B + n;
            for (int k = 0; k < K; ++k) {
              acc += static_cast<AccT>(A[m + static_cast<LongType>(k) * lda]) *
                     static_cast<AccT>(bRow[static_cast<LongType>(k) * ldb]);
            }
          }
          ScaleT value = alpha * static_cast<ScaleT>(acc);
          if (hasBeta) value += beta * static_cast<ScaleT>(static_cast<AccT>(cCol[m]));
          cCol[m] = narrowAtStore<T, ScaleT>(value);
        }
      } else {
        // tA == CblasTrans: A[m * lda + k] is unit-stride along k.
        if (tB == CblasNoTrans) {
          const T *bCol = B + static_cast<LongType>(n) * ldb;
          for (int m = 0; m < M; ++m) {
            const T *aRow = A + static_cast<LongType>(m) * lda;
            AccT acc = static_cast<AccT>(0);
            for (int k = 0; k < K; ++k) {
              acc += static_cast<AccT>(aRow[k]) * static_cast<AccT>(bCol[k]);
            }
            ScaleT value = alpha * static_cast<ScaleT>(acc);
            if (hasBeta) value += beta * static_cast<ScaleT>(static_cast<AccT>(cCol[m]));
            cCol[m] = narrowAtStore<T, ScaleT>(value);
          }
        } else {
          const T *bRow = B + n;
          for (int m = 0; m < M; ++m) {
            const T *aRow = A + static_cast<LongType>(m) * lda;
            AccT acc = static_cast<AccT>(0);
            for (int k = 0; k < K; ++k) {
              acc += static_cast<AccT>(aRow[k]) * static_cast<AccT>(bRow[static_cast<LongType>(k) * ldb]);
            }
            ScaleT value = alpha * static_cast<ScaleT>(acc);
            if (hasBeta) value += beta * static_cast<ScaleT>(static_cast<AccT>(cCol[m]));
            cCol[m] = narrowAtStore<T, ScaleT>(value);
          }
        }
      }
    }
  });
}

template <typename T>
static void bgemm_( std::vector<NDArray *> &vA,  std::vector<NDArray *> &vB, std::vector<NDArray *> &vC,
                    NDArray *alphas,  NDArray *betas, int transA, int transB, int M, int N, int K,
                    int lda,  int ldb,  int ldc) {
  int batchSize = vA.size();

  if (lda != vA[0]->sizeAt(0) || ldb != vB[0]->sizeAt(0) || ldc != vC[0]->sizeAt(0))
    THROW_EXCEPTION("batched_gemm: the leading dimensions must be the row counts of the column-major operands");

  // alpha/beta counts are validated here, before any operand copy or BLAS argument array exists, so a
  // malformed count throws without leaking them. The dot product accumulates in AccT (FLOAT for
  // HALF/BFLOAT16). alpha/beta are read at their own dtype, as double (exact for every float dtype), and
  // apply in ScaleT = promote(AccT, their dtype): a DOUBLE alpha/beta over FLOAT/HALF/BFLOAT16 matrices
  // scales in DOUBLE and the result narrows to T once, at the store, instead of narrowing the scalar first.
  using AccT = typename simdOps::AggregateType<T>::type;
  const std::vector<double> alphaValues = gemmScalars<double>(alphas, batchSize, 1.0, "alpha");
  const std::vector<double> betaValues = gemmScalars<double>(betas, batchSize, 0.0, "beta");
  const bool wideScalars = !std::is_same<AccT, double>::value &&
                           ((alphas != nullptr && alphas->lengthOf() > 0 && alphas->dataType() == DataType::DOUBLE) ||
                            (betas != nullptr && betas->lengthOf() > 0 && betas->dataType() == DataType::DOUBLE));
  // sgemm takes float alpha/beta. A scalar that float cannot hold exactly must not be narrowed, so that
  // call runs through the widened loop below (this file's native implementation); a value float holds
  // exactly keeps the BLAS path unchanged. dgemm's scalars are double, always exact.
  bool blasScalarsExact = true;
  if (std::is_same<T, float>::value) {
    for (int e = 0; e < batchSize; e++)
      if (!exactlyRepresentableInFloat(alphaValues[e]) || !exactlyRepresentableInFloat(betaValues[e]))
        blasScalarsExact = false;
  }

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
  if (blasCallable && blasScalarsExact && BlasHelper::getInstance().hasBatchedGEMM<T>() && sd::env_isEnableBlas()) {
    auto arr = pA.at(0);
    // one alpha and one beta per GEMM group, in the GEMM's own type; each is exactly representable in T
    // here (blasScalarsExact), so this conversion changes no value
    std::vector<T> blasAlphas(batchSize), blasBetas(batchSize);
    for (int e = 0; e < batchSize; e++) {
      blasAlphas[e] = static_cast<T>(alphaValues[e]);
      blasBetas[e] = static_cast<T>(betaValues[e]);
    }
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

    for (int e = 0; e < batchSize; e++) {
      buffersA.push_back(reinterpret_cast<T *>(pA[e]->buffer()));
      buffersB.push_back(reinterpret_cast<T *>(pB[e]->buffer()));
      buffersC.push_back(reinterpret_cast<T *>(pC[e]->buffer()));
    }

    // Acquire BLAS lock to prevent OpenBLAS TLS corruption and race conditions
    auto blasLock = BlasHelper::getInstance().lockBlas();

    // Inside BLAS block, only check type - BLAS enablement was already verified in outer condition
    if (std::is_same<T, double>::value) {
      BlasHelper::getInstance().dgemmBatched()(CblasColMajor, tA, tB, tM, tN, tK, (double *)blasAlphas.data(),
                                               (double **)buffersA.data(), tldA, (double **)buffersB.data(), tldB,
                                               (double *)blasBetas.data(), (double **)buffersC.data(), tldC,
                                               batchSize, tsize);
    } else if (std::is_same<T, float>::value) {
      BlasHelper::getInstance().sgemmBatched()(
          CblasColMajor, tA, tB, tM, tN, tK, (float *)blasAlphas.data(), (float **)buffersA.data(), tldA,
          (float **)buffersB.data(), tldB, (float *)blasBetas.data(), (float **)buffersC.data(), tldC, batchSize,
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
    // the dot product accumulates in AccT, alpha/beta apply in ScaleT and the result is rounded to T once,
    // at the store; the batched BLAS path above follows the same reference-BLAS zero-alpha/zero-beta rules
    if (wideScalars)
      bgemmScaledLoop_<T, AccT, double>(pA, pB, pC, alphaValues, betaValues, transA, transB, M, N, K, lda, ldb, ldc,
                                        batchSize);
    else
      bgemmScaledLoop_<T, AccT, AccT>(pA, pB, pC, alphaValues, betaValues, transA, transB, M, N, K, lda, ldb, ldc,
                                      batchSize);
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