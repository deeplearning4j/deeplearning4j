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

#include <execution/Threads.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <ops/declarable/helpers/sparse_blas.h>
#include <system/Environment.h>
#include <system/op_boilerplate.h>

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <vector>

namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
template <typename Fn>
static void sparseBlasRunSpinOrParallel_(LongType totalTasks, LongType totalWork, Fn&& fn) {
  if (totalTasks <= 0) return;
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  if (totalTasks <= 1 || physMax <= 1 || totalWork < 16384) {
    fn(0, totalTasks);
    return;
  }
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType total;
    int workers;
  };
  auto spinFn = +[](int tid, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->total / c->workers;
    const LongType rem = c->total % c->workers;
    const LongType s = tid * base + (tid < rem ? tid : rem);
    const LongType e = s + base + (tid < rem ? 1 : 0);
    if (s < e) (*c->fn)(s, e);
  };
  if (totalWork < 262144) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalTasks, static_cast<LongType>(cap), std::max<LongType>(2, totalWork / 16384)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalTasks, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalTasks, static_cast<LongType>(cap), std::max<LongType>(2, totalWork / 32768)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalTasks, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, totalTasks, 1, std::min<LongType>(totalTasks, physMax));
}
}  // namespace

// The dtype contract of csr_spmv / csr_spmm / sddmm (generic/sparse/*.cpp DECLARE_TYPES), kept whole:
// - the values X (values, or D1 for sddmm) and the dense operand Y (x, B, or D2) are independent floating types;
// - the index arrays (colIdx, rowPtr) are any integer type (ALL_INTS; the ops REQUIRE the two to match);
// - the output is any floating type, the shape function's default being X.
// Every product folds in AccT = DOUBLE_OR_FLOAT32 of X and Y (kernelspec::DoubleOrFloat32AccT: DOUBLE when either is
// DOUBLE, FLOAT32 otherwise), from 0 in ascending k, into an AccT copy of the output's elements, which is written into
// the output's own type once (storeAccumulated). A HALF or BFLOAT16 sum of 4096 ones is therefore 4096, where an
// X-typed accumulator stops at 2048 (HALF) or 256 (BFLOAT16).
// The index arrays are widened once per call to LongType (widenIndices, a typed read selected once), so no loop
// switches on a dtype per element.
// Every operand is addressed through its own stride from bufferAsT(), which already points at a view's first element
// (never add offset() again): element k of a rank-1 operand sits at k * stridesOf()[0].
//
// Instantiations: each fold is templated on (X, Y) over SD_FLOAT_TYPES x SD_FLOAT_TYPES; the widening on the index type
// over SD_INTEGER_TYPES; the store on (output, AccT) -- AccT is FLOAT32 or DOUBLE. With the 4 float and 8 integer types
// of a full build that is 16 per fold, against 8 (4 floats x the 2 SD_INDEXING_TYPES) before, plus 8 widenings and 8
// stores shared by the three ops.

// The stride of a rank-1 operand (1 for an empty one, which no loop reads).
static LongType vectorStride(NDArray& a) { return a.lengthOf() > 0 ? a.stridesOf()[0] : 1; }

template <typename I>
static void widenIndices_(NDArray& index, std::vector<LongType>* out) {
  const I* buf = index.bufferAsT<I>();
  const LongType stride = vectorStride(index);
  const LongType length = index.lengthOf();
  out->resize(static_cast<size_t>(length));
  for (LongType k = 0; k < length; ++k) (*out)[static_cast<size_t>(k)] = static_cast<LongType>(buf[k * stride]);
}

// Zero-copy pointer when already dense unit-stride INT64; otherwise widens into `scratch`.
static const LongType* resolveIndices(NDArray& index, std::vector<LongType>& scratch) {
  if (index.dataType() == DataType::INT64 && vectorStride(index) == 1) {
    return index.bufferAsT<LongType>();
  }
  BUILD_SINGLE_SELECTOR(index.dataType(), widenIndices_, (index, &scratch), SD_INTEGER_TYPES);
  return scratch.data();
}

// The AccT results of a fold written into `out` in its own type Z: element p of the row-major [length / n, n] results
// lands at out (p / n, p % n) through out's own strides (rank 1: n = 1).
template <typename Z, typename A>
static void storeAccumulatedAs_(const std::vector<A>& acc, NDArray& out, LongType n) {
  Z* buf = out.bufferAsT<Z>();
  const LongType stride0 = out.rankOf() >= 1 && out.lengthOf() > 0 ? out.stridesOf()[0] : 1;
  const LongType stride1 = out.rankOf() >= 2 && out.lengthOf() > 0 ? out.stridesOf()[1] : 0;
  const LongType length = static_cast<LongType>(acc.size());
  const A* src = acc.data();
  const bool dense1D = (n == 1 && stride0 == 1);
  const bool dense2D = (n > 1 && stride1 == 1 && stride0 == n);
  if (dense1D || dense2D) {
    if constexpr (std::is_same<Z, A>::value) {
      std::memcpy(buf, src, static_cast<size_t>(length) * sizeof(Z));
    } else {
      sparseBlasRunSpinOrParallel_(length, length, [=](LongType start, LongType stop) {
        for (LongType p = start; p < stop; ++p) buf[p] = static_cast<Z>(src[p]);
      });
    }
    return;
  }
  const LongType numRows = length / n;
  sparseBlasRunSpinOrParallel_(numRows, length * 2, [=](LongType start, LongType stop) {
    for (LongType r = start; r < stop; ++r) {
      Z* dstRow = buf + r * stride0;
      const A* srcRow = src + r * n;
      for (LongType j = 0; j < n; ++j) {
        dstRow[j * stride1] = static_cast<Z>(srcRow[j]);
      }
    }
  });
}

template <typename A>
static void storeAccumulated(const std::vector<A>& acc, NDArray& out, LongType n) {
  BUILD_SINGLE_SELECTOR(out.dataType(), storeAccumulatedAs_, (acc, out, n), SD_FLOAT_TYPES);
}

// ---------------------------------------------------------------------------
// csr_spmv — CPU
// y = A * x  (transposeA=0)  or  y = A^T * x  (transposeA=1)
// ---------------------------------------------------------------------------
template <typename X, typename Y>
static void csrSpMV_(NDArray& values, NDArray& colIdx, NDArray& rowPtr,
                     NDArray& x, NDArray& y,
                     sd::LongType rows, sd::LongType cols, int transposeA) {
  using AccT = kernelspec::DoubleOrFloat32AccT<X, Y>;
  const LongType yLength = y.lengthOf();
  if (yLength == 0) return;

  std::vector<LongType> ciScratch, rpScratch;
  const LongType* ci = resolveIndices(colIdx, ciScratch);
  const LongType* rp = resolveIndices(rowPtr, rpScratch);
  const auto* vBuf = values.bufferAsT<X>();
  const auto* xBuf = x.bufferAsT<Y>();
  const LongType vStride  = vectorStride(values);
  const LongType xStride0 = vectorStride(x);
  const LongType nnz = values.lengthOf();

  std::vector<AccT> acc(static_cast<size_t>(yLength), static_cast<AccT>(0));
  AccT* accPtr = acc.data();
  if (transposeA == 0) {
    const bool unitVX = (vStride == 1 && xStride0 == 1);
    sparseBlasRunSpinOrParallel_(rows, std::max<LongType>(rows, nnz * 2), [=](LongType start, LongType stop) {
      for (LongType i = start; i < stop; ++i) {
        AccT sum = static_cast<AccT>(0);
        const LongType kEnd = rp[i + 1];
        if (unitVX) {
          for (LongType k = rp[i]; k < kEnd; ++k) {
            sum += static_cast<AccT>(vBuf[k]) * static_cast<AccT>(xBuf[ci[k]]);
          }
        } else {
          for (LongType k = rp[i]; k < kEnd; ++k) {
            sum += static_cast<AccT>(vBuf[k * vStride]) * static_cast<AccT>(xBuf[ci[k] * xStride0]);
          }
        }
        accPtr[i] = sum;
      }
    });
  } else {
    // y = A^T * x: sequential in ascending row i & k for exact scatter accumulation order.
    if (vStride == 1 && xStride0 == 1) {
      for (LongType i = 0; i < rows; ++i) {
        const AccT xi = static_cast<AccT>(xBuf[i]);
        const LongType kEnd = rp[i + 1];
        for (LongType k = rp[i]; k < kEnd; ++k) {
          accPtr[ci[k]] += static_cast<AccT>(vBuf[k]) * xi;
        }
      }
    } else {
      for (LongType i = 0; i < rows; ++i) {
        const AccT xi = static_cast<AccT>(xBuf[i * xStride0]);
        const LongType kEnd = rp[i + 1];
        for (LongType k = rp[i]; k < kEnd; ++k) {
          accPtr[ci[k]] += static_cast<AccT>(vBuf[k * vStride]) * xi;
        }
      }
    }
  }
  storeAccumulated(acc, y, 1);
}

void csr_spmv(NDArray& values, NDArray& colIdx, NDArray& rowPtr,
              NDArray& x, NDArray& y,
              sd::LongType rows, sd::LongType cols, int transposeA) {
  NDArray::preparePrimaryUse({&y}, {&values, &colIdx, &rowPtr, &x});

  BUILD_DOUBLE_SELECTOR(values.dataType(), x.dataType(), csrSpMV_,
                        (values, colIdx, rowPtr, x, y, rows, cols, transposeA),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES);

  NDArray::registerPrimaryUse({&y}, {&values, &colIdx, &rowPtr, &x});
}

// ---------------------------------------------------------------------------
// csr_spmm — CPU
// C = A * B  (transposeA=0)  or  C = A^T * B  (transposeA=1)
// A CSR [rows, cols], B dense [cols, n] (or [rows, n] when transposed)
// ---------------------------------------------------------------------------
template <typename X, typename Y>
static void csrSpMM_(NDArray& values, NDArray& colIdx, NDArray& rowPtr,
                     NDArray& B, NDArray& C,
                     sd::LongType rows, sd::LongType cols, int transposeA) {
  using AccT = kernelspec::DoubleOrFloat32AccT<X, Y>;
  const LongType n = B.sizeAt(1);
  const LongType cLength = C.lengthOf();
  if (cLength == 0 || n == 0) return;

  std::vector<LongType> ciScratch, rpScratch;
  const LongType* ci = resolveIndices(colIdx, ciScratch);
  const LongType* rp = resolveIndices(rowPtr, rpScratch);
  const auto* vBuf = values.bufferAsT<X>();
  const auto* bBuf = B.bufferAsT<Y>();
  const LongType vStride  = vectorStride(values);
  const LongType bStride0 = B.stridesOf()[0];
  const LongType bStride1 = B.stridesOf()[1];
  const LongType nnz = values.lengthOf();
  const bool bUnitCol = (bStride1 == 1);

  std::vector<AccT> acc(static_cast<size_t>(cLength), static_cast<AccT>(0));
  AccT* accPtr = acc.data();
  if (transposeA == 0) {
    // k outer, j inner: exact ascending-k order per C[i, j] (0-ULP bit-identical!) with unit-stride B[col, j] SIMD.
    sparseBlasRunSpinOrParallel_(rows, std::max<LongType>(rows * n, nnz * n * 2), [=](LongType start, LongType stop) {
      for (LongType i = start; i < stop; ++i) {
        AccT* cRow = accPtr + i * n;
        const LongType kEnd = rp[i + 1];
        if (bUnitCol) {
          for (LongType k = rp[i]; k < kEnd; ++k) {
            const AccT v = static_cast<AccT>(vBuf[k * vStride]);
            const Y* bRow = bBuf + ci[k] * bStride0;
            PRAGMA_OMP_SIMD
            for (LongType j = 0; j < n; ++j) {
              cRow[j] += v * static_cast<AccT>(bRow[j]);
            }
          }
        } else {
          for (LongType k = rp[i]; k < kEnd; ++k) {
            const AccT v = static_cast<AccT>(vBuf[k * vStride]);
            const Y* bRow = bBuf + ci[k] * bStride0;
            for (LongType j = 0; j < n; ++j) {
              cRow[j] += v * static_cast<AccT>(bRow[j * bStride1]);
            }
          }
        }
      }
    });
  } else {
    // C = A^T * B: sequential over (i, k) for exact ascending-k scatter accumulation, SIMD along j.
    for (LongType i = 0; i < rows; ++i) {
      const Y* bRow = bBuf + i * bStride0;
      const LongType kEnd = rp[i + 1];
      for (LongType k = rp[i]; k < kEnd; ++k) {
        AccT* cRow = accPtr + ci[k] * n;
        const AccT v = static_cast<AccT>(vBuf[k * vStride]);
        if (bUnitCol) {
          PRAGMA_OMP_SIMD
          for (LongType j = 0; j < n; ++j) {
            cRow[j] += v * static_cast<AccT>(bRow[j]);
          }
        } else {
          for (LongType j = 0; j < n; ++j) {
            cRow[j] += v * static_cast<AccT>(bRow[j * bStride1]);
          }
        }
      }
    }
  }
  storeAccumulated(acc, C, n);
}

void csr_spmm(NDArray& values, NDArray& colIdx, NDArray& rowPtr,
              NDArray& B, NDArray& C,
              sd::LongType rows, sd::LongType cols, int transposeA) {
  NDArray::preparePrimaryUse({&C}, {&values, &colIdx, &rowPtr, &B});

  BUILD_DOUBLE_SELECTOR(values.dataType(), B.dataType(), csrSpMM_,
                        (values, colIdx, rowPtr, B, C, rows, cols, transposeA),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES);

  NDArray::registerPrimaryUse({&C}, {&values, &colIdx, &rowPtr, &B});
}

// ---------------------------------------------------------------------------
// sddmm — CPU
// outValues[k] = sum_l D1[i, l] * D2[j, l]
// where i = row of nonzero k,  j = colIdx[k]
// ---------------------------------------------------------------------------
template <typename X, typename Y>
static void sddmm_(NDArray& rowPtr, NDArray& colIdx,
                   NDArray& D1, NDArray& D2, NDArray& outValues,
                   sd::LongType rows) {
  using AccT = kernelspec::DoubleOrFloat32AccT<X, Y>;
  const LongType nnz = outValues.lengthOf();
  if (nnz == 0) return;

  std::vector<LongType> rpScratch, ciScratch;
  const LongType* rp = resolveIndices(rowPtr, rpScratch);
  const LongType* ci = resolveIndices(colIdx, ciScratch);
  const LongType p = D1.sizeAt(1);
  const auto* d1Buf = D1.bufferAsT<X>();
  const auto* d2Buf = D2.bufferAsT<Y>();
  const LongType d1Stride0 = D1.stridesOf()[0];
  const LongType d1Stride1 = D1.stridesOf()[1];
  const LongType d2Stride0 = D2.stridesOf()[0];
  const LongType d2Stride1 = D2.stridesOf()[1];
  const bool unitInner = (d1Stride1 == 1 && d2Stride1 == 1);

  std::vector<AccT> acc(static_cast<size_t>(nnz), static_cast<AccT>(0));
  AccT* accPtr = acc.data();
  sparseBlasRunSpinOrParallel_(rows, std::max<LongType>(rows, nnz * p * 2), [=](LongType start, LongType stop) {
    for (LongType i = start; i < stop; ++i) {
      const X* d1Row = d1Buf + i * d1Stride0;
      const LongType kEnd = rp[i + 1];
      for (LongType k = rp[i]; k < kEnd; ++k) {
        const Y* d2Row = d2Buf + ci[k] * d2Stride0;
        AccT sum = static_cast<AccT>(0);
        if (unitInner) {
          for (LongType l = 0; l < p; ++l) {
            sum += static_cast<AccT>(d1Row[l]) * static_cast<AccT>(d2Row[l]);
          }
        } else {
          for (LongType l = 0; l < p; ++l) {
            sum += static_cast<AccT>(d1Row[l * d1Stride1]) * static_cast<AccT>(d2Row[l * d2Stride1]);
          }
        }
        accPtr[k] = sum;
      }
    }
  });
  storeAccumulated(acc, outValues, 1);
}

void sddmm(NDArray& rowPtr, NDArray& colIdx,
           NDArray& D1, NDArray& D2, NDArray& outValues,
           sd::LongType rows, sd::LongType cols) {
  NDArray::preparePrimaryUse({&outValues}, {&rowPtr, &colIdx, &D1, &D2});

  BUILD_DOUBLE_SELECTOR(D1.dataType(), D2.dataType(), sddmm_,
                        (rowPtr, colIdx, D1, D2, outValues, rows),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES);

  NDArray::registerPrimaryUse({&outValues}, {&rowPtr, &colIdx, &D1, &D2});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
