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
#include <ops/declarable/helpers/sparse_bsr.h>
#include <system/Environment.h>
#include <system/op_boilerplate.h>

#include <algorithm>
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

static void bsrRunSpinOrParallelImpl_(LongType workItems, LongType totalOps,
                                      void (*fn)(void*, LongType, LongType), void* ctx) {
  if (workItems <= 0) return;
  if (workItems <= 1 || totalOps <= 8192) {
    fn(ctx, 0, workItems);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  struct SpinCtx {
    void (*fn)(void*, LongType, LongType);
    void* ctx;
    LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->total / c->workers;
    const LongType rem = c->total % c->workers;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) c->fn(c->ctx, st, en);
  };
  if (totalOps <= 131072) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 8192)}));
    if (workers > 1) {
      SpinCtx sctx{fn, ctx, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &sctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 32768)}));
    if (workers > 1) {
      SpinCtx sctx{fn, ctx, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &sctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(ctx, start, stop); };
  samediff::Threads::parallel_for(work, 0, workItems, 1, std::min<LongType>(workItems, physMax));
}

template <typename Fn>
static inline void bsrRunSpinOrParallel_(LongType workItems, LongType totalOps, Fn&& fn) {
  using FnT = typename std::remove_reference<Fn>::type;
  bsrRunSpinOrParallelImpl_(
      workItems, totalOps,
      +[](void* raw, LongType start, LongType stop) { (*static_cast<FnT*>(raw))(start, stop); }, &fn);
}

// ── csr_to_bsr CPU ──────────────────────────────────────────────────────────
// Algorithm:
//   1. Scan CSR row-by-row; per block-row bi track which block-cols bj appear.
//   2. Build bsrRowPtr via prefix sum over non-empty block counts.
//   3. Fill bsrColIdx (sorted by bj within each block-row).
//   4. Scatter each CSR entry into the correct slot of bsrValues.

template <typename X, typename I>
static void csrToBsr_(NDArray& csrValues, NDArray& csrColIdx, NDArray& csrRowPtr,
                      NDArray& bsrValues, NDArray& bsrColIdx, NDArray& bsrRowPtr,
                      LongType rows, LongType cols, LongType blockDim) {
  const LongType mb   = rows / blockDim;
  const LongType nb   = cols / blockDim;
  const LongType bd   = blockDim;
  const LongType nnzb = bsrColIdx.lengthOf();  // pre-computed by DECLARE_SHAPE_FN

  const auto* vBuf  = csrValues.bufferAsT<X>();
  const auto* ciBuf = csrColIdx.bufferAsT<I>();
  const auto* rpBuf = csrRowPtr.bufferAsT<I>();

  auto* bvBuf  = bsrValues.bufferAsT<X>();
  auto* bciOut = bsrColIdx.bufferAsT<int32_t>();
  auto* brpOut = bsrRowPtr.bufferAsT<int32_t>();

  // Zero bsrValues (outputs may not be pre-zeroed for non-NULLIFIED outputs)
  const LongType totalVals = nnzb * bd * bd;
  if (totalVals > 0) {
    bsrRunSpinOrParallel_(totalVals, totalVals, [=](LongType start, LongType stop) {
      std::fill_n(bvBuf + start, static_cast<size_t>(stop - start), static_cast<X>(0));
    });
  }

  // ── Step 1: for each block-row, collect sorted list of non-empty block-cols ──
  // Visited sentinel: visited[bj] == bi means bj was already seen for block-row bi.
  // Since bi is strictly increasing from 0 .. mb-1, initializing to -1 suffices.
  std::vector<LongType> visited(static_cast<size_t>(nb), static_cast<LongType>(-1));
  std::vector<std::vector<int32_t>> bjPerRow(static_cast<size_t>(mb));

  brpOut[0] = 0;
  for (LongType bi = 0; bi < mb; ++bi) {
    for (LongType r = bi * bd; r < (bi + 1) * bd; ++r) {
      const I start = rpBuf[r];
      const I end   = rpBuf[r + 1];
      for (I k = start; k < end; ++k) {
        const LongType bj = static_cast<LongType>(ciBuf[k]) / bd;
        if (visited[static_cast<size_t>(bj)] != bi) {
          visited[static_cast<size_t>(bj)] = bi;
          bjPerRow[static_cast<size_t>(bi)].push_back(static_cast<int32_t>(bj));
        }
      }
    }
    std::sort(bjPerRow[static_cast<size_t>(bi)].begin(),
              bjPerRow[static_cast<size_t>(bi)].end());
    brpOut[bi + 1] =
        brpOut[bi] + static_cast<int32_t>(bjPerRow[static_cast<size_t>(bi)].size());
  }

  // ── Step 2: fill bsrColIdx ──
  LongType blkOffset = 0;
  for (LongType bi = 0; bi < mb; ++bi) {
    for (int32_t bj : bjPerRow[static_cast<size_t>(bi)]) {
      bciOut[blkOffset++] = bj;
    }
  }

  // ── Step 3: scatter CSR entries into bsrValues (disjoint block ranges per bi) ──
  const LongType csrNnz = csrValues.lengthOf();
  bsrRunSpinOrParallel_(mb, std::max<LongType>(mb, csrNnz * 4), [&](LongType biStart, LongType biStop) {
    for (LongType bi = biStart; bi < biStop; ++bi) {
      const auto& bjList      = bjPerRow[static_cast<size_t>(bi)];
      const int32_t blockBase = brpOut[bi];

      for (LongType r = bi * bd; r < (bi + 1) * bd; ++r) {
        const I start = rpBuf[r];
        const I end   = rpBuf[r + 1];
        const LongType ri = r - bi * bd;  // row within block (0..bd-1)

        for (I k = start; k < end; ++k) {
          const LongType c  = static_cast<LongType>(ciBuf[k]);
          const LongType bj = c / bd;
          const LongType ci = c % bd;  // col within block (0..bd-1)

          auto it = std::lower_bound(bjList.begin(), bjList.end(), static_cast<int32_t>(bj));
          const LongType posInRow = it - bjList.begin();
          const LongType blkIdx   = blockBase + posInRow;

          bvBuf[blkIdx * bd * bd + ri * bd + ci] = vBuf[k];
        }
      }
    }
  });
}

void csr_to_bsr(NDArray& csrValues, NDArray& csrColIdx, NDArray& csrRowPtr,
                NDArray& bsrValues, NDArray& bsrColIdx, NDArray& bsrRowPtr,
                LongType rows, LongType cols, LongType blockDim) {
  NDArray::preparePrimaryUse({&bsrValues, &bsrColIdx, &bsrRowPtr},
                             {&csrValues, &csrColIdx, &csrRowPtr});

  BUILD_DOUBLE_SELECTOR(csrValues.dataType(), csrColIdx.dataType(), csrToBsr_,
                        (csrValues, csrColIdx, csrRowPtr, bsrValues, bsrColIdx, bsrRowPtr, rows,
                         cols, blockDim),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerPrimaryUse({&bsrValues, &bsrColIdx, &bsrRowPtr},
                              {&csrValues, &csrColIdx, &csrRowPtr});
}

// ── bsr_to_dense CPU ─────────────────────────────────────────────────────────

template <typename X, typename I>
static void bsrToDense_(NDArray& bsrValues, NDArray& bsrColIdx, NDArray& bsrRowPtr,
                        NDArray& output, LongType rows, LongType cols, LongType blockDim) {
  const LongType mb = rows / blockDim;
  const LongType bd = blockDim;

  const auto* bvBuf = bsrValues.bufferAsT<X>();
  const auto* bciB  = bsrColIdx.bufferAsT<I>();
  const auto* brpB  = bsrRowPtr.bufferAsT<I>();

  auto*       oBuf  = output.bufferAsT<X>();
  const auto* oStr  = output.stridesOf();
  const LongType os0 = oStr[0];
  const LongType os1 = oStr[1];
  const LongType nnzb = bsrColIdx.lengthOf();
  const bool unitCol = (os1 == 1);

  bsrRunSpinOrParallel_(mb, std::max<LongType>(mb, nnzb * bd * bd), [=](LongType biStart, LongType biStop) {
    for (LongType bi = biStart; bi < biStop; ++bi) {
      const I blkStart = brpB[bi];
      const I blkEnd   = brpB[bi + 1];
      for (I blk = blkStart; blk < blkEnd; ++blk) {
        const LongType bj      = static_cast<LongType>(bciB[blk]);
        const LongType blkBase = static_cast<LongType>(blk) * bd * bd;
        if (unitCol) {
          for (LongType r = 0; r < bd; ++r) {
            const LongType row = bi * bd + r;
            std::copy_n(bvBuf + blkBase + r * bd, static_cast<size_t>(bd), oBuf + row * os0 + bj * bd);
          }
        } else {
          for (LongType r = 0; r < bd; ++r) {
            const LongType row = bi * bd + r;
            X* dstRow = oBuf + row * os0;
            const X* srcRow = bvBuf + blkBase + r * bd;
            for (LongType c = 0; c < bd; ++c) {
              dstRow[(bj * bd + c) * os1] = srcRow[c];
            }
          }
        }
      }
    }
  });
}

void bsr_to_dense(NDArray& bsrValues, NDArray& bsrColIdx, NDArray& bsrRowPtr,
                  NDArray& output, LongType rows, LongType cols, LongType blockDim) {
  NDArray::preparePrimaryUse({&output}, {&bsrValues, &bsrColIdx, &bsrRowPtr});

  BUILD_DOUBLE_SELECTOR(bsrValues.dataType(), bsrColIdx.dataType(), bsrToDense_,
                        (bsrValues, bsrColIdx, bsrRowPtr, output, rows, cols, blockDim),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerPrimaryUse({&output}, {&bsrValues, &bsrColIdx, &bsrRowPtr});
}

// ── bsr_spmm CPU ─────────────────────────────────────────────────────────────
// C[rows, n] = A_bsr[rows, cols] * B[cols, n]
// For each block-row bi, for each non-empty block at (bi, bj):
//   C[bi*bd:(bi+1)*bd, :] += blockMat[bd, bd] * B[bj*bd:(bj+1)*bd, :]

template <typename X, typename I>
static void bsrSpmm_(NDArray& bsrValues, NDArray& bsrColIdx, NDArray& bsrRowPtr,
                     NDArray& B, NDArray& C,
                     LongType rows, LongType cols, LongType blockDim) {
  using AccT = kernelspec::DoubleOrFloat32AccT<X>;
  const LongType mb = rows / blockDim;
  const LongType bd = blockDim;
  const LongType n  = B.sizeAt(1);
  if (rows <= 0 || n <= 0) return;

  const auto* bvBuf = bsrValues.bufferAsT<X>();
  const auto* bciB  = bsrColIdx.bufferAsT<I>();
  const auto* brpB  = bsrRowPtr.bufferAsT<I>();
  const auto* bBuf  = B.bufferAsT<X>();
  auto*       cBuf  = C.bufferAsT<X>();

  const LongType bStride0 = B.stridesOf()[0];
  const LongType bStride1 = B.stridesOf()[1];
  const LongType cStride0 = C.stridesOf()[0];
  const LongType cStride1 = C.stridesOf()[1];
  const LongType nnzb     = bsrColIdx.lengthOf();
  const bool bUnitCol     = (bStride1 == 1);
  const bool cUnitCol     = (cStride1 == 1);

  // Parallel across block-rows bi (disjoint rows of C), L1-tiled along columns j (J_TILE=256)
  // with c-outer j-inner SIMD. Accumulates each block's inner dot over c in blkDot[jj] then
  // adds blkDot[jj] into cTile[jj] in ascending blk order (0-ULP identical to kBsrSpmmGraph)
  // with zero full-matrix heap allocation.
  const LongType totalOps = std::max<LongType>(rows * n, nnzb * bd * bd * n * 2);
  bsrRunSpinOrParallel_(mb, totalOps, [=](LongType biStart, LongType biStop) {
    constexpr LongType J_TILE = 256;
    AccT cTile[J_TILE];
    AccT blkDot[J_TILE];

    for (LongType bi = biStart; bi < biStop; ++bi) {
      const I blkStart = brpB[bi];
      const I blkEnd   = brpB[bi + 1];

      for (LongType r = 0; r < bd; ++r) {
        const LongType rowC = bi * bd + r;
        X* cRow = cBuf + rowC * cStride0;

        for (LongType j0 = 0; j0 < n; j0 += J_TILE) {
          const LongType tLen = std::min<LongType>(J_TILE, n - j0);
          for (LongType jj = 0; jj < tLen; ++jj) cTile[jj] = static_cast<AccT>(0);

          for (I blk = blkStart; blk < blkEnd; ++blk) {
            const LongType bj      = static_cast<LongType>(bciB[blk]);
            const LongType blkBase = static_cast<LongType>(blk) * bd * bd + r * bd;

            for (LongType jj = 0; jj < tLen; ++jj) blkDot[jj] = static_cast<AccT>(0);

            if (bUnitCol) {
              for (LongType c = 0; c < bd; ++c) {
                const AccT aVal = static_cast<AccT>(bvBuf[blkBase + c]);
                const X* bRow   = bBuf + (bj * bd + c) * bStride0 + j0;
                PRAGMA_OMP_SIMD
                for (LongType jj = 0; jj < tLen; ++jj) {
                  blkDot[jj] += aVal * static_cast<AccT>(bRow[jj]);
                }
              }
            } else {
              for (LongType c = 0; c < bd; ++c) {
                const AccT aVal = static_cast<AccT>(bvBuf[blkBase + c]);
                const X* bRow   = bBuf + (bj * bd + c) * bStride0 + j0 * bStride1;
                for (LongType jj = 0; jj < tLen; ++jj) {
                  blkDot[jj] += aVal * static_cast<AccT>(bRow[jj * bStride1]);
                }
              }
            }

            PRAGMA_OMP_SIMD
            for (LongType jj = 0; jj < tLen; ++jj) {
              cTile[jj] += blkDot[jj];
            }
          }

          if (cUnitCol) {
            X* dst = cRow + j0;
            PRAGMA_OMP_SIMD
            for (LongType jj = 0; jj < tLen; ++jj) {
              dst[jj] = static_cast<X>(cTile[jj]);
            }
          } else {
            X* dst = cRow + j0 * cStride1;
            for (LongType jj = 0; jj < tLen; ++jj) {
              dst[jj * cStride1] = static_cast<X>(cTile[jj]);
            }
          }
        }
      }
    }
  });
}

void bsr_spmm(NDArray& bsrValues, NDArray& bsrColIdx, NDArray& bsrRowPtr,
              NDArray& B, NDArray& C,
              LongType rows, LongType cols, LongType blockDim) {
  NDArray::preparePrimaryUse({&C}, {&bsrValues, &bsrColIdx, &bsrRowPtr, &B});

  BUILD_DOUBLE_SELECTOR(bsrValues.dataType(), bsrColIdx.dataType(), bsrSpmm_,
                        (bsrValues, bsrColIdx, bsrRowPtr, B, C, rows, cols, blockDim),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerPrimaryUse({&C}, {&bsrValues, &bsrColIdx, &bsrRowPtr, &B});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
