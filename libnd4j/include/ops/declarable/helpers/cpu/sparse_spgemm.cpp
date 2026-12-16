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
// CSR SpGEMM — CPU implementation using Gustavson's row-by-row algorithm.
//
// For each row i of A:
//   1. Scatter: for each (ka, kb) pair from A-row i and B-rows, accumulate
//      into a dense vector accum[n] and record touched columns.
//   2. Sort touched columns (ascending) to produce row-sorted CSR output.
//   3. Write cRowPtr, cColIdx, cValues.
//   4. Reset accum and mask for touched entries only (O(nnz_row) reset).
//
// Template parameters:
//   X  — float dtype (aValues, bValues, cValues)
//   I  — index dtype of the input structure arrays (aColIdx, aRowPtr,
//         bColIdx, bRowPtr);  INT32 or INT64.
//
// The output cColIdx and cRowPtr are ALWAYS written as int32_t, matching the
// INT32 shapes produced by DECLARE_SHAPE_FN.
//

#include <execution/Threads.h>
#include <ops/declarable/helpers/sparse_spgemm.h>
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

static void spgemmRunSpinOrParallelImpl_(LongType workItems, LongType totalOps,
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
static inline void spgemmRunSpinOrParallel_(LongType workItems, LongType totalOps, Fn&& fn) {
  using FnT = typename std::remove_reference<Fn>::type;
  spgemmRunSpinOrParallelImpl_(
      workItems, totalOps,
      +[](void* raw, LongType start, LongType stop) { (*static_cast<FnT*>(raw))(start, stop); }, &fn);
}

template <typename X, typename I>
static void csrSpGEMM_(NDArray& aValues, NDArray& aColIdx, NDArray& aRowPtr,
                       NDArray& bValues, NDArray& bColIdx, NDArray& bRowPtr,
                       NDArray& cValues, NDArray& cColIdx, NDArray& cRowPtr,
                       sd::LongType m, sd::LongType /*k*/, sd::LongType n) {
  const auto* avBuf  = aValues.bufferAsT<X>();
  const auto* aciBuf = aColIdx.bufferAsT<I>();
  const auto* arpBuf = aRowPtr.bufferAsT<I>();
  const auto* bvBuf  = bValues.bufferAsT<X>();
  const auto* bciBuf = bColIdx.bufferAsT<I>();
  const auto* brpBuf = bRowPtr.bufferAsT<I>();

  // Outputs: cValues is X, but cColIdx/cRowPtr are always INT32
  auto*  cvBuf  = cValues.bufferAsT<X>();
  auto*  cciOut = cColIdx.bufferAsT<int32_t>();
  auto*  crpOut = cRowPtr.bufferAsT<int32_t>();

  crpOut[0] = 0;
  if (m <= 0) return;

  const LongType aNnz = aValues.lengthOf();
  const LongType bNnz = bValues.lengthOf();
  const LongType workEst = std::max<LongType>(aNnz, bNnz) * 4;

  // Two-phase parallel Gustavson when matrix has enough rows/work and per-worker workspace is bounded.
  if (m >= 64 && n > 0 && n <= 262144 && workEst >= 16384) {
    std::vector<int32_t> rowCounts(static_cast<size_t>(m), 0);
    // Phase 1 (symbolic): count distinct columns per row in parallel using per-worker epoch mask.
    spgemmRunSpinOrParallel_(m, workEst, [&](LongType rStart, LongType rStop) {
      std::vector<LongType> mask(static_cast<size_t>(n), static_cast<LongType>(-1));
      for (LongType i = rStart; i < rStop; ++i) {
        const I aStart = arpBuf[static_cast<size_t>(i)];
        const I aEnd   = arpBuf[static_cast<size_t>(i + 1)];
        int32_t cnt = 0;
        for (I ka = aStart; ka < aEnd; ++ka) {
          const I kcol = aciBuf[static_cast<size_t>(ka)];
          const I bStart = brpBuf[static_cast<size_t>(kcol)];
          const I bEnd   = brpBuf[static_cast<size_t>(kcol + 1)];
          for (I kb = bStart; kb < bEnd; ++kb) {
            const auto bCol = static_cast<LongType>(bciBuf[static_cast<size_t>(kb)]);
            if (mask[static_cast<size_t>(bCol)] != i) {
              mask[static_cast<size_t>(bCol)] = i;
              ++cnt;
            }
          }
        }
        rowCounts[static_cast<size_t>(i)] = cnt;
      }
    });

    for (LongType i = 0; i < m; ++i) {
      crpOut[static_cast<size_t>(i + 1)] = crpOut[static_cast<size_t>(i)] + rowCounts[static_cast<size_t>(i)];
    }

    // Phase 2 (numeric): scatter, sort, and flush directly into disjoint row ranges of cValues/cColIdx.
    spgemmRunSpinOrParallel_(m, workEst * 2, [&](LongType rStart, LongType rStop) {
      std::vector<X>        accum(static_cast<size_t>(n));
      std::vector<LongType> mask(static_cast<size_t>(n), static_cast<LongType>(-1));
      std::vector<LongType> touched;
      for (LongType i = rStart; i < rStop; ++i) {
        touched.clear();
        const I aStart = arpBuf[static_cast<size_t>(i)];
        const I aEnd   = arpBuf[static_cast<size_t>(i + 1)];
        for (I ka = aStart; ka < aEnd; ++ka) {
          const I kcol = aciBuf[static_cast<size_t>(ka)];
          const X aVal = avBuf[static_cast<size_t>(ka)];
          const I bStart = brpBuf[static_cast<size_t>(kcol)];
          const I bEnd   = brpBuf[static_cast<size_t>(kcol + 1)];
          for (I kb = bStart; kb < bEnd; ++kb) {
            const auto bCol = static_cast<LongType>(bciBuf[static_cast<size_t>(kb)]);
            const X prod = aVal * bvBuf[static_cast<size_t>(kb)];
            if (mask[static_cast<size_t>(bCol)] != i) {
              mask[static_cast<size_t>(bCol)] = i;
              accum[static_cast<size_t>(bCol)] = static_cast<X>(0) + prod;
              touched.push_back(bCol);
            } else {
              accum[static_cast<size_t>(bCol)] += prod;
            }
          }
        }
        std::sort(touched.begin(), touched.end());
        LongType pos = static_cast<LongType>(crpOut[static_cast<size_t>(i)]);
        for (LongType c : touched) {
          cvBuf[static_cast<size_t>(pos)]  = accum[static_cast<size_t>(c)];
          cciOut[static_cast<size_t>(pos)] = static_cast<int32_t>(c);
          ++pos;
        }
      }
    });
    return;
  }

  // Single-pass Gustavson with epoch-stamped mask (no per-row mask/accum reset writes).
  std::vector<X>        accum(static_cast<size_t>(n));
  std::vector<LongType> mask(static_cast<size_t>(n), static_cast<LongType>(-1));
  std::vector<LongType> touched;

  LongType pos = 0;  // next write position in cValues / cColIdx

  for (LongType i = 0; i < m; ++i) {
    touched.clear();

    const I aStart = arpBuf[static_cast<size_t>(i)];
    const I aEnd   = arpBuf[static_cast<size_t>(i + 1)];

    for (I ka = aStart; ka < aEnd; ++ka) {
      const I  kcol  = aciBuf[static_cast<size_t>(ka)];
      const X  aVal  = avBuf[static_cast<size_t>(ka)];

      const I bStart = brpBuf[static_cast<size_t>(kcol)];
      const I bEnd   = brpBuf[static_cast<size_t>(kcol + 1)];

      for (I kb = bStart; kb < bEnd; ++kb) {
        const auto bCol = static_cast<LongType>(bciBuf[static_cast<size_t>(kb)]);
        const X prod = aVal * bvBuf[static_cast<size_t>(kb)];
        if (mask[static_cast<size_t>(bCol)] != i) {
          mask[static_cast<size_t>(bCol)] = i;  // mark visited for row i
          accum[static_cast<size_t>(bCol)] = static_cast<X>(0) + prod;
          touched.push_back(bCol);
        } else {
          accum[static_cast<size_t>(bCol)] += prod;
        }
      }
    }

    // Sort columns for CSR row-order convention
    std::sort(touched.begin(), touched.end());

    // Flush touched entries to output
    for (LongType c : touched) {
      cvBuf[static_cast<size_t>(pos)]  = accum[static_cast<size_t>(c)];
      cciOut[static_cast<size_t>(pos)] = static_cast<int32_t>(c);
      ++pos;
    }

    crpOut[static_cast<size_t>(i + 1)] = static_cast<int32_t>(pos);
  }
}

void csr_spgemm(NDArray& aValues, NDArray& aColIdx, NDArray& aRowPtr,
                NDArray& bValues, NDArray& bColIdx, NDArray& bRowPtr,
                NDArray& cValues, NDArray& cColIdx, NDArray& cRowPtr,
                sd::LongType m, sd::LongType k, sd::LongType n) {
  NDArray::preparePrimaryUse({&cValues, &cColIdx, &cRowPtr},
                             {&aValues, &aColIdx, &aRowPtr,
                              &bValues, &bColIdx, &bRowPtr});

  BUILD_DOUBLE_SELECTOR(aValues.dataType(), aColIdx.dataType(), csrSpGEMM_,
                        (aValues, aColIdx, aRowPtr,
                         bValues, bColIdx, bRowPtr,
                         cValues, cColIdx, cRowPtr,
                         m, k, n),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerPrimaryUse({&cValues, &cColIdx, &cRowPtr},
                              {&aValues, &aColIdx, &aRowPtr,
                               &bValues, &bColIdx, &bRowPtr});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
