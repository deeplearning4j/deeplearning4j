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
// CSR sparse-SDDMM — CPU implementation.
//
// For each target nonzero t (belonging to row p, column q = targetColIdx[t]),
// computes the inner product of the p-th row of L with the q-th row of M:
//
//   outValues[t] = sum_{c in BOTH L-row-p ∩ M-row-q} Lvalues[li] * Mvalues[mi]
//
// The intersection is found by a two-pointer merge of the two sorted CSR
// column-index ranges.  Complexity per nonzero: O(nnz_row_L + nnz_row_M).
// Total: O(tnnz * avg_row_nnz).
//
// Template parameters:
//   X — float dtype (Lvalues, Mvalues, outValues)
//   I — index dtype (all CSR structural arrays, must be the same)
//

#include <execution/Threads.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <ops/declarable/helpers/sparse_sddmm_sparse.h>
#include <system/Environment.h>
#include <system/op_boilerplate.h>

#include <algorithm>
#include <type_traits>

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
static void sddmmSparseRunSpinOrParallel_(LongType items, LongType totalWork, Fn&& fn) {
  if (items <= 0) return;
  if (items <= 1 || totalWork < 4096) {
    fn(0, items);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  if (physMax <= 1) {
    fn(0, items);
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
        {items, static_cast<LongType>(cap), std::max<LongType>(2, totalWork / 4096)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, items, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {items, static_cast<LongType>(cap), std::max<LongType>(2, totalWork / 16384)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, items, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, items, 1, std::min<LongType>(items, physMax));
}
}  // namespace

template <typename X, typename I>
static void csrSddmmSparse_(NDArray& targetRowPtr, NDArray& targetColIdx,
                             NDArray& Lvalues,      NDArray& LcolIdx, NDArray& LrowPtr,
                             NDArray& Mvalues,      NDArray& McolIdx, NDArray& MrowPtr,
                             NDArray& outValues,
                             sd::LongType P) {
  if (P <= 0) return;
  // Raw host buffers — all arrays are 1D and contiguous after preparePrimaryUse.
  const I* tRpBuf  = targetRowPtr.bufferAsT<I>();
  const I* tCiBuf  = targetColIdx.bufferAsT<I>();

  const X* lvBuf   = Lvalues.bufferAsT<X>();
  const I* lciBuf  = LcolIdx.bufferAsT<I>();
  const I* lrpBuf  = LrowPtr.bufferAsT<I>();

  const X* mvBuf   = Mvalues.bufferAsT<X>();
  const I* mciBuf  = McolIdx.bufferAsT<I>();
  const I* mrpBuf  = MrowPtr.bufferAsT<I>();

  X* oBuf = outValues.bufferAsT<X>();
  const sd::LongType tnnz = targetColIdx.lengthOf();
  const sd::LongType avgL = (P > 0) ? std::max<sd::LongType>(1, Lvalues.lengthOf() / P) : 1;

  // Parallel across target rows: each row owns disjoint target nonzeros [tRpBuf[p], tRpBuf[p+1]).
  sddmmSparseRunSpinOrParallel_(P, tnnz * std::max<sd::LongType>(4, avgL * 2), [=](LongType pStart, LongType pStop) {
    using AccT = kernelspec::DoubleOrFloat32AccT<X>;
    for (sd::LongType p = pStart; p < pStop; ++p) {
      const I tStart = tRpBuf[p];
      const I tEnd   = tRpBuf[p + 1];

      // L row p span.
      const I lStart = lrpBuf[p];
      const I lEnd   = lrpBuf[p + 1];

      // Inner loop: each target nonzero in row p.
      for (I t = tStart; t < tEnd; ++t) {
        const I q = tCiBuf[t];

        // M row q span.
        const I mStart = mrpBuf[q];
        const I mEnd   = mrpBuf[q + 1];

        // Two-pointer merge-intersect of the two sorted column-index ranges.
        AccT acc = static_cast<AccT>(0);
        I li = lStart;
        I mi = mStart;
        while (li < lEnd && mi < mEnd) {
          const I lc = lciBuf[li];
          const I mc = mciBuf[mi];
          if (lc == mc) {
            acc += static_cast<AccT>(lvBuf[li]) * static_cast<AccT>(mvBuf[mi]);
            ++li;
            ++mi;
          } else if (lc < mc) {
            ++li;
          } else {
            ++mi;
          }
        }
        oBuf[t] = static_cast<X>(acc);
      }
    }
  });
}

void csr_sddmm_sparse(NDArray& targetRowPtr, NDArray& targetColIdx,
                       NDArray& Lvalues,      NDArray& LcolIdx, NDArray& LrowPtr,
                       NDArray& Mvalues,      NDArray& McolIdx, NDArray& MrowPtr,
                       NDArray& outValues,
                       sd::LongType P, sd::LongType Q, sd::LongType R) {
  NDArray::preparePrimaryUse({&outValues},
                             {&targetRowPtr, &targetColIdx,
                              &Lvalues, &LcolIdx, &LrowPtr,
                              &Mvalues, &McolIdx, &MrowPtr});

  BUILD_DOUBLE_SELECTOR(Lvalues.dataType(), LcolIdx.dataType(), csrSddmmSparse_,
                        (targetRowPtr, targetColIdx,
                         Lvalues, LcolIdx, LrowPtr,
                         Mvalues, McolIdx, MrowPtr,
                         outValues, P),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerPrimaryUse({&outValues},
                              {&targetRowPtr, &targetColIdx,
                               &Lvalues, &LcolIdx, &LrowPtr,
                               &Mvalues, &McolIdx, &MrowPtr});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
