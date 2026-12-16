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
// csr_diag_mm — CPU implementation.
//
// Outer loop over rows i; inner loop over entries e in row i's span.
// For each entry e at column j = aColIdx[e]:
//   outValues[e] = dl[i] * aValues[e] * dr[j]
//
// Complexity: O(nnz).  No allocations beyond the output buffer.
//

#include <execution/Threads.h>
#include <ops/declarable/helpers/sparse_diag_mm.h>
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

static void diagMmRunSpinOrParallelImpl_(LongType workItems, LongType totalOps,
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
static inline void diagMmRunSpinOrParallel_(LongType workItems, LongType totalOps, Fn&& fn) {
  using FnT = typename std::remove_reference<Fn>::type;
  diagMmRunSpinOrParallelImpl_(
      workItems, totalOps,
      +[](void* raw, LongType start, LongType stop) { (*static_cast<FnT*>(raw))(start, stop); }, &fn);
}

template <typename X, typename I>
static void csrDiagMm_(NDArray& aValues, NDArray& aColIdx, NDArray& aRowPtr,
                        NDArray& dl,      NDArray& dr,
                        NDArray& outValues,
                        sd::LongType rows, sd::LongType /*cols*/) {
  const X* avBuf = aValues.bufferAsT<X>();
  const I* ciBuf = aColIdx.bufferAsT<I>();
  const I* rpBuf = aRowPtr.bufferAsT<I>();
  const X* dlBuf = dl.bufferAsT<X>();
  const X* drBuf = dr.bufferAsT<X>();
  X*       oBuf  = outValues.bufferAsT<X>();

  const LongType nnz = aValues.lengthOf();
  diagMmRunSpinOrParallel_(rows, std::max<LongType>(rows, nnz * 2), [=](LongType rStart, LongType rStop) {
    for (sd::LongType i = rStart; i < rStop; ++i) {
      const I eStart = rpBuf[i];
      const I eEnd   = rpBuf[i + 1];
      const X dli    = dlBuf[i];

      for (I e = eStart; e < eEnd; ++e) {
        const I j = ciBuf[e];
        oBuf[e] = dli * avBuf[e] * drBuf[j];
      }
    }
  });
}

void csr_diag_mm(NDArray& aValues, NDArray& aColIdx, NDArray& aRowPtr,
                 NDArray& dl,      NDArray& dr,
                 NDArray& outValues,
                 sd::LongType rows, sd::LongType cols) {
  NDArray::preparePrimaryUse({&outValues},
                             {&aValues, &aColIdx, &aRowPtr, &dl, &dr});

  BUILD_DOUBLE_SELECTOR(aValues.dataType(), aColIdx.dataType(), csrDiagMm_,
                        (aValues, aColIdx, aRowPtr, dl, dr, outValues, rows, cols),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerPrimaryUse({&outValues},
                              {&aValues, &aColIdx, &aRowPtr, &dl, &dr});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
