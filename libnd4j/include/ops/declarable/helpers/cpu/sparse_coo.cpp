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

#include <algorithm>
#include <type_traits>
#include <vector>

#include <execution/Threads.h>
#include <ops/declarable/helpers/sparse_coo.h>
#include <system/Environment.h>
#include <system/op_boilerplate.h>

namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

static void cooRunSpinOrParallelImpl_(LongType workItems, LongType totalOps,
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
static inline void cooRunSpinOrParallel_(LongType workItems, LongType totalOps, Fn&& fn) {
  using FnT = typename std::remove_reference<Fn>::type;
  cooRunSpinOrParallelImpl_(
      workItems, totalOps,
      +[](void* raw, LongType start, LongType stop) { (*static_cast<FnT*>(raw))(start, stop); }, &fn);
}

// ---------------------------------------------------------------------------
// denseToCoo — CPU
// ---------------------------------------------------------------------------
template <typename X>
static void denseToCoo_(NDArray* dense, NDArray* indices, NDArray* values, double threshold) {
  const auto rows = dense->sizeAt(0);
  const auto cols = dense->sizeAt(1);
  if (rows <= 0 || cols <= 0) return;
  const X    thr  = static_cast<X>(threshold);

  const auto* inStride = dense->stridesOf();
  const LongType s0    = inStride[0];
  const LongType s1    = inStride[1];
  const auto* iBuf     = dense->bufferAsT<X>();
  auto*       vBuf     = values->bufferAsT<X>();
  // indices has shape [nnz, 2] with row-major strides [2, 1]
  auto*       idxBuf   = indices->bufferAsT<sd::LongType>();
  const bool unitCol   = (s1 == 1);

  if (rows > 1 && rows * cols >= 16384) {
    std::vector<sd::LongType> rowCounts(static_cast<size_t>(rows), 0);
    cooRunSpinOrParallel_(rows, rows * cols, [&](LongType rStart, LongType rStop) {
      for (sd::LongType r = rStart; r < rStop; ++r) {
        const X* rowPtr = iBuf + r * s0;
        sd::LongType cnt = 0;
        if (unitCol) {
          for (sd::LongType c = 0; c < cols; ++c) {
            const X val    = rowPtr[c];
            const X absVal = val < static_cast<X>(0) ? -val : val;
            if (absVal > thr) ++cnt;
          }
        } else {
          for (sd::LongType c = 0; c < cols; ++c) {
            const X val    = rowPtr[c * s1];
            const X absVal = val < static_cast<X>(0) ? -val : val;
            if (absVal > thr) ++cnt;
          }
        }
        rowCounts[static_cast<size_t>(r)] = cnt;
      }
    });
    std::vector<sd::LongType> rowOffsets(static_cast<size_t>(rows + 1), 0);
    for (sd::LongType r = 0; r < rows; ++r) {
      rowOffsets[static_cast<size_t>(r + 1)] = rowOffsets[static_cast<size_t>(r)] + rowCounts[static_cast<size_t>(r)];
    }
    cooRunSpinOrParallel_(rows, rows * cols, [&](LongType rStart, LongType rStop) {
      for (sd::LongType r = rStart; r < rStop; ++r) {
        sd::LongType outPos = rowOffsets[static_cast<size_t>(r)];
        if (outPos == rowOffsets[static_cast<size_t>(r + 1)]) continue;
        const X* rowPtr = iBuf + r * s0;
        if (unitCol) {
          for (sd::LongType c = 0; c < cols; ++c) {
            const X val    = rowPtr[c];
            const X absVal = val < static_cast<X>(0) ? -val : val;
            if (absVal > thr) {
              idxBuf[outPos * 2 + 0] = r;
              idxBuf[outPos * 2 + 1] = c;
              vBuf[outPos]           = val;
              ++outPos;
            }
          }
        } else {
          for (sd::LongType c = 0; c < cols; ++c) {
            const X val    = rowPtr[c * s1];
            const X absVal = val < static_cast<X>(0) ? -val : val;
            if (absVal > thr) {
              idxBuf[outPos * 2 + 0] = r;
              idxBuf[outPos * 2 + 1] = c;
              vBuf[outPos]           = val;
              ++outPos;
            }
          }
        }
      }
    });
    return;
  }

  sd::LongType nnzCount = 0;
  for (sd::LongType r = 0; r < rows; ++r) {
    const X* rowPtr = iBuf + r * s0;
    if (unitCol) {
      for (sd::LongType c = 0; c < cols; ++c) {
        const X val    = rowPtr[c];
        const X absVal = val < static_cast<X>(0) ? -val : val;
        if (absVal > thr) {
          idxBuf[nnzCount * 2 + 0] = r;
          idxBuf[nnzCount * 2 + 1] = c;
          vBuf[nnzCount]            = val;
          ++nnzCount;
        }
      }
    } else {
      for (sd::LongType c = 0; c < cols; ++c) {
        const X val    = rowPtr[c * s1];
        const X absVal = val < static_cast<X>(0) ? -val : val;
        if (absVal > thr) {
          idxBuf[nnzCount * 2 + 0] = r;
          idxBuf[nnzCount * 2 + 1] = c;
          vBuf[nnzCount]            = val;
          ++nnzCount;
        }
      }
    }
  }
}

void denseToCoo(sd::LaunchContext* context, NDArray* dense, NDArray* indices, NDArray* values,
                double threshold) {
  NDArray::preparePrimaryUse({indices, values}, {dense});

  BUILD_SINGLE_SELECTOR(dense->dataType(), denseToCoo_,
                        (dense, indices, values, threshold),
                        SD_FLOAT_TYPES);

  NDArray::registerPrimaryUse({indices, values}, {dense});
}

// ---------------------------------------------------------------------------
// cooToCsr — CPU
// ---------------------------------------------------------------------------
template <typename X, typename I>
static void cooToCsr_(NDArray* cooIndices, NDArray* cooValues, NDArray* csrValues,
                      NDArray* colIdx, NDArray* rowPtr, sd::LongType rows) {
  const sd::LongType nnz = cooValues->lengthOf();

  const auto* idxBuf = cooIndices->bufferAsT<I>();
  const auto* vBuf   = cooValues->bufferAsT<X>();
  auto*       cvBuf  = csrValues->bufferAsT<X>();
  auto*       ciBuf  = colIdx->bufferAsT<int32_t>();
  auto*       rpBuf  = rowPtr->bufferAsT<int32_t>();

  // Collect (row, col, val) triples from COO inputs.
  // cooIndices has shape [nnz, 2] with row-major strides [2, 1].
  struct Triple {
    I row, col;
    X val;
  };
  std::vector<Triple> triples(static_cast<size_t>(nnz));
  Triple* tripPtr = triples.data();
  cooRunSpinOrParallel_(nnz, nnz * 2, [=](LongType kStart, LongType kStop) {
    for (sd::LongType k = kStart; k < kStop; ++k) {
      tripPtr[k].row = idxBuf[k * 2 + 0];
      tripPtr[k].col = idxBuf[k * 2 + 1];
      tripPtr[k].val = vBuf[k];
    }
  });

  // Sort by (row, then col) so the CSR output is in canonical order.
  std::sort(triples.begin(), triples.end(), [](const Triple& a, const Triple& b) {
    if (a.row != b.row) return a.row < b.row;
    return a.col < b.col;
  });

  // Coalesce: merge-sum entries with the same (row, col) key.
  // csrValues and colIdx are already sized to coalescedNnz by DECLARE_SHAPE_FN.
  std::fill_n(rpBuf, static_cast<size_t>(rows + 1), int32_t{0});

  sd::LongType out = 0;
  for (sd::LongType k = 0; k < nnz; ) {
    X  sumVal = triples[k].val;
    I  curRow = triples[k].row;
    I  curCol = triples[k].col;
    sd::LongType j = k + 1;
    while (j < nnz && triples[j].row == curRow && triples[j].col == curCol) {
      sumVal += triples[j].val;
      ++j;
    }
    cvBuf[out] = sumVal;
    ciBuf[out] = static_cast<int32_t>(curCol);
    rpBuf[static_cast<sd::LongType>(curRow) + 1]++;
    ++out;
    k = j;
  }

  // Prefix-sum rowPtr counts into row pointers.
  for (sd::LongType r = 1; r <= rows; ++r) {
    rpBuf[r] += rpBuf[r - 1];
  }
}

void cooToCsr(sd::LaunchContext* context, NDArray* cooIndices, NDArray* cooValues,
              NDArray* csrValues, NDArray* colIdx, NDArray* rowPtr, sd::LongType rows) {
  NDArray::preparePrimaryUse({csrValues, colIdx, rowPtr}, {cooIndices, cooValues});

  BUILD_DOUBLE_SELECTOR(cooValues->dataType(), cooIndices->dataType(), cooToCsr_,
                        (cooIndices, cooValues, csrValues, colIdx, rowPtr, rows),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerPrimaryUse({csrValues, colIdx, rowPtr}, {cooIndices, cooValues});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
