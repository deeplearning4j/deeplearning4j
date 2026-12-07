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
// csr_edge_gather / csr_edge_gather_bp — CPU implementation.
//
// Forward — for each edge e in [0, nnz) and each feature dim f in [0, F):
//   edgeFeat[e, f] = X[colIdx[e], f]   if colIdx[e] is in [0, n), else 0
//   Both X and edgeFeat are accessed stride-aware. An out-of-range id never reads X.
//
// Backward — scatter-add upstream gradients back to node features:
//   dX[colIdx[e], f] += gradEdge[e, f]   for every edge e with colIdx[e] in [0, n)
//   Threads partition the FEATURE range; every thread walks all edges in order over its own
//   columns, so no two threads ever touch the same dX element (no race, no atomics) and each
//   element accumulates in edge order exactly like a sequential loop. dX is zeroed by the
//   helper (NDArray::nullify, view-safe) before the accumulation.
//
// Index contract (shared with helpers/cuda/sparse_edge_gather.cu and the gather family):
//   an out-of-range node id (negative, or >= n = X.shape[0]) ZERO-FILLS the forward edge feature
//   row and contributes NO gradient in the backward (ADR 0128); negative ids are not wrapped. An
//   empty node table (n == 0) is valid -- every id is then out-of-range.
//

#include <execution/Threads.h>
#include <ops/declarable/helpers/sparse_edge_gather.h>
#include <system/Environment.h>
#include <system/op_boilerplate.h>
#include <algorithm>
#include <cstring>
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
static void spEdgeRunSpinOrParallel_(LongType workItems, LongType totalElems, Fn&& fn) {
  if (workItems <= 0) return;
  if (workItems <= 1 || totalElems <= 8192) {
    fn(0, workItems);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->total / c->workers;
    const LongType rem = c->total % c->workers;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalElems <= 131072) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap), std::max<LongType>(2, totalElems / 8192)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap), std::max<LongType>(2, totalElems / 32768)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, workItems, 1, std::min<LongType>(workItems, physMax));
}
}  // namespace

static SD_INLINE bool edgeNodeInRange(const LongType v, const LongType numNodes) {
  return v >= 0 && v < numNodes;
}

// ────────────────────────────────────────────────────────────────────────────
// Forward
// ────────────────────────────────────────────────────────────────────────────

#if NOT_EXCLUDED(OP_csr_edge_gather)

template <typename X, typename I>
static void csrEdgeGather_(NDArray& colIdx, NDArray& xArr, NDArray& edgeFeat) {
  const LongType nnz = colIdx.lengthOf();
  const LongType numNodes = xArr.sizeAt(0);
  const LongType F = xArr.sizeAt(1);
  if (nnz == 0 || F == 0) return;

  const I* ciBuf = colIdx.bufferAsT<I>();
  const X* xBuf = xArr.bufferAsT<X>();
  X* efBuf = edgeFeat.bufferAsT<X>();

  const LongType cs0 = colIdx.strideAt(0);
  const LongType xs0 = xArr.strideAt(0);
  const LongType xs1 = xArr.strideAt(1);
  const LongType es0 = edgeFeat.strideAt(0);
  const LongType es1 = edgeFeat.strideAt(1);

  if (xs1 == 1 && es1 == 1) {
    const size_t rowBytes = static_cast<size_t>(F) * sizeof(X);
    spEdgeRunSpinOrParallel_(nnz, nnz * F, [=](LongType start, LongType stop) {
      for (LongType e = start; e < stop; ++e) {
        const LongType rawNode = static_cast<LongType>(ciBuf[e * cs0]);
        X* efRow = efBuf + e * es0;
        if (!edgeNodeInRange(rawNode, numNodes)) {
          std::fill_n(efRow, F, static_cast<X>(0));
        } else {
          std::memcpy(efRow, xBuf + rawNode * xs0, rowBytes);
        }
      }
    });
    return;
  }

  spEdgeRunSpinOrParallel_(nnz, nnz * F, [=](LongType start, LongType stop) {
    for (LongType e = start; e < stop; ++e) {
      const LongType rawNode = static_cast<LongType>(ciBuf[e * cs0]);
      X* efRow = efBuf + e * es0;
      if (!edgeNodeInRange(rawNode, numNodes)) {
        for (LongType f = 0; f < F; ++f) efRow[f * es1] = static_cast<X>(0);
        continue;
      }
      const X* xRow = xBuf + rawNode * xs0;
      for (LongType f = 0; f < F; ++f) {
        efRow[f * es1] = xRow[f * xs1];
      }
    }
  });
}

void csr_edge_gather(NDArray& colIdx, NDArray& xArr, NDArray& edgeFeat) {
  NDArray::preparePrimaryUse({&edgeFeat}, {&colIdx, &xArr});

  BUILD_DOUBLE_SELECTOR(xArr.dataType(), colIdx.dataType(), csrEdgeGather_,
                        (colIdx, xArr, edgeFeat),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerPrimaryUse({&edgeFeat}, {&colIdx, &xArr});
}

#endif  // NOT_EXCLUDED(OP_csr_edge_gather)

// ────────────────────────────────────────────────────────────────────────────
// Backward
// ────────────────────────────────────────────────────────────────────────────

#if NOT_EXCLUDED(OP_csr_edge_gather_bp)

template <typename X, typename I>
static void csrEdgeGatherBp_(NDArray& colIdx, NDArray& gradEdge, NDArray& dX) {
  const LongType nnz = colIdx.lengthOf();
  const LongType numNodes = dX.sizeAt(0);
  const LongType F = dX.sizeAt(1);
  if (nnz == 0 || F == 0) return;

  const I* ciBuf = colIdx.bufferAsT<I>();
  const X* geBuf = gradEdge.bufferAsT<X>();
  X* dxBuf = dX.bufferAsT<X>();

  const LongType cs0 = colIdx.strideAt(0);
  const LongType ges0 = gradEdge.strideAt(0);
  const LongType ges1 = gradEdge.strideAt(1);
  const LongType ds0 = dX.strideAt(0);
  const LongType ds1 = dX.strideAt(1);

  if (ges1 == 1 && ds1 == 1) {
    spEdgeRunSpinOrParallel_(F, nnz * F, [=](LongType start, LongType stop) {
      for (LongType e = 0; e < nnz; ++e) {
        const LongType rawNode = static_cast<LongType>(ciBuf[e * cs0]);
        if (!edgeNodeInRange(rawNode, numNodes)) continue;
        const X* geRow = geBuf + e * ges0;
        X* dxRow = dxBuf + rawNode * ds0;
        PRAGMA_OMP_SIMD
        for (LongType f = start; f < stop; ++f) {
          dxRow[f] += geRow[f];
        }
      }
    });
    return;
  }

  spEdgeRunSpinOrParallel_(F, nnz * F, [=](LongType start, LongType stop) {
    for (LongType e = 0; e < nnz; ++e) {
      const LongType rawNode = static_cast<LongType>(ciBuf[e * cs0]);
      if (!edgeNodeInRange(rawNode, numNodes)) continue;
      const X* geRow = geBuf + e * ges0;
      X* dxRow = dxBuf + rawNode * ds0;
      for (LongType f = start; f < stop; ++f) {
        dxRow[f * ds1] += geRow[f * ges1];
      }
    }
  });
}

void csr_edge_gather_bp(NDArray& colIdx, NDArray& xArr, NDArray& gradEdge, NDArray& dX) {
  // xArr only shapes dX (via DECLARE_SHAPE_FN); its values are never read.
  // dX is an accumulation target: zero it completely (view-safe) before the scatter-add.
  dX.nullify();

  NDArray::preparePrimaryUse({&dX}, {&colIdx, &gradEdge});

  BUILD_DOUBLE_SELECTOR(gradEdge.dataType(), colIdx.dataType(), csrEdgeGatherBp_,
                        (colIdx, gradEdge, dX),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerPrimaryUse({&dX}, {&colIdx, &gradEdge});
}

#endif  // NOT_EXCLUDED(OP_csr_edge_gather_bp)

}  // namespace helpers
}  // namespace ops
}  // namespace sd
