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
//   edgeFeat[e, f] = X[colIdx[e], f]
//   Both X and edgeFeat are accessed stride-aware.
//
// Backward — scatter-add upstream gradients back to node features:
//   dX[clamp(colIdx[e]), f] += gradEdge[e, f]
//   Threads partition the FEATURE range; every thread walks all edges in order over its own
//   columns, so no two threads ever touch the same dX element (no race, no atomics) and each
//   element accumulates in edge order exactly like a sequential loop. dX is zeroed by the
//   helper (NDArray::nullify, view-safe) before the accumulation.
//
// Index contract (shared with helpers/cuda/sparse_edge_gather.cu and the gather family):
//   an out-of-range node id is CLAMPED to [0, n - 1] (n = X.shape[0]); negative ids are not
//   wrapped. The backward accumulates into the clamped row — the exact derivative of the clamped
//   forward read.
//

#include <execution/Threads.h>
#include <ops/declarable/helpers/sparse_edge_gather.h>
#include <system/op_boilerplate.h>

namespace sd {
namespace ops {
namespace helpers {

static SD_INLINE LongType clampEdgeNode(const LongType v, const LongType numNodes) {
  return v < 0 ? 0 : (v >= numNodes ? numNodes - 1 : v);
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

  // bufferAsT() is already shifted to each view's base: only stride-derived relative offsets below.
  const I* ciBuf = colIdx.bufferAsT<I>();
  const X* xBuf = xArr.bufferAsT<X>();
  X* efBuf = edgeFeat.bufferAsT<X>();

  const LongType cs0 = colIdx.strideAt(0);
  const LongType xs0 = xArr.strideAt(0);
  const LongType xs1 = xArr.strideAt(1);
  const LongType es0 = edgeFeat.strideAt(0);
  const LongType es1 = edgeFeat.strideAt(1);

  // Each thread owns whole output rows (edges): fully writing, race-free.
  auto func = PRAGMA_THREADS_FOR {
    for (auto e = start; e < stop; e += increment) {
      const LongType node = clampEdgeNode(static_cast<LongType>(ciBuf[e * cs0]), numNodes);
      const X* xRow = xBuf + node * xs0;
      X* efRow = efBuf + e * es0;
      for (LongType f = 0; f < F; ++f) {
        efRow[f * es1] = xRow[f * xs1];
      }
    }
  };
  samediff::Threads::parallel_for(func, 0, nnz);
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

  // Partition the feature columns: duplicate (or clamped-to-the-same) node rows from different
  // edges only ever collide within one thread's own column range.
  auto func = PRAGMA_THREADS_FOR {
    for (LongType e = 0; e < nnz; ++e) {
      const LongType node = clampEdgeNode(static_cast<LongType>(ciBuf[e * cs0]), numNodes);
      const X* geRow = geBuf + e * ges0;
      X* dxRow = dxBuf + node * ds0;
      for (auto f = start; f < stop; f += increment) {
        dxRow[f * ds1] += geRow[f * ges1];
      }
    }
  };
  samediff::Threads::parallel_for(func, 0, F);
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
