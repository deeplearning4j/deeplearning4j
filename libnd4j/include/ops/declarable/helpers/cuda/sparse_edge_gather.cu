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
// csr_edge_gather / csr_edge_gather_bp — CUDA implementation.
//
// Forward kernel: grid-stride over (edge, feature) pairs, linear index in [0, nnz*F).
//   e = linearIndex / F;  f = linearIndex % F.
//   edgeFeat[e, f] = X[colIdx[e], f]    if colIdx[e] is in [0, n), else 0  (stride-aware read/write)
//   No atomics (each thread owns its own output element). An out-of-range id never reads X.
//
// Backward kernel: grid-stride over (edge, feature) pairs.
//   Scatter-accumulate upstream gradient into dX:
//   dX[colIdx[e], f] += gradEdge[e, f]   for every (e, f) with colIdx[e] in [0, n)
//   Multiple edges may share the same node → sd::math::atomics::sd_atomicAdd. An out-of-range
//   edge contributes no gradient (no atomic, no read of gradEdge for that lane).
//   dX is zeroed by the helper via NDArray::nullify() (stream-ordered memset for a whole buffer,
//   a view-safe assign for a view) before the kernel; the special-buffer write event orders it.
//
// Index contract (shared with helpers/cpu/sparse_edge_gather.cpp and the gather family):
//   an out-of-range node id (negative, or >= n = X.shape[0]) ZERO-FILLS the forward edge feature
//   row and contributes NO gradient in the backward (ADR 0128); negative ids are not wrapped. An
//   empty node table (n == 0) is valid -- every id is then out-of-range.
//
// Launch dims: the named entry "csr_edge_gather" (GRID/BLOCK/SHARED_MEM_SIZE_CSR_EDGE_GATHER;
// x = grid cap, y = block size, z = dynamic shared, default 0 - the kernels use none), resolved and
// validated (env overrides included) by getGridStrideLaunchDims.
//
// No raw cudaMalloc; no host-compute shim; no host synchronization.
// prepareSpecialUse / registerSpecialUse bracket each kernel launch.
//

#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/sparse_edge_gather.h>
#include <system/op_boilerplate.h>
#include <types/bfloat16.h>
#include <types/float16.h>

namespace sd {
namespace ops {
namespace helpers {

static SD_DEVICE SD_INLINE bool edgeNodeInRange(const LongType v, const LongType numNodes) {
  return v >= 0 && v < numNodes;
}

// ────────────────────────────────────────────────────────────────────────────
// Forward kernel
// ────────────────────────────────────────────────────────────────────────────

#if NOT_EXCLUDED(OP_csr_edge_gather)

template <typename X, typename I>
static SD_KERNEL void csrEdgeGatherKernel(
    const I* colIdx,   // [nnz]
    const X* xBuf,     // [n, F]  device buffer, stride-aware
    X*       efBuf,    // [nnz, F] device buffer of edgeFeat
    LongType total,    // nnz * F
    LongType F,
    LongType numNodes, // n = X.shape[0] (in-range bound)
    LongType cs0,      // colIdx stride
    LongType xs0,      // X strides
    LongType xs1,
    LongType es0,      // edgeFeat strides
    LongType es1)
{
  for (LongType linearIndex = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
       linearIndex < total;
       linearIndex += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const LongType e       = linearIndex / F;
    const LongType f       = linearIndex % F;
    const LongType rawNode = static_cast<LongType>(colIdx[e * cs0]);

    // ADR 0128: an out-of-range node id zero-fills this edge's feature element -- no read of X.
    X value = static_cast<X>(0);
    if (edgeNodeInRange(rawNode, numNodes)) {
      value = xBuf[rawNode * xs0 + f * xs1];
    }
    efBuf[e * es0 + f * es1] = value;
  }
}

template <typename X, typename I>
static void csrEdgeGatherCuda_(cudaStream_t* stream, NDArray& colIdx, NDArray& xArr, NDArray& edgeFeat) {
  const LongType nnz      = colIdx.lengthOf();
  const LongType numNodes = xArr.sizeAt(0);
  const LongType F        = xArr.sizeAt(1);

  const LongType total = nnz * F;
  if (total == 0) return;

  // specialBuffer() is already shifted to each view's base: only stride-derived relative offsets.
  const I* ciBuf  = reinterpret_cast<const I*>(colIdx.specialBuffer());
  const X* xBuf   = reinterpret_cast<const X*>(xArr.specialBuffer());
  X*       efBuf  = reinterpret_cast<X*>(edgeFeat.specialBuffer());

  const dim3 launchDims = getGridStrideLaunchDims("csr_edge_gather", total);

  csrEdgeGatherKernel<X, I><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
      ciBuf, xBuf, efBuf, total, F, numNodes,
      colIdx.strideAt(0), xArr.strideAt(0), xArr.strideAt(1), edgeFeat.strideAt(0), edgeFeat.strideAt(1));

  if (!DebugHelper::streamIsBeingCaptured(stream)) {
    DebugHelper::checkGlobalErrorCode("csrEdgeGatherKernel failed");
  }
}

void csr_edge_gather(NDArray& colIdx, NDArray& xArr, NDArray& edgeFeat) {
  NDArray::prepareSpecialUse({&edgeFeat}, {&colIdx, &xArr});

  // The helper ABI carries no LaunchContext; the framework allocated edgeFeat with the op's launch
  // context, so its stream is the op's stream.
  auto* stream = edgeFeat.getContext()->getCudaStream();
  BUILD_DOUBLE_SELECTOR(xArr.dataType(), colIdx.dataType(), csrEdgeGatherCuda_,
                        (stream, colIdx, xArr, edgeFeat),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerSpecialUse({&edgeFeat}, {&colIdx, &xArr});
}

#endif  // NOT_EXCLUDED(OP_csr_edge_gather)

// ────────────────────────────────────────────────────────────────────────────
// Backward kernel
//   Scatter-accumulates upstream gradient; multiple edges can share a node →
//   sd_atomicAdd. An out-of-range edge id contributes nothing. dX is pre-zeroed,
//   stream-ordered, before this kernel.
// ────────────────────────────────────────────────────────────────────────────

#if NOT_EXCLUDED(OP_csr_edge_gather_bp)

template <typename X, typename I>
static SD_KERNEL void csrEdgeGatherBpKernel(
    const I* colIdx,   // [nnz]
    const X* geBuf,    // [nnz, F]  gradEdge device buffer
    X*       dxBuf,    // [n, F]   dX device buffer (pre-zeroed)
    LongType total,    // nnz * F
    LongType F,
    LongType numNodes, // n = dX.shape[0] (in-range bound)
    LongType cs0,      // colIdx stride
    LongType ges0,     // gradEdge strides
    LongType ges1,
    LongType ds0,      // dX strides
    LongType ds1)
{
  for (LongType linearIndex = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
       linearIndex < total;
       linearIndex += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const LongType e       = linearIndex / F;
    const LongType f       = linearIndex % F;
    const LongType rawNode = static_cast<LongType>(colIdx[e * cs0]);

    // ADR 0128: an out-of-range edge id contributes no gradient -- skip the atomic entirely.
    if (!edgeNodeInRange(rawNode, numNodes)) continue;

    // Multiple edges may reference the same node → use sd_atomicAdd
    sd::math::atomics::sd_atomicAdd(
        dxBuf + rawNode * ds0 + f * ds1,
        geBuf[e * ges0 + f * ges1]);
  }
}

template <typename X, typename I>
static void csrEdgeGatherBpCuda_(cudaStream_t* stream, NDArray& colIdx, NDArray& gradEdge, NDArray& dX) {
  const LongType nnz      = colIdx.lengthOf();
  const LongType numNodes = dX.sizeAt(0);
  const LongType F        = dX.sizeAt(1);

  const LongType total = nnz * F;
  if (total == 0) return;

  const I* ciBuf  = reinterpret_cast<const I*>(colIdx.specialBuffer());
  const X* geBuf  = reinterpret_cast<const X*>(gradEdge.specialBuffer());
  X*       dxBuf  = reinterpret_cast<X*>(dX.specialBuffer());

  const dim3 launchDims = getGridStrideLaunchDims("csr_edge_gather", total);

  csrEdgeGatherBpKernel<X, I><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
      ciBuf, geBuf, dxBuf, total, F, numNodes,
      colIdx.strideAt(0), gradEdge.strideAt(0), gradEdge.strideAt(1), dX.strideAt(0), dX.strideAt(1));

  if (!DebugHelper::streamIsBeingCaptured(stream)) {
    DebugHelper::checkGlobalErrorCode("csrEdgeGatherBpKernel failed");
  }
}

void csr_edge_gather_bp(NDArray& colIdx, NDArray& xArr, NDArray& gradEdge, NDArray& dX) {
  // xArr only shapes dX (via DECLARE_SHAPE_FN); its values are never read.
  // dX is an accumulation target: zero it completely before the scatter-add. nullify() is a
  // stream-ordered memset that records the special write event (whole buffer) or a view-safe
  // assign (view) — never a raw memset over a view's parent storage.
  dX.nullify();

  NDArray::prepareSpecialUse({&dX}, {&colIdx, &gradEdge});

  auto* stream = dX.getContext()->getCudaStream();
  BUILD_DOUBLE_SELECTOR(gradEdge.dataType(), colIdx.dataType(), csrEdgeGatherBpCuda_,
                        (stream, colIdx, gradEdge, dX),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerSpecialUse({&dX}, {&colIdx, &gradEdge});
}

#endif  // NOT_EXCLUDED(OP_csr_edge_gather_bp)

}  // namespace helpers
}  // namespace ops
}  // namespace sd
