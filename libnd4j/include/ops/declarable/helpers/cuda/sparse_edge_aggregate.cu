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
// csr_edge_aggregate / csr_edge_aggregate_bp — CUDA implementation.
//
// Forward kernel: one thread per (row, feature).
//   tid = blockIdx.x * blockDim.x + threadIdx.x  covers [0, rows*F).
//   row = tid / F;  feat = tid % F.
//   mode 0 (SUM):  out[row, feat] = Σ_{e in row} edgeMsg[e, feat]
//   mode 1 (MEAN): same / degree (0 for empty rows)
//   mode 2 (MAX):  max_{e in row} edgeMsg[e, feat]; 0 for empty rows
//   All reads stride-aware via specialBuffer() + strideAt().
//   No atomics in forward (each thread owns its output cell).
//
// Backward kernel: one thread per (row, feature).
//   mode 0/1: route gradOut[row, feat] to all edges in row (÷ deg for MEAN).
//             each edge belongs to exactly one row → no race condition.
//   mode 2:   recompute argmax edge per (row, feat); route gradient there.
//             argmax edge belongs to one row → no race condition.
//   dEdgeMsg is zero-filled via cudaMemsetAsync before the kernel.
//
// No raw cudaMalloc; no host-compute shim.
// prepareSpecialUse / registerSpecialUse bracket each kernel launch.
//

#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <math/templatemath.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <ops/declarable/helpers/sparse_edge_aggregate.h>
#include <system/op_boilerplate.h>
#include <types/bfloat16.h>
#include <types/float16.h>

#include <cstdint>
#include <type_traits>

namespace sd {
namespace ops {
namespace helpers {

// One thread per item: the sparse kernels do not stride, so the named grid cap must cover ceil(work / block).
// getGridStrideLaunchDims validates every axis of the named key (environment overrides included) and throws on an
// invalid one; the check below additionally rejects a cap that would silently leave items unprocessed.
static dim3 sparseItemLaunchDims(const char* key, LongType work) {
  const dim3 launchDims = getGridStrideLaunchDims(key, work);
  if (static_cast<LongType>(launchDims.x) * static_cast<LongType>(launchDims.y) < work)
    THROW_EXCEPTION((std::string(key) + ": grid cap " + std::to_string(launchDims.x) + " x block " +
                     std::to_string(launchDims.y) + " does not cover " + std::to_string(work) +
                     " items; the sparse kernels map one thread per item and do not stride").c_str());
  return launchDims;
}

// ────────────────────────────────────────────────────────────────────────────
// Forward kernel: one thread per (row, feature)
// ────────────────────────────────────────────────────────────────────────────

template <typename X, typename I>
static SD_KERNEL void csrEdgeAggregateKernel(
    const I* rowPtr,   // [rows+1]
    const X* emBuf,    // [nnz, F]  edgeMsg, stride-aware
    X*       oBuf,     // [rows, F] out, stride-aware
    LongType rows,
    LongType F,
    LongType ems0,     // edgeMsg strides
    LongType ems1,
    LongType os0,      // out strides
    LongType os1,
    int      mode)
{
  const LongType tid  = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= rows * F) return;

  const LongType row  = tid / F;
  const LongType feat = tid % F;

  const LongType eStart = static_cast<LongType>(rowPtr[row]);
  const LongType eEnd   = static_cast<LongType>(rowPtr[row + 1]);
  const LongType deg    = eEnd - eStart;
  const LongType featEmOff = feat * ems1;

  X* o = oBuf + row * os0 + feat * os1;

  if (mode == 2) {
    // MAX
    if (deg == 0) { *o = static_cast<X>(0); return; }
    X m = emBuf[eStart * ems0 + featEmOff];
    for (LongType e = eStart + 1; e < eEnd; ++e) {
      X v = emBuf[e * ems0 + featEmOff];
      if (v > m) m = v;
    }
    *o = m;
  } else {
    // SUM / MEAN, folded in AccT = DOUBLE_OR_FLOAT32 of X (the csr_spmv fold rule, AccumulatorPolicyTypes.h):
    // FLOAT32 for HALF/BFLOAT16/FLOAT32/FP8, DOUBLE for DOUBLE, matching the RowGraph's accumulator bit-for-bit.
    // MAX keeps X: its first-greater comparison reads the stored values.
    using AccT = kernelspec::DoubleOrFloat32AccT<X>;
    AccT acc = static_cast<AccT>(0);
    for (LongType e = eStart; e < eEnd; ++e) {
      acc += static_cast<AccT>(emBuf[e * ems0 + featEmOff]);
    }
    if (mode == 1 && deg > 0) {
      acc /= static_cast<AccT>(deg);
    }
    *o = static_cast<X>(acc);
  }
}

template <typename I>
static SD_KERNEL void csrEdgeAggregateFloat4Kernel(
    const I*      rowPtr,
    const float4* em4,
    float4*       o4,
    LongType      rows,
    LongType      vecF,
    LongType      ems0Vec,
    LongType      os0Vec,
    int           mode) {
  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= rows * vecF) return;

  const LongType row     = tid / vecF;
  const LongType featVec = tid % vecF;

  const LongType eStart = static_cast<LongType>(rowPtr[row]);
  const LongType eEnd   = static_cast<LongType>(rowPtr[row + 1]);
  const LongType deg    = eEnd - eStart;

  float4* o = o4 + row * os0Vec + featVec;

  if (mode == 2) {
    if (deg == 0) {
      *o = make_float4(0.f, 0.f, 0.f, 0.f);
      return;
    }
    float4 m = em4[eStart * ems0Vec + featVec];
    for (LongType e = eStart + 1; e < eEnd; ++e) {
      const float4 v = em4[e * ems0Vec + featVec];
      if (v.x > m.x) m.x = v.x;
      if (v.y > m.y) m.y = v.y;
      if (v.z > m.z) m.z = v.z;
      if (v.w > m.w) m.w = v.w;
    }
    *o = m;
  } else {
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (LongType e = eStart; e < eEnd; ++e) {
      const float4 v = em4[e * ems0Vec + featVec];
      acc.x += v.x;
      acc.y += v.y;
      acc.z += v.z;
      acc.w += v.w;
    }
    if (mode == 1 && deg > 0) {
      const float d = static_cast<float>(deg);
      acc.x /= d;
      acc.y /= d;
      acc.z /= d;
      acc.w /= d;
    }
    *o = acc;
  }
}

template <typename X, typename I>
static void csrEdgeAggregateCuda_(NDArray& rowPtr, NDArray& edgeMsg, NDArray& out,
                                   sd::LongType rows, int mode) {
  auto* stream = edgeMsg.getContext()->getCudaStream();

  const I* rpBuf  = reinterpret_cast<const I*>(rowPtr.specialBuffer());
  const X* emBuf  = reinterpret_cast<const X*>(edgeMsg.specialBuffer());
  X*       oBuf   = reinterpret_cast<X*>(out.specialBuffer());

  const LongType F    = edgeMsg.sizeAt(1);
  const LongType ems0 = edgeMsg.strideAt(0);
  const LongType ems1 = edgeMsg.strideAt(1);
  const LongType os0  = out.strideAt(0);
  const LongType os1  = out.strideAt(1);

  const LongType total = rows * F;
  if (total == 0) return;

  if constexpr (std::is_same<X, float>::value) {
    if ((F & 3) == 0 && ems1 == 1 && os1 == 1 && (ems0 & 3) == 0 && (os0 & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(emBuf) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(oBuf) & 15u) == 0u)) {
      const LongType vecF = F >> 2;
      const dim3 launchDims = sparseItemLaunchDims("sparse_map", rows * vecF);
      csrEdgeAggregateFloat4Kernel<I><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
          rpBuf, reinterpret_cast<const float4*>(emBuf), reinterpret_cast<float4*>(oBuf),
          rows, vecF, ems0 >> 2, os0 >> 2, mode);
      return;
    }
  }

  const dim3 launchDims = sparseItemLaunchDims("sparse_map", total);

  csrEdgeAggregateKernel<X, I><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
      rpBuf, emBuf, oBuf, rows, F, ems0, ems1, os0, os1, mode);
}

void csr_edge_aggregate(NDArray& rowPtr, NDArray& edgeMsg, NDArray& out,
                         sd::LongType rows, int mode) {
  NDArray::prepareSpecialUse({&out}, {&rowPtr, &edgeMsg});

  BUILD_DOUBLE_SELECTOR(edgeMsg.dataType(), rowPtr.dataType(), csrEdgeAggregateCuda_,
                        (rowPtr, edgeMsg, out, rows, mode),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerSpecialUse({&out}, {&rowPtr, &edgeMsg});
}

// ────────────────────────────────────────────────────────────────────────────
// Backward kernel: one thread per (row, feature)
//
//   Each edge belongs to exactly one row, so:
//   SUM/MEAN: thread (row, feat) writes directly to its edge range — no races.
//   MAX:      argmax edge is unique per row per feat — no races.
//   dEdgeMsg is pre-zeroed on the stream so non-argmax edges stay zero (MAX).
// ────────────────────────────────────────────────────────────────────────────

template <typename X, typename I>
static SD_KERNEL void csrEdgeAggregateBpKernel(
    const I* rowPtr,   // [rows+1]
    const X* emBuf,    // [nnz, F]  forward edgeMsg (for MAX argmax recompute)
    const X* goBuf,    // [rows, F] gradOut
    X*       deBuf,    // [nnz, F]  dEdgeMsg (pre-zeroed)
    LongType rows,
    LongType F,
    LongType ems0,     // edgeMsg strides
    LongType ems1,
    LongType gos0,     // gradOut strides
    LongType gos1,
    LongType des0,     // dEdgeMsg strides
    LongType des1,
    int      mode)
{
  const LongType tid  = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= rows * F) return;

  const LongType row  = tid / F;
  const LongType feat = tid % F;

  const LongType eStart = static_cast<LongType>(rowPtr[row]);
  const LongType eEnd   = static_cast<LongType>(rowPtr[row + 1]);
  const LongType deg    = eEnd - eStart;
  if (deg == 0) return;

  const X g = goBuf[row * gos0 + feat * gos1];
  const LongType featDeOff = feat * des1;

  if (mode == 2) {
    // MAX backward: recompute argmax edge for this (row, feat) cell
    const LongType featEmOff = feat * ems1;
    LongType argmaxE = eStart;
    X        maxVal  = emBuf[eStart * ems0 + featEmOff];
    for (LongType e = eStart + 1; e < eEnd; ++e) {
      X v = emBuf[e * ems0 + featEmOff];
      if (v > maxVal) { maxVal = v; argmaxE = e; }
    }
    // No race: argmax edge is in this row's exclusive range
    deBuf[argmaxE * des0 + featDeOff] = g;
  } else if (mode == 1) {
    // MEAN backward
    const X scale = g / static_cast<X>(deg);
    for (LongType e = eStart; e < eEnd; ++e) {
      deBuf[e * des0 + featDeOff] = scale;
    }
  } else {
    // SUM backward
    for (LongType e = eStart; e < eEnd; ++e) {
      deBuf[e * des0 + featDeOff] = g;
    }
  }
}

template <typename I>
static SD_KERNEL void csrEdgeAggregateBpFloat4Kernel(
    const I*      rowPtr,
    const float4* em4,
    const float4* go4,
    float*        deBuf,
    float4*       de4,
    LongType      rows,
    LongType      vecF,
    LongType      ems0Vec,
    LongType      gos0Vec,
    LongType      des0,
    LongType      des0Vec,
    int           mode) {
  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= rows * vecF) return;

  const LongType row     = tid / vecF;
  const LongType featVec = tid % vecF;

  const LongType eStart = static_cast<LongType>(rowPtr[row]);
  const LongType eEnd   = static_cast<LongType>(rowPtr[row + 1]);
  const LongType deg    = eEnd - eStart;
  if (deg == 0) return;

  const float4 g = go4[row * gos0Vec + featVec];

  if (mode == 2) {
    LongType a0 = eStart, a1 = eStart, a2 = eStart, a3 = eStart;
    float4 m = em4[eStart * ems0Vec + featVec];
    for (LongType e = eStart + 1; e < eEnd; ++e) {
      const float4 v = em4[e * ems0Vec + featVec];
      if (v.x > m.x) { m.x = v.x; a0 = e; }
      if (v.y > m.y) { m.y = v.y; a1 = e; }
      if (v.z > m.z) { m.z = v.z; a2 = e; }
      if (v.w > m.w) { m.w = v.w; a3 = e; }
    }
    const LongType f0 = featVec << 2;
    deBuf[a0 * des0 + f0 + 0] = g.x;
    deBuf[a1 * des0 + f0 + 1] = g.y;
    deBuf[a2 * des0 + f0 + 2] = g.z;
    deBuf[a3 * des0 + f0 + 3] = g.w;
  } else if (mode == 1) {
    const float d = static_cast<float>(deg);
    const float4 s = make_float4(g.x / d, g.y / d, g.z / d, g.w / d);
    for (LongType e = eStart; e < eEnd; ++e) {
      de4[e * des0Vec + featVec] = s;
    }
  } else {
    for (LongType e = eStart; e < eEnd; ++e) {
      de4[e * des0Vec + featVec] = g;
    }
  }
}

template <typename X, typename I>
static void csrEdgeAggregateBpCuda_(NDArray& rowPtr, NDArray& edgeMsg,
                                     NDArray& gradOut, NDArray& dEdgeMsg,
                                     sd::LongType rows, int mode) {
  auto* stream = edgeMsg.getContext()->getCudaStream();

  const I* rpBuf  = reinterpret_cast<const I*>(rowPtr.specialBuffer());
  const X* emBuf  = reinterpret_cast<const X*>(edgeMsg.specialBuffer());
  const X* goBuf  = reinterpret_cast<const X*>(gradOut.specialBuffer());
  X*       deBuf  = reinterpret_cast<X*>(dEdgeMsg.specialBuffer());

  const LongType F    = edgeMsg.sizeAt(1);
  const LongType ems0 = edgeMsg.strideAt(0);
  const LongType ems1 = edgeMsg.strideAt(1);
  const LongType gos0 = gradOut.strideAt(0);
  const LongType gos1 = gradOut.strideAt(1);
  const LongType des0 = dEdgeMsg.strideAt(0);
  const LongType des1 = dEdgeMsg.strideAt(1);

  // Zero dEdgeMsg on the context stream before writes
  {
    const cudaError_t s = sd::memory::CudaMemoryPool::memsetAsync(
        deBuf, 0, sizeof(X) * static_cast<size_t>(dEdgeMsg.lengthOf()), *stream);
    if (s != cudaSuccess)
      THROW_EXCEPTION(("csr_edge_aggregate_bp: zeroing dEdgeMsg failed: " +
                       std::string(cudaGetErrorString(s))).c_str());
  }

  const LongType total = rows * F;
  if (total == 0) return;

  if constexpr (std::is_same<X, float>::value) {
    if ((F & 3) == 0 && ems1 == 1 && gos1 == 1 && des1 == 1 &&
        (ems0 & 3) == 0 && (gos0 & 3) == 0 && (des0 & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(emBuf) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(goBuf) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(deBuf) & 15u) == 0u)) {
      const LongType vecF = F >> 2;
      const dim3 launchDims = sparseItemLaunchDims("sparse_map", rows * vecF);
      csrEdgeAggregateBpFloat4Kernel<I><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
          rpBuf, reinterpret_cast<const float4*>(emBuf), reinterpret_cast<const float4*>(goBuf),
          deBuf, reinterpret_cast<float4*>(deBuf),
          rows, vecF, ems0 >> 2, gos0 >> 2, des0, des0 >> 2, mode);
      return;
    }
  }

  const dim3 launchDims = sparseItemLaunchDims("sparse_map", total);

  csrEdgeAggregateBpKernel<X, I><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
      rpBuf, emBuf, goBuf, deBuf,
      rows, F, ems0, ems1, gos0, gos1, des0, des1, mode);
}

void csr_edge_aggregate_bp(NDArray& rowPtr, NDArray& edgeMsg, NDArray& gradOut,
                            NDArray& dEdgeMsg, sd::LongType rows, int mode) {
  NDArray::prepareSpecialUse({&dEdgeMsg}, {&rowPtr, &edgeMsg, &gradOut});

  BUILD_DOUBLE_SELECTOR(edgeMsg.dataType(), rowPtr.dataType(), csrEdgeAggregateBpCuda_,
                        (rowPtr, edgeMsg, gradOut, dEdgeMsg, rows, mode),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerSpecialUse({&dEdgeMsg}, {&rowPtr, &edgeMsg, &gradOut});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
