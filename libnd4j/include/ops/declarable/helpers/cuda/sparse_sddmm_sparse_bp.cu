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
// CUDA backward-pass helper for csr_sddmm_sparse.
//
// Forward: for each target nonzero t at (row p_t, col q_t):
//   outValues[t] = dot(L[p_t, :], M[q_t, :])   — inner dimension R, both sparse.
//
// Backward (one thread per target entry t):
//   1. Find p_t via binary-search in targetRowPtr.
//   2. q_t = targetColIdx[t].
//   3. Merge-intersect L row p_t and M row q_t (both sorted column lists):
//      for each shared inner column c at (L position lk, M position mk):
//        sd_atomicAdd(&dLvalues[lk],  gradOut[t] * Mvalues[mk])
//        sd_atomicAdd(&dMvalues[mk],  gradOut[t] * Lvalues[lk])
//
// Multiple target entries can map to the same L or M value → atomicAdd required.
// dLvalues and dMvalues must be pre-zeroed (OUTPUT_NULLIFIED) before the kernel.
//

#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <math/templatemath.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <ops/declarable/helpers/sparse_sddmm_sparse_bp.h>
#include <system/op_boilerplate.h>
#include <types/bfloat16.h>
#include <types/float16.h>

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

// ─── device utility ──────────────────────────────────────────────────────────

// Binary-search rowPtr[0..P] to find row p such that rowPtr[p] <= k < rowPtr[p+1].
template <typename I>
static SD_INLINE SD_DEVICE LongType sddmmSparseFindRow(const I* rowPtr, LongType P, LongType k) {
  LongType lo = 0, hi = P - 1, row = 0;
  while (lo <= hi) {
    const LongType mid = (lo + hi) / 2;
    if (static_cast<LongType>(rowPtr[mid]) <= k &&
        k < static_cast<LongType>(rowPtr[mid + 1])) {
      row = mid;
      break;
    } else if (static_cast<LongType>(rowPtr[mid]) > k) {
      hi = mid - 1;
    } else {
      lo = mid + 1;
    }
  }
  return row;
}

// ─── Kernel ──────────────────────────────────────────────────────────────────

template <typename X, typename I, typename A>
static SD_KERNEL void csrSddmmSparseBpKernel(
    const I* targetRowPtr, const I* targetColIdx,
    const I* LcolIdx,      const I* LrowPtr,
    const I* McolIdx,      const I* MrowPtr,
    const X* Lvalues, const X* Mvalues, const X* gradOut,
    A* dLAcc, A* dMAcc,
    LongType tnnz, LongType P, LongType Q) {
  const LongType t = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= tnnz) return;

  // Recover p_t: row of target entry t.
  const LongType p = sddmmSparseFindRow(targetRowPtr, P, t);
  const LongType q = static_cast<LongType>(targetColIdx[t]);

  const A grad = static_cast<A>(gradOut[t]);

  // Merge-intersect sorted column lists of L[p, :] and M[q, :].
  I lk   = LrowPtr[p],  lend = LrowPtr[p + 1];
  I mk   = MrowPtr[q],  mend = MrowPtr[q + 1];

  while (lk < lend && mk < mend) {
    const I lc = LcolIdx[lk];
    const I mc = McolIdx[mk];

    if (lc == mc) {
      // Shared inner dimension: both L and M contribute into zeroed AccT scratch.
      sd::math::atomics::sd_atomicAdd(&dLAcc[lk], grad * static_cast<A>(Mvalues[mk]));
      sd::math::atomics::sd_atomicAdd(&dMAcc[mk], grad * static_cast<A>(Lvalues[lk]));
      ++lk;
      ++mk;
    } else if (lc < mc) {
      ++lk;
    } else {
      ++mk;
    }
  }
}

template <typename X, typename A>
static SD_KERNEL void csrSddmmSparseBpStoreKernel(const A* acc, X* out, LongType len) {
  const LongType k = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k < len) out[k] = static_cast<X>(acc[k]);
}

// ─── typed launcher ──────────────────────────────────────────────────────────

template <typename X, typename I>
static void csrSddmmSparseBpCuda_(
    NDArray& targetRowPtr, NDArray& targetColIdx,
    NDArray& LcolIdx, NDArray& LrowPtr,
    NDArray& McolIdx, NDArray& MrowPtr,
    NDArray& Lvalues, NDArray& Mvalues,
    NDArray& gradOut,
    NDArray& dLvalues, NDArray& dMvalues,
    sd::LongType P, sd::LongType Q, sd::LongType /*R*/) {
  const LongType tnnz = targetColIdx.lengthOf();
  const LongType lnnz = dLvalues.lengthOf();
  const LongType mnnz = dMvalues.lengthOf();
  if (tnnz == 0 || lnnz == 0 || mnnz == 0) return;

  const I* tRP   = reinterpret_cast<const I*>(targetRowPtr.specialBuffer());
  const I* tCI   = reinterpret_cast<const I*>(targetColIdx.specialBuffer());
  const I* lCI   = reinterpret_cast<const I*>(LcolIdx.specialBuffer());
  const I* lRP   = reinterpret_cast<const I*>(LrowPtr.specialBuffer());
  const I* mCI   = reinterpret_cast<const I*>(McolIdx.specialBuffer());
  const I* mRP   = reinterpret_cast<const I*>(MrowPtr.specialBuffer());
  const X* lV    = reinterpret_cast<const X*>(Lvalues.specialBuffer());
  const X* mV    = reinterpret_cast<const X*>(Mvalues.specialBuffer());
  const X* gO    = reinterpret_cast<const X*>(gradOut.specialBuffer());
  X*       dLV   = reinterpret_cast<X*>(dLvalues.specialBuffer());
  X*       dMV   = reinterpret_cast<X*>(dMvalues.specialBuffer());

  auto* stream = dLvalues.getContext()->getCudaStream();
  using AccT = kernelspec::DoubleOrFloat32AccT<X>;
  const int deviceId = dLvalues.getContext()->getDeviceID();
  const size_t dlBytes = static_cast<size_t>(lnnz) * sizeof(AccT);
  const size_t dmBytes = static_cast<size_t>(mnnz) * sizeof(AccT);
  AccT* dLAcc = reinterpret_cast<AccT*>(memory::CudaMemoryPool::getInstance().allocate(dlBytes, deviceId, *stream));
  AccT* dMAcc = reinterpret_cast<AccT*>(memory::CudaMemoryPool::getInstance().allocate(dmBytes, deviceId, *stream));
  if (cudaMemsetAsync(dLAcc, 0, dlBytes, *stream) != cudaSuccess ||
      cudaMemsetAsync(dMAcc, 0, dmBytes, *stream) != cudaSuccess) {
    memory::CudaMemoryPool::getInstance().free(dLAcc, deviceId, *stream);
    memory::CudaMemoryPool::getInstance().free(dMAcc, deviceId, *stream);
    THROW_EXCEPTION("csr_sddmm_sparse_bp: zeroing the AccT accumulators failed");
  }

  const dim3 launchDims = sparseItemLaunchDims("sparse_map", tnnz);
  csrSddmmSparseBpKernel<X, I, AccT><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
      tRP, tCI, lCI, lRP, mCI, mRP,
      lV, mV, gO, dLAcc, dMAcc,
      tnnz, P, Q);

  const dim3 storeL = sparseItemLaunchDims("sparse_map", lnnz);
  csrSddmmSparseBpStoreKernel<X, AccT><<<storeL.x, storeL.y, storeL.z, *stream>>>(dLAcc, dLV, lnnz);
  const dim3 storeM = sparseItemLaunchDims("sparse_map", mnnz);
  csrSddmmSparseBpStoreKernel<X, AccT><<<storeM.x, storeM.y, storeM.z, *stream>>>(dMAcc, dMV, mnnz);

  memory::CudaMemoryPool::getInstance().free(dLAcc, deviceId, *stream);
  memory::CudaMemoryPool::getInstance().free(dMAcc, deviceId, *stream);
}

// ─── public entry point ──────────────────────────────────────────────────────

void csr_sddmm_sparse_bp(
    NDArray& targetRowPtr, NDArray& targetColIdx,
    NDArray& LcolIdx, NDArray& LrowPtr,
    NDArray& McolIdx, NDArray& MrowPtr,
    NDArray& Lvalues, NDArray& Mvalues,
    NDArray& gradOut,
    NDArray& dLvalues, NDArray& dMvalues,
    sd::LongType P, sd::LongType Q, sd::LongType R) {
  NDArray::prepareSpecialUse(
      {&dLvalues, &dMvalues},
      {&targetRowPtr, &targetColIdx,
       &LcolIdx, &LrowPtr, &McolIdx, &MrowPtr,
       &Lvalues, &Mvalues, &gradOut});

  BUILD_DOUBLE_SELECTOR(Lvalues.dataType(), LcolIdx.dataType(), csrSddmmSparseBpCuda_,
                        (targetRowPtr, targetColIdx,
                         LcolIdx, LrowPtr, McolIdx, MrowPtr,
                         Lvalues, Mvalues, gradOut,
                         dLvalues, dMvalues, P, Q, R),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerSpecialUse(
      {&dLvalues, &dMvalues},
      {&targetRowPtr, &targetColIdx,
       &LcolIdx, &LrowPtr, &McolIdx, &MrowPtr,
       &Lvalues, &Mvalues, &gradOut});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
