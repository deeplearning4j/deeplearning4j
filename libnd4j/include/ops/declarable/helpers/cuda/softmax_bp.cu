/* ******************************************************************************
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

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_softmax)
#include <vector>
#include <cuda_runtime.h>
#include <array/NDArray.h>
#include <array/DataTypeUtils.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/kernelspec/ReduceBlock.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/DebugHelper.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/activations.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>
#include <ops/op_types.h>

// The native CUDA dedicated kernel for softmax_bp (ADR-0141's CUDA row-kernel
// migration, mirroring the CPU migration in helpers/cpu/softmax_bp.cpp). This
// closes the CUDA-admission caveat KernelSpecOpTable.cpp's "softmax_bp" row
// documents: that row declares .reduceBlock(softmaxRowBlock()), and
// nativeNormOrder (KernelTemplates.h) reads that same field for every
// DEVICE_BLOCK lane (Triton/Vulkan/NVRTC-PTX...) with no gate, but native CUDA
// kept running the generic composite reduceAlongDimension (reduceKernelBlock()'s
// association) until now. dx = s * (dy - storageRound_T(sum_axis(storageRound_T(
// s * dy)))) -- see KernelSpecOpTable.cpp's "softmax_bp" row and
// NormContract.cpp's softmaxBpProgram comment for the exact, already
// bit-verified native sequence this kernel replays: temp_j :=
// storageRound_T(dy_j * s_j); r0 := sum_j temp_j; diff_j := storageRound_T(dy_j
// - storageRound_T(r0)); dx_j := storageRound_T(s_j * diff_j). The one row
// reduction (r0) now folds through kernelspec::resolveReduceBlock(
// softmaxRowBlock(), rowLen) via the SAME device fold forward softmax/
// log_softmax's own fused kernel (helpers/cuda/activations.cu's softMaxCuda)
// and forward rms_norm/layer_norm already use: sd::device::blockAllReduceSum
// (device_primitives.cuh), launched with getSoftmaxDims(numRows, rowLen) --
// the identical grid/block-width family softMaxCuda uses, reused rather than
// reinvented, so this row's native CUDA association now matches native CPU's
// RowBlockFold.h tree bit-for-bit (thread/lane t folds elements t, t+B, t+2B,
// ... then one warp-shuffle tree and one cross-warp tree over 32-wide groups).
//
// Contraction: this row's one running sum ("threadSum += storageRound_T(dy*s)")
// is a SINGLE product (dy*s, through a transparent-when-T==AccT
// STORAGE_ROUND) meeting a non-product add -- softmaxBpProgram
// (NormContract.cpp) states no noContraction/materializedSum boundary at
// this site. Native CUDA is built --fmad=false and every lane declares
// SEPARATE, so nothing fuses the plain `+=` below: the product and the sum
// round separately everywhere. Writing it as a plain accumulation (not
// math::sd_add_materialized) matches that declared admission exactly; the
// separate rounding is the compile-flag default. See graph/kernelspec/FmaSumContraction.h
// (admitFmaSum only requires a boundary when BOTH operands of an ADD/SUB
// resolve to a product) and the "cross" row's comment (KernelSpecOpTable.cpp)
// for the two-product case this is deliberately not.
//
// softmax_bp's DECLARE_TYPES does not call setSameMode(true), so gradO,
// softmaxedOut and gradI/output may legally carry independent float dtypes.
// The dedicated kernel below assumes the realistic, KernelSpec-modeled case
// (all three share one storage dtype T, exactly what every compiled lane that
// resolves this row ever instantiates) and is templated on that single T; a
// genuine dtype mismatch falls back to softmaxBpComposite below, the
// unchanged, fully dtype-general prior implementation.
namespace sd {
namespace ops {
namespace helpers {

// The exact prior native CUDA implementation: kept here, unchanged, as the
// fallback for operand dtype combinations the dedicated row kernel below does
// not cover (same role as CPU's softmaxBpComposite).
static void softmaxBpComposite(NDArray* gradO, NDArray* softmaxedOut, NDArray* gradI, const int dimension) {
  gradI->assign(softmaxedOut);

  std::vector<sd::LongType> dimVector = {dimension};
  auto* temp = (*gradI) * (*gradO);
  auto* sumAlongDim = temp->reduceAlongDimension(reduce::Sum, &dimVector, true);
  delete temp;

  auto* diff = (*gradO) - (*sumAlongDim);
  if (sumAlongDim != nullptr && !sumAlongDim->isView()) delete sumAlongDim;

  auto* result = (*gradI) * (*diff);
  delete diff;

  gradI->assign(result);
  delete result;
}

// One block per row (grid-stride over rows), exactly softMaxCuda's own walk.
// Buffers are not __restrict__: softmax_bp is inplaceable (gradI may alias
// softmaxedOut), and every element is read before the one thread owning it
// writes it, the same contract softMaxCuda documents for forward softmax.
template <typename T>
SD_KERNEL __launch_bounds__(256, 2) void softmaxBpKernel(const T* dy, const LongType* dyOffsets,
                                                          const LongType dyStride0, const T* s,
                                                          const LongType* sOffsets, const LongType sStride0, T* dx,
                                                          const LongType* dxOffsets, const LongType dxStride0,
                                                          const LongType rowLen, const LongType numRows) {
  using AccT = typename simdOps::AggregateType<T>::type;
  __shared__ AccT warpPartials[32];
  constexpr int kRegCache = std::is_same<AccT, double>::value ? 4 : 8;
  const bool useRegCache = (rowLen <= static_cast<LongType>(kRegCache) * static_cast<LongType>(blockDim.x));

  for (LongType row = blockIdx.x; row < numRows; row += gridDim.x) {
    const T* dyRow = dy + dyOffsets[row];
    const T* sRow = s + sOffsets[row];
    T* dxRow = dx + dxOffsets[row];

    if (useRegCache) {
      AccT dyVals[kRegCache];
      AccT sVals[kRegCache];
      int nVals = 0;
      AccT threadSum = static_cast<AccT>(0);
      for (LongType j = threadIdx.x; j < rowLen; j += blockDim.x) {
        const AccT dyj = static_cast<AccT>(dyRow[j * dyStride0]);
        const AccT sj = static_cast<AccT>(sRow[j * sStride0]);
        dyVals[nVals] = dyj;
        sVals[nVals] = sj;
        ++nVals;
        const AccT product = dyj * sj;
        const AccT rounded = static_cast<AccT>(static_cast<T>(product));
        threadSum += rounded;
      }
      const AccT r0 = sd::device::blockAllReduceSum<AccT>(threadSum, warpPartials);
      const AccT r0Acc = static_cast<AccT>(static_cast<T>(r0));

      int c = 0;
      for (LongType j = threadIdx.x; j < rowLen; j += blockDim.x, ++c) {
        const T diffT = static_cast<T>(dyVals[c] - r0Acc);
        dxRow[j * dxStride0] = static_cast<T>(sVals[c] * static_cast<AccT>(diffT));
      }
      __syncthreads();
      continue;
    }

    // temp_j = storageRound_T(dy_j * s_j), widened back to AccT for the SUM
    // fold -- matches softmaxBpProgram's prologue + SUM pass exactly.
    AccT threadSum = static_cast<AccT>(0);
    for (LongType j = threadIdx.x; j < rowLen; j += blockDim.x) {
      const AccT product = static_cast<AccT>(dyRow[j * dyStride0]) * static_cast<AccT>(sRow[j * sStride0]);
      const AccT rounded = static_cast<AccT>(static_cast<T>(product));
      threadSum += rounded;
    }
    const AccT r0 = sd::device::blockAllReduceSum<AccT>(threadSum, warpPartials);
    const T r0T = static_cast<T>(r0);

    for (LongType j = threadIdx.x; j < rowLen; j += blockDim.x) {
      const T diffT = static_cast<T>(static_cast<AccT>(dyRow[j * dyStride0]) - static_cast<AccT>(r0T));
      dxRow[j * dxStride0] = static_cast<T>(static_cast<AccT>(sRow[j * sStride0]) * static_cast<AccT>(diffT));
    }
    // warpPartials must not be reused by the next row until every lane finishes this one.
    __syncthreads();
  }
}

template <typename T>
static void launchSoftmaxBp(LaunchContext* context, NDArray* gradO, NDArray* softmaxedOut, NDArray* gradI,
                            const int dimension) {
  const int rank = gradO->rankOf();
  const int dim = (dimension < 0) ? (rank + dimension) : dimension;
  auto packDy = ConstantTadHelper::getInstance().tadForDimensions(gradO->shapeInfo(), {(LongType)dim});
  auto packS = ConstantTadHelper::getInstance().tadForDimensions(softmaxedOut->shapeInfo(), {(LongType)dim});
  auto packDx = ConstantTadHelper::getInstance().tadForDimensions(gradI->shapeInfo(), {(LongType)dim});
  const LongType numRows = packDy->numberOfTads();
  const LongType rowLen = gradO->sizeAt(dim);
  if (packS->numberOfTads() != numRows || softmaxedOut->sizeAt(dim) != rowLen ||
      packDx->numberOfTads() != numRows || gradI->sizeAt(dim) != rowLen)
    THROW_EXCEPTION("softmax_bp (CUDA): gradO, softmaxedOut and gradI must share the same rows");

  // The identical grid/block-width family forward softmax's softMaxCuda uses
  // (getSoftmaxDims resolves kernelspec::softmaxRowBlock() itself), reused
  // rather than reinvented so both kernels' row association is the same block.
  const dim3 dims = getSoftmaxDims(numRows, rowLen);
  if (dims.x == 0 || dims.y == 0 || dims.y % 32 != 0)
    THROW_EXCEPTION("softmax_bp (CUDA): launch dimensions need at least one block of full warps");

  auto* stream = context->getCudaStream();
  softmaxBpKernel<T><<<dims.x, dims.y, 0, *stream>>>(
      static_cast<const T*>(gradO->specialBuffer()), packDy->specialOffsets(), gradO->strideAt(dim),
      static_cast<const T*>(softmaxedOut->specialBuffer()), packS->specialOffsets(), softmaxedOut->strideAt(dim),
      static_cast<T*>(gradI->specialBuffer()), packDx->specialOffsets(), gradI->strideAt(dim), rowLen, numRows);
  if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("softmaxBpKernel failed");
}

void softmaxBp(LaunchContext* context, NDArray* gradO, NDArray* softmaxedOut, NDArray* gradI, const int dimension) {
  NDArray::prepareSpecialUse({gradI}, {gradO, softmaxedOut});
  // The row kernel walks gradO, s and gradI as aligned TADs along `dimension`, so it needs all three in one
  // shape. gradO may legally be broadcastable to s instead -- the loss seed for a non-scalar loss is a scalar
  // one -- and the composite broadcasts it, exactly as the CPU helper (helpers/cpu/softmax_bp.cpp) does.
  const bool aligned = gradO->isSameShape(softmaxedOut) && gradI->isSameShape(softmaxedOut);
  if (aligned && gradO->dataType() == softmaxedOut->dataType() && softmaxedOut->dataType() == gradI->dataType()) {
    BUILD_SINGLE_SELECTOR(gradI->dataType(), launchSoftmaxBp, (context, gradO, softmaxedOut, gradI, dimension),
                          SD_FLOAT_TYPES);
  } else {
    softmaxBpComposite(gradO, softmaxedOut, gradI, dimension);
  }
  NDArray::registerSpecialUse({gradI}, {gradO, softmaxedOut});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
