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
#if NOT_EXCLUDED(OP_log_softmax)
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

// The native CUDA dedicated kernel for log_softmax_bp's third pass (ADR-0141's
// CUDA row-kernel migration, mirroring the CPU migration in
// helpers/cpu/log_softmax_bp.cpp). gradI := gradO - storageRound_T(s *
// sum_axis(gradO)), where s = softmax(input) is recomputed via the EXISTING
// fused forward softmax kernel (helpers::softmax -> helpers/cuda/activations.cu's
// softMaxCuda, already compliant, unchanged here). Read KernelSpecOpTable.cpp's
// "log_softmax_bp" row and NormContract.cpp's logSoftmaxBpProgram comment
// first: this op's first two row-level folds (max, sum-of-exp) already run
// through the declared softmaxRowBlock() tree inside the reused
// helpers::softmax call; only this op's OWN third row-level fold
// (sum_axis(gradO)) was still the generic composite reduceAlongDimension
// (reduceKernelBlock()'s association) on CUDA. It now resolves the SAME
// softmaxRowBlock() tree, through the SAME device fold
// (sd::device::blockAllReduceSum, device_primitives.cuh) and the SAME
// getSoftmaxDims(numRows, rowLen) launch family forward softmax/log_softmax
// and this op's own first two passes already use -- closing the "two
// different native associations under one declared spec" gap
// NormContract.cpp's own comment flagged as open for CUDA (CPU closed it
// first; this closes the matching CUDA gap). Every row-level fold this op
// performs on CUDA now resolves one declared block, exactly as CPU does.
//
// Contraction: this pass's running sum is a plain sum of gradO (no product
// at all -- the reduce pass's own map is INPUT(1) unchanged), so it is never
// an FMA site on any lane; written as a plain `+=`. The epilogue's
// `dy - storageRound_T(s*sumGradOj)` is a SINGLE product (s*sumGradOj,
// through a transparent-when-T==AccT STORAGE_ROUND) meeting a non-product
// subtract -- logSoftmaxBpProgram (NormContract.cpp) states no
// noContraction/materializedSum boundary there either; native CUDA is built
// --fmad=false and every lane declares SEPARATE, so the product and the plain
// subtraction below round separately everywhere. Neither site is the "two independent products meet a
// subtract" case graph/kernelspec/FmaSumContraction.h requires an explicit
// math::sd_add_materialized boundary for (see the "cross" row's comment in
// KernelSpecOpTable.cpp, and this op's sibling helpers/cuda/
// rms_norm_backward.cu / NormContract.cpp's rmsNormBpProgram for that case).
//
// log_softmax_bp's DECLARE_TYPES allows gradO and gradI/output to carry
// independent float dtypes (ANY for input, which is only read for its VALUES
// by the unchanged helpers::softmax call, never by this file). The dedicated
// kernel below assumes the realistic, KernelSpec-modeled case (gradO and
// gradI share one storage dtype T); a genuine mismatch falls back to
// logSoftmaxBpComposite below, the unchanged, fully dtype-general prior
// implementation for this op's third pass.
namespace sd {
namespace ops {
namespace helpers {

// The exact prior native CUDA third-pass implementation: kept here, unchanged,
// as the fallback for operand dtype combinations the dedicated row kernel
// below does not cover. gradI already holds s (from the helpers::softmax call
// the caller already made) on entry.
static void logSoftmaxBpComposite(NDArray* gradO, NDArray* gradI, const int dimension) {
  std::vector<sd::LongType> dimVec;
  dimVec.push_back(dimension);
  auto* sumGradOj = gradO->reduceAlongDimension(reduce::Sum, &dimVec, true);

  auto* product = (*gradI) * (*sumGradOj);
  auto* assign = (*gradO) - (*product);
  delete product;
  delete sumGradOj;

  gradI->assign(assign);
  delete assign;
}

// One block per row (grid-stride over rows), exactly softMaxCuda's own walk.
// gradI aliases s on entry (helpers::softmax's own output) and is overwritten
// in place with the final gradient -- every element is read before the one
// thread owning it writes it, so the buffers are not __restrict__.
template <typename T>
SD_KERNEL __launch_bounds__(256, 2) void logSoftmaxBpKernel(const T* dy, const LongType* dyOffsets,
                                                             const LongType dyStride0, T* sAndOut,
                                                             const LongType* sOffsets, const LongType sStride0,
                                                             const LongType rowLen, const LongType numRows) {
  using AccT = typename simdOps::AggregateType<T>::type;
  __shared__ AccT warpPartials[32];
  constexpr int kRegCache = std::is_same<AccT, double>::value ? 8 : 16;
  const bool useRegCache = (rowLen <= static_cast<LongType>(kRegCache) * static_cast<LongType>(blockDim.x));

  for (LongType row = blockIdx.x; row < numRows; row += gridDim.x) {
    const T* dyRow = dy + dyOffsets[row];
    T* sRow = sAndOut + sOffsets[row];

    if (useRegCache) {
      AccT dyVals[kRegCache];
      int nVals = 0;
      AccT threadSum = static_cast<AccT>(0);
      for (LongType j = threadIdx.x; j < rowLen; j += blockDim.x) {
        const AccT dyj = static_cast<AccT>(dyRow[j * dyStride0]);
        dyVals[nVals++] = dyj;
        threadSum += dyj;
      }
      const AccT sumAcc = sd::device::blockAllReduceSum<AccT>(threadSum, warpPartials);
      const AccT sumGradOjAcc = static_cast<AccT>(static_cast<T>(sumAcc));

      int c = 0;
      for (LongType j = threadIdx.x; j < rowLen; j += blockDim.x, ++c) {
        const AccT sj = static_cast<AccT>(sRow[j * sStride0]);
        const T productT = static_cast<T>(sj * sumGradOjAcc);
        sRow[j * sStride0] = static_cast<T>(dyVals[c] - static_cast<AccT>(productT));
      }
      __syncthreads();
      continue;
    }

    AccT threadSum = static_cast<AccT>(0);
    for (LongType j = threadIdx.x; j < rowLen; j += blockDim.x) {
      threadSum += static_cast<AccT>(dyRow[j * dyStride0]);
    }
    const AccT sumAcc = sd::device::blockAllReduceSum<AccT>(threadSum, warpPartials);
    const T sumGradOjT = static_cast<T>(sumAcc);

    for (LongType j = threadIdx.x; j < rowLen; j += blockDim.x) {
      const AccT sj = static_cast<AccT>(sRow[j * sStride0]);
      const T productT = static_cast<T>(sj * static_cast<AccT>(sumGradOjT));
      sRow[j * sStride0] = static_cast<T>(static_cast<AccT>(dyRow[j * dyStride0]) - static_cast<AccT>(productT));
    }
    // warpPartials must not be reused by the next row until every lane finishes this one.
    __syncthreads();
  }
}

template <typename T>
static void launchLogSoftmaxBp(LaunchContext* context, NDArray* gradO, NDArray* gradI, const int dimension) {
  const int rank = gradO->rankOf();
  const int dim = (dimension < 0) ? (rank + dimension) : dimension;
  auto packDy = ConstantTadHelper::getInstance().tadForDimensions(gradO->shapeInfo(), {(LongType)dim});
  auto packS = ConstantTadHelper::getInstance().tadForDimensions(gradI->shapeInfo(), {(LongType)dim});
  const LongType numRows = packDy->numberOfTads();
  const LongType rowLen = gradO->sizeAt(dim);
  if (packS->numberOfTads() != numRows || gradI->sizeAt(dim) != rowLen)
    THROW_EXCEPTION("log_softmax_bp (CUDA): gradO and gradI must share the same rows");

  // Identical grid/block-width family the reused helpers::softmax call above
  // (and forward softmax/log_softmax) already launched with.
  const dim3 dims = getSoftmaxDims(numRows, rowLen);
  if (dims.x == 0 || dims.y == 0 || dims.y % 32 != 0)
    THROW_EXCEPTION("log_softmax_bp (CUDA): launch dimensions need at least one block of full warps");

  auto* stream = context->getCudaStream();
  logSoftmaxBpKernel<T><<<dims.x, dims.y, 0, *stream>>>(
      static_cast<const T*>(gradO->specialBuffer()), packDy->specialOffsets(), gradO->strideAt(dim),
      static_cast<T*>(gradI->specialBuffer()), packS->specialOffsets(), gradI->strideAt(dim), rowLen, numRows);
  if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("logSoftmaxBpKernel failed");
}

void logSoftmaxBp(LaunchContext* context, NDArray* input, NDArray* gradO, NDArray* gradI, const int dimension) {
  // s := softmax(input), via the existing, already row-block-compliant fused
  // forward kernel. Unchanged -- manages its own special-use prepare/register.
  helpers::softmax(context, input, gradI, dimension);

  NDArray::prepareSpecialUse({gradI}, {gradO});
  // The row kernel walks gradO and gradI as aligned TADs along `dimension`, so it needs both in one shape.
  // gradO may legally be broadcastable to the input instead -- the loss seed for a non-scalar loss is a
  // scalar one -- and the composite broadcasts it (helpers/cpu/log_softmax_bp.cpp states the same rule).
  const bool aligned = gradO->isSameShape(gradI);
  if (aligned && gradO->dataType() == gradI->dataType()) {
    BUILD_SINGLE_SELECTOR(gradI->dataType(), launchLogSoftmaxBp, (context, gradO, gradI, dimension), SD_FLOAT_TYPES);
  } else {
    logSoftmaxBpComposite(gradO, gradI, dimension);
  }
  NDArray::registerSpecialUse({gradI}, {gradO});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
