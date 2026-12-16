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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 19.04.2018
// @author raver119@gmail.com
//
#include <limits>
#include <graph/kernelspec/RowSoftmaxTemplates.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/ShapeUtils.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/activations.h>
#include <ops/op_types.h>
#include <ops/ops.h>
#include <system/op_boilerplate.h>

#include <numeric>
#include <type_traits>

#include "execution/cuda/LaunchDims.h"
#include <ops/declarable/helpers/cuda/device_primitives.cuh>


namespace sd {
namespace ops {
namespace helpers {

///////////////////////////////////////////////////////////////////
// prelu's product runs in AggregateType of the promoted (input, alpha) type and rounds once to X, as on the CPU.
// The output may alias the input: each element is read and written by one thread, so nothing is __restrict__.
template <typename X, typename Y>
void SD_KERNEL __launch_bounds__(256, 2) preluCuda(const void *vx, const LongType *xShapeInfo, const void *vy,
                                                   const LongType *yShapeInfo, void *vz, const LongType *zShapeInfo) {
  using AccT = typename simdOps::AggregateType<typename math::promote_type<X, Y>::type>::type;
  const auto x = reinterpret_cast<const X *>(vx);
  const auto y = reinterpret_cast<const Y *>(vy);
  auto z = reinterpret_cast<X *>(vz);

  __shared__ LongType len, singleAlphaDim, singleAlphaInner, singleAlphaStride;
  __shared__ int rank;
  __shared__ LongType shXShape[SD_MAX_RANK], shXStride[SD_MAX_RANK], shZStride[SD_MAX_RANK];
  __shared__ LongType shYStrideAligned[SD_MAX_RANK];
  __shared__ bool xDenseC, zDenseC, scalarAlpha, singleAxisAlpha;

  if (threadIdx.x == 0) {
    len = shape::length(xShapeInfo);
    rank = shape::rank(xShapeInfo);
    const int yRank = shape::rank(yShapeInfo);
    const LongType *xShape = shape::shapeOf(xShapeInfo);
    const LongType *xStride = shape::stride(xShapeInfo);
    const LongType *zStride = shape::stride(zShapeInfo);
    const LongType *yShape = shape::shapeOf(yShapeInfo);
    const LongType *yStride = shape::stride(yShapeInfo);

    LongType expected = 1;
    bool xd = true, zd = true;
    int activeAlphaAxes = 0;
    int activeAxis = 0;
    const int yOffsetRank = rank - yRank;
    for (int d = rank - 1; d >= 0; --d) {
      shXShape[d] = xShape[d];
      shXStride[d] = xStride[d];
      shZStride[d] = zStride[d];
      if (xShape[d] > 1) {
        if (xStride[d] != expected) xd = false;
        if (zStride[d] != expected) zd = false;
      }
      expected *= xShape[d];

      const int yd = d - yOffsetRank;
      if (yd >= 0 && yd < yRank && yShape[yd] != 1) {
        shYStrideAligned[d] = yStride[yd];
        ++activeAlphaAxes;
        activeAxis = d;
      } else {
        shYStrideAligned[d] = 0;
      }
    }
    xDenseC = xd;
    zDenseC = zd;
    scalarAlpha = (activeAlphaAxes == 0);
    singleAxisAlpha = (activeAlphaAxes == 1);
    singleAlphaDim = singleAxisAlpha ? shXShape[activeAxis] : 1;
    singleAlphaStride = singleAxisAlpha ? shYStrideAligned[activeAxis] : 0;
    LongType inner = 1;
    if (singleAxisAlpha) {
      for (int d = activeAxis + 1; d < rank; ++d) inner *= shXShape[d];
    }
    singleAlphaInner = inner;
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(blockDim.x) * gridDim.x;
  const bool useU32 = (len <= 0xFFFFFFFFLL);

  if (xDenseC && zDenseC && scalarAlpha) {
    const AccT slope = static_cast<AccT>(y[0]);
    for (LongType i = tid; i < len; i += step) {
      const X value = x[i];
      z[i] = (static_cast<AccT>(value) < static_cast<AccT>(0))
                 ? static_cast<X>(static_cast<AccT>(value) * slope)
                 : value;
    }
    return;
  }

  if (xDenseC && zDenseC && singleAxisAlpha) {
    const bool unitInner = (singleAlphaInner == 1);
    const uint32_t uDim = static_cast<uint32_t>(singleAlphaDim);
    const uint32_t uInner = static_cast<uint32_t>(singleAlphaInner);
    const LongType aStride = singleAlphaStride;
    for (LongType i = tid; i < len; i += step) {
      const X value = x[i];
      if (static_cast<AccT>(value) < static_cast<AccT>(0)) {
        LongType c;
        if (useU32) {
          const uint32_t ui = static_cast<uint32_t>(i);
          c = static_cast<LongType>(unitInner ? (ui % uDim) : ((ui / uInner) % uDim));
        } else {
          c = unitInner ? (i % singleAlphaDim) : ((i / singleAlphaInner) % singleAlphaDim);
        }
        z[i] = static_cast<X>(static_cast<AccT>(value) * static_cast<AccT>(y[c * aStride]));
      } else {
        z[i] = value;
      }
    }
    return;
  }

  for (LongType i = tid; i < len; i += step) {
    LongType xOffset = xDenseC ? i : 0;
    LongType zOffset = zDenseC ? i : 0;
    LongType yOffset = 0;
    if (useU32) {
      uint32_t q = static_cast<uint32_t>(i);
      for (int d = rank - 1; d >= 0; --d) {
        const uint32_t dim = static_cast<uint32_t>(shXShape[d]);
        const uint32_t next = q / dim;
        const LongType c = static_cast<LongType>(q - next * dim);
        q = next;
        if (!xDenseC) xOffset += c * shXStride[d];
        if (!zDenseC) zOffset += c * shZStride[d];
        yOffset += c * shYStrideAligned[d];
      }
    } else {
      LongType q = i;
      for (int d = rank - 1; d >= 0; --d) {
        const LongType dim = shXShape[d];
        const LongType next = q / dim;
        const LongType c = q - next * dim;
        q = next;
        if (!xDenseC) xOffset += c * shXStride[d];
        if (!zDenseC) zOffset += c * shZStride[d];
        yOffset += c * shYStrideAligned[d];
      }
    }
    const X value = x[xOffset];
    if (static_cast<AccT>(value) < static_cast<AccT>(0)) {
      z[zOffset] = static_cast<X>(static_cast<AccT>(value) * static_cast<AccT>(y[yOffset]));
    } else {
      z[zOffset] = value;
    }
  }
}
///////////////////////////////////////////////////////////////////
template <typename X, typename Y>
void preluCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                       const cudaStream_t *stream, const void *vx, const LongType *xShapeInfo, const void *vy,
                       const LongType *yShapeInfo, void *vz, const LongType *zShapeInfo) {
  preluCuda<X, Y><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, vy, yShapeInfo, vz,
                                                                          zShapeInfo);
  sd::DebugHelper::checkGlobalErrorCode("prelu  failed");

}

///////////////////////////////////////////////////////////////////
void prelu(LaunchContext *context, NDArray *input, NDArray *alpha, NDArray *output) {
  if (input->isEmpty()) return;
  dim3 launchDims = getLaunchDims("prelu");
  // Cap at 256: preluCuda kernel uses __launch_bounds__(256, 2)
  if (launchDims.y > 256) launchDims.y = 256;

  const auto xType = input->dataType();
  const auto yType = alpha->dataType();

  NDArray::prepareSpecialUse({output}, {input, alpha});
  BUILD_DOUBLE_SELECTOR(
      xType, yType, preluCudaLauncher,
      (launchDims.x, launchDims.y, launchDims.z, context->getCudaStream(), input->specialBuffer(),
          input->specialShapeInfo(), alpha->specialBuffer(), alpha->specialShapeInfo(), output->specialBuffer(),
          output->specialShapeInfo()),
      SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({output}, {input, alpha});
  // Don't sync - let CUDA operations run asynchronously
}

///////////////////////////////////////////////////////////////////
// dLdA sums grO * x over every input position sharing an alpha position, so it accumulates in AccT (float for
// HALF/BFLOAT16): vdLdA is AccT storage shaped like dLdA, zeroed by the caller.
template <typename X, typename Y, typename AccT>
void SD_KERNEL __launch_bounds__(256, 2) preluBPCuda(const void *vIn, const LongType *inShapeInfo, const void *vAlpha,
                           const LongType *alphaShapeInfo, const void *vdLdO, const LongType *dLdOShapeInfo,
                           void *vdLdI, const LongType *dLdIShapeInfo, void *vdLdA,
                           const LongType *dLdAShapeInfo) {
  const auto in = reinterpret_cast<const X *>(vIn);
  const auto alpha = reinterpret_cast<const Y *>(vAlpha);
  const auto dLdO = reinterpret_cast<const X *>(vdLdO);
  auto dLdI = reinterpret_cast<X *>(vdLdI);
  auto dLdA = reinterpret_cast<AccT *>(vdLdA);

  __shared__ LongType inLen, singleAlphaDim, singleAlphaInner, singleAlphaStride, singleDLdAStride;
  __shared__ int inRank;
  __shared__ LongType shInShape[SD_MAX_RANK], shInStride[SD_MAX_RANK], shDLdOStride[SD_MAX_RANK], shDLdIStride[SD_MAX_RANK];
  __shared__ LongType shAlphaStrideAligned[SD_MAX_RANK], shDLdAStrideAligned[SD_MAX_RANK];
  __shared__ bool inDenseC, goDenseC, giDenseC, scalarAlpha, singleAxisAlpha;

  if (threadIdx.x == 0) {
    inLen = shape::length(inShapeInfo);
    inRank = shape::rank(inShapeInfo);
    const int alphaRank = shape::rank(alphaShapeInfo);
    const LongType *inShape = shape::shapeOf(inShapeInfo);
    const LongType *inStride = shape::stride(inShapeInfo);
    const LongType *dLdOStride = shape::stride(dLdOShapeInfo);
    const LongType *dLdIStride = shape::stride(dLdIShapeInfo);
    const LongType *alphaShape = shape::shapeOf(alphaShapeInfo);
    const LongType *alphaStride = shape::stride(alphaShapeInfo);
    const LongType *dLdAStride = shape::stride(dLdAShapeInfo);

    LongType expected = 1;
    bool id = true, god = true, gid = true;
    int activeAlphaAxes = 0;
    int activeAxis = 0;
    const int aOffsetRank = inRank - alphaRank;
    for (int d = inRank - 1; d >= 0; --d) {
      shInShape[d] = inShape[d];
      shInStride[d] = inStride[d];
      shDLdOStride[d] = dLdOStride[d];
      shDLdIStride[d] = dLdIStride[d];
      if (inShape[d] > 1) {
        if (inStride[d] != expected) id = false;
        if (dLdOStride[d] != expected) god = false;
        if (dLdIStride[d] != expected) gid = false;
      }
      expected *= inShape[d];

      const int ad = d - aOffsetRank;
      if (ad >= 0 && ad < alphaRank && alphaShape[ad] != 1) {
        shAlphaStrideAligned[d] = alphaStride[ad];
        shDLdAStrideAligned[d] = dLdAStride[ad];
        ++activeAlphaAxes;
        activeAxis = d;
      } else {
        shAlphaStrideAligned[d] = 0;
        shDLdAStrideAligned[d] = 0;
      }
    }
    inDenseC = id;
    goDenseC = god;
    giDenseC = gid;
    scalarAlpha = (activeAlphaAxes == 0);
    singleAxisAlpha = (activeAlphaAxes == 1);
    singleAlphaDim = singleAxisAlpha ? shInShape[activeAxis] : 1;
    singleAlphaStride = singleAxisAlpha ? shAlphaStrideAligned[activeAxis] : 0;
    singleDLdAStride = singleAxisAlpha ? shDLdAStrideAligned[activeAxis] : 0;
    LongType inner = 1;
    if (singleAxisAlpha) {
      for (int d = activeAxis + 1; d < inRank; ++d) inner *= shInShape[d];
    }
    singleAlphaInner = inner;
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(blockDim.x) * gridDim.x;
  const bool useU32 = (inLen <= 0xFFFFFFFFLL);

  if (inDenseC && goDenseC && giDenseC && scalarAlpha) {
    const AccT slope = static_cast<AccT>(alpha[0]);
    for (LongType i = tid; i < inLen; i += step) {
      const AccT value = static_cast<AccT>(in[i]);
      const AccT grad = static_cast<AccT>(dLdO[i]);
      if (value < static_cast<AccT>(0)) {
        dLdI[i] = static_cast<X>(grad * slope);
        math::atomics::sd_atomicAdd<AccT>(&dLdA[0], grad * value);
      } else {
        dLdI[i] = static_cast<X>(grad);
      }
    }
    return;
  }

  if (inDenseC && goDenseC && giDenseC && singleAxisAlpha) {
    const bool unitInner = (singleAlphaInner == 1);
    const uint32_t uDim = static_cast<uint32_t>(singleAlphaDim);
    const uint32_t uInner = static_cast<uint32_t>(singleAlphaInner);
    const LongType aStride = singleAlphaStride;
    const LongType daStride = singleDLdAStride;
    for (LongType i = tid; i < inLen; i += step) {
      const AccT value = static_cast<AccT>(in[i]);
      const AccT grad = static_cast<AccT>(dLdO[i]);
      if (value < static_cast<AccT>(0)) {
        LongType c;
        if (useU32) {
          const uint32_t ui = static_cast<uint32_t>(i);
          c = static_cast<LongType>(unitInner ? (ui % uDim) : ((ui / uInner) % uDim));
        } else {
          c = unitInner ? (i % singleAlphaDim) : ((i / singleAlphaInner) % singleAlphaDim);
        }
        dLdI[i] = static_cast<X>(grad * static_cast<AccT>(alpha[c * aStride]));
        math::atomics::sd_atomicAdd<AccT>(&dLdA[c * daStride], grad * value);
      } else {
        dLdI[i] = static_cast<X>(grad);
      }
    }
    return;
  }

  for (LongType i = tid; i < inLen; i += step) {
    LongType inOffset = inDenseC ? i : 0;
    LongType dLdOOffset = goDenseC ? i : 0;
    LongType dLdIOffset = giDenseC ? i : 0;
    LongType aOffset = 0;
    LongType daOffset = 0;

    if (useU32) {
      uint32_t q = static_cast<uint32_t>(i);
      for (int d = inRank - 1; d >= 0; --d) {
        const uint32_t dim = static_cast<uint32_t>(shInShape[d]);
        const uint32_t next = q / dim;
        const LongType c = static_cast<LongType>(q - next * dim);
        q = next;
        if (!inDenseC) inOffset += c * shInStride[d];
        if (!goDenseC) dLdOOffset += c * shDLdOStride[d];
        if (!giDenseC) dLdIOffset += c * shDLdIStride[d];
        aOffset += c * shAlphaStrideAligned[d];
        daOffset += c * shDLdAStrideAligned[d];
      }
    } else {
      LongType q = i;
      for (int d = inRank - 1; d >= 0; --d) {
        const LongType dim = shInShape[d];
        const LongType next = q / dim;
        const LongType c = q - next * dim;
        q = next;
        if (!inDenseC) inOffset += c * shInStride[d];
        if (!goDenseC) dLdOOffset += c * shDLdOStride[d];
        if (!giDenseC) dLdIOffset += c * shDLdIStride[d];
        aOffset += c * shAlphaStrideAligned[d];
        daOffset += c * shDLdAStrideAligned[d];
      }
    }

    // Read before the store: dLdI may alias the input or dLdO.
    const AccT value = static_cast<AccT>(in[inOffset]);
    const AccT grad = static_cast<AccT>(dLdO[dLdOOffset]);

    if (value < static_cast<AccT>(0)) {
      dLdI[dLdIOffset] = static_cast<X>(grad * static_cast<AccT>(alpha[aOffset]));
      math::atomics::sd_atomicAdd<AccT>(&dLdA[daOffset], grad * value);
    } else {
      dLdI[dLdIOffset] = static_cast<X>(grad);
    }
  }
}

//////////////////////////////////////////////////////////////////////////
// When alpha's own type is narrower than AccT the gradient is summed into an AccT array shaped like dLdA and cast
// into dLdA once; otherwise dLdA is the accumulator itself.
template <typename X, typename Y>
void SD_HOST preluBPCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                 LaunchContext *context, NDArray *input, NDArray *alpha, NDArray *dLdO,
                                 NDArray *dLdI, NDArray *dLdA) {
  using AccT = typename simdOps::AggregateType<typename math::promote_type<X, Y>::type>::type;
  const auto stream = context->getCudaStream();
  NDArray *accumulator = dLdA;
  NDArray *wide = nullptr;
  if (DataTypeUtils::fromT<AccT>() != dLdA->dataType()) {
    auto *shape = dLdA->getShapeAsVector();
    wide = new NDArray(dLdA->ordering(), *shape, DataTypeUtils::fromT<AccT>(), context);
    delete shape;
    accumulator = wide;
  }

  // prepareSpecialUse must come before nullify() to allocate the device buffer first; the accumulator is
  // summed into with atomics, so it starts at zero on the device.
  NDArray::prepareSpecialUse({dLdI, accumulator}, {input, alpha, dLdO});
  accumulator->nullify();
  preluBPCuda<X, Y, AccT><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(
      input->specialBuffer(), input->specialShapeInfo(), alpha->specialBuffer(), alpha->specialShapeInfo(),
      dLdO->specialBuffer(), dLdO->specialShapeInfo(), dLdI->specialBuffer(), dLdI->specialShapeInfo(),
      accumulator->specialBuffer(), accumulator->specialShapeInfo());
  sd::DebugHelper::checkGlobalErrorCode("prelu bp failed");
  NDArray::registerSpecialUse({dLdI, accumulator}, {input, alpha, dLdO});

  if (wide != nullptr) {
    // The cast is stream-ordered after the kernel, and the wide array's free after the cast.
    dLdA->assign(wide);
    delete wide;
  }
}

//////////////////////////////////////////////////////////////////////////
void preluBP(LaunchContext *context, NDArray *input, NDArray *alpha, NDArray *dLdO, NDArray *dLdI,
             NDArray *dLdA) {
  dim3 launchDims = getLaunchDims("prelu");
  // Cap at 256: preluBPCuda kernel uses __launch_bounds__(256, 2)
  if (launchDims.y > 256) launchDims.y = 256;

  const auto xType = input->dataType();
  const auto yType = alpha->dataType();

  BUILD_DOUBLE_SELECTOR(xType, yType, preluBPCudaLauncher,
                        (launchDims.x, launchDims.y, launchDims.z, context, input, alpha, dLdO, dLdI, dLdA),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  // Don't sync - let CUDA operations run asynchronously
}

///////////////////////////////////////////////////////////////////
// Softmax and log-softmax over rank-1 TADs, one block per TAD (grid-stride).
// Each row is kernelspec/RowSoftmaxTemplates.h's softmax / log_softmax in AccT, the math the CPU
// row (SoftmaxNumerics.h boundedRow) and the KernelSpec SOFTMAX / LOG_SOFTMAX programs
// (NormContract.cpp) instantiate too; only the walk, the block reductions and the staging are
// this kernel's. blockAllReduceMax pads missing warps with -max<AccT>, so a row without a finite
// logit may fold to that instead of -inf; its maximum is then -max<AccT> rather than 0, which no
// output reads (a non-finite element's exponential ignores the maximum, and every log_softmax
// output of a row of -inf is -inf).
// Every row reduces in one association whatever the row count: thread t folds
// elements t, t+B, t+2B, ... in index order, then blockAllReduce*'s warp
// shuffle tree and cross-warp tree. A [1, N] input and any row of an [R, N]
// input therefore produce the same bits. B is the softmax row block
// (kernelspec/ReduceBlock.h), which every lowering lane's REDUCE expands in
// through the softmax KernelSpec row. Both ops are inplaceable: each
// element is read and written by one thread and the reductions' barriers order
// the passes, so the buffers are not __restrict__.
//
// A second, vector-specialized kernel family (tree-reduction-based softMaxForVectorCuda /
// warp-per-TAD softMaxCudaWarpPerTad[Vec4]) was considered here but dropped: softmaxAlongDimension
// below already routes vectors through this same grid-stride kernel with numTads == 1, producing
// identical results via the same blockAllReduce* primitives, and the specialized kernels had no
// live call site in either side of the merge.
template <typename T, bool LOG>
SD_KERNEL __launch_bounds__(256, 2) static void softMaxCuda(const void *vx, const LongType *xOffsets, const LongType xStride0,
                                                            void *vz, const LongType *zOffsets, const LongType zStride0,
                                                            const LongType tadLen, const LongType numTads) {
  const auto x = reinterpret_cast<const T *>(vx);
  auto z = reinterpret_cast<T *>(vz);

  // Accumulate max/exp-sum in AggregateType (float for T=HALF/BF16): summing
  // exps in half saturates the mantissa for long rows and loses ~0.1% per row.
  using AccT = typename simdOps::AggregateType<T>::type;
  const kernelspec::ScalarRowSoftmaxLane<AccT> lane{};

  // Cross-warp scratch (max 32 warps per block)
  __shared__ AccT warpPartials[32];

  for (LongType tadIdx = blockIdx.x; tadIdx < numTads; tadIdx += gridDim.x) {
    const T *inBuff = x + xOffsets[tadIdx];
    T *outBuff = z + zOffsets[tadIdx];

    AccT threadMax = lane.negativeInfinity();
    for (LongType j = threadIdx.x; j < tadLen; j += blockDim.x) {
      const AccT value = static_cast<AccT>(inBuff[j * xStride0]);
      threadMax = kernelspec::rowSoftmaxMaxCombine(lane, threadMax,
                                                   LOG ? value : kernelspec::rowSoftmaxMaxCandidate(lane, value));
    }
    const AccT folded = sd::device::blockAllReduceMax<AccT>(threadMax, warpPartials);
    const AccT rowMax = LOG ? kernelspec::logSoftmaxMax(lane, folded) : kernelspec::rowSoftmaxMax(lane, folded);

    AccT threadSum = static_cast<AccT>(0);
    for (LongType j = threadIdx.x; j < tadLen; j += blockDim.x) {
      const AccT value = static_cast<AccT>(inBuff[j * xStride0]);
      const AccT e = LOG ? kernelspec::logSoftmaxExponential(lane, value, rowMax)
                         : kernelspec::rowSoftmaxExponential(lane, value, rowMax);
      // Narrow storage never holds an unnormalized exponential; it is recomputed in AccT below.
      if constexpr (!LOG && std::is_same<T, AccT>::value) outBuff[j * zStride0] = e;
      threadSum += e;
    }
    // Ends with a barrier, so warpPartials is free for the next TAD.
    const AccT reducedSum = sd::device::blockAllReduceSum<AccT>(threadSum, warpPartials);

    if (LOG) {
      const AccT logSum = kernelspec::logSoftmaxLogSum(lane, reducedSum);
      for (LongType j = threadIdx.x; j < tadLen; j += blockDim.x) {
        outBuff[j * zStride0] = static_cast<T>(
            kernelspec::logSoftmaxOutput(lane, static_cast<AccT>(inBuff[j * xStride0]), rowMax, logSum));
      }
    } else {
      const AccT rowSum = kernelspec::rowSoftmaxSumFloor(lane, reducedSum);
      for (LongType j = threadIdx.x; j < tadLen; j += blockDim.x) {
        AccT e;
        if constexpr (std::is_same<T, AccT>::value)
          e = static_cast<AccT>(outBuff[j * zStride0]);
        else
          e = kernelspec::rowSoftmaxExponential(lane, static_cast<AccT>(inBuff[j * xStride0]), rowMax);
        outBuff[j * zStride0] = static_cast<T>(kernelspec::rowSoftmaxProbability(lane, e, rowSum));
      }
    }
  }
}

///////////////////////////////////////////////////////////////////
template <typename T>
static void softMaxCudaLauncher(const bool log, const dim3 &dims, const cudaStream_t *stream, const void *vx,
                                const LongType *xOffsets, const LongType xStride0, void *vz, const LongType *zOffsets,
                                const LongType zStride0, const LongType tadLen, const LongType numTads) {
  if (log) {
    softMaxCuda<T, true><<<dims.x, dims.y, dims.z, *stream>>>(vx, xOffsets, xStride0, vz, zOffsets, zStride0, tadLen,
                                                              numTads);
    sd::DebugHelper::checkGlobalErrorCode("log_softmax failed");
  } else {
    softMaxCuda<T, false><<<dims.x, dims.y, dims.z, *stream>>>(vx, xOffsets, xStride0, vz, zOffsets, zStride0, tadLen,
                                                               numTads);
    sd::DebugHelper::checkGlobalErrorCode("softmax failed");
  }
}

//////////////////////////////////////////////////////////////////////////
// Shared host path of softmax and logSoftmax; vectors take the TAD path too, so
// their rows reduce exactly like the rows of a matrix (see softMaxCuda).
static void softmaxAlongDimension(LaunchContext *context, NDArray *input, NDArray *output, const int dimension,
                                  const bool log) {
  if (input->isEmpty()) return;
  const int rank = input->rankOf();
  // Normalize negative dimension before passing to tadForDimensions.
  // tadForDimensions treats -1 as a sentinel meaning "entire array", not "last dimension".
  const int dim = (dimension < 0) ? (rank + dimension) : dimension;

  // Every row, a length-1 axis included, is the one row contract; its length and strides are the
  // axis's own, the TAD packs supply each row's start.
  auto packX = ConstantTadHelper::getInstance().tadForDimensions(input->shapeInfo(), {(LongType)dim});
  auto packZ = ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), {(LongType)dim});
  const LongType numTads = packX->numberOfTads();
  const LongType tadLen = input->sizeAt(dim);
  if (packZ->numberOfTads() != numTads || output->sizeAt(dim) != tadLen)
    THROW_EXCEPTION("softmax (CUDA): output rows must match the input's");
  // blockAllReduce* shuffles with a full-warp mask.
  const dim3 dims = getSoftmaxDims(numTads, tadLen);
  if (dims.x == 0 || dims.y == 0 || dims.y % 32 != 0)
    THROW_EXCEPTION("softmax (CUDA): launch dimensions need at least one block of full warps");

  NDArray::prepareSpecialUse({output}, {input});
  BUILD_SINGLE_SELECTOR(input->dataType(), softMaxCudaLauncher,
                        (log, dims, context->getCudaStream(), input->specialBuffer(), packX->specialOffsets(),
                            input->strideAt(dim), output->specialBuffer(), packZ->specialOffsets(),
                            output->strideAt(dim), tadLen, numTads),
                        SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({output}, {input});
}

//////////////////////////////////////////////////////////////////////////
// softmax and logSoftmax both delegate to the single shared, floor-protected kernel above
// (softmaxAlongDimension -> softMaxCudaLauncher -> softMaxCuda<T, LOG>). Neither a vector nor a
// unit-sized softmax axis is special-cased: each is rows of the same row contract, reduced through
// the same blockAllReduceMax/blockAllReduceSum primitives as every other row.
void softmax(LaunchContext *context, NDArray *input, NDArray *output, const int dimension) {
  softmaxAlongDimension(context, input, output, dimension, false);
}

//////////////////////////////////////////////////////////////////////////
void logSoftmax(LaunchContext *context, NDArray *input, NDArray *output, const int dimension) {
  softmaxAlongDimension(context, input, output, dimension, true);
}

///////////////////////////////////////////////////////////////////
template <typename T>
void SD_KERNEL __launch_bounds__(256, 2) softMaxDerivForVectorCuda(const void *vx, const LongType *xzShapeInfo, void *vz) {
  // logic of this kernel is based on assumption gridDim = 1

  const auto x = reinterpret_cast<const T *>(vx);
  auto z = reinterpret_cast<T *>(vz);

  __shared__ LongType len;
  __shared__ int numOfIters;
  __shared__ int xzRank;
  __shared__ const LongType *xzShape;
  __shared__ const LongType *xzStride;
  __shared__ T shmem[SD_CUDA_BLOCK_SIZE];

  if (threadIdx.x == 0) {
    len = shape::length(xzShapeInfo);
    numOfIters = (len + blockDim.x - 1) / blockDim.x;  // ceil (len / blockDim.x)

    // Cache rank, shape and stride information
    xzRank = shape::rank(xzShapeInfo);
    xzShape = shape::shapeOf(xzShapeInfo);
    xzStride = shape::stride(xzShapeInfo);
  }
  __syncthreads();

  T temp = -DataTypeUtils::max<T>();

  // ************ evaluate max element in input array x ************ //
  for (int i = 0; i < numOfIters; ++i) {
    const LongType elemIdx = i * blockDim.x + threadIdx.x;
    if (elemIdx < len) {
      LongType offset;
      sd::LongType coords[SD_MAX_RANK];
      INDEX2COORDS(elemIdx, xzRank, xzShape, coords);
      COORDS2INDEX(xzRank, xzStride, coords, offset);
      shmem[threadIdx.x] = (threadIdx.x != 0) ? x[offset] : math::sd_max<T>(x[offset], temp);  // take into account max element evaluated on previous iteration and stored in temp
    } else {
      shmem[threadIdx.x] = -DataTypeUtils::max<T>();
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
      if (threadIdx.x < s) shmem[threadIdx.x] = math::sd_max<T>(shmem[threadIdx.x], shmem[threadIdx.x + s]);
      __syncthreads();
    }

    temp = shmem[0];  // save max value calculated at current iteration
  }

  const T max = temp;
  temp = 0;

  // ************ evaluate value of exp(x[offset] - max) per each element, store it to shared memory shmem ************
  // at the same evaluate sum of exponents, sum will be stored in shmem[0]
  for (int i = 0; i < numOfIters; ++i) {
    const LongType elemIdx = i * blockDim.x + threadIdx.x;
    if (elemIdx < len) {
      LongType offset;
      sd::LongType coords[SD_MAX_RANK];
      INDEX2COORDS(elemIdx, xzRank, xzShape, coords);
      COORDS2INDEX(xzRank, xzStride, coords, offset);
      z[offset] = math::sd_exp<T, T>(x[offset] - max);
      shmem[threadIdx.x] = (threadIdx.x != 0) ? z[offset] : (z[offset] + temp);  // take into account sum element evaluated on previous iteration and stored in temp
    } else {
      shmem[threadIdx.x] = 0;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
      if (threadIdx.x < s) shmem[threadIdx.x] += shmem[threadIdx.x + s];
      __syncthreads();
    }

    temp = shmem[0];  // save sum calculated at current iteration
  }

  // ************ evaluate (z[offset] / sum) and derivative z[offset] = z[offset] * (1 - z[offset]) ************ //
  for (int i = 0; i < numOfIters; ++i) {
    const LongType elemIdx = i * blockDim.x + threadIdx.x;
    if (elemIdx >= len) continue;

    LongType offset;
    sd::LongType coords[SD_MAX_RANK];
    INDEX2COORDS(elemIdx, xzRank, xzShape, coords);
    COORDS2INDEX(xzRank, xzStride, coords, offset);
    z[offset] /= shmem[0];
    z[offset] *= (1.f - z[offset]);  // derivative
  }
}
///////////////////////////////////////////////////////////////////
template <typename T>
void softMaxDerivForVectorCudaLauncher(const cudaStream_t *stream, const void *vx, const LongType *xzShapeInfo,
                                       void *vz) {
  dim3 launchDims = getLaunchDims("softmax");

  softMaxDerivForVectorCuda<T><<<launchDims.x,launchDims.y, launchDims.z, *stream>>>(vx, xzShapeInfo, vz);
  sd::DebugHelper::checkGlobalErrorCode("softmax derivative  failed");

}

///////////////////////////////////////////////////////////////////
void softmaxDerivative(LaunchContext *context, NDArray *input, NDArray *output, const int dimension) {
  const int rank = input->rankOf();
  LongType temp;

  if (shape::isCommonVector(input->shapeInfo(), temp)) {
    NDArray::prepareSpecialUse({output}, {input});
    BUILD_SINGLE_SELECTOR(
        input->dataType(), softMaxDerivForVectorCudaLauncher,
        (context->getCudaStream(), input->specialBuffer(), input->specialShapeInfo(), output->specialBuffer()),
        SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({output}, {input});
  } else {
    // All ops below are high-level NDArray operations that manage their own coherence.
    std::vector<LongType> dim = {static_cast<LongType>(dimension)};
    auto maxAlongDim = const_cast<NDArray *>(input)->reduceAlongDimension(reduce::Max, &dim, true);
    auto inputMinusMax = *input - *maxAlongDim;
    inputMinusMax->applyTransform(transform::Exp, output);  // output contains exponents temporarily
    auto sumAlongDim = output->reduceAlongDimension(reduce::Sum, &dim, true);
    *output /= *sumAlongDim;
    auto oneMinusOutput = 1.f - *output;
    *output *= *oneMinusOutput;  // derivative
    delete maxAlongDim;
    delete inputMinusMax;
    delete sumAlongDim;
    delete oneMinusOutput;
  }
}

// thresholdRelu / thresholdReluDerivative already live in helpers/cuda/legacy/relu.cu (unconflicted,
// pre-existing) with the exact same non-template signatures declared in activations.h. Defining them
// again here, as this merge conflict's R arm did, would be a duplicate (multiple-definition) symbol
// against that file, not an alternative implementation.
}  // namespace helpers
}  // namespace ops
}  // namespace sd
