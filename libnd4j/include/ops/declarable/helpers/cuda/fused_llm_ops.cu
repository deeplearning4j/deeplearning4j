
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

//
// @author Adam Gibson
//
// CUDA implementations of fused LLM operations.
// These mega-kernels optimize memory bandwidth by fusing multiple operations.
//

#include <cuda_runtime.h>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <helpers/shape.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <array/NDArray.h>
#include <execution/cuda/LaunchDims.h>
#include <types/float16.h>
#include <ops/declarable/helpers/dropout.h>
#include <ops/declarable/helpers/fused_llm_ops.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>

namespace sd {
namespace ops {
namespace helpers {

// Accumulator type: use double when T=double for full precision, float otherwise.
template <typename T>
struct AccType { using type = float; };
template <>
struct AccType<double> { using type = double; };

//////////////////////////////////////////////////////////////////////////////
// Utility device functions
//////////////////////////////////////////////////////////////////////////////

// (Unused local warp/block sum reductions removed; the RMSNorm kernel below
//  uses sd::device::blockReduceSum from device_primitives.cuh.)

// (Dead fastSigmoid/silu inline helpers removed — they duplicated sd::math::sd_sigmoid
//  and were unused after the GELU/activation paths were converted to AccType.)

//////////////////////////////////////////////////////////////////////////////
// Fused GELU Kernel - x * sigmoid(1.702 * x)
//////////////////////////////////////////////////////////////////////////////

// fused_gelu is inplaceable, so input and output may alias: no __restrict__.
// Every operand is addressed through its own shape and strides, so views and
// mixed C/F layouts are handled without a contiguity assumption.
template <typename T>
static SD_KERNEL void fusedGELUKernel(
    const T* input,
    T* output,
    const LongType totalElements,
    const LongType xRank,
    const LongType* xShape,
    const LongType* xStrides,
    const LongType zRank,
    const LongType* zShape,
    const LongType* zStrides) {

  using AccT = typename AccType<T>::type;
  const AccT scale = static_cast<AccT>(1.702);
  const AccT one = static_cast<AccT>(1);

  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < totalElements;
       i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    LongType coords[SD_MAX_RANK];
    LongType xOffset = 0;
    LongType zOffset = 0;
    INDEX2COORDS(i, xRank, xShape, coords);
    COORDS2INDEX(xRank, xStrides, coords, xOffset);
    INDEX2COORDS(i, zRank, zShape, coords);
    COORDS2INDEX(zRank, zStrides, coords, zOffset);

    // Fast GELU approximation: x * sigmoid(1.702 * x)
    const AccT x = static_cast<AccT>(input[xOffset]);
    const AccT sig = one / (one + sd::math::sd_exp<AccT, AccT>(-(scale * x)));
    output[zOffset] = static_cast<T>(x * sig);
  }
}

template <typename T>
static SD_KERNEL void fusedGELUBackwardKernel(
    const T* input,
    const T* gradOut,
    T* gradIn,
    const LongType totalElements,
    const LongType xRank,
    const LongType* xShape,
    const LongType* xStrides,
    const LongType doRank,
    const LongType* doShape,
    const LongType* doStrides,
    const LongType diRank,
    const LongType* diShape,
    const LongType* diStrides) {

  using AccT = typename AccType<T>::type;
  const AccT scale = static_cast<AccT>(1.702);
  const AccT one = static_cast<AccT>(1);

  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < totalElements;
       i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    LongType coords[SD_MAX_RANK];
    LongType xOffset = 0;
    LongType doOffset = 0;
    LongType diOffset = 0;
    INDEX2COORDS(i, xRank, xShape, coords);
    COORDS2INDEX(xRank, xStrides, coords, xOffset);
    INDEX2COORDS(i, doRank, doShape, coords);
    COORDS2INDEX(doRank, doStrides, coords, doOffset);
    INDEX2COORDS(i, diRank, diShape, coords);
    COORDS2INDEX(diRank, diStrides, coords, diOffset);

    // d/dx[x * sigmoid(1.702*x)] = sigmoid(1.702*x) + x * 1.702 * sigmoid(1.702*x) * (1 - sigmoid(1.702*x))
    const AccT x = static_cast<AccT>(input[xOffset]);
    const AccT dout = static_cast<AccT>(gradOut[doOffset]);
    const AccT sig = one / (one + sd::math::sd_exp<AccT, AccT>(-(scale * x)));
    gradIn[diOffset] = static_cast<T>(dout * (sig + x * scale * sig * (one - sig)));
  }
}

//////////////////////////////////////////////////////////////////////////////
// Fused RoPE Kernel
//////////////////////////////////////////////////////////////////////////////

template <typename T, typename P>
SD_KERNEL __launch_bounds__(256, 2) void fusedRoPEKernel(
    const T* __restrict__ input,
    T* __restrict__ output,
    const LongType batch,
    const LongType seqLen,
    const LongType numHeads,
    const LongType headDim,
    const P* __restrict__ positionPtr,
    const float freqBase,
    const float freqScale,
    const int ropeType,
    const LongType rotateDims) {

  // Each thread handles one element pair for rotation
  const LongType halfRotate = rotateDims / 2;
  const LongType idx = blockIdx.x * blockDim.x + threadIdx.x;
  const LongType totalPairs = batch * seqLen * numHeads * halfRotate;
  if (idx >= totalPairs) return;

  // Decode index
  const LongType pairIdx = idx % halfRotate;
  LongType rem = idx / halfRotate;
  const LongType h = rem % numHeads;
  rem /= numHeads;
  const LongType s = rem % seqLen;
  const LongType b = rem / seqLen;

  using AccT = typename AccType<T>::type;

  // Read position from device pointer — capture-safe (no host sync).
  const LongType pos = static_cast<LongType>(positionPtr[0]) + s;

  // Compute theta using rotateDims for frequency spacing
  AccT theta = static_cast<AccT>(pos) * static_cast<AccT>(freqScale) /
               sd::math::sd_pow<AccT, AccT, AccT>(static_cast<AccT>(freqBase),
                   static_cast<AccT>(2) * static_cast<AccT>(pairIdx) / static_cast<AccT>(rotateDims));
  AccT cosTheta = sd::math::sd_cos<AccT, AccT>(theta);
  AccT sinTheta = sd::math::sd_sin<AccT, AccT>(theta);

  // Calculate indices based on RoPE type
  LongType base = ((b * seqLen + s) * numHeads + h) * headDim;
  LongType idx1, idx2;
  if (ropeType == 0) {  // Standard (LLaMA)
    idx1 = base + pairIdx;
    idx2 = base + pairIdx + halfRotate;
  } else if (ropeType == 1) {  // NeoX
    idx1 = base + pairIdx * 2;
    idx2 = base + pairIdx * 2 + 1;
  } else {  // GPT-J
    idx1 = base + pairIdx;
    idx2 = base + pairIdx + halfRotate;
  }

  AccT x1 = static_cast<AccT>(input[idx1]);
  AccT x2 = static_cast<AccT>(input[idx2]);

  output[idx1] = static_cast<T>(x1 * cosTheta - x2 * sinTheta);
  output[idx2] = static_cast<T>(x1 * sinTheta + x2 * cosTheta);
}

template <typename T>
SD_KERNEL __launch_bounds__(256, 2) void fusedRoPEBackwardKernel(
    const T* __restrict__ gradOut,
    T* __restrict__ gradIn,
    const LongType batch,
    const LongType seqLen,
    const LongType numHeads,
    const LongType headDim,
    const int positionOffset,
    const float freqBase,
    const float freqScale,
    const int ropeType,
    const LongType rotateDims) {

  const LongType halfRotate = rotateDims / 2;
  const LongType idx = blockIdx.x * blockDim.x + threadIdx.x;
  const LongType totalPairs = batch * seqLen * numHeads * halfRotate;
  if (idx >= totalPairs) return;

  const LongType pairIdx = idx % halfRotate;
  LongType rem = idx / halfRotate;
  const LongType h = rem % numHeads;
  rem /= numHeads;
  const LongType s = rem % seqLen;
  const LongType b = rem / seqLen;

  using AccT = typename AccType<T>::type;

  const LongType pos = positionOffset + s;

  AccT theta = static_cast<AccT>(pos) * static_cast<AccT>(freqScale) /
               sd::math::sd_pow<AccT, AccT, AccT>(static_cast<AccT>(freqBase),
                   static_cast<AccT>(2) * static_cast<AccT>(pairIdx) / static_cast<AccT>(rotateDims));
  AccT cosTheta = sd::math::sd_cos<AccT, AccT>(theta);
  AccT sinTheta = sd::math::sd_sin<AccT, AccT>(theta);

  LongType base = ((b * seqLen + s) * numHeads + h) * headDim;
  LongType idx1, idx2;
  if (ropeType == 0) {
    idx1 = base + pairIdx;
    idx2 = base + pairIdx + halfRotate;
  } else if (ropeType == 1) {
    idx1 = base + pairIdx * 2;
    idx2 = base + pairIdx * 2 + 1;
  } else {
    idx1 = base + pairIdx;
    idx2 = base + pairIdx + halfRotate;
  }

  AccT g1 = static_cast<AccT>(gradOut[idx1]);
  AccT g2 = static_cast<AccT>(gradOut[idx2]);

  // Inverse rotation
  gradIn[idx1] = static_cast<T>(g1 * cosTheta + g2 * sinTheta);
  gradIn[idx2] = static_cast<T>(-g1 * sinTheta + g2 * cosTheta);
}

//////////////////////////////////////////////////////////////////////////////
// Fused RoPE with pre-computed cos/sin (cached variant)
//////////////////////////////////////////////////////////////////////////////

template <typename T, typename CS = T>
SD_KERNEL __launch_bounds__(256, 2) void fusedRoPECachedKernel(
    const T* __restrict__ input,
    const CS* __restrict__ cosValues,
    const CS* __restrict__ sinValues,
    T* __restrict__ output,
    const LongType batch,
    const LongType seqLen,
    const LongType numHeads,
    const LongType headDim,
    const LongType cosStride0,
    const LongType cosStride1,
    const LongType cosStride2,
    const int ropeType) {

  const LongType idx = blockIdx.x * blockDim.x + threadIdx.x;
  const LongType halfDim = headDim / 2;
  const LongType totalPairs = batch * seqLen * numHeads * halfDim;
  if (idx >= totalPairs) return;

  using AccT = typename AccType<T>::type;

  const LongType pairIdx = idx % halfDim;
  LongType rem = idx / halfDim;
  const LongType h = rem % numHeads;
  rem /= numHeads;
  const LongType s = rem % seqLen;
  const LongType b = rem / seqLen;

  // Index into cos/sin using their actual strides (handles 2D, 3D, or 4D with broadcast)
  const LongType csIdx = b * cosStride0 + s * cosStride1 + pairIdx * cosStride2;
  AccT cosVal = static_cast<AccT>(cosValues[csIdx]);
  AccT sinVal = static_cast<AccT>(sinValues[csIdx]);

  LongType idx1, idx2;
  if (ropeType == 0) {  // Standard (LLaMA)
    idx1 = ((b * seqLen + s) * numHeads + h) * headDim + pairIdx;
    idx2 = ((b * seqLen + s) * numHeads + h) * headDim + pairIdx + halfDim;
  } else if (ropeType == 1) {  // NeoX
    idx1 = ((b * seqLen + s) * numHeads + h) * headDim + pairIdx * 2;
    idx2 = ((b * seqLen + s) * numHeads + h) * headDim + pairIdx * 2 + 1;
  } else {  // GPT-J
    idx1 = ((b * seqLen + s) * numHeads + h) * headDim + pairIdx;
    idx2 = ((b * seqLen + s) * numHeads + h) * headDim + pairIdx + halfDim;
  }

  AccT x1 = static_cast<AccT>(input[idx1]);
  AccT x2 = static_cast<AccT>(input[idx2]);

  output[idx1] = static_cast<T>(x1 * cosVal - x2 * sinVal);
  output[idx2] = static_cast<T>(x1 * sinVal + x2 * cosVal);
}

//////////////////////////////////////////////////////////////////////////////
// Fused Bias + Dropout + Residual Kernel
// out = dropout(input + bias) + residual, bias broadcast along the last axis. Same
// arithmetic and dropout family mask (helpers/dropout.h) as the CPU helper, so the
// mask equals dropout(keepProb = 1 - dropoutProb, seed). The output may alias an
// input, so no __restrict__; the RandomGenerator is passed by value.
//////////////////////////////////////////////////////////////////////////////

template <typename T>
static SD_KERNEL void fusedBiasDropoutResidualKernel(
    const T* input,
    const LongType* inputStrides,
    const T* bias,
    const LongType biasStride,
    const T* residual,
    const LongType* residualStrides,
    T* output,
    const LongType* outputStrides,
    const LongType* shapeOf,
    const int rank,
    const LongType length,
    const LongType features,
    const bool dense,
    const bool dropout,
    graph::RandomGenerator rng,
    const double keepProb) {

  using AccT = typename AccType<T>::type;
  const AccT scale = static_cast<AccT>(dropout && keepProb > 0.0 ? 1.0 / keepProb : 1.0);
  LongType coords[SD_MAX_RANK];

  for (LongType linear = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
       linear < length;
       linear += static_cast<LongType>(gridDim.x) * blockDim.x) {
    LongType xOffset = linear, rOffset = linear, zOffset = linear;
    if (!dense) {
      INDEX2COORDS(linear, rank, shapeOf, coords);
      COORDS2INDEX(rank, inputStrides, coords, xOffset);
      COORDS2INDEX(rank, residualStrides, coords, rOffset);
      COORDS2INDEX(rank, outputStrides, coords, zOffset);
    }
    AccT value = static_cast<AccT>(input[xOffset]) + static_cast<AccT>(bias[(linear % features) * biasStride]);
    if (dropout) value = dropoutKeep(rng, linear, keepProb) ? value * scale : static_cast<AccT>(0);
    output[zOffset] = static_cast<T>(value + static_cast<AccT>(residual[rOffset]));
  }
}

//////////////////////////////////////////////////////////////////////////////
// Launcher functions
//////////////////////////////////////////////////////////////////////////////

// Grid for an element-wise grid-stride kernel: one thread per element, capped
// at the configured block count.
static dim3 fusedGeluGrid(LongType totalElements) {
  dim3 launchDims = getLaunchDims("fused_gelu");
  if (launchDims.x == 0 || launchDims.y == 0) {
    THROW_EXCEPTION("fused_gelu: launch dimensions must have non-zero grid and block sizes");
  }
  const LongType blocks = (totalElements + launchDims.y - 1) / launchDims.y;
  if (blocks < static_cast<LongType>(launchDims.x)) launchDims.x = static_cast<unsigned int>(blocks);
  return launchDims;
}

template <typename T>
static void fusedGELU_(NDArray* input, NDArray* output, LaunchContext* context) {
  const LongType totalElements = input->lengthOf();
  if (totalElements == 0) return;
  const dim3 launchDims = fusedGeluGrid(totalElements);

  // Device shape info is [rank, shape..., strides..., ...].
  const LongType xRank = input->rankOf();
  const LongType zRank = output->rankOf();
  const LongType* xShapeInfo = input->specialShapeInfo();
  const LongType* zShapeInfo = output->specialShapeInfo();

  fusedGELUKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
      reinterpret_cast<const T*>(input->specialBuffer()), reinterpret_cast<T*>(output->specialBuffer()),
      totalElements, xRank, xShapeInfo + 1, xShapeInfo + 1 + xRank, zRank, zShapeInfo + 1,
      zShapeInfo + 1 + zRank);
  DebugHelper::checkGlobalErrorCode("fusedGELUKernel failed");
}

template <typename T>
static void fusedGELUBackward_(NDArray* input, NDArray* gradOut, NDArray* gradIn, LaunchContext* context) {
  const LongType totalElements = input->lengthOf();
  if (totalElements == 0) return;
  const dim3 launchDims = fusedGeluGrid(totalElements);

  const LongType xRank = input->rankOf();
  const LongType doRank = gradOut->rankOf();
  const LongType diRank = gradIn->rankOf();
  const LongType* xShapeInfo = input->specialShapeInfo();
  const LongType* doShapeInfo = gradOut->specialShapeInfo();
  const LongType* diShapeInfo = gradIn->specialShapeInfo();

  fusedGELUBackwardKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
      reinterpret_cast<const T*>(input->specialBuffer()), reinterpret_cast<const T*>(gradOut->specialBuffer()),
      reinterpret_cast<T*>(gradIn->specialBuffer()), totalElements, xRank, xShapeInfo + 1,
      xShapeInfo + 1 + xRank, doRank, doShapeInfo + 1, doShapeInfo + 1 + doRank, diRank, diShapeInfo + 1,
      diShapeInfo + 1 + diRank);
  DebugHelper::checkGlobalErrorCode("fusedGELUBackwardKernel failed");
}

// Device-to-device pass-through copy for RoPE (pool memory): routed through the readiness-aware
// CudaMemoryPool path on the launch stream.
static void ropeCopyD2D(void* dst, const void* src, LongType totalBytes, cudaStream_t stream,
                        const char* what) {
  cudaError_t res = sd::memory::CudaMemoryPool::memcpyAsync(dst, src, static_cast<size_t>(totalBytes),
                                                           cudaMemcpyDeviceToDevice, stream);
  if (res != cudaSuccess) {
    std::string msg = std::string(what) + ": D2D copy failed: " + cudaGetErrorString(res);
    THROW_EXCEPTION(msg.c_str());
  }
}

template <typename T, typename P>
void launchFusedRoPE(
    const T* input,
    T* output,
    LongType batch,
    LongType seqLen,
    LongType numHeads,
    LongType headDim,
    const P* positionPtr,
    float freqBase,
    float freqScale,
    int ropeType,
    cudaStream_t stream,
    int rotaryDims = 0) {

  LongType rotateDims = (rotaryDims > 0 && rotaryDims < headDim) ? rotaryDims : headDim;
  LongType totalPairs = batch * seqLen * numHeads * (rotateDims / 2);
  LongType totalElements = batch * seqLen * numHeads * headDim;

  // No pairs to rotate — just copy
  if (totalPairs == 0 || rotateDims < 2) {
    LongType totalBytes = totalElements * sizeof(T);
    ropeCopyD2D(output, input, totalBytes, stream, "fusedRoPE");
    return;
  }

  // When partial rotation, copy input to output first to preserve unrotated dims
  if (rotateDims < headDim) {
    LongType totalBytes = totalElements * sizeof(T);
    ropeCopyD2D(output, input, totalBytes, stream, "fusedRoPE");
  }

  int threadsPerBlock = 256;
  int numBlocks = (totalPairs + threadsPerBlock - 1) / threadsPerBlock;

  fusedRoPEKernel<T, P><<<numBlocks, threadsPerBlock, 0, stream>>>(
      input, output, batch, seqLen, numHeads, headDim,
      positionPtr, freqBase, freqScale, ropeType, rotateDims);
  DebugHelper::checkGlobalErrorCode("fusedRoPEKernel failed");
}

template <typename T>
void launchFusedRoPEBackward(
    const T* gradOut,
    T* gradIn,
    LongType batch,
    LongType seqLen,
    LongType numHeads,
    LongType headDim,
    int positionOffset,
    float freqBase,
    float freqScale,
    int ropeType,
    cudaStream_t stream,
    int rotaryDims = 0) {

  LongType rotateDims = (rotaryDims > 0 && rotaryDims < headDim) ? rotaryDims : headDim;
  LongType totalPairs = batch * seqLen * numHeads * (rotateDims / 2);
  LongType totalElements = batch * seqLen * numHeads * headDim;

  if (totalPairs == 0 || rotateDims < 2) {
    LongType totalBytes = totalElements * sizeof(T);
    ropeCopyD2D(gradIn, gradOut, totalBytes, stream, "fusedRoPEBackward");
    return;
  }

  // When partial rotation, copy gradOut to gradIn first to preserve unrotated dims
  if (rotateDims < headDim) {
    LongType totalBytes = totalElements * sizeof(T);
    ropeCopyD2D(gradIn, gradOut, totalBytes, stream, "fusedRoPEBackward");
  }

  int threadsPerBlock = 256;
  int numBlocks = (totalPairs + threadsPerBlock - 1) / threadsPerBlock;

  fusedRoPEBackwardKernel<T><<<numBlocks, threadsPerBlock, 0, stream>>>(
      gradOut, gradIn, batch, seqLen, numHeads, headDim,
      positionOffset, freqBase, freqScale, ropeType, rotateDims);
  DebugHelper::checkGlobalErrorCode("fusedRoPEBackwardKernel failed");
}

// offset == logical C-order linear index for every element of this array.
static bool cLinearLayout(NDArray* array) {
  LongType* shapeInfo = array->shapeInfo();
  if (!shape::strideDescendingCAscendingF(shapeInfo)) return false;
  return shape::rank(shapeInfo) <= 1 || shape::order(shapeInfo) == 'c';
}

template <typename T>
static void fusedBiasDropoutResidual_(NDArray* input, NDArray* bias, NDArray* residual, NDArray* output,
                                      double keepProb, LongType seed, bool dropout, LaunchContext* context) {
  const LongType length = input->lengthOf();
  const dim3 launchDims = fusedGeluGrid(length);
  const int rank = input->rankOf();
  const bool dense = cLinearLayout(input) && cLinearLayout(residual) && cLinearLayout(output);

  // Device shape info is [rank, shape..., strides..., ...]; only the host rank is used here.
  const LongType* xShapeInfo = input->specialShapeInfo();
  const LongType* rShapeInfo = residual->specialShapeInfo();
  const LongType* zShapeInfo = output->specialShapeInfo();

  fusedBiasDropoutResidualKernel<T><<<launchDims.x, launchDims.y, 0, *context->getCudaStream()>>>(
      reinterpret_cast<const T*>(input->specialBuffer()), xShapeInfo + 1 + rank,
      reinterpret_cast<const T*>(bias->specialBuffer()), bias->strideAt(0),
      reinterpret_cast<const T*>(residual->specialBuffer()), rShapeInfo + 1 + rank,
      reinterpret_cast<T*>(output->specialBuffer()), zShapeInfo + 1 + rank, xShapeInfo + 1, rank, length,
      input->sizeAt(-1), dense, dropout, graph::RandomGenerator(DROPOUT_ROOT_SEED, seed), keepProb);
  DebugHelper::checkGlobalErrorCode("fusedBiasDropoutResidualKernel failed");
}

// Explicit instantiations
// fusedGELU_/fusedGELUBackward_: implicitly instantiated via BUILD_SINGLE_SELECTOR below.

// launchFusedRoPE: implicitly instantiated via BUILD_SINGLE_SELECTOR in fusedRoPE().

template void launchFusedRoPEBackward<float>(const float*, float*, LongType, LongType, LongType, LongType,
    int, float, float, int, cudaStream_t, int);
template void launchFusedRoPEBackward<double>(const double*, double*, LongType, LongType, LongType, LongType,
    int, float, float, int, cudaStream_t, int);
template void launchFusedRoPEBackward<float16>(const float16*, float16*, LongType, LongType, LongType, LongType,
    int, float, float, int, cudaStream_t, int);

// fusedBiasDropoutResidual_: implicitly instantiated via BUILD_SINGLE_SELECTOR in fusedBiasDropoutResidual().

//////////////////////////////////////////////////////////////////////////////
// Public API implementations
//////////////////////////////////////////////////////////////////////////////

void fusedGELU(NDArray* input, NDArray* output, LaunchContext* context) {
  NDArray::prepareSpecialUse({output}, {input});
  BUILD_SINGLE_SELECTOR(input->dataType(), fusedGELU_, (input, output, context), SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({output}, {input});
}

void fusedGELUBackward(NDArray* input, NDArray* gradOut, NDArray* gradIn, LaunchContext* context) {
  NDArray::prepareSpecialUse({gradIn}, {input, gradOut});
  BUILD_SINGLE_SELECTOR(input->dataType(), fusedGELUBackward_, (input, gradOut, gradIn, context), SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({gradIn}, {input, gradOut});
}

template <typename T, typename P>
void fusedRoPE_(NDArray* input, NDArray* output, NDArray* positionArr,
                LongType batch, LongType seqLen, LongType numHeads, LongType headDim,
                float freqBase, float freqScale, int ropeType,
                cudaStream_t stream, int rotaryDims) {
  launchFusedRoPE<T, P>(
      reinterpret_cast<const T*>(input->specialBuffer()),
      reinterpret_cast<T*>(output->specialBuffer()),
      batch, seqLen, numHeads, headDim,
      reinterpret_cast<const P*>(positionArr->specialBuffer()),
      freqBase, freqScale, ropeType, stream, rotaryDims);
}

void fusedRoPE(NDArray* input, NDArray* output, NDArray* positionArr,
               float freqBase, float freqScale, int ropeType, LaunchContext* context,
               int rotaryDims) {
  const int rank = input->rankOf();
  auto batch = input->sizeAt(0);
  auto seqLen = input->sizeAt(1);
  auto numHeads = (rank >= 4) ? input->sizeAt(2) : static_cast<LongType>(1);
  auto headDim = (rank >= 4) ? input->sizeAt(3) : input->sizeAt(2);

  NDArray::prepareSpecialUse({output}, {input, positionArr});
  auto stream = context->getCudaStream();

  BUILD_DOUBLE_SELECTOR(input->dataType(), positionArr->dataType(), fusedRoPE_,
      (input, output, positionArr, batch, seqLen, numHeads, headDim,
       freqBase, freqScale, ropeType, *stream, rotaryDims), SD_FLOAT_TYPES, SD_COMMON_TYPES);

  NDArray::registerSpecialUse({output}, {input, positionArr});
}

void fusedRoPECached(NDArray* input, NDArray* cosValues, NDArray* sinValues,
                     NDArray* output, int ropeType, LaunchContext* context) {
  const int rank = input->rankOf();
  auto batch = input->sizeAt(0);
  auto seqLen = input->sizeAt(1);
  auto numHeads = (rank >= 4) ? input->sizeAt(2) : static_cast<LongType>(1);
  auto headDim = (rank >= 4) ? input->sizeAt(3) : input->sizeAt(2);

  // cos/sin can be 2D [S, halfDim], 3D [B, S, halfDim], or 4D [B, S, 1, halfDim]
  // Compute strides for the batch, seq, and halfDim dimensions
  auto cosRank = cosValues->rankOf();
  LongType cosStride0 = 0;  // batch stride
  LongType cosStride1 = 0;  // seq stride
  LongType cosStride2 = 1;  // halfDim stride (innermost)
  if (cosRank == 2) {
    // [S, halfDim] - no batch dim, broadcast across batch
    cosStride0 = 0;
    cosStride1 = cosValues->strideAt(0);
    cosStride2 = cosValues->strideAt(1);
  } else if (cosRank == 3) {
    // [B, S, halfDim]
    cosStride0 = cosValues->strideAt(0);
    cosStride1 = cosValues->strideAt(1);
    cosStride2 = cosValues->strideAt(2);
  } else if (cosRank == 4) {
    // [B, S, 1, halfDim] - skip the broadcast head dim
    cosStride0 = cosValues->strideAt(0);
    cosStride1 = cosValues->strideAt(1);
    cosStride2 = cosValues->strideAt(3);
  }

  auto stream = context->getCudaStream();
  auto dtype = input->dataType();

  LongType totalPairs = batch * seqLen * numHeads * (headDim / 2);

  // headDim < 2 means no pairs to rotate — RoPE is a no-op, just copy input
  if (totalPairs == 0) {
    NDArray::prepareSpecialUse({output}, {input, cosValues, sinValues});
    output->assign(input);
    NDArray::registerSpecialUse({output}, {input, cosValues, sinValues});
    return;
  }

  // The kernel uses separate template types for input (T) and cos/sin (CS), reading
  // cos/sin in their native dtype and casting to float in-register. This eliminates
  // temporary NDArray allocations from ->cast() which are unsafe during CUDA graph
  // capture (the cast allocates device memory + launches a transform kernel, and the
  // delete frees/nulls the buffer — on replay the baked-in kernel reads stale addresses).
  NDArray::prepareSpecialUse({output}, {input, cosValues, sinValues});

  dim3 launchDims = getLaunchDims("fusedRopeCached");
  int threadsPerBlock = launchDims.y;
  int numBlocks = (totalPairs + threadsPerBlock - 1) / threadsPerBlock;

  auto csDtype = cosValues->dataType();

  // Dispatch: <T=input type, CS=cos/sin type>
  // The kernel reads cos/sin as CS and casts to float in-register (lines 360-361).
  if (dtype == DataType::FLOAT32 && csDtype == DataType::FLOAT32) {
    fusedRoPECachedKernel<float, float><<<numBlocks, threadsPerBlock, 0, *stream>>>(
        reinterpret_cast<const float*>(input->specialBuffer()),
        reinterpret_cast<const float*>(cosValues->specialBuffer()),
        reinterpret_cast<const float*>(sinValues->specialBuffer()),
        reinterpret_cast<float*>(output->specialBuffer()),
        batch, seqLen, numHeads, headDim, cosStride0, cosStride1, cosStride2, ropeType);
  } else if (dtype == DataType::FLOAT32 && csDtype == DataType::HALF) {
    fusedRoPECachedKernel<float, float16><<<numBlocks, threadsPerBlock, 0, *stream>>>(
        reinterpret_cast<const float*>(input->specialBuffer()),
        reinterpret_cast<const float16*>(cosValues->specialBuffer()),
        reinterpret_cast<const float16*>(sinValues->specialBuffer()),
        reinterpret_cast<float*>(output->specialBuffer()),
        batch, seqLen, numHeads, headDim, cosStride0, cosStride1, cosStride2, ropeType);
  } else if (dtype == DataType::HALF && csDtype == DataType::HALF) {
    fusedRoPECachedKernel<float16, float16><<<numBlocks, threadsPerBlock, 0, *stream>>>(
        reinterpret_cast<const float16*>(input->specialBuffer()),
        reinterpret_cast<const float16*>(cosValues->specialBuffer()),
        reinterpret_cast<const float16*>(sinValues->specialBuffer()),
        reinterpret_cast<float16*>(output->specialBuffer()),
        batch, seqLen, numHeads, headDim, cosStride0, cosStride1, cosStride2, ropeType);
  } else if (dtype == DataType::HALF && csDtype == DataType::FLOAT32) {
    fusedRoPECachedKernel<float16, float><<<numBlocks, threadsPerBlock, 0, *stream>>>(
        reinterpret_cast<const float16*>(input->specialBuffer()),
        reinterpret_cast<const float*>(cosValues->specialBuffer()),
        reinterpret_cast<const float*>(sinValues->specialBuffer()),
        reinterpret_cast<float16*>(output->specialBuffer()),
        batch, seqLen, numHeads, headDim, cosStride0, cosStride1, cosStride2, ropeType);
  } else if (dtype == DataType::DOUBLE && csDtype == DataType::DOUBLE) {
    fusedRoPECachedKernel<double, double><<<numBlocks, threadsPerBlock, 0, *stream>>>(
        reinterpret_cast<const double*>(input->specialBuffer()),
        reinterpret_cast<const double*>(cosValues->specialBuffer()),
        reinterpret_cast<const double*>(sinValues->specialBuffer()),
        reinterpret_cast<double*>(output->specialBuffer()),
        batch, seqLen, numHeads, headDim, cosStride0, cosStride1, cosStride2, ropeType);
  } else if (dtype == DataType::DOUBLE && csDtype == DataType::FLOAT32) {
    fusedRoPECachedKernel<double, float><<<numBlocks, threadsPerBlock, 0, *stream>>>(
        reinterpret_cast<const double*>(input->specialBuffer()),
        reinterpret_cast<const float*>(cosValues->specialBuffer()),
        reinterpret_cast<const float*>(sinValues->specialBuffer()),
        reinterpret_cast<double*>(output->specialBuffer()),
        batch, seqLen, numHeads, headDim, cosStride0, cosStride1, cosStride2, ropeType);
  } else if (dtype == DataType::DOUBLE && csDtype == DataType::HALF) {
    fusedRoPECachedKernel<double, float16><<<numBlocks, threadsPerBlock, 0, *stream>>>(
        reinterpret_cast<const double*>(input->specialBuffer()),
        reinterpret_cast<const float16*>(cosValues->specialBuffer()),
        reinterpret_cast<const float16*>(sinValues->specialBuffer()),
        reinterpret_cast<double*>(output->specialBuffer()),
        batch, seqLen, numHeads, headDim, cosStride0, cosStride1, cosStride2, ropeType);
  } else {
    THROW_EXCEPTION("fusedRoPECached: Unsupported data type combination");
  }

  DebugHelper::checkGlobalErrorCode("fusedRoPECachedKernel failed");
  NDArray::registerSpecialUse({output}, {input, cosValues, sinValues});
}

void fusedRoPEBackward(NDArray* gradOut, NDArray* gradIn, int positionOffset,
                       float freqBase, float freqScale, int ropeType, LaunchContext* context,
                       int rotaryDims) {
  const int rank = gradOut->rankOf();
  auto batch = gradOut->sizeAt(0);
  auto seqLen = gradOut->sizeAt(1);
  auto numHeads = (rank >= 4) ? gradOut->sizeAt(2) : static_cast<LongType>(1);
  auto headDim = (rank >= 4) ? gradOut->sizeAt(3) : gradOut->sizeAt(2);

  NDArray::prepareSpecialUse({gradIn}, {gradOut});
  auto stream = context->getCudaStream();
  auto dtype = gradOut->dataType();

  if (dtype == DataType::FLOAT32) {
    launchFusedRoPEBackward<float>(
        reinterpret_cast<const float*>(gradOut->specialBuffer()),
        reinterpret_cast<float*>(gradIn->specialBuffer()),
        batch, seqLen, numHeads, headDim,
        positionOffset, freqBase, freqScale, ropeType, *stream, rotaryDims);
  } else if (dtype == DataType::DOUBLE) {
    launchFusedRoPEBackward<double>(
        reinterpret_cast<const double*>(gradOut->specialBuffer()),
        reinterpret_cast<double*>(gradIn->specialBuffer()),
        batch, seqLen, numHeads, headDim,
        positionOffset, freqBase, freqScale, ropeType, *stream, rotaryDims);
  } else if (dtype == DataType::HALF) {
    launchFusedRoPEBackward<float16>(
        reinterpret_cast<const float16*>(gradOut->specialBuffer()),
        reinterpret_cast<float16*>(gradIn->specialBuffer()),
        batch, seqLen, numHeads, headDim,
        positionOffset, freqBase, freqScale, ropeType, *stream, rotaryDims);
  } else {
    THROW_EXCEPTION("fusedRoPEBackward: Unsupported data type");
  }

  NDArray::registerSpecialUse({gradIn}, {gradOut});
}

void fusedBiasDropoutResidual(NDArray* input, NDArray* bias, NDArray* residual,
                              NDArray* output, float dropoutProb, LongType seed,
                              bool training, LaunchContext* context) {
  if (input->lengthOf() == 0) return;
  const bool dropout = training && dropoutProb > 0.0f;
  const double keepProb = 1.0 - static_cast<double>(dropoutProb);
  NDArray::prepareSpecialUse({output}, {input, bias, residual});
  BUILD_SINGLE_SELECTOR(input->dataType(), fusedBiasDropoutResidual_,
                        (input, bias, residual, output, keepProb, seed, dropout, context), SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({output}, {input, bias, residual});
}

//////////////////////////////////////////////////////////////////////////////
// Fused bias-add kernel (applied after cuBLAS mmul)
//////////////////////////////////////////////////////////////////////////////

template <typename T>
static SD_KERNEL __launch_bounds__(256, 2) void biasAddKernel(
    T* __restrict__ output,
    const T* __restrict__ bias,
    const LongType totalRows,
    const LongType outDim) {

  const LongType idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= totalRows * outDim) return;

  const LongType col = idx % outDim;
  output[idx] = static_cast<T>(
      static_cast<float>(output[idx]) + static_cast<float>(bias[col]));
}

//////////////////////////////////////////////////////////////////////////////
// Fused attention output projection
// output = reshape(attentionOutput, [B*S, hidden_dim]) @ Wo  [+ bias]
//////////////////////////////////////////////////////////////////////////////

void fusedAttentionProjection(NDArray* attentionOutput, NDArray* Wo, NDArray* bias,
                               NDArray* output, LaunchContext* context) {
  const int rank        = attentionOutput->rankOf();
  const LongType batch  = attentionOutput->sizeAt(0);
  const LongType seqLen = attentionOutput->sizeAt(1);

  LongType hiddenDim;
  if (rank == 4) {
    hiddenDim = attentionOutput->sizeAt(2) * attentionOutput->sizeAt(3);
  } else {
    hiddenDim = attentionOutput->sizeAt(rank - 1);
  }
  const LongType outDim = Wo->sizeAt(1);

  NDArray::prepareSpecialUse({output}, {attentionOutput, Wo, bias});

  // Step 1: reshape attention output to 2D [B*S, hidden_dim]
  // copyToNewBuff=false: create a view sharing the same DataBuffer.
  // This avoids allocating new device memory + launching a copy kernel,
  // which is unsafe during CUDA graph capture (baked-in addresses from temporary
  // allocations become stale on replay). reshape() verifies contiguity internally
  // and only copies when strides are incompatible.
  std::vector<LongType> flatShape = {batch * seqLen, hiddenDim};
  NDArray* attnFlat = attentionOutput->reshape('c', flatShape, false);

  // Step 2: reshape output to 2D [B*S, out_dim]
  std::vector<LongType> outFlat2D = {batch * seqLen, outDim};
  NDArray* outFlat = output->reshape('c', outFlat2D, false);

  // Step 3: cuBLAS-backed matmul
  MmulHelper::mmul(attnFlat, Wo, outFlat, 1.0, 0.0);

  delete attnFlat;
  delete outFlat;

  // Step 4: fused bias add if bias is provided
  if (bias != nullptr) {
    auto stream = context->getCudaStream();
    auto dtype  = output->dataType();
    const LongType totalRows = batch * seqLen;

    dim3 block(256);
    dim3 grid(static_cast<unsigned int>(
        (totalRows * outDim + block.x - 1) / block.x));

    if (dtype == DataType::FLOAT32) {
      biasAddKernel<float><<<grid, block, 0, *stream>>>(
          reinterpret_cast<float*>(output->specialBuffer()),
          reinterpret_cast<const float*>(bias->specialBuffer()),
          totalRows, outDim);
    } else if (dtype == DataType::DOUBLE) {
      biasAddKernel<double><<<grid, block, 0, *stream>>>(
          reinterpret_cast<double*>(output->specialBuffer()),
          reinterpret_cast<const double*>(bias->specialBuffer()),
          totalRows, outDim);
    } else if (dtype == DataType::HALF) {
      biasAddKernel<float16><<<grid, block, 0, *stream>>>(
          reinterpret_cast<float16*>(output->specialBuffer()),
          reinterpret_cast<const float16*>(bias->specialBuffer()),
          totalRows, outDim);
    } else {
      THROW_EXCEPTION("fusedAttentionProjection: Unsupported data type for bias add");
    }
    DebugHelper::checkGlobalErrorCode("biasAddKernel failed");
  }

  NDArray::registerSpecialUse({output}, {attentionOutput, Wo, bias});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
