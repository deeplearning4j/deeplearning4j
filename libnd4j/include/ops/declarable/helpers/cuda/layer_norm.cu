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
// Trailing-axis layer normalization, forward and backward, for layer_norm's
// fused path and fused_layer_norm / fused_layer_norm_bp.
//   output = (input - mean) / sqrt(variance + epsilon) * gain [+ bias]
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_layer_norm) || NOT_EXCLUDED(OP_fused_layer_norm)
#include <algorithm>
#include <type_traits>
#include <cuda_runtime.h>
#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/kernelspec/LayerNormTemplates.h>
#include <graph/kernelspec/ReduceBlock.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <system/common.h>
#include <types/bfloat16.h>
#include <types/float16.h>
#include <ops/declarable/helpers/layer_norm.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>

namespace sd {
namespace ops {
namespace helpers {

// Accumulator: float, or double for double input. The forward arithmetic is
// the contract the Triton layer_norm emitter replays bit-exactly.
template <typename T>
struct LayerNormAcc { using type = float; };
template <>
struct LayerNormAcc<double> { using type = double; };

// The widest row block (kernelspec::layerNormRowBlock). The row kernels'
// __launch_bounds__ hold their registers to what a block this wide may use;
// the launcher rejects a wider block.
constexpr int LAYER_NORM_MAX_ROW_THREADS = 1024;

// gain and bias carry any floating dtype independently of the input; the host
// rejects every other dtype before launch.
template <typename AccT>
static SD_DEVICE SD_INLINE AccT layerNormParam(const void* ptr, int dtype, LongType offset) {
  if (dtype == static_cast<int>(DataType::FLOAT32)) {
    return static_cast<AccT>(reinterpret_cast<const float*>(ptr)[offset]);
  }
  if (dtype == static_cast<int>(DataType::DOUBLE)) {
    return static_cast<AccT>(reinterpret_cast<const double*>(ptr)[offset]);
  }
  if (dtype == static_cast<int>(DataType::HALF)) {
    return static_cast<AccT>(static_cast<float>(reinterpret_cast<const float16*>(ptr)[offset]));
  }
  return static_cast<AccT>(static_cast<float>(reinterpret_cast<const bfloat16*>(ptr)[offset]));
}

// Rows are logical leading coordinates, not row * strideAt(-2). Buffer
// pointers already include the view base offset. Computed without a
// coords[SD_MAX_RANK] stack array so kernels stay at STACK:0.
static SD_DEVICE SD_INLINE LongType layerNormRowOffset(LongType row, const LongType* info) {
  const int leadingRank = shape::rank(info) - 1;
  const LongType* sh = shape::shapeOf(info);
  const LongType* st = shape::stride(info);
  LongType rem = row;
  LongType offset = 0;
  for (int d = leadingRank - 1; d >= 0; --d) {
    const LongType dim = sh[d];
    const LongType q = rem / dim;
    const LongType coord = rem - q * dim;
    rem = q;
    offset += coord * st[d];
  }
  return offset;
}

static SD_DEVICE SD_INLINE LongType layerNormLastStride(const LongType* info) {
  return shape::stride(info)[shape::rank(info) - 1];
}

// The kernels' lane of kernelspec/LayerNormTemplates.h, with the default
// LayerNormProductSum: a product and the sum it feeds round separately, as
// every artifact does (nvcc --fmad=false, CudaConfiguration.cmake) and every
// graph lane declares (NativeFmaPolicy::SEPARATE, FmaSumContraction.h). The
// variance sum's product meets the running sum across a reduce boundary no
// lane can contract, so a pinned fma here would be arithmetic no compiled
// layer_norm reproduces. The CPU helper uses the same lane.
// Z is the type a STORED step rounds to.
template <typename AccT, typename Z = AccT>
using LayerNormLane = kernelspec::ScalarLayerNormLane<AccT, Z>;

// Fast path for contiguous C-order rows with rowLen <= blockDim.x and gain/bias
// matching input dtype T (e.g. ViT 768, LLM 576/1024): 1 element per thread,
// zero runtime param-dtype branches, loop-invariant gain/bias in registers, and
// STACK:0 (eliminating the general kernel's 128B/thread local-memory spill).
// Preserves exact layerNormRowBlock threads, blockReduceSum tree, and
// LayerNormLane arithmetic bit-for-bit.
template <typename T, typename Z, bool STORED, bool HasBias>
static SD_KERNEL __launch_bounds__(LAYER_NORM_MAX_ROW_THREADS) void layerNormDenseSingleElemKernel(
    const T* __restrict__ input, const T* __restrict__ gain, const T* __restrict__ bias,
    Z* __restrict__ output, LongType numRows, LongType rowLen,
    typename LayerNormAcc<T>::type epsilon) {
  using AccT = typename LayerNormAcc<T>::type;
  extern __shared__ double layerNormShared[];
  AccT* sdata = reinterpret_cast<AccT*>(layerNormShared);
  __shared__ AccT mean;
  __shared__ AccT scale;
  const LayerNormLane<AccT> lane{};
  const LayerNormLane<AccT, Z> storedLane{};

  const LongType tid = static_cast<LongType>(threadIdx.x);
  const bool active = (tid < rowLen);
  const AccT g = active ? static_cast<AccT>(gain[tid]) : static_cast<AccT>(0);
  const AccT b = (HasBias && active) ? static_cast<AccT>(bias[tid]) : static_cast<AccT>(0);

  for (LongType row = blockIdx.x; row < numRows; row += gridDim.x) {
    const LongType off = row * rowLen + tid;
    const AccT v = active ? static_cast<AccT>(input[off]) : static_cast<AccT>(0);
    // static_cast<AccT>(0) + v matches threadSum = 0; threadSum += v0; bit-for-bit even for -0.0.
    const AccT threadSum = active ? (static_cast<AccT>(0) + v) : static_cast<AccT>(0);
    const AccT totalSum = sd::device::blockReduceSum(threadSum, sdata);
    if (threadIdx.x == 0) mean = kernelspec::layerNormMean(lane, totalSum, static_cast<AccT>(rowLen));
    __syncthreads();
    const AccT meanVal = mean;

    const AccT threadVar =
        active ? kernelspec::layerNormVarianceStep(lane, static_cast<AccT>(0), v, meanVal) : static_cast<AccT>(0);
    const AccT totalVar = sd::device::blockReduceSum(threadVar, sdata);
    if (threadIdx.x == 0) {
      if constexpr (STORED) {
        scale = kernelspec::layerNormStoredStdev(storedLane, totalVar, static_cast<AccT>(rowLen), epsilon);
      } else {
        scale = kernelspec::layerNormInvStd(lane, totalVar, static_cast<AccT>(rowLen), epsilon);
      }
    }
    __syncthreads();
    const AccT scaleVal = scale;

    if (active) {
      if constexpr (STORED) {
        const AccT quotient = kernelspec::layerNormStoredQuotient(storedLane, v, meanVal, scaleVal);
        const AccT value = HasBias ? kernelspec::layerNormStoredScaleShift(storedLane, quotient, g, b)
                                   : kernelspec::layerNormStoredScale(storedLane, quotient, g);
        output[off] = static_cast<Z>(value);
      } else if constexpr (HasBias) {
        const AccT normalized = kernelspec::layerNormNormalized(lane, v, meanVal, scaleVal);
        output[off] = static_cast<Z>(kernelspec::layerNormScaleShift(lane, normalized, g, b));
      } else {
        const AccT normalized = kernelspec::layerNormNormalized(lane, v, meanVal, scaleVal);
        output[off] = static_cast<Z>(kernelspec::layerNormScale(lane, normalized, g));
      }
    }
    if (row + gridDim.x < numRows) {
      __syncthreads();
    }
  }
}

//////////////////////////////////////////////////////////////////////////////
// Forward: one block per row (grid-stride). Pass 1 reduces the mean, pass 2
// the centered variance, pass 3 normalizes, scales and shifts. The output takes
// any floating dtype. FUSED rounds each value once from the accumulator into
// it; STORED rounds each step of LayerNormValue::STORED to Z.
template <typename T, typename Z, bool STORED>
static SD_KERNEL __launch_bounds__(LAYER_NORM_MAX_ROW_THREADS) void layerNormKernel(const T* input, const void* gain, const void* bias, Z* output,
                                      const LongType* xInfo, const LongType* zInfo,
                                      LongType gs, LongType bs, int gainDtype, int biasDtype,
                                      LongType numRows, LongType rowLen,
                                      typename LayerNormAcc<T>::type epsilon,
                                      bool xDenseC, bool zDenseC) {
  using AccT = typename LayerNormAcc<T>::type;
  extern __shared__ double layerNormShared[];
  AccT* sdata = reinterpret_cast<AccT*>(layerNormShared);
  __shared__ AccT mean;
  // FUSED: invStd. STORED: stdev.
  __shared__ AccT scale;
  const LongType xs = xDenseC ? 1 : layerNormLastStride(xInfo);
  const LongType zs = zDenseC ? 1 : layerNormLastStride(zInfo);
  const LayerNormLane<AccT> lane{};
  // STORED rounds each step to Z. When Z is AccT its store is no rounding, so
  // roundedMultiplyAdd feeds the unrounded product to the bias add as one fma.
  const LayerNormLane<AccT, Z> storedLane{};

  const LongType bd = static_cast<LongType>(blockDim.x);
  const LongType tid = static_cast<LongType>(threadIdx.x);
  // Up to 4 explicit scalar registers cover rowLen <= 4 * blockDim.x (<= 1024 at 256
  // threads, including ViT 768 & LLM 576/1024) in a single VRAM read at STACK:0.
  const bool useReg4 = (rowLen <= bd * 4);

  for (LongType row = blockIdx.x; row < numRows; row += gridDim.x) {
    const T* inputRow = input + (xDenseC ? row * rowLen : layerNormRowOffset(row, xInfo));
    Z* outputRow = output + (zDenseC ? row * rowLen : layerNormRowOffset(row, zInfo));

    if (useReg4) {
      const LongType i0 = tid;
      const LongType i1 = tid + bd;
      const LongType i2 = tid + bd * 2;
      const LongType i3 = tid + bd * 3;
      AccT v0 = 0, v1 = 0, v2 = 0, v3 = 0;
      AccT threadSum = static_cast<AccT>(0);
      if (i0 < rowLen) { v0 = static_cast<AccT>(inputRow[i0 * xs]); threadSum += v0; }
      if (i1 < rowLen) { v1 = static_cast<AccT>(inputRow[i1 * xs]); threadSum += v1; }
      if (i2 < rowLen) { v2 = static_cast<AccT>(inputRow[i2 * xs]); threadSum += v2; }
      if (i3 < rowLen) { v3 = static_cast<AccT>(inputRow[i3 * xs]); threadSum += v3; }
      const AccT totalSum = sd::device::blockReduceSum(threadSum, sdata);
      if (threadIdx.x == 0) mean = kernelspec::layerNormMean(lane, totalSum, static_cast<AccT>(rowLen));
      __syncthreads();
      const AccT meanVal = mean;

      AccT threadVar = static_cast<AccT>(0);
      if (i0 < rowLen) threadVar = kernelspec::layerNormVarianceStep(lane, threadVar, v0, meanVal);
      if (i1 < rowLen) threadVar = kernelspec::layerNormVarianceStep(lane, threadVar, v1, meanVal);
      if (i2 < rowLen) threadVar = kernelspec::layerNormVarianceStep(lane, threadVar, v2, meanVal);
      if (i3 < rowLen) threadVar = kernelspec::layerNormVarianceStep(lane, threadVar, v3, meanVal);
      const AccT totalVar = sd::device::blockReduceSum(threadVar, sdata);
      if (threadIdx.x == 0) {
        if constexpr (STORED) {
          scale = kernelspec::layerNormStoredStdev(storedLane, totalVar, static_cast<AccT>(rowLen), epsilon);
        } else {
          scale = kernelspec::layerNormInvStd(lane, totalVar, static_cast<AccT>(rowLen), epsilon);
        }
      }
      __syncthreads();
      const AccT scaleVal = scale;

      auto writeNorm = [&](LongType i, AccT v) {
        if constexpr (STORED) {
          const AccT quotient = kernelspec::layerNormStoredQuotient(storedLane, v, meanVal, scaleVal);
          if (gain == nullptr) {
            outputRow[i * zs] = static_cast<Z>(quotient);
          } else {
            const AccT g = layerNormParam<AccT>(gain, gainDtype, i * gs);
            const AccT value =
                bias != nullptr
                    ? kernelspec::layerNormStoredScaleShift(storedLane, quotient, g,
                                                            layerNormParam<AccT>(bias, biasDtype, i * bs))
                    : kernelspec::layerNormStoredScale(storedLane, quotient, g);
            outputRow[i * zs] = static_cast<Z>(value);
          }
        } else if (gain == nullptr) {
          const AccT normalized = kernelspec::layerNormNormalized(lane, v, meanVal, scaleVal);
          outputRow[i * zs] = static_cast<Z>(normalized);
        } else if (bias != nullptr) {
          const AccT normalized = kernelspec::layerNormNormalized(lane, v, meanVal, scaleVal);
          const AccT g = layerNormParam<AccT>(gain, gainDtype, i * gs);
          const AccT b = layerNormParam<AccT>(bias, biasDtype, i * bs);
          outputRow[i * zs] = static_cast<Z>(kernelspec::layerNormScaleShift(lane, normalized, g, b));
        } else {
          const AccT normalized = kernelspec::layerNormNormalized(lane, v, meanVal, scaleVal);
          const AccT g = layerNormParam<AccT>(gain, gainDtype, i * gs);
          outputRow[i * zs] = static_cast<Z>(kernelspec::layerNormScale(lane, normalized, g));
        }
      };
      if (i0 < rowLen) writeNorm(i0, v0);
      if (i1 < rowLen) writeNorm(i1, v1);
      if (i2 < rowLen) writeNorm(i2, v2);
      if (i3 < rowLen) writeNorm(i3, v3);
      __syncthreads();
      continue;
    }

    AccT threadSum = static_cast<AccT>(0);
    for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
      threadSum += static_cast<AccT>(inputRow[i * xs]);
    }
    const AccT totalSum = sd::device::blockReduceSum(threadSum, sdata);
    if (threadIdx.x == 0) mean = kernelspec::layerNormMean(lane, totalSum, static_cast<AccT>(rowLen));
    // Publishes mean and retires warp 0's reads of sdata before pass 2 reuses it.
    __syncthreads();

    AccT threadVar = static_cast<AccT>(0);
    for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
      threadVar = kernelspec::layerNormVarianceStep(lane, threadVar, static_cast<AccT>(inputRow[i * xs]), mean);
    }
    const AccT totalVar = sd::device::blockReduceSum(threadVar, sdata);
    if (threadIdx.x == 0) {
      if constexpr (STORED) {
        scale = kernelspec::layerNormStoredStdev(storedLane, totalVar, static_cast<AccT>(rowLen), epsilon);
      } else {
        scale = kernelspec::layerNormInvStd(lane, totalVar, static_cast<AccT>(rowLen), epsilon);
      }
    }
    __syncthreads();

    if constexpr (STORED) {
      for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
        const AccT quotient =
            kernelspec::layerNormStoredQuotient(storedLane, static_cast<AccT>(inputRow[i * xs]), mean, scale);
        if (gain == nullptr) {
          outputRow[i * zs] = static_cast<Z>(quotient);
        } else {
          const AccT g = layerNormParam<AccT>(gain, gainDtype, i * gs);
          const AccT value =
              bias != nullptr
                  ? kernelspec::layerNormStoredScaleShift(storedLane, quotient, g,
                                                          layerNormParam<AccT>(bias, biasDtype, i * bs))
                  : kernelspec::layerNormStoredScale(storedLane, quotient, g);
          outputRow[i * zs] = static_cast<Z>(value);
        }
      }
    } else if (gain == nullptr) {
      for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
        const AccT normalized = kernelspec::layerNormNormalized(lane, static_cast<AccT>(inputRow[i * xs]), mean, scale);
        outputRow[i * zs] = static_cast<Z>(normalized);
      }
    } else if (bias != nullptr) {
      for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
        const AccT normalized = kernelspec::layerNormNormalized(lane, static_cast<AccT>(inputRow[i * xs]), mean, scale);
        const AccT g = layerNormParam<AccT>(gain, gainDtype, i * gs);
        const AccT b = layerNormParam<AccT>(bias, biasDtype, i * bs);
        outputRow[i * zs] = static_cast<Z>(kernelspec::layerNormScaleShift(lane, normalized, g, b));
      }
    } else {
      for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
        const AccT normalized = kernelspec::layerNormNormalized(lane, static_cast<AccT>(inputRow[i * xs]), mean, scale);
        const AccT g = layerNormParam<AccT>(gain, gainDtype, i * gs);
        outputRow[i * zs] = static_cast<Z>(kernelspec::layerNormScale(lane, normalized, g));
      }
    }
    // mean, invStd and sdata belong to this row until every lane is done.
    __syncthreads();
  }
}

//////////////////////////////////////////////////////////////////////////////
// Backward 1/3: per-row mean and invStd, reduced exactly as the forward
// kernel does, so xhat here equals the forward's normalized value.
template <typename T>
static SD_KERNEL __launch_bounds__(LAYER_NORM_MAX_ROW_THREADS) void layerNormStatsKernel(const T* input, const LongType* xInfo, LongType numRows,
                                           LongType rowLen, typename LayerNormAcc<T>::type epsilon,
                                           typename LayerNormAcc<T>::type* stats, bool xDenseC) {
  using AccT = typename LayerNormAcc<T>::type;
  extern __shared__ double layerNormShared[];
  AccT* sdata = reinterpret_cast<AccT*>(layerNormShared);
  __shared__ AccT mean;
  const LongType xs = xDenseC ? 1 : layerNormLastStride(xInfo);
  const LayerNormLane<AccT> lane{};

  const LongType bd = static_cast<LongType>(blockDim.x);
  const LongType tid = static_cast<LongType>(threadIdx.x);
  const bool useReg4 = (rowLen <= bd * 4);

  for (LongType row = blockIdx.x; row < numRows; row += gridDim.x) {
    const T* inputRow = input + (xDenseC ? row * rowLen : layerNormRowOffset(row, xInfo));
    if (useReg4) {
      const LongType i0 = tid;
      const LongType i1 = tid + bd;
      const LongType i2 = tid + bd * 2;
      const LongType i3 = tid + bd * 3;
      AccT v0 = 0, v1 = 0, v2 = 0, v3 = 0;
      AccT threadSum = static_cast<AccT>(0);
      if (i0 < rowLen) { v0 = static_cast<AccT>(inputRow[i0 * xs]); threadSum += v0; }
      if (i1 < rowLen) { v1 = static_cast<AccT>(inputRow[i1 * xs]); threadSum += v1; }
      if (i2 < rowLen) { v2 = static_cast<AccT>(inputRow[i2 * xs]); threadSum += v2; }
      if (i3 < rowLen) { v3 = static_cast<AccT>(inputRow[i3 * xs]); threadSum += v3; }
      const AccT totalSum = sd::device::blockReduceSum(threadSum, sdata);
      if (threadIdx.x == 0) mean = kernelspec::layerNormMean(lane, totalSum, static_cast<AccT>(rowLen));
      __syncthreads();
      const AccT meanVal = mean;

      AccT threadVar = static_cast<AccT>(0);
      if (i0 < rowLen) threadVar = kernelspec::layerNormVarianceStep(lane, threadVar, v0, meanVal);
      if (i1 < rowLen) threadVar = kernelspec::layerNormVarianceStep(lane, threadVar, v1, meanVal);
      if (i2 < rowLen) threadVar = kernelspec::layerNormVarianceStep(lane, threadVar, v2, meanVal);
      if (i3 < rowLen) threadVar = kernelspec::layerNormVarianceStep(lane, threadVar, v3, meanVal);
      const AccT totalVar = sd::device::blockReduceSum(threadVar, sdata);
      if (threadIdx.x == 0) {
        stats[2 * row] = meanVal;
        stats[2 * row + 1] = kernelspec::layerNormInvStd(lane, totalVar, static_cast<AccT>(rowLen), epsilon);
      }
      __syncthreads();
      continue;
    }

    AccT threadSum = static_cast<AccT>(0);
    for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
      threadSum += static_cast<AccT>(inputRow[i * xs]);
    }
    const AccT totalSum = sd::device::blockReduceSum(threadSum, sdata);
    if (threadIdx.x == 0) mean = kernelspec::layerNormMean(lane, totalSum, static_cast<AccT>(rowLen));
    __syncthreads();

    AccT threadVar = static_cast<AccT>(0);
    for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
      threadVar = kernelspec::layerNormVarianceStep(lane, threadVar, static_cast<AccT>(inputRow[i * xs]), mean);
    }
    const AccT totalVar = sd::device::blockReduceSum(threadVar, sdata);
    if (threadIdx.x == 0) {
      stats[2 * row] = mean;
      stats[2 * row + 1] = kernelspec::layerNormInvStd(lane, totalVar, static_cast<AccT>(rowLen), epsilon);
    }
    __syncthreads();
  }
}

// Backward 2/3: parameter-gradient partials. Work item (chunk, column) sums
// its chunk's rows in order; the partials are laid out [chunk, column].
// Chunk t's row range [rowStart, rowEnd) is exactly
// samediff::ThreadsHelper::threadRange(0, numRows, 1, t, numChunks, from, to)
// (Threads.cpp) would give: every chunk but the last floor(numRows /
// numChunks) rows, the last absorbing the remainder. Device code cannot call
// that host function, so this inlines the identical formula --
// kernelspec::layerNormParamChunks(numRows) (ReduceBlock.h) declares
// `numChunks` once for this kernel, native CPU (helpers/cpu/layer_norm.cpp)
// and the KernelSpec row's nativeNormParamOrder alike, so every reader
// partitions the same numRows into the same boundaries.
template <typename T>
static SD_KERNEL void layerNormParamPartialKernel(const T* input, const T* gradOut,
                                                  const LongType* xInfo, const LongType* dyInfo,
                                                  const typename LayerNormAcc<T>::type* stats,
                                                  LongType numRows, LongType rowLen, LongType numChunks,
                                                  typename LayerNormAcc<T>::type* gainPartial,
                                                  typename LayerNormAcc<T>::type* biasPartial,
                                                  bool xDenseC, bool dyDenseC) {
  using AccT = typename LayerNormAcc<T>::type;
  const LongType xs = xDenseC ? 1 : layerNormLastStride(xInfo);
  const LongType dys = dyDenseC ? 1 : layerNormLastStride(dyInfo);
  const LongType total = numChunks * rowLen;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  const LongType perChunk = numRows / numChunks;
  const LayerNormLane<AccT> lane{};
  for (LongType work = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; work < total; work += step) {
    const LongType chunk = work / rowLen;
    const LongType col = work - chunk * rowLen;
    const LongType rowStart = chunk * perChunk;
    const LongType rowEnd = (chunk + 1 == numChunks) ? numRows : rowStart + perChunk;
    AccT gainSum = static_cast<AccT>(0);
    AccT biasSum = static_cast<AccT>(0);
    if (xDenseC && dyDenseC) {
      for (LongType row = rowStart; row < rowEnd; ++row) {
        const LongType off = row * rowLen + col;
        const AccT dy = static_cast<AccT>(gradOut[off]);
        const AccT x = static_cast<AccT>(input[off]);
        const AccT xhat = kernelspec::layerNormNormalized(lane, x, stats[2 * row], stats[2 * row + 1]);
        gainSum += kernelspec::layerNormGainGradientTerm(lane, dy, xhat);
        biasSum += dy;
      }
    } else {
      for (LongType row = rowStart; row < rowEnd; ++row) {
        const LongType dyo = dyDenseC ? row * rowLen : layerNormRowOffset(row, dyInfo);
        const LongType xo = xDenseC ? row * rowLen : layerNormRowOffset(row, xInfo);
        const AccT dy = static_cast<AccT>(gradOut[dyo + col * dys]);
        const AccT x = static_cast<AccT>(input[xo + col * xs]);
        const AccT xhat = kernelspec::layerNormNormalized(lane, x, stats[2 * row], stats[2 * row + 1]);
        gainSum += kernelspec::layerNormGainGradientTerm(lane, dy, xhat);
        biasSum += dy;
      }
    }
    gainPartial[work] = gainSum;
    if (biasPartial != nullptr) biasPartial[work] = biasSum;
  }
}

// Folds the partials of each column in chunk order.
template <typename AccT>
static SD_KERNEL void layerNormParamFinalKernel(const AccT* gainPartial, const AccT* biasPartial,
                                                LongType numChunks, LongType rowLen,
                                                AccT* gainSum, AccT* biasSum) {
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType col = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; col < rowLen; col += step) {
    AccT g = static_cast<AccT>(0);
    AccT b = static_cast<AccT>(0);
    for (LongType chunk = 0; chunk < numChunks; ++chunk) {
      g += gainPartial[chunk * rowLen + col];
      if (biasPartial != nullptr) b += biasPartial[chunk * rowLen + col];
    }
    gainSum[col] = g;
    if (biasSum != nullptr) biasSum[col] = b;
  }
}

// Backward 3/3: dx = invStd * (a - mean(a) - xhat * mean(a * xhat)) with
// a = dy * gain. Runs last, after every read of input and gradOut by the
// parameter reduction, and reads each row fully before writing it.
template <typename T>
static SD_KERNEL __launch_bounds__(LAYER_NORM_MAX_ROW_THREADS) void layerNormInputGradKernel(const T* input, const T* gradOut, const void* gain, T* gradInput,
                                               const LongType* xInfo, const LongType* dyInfo,
                                               const LongType* dxInfo, LongType gs, int gainDtype,
                                               const typename LayerNormAcc<T>::type* stats,
                                               LongType numRows, LongType rowLen,
                                               bool xDenseC, bool dyDenseC, bool dxDenseC) {
  using AccT = typename LayerNormAcc<T>::type;
  extern __shared__ double layerNormShared[];
  AccT* scratch = reinterpret_cast<AccT*>(layerNormShared);
  const LongType xs = xDenseC ? 1 : layerNormLastStride(xInfo);
  const LongType dys = dyDenseC ? 1 : layerNormLastStride(dyInfo);
  const LongType dxs = dxDenseC ? 1 : layerNormLastStride(dxInfo);
  const LayerNormLane<AccT> lane{};

  const LongType bd = static_cast<LongType>(blockDim.x);
  const LongType tid = static_cast<LongType>(threadIdx.x);
  const bool useReg4 = (rowLen <= bd * 4);

  for (LongType row = blockIdx.x; row < numRows; row += gridDim.x) {
    const T* inputRow = input + (xDenseC ? row * rowLen : layerNormRowOffset(row, xInfo));
    const T* gradOutRow = gradOut + (dyDenseC ? row * rowLen : layerNormRowOffset(row, dyInfo));
    T* gradInputRow = gradInput + (dxDenseC ? row * rowLen : layerNormRowOffset(row, dxInfo));
    const AccT mean = stats[2 * row];
    const AccT invStd = stats[2 * row + 1];

    if (useReg4) {
      const LongType i0 = tid;
      const LongType i1 = tid + bd;
      const LongType i2 = tid + bd * 2;
      const LongType i3 = tid + bd * 3;
      AccT a0 = 0, a1 = 0, a2 = 0, a3 = 0;
      AccT xh0 = 0, xh1 = 0, xh2 = 0, xh3 = 0;
      AccT sumA = static_cast<AccT>(0);
      AccT sumAX = static_cast<AccT>(0);
      auto loadPair = [&](LongType i, AccT& aOut, AccT& xhOut) {
        aOut = kernelspec::layerNormNormalizedGradient(lane, static_cast<AccT>(gradOutRow[i * dys]),
                                                       layerNormParam<AccT>(gain, gainDtype, i * gs));
        xhOut = kernelspec::layerNormNormalized(lane, static_cast<AccT>(inputRow[i * xs]), mean, invStd);
        sumA += aOut;
        sumAX += kernelspec::layerNormNormalizedGradientMoment(lane, aOut, xhOut);
      };
      if (i0 < rowLen) loadPair(i0, a0, xh0);
      if (i1 < rowLen) loadPair(i1, a1, xh1);
      if (i2 < rowLen) loadPair(i2, a2, xh2);
      if (i3 < rowLen) loadPair(i3, a3, xh3);
      const AccT meanA =
          kernelspec::layerNormMean(lane, sd::device::blockAllReduceSum(sumA, scratch), static_cast<AccT>(rowLen));
      const AccT meanAX =
          kernelspec::layerNormMean(lane, sd::device::blockAllReduceSum(sumAX, scratch), static_cast<AccT>(rowLen));

      if (i0 < rowLen)
        gradInputRow[i0 * dxs] = static_cast<T>(kernelspec::layerNormInputGradient(lane, a0, xh0, meanA, meanAX, invStd));
      if (i1 < rowLen)
        gradInputRow[i1 * dxs] = static_cast<T>(kernelspec::layerNormInputGradient(lane, a1, xh1, meanA, meanAX, invStd));
      if (i2 < rowLen)
        gradInputRow[i2 * dxs] = static_cast<T>(kernelspec::layerNormInputGradient(lane, a2, xh2, meanA, meanAX, invStd));
      if (i3 < rowLen)
        gradInputRow[i3 * dxs] = static_cast<T>(kernelspec::layerNormInputGradient(lane, a3, xh3, meanA, meanAX, invStd));
      continue;
    }

    AccT sumA = static_cast<AccT>(0);
    AccT sumAX = static_cast<AccT>(0);
    for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
      const AccT a = kernelspec::layerNormNormalizedGradient(lane, static_cast<AccT>(gradOutRow[i * dys]),
                                                             layerNormParam<AccT>(gain, gainDtype, i * gs));
      const AccT xhat = kernelspec::layerNormNormalized(lane, static_cast<AccT>(inputRow[i * xs]), mean, invStd);
      sumA += a;
      sumAX += kernelspec::layerNormNormalizedGradientMoment(lane, a, xhat);
    }
    // blockAllReduceSum broadcasts to every lane and ends with a barrier.
    const AccT meanA =
        kernelspec::layerNormMean(lane, sd::device::blockAllReduceSum(sumA, scratch), static_cast<AccT>(rowLen));
    const AccT meanAX =
        kernelspec::layerNormMean(lane, sd::device::blockAllReduceSum(sumAX, scratch), static_cast<AccT>(rowLen));

    for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
      const AccT a = kernelspec::layerNormNormalizedGradient(lane, static_cast<AccT>(gradOutRow[i * dys]),
                                                             layerNormParam<AccT>(gain, gainDtype, i * gs));
      const AccT xhat = kernelspec::layerNormNormalized(lane, static_cast<AccT>(inputRow[i * xs]), mean, invStd);
      gradInputRow[i * dxs] =
          static_cast<T>(kernelspec::layerNormInputGradient(lane, a, xhat, meanA, meanAX, invStd));
    }
  }
}

//////////////////////////////////////////////////////////////////////////////
// Host side
//////////////////////////////////////////////////////////////////////////////
struct LayerNormLaunchLimits {
  int maxGridX = 0;
  int maxThreads = 0;
  int maxBlockX = 0;
};

static LayerNormLaunchLimits layerNormLaunchLimits(LaunchContext* context) {
  static LayerNormLaunchLimits cached[16];
  static bool cachedValid[16] = {};
  const int device = context->getDeviceID();
  if (device >= 0 && device < 16 && cachedValid[device]) {
    return cached[device];
  }
  LayerNormLaunchLimits limits;
  if (cudaDeviceGetAttribute(&limits.maxGridX, cudaDevAttrMaxGridDimX, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&limits.maxThreads, cudaDevAttrMaxThreadsPerBlock, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&limits.maxBlockX, cudaDevAttrMaxBlockDimX, device) != cudaSuccess) {
    THROW_EXCEPTION("layerNorm (CUDA): cannot query device launch limits");
  }
  if (device >= 0 && device < 16) {
    cached[device] = limits;
    cachedValid[device] = true;
  }
  return limits;
}

// Threads per row block: the layer_norm row block every lowering lane
// reproduces (kernelspec/ReduceBlock.h), in whole warps as
// device::blockReduceSum needs.
static int layerNormRowThreads(LongType rowLen, const LayerNormLaunchLimits& limits) {
  const int threads = kernelspec::resolveReduceBlock(kernelspec::layerNormRowBlock(), rowLen).threads;
  if (threads > LAYER_NORM_MAX_ROW_THREADS || threads > limits.maxThreads || threads > limits.maxBlockX) {
    THROW_EXCEPTION("layerNorm (CUDA): the row block needs more threads than the device allows");
  }
  return threads;
}

static unsigned int layerNormRowBlocks(LongType numRows, const LayerNormLaunchLimits& limits) {
  return static_cast<unsigned int>(std::min<LongType>(numRows, limits.maxGridX));
}

// Element-wise launch family for the column reductions; validated before use.
static dim3 layerNormColumnDims(const LayerNormLaunchLimits& limits) {
  const dim3 dims = getLaunchDims("pairwiseTransforms");
  if (dims.x == 0 || dims.x > static_cast<unsigned int>(limits.maxGridX) || dims.y == 0 ||
      dims.y > static_cast<unsigned int>(limits.maxThreads) || dims.y > static_cast<unsigned int>(limits.maxBlockX)) {
    THROW_EXCEPTION("layerNorm (CUDA): invalid pairwiseTransforms launch dimensions");
  }
  return dims;
}

static unsigned int layerNormColumnBlocks(LongType work, const dim3& dims) {
  return static_cast<unsigned int>(std::min<LongType>(dims.x, (work + dims.y - 1) / dims.y));
}

static void checkLayerNormParam(NDArray* param, LongType rowLen, const char* message) {
  if (param == nullptr) return;
  const auto dtype = param->dataType();
  const bool floating = dtype == DataType::FLOAT32 || dtype == DataType::DOUBLE ||
                        dtype == DataType::HALF || dtype == DataType::BFLOAT16;
  if (!floating || param->rankOf() != 1 || param->lengthOf() != rowLen) THROW_EXCEPTION(message);
}

template <typename T, typename Z>
static void launchLayerNorm(NDArray* input, NDArray* gain, NDArray* bias, NDArray* output, double epsilon,
                            LayerNormValue value, LaunchContext* context) {
  using AccT = typename LayerNormAcc<T>::type;
  const LongType rowLen = input->sizeAt(-1);
  const LongType numRows = input->lengthOf() / rowLen;
  const auto limits = layerNormLaunchLimits(context);
  const int threads = layerNormRowThreads(rowLen, limits);
  const size_t shared = static_cast<size_t>(threads / sd::device::WARP_SIZE) * sizeof(AccT);
  auto* stream = context->getCudaStream();
  const bool xDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(input->shapeInfo()).isDenseC();
  const bool zDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(output->shapeInfo()).isDenseC();
  const LongType gs = gain != nullptr ? gain->strideAt(0) : 1;
  const LongType bs = bias != nullptr ? bias->strideAt(0) : 1;
  const bool sameParamDtype =
      (gain != nullptr && gain->dataType() == input->dataType()) &&
      (bias == nullptr || bias->dataType() == input->dataType());
  if (xDenseC && zDenseC && gain != nullptr && gs == 1 && bs == 1 && sameParamDtype &&
      rowLen <= static_cast<LongType>(threads)) {
    const unsigned int blocks = layerNormRowBlocks(numRows, limits);
    const auto* xPtr = static_cast<const T*>(input->specialBuffer());
    const auto* gPtr = static_cast<const T*>(gain->specialBuffer());
    const auto* bPtr = bias != nullptr ? static_cast<const T*>(bias->specialBuffer()) : nullptr;
    auto* zPtr = static_cast<Z*>(output->specialBuffer());
    const auto eps = static_cast<AccT>(epsilon);
    if (value == LayerNormValue::STORED) {
      if (bias != nullptr) {
        layerNormDenseSingleElemKernel<T, Z, true, true>
            <<<blocks, threads, shared, *stream>>>(xPtr, gPtr, bPtr, zPtr, numRows, rowLen, eps);
      } else {
        layerNormDenseSingleElemKernel<T, Z, true, false>
            <<<blocks, threads, shared, *stream>>>(xPtr, gPtr, nullptr, zPtr, numRows, rowLen, eps);
      }
    } else {
      if (bias != nullptr) {
        layerNormDenseSingleElemKernel<T, Z, false, true>
            <<<blocks, threads, shared, *stream>>>(xPtr, gPtr, bPtr, zPtr, numRows, rowLen, eps);
      } else {
        layerNormDenseSingleElemKernel<T, Z, false, false>
            <<<blocks, threads, shared, *stream>>>(xPtr, gPtr, nullptr, zPtr, numRows, rowLen, eps);
      }
    }
    if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("layerNormDenseSingleElemKernel failed");
    return;
  }
  auto kernel = value == LayerNormValue::STORED ? layerNormKernel<T, Z, true> : layerNormKernel<T, Z, false>;
  const int fallbackDtype = static_cast<int>(input->dataType());
  kernel<<<layerNormRowBlocks(numRows, limits), threads, shared, *stream>>>(
      static_cast<const T*>(input->specialBuffer()),
      gain != nullptr ? gain->specialBuffer() : nullptr,
      bias != nullptr ? bias->specialBuffer() : nullptr, static_cast<Z*>(output->specialBuffer()),
      input->specialShapeInfo(), output->specialShapeInfo(), gs,
      bs, gain != nullptr ? static_cast<int>(gain->dataType()) : fallbackDtype,
      bias != nullptr ? static_cast<int>(bias->dataType()) : fallbackDtype,
      numRows, rowLen, static_cast<AccT>(epsilon), xDenseC, zDenseC);
  if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("layerNormKernel failed");
}

void layerNorm(NDArray* input, NDArray* gain, NDArray* bias, NDArray* output, const std::vector<LongType>& axis,
               double epsilon, LayerNormValue value, LaunchContext* context) {
  const int rank = input->rankOf();
  if (axis.size() != 1 || axis[0] != rank - 1) {
    THROW_EXCEPTION("layerNorm (CUDA): only trailing-axis normalization is supported");
  }
  if (!output->isR() || !output->isSameShape(input)) {
    THROW_EXCEPTION("layerNorm (CUDA): output must be a floating array of the input's shape");
  }
  const LongType rowLen = rank > 0 ? input->sizeAt(-1) : 0;
  checkLayerNormParam(gain, rowLen, "layerNorm (CUDA): gain must be a floating rank-1 array of the trailing length");
  checkLayerNormParam(bias, rowLen, "layerNorm (CUDA): bias must be a floating rank-1 array of the trailing length");
  if (input->isEmpty()) return;

  NDArray::prepareSpecialUse({output}, {input, gain, bias});
  BUILD_DOUBLE_SELECTOR(input->dataType(), output->dataType(), launchLayerNorm,
                        (input, gain, bias, output, epsilon, value, context), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({output}, {input, gain, bias});
}

template <typename T>
static void launchLayerNormBackward(NDArray* input, NDArray* gain, NDArray* gradOut, NDArray* gradInput,
                                    NDArray* gradGain, NDArray* gradBias, double epsilon, LaunchContext* context) {
  using AccT = typename LayerNormAcc<T>::type;
  const auto calcType = DataTypeUtils::fromT<AccT>();
  const LongType rowLen = input->sizeAt(-1);
  const LongType numRows = input->lengthOf() / rowLen;
  const LongType numChunks = kernelspec::layerNormParamChunks(numRows);
  const auto limits = layerNormLaunchLimits(context);
  const int threads = layerNormRowThreads(rowLen, limits);
  const unsigned int rowBlocks = layerNormRowBlocks(numRows, limits);
  const size_t shared = static_cast<size_t>(threads / sd::device::WARP_SIZE) * sizeof(AccT);
  const dim3 columnDims = layerNormColumnDims(limits);
  const bool withBias = gradBias != nullptr;

  const bool directGain =
      gradGain->dataType() == calcType && gradGain->strideAt(0) == 1 &&
      gradGain->dataBuffer() != input->dataBuffer() && gradGain->dataBuffer() != gain->dataBuffer() &&
      gradGain->dataBuffer() != gradOut->dataBuffer() && gradGain->dataBuffer() != gradInput->dataBuffer();
  const bool directBias =
      withBias && gradBias->dataType() == calcType && gradBias->strideAt(0) == 1 &&
      gradBias->dataBuffer() != input->dataBuffer() && gradBias->dataBuffer() != gain->dataBuffer() &&
      gradBias->dataBuffer() != gradOut->dataBuffer() && gradBias->dataBuffer() != gradInput->dataBuffer() &&
      gradBias->dataBuffer() != gradGain->dataBuffer();

  std::vector<LongType> statsShape = {numRows, 2};
  std::vector<LongType> partialShape = {numChunks, rowLen};
  std::vector<LongType> sumShape = {rowLen};
  NDArray* statsOwned = new NDArray('c', statsShape, calcType, context);
  NDArray* gainSumOwned = directGain ? nullptr : new NDArray('c', sumShape, calcType, context);
  NDArray* biasSumOwned = (withBias && !directBias) ? new NDArray('c', sumShape, calcType, context) : nullptr;
  NDArray* gainPartialOwned = (numChunks > 1) ? new NDArray('c', partialShape, calcType, context) : nullptr;
  NDArray* biasPartialOwned = (withBias && numChunks > 1) ? new NDArray('c', partialShape, calcType, context) : nullptr;

  NDArray* gainSumTarget = directGain ? gradGain : gainSumOwned;
  NDArray* biasSumTarget = withBias ? (directBias ? gradBias : biasSumOwned) : nullptr;
  NDArray* gainPartialTarget = (numChunks > 1) ? gainPartialOwned : gainSumTarget;
  NDArray* biasPartialTarget = withBias ? ((numChunks > 1) ? biasPartialOwned : biasSumTarget) : nullptr;

  std::vector<NDArray*> writes = {gradInput, statsOwned, gainSumTarget};
  if (biasSumTarget != nullptr) writes.push_back(biasSumTarget);
  if (gainPartialOwned != nullptr) writes.push_back(gainPartialOwned);
  if (biasPartialOwned != nullptr) writes.push_back(biasPartialOwned);

  NDArray::prepareSpecialUse(writes, {input, gain, gradOut});
  auto* stream = context->getCudaStream();
  auto* statsBuffer = static_cast<AccT*>(statsOwned->specialBuffer());
  const auto* xInfo = input->specialShapeInfo();
  const auto* dyInfo = gradOut->specialShapeInfo();
  const auto* x = static_cast<const T*>(input->specialBuffer());
  const auto* dy = static_cast<const T*>(gradOut->specialBuffer());
  const bool xDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(input->shapeInfo()).isDenseC();
  const bool dyDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(gradOut->shapeInfo()).isDenseC();
  const bool dxDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(gradInput->shapeInfo()).isDenseC();

  layerNormStatsKernel<T><<<rowBlocks, threads, shared, *stream>>>(x, xInfo, numRows, rowLen,
                                                                   static_cast<AccT>(epsilon), statsBuffer, xDenseC);
  if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("layerNormStatsKernel failed");

  layerNormParamPartialKernel<T><<<layerNormColumnBlocks(numChunks * rowLen, columnDims), columnDims.y, 0, *stream>>>(
      x, dy, xInfo, dyInfo, statsBuffer, numRows, rowLen, numChunks,
      static_cast<AccT*>(gainPartialTarget->specialBuffer()),
      biasPartialTarget != nullptr ? static_cast<AccT*>(biasPartialTarget->specialBuffer()) : nullptr,
      xDenseC, dyDenseC);
  if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("layerNormParamPartialKernel failed");

  if (numChunks > 1) {
    layerNormParamFinalKernel<AccT><<<layerNormColumnBlocks(rowLen, columnDims), columnDims.y, 0, *stream>>>(
        static_cast<const AccT*>(gainPartialTarget->specialBuffer()),
        biasPartialTarget != nullptr ? static_cast<const AccT*>(biasPartialTarget->specialBuffer()) : nullptr,
        numChunks, rowLen, static_cast<AccT*>(gainSumTarget->specialBuffer()),
        biasSumTarget != nullptr ? static_cast<AccT*>(biasSumTarget->specialBuffer()) : nullptr);
    if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("layerNormParamFinalKernel failed");
  }

  layerNormInputGradKernel<T><<<rowBlocks, threads, shared, *stream>>>(
      x, dy, gain->specialBuffer(), static_cast<T*>(gradInput->specialBuffer()), xInfo, dyInfo,
      gradInput->specialShapeInfo(), gain->strideAt(0), static_cast<int>(gain->dataType()), statsBuffer, numRows,
      rowLen, xDenseC, dyDenseC, dxDenseC);
  if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("layerNormInputGradKernel failed");
  NDArray::registerSpecialUse(writes, {input, gain, gradOut});

  // Typed stores into the caller's gradient dtypes and views when direct write was not possible.
  if (gainSumOwned != nullptr) {
    gradGain->assign(gainSumOwned);
    MmulHelper::deleteTemporary(gainSumOwned);
  }
  if (biasSumOwned != nullptr) {
    gradBias->assign(biasSumOwned);
    MmulHelper::deleteTemporary(biasSumOwned);
  }
  if (gainPartialOwned != nullptr) MmulHelper::deleteTemporary(gainPartialOwned);
  if (biasPartialOwned != nullptr) MmulHelper::deleteTemporary(biasPartialOwned);
  MmulHelper::deleteTemporary(statsOwned);
}

void layerNormBackward(NDArray* input, NDArray* gain, NDArray* gradOut, NDArray* gradInput, NDArray* gradGain,
                       NDArray* gradBias, double epsilon, LaunchContext* context) {
  const int rank = input->rankOf();
  if (rank < 1) THROW_EXCEPTION("layerNormBackward (CUDA): input must have rank >= 1");
  if (gradOut->dataType() != input->dataType() || !gradOut->isSameShape(input) ||
      gradInput->dataType() != input->dataType() || !gradInput->isSameShape(input)) {
    THROW_EXCEPTION("layerNormBackward (CUDA): gradOut and gradInput must match the input's shape and dtype");
  }
  const LongType rowLen = input->sizeAt(-1);
  checkLayerNormParam(gain, rowLen, "layerNormBackward (CUDA): gain must be a floating rank-1 array of the trailing length");
  checkLayerNormParam(gradGain, rowLen,
                      "layerNormBackward (CUDA): gradGain must be a floating rank-1 array of the trailing length");
  checkLayerNormParam(gradBias, rowLen,
                      "layerNormBackward (CUDA): gradBias must be a floating rank-1 array of the trailing length");
  if (input->isEmpty()) {
    // No rows contribute to the parameter gradients.
    if (!gradGain->isEmpty()) gradGain->nullify();
    if (gradBias != nullptr && !gradBias->isEmpty()) gradBias->nullify();
    return;
  }
  BUILD_SINGLE_SELECTOR(input->dataType(), launchLayerNormBackward,
                        (input, gain, gradOut, gradInput, gradGain, gradBias, epsilon, context), SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
