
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
#include <graph/RandomGeneratorDeviceState.h>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <helpers/shape.h>
#include <math/KernelMathConstants.h>
#include <math/MaterializedArithmetic.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <ops/op_types.h>
#include <array/NDArray.h>
#include <execution/cuda/LaunchDims.h>
#include <types/float16.h>
#include <ops/declarable/helpers/activation_gradients.h>
#include <ops/declarable/helpers/dense_staging.h>
#include <ops/declarable/helpers/dropout.h>
#include <ops/declarable/helpers/fused_llm_ops.h>
#include <ops/declarable/helpers/rotary_embedding_math.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>

namespace sd {
namespace ops {
namespace helpers {

// Every kernel here accumulates in the framework's aggregate type (simdOps::AggregateType, ops/op_types.h): float for
// HALF and BFLOAT16, the type itself for FLOAT and DOUBLE. The kernels take SD_FLOAT_TYPES only, where this is the
// policy of the file-local accumulator type it replaced (float for everything but double).

//////////////////////////////////////////////////////////////////////////////
// Utility device functions
//////////////////////////////////////////////////////////////////////////////

// (Unused local warp/block sum reductions removed; the RMSNorm kernel below
//  uses sd::device::blockReduceSum from device_primitives.cuh.)

// (Dead fastSigmoid/silu inline helpers removed — they duplicated sd::math::sd_sigmoid
//  and were unused after the GELU/activation paths were converted to simdOps::AggregateType.)

//////////////////////////////////////////////////////////////////////////////
// Operands of the kernels below. They index their operands as dense rows of one type, so an operand that is a stepped
// view, an F-ordered or permuted array, or of another type goes through a dense copy (the strides decide whether
// an array is dense row-major: the order flag does not, and a view's offset is already in specialBuffer()).
//////////////////////////////////////////////////////////////////////////////

// denseInType / denseOutputInType / retireStagingTemporary: the shared staging contract
// (ops/declarable/helpers/dense_staging.h). A temporary is retired behind the stream that still reads it: the kernels
// and matmuls that consume it are asynchronous, and the pool must not recycle its storage before the last of them.

// `a` in the given type whatever its layout (a matmul operand: the matmuls deal with layouts themselves): `a` itself,
// or a cast the caller retires with retireStagingTemporary.
static NDArray* asType(NDArray* a, DataType dataType) {
  return a == nullptr || a->dataType() == dataType ? a : a->cast(dataType);
}

// The blocks that cover `items` work items of `perBlock` each with a grid-stride loop, in the range of a launch.
static unsigned int blocksFor(LongType items, int perBlock) {
  const LongType needed = (items + perBlock - 1) / perBlock;
  const LongType limit = 2147483647;
  return static_cast<unsigned int>(needed < limit ? (needed > 0 ? needed : 1) : limit);
}

// Named launch dims of the one-thread-per-item maps below (registry keys "fused_rope" and "fused_bias_add"; GRID unused: the
// kernels do not stride, so the grid is exactly ceil(items / BLOCK); BLOCK = threads per block, <= 256 because
// fusedRoPEKernel, fusedRoPEBackwardKernel and biasAddKernel are compiled with __launch_bounds__(256, 2); SHARED = unused
// dynamic bytes). Public entries call it before their first allocation / prepareSpecialUse; the launchers call it again.
static dim3 fusedMapDims(const char* key, LongType items) {
  const dim3 dims = getGridStrideLaunchDims(key, items);
  if (dims.y > 256) {
    THROW_EXCEPTION("fused_llm_ops: BLOCK_SIZE_FUSED_ROPE / BLOCK_SIZE_FUSED_BIAS_ADD must be <= 256 (kernel __launch_bounds__)");
  }
  return dims;
}

//////////////////////////////////////////////////////////////////////////////
// Fused GELU Kernel - x * sigmoid(1.702 * x)
//////////////////////////////////////////////////////////////////////////////

// fused_gelu is inplaceable, so input and output may alias: no __restrict__.
// Every operand is addressed through its own shape and strides, so views and
// mixed C/F layouts are handled without a contiguity assumption.
//
// The element functions of the strided unary kernel below, each evaluated in the type's aggregate
// type (AccT) and rounded to T once by the kernel.
struct FastGeluElement {
  // Fast GELU approximation: x * sigmoid(1.702 * x)
  template <typename AccT>
  static SD_INLINE SD_DEVICE AccT of(const AccT x) {
    const AccT scale = static_cast<AccT>(sd::math::kernel::kFastGeluScale);
    const AccT one = static_cast<AccT>(1);
    const AccT sig = one / (one + sd::math::sd_exp<AccT, AccT>(-(scale * x)));
    return x * sig;
  }
};

struct SiluDerivativeElement {
  // d/dx[x * sigmoid(x)] = s + x / (2 + e^x + e^-x) (activation_gradients.h, shared with the CPU helper)
  template <typename AccT>
  static SD_INLINE SD_DEVICE AccT of(const AccT x) {
    return activation_gradient::siluDerivative<AccT>(x);
  }
};

static SD_DEVICE SD_INLINE LongType fusedLinearOffset(
    LongType linear, LongType rank, const LongType* sh, const LongType* st) {
  LongType rem = linear;
  LongType offset = 0;
  for (LongType d = rank - 1; d >= 0; --d) {
    const LongType dim = sh[d];
    const LongType q = rem / dim;
    const LongType coord = rem - q * dim;
    rem = q;
    offset += coord * st[d];
  }
  return offset;
}

template <typename T, typename Element>
static SD_KERNEL void fusedUnaryKernel(
    const T* input,
    T* output,
    const LongType totalElements,
    const LongType xRank,
    const LongType* xShape,
    const LongType* xStrides,
    const LongType zRank,
    const LongType* zShape,
    const LongType* zStrides,
    const bool contiguous) {

  using AccT = typename simdOps::AggregateType<T>::type;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (contiguous) {
    if constexpr (std::is_same<T, float>::value) {
      if (((reinterpret_cast<uintptr_t>(input) & 15u) == 0u) &&
          ((reinterpret_cast<uintptr_t>(output) & 15u) == 0u)) {
        const LongType vecN = totalElements >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(input);
        float4* out4 = reinterpret_cast<float4*>(output);
        for (LongType v = tid; v < vecN; v += step) {
          const float4 x = in4[v];
          out4[v] = make_float4(Element::of(x.x), Element::of(x.y), Element::of(x.z), Element::of(x.w));
        }
        const LongType tail = vecN << 2;
        for (LongType i = tail + tid; i < totalElements; i += step) {
          output[i] = Element::of(input[i]);
        }
        return;
      }
    } else if constexpr (sizeof(T) == 2) {
      if (((reinterpret_cast<uintptr_t>(input) & 15u) == 0u) &&
          ((reinterpret_cast<uintptr_t>(output) & 15u) == 0u)) {
        const LongType vecN = totalElements >> 3;
        const uint4* inV = reinterpret_cast<const uint4*>(input);
        uint4* outV = reinterpret_cast<uint4*>(output);
        for (LongType v = tid; v < vecN; v += step) {
          const uint4 raw = inV[v];
          T elems[8];
          *reinterpret_cast<uint4*>(elems) = raw;
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            elems[e] = static_cast<T>(Element::of(static_cast<AccT>(elems[e])));
          }
          outV[v] = *reinterpret_cast<const uint4*>(elems);
        }
        const LongType tail = vecN << 3;
        for (LongType i = tail + tid; i < totalElements; i += step) {
          output[i] = static_cast<T>(Element::of(static_cast<AccT>(input[i])));
        }
        return;
      }
    }
    for (LongType i = tid; i < totalElements; i += step) {
      output[i] = static_cast<T>(Element::of(static_cast<AccT>(input[i])));
    }
    return;
  }

  for (LongType i = tid; i < totalElements; i += step) {
    const LongType xOffset = fusedLinearOffset(i, xRank, xShape, xStrides);
    const LongType zOffset = fusedLinearOffset(i, zRank, zShape, zStrides);
    output[zOffset] = static_cast<T>(Element::of(static_cast<AccT>(input[xOffset])));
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
    const LongType* diStrides,
    const bool contiguous) {

  using AccT = typename simdOps::AggregateType<T>::type;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (contiguous) {
    if constexpr (std::is_same<T, float>::value) {
      if (((reinterpret_cast<uintptr_t>(input) & 15u) == 0u) &&
          ((reinterpret_cast<uintptr_t>(gradOut) & 15u) == 0u) &&
          ((reinterpret_cast<uintptr_t>(gradIn) & 15u) == 0u)) {
        const LongType vecN = totalElements >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(input);
        const float4* go4 = reinterpret_cast<const float4*>(gradOut);
        float4* gi4 = reinterpret_cast<float4*>(gradIn);
        for (LongType v = tid; v < vecN; v += step) {
          const float4 x = in4[v];
          const float4 g = go4[v];
          gi4[v] = make_float4(activation_gradient::fastGelu<float>(x.x, g.x),
                               activation_gradient::fastGelu<float>(x.y, g.y),
                               activation_gradient::fastGelu<float>(x.z, g.z),
                               activation_gradient::fastGelu<float>(x.w, g.w));
        }
        const LongType tail = vecN << 2;
        for (LongType i = tail + tid; i < totalElements; i += step) {
          gradIn[i] = activation_gradient::fastGelu<float>(input[i], gradOut[i]);
        }
        return;
      }
    }
    for (LongType i = tid; i < totalElements; i += step) {
      gradIn[i] = static_cast<T>(activation_gradient::fastGelu<AccT>(static_cast<AccT>(input[i]),
                                                                     static_cast<AccT>(gradOut[i])));
    }
    return;
  }

  for (LongType i = tid; i < totalElements; i += step) {
    const LongType xOffset = fusedLinearOffset(i, xRank, xShape, xStrides);
    const LongType doOffset = fusedLinearOffset(i, doRank, doShape, doStrides);
    const LongType diOffset = fusedLinearOffset(i, diRank, diShape, diStrides);

    // d/dx[x * sigmoid(1.702*x)] = s + y / (2 + e^y + e^-y), y = 1.702 * x: the CPU loop's element function
    // (activation_gradients.h), rounded to T once
    gradIn[diOffset] = static_cast<T>(activation_gradient::fastGelu<AccT>(static_cast<AccT>(input[xOffset]),
                                                                           static_cast<AccT>(gradOut[doOffset])));
  }
}

// fusedLayerNormKernel is not defined here: helpers::layerNorm / helpers::layerNormBackward (helpers/cpu/layer_norm.cpp,
// helpers/cuda/layer_norm.cu) already back both layer_norm's fused path and fused_layer_norm / fused_layer_norm_bp
// (always-double CPU row statistics, Triton-bit-exact CUDA contract); no separate, less numerically careful
// Welford-based duplicate is kept here.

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
    const LongType posBatchStride,
    const double freqBase,
    const double freqScale,
    const int ropeType,
    const LongType rotateDims,
    const LongType headChunk,
    const LongType numHeadGroups,
    const LongType workPerHeadGroup) {

  using AccT = typename simdOps::AggregateType<T>::type;
  const LongType halfRotate = rotateDims / 2;
  const LongType totalWork = batch * seqLen * numHeadGroups * workPerHeadGroup;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;

  const bool useU32 = (totalWork <= 0x7fffffffLL);
  const uint32_t uWorkPerGroup = static_cast<uint32_t>(workPerHeadGroup);
  const uint32_t uNumHeadGroups = static_cast<uint32_t>(numHeadGroups);
  const uint32_t uSeqLen = static_cast<uint32_t>(seqLen);

  for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < totalWork;
       idx += step) {
    LongType col, hg, s, b;
    if (useU32) {
      const uint32_t uIdx = static_cast<uint32_t>(idx);
      uint32_t uRem = uIdx / uWorkPerGroup;
      col = static_cast<LongType>(uIdx - uRem * uWorkPerGroup);
      if (uNumHeadGroups == 1u) {
        hg = 0;
      } else {
        const uint32_t q = uRem / uNumHeadGroups;
        hg = static_cast<LongType>(uRem - q * uNumHeadGroups);
        uRem = q;
      }
      if (batch == 1) {
        s = static_cast<LongType>(uRem);
        b = 0;
      } else if (uSeqLen == 1u) {
        s = 0;
        b = static_cast<LongType>(uRem);
      } else {
        const uint32_t q = uRem / uSeqLen;
        s = static_cast<LongType>(uRem - q * uSeqLen);
        b = static_cast<LongType>(q);
      }
    } else {
      col = idx % workPerHeadGroup;
      LongType rem = idx / workPerHeadGroup;
      hg = rem % numHeadGroups;
      rem /= numHeadGroups;
      s = rem % seqLen;
      b = rem / seqLen;
    }

    const LongType hStart = hg * headChunk;
    const LongType hEnd = (hStart + headChunk < numHeads) ? (hStart + headChunk) : numHeads;
    const LongType bsBase = (b * seqLen + s) * numHeads;

    if (col < halfRotate) {
      const LongType pos = static_cast<LongType>(positionPtr[b * posBatchStride]) + s;
      // Compute inverseFrequency + cos/sin ONCE and share across all heads in [hStart, hEnd).
      const AccT inverseFrequency = ropeInverseFrequency<AccT>(static_cast<AccT>(freqBase), static_cast<AccT>(freqScale),
                                                               static_cast<AccT>(col), static_cast<AccT>(rotateDims));
      const AccT theta = static_cast<AccT>(pos) * inverseFrequency;
      AccT cosTheta, sinTheta;
      if constexpr (std::is_same<AccT, float>::value) {
        sincosf(theta, &sinTheta, &cosTheta);
      } else {
        cosTheta = sd::math::sd_cos<AccT, AccT>(theta);
        sinTheta = sd::math::sd_sin<AccT, AccT>(theta);
      }
      const LongType off1 = (ropeType == 1) ? (col * 2) : col;
      const LongType off2 = (ropeType == 1) ? (col * 2 + 1) : (col + halfRotate);

      LongType base = (bsBase + hStart) * headDim;
      for (LongType h = hStart; h < hEnd; ++h, base += headDim) {
        const LongType idx1 = base + off1;
        const LongType idx2 = base + off2;
        AccT first, second;
        ropeRotatePair<AccT>(static_cast<AccT>(input[idx1]), static_cast<AccT>(input[idx2]), cosTheta, sinTheta,
                             first, second);
        output[idx1] = static_cast<T>(first);
        output[idx2] = static_cast<T>(second);
      }
    } else {
      const LongType tailD = rotateDims + (col - halfRotate);
      LongType tailIdx = (bsBase + hStart) * headDim + tailD;
      for (LongType h = hStart; h < hEnd; ++h, tailIdx += headDim) {
        output[tailIdx] = input[tailIdx];
      }
    }
  }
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
    const double freqBase,
    const double freqScale,
    const int ropeType,
    const LongType rotateDims,
    const LongType headChunk,
    const LongType numHeadGroups,
    const LongType workPerHeadGroup) {

  using AccT = typename simdOps::AggregateType<T>::type;
  const LongType halfRotate = rotateDims / 2;
  const LongType totalWork = batch * seqLen * numHeadGroups * workPerHeadGroup;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;

  for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < totalWork;
       idx += step) {
    const LongType col = idx % workPerHeadGroup;
    LongType rem = idx / workPerHeadGroup;
    const LongType hg = rem % numHeadGroups;
    rem /= numHeadGroups;
    const LongType s = rem % seqLen;
    const LongType b = rem / seqLen;

    const LongType hStart = hg * headChunk;
    const LongType hEnd = (hStart + headChunk < numHeads) ? (hStart + headChunk) : numHeads;
    const LongType bsBase = (b * seqLen + s) * numHeads;

    if (col < halfRotate) {
      const LongType pos = static_cast<LongType>(positionOffset) + s;
      const AccT inverseFrequency = ropeInverseFrequency<AccT>(static_cast<AccT>(freqBase), static_cast<AccT>(freqScale),
                                                               static_cast<AccT>(col), static_cast<AccT>(rotateDims));
      const AccT theta = static_cast<AccT>(pos) * inverseFrequency;
      AccT cosTheta, sinTheta;
      if constexpr (std::is_same<AccT, float>::value) {
        sincosf(theta, &sinTheta, &cosTheta);
      } else {
        cosTheta = sd::math::sd_cos<AccT, AccT>(theta);
        sinTheta = sd::math::sd_sin<AccT, AccT>(theta);
      }
      const LongType off1 = (ropeType == 1) ? (col * 2) : col;
      const LongType off2 = (ropeType == 1) ? (col * 2 + 1) : (col + halfRotate);

      for (LongType h = hStart; h < hEnd; ++h) {
        const LongType base = (bsBase + h) * headDim;
        const LongType idx1 = base + off1;
        const LongType idx2 = base + off2;
        AccT first, second;
        ropeRotatePairBackward<AccT>(static_cast<AccT>(gradOut[idx1]), static_cast<AccT>(gradOut[idx2]), cosTheta,
                                     sinTheta, first, second);
        gradIn[idx1] = static_cast<T>(first);
        gradIn[idx2] = static_cast<T>(second);
      }
    } else {
      const LongType tailD = rotateDims + (col - halfRotate);
      for (LongType h = hStart; h < hEnd; ++h) {
        const LongType tailIdx = (bsBase + h) * headDim + tailD;
        gradIn[tailIdx] = gradOut[tailIdx];
      }
    }
  }
}

//////////////////////////////////////////////////////////////////////////////
// Fused RoPE with pre-computed cos/sin (cached variant)
//////////////////////////////////////////////////////////////////////////////

// Vectorized 4-pair split-half (ropeType != 1) cached RoPE kernel: 4x fewer threads, 32-bit
// index math, 4-element coalesced loads/stores (uint2 for FP16/BF16, float4 for FP32), and
// bit-identical ropeRotatePair<AccT> arithmetic. Safe for in-place input == output.
template <typename T, typename CS = T>
SD_KERNEL __launch_bounds__(256, 4) void fusedRoPECachedVec4Kernel(
    const T* input,
    const CS* __restrict__ cosValues,
    const CS* __restrict__ sinValues,
    T* output,
    const uint32_t seqLen,
    const uint32_t numHeads,
    const uint32_t headDim,
    const uint32_t halfDimVec4,
    const uint32_t totalVec4,
    const LongType cosStride0,
    const LongType cosStride1,
    const LongType sinStride0,
    const LongType sinStride1) {
  const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(blockDim.x) +
                       static_cast<uint32_t>(threadIdx.x);
  if (idx >= totalVec4) return;

  using AccT = typename simdOps::AggregateType<T>::type;

  const uint32_t pVec = idx % halfDimVec4;
  uint32_t rem = idx / halfDimVec4;
  const uint32_t h = rem % numHeads;
  rem /= numHeads;
  const uint32_t s = rem % seqLen;
  const uint32_t b = rem / seqLen;

  const uint32_t pairBase = pVec << 2;
  const uint32_t halfDim = headDim >> 1;
  const LongType rowBase =
      (static_cast<LongType>(b) * seqLen + s) * numHeads + h;
  const LongType idx1 = rowBase * headDim + pairBase;
  const LongType idx2 = idx1 + halfDim;

  const LongType cosBase = static_cast<LongType>(b) * cosStride0 + static_cast<LongType>(s) * cosStride1 + pairBase;
  const LongType sinBase = static_cast<LongType>(b) * sinStride0 + static_cast<LongType>(s) * sinStride1 + pairBase;

  T x1[4], x2[4], o1[4], o2[4];
  if constexpr (std::is_same<T, float>::value) {
    const float4 v1 = *reinterpret_cast<const float4*>(input + idx1);
    const float4 v2 = *reinterpret_cast<const float4*>(input + idx2);
    x1[0] = v1.x; x1[1] = v1.y; x1[2] = v1.z; x1[3] = v1.w;
    x2[0] = v2.x; x2[1] = v2.y; x2[2] = v2.z; x2[3] = v2.w;
  } else if constexpr (sizeof(T) == 2) {
    const uint2 v1 = *reinterpret_cast<const uint2*>(input + idx1);
    const uint2 v2 = *reinterpret_cast<const uint2*>(input + idx2);
    memcpy(x1, &v1, 8);
    memcpy(x2, &v2, 8);
  } else {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      x1[k] = input[idx1 + k];
      x2[k] = input[idx2 + k];
    }
  }

#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const AccT cosVal = static_cast<AccT>(cosValues[cosBase + k]);
    const AccT sinVal = static_cast<AccT>(sinValues[sinBase + k]);
    AccT first, second;
    ropeRotatePair<AccT>(static_cast<AccT>(x1[k]), static_cast<AccT>(x2[k]), cosVal, sinVal, first, second);
    o1[k] = static_cast<T>(first);
    o2[k] = static_cast<T>(second);
  }

  if constexpr (std::is_same<T, float>::value) {
    *reinterpret_cast<float4*>(output + idx1) = make_float4(o1[0], o1[1], o1[2], o1[3]);
    *reinterpret_cast<float4*>(output + idx2) = make_float4(o2[0], o2[1], o2[2], o2[3]);
  } else if constexpr (sizeof(T) == 2) {
    uint2 p1, p2;
    memcpy(&p1, o1, 8);
    memcpy(&p2, o2, 8);
    *reinterpret_cast<uint2*>(output + idx1) = p1;
    *reinterpret_cast<uint2*>(output + idx2) = p2;
  } else {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      output[idx1 + k] = o1[k];
      output[idx2 + k] = o2[k];
    }
  }
}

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
    const LongType sinStride0,
    const LongType sinStride1,
    const LongType sinStride2,
    const int ropeType) {

  const LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType halfDim = headDim / 2;
  const LongType totalPairs = batch * seqLen * numHeads * halfDim;
  if (idx >= totalPairs) return;

  using AccT = typename simdOps::AggregateType<T>::type;

  const LongType pairIdx = idx % halfDim;
  LongType rem = idx / halfDim;
  const LongType h = rem % numHeads;
  rem /= numHeads;
  const LongType s = rem % seqLen;
  const LongType b = rem / seqLen;

  // Index into cos and sin, each through its own strides (handles 2D, 3D, or 4D with broadcast, and a sin table that
  // is laid out differently from the cos table)
  AccT cosVal = static_cast<AccT>(cosValues[b * cosStride0 + s * cosStride1 + pairIdx * cosStride2]);
  AccT sinVal = static_cast<AccT>(sinValues[b * sinStride0 + s * sinStride1 + pairIdx * sinStride2]);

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

  // Each product rounded before the sum (see fusedRoPEKernel)
  AccT first, second;
  ropeRotatePair<AccT>(static_cast<AccT>(input[idx1]), static_cast<AccT>(input[idx2]), cosVal, sinVal, first, second);
  output[idx1] = static_cast<T>(first);
  output[idx2] = static_cast<T>(second);
}

//////////////////////////////////////////////////////////////////////////////
// Fused Bias + Dropout + Residual Kernel
// out = dropout(input + bias) + residual, bias broadcast along the last axis. Same
// arithmetic and dropout family mask (helpers/dropout.h) as the CPU helper, so the
// mask equals dropout(keepProb = 1 - dropoutProb, seed). The output may alias an
// input, so no __restrict__; the RandomGenerator is passed by value. Seed 0 reads the
// context generator's node state on the device (activeState), as dropout does.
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
    const double keepProb,
    graph::RandomGenerator* activeState) {

  if (activeState != nullptr) rng.setNodeSeed(activeState->nodeState());
  // AccT: the framework's aggregate type (simdOps::AggregateType, ops/op_types.h). dropoutKeep/DROPOUT_ROOT_SEED
  // (the dropout family contract, helpers/dropout.h) is what makes this kernel's mask match the dropout op's own
  // mask bit-for-bit on every backend and not depend on the thread/block count, unlike a curand_init(seed, idx, 0)
  // draw keyed only on the flat thread index would.
  using AccT = typename simdOps::AggregateType<T>::type;
  const AccT scale = static_cast<AccT>(dropout && keepProb > 0.0 ? 1.0 / keepProb : 1.0);

  for (LongType linear = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
       linear < length;
       linear += static_cast<LongType>(gridDim.x) * blockDim.x) {
    LongType xOffset = linear, rOffset = linear, zOffset = linear;
    if (!dense) {
      LongType rem = linear;
      xOffset = 0;
      rOffset = 0;
      zOffset = 0;
      for (int d = rank - 1; d >= 0; --d) {
        const LongType dim = shapeOf[d];
        const LongType q = rem / dim;
        const LongType coord = rem - q * dim;
        rem = q;
        xOffset += coord * inputStrides[d];
        rOffset += coord * residualStrides[d];
        zOffset += coord * outputStrides[d];
      }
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

static bool cLinearLayout(NDArray* array);

template <typename T, typename Element>
static void fusedUnary_(NDArray* input, NDArray* output, LaunchContext* context, const char* failure) {
  const LongType totalElements = input->lengthOf();
  if (totalElements == 0) return;
  const dim3 launchDims = fusedGeluGrid(totalElements);

  // Device shape info is [rank, shape..., strides..., ...].
  const LongType xRank = input->rankOf();
  const LongType zRank = output->rankOf();
  const LongType* xShapeInfo = input->specialShapeInfo();
  const LongType* zShapeInfo = output->specialShapeInfo();
  const bool contiguous = cLinearLayout(input) && cLinearLayout(output);

  // The kernel reads and writes the device buffers: the input's host-side writes reach the device first, and the
  // output's device write is recorded so a host read syncs it back.
  NDArray::prepareSpecialUse({output}, {input});
  fusedUnaryKernel<T, Element><<<launchDims.x, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
      reinterpret_cast<const T*>(input->specialBuffer()), reinterpret_cast<T*>(output->specialBuffer()),
      totalElements, xRank, xShapeInfo + 1, xShapeInfo + 1 + xRank, zRank, zShapeInfo + 1,
      zShapeInfo + 1 + zRank, contiguous);
  NDArray::registerSpecialUse({output}, {input});
  DebugHelper::checkGlobalErrorCode(failure);
}

template <typename T>
static void fusedGELU_(NDArray* input, NDArray* output, LaunchContext* context) {
  fusedUnary_<T, FastGeluElement>(input, output, context, "fusedGELUKernel failed");
}

template <typename T>
static void siluDerivative_(NDArray* input, NDArray* output, LaunchContext* context) {
  fusedUnary_<T, SiluDerivativeElement>(input, output, context, "siluDerivativeKernel failed");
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
  const bool contiguous = cLinearLayout(input) && cLinearLayout(gradOut) && cLinearLayout(gradIn);

  // fusedUnary_'s device-buffer contract: both inputs current on the device, gradIn's device write recorded.
  NDArray::prepareSpecialUse({gradIn}, {input, gradOut});
  fusedGELUBackwardKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
      reinterpret_cast<const T*>(input->specialBuffer()), reinterpret_cast<const T*>(gradOut->specialBuffer()),
      reinterpret_cast<T*>(gradIn->specialBuffer()), totalElements, xRank, xShapeInfo + 1,
      xShapeInfo + 1 + xRank, doRank, doShapeInfo + 1, doShapeInfo + 1 + doRank, diRank, diShapeInfo + 1,
      diShapeInfo + 1 + diRank, contiguous);
  NDArray::registerSpecialUse({gradIn}, {input, gradOut});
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

// launchFusedLayerNorm / launchFusedLayerNormBackward (and the fusedLayerNormBackwardRowsKernel /
// fusedLayerNormBackwardColumnsKernel Welford kernels they drove) are not defined here: helpers::layerNorm /
// helpers::layerNormBackward (helpers/cpu/layer_norm.cpp, helpers/cuda/layer_norm.cu) already back both
// layer_norm's fused path and fused_layer_norm / fused_layer_norm_bp (always-double CPU row statistics,
// Triton-bit-exact CUDA contract); no separate, less numerically careful duplicate is kept here.

template <typename T, typename P>
void launchFusedRoPE(
    const T* input,
    T* output,
    LongType batch,
    LongType seqLen,
    LongType numHeads,
    LongType headDim,
    const P* positionPtr,
    double freqBase,
    double freqScale,
    int ropeType,
    cudaStream_t stream,
    int rotaryDims = 0,
    LongType posBatchStride = 0) {

  LongType rotateDims = (rotaryDims > 0 && rotaryDims < headDim) ? rotaryDims : headDim;
  LongType halfRotate = rotateDims / 2;
  LongType totalPairs = batch * seqLen * numHeads * halfRotate;
  LongType totalElements = batch * seqLen * numHeads * headDim;

  // No pairs to rotate — just copy (if not in-place)
  if (totalPairs == 0 || rotateDims < 2) {
    if (output != input && totalElements > 0) {
      ropeCopyD2D(output, input, totalElements * sizeof(T), stream, "fusedRoPE");
    }
    return;
  }

  // Share cos/sin across heads (all heads in prefill, 4-head groups in decode to keep SMs busy)
  // and fuse unrotated-tail copy for partial RoPE (eliminating full-tensor ropeCopyD2D).
  const LongType effectiveTail = (output != input && rotateDims < headDim) ? (headDim - rotateDims) : 0;
  const LongType workPerHeadGroup = halfRotate + effectiveTail;
  const LongType headChunk = (batch * seqLen >= 8) ? numHeads : ((numHeads >= 4) ? 4 : numHeads);
  const LongType numHeadGroups = (numHeads + headChunk - 1) / headChunk;
  const LongType totalWork = batch * seqLen * numHeadGroups * workPerHeadGroup;

  const dim3 ropeDims = fusedMapDims("fused_rope", totalWork);
  const int threadsPerBlock = static_cast<int>(ropeDims.y);
  // GRID_SIZE_FUSED_ROPE defaults to 1 ("GRID unused", matching biasAdd_ below);
  // capping to ropeDims.x starved fusedRoPEKernel to 1 CUDA block (60-80x slowdown).
  const int numBlocks = static_cast<int>(blocksFor(totalWork, threadsPerBlock));

  fusedRoPEKernel<T, P><<<numBlocks, threadsPerBlock, ropeDims.z, stream>>>(
      input, output, batch, seqLen, numHeads, headDim,
      positionPtr, posBatchStride, freqBase, freqScale, ropeType, rotateDims,
      headChunk, numHeadGroups, workPerHeadGroup);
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
    double freqBase,
    double freqScale,
    int ropeType,
    cudaStream_t stream,
    int rotaryDims = 0) {

  LongType rotateDims = (rotaryDims > 0 && rotaryDims < headDim) ? rotaryDims : headDim;
  LongType halfRotate = rotateDims / 2;
  LongType totalPairs = batch * seqLen * numHeads * halfRotate;
  LongType totalElements = batch * seqLen * numHeads * headDim;

  if (totalPairs == 0 || rotateDims < 2) {
    if (gradIn != gradOut && totalElements > 0) {
      ropeCopyD2D(gradIn, gradOut, totalElements * sizeof(T), stream, "fusedRoPEBackward");
    }
    return;
  }

  const LongType effectiveTail = (gradIn != gradOut && rotateDims < headDim) ? (headDim - rotateDims) : 0;
  const LongType workPerHeadGroup = halfRotate + effectiveTail;
  const LongType headChunk = (batch * seqLen >= 8) ? numHeads : ((numHeads >= 4) ? 4 : numHeads);
  const LongType numHeadGroups = (numHeads + headChunk - 1) / headChunk;
  const LongType totalWork = batch * seqLen * numHeadGroups * workPerHeadGroup;

  const dim3 ropeDims = fusedMapDims("fused_rope", totalWork);
  const int threadsPerBlock = static_cast<int>(ropeDims.y);
  // GRID_SIZE_FUSED_ROPE defaults to 1 ("GRID unused", matching biasAdd_ below);
  // capping to ropeDims.x starved fusedRoPEKernel to 1 CUDA block (60-80x slowdown).
  const int numBlocks = static_cast<int>(blocksFor(totalWork, threadsPerBlock));

  fusedRoPEBackwardKernel<T><<<numBlocks, threadsPerBlock, ropeDims.z, stream>>>(
      gradOut, gradIn, batch, seqLen, numHeads, headDim,
      positionOffset, freqBase, freqScale, ropeType, rotateDims,
      headChunk, numHeadGroups, workPerHeadGroup);
  DebugHelper::checkGlobalErrorCode("fusedRoPEBackwardKernel failed");
}

// offset == logical C-order linear index for every element of this array.
static bool cLinearLayout(NDArray* array) {
  LongType* shapeInfo = array->shapeInfo();
  if (!shape::strideDescendingCAscendingF(shapeInfo)) return false;
  return shape::rank(shapeInfo) <= 1 || shape::order(shapeInfo) == 'c';
}

// The mask stream follows dropout (helpers/dropout.h): a nonzero seed fixes it and leaves rng untouched; seed 0
// reads rng's node state on the device and advances rng on the stream by the element count, only when a mask is
// drawn (dropout) and the input is non-empty (rewindH(0) is a step). Everything that can throw is resolved before
// the lease or checked after the advance.
template <typename T>
static void fusedBiasDropoutResidual_(NDArray* input, NDArray* bias, NDArray* residual, NDArray* output,
                                      double dropoutProb, LongType seed, graph::RandomGenerator& rng, bool dropout,
                                      LaunchContext* context) {
  const LongType length = input->lengthOf();
  if (length == 0) return;
  const double keepProb = 1.0 - dropoutProb;
  const dim3 launchDims = fusedGeluGrid(length);
  const int rank = input->rankOf();
  const bool dense = cLinearLayout(input) && cLinearLayout(residual) && cLinearLayout(output);
  const LongType features = input->sizeAt(-1);
  const LongType biasStride = bias->strideAt(0);
  auto stream = context->getCudaStream();

  // Device shape info is [rank, shape..., strides..., ...]; only the host rank is used here.
  const LongType* xShapeInfo = input->specialShapeInfo();
  const LongType* rShapeInfo = residual->specialShapeInfo();
  const LongType* zShapeInfo = output->specialShapeInfo();

  const bool drawsFromContext = dropout && seed == 0;
  // fusedUnary_'s device-buffer contract: every input current on the device, the output's device write recorded
  // once the launch and the random-state advance are enqueued.
  NDArray::prepareSpecialUse({output}, {input, bias, residual});
  graph::RandomStateLease lease;
  if (drawsFromContext) lease = graph::randomStateAcquire(&rng, *stream);
  fusedBiasDropoutResidualKernel<T><<<launchDims.x, launchDims.y, 0, *stream>>>(
      reinterpret_cast<const T*>(input->specialBuffer()), xShapeInfo + 1 + rank,
      reinterpret_cast<const T*>(bias->specialBuffer()), biasStride,
      reinterpret_cast<const T*>(residual->specialBuffer()), rShapeInfo + 1 + rank,
      reinterpret_cast<T*>(output->specialBuffer()), zShapeInfo + 1 + rank, xShapeInfo + 1, rank, length,
      features, dense, dropout, graph::RandomGenerator(DROPOUT_ROOT_SEED, seed), keepProb, lease.device);
  if (drawsFromContext) graph::randomStateAdvance(&rng, lease, *stream, static_cast<uint64_t>(length));
  NDArray::registerSpecialUse({output}, {input, bias, residual});
  DebugHelper::checkGlobalErrorCode("fusedBiasDropoutResidualKernel failed");
}

// Explicit instantiations
// fusedGELU_/fusedGELUBackward_: implicitly instantiated via BUILD_SINGLE_SELECTOR below.

// launchFusedRoPE: implicitly instantiated via BUILD_DOUBLE_SELECTOR in fusedRoPE().
// launchFusedRoPEBackward: implicitly instantiated via BUILD_SINGLE_SELECTOR (SD_FLOAT_TYPES) in fusedRoPEBackward().

// fusedBiasDropoutResidual_: implicitly instantiated via BUILD_SINGLE_SELECTOR in fusedBiasDropoutResidual().

//////////////////////////////////////////////////////////////////////////////
// Public API implementations
//////////////////////////////////////////////////////////////////////////////

void fusedGELU(NDArray* originalInput, NDArray* originalOutput, LaunchContext* context) {
  if (originalInput->lengthOf() == 0) return;
  // The kernel pairs the elements of the input and the output by their offsets from the start of their buffers: both go
  // through dense row-major arrays of the input's type where they are not already (a stepped view, an F-ordered or
  // permuted array, an output of another type). In place on a dense array, the input and the output are one array.
  const auto dataType = originalInput->dataType();
  NDArray* input = denseInType(originalInput, dataType);
  NDArray* output = denseOutputInType(originalOutput, dataType, context);

  BUILD_SINGLE_SELECTOR(dataType, fusedGELU_, (input, output, context), SD_FLOAT_TYPES);

  if (output != originalOutput) originalOutput->assign(output);
  retireStagingTemporary(input, originalInput);
  retireStagingTemporary(output, originalOutput);
}

void siluDerivative(NDArray* originalInput, NDArray* originalOutput, LaunchContext* context) {
  if (originalInput->lengthOf() == 0) return;
  // fusedGELU's staging: dense row-major arrays of the input's type for the kernel.
  const auto dataType = originalInput->dataType();
  NDArray* input = denseInType(originalInput, dataType);
  NDArray* output = denseOutputInType(originalOutput, dataType, context);

  BUILD_SINGLE_SELECTOR(dataType, siluDerivative_, (input, output, context), SD_FLOAT_TYPES);

  if (output != originalOutput) originalOutput->assign(output);
  retireStagingTemporary(input, originalInput);
  retireStagingTemporary(output, originalOutput);
}

void fusedGELUBackward(NDArray* originalInput, NDArray* originalGradOut, NDArray* originalGradIn,
                       LaunchContext* context) {
  if (originalInput->lengthOf() == 0) return;
  // As the forward pass: dense row-major arrays of the input's type for the kernel.
  const auto dataType = originalInput->dataType();
  NDArray* input = denseInType(originalInput, dataType);
  NDArray* gradOut = denseInType(originalGradOut, dataType);
  NDArray* gradIn = denseOutputInType(originalGradIn, dataType, context);

  BUILD_SINGLE_SELECTOR(dataType, fusedGELUBackward_, (input, gradOut, gradIn, context), SD_FLOAT_TYPES);

  if (gradIn != originalGradIn) originalGradIn->assign(gradIn);
  retireStagingTemporary(input, originalInput);
  retireStagingTemporary(gradOut, originalGradOut);
  retireStagingTemporary(gradIn, originalGradIn);
}

// fusedLayerNorm / fusedLayerNormBackward are not defined here: helpers::layerNorm / helpers::layerNormBackward
// (helpers/cpu/layer_norm.cpp, helpers/cuda/layer_norm.cu) already back both layer_norm's fused path and
// fused_layer_norm / fused_layer_norm_bp (always-double CPU row statistics, Triton-bit-exact CUDA contract); no
// separate, less numerically careful duplicate is kept here. The duplicate fusedGELU_/fusedGELUBackward_ launcher
// stubs that used to live here (one side self-recursive, the other calling a launchFusedGELU[Backward] that has no
// definition anywhere in the tree) are removed too: the real launchers are defined once, above, next to
// fusedUnaryKernel/fusedGELUBackwardKernel.

template <typename T, typename P>
void fusedRoPE_(NDArray* input, NDArray* output, NDArray* positionArr,
                LongType batch, LongType seqLen, LongType numHeads, LongType headDim,
                double freqBase, double freqScale, int ropeType,
                cudaStream_t stream, int rotaryDims) {
  const LongType posBatchStride =
      (positionArr->lengthOf() > 1 && positionArr->lengthOf() >= batch) ? positionArr->strideAt(0) : 0;
  launchFusedRoPE<T, P>(
      reinterpret_cast<const T*>(input->specialBuffer()),
      reinterpret_cast<T*>(output->specialBuffer()),
      batch, seqLen, numHeads, headDim,
      reinterpret_cast<const P*>(positionArr->specialBuffer()),
      freqBase, freqScale, ropeType, stream, rotaryDims, posBatchStride);
}

void fusedRoPE(NDArray* originalInput, NDArray* originalOutput, NDArray* positionArr,
               double freqBase, double freqScale, int ropeType, LaunchContext* context,
               int rotaryDims) {
  // Launch geometry (registry key "fused_rope") is validated before denseInType / denseOutputInType can allocate staging
  // copies that a THROW would leak; launchFusedRoPE re-derives it.
  (void)fusedMapDims("fused_rope", 1);
  // The kernel indexes the input and the output as dense row-major [batch, seq, heads, head_dim] arrays of the input's
  // type: any other layout (a stepped view, an F-ordered or permuted array) or an output of another type goes through
  // a dense copy.
  const auto dataType = originalInput->dataType();
  NDArray* input = denseInType(originalInput, dataType);
  NDArray* output = denseOutputInType(originalOutput, dataType, context);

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

  if (output != originalOutput) originalOutput->assign(output);
  retireStagingTemporary(input, originalInput);
  retireStagingTemporary(output, originalOutput);
}

// The launch of the cached RoPE kernel for an input of type T and cos/sin tables of type CS.
template <typename T, typename CS>
static void fusedRoPECachedLaunch_(NDArray* input, NDArray* cosValues, NDArray* sinValues, NDArray* output,
                                   LongType batch, LongType seqLen, LongType numHeads, LongType headDim,
                                   LongType cosStride0, LongType cosStride1, LongType cosStride2,
                                   LongType sinStride0, LongType sinStride1, LongType sinStride2, int ropeType,
                                   int numBlocks, int threadsPerBlock, cudaStream_t stream) {
  if constexpr (sizeof(T) == 2 || sizeof(T) == 4) {
    const LongType halfDim = headDim >> 1;
    const LongType totalVec4 = batch * seqLen * numHeads * (halfDim >> 2);
    const size_t vecAlign = sizeof(T) * 4;
    if (ropeType != 1 && (halfDim & 3) == 0 && halfDim > 0 &&
        cosStride2 == 1 && sinStride2 == 1 &&
        totalVec4 > 0 && totalVec4 <= 0x7FFFFFFFLL &&
        batch <= 0x7FFFFFFFLL && seqLen <= 0x7FFFFFFFLL && numHeads <= 0x7FFFFFFFLL && headDim <= 0x7FFFFFFFLL &&
        ((reinterpret_cast<uintptr_t>(input->specialBuffer()) & (vecAlign - 1u)) == 0u) &&
        ((reinterpret_cast<uintptr_t>(output->specialBuffer()) & (vecAlign - 1u)) == 0u)) {
      const int vecThreads = 256;
      const int vecBlocks = static_cast<int>((totalVec4 + vecThreads - 1) / vecThreads);
      fusedRoPECachedVec4Kernel<T, CS><<<vecBlocks, vecThreads, 0, stream>>>(
          reinterpret_cast<const T*>(input->specialBuffer()),
          reinterpret_cast<const CS*>(cosValues->specialBuffer()),
          reinterpret_cast<const CS*>(sinValues->specialBuffer()),
          reinterpret_cast<T*>(output->specialBuffer()),
          static_cast<uint32_t>(seqLen), static_cast<uint32_t>(numHeads),
          static_cast<uint32_t>(headDim), static_cast<uint32_t>(halfDim >> 2),
          static_cast<uint32_t>(totalVec4),
          cosStride0, cosStride1, sinStride0, sinStride1);
      return;
    }
  }
  fusedRoPECachedKernel<T, CS><<<numBlocks, threadsPerBlock, 0, stream>>>(
      reinterpret_cast<const T*>(input->specialBuffer()),
      reinterpret_cast<const CS*>(cosValues->specialBuffer()),
      reinterpret_cast<const CS*>(sinValues->specialBuffer()),
      reinterpret_cast<T*>(output->specialBuffer()),
      batch, seqLen, numHeads, headDim, cosStride0, cosStride1, cosStride2, sinStride0, sinStride1, sinStride2,
      ropeType);
}

// The cached RoPE of dense row-major input and output arrays of one type (fusedRoPECached stages the caller's).
static void fusedRoPECachedDense(NDArray* input, NDArray* cosValues, NDArray* sinValues,
                                 NDArray* output, int ropeType, LaunchContext* context) {
  const int rank = input->rankOf();
  auto batch = input->sizeAt(0);
  auto seqLen = input->sizeAt(1);
  auto numHeads = (rank >= 4) ? input->sizeAt(2) : static_cast<LongType>(1);
  auto headDim = (rank >= 4) ? input->sizeAt(3) : input->sizeAt(2);

  // cos/sin can be 2D [S, halfDim], 3D [B, S, halfDim], or 4D [B, S, 1, halfDim]
  // Compute strides for the batch, seq, and halfDim dimensions, of each table (the tables have one shape, and their
  // layouts may differ)
  auto tableStrides = [](NDArray* table, LongType& batchStride, LongType& seqStride, LongType& halfDimStride) {
    const int tableRank = table->rankOf();
    batchStride = 0;     // batch stride
    seqStride = 0;       // seq stride
    halfDimStride = 1;   // halfDim stride (innermost)
    if (tableRank == 2) {
      // [S, halfDim] - no batch dim, broadcast across batch
      seqStride = table->strideAt(0);
      halfDimStride = table->strideAt(1);
    } else if (tableRank == 3) {
      // [B, S, halfDim]
      batchStride = table->strideAt(0);
      seqStride = table->strideAt(1);
      halfDimStride = table->strideAt(2);
    } else if (tableRank == 4) {
      // [B, S, 1, halfDim] - skip the broadcast head dim
      batchStride = table->strideAt(0);
      seqStride = table->strideAt(1);
      halfDimStride = table->strideAt(3);
    }
  };
  LongType cosStride0, cosStride1, cosStride2, sinStride0, sinStride1, sinStride2;
  tableStrides(cosValues, cosStride0, cosStride1, cosStride2);
  tableStrides(sinValues, sinStride0, sinStride1, sinStride2);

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

  // Dispatch: <T = input type, CS = cos/sin type>, any pair of the float types (the BFLOAT16 pairs threw as an
  // unsupported combination, though the op takes it and the CPU helper rotates it). The kernel reads cos/sin as CS and
  // casts to its aggregate type in-register.
  BUILD_DOUBLE_SELECTOR(dtype, cosValues->dataType(), fusedRoPECachedLaunch_,
                        (input, cosValues, sinValues, output, batch, seqLen, numHeads, headDim, cosStride0,
                         cosStride1, cosStride2, sinStride0, sinStride1, sinStride2, ropeType, numBlocks,
                         threadsPerBlock, *stream),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES);

  DebugHelper::checkGlobalErrorCode("fusedRoPECachedKernel failed");
  NDArray::registerSpecialUse({output}, {input, cosValues, sinValues});
}

void fusedRoPECached(NDArray* originalInput, NDArray* cosValues, NDArray* originalSinValues,
                     NDArray* originalOutput, int ropeType, LaunchContext* context) {
  // The kernel indexes the input and the output as dense row-major arrays of the input's type (the cos and sin tables
  // are read through their own strides): another layout or an output of another type goes through a dense copy. It
  // reads both tables as one type, the cos table's: a sin table of another type is read in a copy of that type (the
  // kernel took its bytes for the cos table's type before).
  const auto dataType = originalInput->dataType();
  NDArray* input = denseInType(originalInput, dataType);
  NDArray* sinValues = asType(originalSinValues, cosValues->dataType());
  NDArray* output = denseOutputInType(originalOutput, dataType, context);

  fusedRoPECachedDense(input, cosValues, sinValues, output, ropeType, context);

  if (output != originalOutput) originalOutput->assign(output);
  retireStagingTemporary(input, originalInput);
  retireStagingTemporary(sinValues, originalSinValues);
  retireStagingTemporary(output, originalOutput);
}

template <typename T>
static void fusedRoPEBackward_(NDArray* gradOut, NDArray* gradIn, int positionOffset,
                               double freqBase, double freqScale, int ropeType, LaunchContext* context,
                               int rotaryDims) {
  const int rank = gradOut->rankOf();
  auto batch = gradOut->sizeAt(0);
  auto seqLen = gradOut->sizeAt(1);
  auto numHeads = (rank >= 4) ? gradOut->sizeAt(2) : static_cast<LongType>(1);
  auto headDim = (rank >= 4) ? gradOut->sizeAt(3) : gradOut->sizeAt(2);

  NDArray::prepareSpecialUse({gradIn}, {gradOut});
  auto stream = context->getCudaStream();

  launchFusedRoPEBackward<T>(
      reinterpret_cast<const T*>(gradOut->specialBuffer()),
      reinterpret_cast<T*>(gradIn->specialBuffer()),
      batch, seqLen, numHeads, headDim,
      positionOffset, freqBase, freqScale, ropeType, *stream, rotaryDims);

  NDArray::registerSpecialUse({gradIn}, {gradOut});
}

void fusedRoPEBackward(NDArray* originalGradOut, NDArray* originalGradIn, int positionOffset,
                       double freqBase, double freqScale, int ropeType, LaunchContext* context,
                       int rotaryDims) {
  // Launch geometry (registry key "fused_rope") is validated before staging copies exist; launchFusedRoPEBackward re-derives it.
  (void)fusedMapDims("fused_rope", 1);
  // The kernel indexes the gradient and its result as dense row-major arrays of the gradient's type: another layout
  // or a result of another type goes through a dense copy.
  const auto dataType = originalGradOut->dataType();
  NDArray* gradOut = denseInType(originalGradOut, dataType);
  NDArray* gradIn = denseOutputInType(originalGradIn, dataType, context);

  BUILD_SINGLE_SELECTOR(dataType, fusedRoPEBackward_,
                        (gradOut, gradIn, positionOffset, freqBase, freqScale, ropeType, context, rotaryDims),
                        SD_FLOAT_TYPES);

  if (gradIn != originalGradIn) originalGradIn->assign(gradIn);
  retireStagingTemporary(gradOut, originalGradOut);
  retireStagingTemporary(gradIn, originalGradIn);
}
// fusedBiasDropoutResidual_ is already defined above (the CUDA kernel launcher); the public
// fusedBiasDropoutResidual wrapper that stages and calls it follows below, unconditionally.

void fusedBiasDropoutResidual(NDArray* originalInput, NDArray* originalBias, NDArray* originalResidual,
                              NDArray* originalOutput, double dropoutProb, LongType seed,
                              graph::RandomGenerator& rng, bool training, LaunchContext* context) {
  // The kernel indexes the input, the residual and the output as dense row-major arrays and the bias as a dense vector,
  // all of the input's type: another layout or type goes through a dense copy. An element's random draw depends on
  // its position in the dense order, so the result does not depend on the layout.
  const auto dataType = originalInput->dataType();
  NDArray* input = denseInType(originalInput, dataType);
  NDArray* bias = denseInType(originalBias, dataType);
  NDArray* residual = denseInType(originalResidual, dataType);
  NDArray* output = denseOutputInType(originalOutput, dataType, context);

  // fusedBiasDropoutResidual_ takes a resolved dropout flag (training and dropoutProb > 0, the op's random-state
  // argument gate), not the raw training flag: dropoutProb == 0 means no dropout even in training, and then no
  // mask is drawn and rng is left as it is.
  const bool dropout = training && dropoutProb > 0.0;
  BUILD_SINGLE_SELECTOR(dataType, fusedBiasDropoutResidual_,
                        (input, bias, residual, output, dropoutProb, seed, rng, dropout, context), SD_FLOAT_TYPES);

  if (output != originalOutput) originalOutput->assign(output);
  retireStagingTemporary(input, originalInput);
  retireStagingTemporary(bias, originalBias);
  retireStagingTemporary(residual, originalResidual);
  retireStagingTemporary(output, originalOutput);
}

//////////////////////////////////////////////////////////////////////////////
// fusedRmsNormSwiGLU / fusedRmsNormSwiGLUBackward are backend-neutral: see
// helpers/impl/fused_rms_norm_swiglu.cpp. No CUDA-specific body here (decision 8: a single
// definition per symbol, impl/ as the authority).
//
// fusedLayerNormBackward is not defined here either (no header declaration exposes it, and nothing in the tree
// calls it): helpers::layerNormBackward (helpers/cpu/layer_norm.cpp, helpers/cuda/layer_norm.cu) already backs
// fused_layer_norm_bp (always-double CPU row statistics, Triton-bit-exact CUDA contract).

//////////////////////////////////////////////////////////////////////////////
// Fused bias-add kernel (applied after cuBLAS mmul)
//////////////////////////////////////////////////////////////////////////////

template <typename T>
static SD_KERNEL __launch_bounds__(256, 2) void biasAddKernel(
    T* __restrict__ output,
    const T* __restrict__ bias,
    const LongType totalRows,
    const LongType outDim) {

  using AccT = typename simdOps::AggregateType<T>::type;

  const LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= totalRows * outDim) return;

  const LongType col = idx % outDim;
  output[idx] = static_cast<T>(static_cast<AccT>(output[idx]) + static_cast<AccT>(bias[col]));
}

// Adds the bias [outDim] to every row of the dense output [totalRows, outDim], both of type T.
template <typename T>
static void biasAdd_(NDArray* output, NDArray* bias, LongType totalRows, LongType outDim, LaunchContext* context) {
  auto stream = context->getCudaStream();
  const dim3 biasDims = fusedMapDims("fused_bias_add", totalRows * outDim);
  biasAddKernel<T><<<blocksFor(totalRows * outDim, static_cast<int>(biasDims.y)), biasDims.y, biasDims.z, *stream>>>(
      reinterpret_cast<T*>(output->specialBuffer()),
      reinterpret_cast<const T*>(bias->specialBuffer()),
      totalRows, outDim);
  DebugHelper::checkGlobalErrorCode("biasAddKernel failed");
}

//////////////////////////////////////////////////////////////////////////////
// Fused attention output projection
// output = reshape(attentionOutput, [B*S, hidden_dim]) @ Wo  [+ bias]
//////////////////////////////////////////////////////////////////////////////

void fusedAttentionProjection(NDArray* originalAttentionOutput, NDArray* Wo, NDArray* originalBias,
                               NDArray* originalOutput, LaunchContext* context) {
  // The bias kernel's launch geometry (registry key "fused_bias_add") is validated before the staging copies and the
  // prepareSpecialUse bracket exist; biasAdd_ re-derives it.
  if (originalBias != nullptr) (void)fusedMapDims("fused_bias_add", 1);
  // The reshapes below are views of dense arrays. The reshape of a layout that is not dense returns a copy instead: of
  // the attention output, whose delete is not retired behind the matmul that reads it, and of the output, in which the
  // product would be lost. The bias kernel indexes the output and the bias as dense arrays of the output's type. So
  // an attention output or an output of any other layout (a stepped view, an F-ordered or permuted array), and a bias of
  // another layout or type, go through dense copies; arrays that are dense already (the usual case) are used as they are.
  NDArray* attentionOutput = denseInType(originalAttentionOutput, originalAttentionOutput->dataType());
  NDArray* output = denseOutputInType(originalOutput, originalOutput->dataType(), context);
  NDArray* bias = denseInType(originalBias, originalOutput->dataType());

  const int rank        = attentionOutput->rankOf();
  const LongType batch  = attentionOutput->sizeAt(0);
  const LongType seqLen = attentionOutput->sizeAt(1);

  // hidden_dim: the product of the trailing dims (H*D for [B, S, H, D])
  LongType hiddenDim = 1;
  for (int d = 2; d < rank; d++) hiddenDim *= attentionOutput->sizeAt(d);
  const LongType outDim = Wo->sizeAt(1);

  NDArray::prepareSpecialUse({output}, {attentionOutput, Wo, bias});

  // Step 1: reshape attention output to 2D [B*S, hidden_dim]
  // copyToNewBuff=false: create a view sharing the same DataBuffer.
  // This avoids allocating new device memory + launching a copy kernel,
  // which is unsafe during CUDA graph capture (baked-in addresses from temporary
  // allocations become stale on replay). The attention output is dense here, so this is a view.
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
    BUILD_SINGLE_SELECTOR(output->dataType(), biasAdd_, (output, bias, batch * seqLen, outDim, context),
                          SD_FLOAT_TYPES);
  }

  NDArray::registerSpecialUse({output}, {attentionOutput, Wo, bias});

  if (output != originalOutput) originalOutput->assign(output);
  retireStagingTemporary(attentionOutput, originalAttentionOutput);
  retireStagingTemporary(bias, originalBias);
  retireStagingTemporary(output, originalOutput);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
