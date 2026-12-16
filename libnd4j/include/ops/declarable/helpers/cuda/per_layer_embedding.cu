/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

#include <ops/declarable/helpers/per_layer_embedding.h>
#include <array/NDArray.h>
#include <helpers/DebugHelper.h>
#include <execution/cuda/LaunchDims.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

#if NOT_EXCLUDED(OP_per_layer_embedding)

namespace sd {
namespace ops {
namespace helpers {

// Out-of-range token ids (negative, or >= vocabSize) contribute no PLE term (ADR 0128, the
// cross-backend gather-family contract; identical to helpers/cpu/per_layer_embedding.cpp): the
// output element is hidden's, stored as is, and ple_weight is never read for such a position. It is
// never hidden + 0 * scale, which would turn a -0 hidden value into +0 and a +-inf / NaN scale into
// NaN. Negative ids are not wrapped. vocabSize == 0 means every id is out-of-range (an empty table
// is valid).
static SD_DEVICE SD_INLINE bool tokenRowInRange(const LongType v, const LongType vocabSize) {
  return v >= 0 && v < vocabSize;
}

/**
 * CUDA kernel: per-layer embedding
 *
 * output[b, s, d] = in-range(token_ids[b, s]) ? hidden[b, s, d] + ple_weight[token_ids[b, s], d] * scale
 *                                            : hidden[b, s, d]
 *
 * Grid-stride loop over total elements (B * S * D).
 * Each thread handles one output element. hidden/output are not restrict-qualified: the op does
 * not forbid a caller passing hidden_states as its own output buffer.
 */
template <typename T, typename I>
SD_KERNEL void perLayerEmbeddingKernel(const T* hidden,
                                        const T* __restrict__ pleWeight,
                                        const I* __restrict__ tokenIds,
                                        T* output,
                                        const LongType batch,
                                        const LongType seqLen,
                                        const LongType hiddenDim,
                                        const LongType vocabSize,
                                        const LongType totalElements,
                                        const LongType hiddenStride0,
                                        const LongType hiddenStride1,
                                        const LongType hiddenStride2,
                                        const LongType pleStride0,
                                        const LongType pleStride1,
                                        const LongType tokenStride0,
                                        const LongType tokenStride1,
                                        const LongType outStride0,
                                        const LongType outStride1,
                                        const LongType outStride2,
                                        const T scale,
                                        const bool denseC) {
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  if (denseC) {
    if (batch == 1 && seqLen == 1) {
      // Decode hot path: single token, zero integer divisions, optional float4 vectorization.
      const LongType rawTokenId = static_cast<LongType>(tokenIds[0]);
      const bool inRange = tokenRowInRange(rawTokenId, vocabSize);
      const T* pleRow = inRange ? (pleWeight + rawTokenId * pleStride0) : nullptr;
      if constexpr (std::is_same<T, float>::value) {
        if ((hiddenDim & 3) == 0 && ((reinterpret_cast<uintptr_t>(hidden) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(output) & 15u) == 0u) &&
            (!inRange || ((reinterpret_cast<uintptr_t>(pleRow) & 15u) == 0u))) {
          const LongType vecElems = hiddenDim >> 2;
          const float4* h4 = reinterpret_cast<const float4*>(hidden);
          const float4* p4 = reinterpret_cast<const float4*>(pleRow);
          float4* o4 = reinterpret_cast<float4*>(output);
          for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < vecElems; i += step) {
            float4 hv = h4[i];
            if (inRange) {
              const float4 pv = p4[i];
              hv.x = hv.x + pv.x * scale;
              hv.y = hv.y + pv.y * scale;
              hv.z = hv.z + pv.z * scale;
              hv.w = hv.w + pv.w * scale;
            }
            o4[i] = hv;
          }
          return;
        }
      }
      for (LongType d = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; d < hiddenDim; d += step) {
        T value = hidden[d];
        if (inRange) {
          value = value + pleRow[d] * scale;
        }
        output[d] = value;
      }
      return;
    }

    // General dense-C path: 1 division instead of 3.
    for (LongType linearIndex = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
         linearIndex < totalElements; linearIndex += step) {
      const LongType bs = linearIndex / hiddenDim;
      const LongType d = linearIndex - bs * hiddenDim;
      const LongType rawTokenId = static_cast<LongType>(tokenIds[bs]);
      T value = hidden[linearIndex];
      if (tokenRowInRange(rawTokenId, vocabSize)) {
        value = value + pleWeight[rawTokenId * pleStride0 + d] * scale;
      }
      output[linearIndex] = value;
    }
    return;
  }

  for (LongType linearIndex = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
       linearIndex < totalElements;
       linearIndex += step) {
    const LongType d = linearIndex % hiddenDim;
    const LongType s = (linearIndex / hiddenDim) % seqLen;
    const LongType b = linearIndex / (hiddenDim * seqLen);

    const LongType rawTokenId = static_cast<LongType>(tokenIds[b * tokenStride0 + s * tokenStride1]);
    const T h = hidden[b * hiddenStride0 + s * hiddenStride1 + d * hiddenStride2];
    // ADR 0128: an out-of-range token id leaves the element hidden's, bit for bit -- no read of
    // pleWeight and no add. In range, the product rounds to T before the add, as on the CPU.
    T value = h;
    if (tokenRowInRange(rawTokenId, vocabSize)) {
      value = h + pleWeight[rawTokenId * pleStride0 + d * pleStride1] * scale;
    }

    output[b * outStride0 + s * outStride1 + d * outStride2] = value;
  }
}

template <typename T, typename I>
static void perLayerEmbeddingCudaLauncher(cudaStream_t* stream, NDArray* hiddenStates, NDArray* pleWeight,
                                           NDArray* tokenIds, NDArray* output, double scaleDouble) {
  const LongType batch = hiddenStates->sizeAt(0);
  const LongType seqLen = hiddenStates->sizeAt(1);
  const LongType hiddenDim = hiddenStates->sizeAt(2);
  const LongType vocabSize = pleWeight->sizeAt(0);

  const LongType totalElements = batch * seqLen * hiddenDim;
  if (totalElements == 0) return;

  dim3 launchDims = getLaunchDims("per_layer_embedding");
  if (launchDims.x == 0 || launchDims.y == 0) {
    THROW_EXCEPTION("per_layer_embedding: launch dims must have a positive grid cap (x) and block size (y)");
  }

  const LongType hS0 = hiddenStates->strideAt(0), hS1 = hiddenStates->strideAt(1), hS2 = hiddenStates->strideAt(2);
  const LongType pS0 = pleWeight->strideAt(0), pS1 = pleWeight->strideAt(1);
  const LongType tS0 = tokenIds->strideAt(0), tS1 = tokenIds->strideAt(1);
  const LongType oS0 = output->strideAt(0), oS1 = output->strideAt(1), oS2 = output->strideAt(2);
  const bool denseC = (hS2 == 1 && pS1 == 1 && oS2 == 1) &&
                      (seqLen <= 1 || (hS1 == hiddenDim && oS1 == hiddenDim && tS1 == 1)) &&
                      (batch <= 1 || (hS0 == seqLen * hiddenDim && oS0 == seqLen * hiddenDim && tS0 == seqLen));

  // Grid-stride kernel: cap the block count at the named grid limit in LongType before narrowing.
  LongType blocks = (totalElements + static_cast<LongType>(launchDims.y) - 1) / static_cast<LongType>(launchDims.y);
  if (blocks > static_cast<LongType>(launchDims.x)) blocks = static_cast<LongType>(launchDims.x);

  // specialBuffer() is already shifted to each view's base: only stride-derived relative offsets.
  perLayerEmbeddingKernel<T, I><<<static_cast<unsigned int>(blocks), launchDims.y, launchDims.z, *stream>>>(
      reinterpret_cast<const T*>(hiddenStates->specialBuffer()),
      reinterpret_cast<const T*>(pleWeight->specialBuffer()),
      reinterpret_cast<const I*>(tokenIds->specialBuffer()),
      reinterpret_cast<T*>(output->specialBuffer()),
      batch, seqLen, hiddenDim, vocabSize, totalElements,
      hS0, hS1, hS2, pS0, pS1, tS0, tS1, oS0, oS1, oS2,
      static_cast<T>(scaleDouble), denseC);

  if (!DebugHelper::streamIsBeingCaptured(stream)) {
    DebugHelper::checkGlobalErrorCode("per_layer_embedding kernel failed");
  }
}

void perLayerEmbedding(LaunchContext* context,
                        NDArray* hiddenStates,
                        NDArray* pleWeight,
                        NDArray* tokenIds,
                        NDArray* output,
                        double scale) {
  NDArray::prepareSpecialUse({output}, {hiddenStates, pleWeight, tokenIds});

  auto* stream = context->getCudaStream();
  // Token ids are read in their own INT32/INT64 dtype: no per-call cast kernel or temporary.
  BUILD_DOUBLE_SELECTOR(hiddenStates->dataType(), tokenIds->dataType(), perLayerEmbeddingCudaLauncher,
                        (stream, hiddenStates, pleWeight, tokenIds, output, scale),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerSpecialUse({output}, {hiddenStates, pleWeight, tokenIds});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_per_layer_embedding)
