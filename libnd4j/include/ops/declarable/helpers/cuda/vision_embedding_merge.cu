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
// CUDA implementation of vision_embedding_merge.
// Scatters vision embeddings into text embeddings at matching token positions.
// Entirely device-side — no host round-trips.
//
// Two-pass approach:
//   Pass 1: build exclusive prefix sum of target token matches per batch row
//           (gives each position its vision token index without sequential dependency)
//   Pass 2: scatter — each thread copies one element from either vision or text
//           source based on the prefix sum mapping
//

#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <array/NDArray.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/PointersManager.h>
#include <ops/declarable/helpers/fused_llm_ops.h>
#include <system/op_boilerplate.h>
#include <system/type_boilerplate.h>

namespace sd {
namespace ops {
namespace helpers {

/**
 * Pass 1: build exclusive prefix sum of target-token matches.
 *
 * prefixSum[b * seqLen + s] = count of target tokens before position s in batch b.
 * One thread per batch row. seqLen is small (< 8192) so serial scan per row is fine;
 * the expensive work is the element-wise scatter in pass 2.
 */
template <typename I>
SD_KERNEL static void buildPrefixSumKernel(
    const I* __restrict__ tokenIds,
    int* __restrict__ prefixSum,
    sd::LongType batch, sd::LongType seqLen,
    sd::LongType tidStride0, sd::LongType tidStride1,
    sd::LongType targetTokenId) {

    sd::LongType b = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= batch) return;

    int running = 0;
    for (sd::LongType s = 0; s < seqLen; s++) {
        prefixSum[b * seqLen + s] = running;
        sd::LongType tid = static_cast<sd::LongType>(tokenIds[b * tidStride0 + s * tidStride1]);
        if (tid == targetTokenId) {
            running++;
        }
    }
}

/**
 * Pass 2: scatter vision or text embeddings into output.
 *
 * Each thread handles one element: output[b][s][h].
 * If tokenIds[b][s] == targetTokenId, read from visionEmbeddings[b][visionIdx][h]
 * where visionIdx = prefixSum[b * seqLen + s]. Otherwise copy from textEmbeddings[b][s][h].
 */
template <typename T, typename V, typename I>
SD_KERNEL static void visionEmbeddingMergeKernel(
    const T* __restrict__ textData,
    const V* __restrict__ visionData,
    const I* __restrict__ tokenIds,
    const int* __restrict__ prefixSum,
    T* __restrict__ outputData,
    sd::LongType batch, sd::LongType seqLen, sd::LongType hiddenDim,
    sd::LongType visionTokens, sd::LongType targetTokenId,
    sd::LongType textS0, sd::LongType textS1, sd::LongType textS2,
    sd::LongType visS0, sd::LongType visS1, sd::LongType visS2,
    sd::LongType tidS0, sd::LongType tidS1,
    sd::LongType outS0, sd::LongType outS1, sd::LongType outS2,
    bool denseC) {

    const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;
    if (denseC) {
        if constexpr (std::is_same<T, float>::value && std::is_same<V, float>::value) {
            if ((hiddenDim & 3) == 0 && ((reinterpret_cast<uintptr_t>(textData) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(visionData) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(outputData) & 15u) == 0u)) {
                const sd::LongType vecH = hiddenDim >> 2;
                const sd::LongType totalVec = batch * seqLen * vecH;
                const float4* text4 = reinterpret_cast<const float4*>(textData);
                const float4* vis4 = reinterpret_cast<const float4*>(visionData);
                float4* out4 = reinterpret_cast<float4*>(outputData);
                for (sd::LongType idx = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
                     idx < totalVec; idx += step) {
                    const sd::LongType bs = idx / vecH;
                    const sd::LongType vh = idx - bs * vecH;
                    const sd::LongType tid = static_cast<sd::LongType>(tokenIds[bs]);
                    if (tid == targetTokenId) {
                        const int visionIdx = prefixSum[bs];
                        if (visionIdx < visionTokens) {
                            const sd::LongType b = (batch == 1) ? 0 : (bs / seqLen);
                            out4[idx] = vis4[(b * visionTokens + visionIdx) * vecH + vh];
                            continue;
                        }
                    }
                    out4[idx] = text4[idx];
                }
                return;
            }
        }
        const sd::LongType total = batch * seqLen * hiddenDim;
        for (sd::LongType idx = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
             idx < total; idx += step) {
            const sd::LongType bs = idx / hiddenDim;
            const sd::LongType h = idx - bs * hiddenDim;
            const sd::LongType tid = static_cast<sd::LongType>(tokenIds[bs]);
            if (tid == targetTokenId) {
                const int visionIdx = prefixSum[bs];
                if (visionIdx < visionTokens) {
                    const sd::LongType b = (batch == 1) ? 0 : (bs / seqLen);
                    outputData[idx] = static_cast<T>(visionData[(b * visionTokens + visionIdx) * hiddenDim + h]);
                    continue;
                }
            }
            outputData[idx] = textData[idx];
        }
        return;
    }

    const sd::LongType total = batch * seqLen * hiddenDim;
    for (sd::LongType idx = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += step) {
        const sd::LongType h = idx % hiddenDim;
        const sd::LongType bs = idx / hiddenDim;
        const sd::LongType s = bs % seqLen;
        const sd::LongType b = bs / seqLen;

        const sd::LongType tid = static_cast<sd::LongType>(tokenIds[b * tidS0 + s * tidS1]);
        const sd::LongType outOffset = b * outS0 + s * outS1 + h * outS2;

        if (tid == targetTokenId) {
            int visionIdx = prefixSum[b * seqLen + s];
            if (visionIdx < visionTokens) {
                outputData[outOffset] = static_cast<T>(visionData[b * visS0 + visionIdx * visS1 + h * visS2]);
            } else {
                outputData[outOffset] = textData[b * textS0 + s * textS1 + h * textS2];
            }
        } else {
            outputData[outOffset] = textData[b * textS0 + s * textS1 + h * textS2];
        }
    }
}

template <typename T, typename V, typename I>
static void visionEmbeddingMerge_(
    NDArray* textEmbeddings,
    NDArray* visionEmbeddings,
    NDArray* tokenIds,
    NDArray* output,
    sd::LongType targetTokenId,
    LaunchContext* context) {

    const sd::LongType batch = textEmbeddings->sizeAt(0);
    const sd::LongType seqLen = textEmbeddings->sizeAt(1);
    const sd::LongType hiddenDim = textEmbeddings->sizeAt(2);
    const sd::LongType visionTokens = visionEmbeddings->sizeAt(1);

    auto* stream = context->getCudaStream();

    // Device-side prefix sum buffer: a PointersManager temporary from the CUDA memory pool on the
    // launch stream, freed stream-ordered after both passes when `manager` leaves scope.
    PointersManager manager(context, "visionEmbeddingMerge");
    const size_t allocSize = static_cast<size_t>(batch) * static_cast<size_t>(seqLen) * sizeof(int);
    int* prefixSumDev = reinterpret_cast<int*>(manager.allocateDevMem(allocSize));

    // Pass 1: build prefix sum (one thread per batch row)
    {
        const dim3 dims = getLaunchDims("vision_embedding_merge");
        int blockSize = static_cast<int>(dims.y);
        int gridSize = static_cast<int>((batch + blockSize - 1) / blockSize);
        buildPrefixSumKernel<I><<<gridSize, blockSize, 0, *stream>>>(
            reinterpret_cast<const I*>(tokenIds->specialBuffer()),
            prefixSumDev,
            batch, seqLen,
            tokenIds->stridesOf()[0], tokenIds->stridesOf()[1],
            targetTokenId);
    }

    // Pass 2: scatter (grid-stride with dense-C and float4 fast paths)
    {
        const dim3 dims = getLaunchDims("vision_embedding_merge");
        const auto textStrides = textEmbeddings->stridesOf();
        const auto visStrides = visionEmbeddings->stridesOf();
        const auto tidStrides = tokenIds->stridesOf();
        const auto outStrides = output->stridesOf();

        const bool denseC =
            (textStrides[2] == 1 && visStrides[2] == 1 && outStrides[2] == 1) &&
            (seqLen <= 1 || (textStrides[1] == hiddenDim && outStrides[1] == hiddenDim && tidStrides[1] == 1)) &&
            (visionTokens <= 1 || visStrides[1] == hiddenDim) &&
            (batch <= 1 || (textStrides[0] == seqLen * hiddenDim && outStrides[0] == seqLen * hiddenDim &&
                            visStrides[0] == visionTokens * hiddenDim && tidStrides[0] == seqLen));

        const sd::LongType totalElements = batch * seqLen * hiddenDim;
        const int blockSize = static_cast<int>(dims.y);
        sd::LongType blocks = (totalElements + blockSize - 1) / blockSize;
        if (blocks > static_cast<sd::LongType>(dims.x)) blocks = static_cast<sd::LongType>(dims.x);

        visionEmbeddingMergeKernel<T, V, I><<<static_cast<unsigned int>(blocks), blockSize, 0, *stream>>>(
            reinterpret_cast<const T*>(textEmbeddings->specialBuffer()),
            reinterpret_cast<const V*>(visionEmbeddings->specialBuffer()),
            reinterpret_cast<const I*>(tokenIds->specialBuffer()),
            prefixSumDev,
            reinterpret_cast<T*>(output->specialBuffer()),
            batch, seqLen, hiddenDim, visionTokens, targetTokenId,
            textStrides[0], textStrides[1], textStrides[2],
            visStrides[0], visStrides[1], visStrides[2],
            tidStrides[0], tidStrides[1],
            outStrides[0], outStrides[1], outStrides[2],
            denseC);
    }

    DebugHelper::checkGlobalErrorCode("visionEmbeddingMergeKernel failed");
}

void visionEmbeddingMerge(
    NDArray* textEmbeddings,
    NDArray* visionEmbeddings,
    NDArray* tokenIds,
    NDArray* output,
    sd::LongType targetTokenId,
    LaunchContext* context) {

    NDArray* castedIds = nullptr;
    NDArray* idsSrc = tokenIds;
    if (tokenIds->dataType() != DataType::INT32 && tokenIds->dataType() != DataType::INT64) {
        castedIds = tokenIds->cast(DataType::INT64);
        idsSrc = castedIds;
    }

    NDArray::prepareSpecialUse({output}, {textEmbeddings, visionEmbeddings, idsSrc});

    BUILD_TRIPLE_SELECTOR(textEmbeddings->dataType(), visionEmbeddings->dataType(), idsSrc->dataType(),
        visionEmbeddingMerge_,
        (textEmbeddings, visionEmbeddings, idsSrc, output, targetTokenId, context),
        SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_INDEXING_TYPES);

    NDArray::registerSpecialUse({output}, {textEmbeddings, visionEmbeddings, idsSrc});
    if (castedIds != nullptr) MmulHelper::deleteTemporary(castedIds);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
