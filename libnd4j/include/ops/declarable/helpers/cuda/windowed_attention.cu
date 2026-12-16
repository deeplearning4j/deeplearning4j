/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// @author Eclipse Deeplearning4j
//

#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <math/templatemath.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <array/DataTypeUtils.h>
#include <ops/declarable/helpers/attention_mask_semantics.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>
#include <ops/declarable/helpers/windowed_attention.h>
#include <system/selective_rendering.h>

#if NOT_EXCLUDED(OP_windowed_attention)

namespace sd {
namespace ops {
namespace helpers {

// Named geometry for a one-block-per-item kernel: x = grid cap, y = block, z = shared-memory floor (LaunchDims.h).
// The kernel does not stride over blocks and block-reduces, so an environment-overridden axis it cannot honour is
// rejected here (fail closed, never clamped) -- before any prepareSpecialUse bracket opens.
static dim3 namedBlockDims(const char* key, LongType blocks, int minBlock, int maxBlock, int quantum) {
  const dim3 named = getLaunchDims(key);
  const int block = static_cast<int>(named.y);
  if (block < minBlock || block > maxBlock || block % quantum != 0)
    THROW_EXCEPTION((std::string(key) + ": block " + std::to_string(block) + " must be a multiple of " +
                     std::to_string(quantum) + " in [" + std::to_string(minBlock) + ", " + std::to_string(maxBlock) +
                     "]").c_str());
  if (static_cast<int>(named.z) < 0 || named.z > 48u * 1024u)
    THROW_EXCEPTION((std::string(key) + ": shared-memory floor " + std::to_string(static_cast<int>(named.z)) +
                     " must be in [0, 49152]").c_str());
  if (blocks > static_cast<LongType>(named.x))
    THROW_EXCEPTION((std::string(key) + ": grid cap " + std::to_string(named.x) + " does not cover " +
                     std::to_string(blocks) + " blocks; the kernel maps one block per item and does not stride")
                        .c_str());
  return dim3(static_cast<unsigned int>(blocks), named.y, named.z);
}

// Accumulator type: double when T=double for precision, float otherwise. Same convention as
// shared_kv_attention.cu / mla_attention.cu in this directory.
template <typename T>
struct AccType { using type = float; };
template <>
struct AccType<double> { using type = double; };

template <typename T>
SD_KERNEL __launch_bounds__(64, 8) static void windowedAttentionKernel(
    const T* query,
    const T* key,
    const T* value,
    const T* relativePositionBias,
    const T* attentionMask,
    T* output,
    T* attentionWeights,
    const sd::LongType batchSize,
    const sd::LongType seqLen,
    const sd::LongType numHeads,
    const sd::LongType headDim,
    const int windowSize,
    const int shiftSize,
    const typename AccType<T>::type scaleFactor,
    const bool returnWeights,
    // query strides
    const sd::LongType qBatchStride,
    const sd::LongType qSeqStride,
    const sd::LongType qHeadStride,
    const sd::LongType qDimStride,
    // key strides
    const sd::LongType kBatchStride,
    const sd::LongType kSeqStride,
    const sd::LongType kHeadStride,
    const sd::LongType kDimStride,
    // value strides
    const sd::LongType vBatchStride,
    const sd::LongType vSeqStride,
    const sd::LongType vHeadStride,
    const sd::LongType vDimStride,
    // relativePositionBias strides (0 if nullptr)
    const sd::LongType biasHeadStride,
    const sd::LongType biasQStride,
    const sd::LongType biasKStride,
    // attentionMask strides (0 if nullptr)
    const sd::LongType maskBatchStride,
    const sd::LongType maskQStride,
    const sd::LongType maskKStride,
    // attentionWeights strides (0 if nullptr/unused)
    const sd::LongType weightsBatchStride,
    const sd::LongType weightsHeadStride,
    const sd::LongType weightsQStride,
    const sd::LongType weightsKStride,
    // output strides
    const sd::LongType outBatchStride,
    const sd::LongType outSeqStride,
    const sd::LongType outHeadStride,
    const sd::LongType outDimStride,
    const bool useQCache) {
    using AccT = typename AccType<T>::type;

    // Each block handles one (batch, head, query_position)
    const sd::LongType idx = blockIdx.x;
    const sd::LongType totalPositions = batchSize * numHeads * seqLen;

    if (idx >= totalPositions) return;

    const sd::LongType b = idx / (numHeads * seqLen);
    const sd::LongType h = (idx / seqLen) % numHeads;
    const sd::LongType q = idx % seqLen;

    const int halfWindow = windowSize / 2;

    // Apply shift if specified
    sd::LongType shiftedQ = q;
    if (shiftSize > 0) {
        shiftedQ = (q + shiftSize) % seqLen;
    }

    // Window bounds
    sd::LongType windowStart = (shiftedQ > halfWindow) ? shiftedQ - halfWindow : 0;
    sd::LongType windowEnd = min(seqLen, shiftedQ + halfWindow + 1);
    int actualWindowSize = static_cast<int>(windowEnd - windowStart);

    // Pointers -- each operand through its own strides, never query's strides reused for
    // key/value, and never a dense-C-array assumption for bias/mask/weights.
    const T* queryVec = query + b * qBatchStride + h * qHeadStride + q * qSeqStride;
    const T* batchKey = key + b * kBatchStride + h * kHeadStride;
    const T* batchValue = value + b * vBatchStride + h * vHeadStride;
    T* outputVec = output + b * outBatchStride + h * outHeadStride + q * outSeqStride;

    // Shared memory layout: warpBuf[numWarps] | scores[2*halfWindow+1] (overwritten in-place with
    // softmax weights) [| qCache[headDim]] when headDim fits within 48 KiB.
    extern __shared__ char sharedMem[];
    AccT* warpBuf = reinterpret_cast<AccT*>(sharedMem);
    const int numWarps = (blockDim.x + sd::device::WARP_SIZE - 1) / sd::device::WARP_SIZE;
    const int maxWindowSpan = 2 * halfWindow + 1;
    AccT* scores = warpBuf + numWarps;
    AccT* qCache = useQCache ? (scores + maxWindowSpan) : nullptr;
    if (useQCache) {
        for (sd::LongType d = threadIdx.x; d < headDim; d += blockDim.x) {
            qCache[d] = static_cast<AccT>(queryVec[d * qDimStride]);
        }
        __syncthreads();
    }

    // Compute attention scores - each thread handles part of the window, tracking its own
    // partial max so the block-wide max below is a real reduction rather than a thread-0-only
    // scan whose result silently never reached the other threads (the original bug: other
    // threads kept softmaxing against their uninitialized/sentinel local maxScore).
    AccT threadMax = static_cast<AccT>(attentionMaskedScore<T>());
    for (int w = threadIdx.x; w < actualWindowSize; w += blockDim.x) {
        sd::LongType k = windowStart + w;
        const T* keyVec = batchKey + k * kSeqStride;

        // Dot product, accumulated in AccT.
        AccT score = static_cast<AccT>(0);
        if (useQCache) {
            for (sd::LongType d = 0; d < headDim; d++) {
                score += qCache[d] * static_cast<AccT>(keyVec[d * kDimStride]);
            }
        } else {
            for (sd::LongType d = 0; d < headDim; d++) {
                score += static_cast<AccT>(queryVec[d * qDimStride]) * static_cast<AccT>(keyVec[d * kDimStride]);
            }
        }
        score *= static_cast<AccT>(scaleFactor);

        // Add relative position bias if provided
        if (relativePositionBias != nullptr) {
            int biasQ = static_cast<int>(q % windowSize);
            int biasK = static_cast<int>(k % windowSize);
            score += static_cast<AccT>(
                relativePositionBias[h * biasHeadStride + biasQ * biasQStride + biasK * biasKStride]);
        }

        // Apply attention mask if provided. isAttentionMaskMasked/attentionMaskedScore
        // (attention_mask_semantics.h) are the single shared CPU+CUDA definition of "masked".
        if (attentionMask != nullptr) {
            T maskVal = attentionMask[b * maskBatchStride + q * maskQStride + k * maskKStride];
            if (isAttentionMaskMasked<T>(maskVal)) {
                score = static_cast<AccT>(attentionMaskedScore<T>());
            }
        }

        scores[w] = score;
        if (score > threadMax) threadMax = score;
    }
    __syncthreads();

    // Block-wide max, broadcast to every thread (device_primitives.cuh).
    AccT rowMax = sd::device::blockAllReduceMax<AccT>(threadMax, warpBuf);

    // Compute softmax in place in scores[] (AccT throughout).
    AccT threadSum = static_cast<AccT>(0);
    for (int w = threadIdx.x; w < actualWindowSize; w += blockDim.x) {
        AccT val = sd::math::sd_exp<AccT, AccT>(scores[w] - rowMax);
        scores[w] = val;
        threadSum += val;
    }
    __syncthreads();

    // Block-wide sum, broadcast to every thread.
    AccT blockSum = sd::device::blockAllReduceSum<AccT>(threadSum, warpBuf);
    AccT invSum = static_cast<AccT>(1) / blockSum;

    // Normalize in place and store attention weights in parallel if requested.
    for (int w = threadIdx.x; w < actualWindowSize; w += blockDim.x) {
        AccT normW = scores[w] * invSum;
        scores[w] = normW;
        if (returnWeights && attentionWeights != nullptr) {
            sd::LongType k = windowStart + w;
            attentionWeights[b * weightsBatchStride + h * weightsHeadStride +
                              q * weightsQStride + k * weightsKStride] = static_cast<T>(normW);
        }
    }
    __syncthreads();

    // Weighted sum of values - each thread handles part of head_dim, accumulated in AccT.
    for (sd::LongType d = threadIdx.x; d < headDim; d += blockDim.x) {
        AccT sum = static_cast<AccT>(0);
        for (int w = 0; w < actualWindowSize; w++) {
            sd::LongType v = windowStart + w;
            const T* valueVec = batchValue + v * vSeqStride;
            sum += scores[w] * static_cast<AccT>(valueVec[d * vDimStride]);
        }
        outputVec[d * outDimStride] = static_cast<T>(sum);
    }
}

template <typename T>
static void windowedAttentionCuda_(sd::LaunchContext* context,
                                    NDArray* query,
                                    NDArray* key,
                                    NDArray* value,
                                    NDArray* relativePositionBias,
                                    NDArray* attentionMask,
                                    NDArray* output,
                                    NDArray* attentionWeights,
                                    int windowSize,
                                    int numHeads,
                                    int shiftSize,
                                    double scale,
                                    bool returnWeights) {
    using AccT = typename AccType<T>::type;

    const auto batchSize = query->sizeAt(0);
    const auto seqLen = query->sizeAt(1);
    const auto headDim = query->sizeAt(3);

    const double scaleFactorD = scale > 0.0 ? scale
                                             : 1.0 / sd::math::sd_sqrt<double, double>(static_cast<double>(headDim));
    const AccT scaleFactor = static_cast<AccT>(scaleFactorD);

    // Strides -- every operand through its own shape/strides (never ews(), never another
    // operand's strides reused), so permuted/sliced views are handled correctly.
    const auto qBatchStride = query->strideAt(0);
    const auto qSeqStride = query->strideAt(1);
    const auto qHeadStride = query->strideAt(2);
    const auto qDimStride = query->strideAt(3);

    const auto kBatchStride = key->strideAt(0);
    const auto kSeqStride = key->strideAt(1);
    const auto kHeadStride = key->strideAt(2);
    const auto kDimStride = key->strideAt(3);

    const auto vBatchStride = value->strideAt(0);
    const auto vSeqStride = value->strideAt(1);
    const auto vHeadStride = value->strideAt(2);
    const auto vDimStride = value->strideAt(3);

    // relativePositionBias shape: [numHeads, windowSize, windowSize]
    sd::LongType biasHeadStride = 0, biasQStride = 0, biasKStride = 0;
    if (relativePositionBias != nullptr) {
        biasHeadStride = relativePositionBias->strideAt(0);
        biasQStride = relativePositionBias->strideAt(1);
        biasKStride = relativePositionBias->strideAt(2);
    }

    // attentionMask shape: [batch, seqLen, seqLen]
    sd::LongType maskBatchStride = 0, maskQStride = 0, maskKStride = 0;
    if (attentionMask != nullptr) {
        maskBatchStride = attentionMask->strideAt(0);
        maskQStride = attentionMask->strideAt(1);
        maskKStride = attentionMask->strideAt(2);
    }

    // attentionWeights shape: [batch, numHeads, seqLen, seqLen]
    sd::LongType weightsBatchStride = 0, weightsHeadStride = 0, weightsQStride = 0, weightsKStride = 0;
    if (returnWeights && attentionWeights != nullptr) {
        weightsBatchStride = attentionWeights->strideAt(0);
        weightsHeadStride = attentionWeights->strideAt(1);
        weightsQStride = attentionWeights->strideAt(2);
        weightsKStride = attentionWeights->strideAt(3);
    }

    const auto outBatchStride = output->strideAt(0);
    const auto outSeqStride = output->strideAt(1);
    const auto outHeadStride = output->strideAt(2);
    const auto outDimStride = output->strideAt(3);

    const sd::LongType totalPositions = batchSize * numHeads * seqLen;
    // Validated before the bracket opens: the block-wide reductions need a multiple of 32; __launch_bounds__(64, 8) caps it.
    const dim3 dims = namedBlockDims("windowed_attention", totalPositions, 32, 64, 32);
    const int blockSize = static_cast<int>(dims.y);
    const int halfWindow = windowSize / 2;
    const int maxWindowSpan = 2 * halfWindow + 1;
    const int numWarps = (blockSize + sd::device::WARP_SIZE - 1) / sd::device::WARP_SIZE;
    // warpBuf (numWarps) + scores (maxWindowSpan, overwritten in-place by softmax) [+ qCache (headDim) if <= 48 KiB];
    // the named z is a floor.
    const size_t baseBytes = (static_cast<size_t>(numWarps) + static_cast<size_t>(maxWindowSpan)) * sizeof(AccT);
    const size_t withQBytes =
        (static_cast<size_t>(numWarps) + static_cast<size_t>(maxWindowSpan) + static_cast<size_t>(headDim)) *
        sizeof(AccT);
    const bool useQCache = (withQBytes <= 48u * 1024u);
    const size_t sharedMemSize = std::max<size_t>(useQCache ? withQBytes : baseBytes, dims.z);

    // Stream-ordered device-use registration (replaces the former trailing stream sync): inputs
    // are made device-current before the launch, and the written outputs are marked device-newer
    // afterwards so any host read goes through DataBuffer::syncToPrimary on the launch stream.
    NDArray* writtenWeights = returnWeights ? attentionWeights : nullptr;
    NDArray::prepareSpecialUse({output, writtenWeights},
                               {query, key, value, relativePositionBias, attentionMask});

    const T* queryBuffer = query->specialBufferasT<T>();
    const T* keyBuffer = key->specialBufferasT<T>();
    const T* valueBuffer = value->specialBufferasT<T>();
    const T* biasBuffer = relativePositionBias != nullptr ? relativePositionBias->specialBufferasT<T>() : nullptr;
    const T* maskBuffer = attentionMask != nullptr ? attentionMask->specialBufferasT<T>() : nullptr;
    T* outputBuffer = output->specialBufferasT<T>();
    T* weightsBuffer = returnWeights && attentionWeights != nullptr ?
                       attentionWeights->specialBufferasT<T>() : nullptr;

    windowedAttentionKernel<T><<<dims.x, blockSize, sharedMemSize, *context->getCudaStream()>>>(
        queryBuffer, keyBuffer, valueBuffer, biasBuffer, maskBuffer,
        outputBuffer, weightsBuffer,
        batchSize, seqLen, numHeads, headDim,
        windowSize, shiftSize, scaleFactor, returnWeights,
        qBatchStride, qSeqStride, qHeadStride, qDimStride,
        kBatchStride, kSeqStride, kHeadStride, kDimStride,
        vBatchStride, vSeqStride, vHeadStride, vDimStride,
        biasHeadStride, biasQStride, biasKStride,
        maskBatchStride, maskQStride, maskKStride,
        weightsBatchStride, weightsHeadStride, weightsQStride, weightsKStride,
        outBatchStride, outSeqStride, outHeadStride, outDimStride,
        useQCache);
    sd::DebugHelper::checkErrorCode(context->getCudaStream(), "windowedAttentionKernel failed");

    NDArray::registerSpecialUse({output, writtenWeights},
                                {query, key, value, relativePositionBias, attentionMask});
}

void windowedAttention(sd::LaunchContext* context,
                        NDArray* query,
                        NDArray* key,
                        NDArray* value,
                        NDArray* relativePositionBias,
                        NDArray* attentionMask,
                        NDArray* output,
                        NDArray* attentionWeights,
                        int windowSize,
                        int numHeads,
                        int shiftSize,
                        double scale,
                        bool returnWeights) {

    // The windowed attention kernel writes attentionWeights only for positions inside the
    // window [windowStart..windowEnd) per query — positions outside the window are never
    // touched.  Without pre-zeroing, stale device memory leaks into the output.
    if (returnWeights && attentionWeights != nullptr) {
        attentionWeights->nullify();
    }

    BUILD_SINGLE_SELECTOR(query->dataType(), windowedAttentionCuda_,
                          (context, query, key, value, relativePositionBias, attentionMask,
                           output, attentionWeights, windowSize, numHeads, shiftSize, scale, returnWeights),
                          SD_FLOAT_TYPES);
}

BUILD_SINGLE_TEMPLATE(void windowedAttentionCuda_,
                      (sd::LaunchContext* context, NDArray* query, NDArray* key,
                       NDArray* value, NDArray* relativePositionBias, NDArray* attentionMask,
                       NDArray* output, NDArray* attentionWeights, int windowSize, int numHeads,
                       int shiftSize, double scale, bool returnWeights),
                      SD_FLOAT_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
