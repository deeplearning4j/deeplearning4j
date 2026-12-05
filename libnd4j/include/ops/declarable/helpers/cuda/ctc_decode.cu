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
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <graph/kernelspec/CtcContract.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/ctc_decode.h>
#include <ops/op_types.h>
#include <system/selective_rendering.h>

#if NOT_EXCLUDED(OP_ctc_greedy_decoder)

namespace sd {
namespace ops {
namespace helpers {

// One sample, decoded by the whole block. Every thread of the block calls it with the same `b`, so the barriers
// below are reached uniformly.
template <typename T, typename I>
SD_DEVICE static void ctcGreedyDecodeSample(
    const sd::LongType b,
    const T* logits,
    const I* sequenceLength,
    sd::LongType* decoded,
    T* logProb,
    const sd::LongType maxTimeSteps,
    const sd::LongType numClasses,
    const sd::LongType blankIndex,
    const bool mergeRepeated,
    const sd::LongType logitsBatchStride,
    const sd::LongType logitsTimeStride,
    const sd::LongType logitsClassStride,
    const sd::LongType sequenceLengthStride,
    const sd::LongType decodedBatchStride,
    const sd::LongType decodedTimeStride,
    const sd::LongType logProbStride,
    T* sharedVals,
    sd::LongType* sharedIdx) {

    // The per-frame maxima are summed in AccT (double for double, float for the half-width types) and rounded to T
    // once, at the store.
    using AccT = typename simdOps::AggregateType<T>::type;

    // Get sequence length for this batch (read through the lengths' own stride)
    sd::LongType seqLen = maxTimeSteps;
    if (sequenceLength != nullptr) {
        seqLen = static_cast<sd::LongType>(sequenceLength[b * sequenceLengthStride]);
        if (seqLen > maxTimeSteps) seqLen = maxTimeSteps;
    }

    const T* batchLogits = logits + b * logitsBatchStride;
    sd::LongType* batchDecoded = decoded + b * decodedBatchStride;

    // Thread 0 initializes decoded output to -1
    if (threadIdx.x == 0) {
        for (sd::LongType t = 0; t < maxTimeSteps; t++) {
            batchDecoded[t * decodedTimeStride] = -1;
        }
    }
    __syncthreads();

    AccT totalLogProb = static_cast<AccT>(0);
    sd::LongType prevToken = -1;
    sd::LongType decodedIdx = 0;

    for (sd::LongType t = 0; t < seqLen; t++) {
        const T* timeLogits = batchLogits + t * logitsTimeStride;

        // Parallel argmax using all threads in block. Validity is carried by the index (-1 = no
        // candidate), not by a sentinel value: the former -1e38 seed sat above logits at -FLT_MAX /
        // -inf, so such a row returned index 0 with a phantom -1e38 log-prob. ADR-0182 (index argmax), as the CPU
        // scan (cpu/ctc_decode.cpp): the first NaN's index wins, otherwise the first maximum (ties resolve to the
        // smallest class index). The thread scan is ascending (value form); the tree merge below is arrival-order
        // independent (index form), so the winner does not depend on the block size.
        T localMax = static_cast<T>(0);
        sd::LongType localIdx = -1;

        for (sd::LongType c = threadIdx.x; c < numClasses; c += blockDim.x) {
            T val = timeLogits[c * logitsClassStride];
            if (localIdx < 0 || sd::math::sd_nanFirstMaxReplaces<T>(localMax, val)) {
                localMax = val;
                localIdx = c;
            }
        }

        sharedVals[threadIdx.x] = localMax;
        sharedIdx[threadIdx.x] = localIdx;
        __syncthreads();

        // Reduce to find global max
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                const sd::LongType otherIdx = sharedIdx[threadIdx.x + stride];
                const sd::LongType mineIdx = sharedIdx[threadIdx.x];
                const T otherVal = sharedVals[threadIdx.x + stride];
                const T mineVal = sharedVals[threadIdx.x];
                if (otherIdx >= 0 &&
                    (mineIdx < 0 ||
                     sd::math::sd_nanFirstMaxIndexReplaces<T, sd::LongType>(mineVal, mineIdx, otherVal, otherIdx))) {
                    sharedVals[threadIdx.x] = sharedVals[threadIdx.x + stride];
                    sharedIdx[threadIdx.x] = sharedIdx[threadIdx.x + stride];
                }
            }
            __syncthreads();
        }

        // Thread 0 applies CTC decoding rules
        if (threadIdx.x == 0) {
            sd::LongType maxIdx = sharedIdx[0];
            T maxVal = sharedVals[0];

            totalLogProb += static_cast<AccT>(maxVal);

            bool shouldOutput = false;
            if (maxIdx != blankIndex) {
                if (mergeRepeated) {
                    if (maxIdx != prevToken) {
                        shouldOutput = true;
                    }
                } else {
                    shouldOutput = true;
                }
            }

            if (shouldOutput) {
                batchDecoded[decodedIdx * decodedTimeStride] = maxIdx;
                decodedIdx++;
                prevToken = maxIdx;
            } else if (maxIdx == blankIndex) {
                prevToken = -1;
            }
        }
        __syncthreads();
    }

    // Thread 0 writes log probability (through the output's own stride)
    if (threadIdx.x == 0) {
        logProb[b * logProbStride] = static_cast<T>(totalLogProb);
    }
    // the next sample this block decodes reuses the shared argmax scratch and re-initializes `decoded`
    __syncthreads();
}

// One block per sample, grid-stride over the batch (getLaunchDims("ctc_greedy_decode")). blockDim.x is a power of
// two (ctcGreedyDecodeLaunchDims), which the argmax tree reduction requires.
template <typename T, typename I>
SD_KERNEL static void ctcGreedyDecodeKernel(
    const T* logits,
    const I* sequenceLength,
    sd::LongType* decoded,
    T* logProb,
    const sd::LongType batchSize,
    const sd::LongType maxTimeSteps,
    const sd::LongType numClasses,
    const sd::LongType blankIndex,
    const bool mergeRepeated,
    const sd::LongType logitsBatchStride,
    const sd::LongType logitsTimeStride,
    const sd::LongType logitsClassStride,
    const sd::LongType sequenceLengthStride,
    const sd::LongType decodedBatchStride,
    const sd::LongType decodedTimeStride,
    const sd::LongType logProbStride) {
    // Shared memory for reduction (argmax): blockDim.x values, then blockDim.x indices
    extern __shared__ char sharedMem[];
    T* sharedVals = reinterpret_cast<T*>(sharedMem);
    sd::LongType* sharedIdx = reinterpret_cast<sd::LongType*>(sharedMem + blockDim.x * sizeof(T));

    for (sd::LongType b = blockIdx.x; b < batchSize; b += gridDim.x)
        ctcGreedyDecodeSample<T, I>(b, logits, sequenceLength, decoded, logProb, maxTimeSteps, numClasses, blankIndex,
                                    mergeRepeated, logitsBatchStride, logitsTimeStride, logitsClassStride,
                                    sequenceLengthStride, decodedBatchStride, decodedTimeStride, logProbStride,
                                    sharedVals, sharedIdx);
}

// The launch for `batchSize` samples of `numClasses` classes from the "ctc_greedy_decode" caps, which come from the
// environment and are validated here: the thread cap must be a power of two in [32, 1024] (the argmax tree halves
// it); the block uses the smallest power of two >= 32 that covers the classes, up to that cap; the argmax scratch
// must fit the shared-memory cap. Never more blocks than samples.
static dim3 ctcGreedyDecodeLaunchDims(sd::LongType batchSize, sd::LongType numClasses, size_t bytesPerThread) {
    const dim3 caps = getLaunchDims("ctc_greedy_decode");
    const unsigned int threadCap = caps.y;
    if (caps.x < 1 || threadCap < 32 || threadCap > 1024 || (threadCap & (threadCap - 1)) != 0)
        THROW_EXCEPTION("ctcGreedyDecode: GRID_SIZE_CTC_GREEDY_DECODE must be >= 1 and BLOCK_SIZE_CTC_GREEDY_DECODE a "
                        "power of two in [32, 1024]");
    unsigned int threads = 32;
    while (threads < threadCap && static_cast<sd::LongType>(threads) < numClasses) threads <<= 1;
    const size_t shared = static_cast<size_t>(threads) * bytesPerThread;
    if (shared > caps.z)
        THROW_EXCEPTION("ctcGreedyDecode: the argmax scratch exceeds SHARED_MEM_SIZE_CTC_GREEDY_DECODE");
    const sd::LongType blocks = batchSize < static_cast<sd::LongType>(caps.x) ? batchSize
                                                                              : static_cast<sd::LongType>(caps.x);
    return dim3(static_cast<unsigned int>(blocks), threads, static_cast<unsigned int>(shared));
}

template <typename T, typename I>
static void ctcGreedyDecodeCuda_(sd::LaunchContext* context,
                                  NDArray* logits,
                                  NDArray* sequenceLength,
                                  NDArray* decoded,
                                  NDArray* logProb,
                                  sd::LongType blankIndex,
                                  bool mergeRepeated) {

    const auto batchSize = logits->sizeAt(0);
    const auto maxTimeSteps = logits->sizeAt(1);
    const auto numClasses = logits->sizeAt(2);

    const auto logitsBatchStride = logits->strideAt(0);
    const auto logitsTimeStride = logits->strideAt(1);
    const auto logitsClassStride = logits->strideAt(2);

    const auto decodedBatchStride = decoded->strideAt(0);
    const auto decodedTimeStride = decoded->strideAt(1);
    const sd::LongType sequenceLengthStride = sequenceLength != nullptr ? sequenceLength->strideAt(0) : 0;
    const sd::LongType logProbStride = logProb->strideAt(0);

    // An empty batch decodes nothing; launching it would be an invalid (zero-block) configuration.
    if (batchSize == 0) return;
    const dim3 dims = ctcGreedyDecodeLaunchDims(batchSize, numClasses, sizeof(T) + sizeof(sd::LongType));

    // Register reads/writes so device copies are current and the outputs' host copies are
    // marked stale (host reads then go through the stream-scoped syncToPrimary path; no host
    // sync here). Writables are synchronized because the kernel only writes the decoded
    // prefix and the caller pre-fills `decoded` with -1.
    NDArray::prepareSpecialUse({decoded, logProb}, {logits, sequenceLength}, true);

    const T* logitsBuffer = logits->specialBufferasT<T>();
    const I* seqLenBuffer = sequenceLength != nullptr ? sequenceLength->specialBufferasT<I>() : nullptr;
    sd::LongType* decodedBuffer = decoded->specialBufferasT<sd::LongType>();
    T* logProbBuffer = logProb->specialBufferasT<T>();

    ctcGreedyDecodeKernel<T, I><<<dims.x, dims.y, dims.z, *context->getCudaStream()>>>(
        logitsBuffer,
        seqLenBuffer,
        decodedBuffer,
        logProbBuffer,
        batchSize,
        maxTimeSteps,
        numClasses,
        blankIndex,
        mergeRepeated,
        logitsBatchStride,
        logitsTimeStride,
        logitsClassStride,
        sequenceLengthStride,
        decodedBatchStride,
        decodedTimeStride,
        logProbStride);
    sd::DebugHelper::checkErrorCode(context->getCudaStream(), "ctcGreedyDecodeKernel failed");

    NDArray::registerSpecialUse({decoded, logProb}, {logits, sequenceLength});
}

void ctcGreedyDecode(sd::LaunchContext* context,
                      NDArray* logits,
                      NDArray* sequenceLength,
                      NDArray* decoded,
                      NDArray* logProb,
                      int blankIndex,
                      bool mergeRepeated) {

    const auto numClasses = logits->sizeAt(2);
    // the CTC region's one blank rule (kernelspec/CtcContract.h)
    const sd::LongType actualBlankIndex = kernelspec::normalizeCtcBlankIndex(blankIndex, numClasses);

    auto xType = logits->dataType();
    auto iType = sequenceLength != nullptr ? sequenceLength->dataType() : sd::DataType::INT32;

    BUILD_DOUBLE_SELECTOR(xType, iType, ctcGreedyDecodeCuda_,
                          (context, logits, sequenceLength, decoded, logProb, actualBlankIndex, mergeRepeated),
                          SD_FLOAT_TYPES, SD_INDEXING_TYPES);
}

BUILD_DOUBLE_TEMPLATE(void ctcGreedyDecodeCuda_,
                      (sd::LaunchContext* context, NDArray* logits, NDArray* sequenceLength,
                       NDArray* decoded, NDArray* logProb, sd::LongType blankIndex, bool mergeRepeated),
                      SD_FLOAT_TYPES, SD_INDEXING_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
