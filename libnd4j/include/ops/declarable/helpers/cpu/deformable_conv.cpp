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

#include <execution/Threads.h>
#include <helpers/LoopsCoordsHelper.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/SpatialSamplingPrimitives.h>
#include <ops/declarable/helpers/deformable_conv.h>
#include <ops/ops.h>
#include <system/Environment.h>

#include <algorithm>
#include <system/selective_rendering.h>
#include <type_traits>

#if NOT_EXCLUDED(OP_deformable_conv2d)

namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
template <typename Fn>
void dconvRunSpinOrParallel_(sd::LongType workItems, sd::LongType totalOps, Fn&& fn) {
    if (workItems <= 0) return;
    if (workItems <= 1 || totalOps <= 4096) {
        fn(0, workItems);
        return;
    }
    const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
    const int physMax = std::min(16, envMax);
    using FnT = typename std::remove_reference<Fn>::type;
    struct SpinCtx {
        FnT* fn;
        sd::LongType total;
        int workers;
    };
    auto spinFn = +[](int taskId, void* raw) {
        const auto* c = static_cast<const SpinCtx*>(raw);
        const sd::LongType base = c->total / c->workers;
        const sd::LongType rem = c->total % c->workers;
        const sd::LongType st = taskId * base + (taskId < rem ? taskId : rem);
        const sd::LongType en = st + base + (taskId < rem ? 1 : 0);
        if (st < en) (*c->fn)(st, en);
    };
    if (totalOps <= 131072) {
        const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
        const int workers = static_cast<int>(std::min<sd::LongType>(
            {workItems, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalOps / 4096)}));
        if (workers > 1) {
            SpinCtx ctx{&fn, workItems, workers};
            if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
        }
    } else {
        const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
        const int workers = static_cast<int>(std::min<sd::LongType>(
            {workItems, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalOps / 16384)}));
        if (workers > 1) {
            SpinCtx ctx{&fn, workItems, workers};
            if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
        }
    }
    auto func = PRAGMA_THREADS_FOR { fn(start, stop); };
    samediff::Threads::parallel_for(func, 0, workItems, 1, std::min<sd::LongType>(workItems, physMax));
}
}  // namespace

// The interpolation weights, the interpolated sample and the per-output kernel*channel sum are computed in
// AccT (simdOps::AggregateType<T>: FLOAT for HALF/BFLOAT16, T otherwise), exactly as the CUDA kernel does. In
// storage T the weights (1 - frac) and the long sum over kH*kW*channels lose bits in HALF/BFLOAT16; the
// result is narrowed to T once, at the final store. The sample itself is SpatialSamplingPrimitives.h's
// sdDeformableBilinearSample, the one definition the CUDA kernel calls too.
template <typename T>
static void deformableConv2d_(sd::LaunchContext* context,
                               NDArray* input,
                               NDArray* weights,
                               NDArray* offset,
                               NDArray* bias,
                               NDArray* mask,
                               NDArray* output,
                               int kH, int kW,
                               int sH, int sW,
                               int pH, int pW,
                               int dH, int dW,
                               int groups, int offsetGroups) {

    using AccT = typename simdOps::AggregateType<T>::type;

    // Input: [batch, inChannels, inputH, inputW] (NCHW)
    const auto batchSize = input->sizeAt(0);
    const auto inChannels = input->sizeAt(1);
    const auto inputH = input->sizeAt(2);
    const auto inputW = input->sizeAt(3);

    // Weights: [outChannels, inChannels/groups, kH, kW]
    const auto outChannels = weights->sizeAt(0);

    // Output dimensions
    const auto outputH = (inputH + 2 * pH - dH * (kH - 1) - 1) / sH + 1;
    const auto outputW = (inputW + 2 * pW - dW * (kW - 1) - 1) / sW + 1;
    if (batchSize <= 0 || outChannels <= 0 || outputH <= 0 || outputW <= 0) return;

    // Get raw buffers
    const T* inputBuffer = input->bufferAsT<T>();
    const T* weightsBuffer = weights->bufferAsT<T>();
    const T* offsetBuffer = offset->bufferAsT<T>();
    const T* biasBuffer = bias != nullptr ? bias->bufferAsT<T>() : nullptr;
    const sd::LongType* biasShapeInfo = bias != nullptr ? bias->shapeInfo() : nullptr;
    const T* maskBuffer = (mask != nullptr && !mask->isEmpty()) ? mask->bufferAsT<T>() : nullptr;
    T* outputBuffer = output->bufferAsT<T>();

    // Get strides
    const auto inputBatchStride = input->strideAt(0);
    const auto inputChannelStride = input->strideAt(1);
    const auto inputHeightStride = input->strideAt(2);
    const auto inputWidthStride = input->strideAt(3);

    const auto weightOutStride = weights->strideAt(0);
    const auto weightInStride = weights->strideAt(1);
    const auto weightKhStride = weights->strideAt(2);
    const auto weightKwStride = weights->strideAt(3);

    const auto offsetBatchStride = offset->strideAt(0);
    const auto offsetChannelStride = offset->strideAt(1);
    const auto offsetHeightStride = offset->strideAt(2);
    const auto offsetWidthStride = offset->strideAt(3);

    const auto outputBatchStride = output->strideAt(0);
    const auto outputChannelStride = output->strideAt(1);
    const auto outputHeightStride = output->strideAt(2);
    const auto outputWidthStride = output->strideAt(3);

    sd::LongType maskBatchStride = 0, maskChannelStride = 0, maskHeightStride = 0, maskWidthStride = 0;
    if (maskBuffer != nullptr) {
        maskBatchStride = mask->strideAt(0);
        maskChannelStride = mask->strideAt(1);
        maskHeightStride = mask->strideAt(2);
        maskWidthStride = mask->strideAt(3);
    }

    const auto kernelSize = static_cast<sd::LongType>(kH) * kW;
    const auto channelsPerGroup = inChannels / groups;
    const auto channelsPerOffsetGroup = inChannels / offsetGroups;
    const auto outChannelsPerGroup = outChannels / groups;

    // Pre-read per-channel bias once (zero INDEX2COORDS/COORDS2INDEX inside parallel workers).
    std::vector<AccT> biasVals(static_cast<size_t>(outChannels), static_cast<AccT>(0));
    if (biasBuffer != nullptr) {
        const sd::LongType biasRank = shape::rank(biasShapeInfo);
        const sd::LongType* biasShape = shape::shapeOf(biasShapeInfo);
        const sd::LongType* biasStride = shape::stride(biasShapeInfo);
        sd::LongType biasCoords[SD_MAX_RANK];
        for (sd::LongType oc = 0; oc < outChannels; ++oc) {
            sd::LongType biasOffset = 0;
            INDEX2COORDS(oc, biasRank, biasShape, biasCoords);
            COORDS2INDEX(biasRank, biasStride, biasCoords, biasOffset);
            biasVals[static_cast<size_t>(oc)] = static_cast<AccT>(biasBuffer[biasOffset]);
        }
    }
    const AccT* biasPtr = biasVals.data();

    // Parallelize over (batch, outChannel, oh) — every output cell is written directly (no wasted nullify).
    const sd::LongType och = outChannels * outputH;
    const sd::LongType totalRows = batchSize * och;
    const sd::LongType totalOps = totalRows * outputW * kernelSize * channelsPerGroup;

    dconvRunSpinOrParallel_(totalRows, totalOps, [=](sd::LongType start, sd::LongType stop) {
        for (sd::LongType row = start; row < stop; ++row) {
            const sd::LongType b = row / och;
            const sd::LongType rem = row % och;
            const sd::LongType oc = rem / outputH;
            const sd::LongType oh = rem % outputH;

            const sd::LongType groupIdx = oc / outChannelsPerGroup;
            const sd::LongType icStart = groupIdx * channelsPerGroup;
            const sd::LongType icEnd = icStart + channelsPerGroup;
            const AccT biasVal = biasPtr[oc];

            const T* inputB = inputBuffer + b * inputBatchStride;
            const T* weightOc = weightsBuffer + oc * weightOutStride;
            const T* offsetB = offsetBuffer + b * offsetBatchStride + oh * offsetHeightStride;
            const T* maskB = maskBuffer != nullptr ? (maskBuffer + b * maskBatchStride + oh * maskHeightStride) : nullptr;
            T* outRow = outputBuffer + b * outputBatchStride + oc * outputChannelStride + oh * outputHeightStride;

            for (sd::LongType ow = 0; ow < outputW; ++ow) {
                AccT sum = biasVal;
                const T* offsetAt = offsetB + ow * offsetWidthStride;
                const T* maskAt = maskB != nullptr ? (maskB + ow * maskWidthStride) : nullptr;

                for (sd::LongType kh = 0; kh < kH; ++kh) {
                    const double baseY = static_cast<double>(oh * sH - pH + kh * dH);
                    const T* weightKh = weightOc + kh * weightKhStride;
                    for (sd::LongType kw = 0; kw < kW; ++kw) {
                        const double baseX = static_cast<double>(ow * sW - pW + kw * dW);
                        const sd::LongType kernelIdx = kh * kW + kw;
                        const T* weightK = weightKh + kw * weightKwStride;

                        // Hoist offset & mask loads per offsetGroup instead of per input channel (exact same ic order).
                        sd::LongType ic = icStart;
                        while (ic < icEnd) {
                            const sd::LongType offsetGroupIdx = ic / channelsPerOffsetGroup;
                            const sd::LongType ogEnd = std::min<sd::LongType>(icEnd, (offsetGroupIdx + 1) * channelsPerOffsetGroup);
                            const sd::LongType offsetIdx = offsetGroupIdx * kernelSize + kernelIdx;

                            const double sampleY = baseY + static_cast<double>(offsetAt[(2 * offsetIdx) * offsetChannelStride]);
                            const double sampleX = baseX + static_cast<double>(offsetAt[(2 * offsetIdx + 1) * offsetChannelStride]);
                            const AccT maskVal = maskAt != nullptr
                                                     ? static_cast<AccT>(maskAt[offsetIdx * maskChannelStride])
                                                     : static_cast<AccT>(1);

                            for (; ic < ogEnd; ++ic) {
                                const T* plane = inputB + ic * inputChannelStride;
                                AccT value = sdDeformableBilinearSample<AccT>(
                                    sampleY, sampleX, inputH, inputW,
                                    [plane, inputHeightStride, inputWidthStride](sd::LongType py, sd::LongType px) {
                                        return static_cast<AccT>(plane[py * inputHeightStride + px * inputWidthStride]);
                                    });
                                if (maskAt != nullptr) value *= maskVal;
                                const AccT weight = static_cast<AccT>(weightK[(ic - icStart) * weightInStride]);
                                sum += value * weight;
                            }
                        }
                    }
                }

                outRow[ow * outputWidthStride] = static_cast<T>(sum);
            }
        }
    });
}

void deformableConv2d(sd::LaunchContext* context,
                       NDArray* input,
                       NDArray* weights,
                       NDArray* offset,
                       NDArray* bias,
                       NDArray* mask,
                       NDArray* output,
                       int kH, int kW,
                       int sH, int sW,
                       int pH, int pW,
                       int dH, int dW,
                       int groups, int offsetGroups) {

    BUILD_SINGLE_SELECTOR(input->dataType(), deformableConv2d_,
                          (context, input, weights, offset, bias, mask, output,
                           kH, kW, sH, sW, pH, pW, dH, dW, groups, offsetGroups),
                          SD_FLOAT_TYPES);
}


}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
