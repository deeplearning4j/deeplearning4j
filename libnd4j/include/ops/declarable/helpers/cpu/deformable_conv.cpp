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

#include <system/selective_rendering.h>

#if NOT_EXCLUDED(OP_deformable_conv2d)

namespace sd {
namespace ops {
namespace helpers {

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

    // Get raw buffers
    const T* inputBuffer = input->bufferAsT<T>();
    const T* weightsBuffer = weights->bufferAsT<T>();
    const T* offsetBuffer = offset->bufferAsT<T>();
    const T* biasBuffer = bias != nullptr ? bias->bufferAsT<T>() : nullptr;
    // The bias holds at least outChannels values (the op's REQUIRE); the bias of output channel oc is its logical
    // C-order element oc, read through the bias's own shape and strides (a strided view included).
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

    const auto kernelSize = kH * kW;
    const auto channelsPerGroup = inChannels / groups;
    const auto channelsPerOffsetGroup = inChannels / offsetGroups;
    const auto outChannelsPerGroup = outChannels / groups;

    // Initialize output to zero
    output->nullify();

    // Parallel over batch and output channels
    auto func = [&](uint64_t thread_id, int64_t start, int64_t stop, int64_t increment) {
        for (sd::LongType idx = start; idx < stop; idx += increment) {
            const sd::LongType b = idx / outChannels;
            const sd::LongType oc = idx % outChannels;

            const sd::LongType groupIdx = oc / outChannelsPerGroup;
            T* outPtr = outputBuffer + b * outputBatchStride + oc * outputChannelStride;

            // Add bias if present
            AccT biasVal = static_cast<AccT>(0);
            if (biasBuffer != nullptr) {
                const sd::LongType biasRank = shape::rank(biasShapeInfo);
                sd::LongType biasCoords[SD_MAX_RANK];
                sd::LongType biasOffset = 0;
                INDEX2COORDS(oc, biasRank, shape::shapeOf(biasShapeInfo), biasCoords);
                COORDS2INDEX(biasRank, shape::stride(biasShapeInfo), biasCoords, biasOffset);
                biasVal = static_cast<AccT>(biasBuffer[biasOffset]);
            }

            for (sd::LongType oh = 0; oh < outputH; oh++) {
                for (sd::LongType ow = 0; ow < outputW; ow++) {
                    AccT sum = biasVal;

                    // For each kernel position
                    for (sd::LongType kh = 0; kh < kH; kh++) {
                        for (sd::LongType kw = 0; kw < kW; kw++) {
                            const sd::LongType kernelIdx = kh * kW + kw;

                            // For each input channel in this group
                            for (sd::LongType ic = groupIdx * channelsPerGroup;
                                 ic < (groupIdx + 1) * channelsPerGroup; ic++) {

                                const sd::LongType offsetGroupIdx = ic / channelsPerOffsetGroup;
                                const sd::LongType offsetIdx = offsetGroupIdx * kernelSize + kernelIdx;

                                // Get learned offsets
                                const T* offsetPtr = offsetBuffer + b * offsetBatchStride;
                                const double offsetY = static_cast<double>(offsetPtr[(2 * offsetIdx) * offsetChannelStride +
                                                       oh * offsetHeightStride + ow * offsetWidthStride]);
                                const double offsetX = static_cast<double>(offsetPtr[(2 * offsetIdx + 1) * offsetChannelStride +
                                                       oh * offsetHeightStride + ow * offsetWidthStride]);

                                // Calculate sampling position with offset
                                double sampleY = static_cast<double>(oh * sH - pH + kh * dH) + offsetY;
                                double sampleX = static_cast<double>(ow * sW - pW + kw * dW) + offsetX;

                                // Bilinear interpolation
                                const T* plane = inputBuffer + b * inputBatchStride + ic * inputChannelStride;
                                AccT value = sdDeformableBilinearSample<AccT>(
                                    sampleY, sampleX, inputH, inputW,
                                    [plane, inputHeightStride, inputWidthStride](sd::LongType py, sd::LongType px) {
                                        return static_cast<AccT>(plane[py * inputHeightStride + px * inputWidthStride]);
                                    });

                                // Apply modulation mask if provided (Deformable Conv v2)
                                if (maskBuffer != nullptr) {
                                    const sd::LongType maskIdx = offsetGroupIdx * kernelSize + kernelIdx;
                                    const AccT maskVal = static_cast<AccT>(maskBuffer[b * maskBatchStride +
                                                           maskIdx * maskChannelStride +
                                                           oh * maskHeightStride +
                                                           ow * maskWidthStride]);
                                    value *= maskVal;
                                }

                                // Get weight and accumulate
                                const AccT weight = static_cast<AccT>(weightsBuffer[oc * weightOutStride +
                                                          (ic - groupIdx * channelsPerGroup) * weightInStride +
                                                          kh * weightKhStride +
                                                          kw * weightKwStride]);
                                sum += value * weight;
                            }
                        }
                    }

                    outPtr[oh * outputHeightStride + ow * outputWidthStride] = static_cast<T>(sum);
                }
            }
        }
    };

    samediff::Threads::parallel_for(func, 0, batchSize * outChannels, 1);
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
