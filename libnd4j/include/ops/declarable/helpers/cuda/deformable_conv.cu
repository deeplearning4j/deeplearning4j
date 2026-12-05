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
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/SpatialSamplingPrimitives.h>
#include <ops/declarable/helpers/deformable_conv.h>
#include <ops/op_types.h>
#include <system/selective_rendering.h>

#if NOT_EXCLUDED(OP_deformable_conv2d)

namespace sd {
namespace ops {
namespace helpers {

// The interpolation weights, the interpolated sample and the per-output kernel*channel sum are computed in
// AccT (simdOps::AggregateType<T>: FLOAT for HALF/BFLOAT16, T otherwise), exactly as the CPU helper does.
// In storage T the weights (1 - frac) and the long sum over kH*kW*channels lose bits in HALF/BFLOAT16; the
// result is narrowed to T once, at the final store. The sample itself is SpatialSamplingPrimitives.h's
// sdDeformableBilinearSample, the one definition the CPU helper calls too.
template <typename T>
SD_KERNEL static void deformableConv2dKernel(
    const T* input,
    const T* weights,
    const T* offset,
    const T* bias,
    const sd::LongType* biasShapeInfo,
    const T* mask,
    T* output,
    const sd::LongType batchSize,
    const sd::LongType inChannels,
    const sd::LongType inputH,
    const sd::LongType inputW,
    const sd::LongType outChannels,
    const sd::LongType outputH,
    const sd::LongType outputW,
    const int kH, const int kW,
    const int sH, const int sW,
    const int pH, const int pW,
    const int dH, const int dW,
    const int groups,
    const int offsetGroups,
    const sd::LongType inputBatchStride,
    const sd::LongType inputChannelStride,
    const sd::LongType inputHeightStride,
    const sd::LongType inputWidthStride,
    const sd::LongType weightOutStride,
    const sd::LongType weightInStride,
    const sd::LongType weightKhStride,
    const sd::LongType weightKwStride,
    const sd::LongType offsetBatchStride,
    const sd::LongType offsetChannelStride,
    const sd::LongType offsetHeightStride,
    const sd::LongType offsetWidthStride,
    const sd::LongType maskBatchStride,
    const sd::LongType maskChannelStride,
    const sd::LongType maskHeightStride,
    const sd::LongType maskWidthStride,
    const sd::LongType outputBatchStride,
    const sd::LongType outputChannelStride,
    const sd::LongType outputHeightStride,
    const sd::LongType outputWidthStride,
    const bool hasMask) {

    using AccT = typename simdOps::AggregateType<T>::type;

    // Each thread computes one output element
    const sd::LongType totalOutputs = batchSize * outChannels * outputH * outputW;
    const sd::LongType idx = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (idx >= totalOutputs) return;

    // Decode indices
    const sd::LongType ow = idx % outputW;
    const sd::LongType oh = (idx / outputW) % outputH;
    const sd::LongType oc = (idx / (outputW * outputH)) % outChannels;
    const sd::LongType b = idx / (outputW * outputH * outChannels);

    const sd::LongType kernelSize = kH * kW;
    const sd::LongType channelsPerGroup = inChannels / groups;
    const sd::LongType channelsPerOffsetGroup = inChannels / offsetGroups;
    const sd::LongType outChannelsPerGroup = outChannels / groups;
    const sd::LongType groupIdx = oc / outChannelsPerGroup;

    // Start with bias: the bias holds at least outChannels values (the op's REQUIRE); channel oc's is its logical
    // C-order element oc, read through the bias's own shape and strides (a strided view included).
    AccT sum = static_cast<AccT>(0);
    if (bias != nullptr) {
        const sd::LongType biasRank = shape::rank(biasShapeInfo);
        sd::LongType biasCoords[SD_MAX_RANK];
        sd::LongType biasOffset = 0;
        INDEX2COORDS(oc, biasRank, shape::shapeOf(biasShapeInfo), biasCoords);
        COORDS2INDEX(biasRank, shape::stride(biasShapeInfo), biasCoords, biasOffset);
        sum = static_cast<AccT>(bias[biasOffset]);
    }

    // For each kernel position
    for (int kh = 0; kh < kH; kh++) {
        for (int kw = 0; kw < kW; kw++) {
            const sd::LongType kernelIdx = kh * kW + kw;

            // For each input channel in this group
            for (sd::LongType ic = groupIdx * channelsPerGroup;
                 ic < (groupIdx + 1) * channelsPerGroup; ic++) {

                const sd::LongType offsetGroupIdx = ic / channelsPerOffsetGroup;
                const sd::LongType offsetIdx = offsetGroupIdx * kernelSize + kernelIdx;

                // Get learned offsets
                const T* offsetPtr = offset + b * offsetBatchStride;
                const double offsetY = static_cast<double>(offsetPtr[(2 * offsetIdx) * offsetChannelStride +
                                       oh * offsetHeightStride + ow * offsetWidthStride]);
                const double offsetX = static_cast<double>(offsetPtr[(2 * offsetIdx + 1) * offsetChannelStride +
                                       oh * offsetHeightStride + ow * offsetWidthStride]);

                // Calculate sampling position
                double sampleY = static_cast<double>(oh * sH - pH + kh * dH) + offsetY;
                double sampleX = static_cast<double>(ow * sW - pW + kw * dW) + offsetX;

                // Bilinear interpolation
                const T* plane = input + b * inputBatchStride + ic * inputChannelStride;
                AccT value = sdDeformableBilinearSample<AccT>(
                    sampleY, sampleX, inputH, inputW,
                    [=] SD_DEVICE(sd::LongType py, sd::LongType px) -> AccT {
                        return static_cast<AccT>(plane[py * inputHeightStride + px * inputWidthStride]);
                    });

                // Apply modulation mask if provided
                if (hasMask && mask != nullptr) {
                    const sd::LongType maskIdx = offsetGroupIdx * kernelSize + kernelIdx;
                    const AccT maskVal = static_cast<AccT>(mask[b * maskBatchStride +
                                      maskIdx * maskChannelStride +
                                      oh * maskHeightStride +
                                      ow * maskWidthStride]);
                    value *= maskVal;
                }

                // Get weight and accumulate
                const AccT weight = static_cast<AccT>(weights[oc * weightOutStride +
                                    (ic - groupIdx * channelsPerGroup) * weightInStride +
                                    kh * weightKhStride +
                                    kw * weightKwStride]);
                sum += value * weight;
            }
        }
    }

    output[b * outputBatchStride + oc * outputChannelStride +
           oh * outputHeightStride + ow * outputWidthStride] = static_cast<T>(sum);
}

template <typename T>
static void deformableConv2dCuda_(sd::LaunchContext* context,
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

    const auto batchSize = input->sizeAt(0);
    const auto inChannels = input->sizeAt(1);
    const auto inputH = input->sizeAt(2);
    const auto inputW = input->sizeAt(3);
    const auto outChannels = weights->sizeAt(0);
    const auto outputH = (inputH + 2 * pH - dH * (kH - 1) - 1) / sH + 1;
    const auto outputW = (inputW + 2 * pW - dW * (kW - 1) - 1) / sW + 1;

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
    bool hasMask = mask != nullptr && !mask->isEmpty();
    if (hasMask) {
        maskBatchStride = mask->strideAt(0);
        maskChannelStride = mask->strideAt(1);
        maskHeightStride = mask->strideAt(2);
        maskWidthStride = mask->strideAt(3);
    }

    const sd::LongType totalOutputs = batchSize * outChannels * outputH * outputW;
    // Registry key "deformable_conv2d" (GRID unused: one thread per output element, no stride, grid = ceil(total / BLOCK);
    // BLOCK = threads per block; SHARED = unused dynamic bytes). Validated before the prepareSpecialUse below.
    const dim3 dims = getGridStrideLaunchDims("deformable_conv2d", totalOutputs);
    const int blockSize = static_cast<int>(dims.y);
    const int numBlocks = (totalOutputs + blockSize - 1) / blockSize;

    // Register the kernel's reads/writes so device copies are current before launch and the
    // output's host copy is marked stale afterwards (host reads then go through the
    // stream-scoped syncToPrimary path; no host sync is needed here).
    NDArray* maskArr = hasMask ? mask : nullptr;
    NDArray::prepareSpecialUse({output}, {input, weights, offset, bias, maskArr});

    const T* inputBuffer = input->specialBufferasT<T>();
    const T* weightsBuffer = weights->specialBufferasT<T>();
    const T* offsetBuffer = offset->specialBufferasT<T>();
    const T* biasBuffer = bias != nullptr ? bias->specialBufferasT<T>() : nullptr;
    const sd::LongType* biasShapeInfo = bias != nullptr ? bias->specialShapeInfo() : nullptr;
    const T* maskBuffer = hasMask ? mask->specialBufferasT<T>() : nullptr;
    T* outputBuffer = output->specialBufferasT<T>();

    deformableConv2dKernel<T><<<numBlocks, blockSize, dims.z, *context->getCudaStream()>>>(
        inputBuffer, weightsBuffer, offsetBuffer, biasBuffer, biasShapeInfo, maskBuffer, outputBuffer,
        batchSize, inChannels, inputH, inputW,
        outChannels, outputH, outputW,
        kH, kW, sH, sW, pH, pW, dH, dW,
        groups, offsetGroups,
        inputBatchStride, inputChannelStride, inputHeightStride, inputWidthStride,
        weightOutStride, weightInStride, weightKhStride, weightKwStride,
        offsetBatchStride, offsetChannelStride, offsetHeightStride, offsetWidthStride,
        maskBatchStride, maskChannelStride, maskHeightStride, maskWidthStride,
        outputBatchStride, outputChannelStride, outputHeightStride, outputWidthStride,
        hasMask);
    sd::DebugHelper::checkErrorCode(context->getCudaStream(), "deformableConv2dKernel failed");

    NDArray::registerSpecialUse({output}, {input, weights, offset, bias, maskArr});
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

    BUILD_SINGLE_SELECTOR(input->dataType(), deformableConv2dCuda_,
                          (context, input, weights, offset, bias, mask, output,
                           kH, kW, sH, sW, pH, pW, dH, dW, groups, offsetGroups),
                          SD_FLOAT_TYPES);
}

BUILD_SINGLE_TEMPLATE(void deformableConv2dCuda_,
                      (sd::LaunchContext* context, NDArray* input, NDArray* weights,
                       NDArray* offset, NDArray* bias, NDArray* mask, NDArray* output,
                       int kH, int kW, int sH, int sW, int pH, int pW, int dH, int dW,
                       int groups, int offsetGroups),
                      SD_FLOAT_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
