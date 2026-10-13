/* ******************************************************************************
 *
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
// Metal Performance Shaders Graph - conv2d forward.
//
// Native conv2d (helpers/cpu/convolutions_conv2d.cpp) is im2col + GEMM followed by
// addBias. This helper admits only the cases MPSGraph computes identically:
//   - input/weights/bias FLOAT32, C-packed, rank-4 input and weights, bias length oC;
//   - every weight format (0 [kH,kW,iC,oC] = HWIO, 1 [oC,iC,kH,kW] = OIHW,
//     2 [oC,kH,kW,iC], transposed in-graph to OIHW);
//   - every padding mode, lowered to the exact top/left padding native im2col uses
//     with the bottom/right padding implied by the native output size;
//   - enough multiply-adds that the device run beats native despite the host copies.
// Non-finite operands: native computes every output as its own window's dot product
// (im2col + GEMM), so a NaN/Inf reaches exactly the outputs whose window holds it.
// MPSGraph does not document its convolution algorithm; a Winograd/FFT-class
// transform mixes neighbouring inputs (0 * NaN leaks NaN into outputs whose window
// excludes the element, Inf - Inf turns a direct-conv Inf into NaN). The CHECK does
// not scan for that on the host: the same graph run reduces isFinite(input) and
// isFinite(weights) on the device, and only when either flag is false does the IMPL
// produce native's result with ConvolutionUtils::conv2d. Finite operands (the
// normal case) pay one fused device reduction and no extra synchronization.
// The native output carries DL4J-compatible permuted strides, so the result is read into
// a C-order temporary and assigned.
//

#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/helpers/convolutions.h>
#include <system/platform_boilerplate.h>
#include <ConstMessages.h>
#include "mpsUtils.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace sd {
namespace ops {
namespace platforms {

#ifdef HAVE_MPS

// Below this many multiply-adds the copy-in/copy-out plus synchronous wait dominates.
static constexpr LongType kMpsMinConvWork = 1LL << 30;

struct MpsConv2dGeometry {
    LongType bS = 0, iC = 0, iH = 0, iW = 0, oC = 0, oH = 0, oW = 0;
    LongType kH = 0, kW = 0, sH = 0, sW = 0, dH = 0, dW = 0;
    LongType padTop = 0, padBottom = 0, padLeft = 0, padRight = 0;
    bool isNCHW = true;
    int wFormat = 0;
};

static bool mpsConvPackedFloat(const NDArray* a) {
    return a != nullptr && !a->isEmpty() && a->dataType() == DataType::FLOAT32 && a->ordering() == 'c' &&
           isPackedLegacyShape(a->shapeInfo());
}

// Native top padding for one spatial axis (convolutions_conv2d.cpp:58-73), with the far-side
// padding implied by the native output size. Returns false when the explicit-padding
// convolution MPSGraph would run does not produce exactly `out` positions.
static bool mpsConvAxisPadding(LongType in, LongType out, LongType k, LongType s, LongType d, LongType explicitPad,
                               int paddingMode, LongType& before, LongType& after) {
    const LongType effectiveK = (k - 1) * d + 1;
    if (paddingMode == 0) {
        before = explicitPad;
    } else if (paddingMode == 1) {
        before = std::max<LongType>(0, (out - 1) * s + effectiveK - in) / 2;
    } else if (paddingMode == 2) {
        before = (k - 1) * d;
    } else {
        return false;
    }
    if (before < 0) return false;
    after = std::max<LongType>(0, (out - 1) * s + effectiveK - in - before);
    const LongType span = in + before + after - effectiveK;
    return span >= 0 && span / s + 1 == out;
}

static bool mpsConv2dGeometry(graph::Context& block, NDArray* input, NDArray* weights, NDArray* bias,
                              NDArray* output, MpsConv2dGeometry& g) {
    if (block.getIArguments()->size() < 9) return false;
    if (input->rankOf() != 4 || weights->rankOf() != 4 || output->rankOf() != 4) return false;
    g.isNCHW = block.getIArguments()->size() > 9 ? INT_ARG(9) == 0 : true;
    g.wFormat = block.getIArguments()->size() > 10 ? static_cast<int>(INT_ARG(10)) : 0;
    if (g.wFormat < 0 || g.wFormat > 2) return false;

    LongType wKH = 0, wKW = 0, wIC = 0, wOC = 0;
    if (g.wFormat == 0) {
        wKH = weights->sizeAt(0); wKW = weights->sizeAt(1); wIC = weights->sizeAt(2); wOC = weights->sizeAt(3);
    } else if (g.wFormat == 1) {
        wOC = weights->sizeAt(0); wIC = weights->sizeAt(1); wKH = weights->sizeAt(2); wKW = weights->sizeAt(3);
    } else {
        wOC = weights->sizeAt(0); wKH = weights->sizeAt(1); wKW = weights->sizeAt(2); wIC = weights->sizeAt(3);
    }
    g.kH = INT_ARG(0) > 0 ? INT_ARG(0) : wKH;
    g.kW = INT_ARG(1) > 0 ? INT_ARG(1) : wKW;
    if (g.kH != wKH || g.kW != wKW) return false;
    g.sH = INT_ARG(2); g.sW = INT_ARG(3);
    g.dH = INT_ARG(6); g.dW = INT_ARG(7);
    if (g.sH < 1 || g.sW < 1 || g.dH < 1 || g.dW < 1 || g.kH < 1 || g.kW < 1) return false;

    g.bS = input->sizeAt(0);
    g.iC = wIC;
    g.oC = wOC;
    const LongType inputChannels = g.isNCHW ? input->sizeAt(1) : input->sizeAt(3);
    g.iH = g.isNCHW ? input->sizeAt(2) : input->sizeAt(1);
    g.iW = g.isNCHW ? input->sizeAt(3) : input->sizeAt(2);
    if (inputChannels != g.iC || g.oC < 1 || g.bS < 1) return false;

    // Native reads oH/oW from the already-shaped output (convolutions_conv2d.cpp:53-54).
    g.oH = g.isNCHW ? output->sizeAt(2) : output->sizeAt(1);
    g.oW = g.isNCHW ? output->sizeAt(3) : output->sizeAt(2);
    const LongType outputChannels = g.isNCHW ? output->sizeAt(1) : output->sizeAt(3);
    if (output->sizeAt(0) != g.bS || outputChannels != g.oC || g.oH < 1 || g.oW < 1) return false;

    const int paddingMode = static_cast<int>(INT_ARG(8));
    if (!mpsConvAxisPadding(g.iH, g.oH, g.kH, g.sH, g.dH, INT_ARG(4), paddingMode, g.padTop, g.padBottom) ||
        !mpsConvAxisPadding(g.iW, g.oW, g.kW, g.sW, g.dW, INT_ARG(5), paddingMode, g.padLeft, g.padRight))
        return false;

    if (bias != nullptr && (bias->rankOf() > 2 || bias->lengthOf() != g.oC)) return false;
    return true;
}

// 1.0 when every element of `t` is finite, else 0.0: a device-side reduction that runs in
// the same graph execution as the convolution.
static MPSGraphTensor* mpsAllFiniteFlag(MPSGraph* graph, MPSGraphTensor* t, int rank) {
    MPSGraphTensor* finite = [graph castTensor:[graph isFiniteWithTensor:t name:nil]
                                        toType:MPSDataTypeFloat32
                                          name:nil];
    NSMutableArray<NSNumber*>* axes = [NSMutableArray array];
    for (int d = 0; d < rank; ++d) [axes addObject:@(d)];
    return [graph reductionMinimumWithTensor:finite axes:axes name:nil];
}

static bool mpsFlagSet(MPSGraphTensorData* flag) {
    if (flag == nil) THROW_EXCEPTION("MPS conv2d device execution produced no finiteness flag");
    float value = 0.f;
    [flag.mpsndarray readBytes:&value strideBytes:nil];
    return value == 1.f;
}

static Status conv2dMPS(graph::Context& block, NDArray* input, NDArray* weights, NDArray* bias, NDArray* output) {
    MpsConv2dGeometry g;
    if (!mpsConv2dGeometry(block, input, weights, bias, output, g))
        THROW_EXCEPTION("MPS conv2d: geometry no longer matches the admitted contract");
    @autoreleasepool {
      @try {
        auto& manager = mpsUtils::MPSDeviceManager::getInstance();
        MPSGraph* graph = [[MPSGraph alloc] init];
        MPSGraphDevice* device = [MPSGraphDevice deviceWithMTLDevice:manager.getDevice()];
        NSMutableDictionary<MPSGraphTensor*, MPSGraphTensorData*>* feeds = [NSMutableDictionary dictionary];
        const auto feed = [&](NDArray* array) -> MPSGraphTensor* {
            NSMutableArray<NSNumber*>* dimensions = [NSMutableArray array];
            for (int d = 0; d < array->rankOf(); ++d) [dimensions addObject:@(array->sizeAt(d))];
            MPSGraphTensor* t = [graph placeholderWithShape:dimensions dataType:MPSDataTypeFloat32 name:nil];
            NSData* bytes = [NSData dataWithBytes:array->buffer() length:array->lengthOf() * sizeof(float)];
            feeds[t] = [[MPSGraphTensorData alloc] initWithDevice:device data:bytes shape:dimensions
                                                         dataType:MPSDataTypeFloat32];
            return t;
        };

        MPSGraphTensor* source = feed(input);
        MPSGraphTensor* filter = feed(weights);
        MPSGraphTensor* inputFinite = mpsAllFiniteFlag(graph, source, 4);
        MPSGraphTensor* weightsFinite = mpsAllFiniteFlag(graph, filter, 4);
        MPSGraphTensorNamedDataLayout weightsLayout = MPSGraphTensorNamedDataLayoutOIHW;
        if (g.wFormat == 0) {
            weightsLayout = MPSGraphTensorNamedDataLayoutHWIO;
        } else if (g.wFormat == 2) {
            // [oC,kH,kW,iC] -> [oC,iC,kW,kH] -> [oC,iC,kH,kW]
            filter = [graph transposeTensor:filter dimension:1 withDimension:3 name:nil];
            filter = [graph transposeTensor:filter dimension:2 withDimension:3 name:nil];
        }

        MPSGraphConvolution2DOpDescriptor* descriptor = [MPSGraphConvolution2DOpDescriptor
            descriptorWithStrideInX:static_cast<NSUInteger>(g.sW)
                          strideInY:static_cast<NSUInteger>(g.sH)
                    dilationRateInX:static_cast<NSUInteger>(g.dW)
                    dilationRateInY:static_cast<NSUInteger>(g.dH)
                             groups:1
                        paddingLeft:static_cast<NSUInteger>(g.padLeft)
                       paddingRight:static_cast<NSUInteger>(g.padRight)
                         paddingTop:static_cast<NSUInteger>(g.padTop)
                      paddingBottom:static_cast<NSUInteger>(g.padBottom)
                       paddingStyle:MPSGraphPaddingStyleExplicit
                         dataLayout:g.isNCHW ? MPSGraphTensorNamedDataLayoutNCHW
                                             : MPSGraphTensorNamedDataLayoutNHWC
                      weightsLayout:weightsLayout];
        if (descriptor == nil) THROW_EXCEPTION("MPS conv2d: convolution descriptor rejected");

        MPSGraphTensor* result = [graph convolution2DWithSourceTensor:source
                                                        weightsTensor:filter
                                                           descriptor:descriptor
                                                                 name:nil];
        if (bias != nullptr) {
            // Native adds bias after the GEMM (helpers::addBias), one value per output channel.
            MPSGraphTensor* b = feed(bias);
            NSArray<NSNumber*>* biasShape = g.isNCHW ? @[@1, @(g.oC), @1, @1] : @[@1, @1, @1, @(g.oC)];
            b = [graph reshapeTensor:b withShape:biasShape name:nil];
            result = [graph additionWithPrimaryTensor:result secondaryTensor:b name:nil];
        }

        NSDictionary<MPSGraphTensor*, MPSGraphTensorData*>* outputs = [graph runWithMTLCommandQueue:
            manager.getCommandQueue() feeds:feeds targetTensors:@[result, inputFinite, weightsFinite]
            targetOperations:nil];
        MPSGraphTensorData* produced = outputs[result];
        if (produced == nil) THROW_EXCEPTION("MPS conv2d device execution produced no output");
        if (!mpsFlagSet(outputs[inputFinite]) || !mpsFlagSet(outputs[weightsFinite])) {
            // Non-finite operand: native's per-window propagation, not the vendor algorithm's.
            ConvolutionUtils::conv2d(block, input, weights, bias, output, g.kH, g.kW, g.sH, g.sW, INT_ARG(4),
                                     INT_ARG(5), g.dH, g.dW, static_cast<int>(INT_ARG(8)), g.isNCHW ? 1 : 0,
                                     g.wFormat);
            return Status::OK;
        }

        std::vector<LongType> denseShape = g.isNCHW
            ? std::vector<LongType>{g.bS, g.oC, g.oH, g.oW}
            : std::vector<LongType>{g.bS, g.oH, g.oW, g.oC};
        NSArray<NSNumber*>* producedShape = produced.shape;
        if (producedShape.count != 4) THROW_EXCEPTION("MPS conv2d produced a tensor of unexpected rank");
        for (int d = 0; d < 4; ++d) {
            if (producedShape[d].longLongValue != denseShape[d])
                THROW_EXCEPTION("MPS conv2d produced a tensor of unexpected shape");
        }

        NDArray dense('c', denseShape, DataType::FLOAT32, output->getContext());
        [produced.mpsndarray readBytes:dense.buffer() strideBytes:nil];
        output->assign(&dense);
        return Status::OK;
      } @catch (NSException* error) {
        const char* reason = [[error reason] UTF8String];
        THROW_EXCEPTION(reason == nullptr ? "MPS conv2d device execution failed" : reason);
      }
    }
    return Status::BAD_ARGUMENTS;
}

PLATFORM_IMPL(conv2d, ENGINE_MPS) {
    auto input = INPUT_VARIABLE(0);
    auto weights = INPUT_VARIABLE(1);
    NDArray* bias = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;
    return conv2dMPS(block, input, weights, bias, OUTPUT_VARIABLE(0));
}

PLATFORM_CHECK(conv2d, ENGINE_MPS) {
    if (@available(macOS 12.0, iOS 15.0, *)) {
        if (!block.isUseMPS() || !mpsUtils::MPSDeviceManager::getInstance().isAvailable()) return false;
    } else {
        return false;
    }
    const auto version = HelperVersionRegistry::getInstance().getHelperInfo(HelperNames::MPS);
    if (!version.available || !version.versionCompatible ||
        !hasCapability(version.capabilities, HelperCapability::GRAPH_EXECUTION)) return false;
    if (block.width() < 2 || block.width() > 3) return false;

    auto input = INPUT_VARIABLE(0);
    auto weights = INPUT_VARIABLE(1);
    NDArray* bias = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;
    auto output = OUTPUT_VARIABLE(0);
    if (!mpsConvPackedFloat(input) || !mpsConvPackedFloat(weights) ||
        (bias != nullptr && !mpsConvPackedFloat(bias))) return false;
    if (output == nullptr || output->isEmpty() || output->dataType() != DataType::FLOAT32) return false;

    MpsConv2dGeometry g;
    if (!mpsConv2dGeometry(block, input, weights, bias, output, g)) return false;
    const double work = static_cast<double>(g.bS) * g.oH * g.oW * g.oC * g.kH * g.kW * g.iC;
    return work >= static_cast<double>(kMpsMinConvWork);
}

#endif  // HAVE_MPS

}  // namespace platforms
}  // namespace ops
}  // namespace sd
