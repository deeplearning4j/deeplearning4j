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
//   - input/weights/bias FLOAT32, C-packed, rank-4 input and weights, bias length oC: native adds
//     the bias after the GEMM (helpers::addBias), one rounded addition per element, and the graph
//     adds it the same way over the convolution output;
//   - every weight format (0 [kH,kW,iC,oC] = HWIO, 1 [oC,iC,kH,kW] = OIHW,
//     2 [oC,kH,kW,iC], transposed in-graph to OIHW);
//   - every padding mode, lowered to the exact top/left padding native im2col uses
//     with the bottom/right padding implied by the native output size;
//   - enough multiply-adds (kMpsMinConvWork) that the device run beats native despite the host
//     copies and the synchronous wait.
// Every admitted call keeps the MPSGraph result (user ruling 2026-11-28: a vendor op is implemented
// as the vendor op), a vendor K-contraction under its declared contraction bound (ADR-0184
// decision 5, ContractionUlpBounds.h; registrant "MPS").
// Declared vendor edge fact, non-finite operands (ADR-0159 G12): native computes every output as
// its own window's dot product (im2col + GEMM), so a NaN/Inf reaches exactly the outputs whose
// window holds it, and a padded position (im2col writes 0 there) times a NaN/Inf weight is NaN.
// MPSGraph does not document its convolution algorithm; a Winograd/FFT-class transform may carry a
// NaN/Inf into outputs whose window excludes the element (0 * NaN) and turn an Inf into NaN
// (Inf - Inf). The vendor's propagation is the result: every output native computes non-finite is
// non-finite here too, an output native computes finite is within the contraction bound or, in a
// call holding a non-finite operand only, non-finite (the vendor's spread), and which non-finite
// class (NaN or +-Inf) an output carries is the vendor's. No run-then-overwrite repairs it.
// The native output carries DL4J-compatible permuted strides, so the result is read into
// a C-order temporary and assigned.
//
// conv2d (forward, non-depthwise): moved to the composed delegation builder, the same
// CONVOLUTION/1 windowRegionMapping shape AccelerateConvolutionPrimitive (accelerate/
// acceleratePrimitives.cpp) and cuDNN's own CONVOLUTION/1 primitive (cudnnPrimitives.cu) already
// use for their forward rows. The geometry transfers cleanly -- the central WindowRegion already
// resolves pads_begin/pads_end independently of this file's own mpsConvAxisPadding far-side
// re-derivation, which stays unchanged below (it derives the SAME bottom/right padding from the
// contract's top/left padding either way; only where that top/left padding now comes from
// changed, from describeEagerConvolutionContract's iArg reads to the resolved WindowRegion's
// already-decoded padBefore). WindowRegion/ResolvedProgramCall attributes replace the STATIC shape
// facts (kernel/stride/dilation/padding/layout/weight format) a hand PLATFORM_CHECK used to
// re-derive from the op's own iArgs. This
// file's conv2d PLATFORM_IMPL/PLATFORM_CHECK pair is deleted; mpsUtils.h's matching
// DECLARE_PLATFORM(conv2d, ENGINE_MPS) is removed with it. See platform-tests/.../mixed/
// MpsDerivedDelegationParityTest.java for the parity coverage pinning this row's behavior.
//

#include <graph/kernelspec/ConvolutionContract.h>
#include <graph/kernelspec/ConvolutionPadding.h>
#include <graph/dispatch/DelegationBackend.h>
#include <graph/kernelspec/FusionHazards.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/RowDispatch.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/helpers/convolutions.h>
#include <graph/Context.h>
#include <system/platform_boilerplate.h>
#include <ConstMessages.h>
#include "mpsPrimitives.h"
#include "mpsUtils.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace sd {
namespace ops {
namespace platforms {

using kernelspec::decodeWindowRegion;
using kernelspec::DelegatedOp;
using kernelspec::ResolvedProgramCall;
using kernelspec::VendorPrimitive;
using kernelspec::WindowRegion;

#ifdef HAVE_MPS

// Below this many multiply-adds the copy-in/copy-out plus synchronous wait dominates.
static constexpr LongType kMpsMinConvWork = 1LL << 30;

struct MpsConv2dGeometry {
    LongType bS = 0, iC = 0, iH = 0, iW = 0, oC = 0, oH = 0, oW = 0;
    LongType kH = 0, kW = 0, sH = 0, sW = 0, dH = 0, dW = 0;
    LongType padTop = 0, padBottom = 0, padLeft = 0, padRight = 0;
    // The contract's resolved top/left padding.
    LongType pH = 0, pW = 0;
    bool isNCHW = true;
    int wFormat = 0;
};

// Far-side padding for one spatial axis implied by the native output size, given the
// top/left padding `before` the central CONVOLUTION contract already resolved for the op's
// padding mode (ConvolutionContract::padBefore). Returns false when the explicit-padding
// convolution MPSGraph would run does not produce exactly `out` positions.
static bool mpsConvAxisPadding(LongType in, LongType out, LongType k, LongType s, LongType d, LongType before,
                               LongType& after) {
    if (before < 0) return false;
    after = std::max<LongType>(0, kernelspec::convolutionTrailingPad(in, out, before, k, s, d));
    const LongType span = in + before + after - kernelspec::convolutionEffectiveKernel(k, d);
    return span >= 0 && kernelspec::convolutionOutputSize(in, before, after, k, s, d) == out;
}

// WindowRegion -> kernelspec::ConvolutionContract bridge (ADR-0159 shape): translates the composed
// builder's resolved geometry into the exact fields mpsConv2dGeometry reads, the same bridge
// AccelerateConvolutionPrimitive's own windowRegionToConvolutionContract (acceleratePrimitives.cpp)
// builds for BNNS. MPS has no backward row and no depth multiplier here (conv2d only, never
// depthwise_conv2d): forwardOnly() is checked below the same way Accelerate's own bridge checks it
// for its pooling rows.
static kernelspec::ConvolutionContract mpsWindowRegionToConvolutionContract(const WindowRegion& region) {
    kernelspec::ConvolutionContract c;
    if (!region.ok()) { c.reason = region.reason; return c; }
    if (region.spatial != 2) { c.reason = "MPS convolution covers spatial rank 2 only"; return c; }
    if (!region.forwardOnly()) { c.reason = "MPS convolution covers the forward direction only"; return c; }
    c.expansion = kernelspec::ConvolutionExpansion::CONV_IM2COL_GEMM;
    c.rank = kernelspec::ConvSpatialRank::RANK_2D;
    c.isNCHW = region.channelsFirst;
    c.padMode = kernelspec::ConvPadMode::VALID;  // padBefore/padAfter are already resolved values.
    c.wFormat = region.weightLayout;
    c.hasBias = region.hasBias;
    for (int d = 0; d < 2; ++d) {
        c.kernel[d] = region.kernel[d];
        c.stride[d] = region.strides[d];
        c.dilation[d] = region.dilations.empty() ? 1 : region.dilations[d];
        c.padBefore[d] = region.padsBegin[d];
        c.padAfter[d] = region.padsEnd[d];
    }
    return c;
}

// kernel/stride/dilation/padding/layout/weight format come from the central CONVOLUTION
// contract (the WindowRegion bridge above), never from the op's own iArgs.
static bool mpsConv2dGeometry(const kernelspec::ConvolutionContract& contract, NDArray* input, NDArray* weights,
                              NDArray* output, MpsConv2dGeometry& g) {
    if (!contract.supported()) return false;
    if (input->rankOf() != 4 || weights->rankOf() != 4 || output->rankOf() != 4) return false;
    g.isNCHW = contract.isNCHW;
    g.wFormat = contract.wFormat;
    if (g.wFormat < 0 || g.wFormat > 2) return false;

    LongType wKH = 0, wKW = 0, wIC = 0, wOC = 0;
    if (g.wFormat == 0) {
        wKH = weights->sizeAt(0); wKW = weights->sizeAt(1); wIC = weights->sizeAt(2); wOC = weights->sizeAt(3);
    } else if (g.wFormat == 1) {
        wOC = weights->sizeAt(0); wIC = weights->sizeAt(1); wKH = weights->sizeAt(2); wKW = weights->sizeAt(3);
    } else {
        wOC = weights->sizeAt(0); wKH = weights->sizeAt(1); wKW = weights->sizeAt(2); wIC = weights->sizeAt(3);
    }
    // The contract already resolves a kernel iArg <= 0 from the weights operand.
    g.kH = contract.kernel[0];
    g.kW = contract.kernel[1];
    if (g.kH != wKH || g.kW != wKW) return false;
    g.sH = contract.stride[0]; g.sW = contract.stride[1];
    g.dH = contract.dilation[0]; g.dW = contract.dilation[1];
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

    // padBefore is the contract's SAME/CAUSAL-resolved (or explicit VALID) top/left padding.
    g.pH = contract.padBefore[0];
    g.pW = contract.padBefore[1];
    g.padTop = g.pH;
    g.padLeft = g.pW;
    if (!mpsConvAxisPadding(g.iH, g.oH, g.kH, g.sH, g.dH, g.padTop, g.padBottom) ||
        !mpsConvAxisPadding(g.iW, g.oW, g.kW, g.sW, g.dW, g.padLeft, g.padRight))
        return false;
    return true;
}

static Status conv2dMPS(const kernelspec::ConvolutionContract& contract, NDArray* input, NDArray* weights,
                        NDArray* bias, NDArray* output) {
    MpsConv2dGeometry g;
    if (!mpsConv2dGeometry(contract, input, weights, output, g))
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
            manager.getCommandQueue() feeds:feeds targetTensors:@[result]
            targetOperations:nil];
        MPSGraphTensorData* produced = outputs[result];
        if (produced == nil) THROW_EXCEPTION("MPS conv2d device execution produced no output");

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

// CONVOLUTION/1: shares AccelerateConvolutionPrimitive/CudnnConvolutionPrimitive's own
// WindowRegion decode shape. Engine enablement (isUseMPS) is the central dispatcher's own gate
// (KernelDispatchHelper::helperEngineEnabled, the same gate every other engine's DelegatedOp rows
// rely on instead of re-checking block.isUseX() -- AccelerateConvolutionPrimitive's own
// capability() has no such check either); this primitive keeps only the genuine device/API
// availability checks the removed PLATFORM_CHECK needed (macOS 12/iOS 15 for
// MPSGraphConvolution2DOpDescriptor, the Metal device, and the MPS HelperVersionRegistry entry).
class MpsConvolutionPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "mps.convolution"; }
  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

// The WINDOW/1 region of `call`, decoded once per call through its DelegationCallState.
static const WindowRegion& mpsWindowRegion(const ResolvedProgramCall& call, kernelspec::DelegationCallState& state) {
    return state.region<WindowRegion>(call, [](const ResolvedProgramCall& c) { return decodeWindowRegion(c); });
}

std::string MpsConvolutionPrimitive::capability(const ResolvedProgramCall& call,
                                                 const std::vector<NDArray*>& inputs,
                                                 const std::vector<NDArray*>& outputs,
                                                 kernelspec::DelegationCallState& state) const {
    if (@available(macOS 12.0, iOS 15.0, *)) {
        if (!mpsUtils::MPSDeviceManager::getInstance().isAvailable()) return "MPS device unavailable";
    } else {
        return "MPS convolution2DWithSourceTensor:weightsTensor:descriptor: needs macOS 12 / iOS 15";
    }
    const auto version = HelperVersionRegistry::getInstance().getHelperInfo(HelperNames::MPS);
    if (!version.available || !version.versionCompatible ||
        !hasCapability(version.capabilities, HelperCapability::GRAPH_EXECUTION))
        return "MPS helper unavailable or version-incompatible";

    const WindowRegion& region = mpsWindowRegion(call, state);
    if (!region.ok()) return region.reason;
    if (outputs.size() != 1) return "MPS convolution needs exactly one result";
    if (region.roles.size() < 2 || region.roles[0] < 0 || region.roles[1] < 0)
        return "MPS CONVOLUTION region has no data/weights role";
    const size_t dataIdx = static_cast<size_t>(region.roles[0]);
    const size_t weightsIdx = static_cast<size_t>(region.roles[1]);
    if (dataIdx >= inputs.size() || weightsIdx >= inputs.size())
        return "MPS CONVOLUTION role index out of range";
    NDArray* input = inputs[dataIdx];
    NDArray* weights = inputs[weightsIdx];
    NDArray* output = outputs[0];
    if (input == nullptr || weights == nullptr || output == nullptr) return "MPS CONVOLUTION: missing operand";
    NDArray* bias = nullptr;
    if (region.roles.size() > 2 && region.roles[2] >= 0) {
        const size_t biasIdx = static_cast<size_t>(region.roles[2]);
        if (biasIdx >= inputs.size() || inputs[biasIdx] == nullptr) return "MPS CONVOLUTION bias role index out of range";
        bias = inputs[biasIdx];
    }

    // Central MPS operand admission (non-null, non-empty, FLOAT32, dense C-order) for every
    // operand this helper stages into an MPSGraph placeholder. `output` is written via
    // NDArray::assign from a freshly produced dense temporary, so only its dtype is checked, kept
    // deliberately asymmetric from the full dtype+layout check on input/weights.
    std::vector<NDArray*> convOperands{input, weights};
    if (bias != nullptr) convOperands.push_back(bias);
    const std::string operandReason = mpsUtils::mpsOperandRejection(convOperands);
    if (!operandReason.empty()) return operandReason;
    if (output->isEmpty() || !mpsUtils::mpsStores(output->dataType()))
        return "MPS CONVOLUTION output must be non-empty " + mpsUtils::mpsStorageNames();

    const kernelspec::ConvolutionContract contract = mpsWindowRegionToConvolutionContract(region);
    if (!contract.supported()) return contract.reason;
    MpsConv2dGeometry g;
    if (!mpsConv2dGeometry(contract, input, weights, output, g))
        return "MPS CONVOLUTION geometry does not match the resolved contract";
    if (bias != nullptr && (bias->rankOf() > 2 || bias->lengthOf() != g.oC))
        return "MPS CONVOLUTION bias must hold one value per output channel";
    const double work = static_cast<double>(g.bS) * g.oH * g.oW * g.oC * g.kH * g.kW * g.iC;
    if (work < static_cast<double>(kMpsMinConvWork))
        return "MPS CONVOLUTION below kMpsMinConvWork: the host copies and synchronous wait dominate";
    return "";
}

Status MpsConvolutionPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                    const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) {
    // The region capability() decoded for this call.
    const WindowRegion& region = mpsWindowRegion(call, state);
    NDArray* input = inputs[static_cast<size_t>(region.roles[0])];
    NDArray* weights = inputs[static_cast<size_t>(region.roles[1])];
    NDArray* bias = region.roles.size() > 2 && region.roles[2] >= 0
        ? inputs[static_cast<size_t>(region.roles[2])] : nullptr;
    NDArray* output = outputs[0];
    const kernelspec::ConvolutionContract contract = mpsWindowRegionToConvolutionContract(region);
    return conv2dMPS(contract, input, weights, bias, output);
}

VendorPrimitive& mpsConvolutionPrimitive() {
    static MpsConvolutionPrimitive primitive;
    return primitive;
}

#endif  // HAVE_MPS

std::vector<DelegatedOp> mpsConvolutionRows() {
    std::vector<DelegatedOp> rows;
#ifdef HAVE_MPS
    using Tuple = kernelspec::WindowRegionTuple;
    using Expansion = kernelspec::ConvolutionExpansion;
    for (DataType storage : mpsUtils::mpsStorage()) {
        const DataType compute = kernelspec::matmulGemmAccumulator(storage, storage, storage);
        rows.push_back(kernelspec::delegate(
            kernelspec::windowRegionMapping("mps.conv",
                                            Tuple{Expansion::CONV_IM2COL_GEMM, "Conv2D", 2, 1, false, false, false, 2,
                                                  0, storage, compute}),
            mpsConvolutionPrimitive()));
        rows.push_back(kernelspec::delegate(
            kernelspec::windowRegionMapping("mps.conv",
                                            Tuple{Expansion::CONV_IM2COL_GEMM, "Conv2DBias", 3, 1, false, false, false,
                                                  2, 0, storage, compute}),
            mpsConvolutionPrimitive()));
    }
#endif  // HAVE_MPS
    return rows;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
