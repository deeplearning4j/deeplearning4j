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
// Apple Accelerate framework helper utilities implementation
//

#include "accelerateUtils.h"
#include <ConstMessages.h>
#include <graph/kernelspec/ConvolutionWeightAxes.h>
#include <graph/kernelspec/MatmulEpilogueBinding.h>
#include <graph/kernelspec/VendorAdmission.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <graph/kernelspec/VendorTensorLayoutSlot.h>
#include <system/Environment.h>

#include <system/BackendNamespace.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
namespace accelerateUtils {

namespace {

// AccelerateFamily::VECTOR: the element types and the suffix of the single- or double-precision entry point
// (vDSP_*, vv*f / vv*, cblas_s* / cblas_d*) a row keyed on the type names.
struct VectorElement {
    sd::DataType type;
    const char* suffix;
};

const std::vector<VectorElement>& vectorElements() {
    static const std::vector<VectorElement> elements = {{sd::DataType::FLOAT32, "_f32"},
                                                        {sd::DataType::DOUBLE, "_f64"}};
    return elements;
}

std::vector<sd::DataType> vectorTypes() {
    std::vector<sd::DataType> types;
    for (const VectorElement& element : vectorElements()) types.push_back(element.type);
    return types;
}

}  // namespace

const std::vector<sd::DataType>& accelerateFamilyStorage(AccelerateFamily family) {
    // One list per family, in AccelerateFamily's declaration order (accelerateUtils.h states what each family
    // binds and what is excluded).
    static const std::vector<sd::DataType> tables[] = {
        /* VECTOR */ vectorTypes(),
        /* BNNS   */ {sd::DataType::FLOAT32},
        /* INDEX  */ {sd::DataType::INT64, sd::DataType::INT32},
    };
    static_assert(sizeof(tables) / sizeof(tables[0]) == static_cast<size_t>(AccelerateFamily::COUNT),
                  "every AccelerateFamily needs exactly one storage list");
    const size_t index = static_cast<size_t>(family);
    if (index >= static_cast<size_t>(AccelerateFamily::COUNT)) THROW_EXCEPTION("Accelerate dtype table: unknown family");
    return tables[index];
}

bool accelerateFamilyStores(AccelerateFamily family, sd::DataType type) {
    const std::vector<sd::DataType>& storage = accelerateFamilyStorage(family);
    return std::find(storage.begin(), storage.end(), type) != storage.end();
}

std::string accelerateFamilyTypeNames(AccelerateFamily family) {
    std::string names;
    for (sd::DataType type : accelerateFamilyStorage(family)) {
        if (!names.empty()) names += " or ";
        names += sd::DataTypeUtils::asString(type);
    }
    return names;
}

const char* accelerateEntrySuffix(sd::DataType type) {
    for (const VectorElement& element : vectorElements())
        if (element.type == type) return element.suffix;
    THROW_EXCEPTION(("Accelerate entry suffix: " + sd::DataTypeUtils::asString(type) +
                     " has no single- or double-precision entry point")
                        .c_str());
    return nullptr;
}

bool isAccelerateSupported(sd::DataType dtype) {
    // Every Accelerate helper in this directory implements AccelerateFamily::VECTOR only (the BNNS paths check
    // AccelerateFamily::BNNS themselves). Admitting another dtype would select a helper whose IMPL writes
    // nothing for it.
    return accelerateFamilyStores(AccelerateFamily::VECTOR, dtype);
}

// Dense C strides, size-1 axes ignored: the central VendorTensorLayout rule.
bool isContiguous(const NDArray& arr) {
    return kernelspec::vendorTensorLayoutOf(const_cast<NDArray&>(arr)).isDenseC();
}

kernelspec::VendorOperandRule accelerateOperandRule(const char* consumer) {
    kernelspec::VendorOperandRule rule;
    rule.vendor = consumer;
    // vDSP / vForce / BLAS take plain float / double pointers: no vendor
    // element enum, the compute set alone decides the dtype.
    rule.storageMapped = nullptr;
    rule.computeTypes = accelerateFamilyStorage(AccelerateFamily::VECTOR);
    // The helpers walk the buffer linearly in C order.
    rule.layout = kernelspec::VendorLayoutRule::DENSE_C;
    // vForce entry points and the helpers' element loops take an `int` count;
    // a longer array would be truncated, so it stays on the generic path.
    rule.maxLength = std::numeric_limits<int>::max();
    return rule;
}

std::string accelerateOperandRejection(std::initializer_list<NDArray*> operands, const char* consumer) {
    return kernelspec::vendorOperandRejection(accelerateOperandRule(consumer), operands);
}

namespace {

// A non-empty dense c-order operand of a BNNS element type.
bool denseBnns(const NDArray* a) {
    return a != nullptr && accelerateFamilyStores(AccelerateFamily::BNNS, a->dataType()) && !a->isEmpty() &&
           isContiguous(*a);
}

// A non-empty operand of the element type of `like` (an operand denseBnns admitted): the operands of one BNNS
// layer share one element type.
bool bnnsOperandLike(const NDArray* a, const NDArray* like) {
    return a != nullptr && !a->isEmpty() && a->dataType() == like->dataType();
}

// The BNNS element types as a decline reason names them.
std::string bnnsTypes() { return accelerateFamilyTypeNames(AccelerateFamily::BNNS); }

// Layout/window constraints every BNNS image layer here shares.
std::string channelFirstWindowRejection(const kernelspec::ConvolutionContract& c) {
    if (!c.isNCHW)
        return "BNNS ImageCHW describes only channel-first image memory; channel-last (NWC/NHWC) data has no BNNS "
               "image layout";
    const int r = static_cast<int>(c.rank);
    for (int d = 0; d < r; ++d) {
        if (c.dilation[d] != 1) return "the BNNS path sets no dilation; every dilation must be 1";
        if (c.padBefore[d] < 0) return "BNNS padding must be non-negative";
        if (c.padAfter[d] != c.padBefore[d])
            return "BNNS x_padding/y_padding pad both sides equally; this call's trailing padding differs from its "
                   "leading padding (odd SAME split or CAUSAL)";
    }
    return "";
}

}  // namespace

std::string bnnsConvolutionRejection(const kernelspec::ConvolutionContract& contract, const NDArray* input,
                                     const NDArray* weights, const NDArray* bias, const NDArray* output) {
    if (!contract.supported()) return contract.reason;
    const bool depthwise = contract.expansion == kernelspec::ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM;
    if ((contract.expansion != kernelspec::ConvolutionExpansion::CONV_IM2COL_GEMM && !depthwise) ||
        contract.temporalHistory)
        return "the BNNS convolution runs only a forward dense or depthwise convolution";
    const int r = static_cast<int>(contract.rank);
    if (r != 1 && r != 2) return "the BNNS ImageCHW convolution covers spatial rank 1 (as H = 1) and 2 only";
    if (input == nullptr || weights == nullptr || output == nullptr)
        return "the BNNS convolution needs its data, weights and output operands";
    if (input->rankOf() != r + 2 || weights->rankOf() != r + 2 || output->rankOf() != r + 2)
        return "data, weights and output must all have rank spatialRank + 2";
    const std::string window = channelFirstWindowRejection(contract);
    if (!window.empty()) return window;
    if (!denseBnns(input) || !denseBnns(output))
        return "BNNS convolution data and output must be non-empty dense c-order " + bnnsTypes() +
               " (one ImageCHW per batch element)";
    if (!bnnsOperandLike(weights, input) || !bnnsOperandLike(output, input))
        return "BNNS convolution weights and output must be non-empty and share the data operand's " + bnnsTypes() +
               " element type";
    const sd::LongType oC = output->sizeAt(1);
    // kernelspec::matmulBiasBindable, the one bias-bindable rule: rank == 1, the output's BNNS element type,
    // length == oC and a contiguous stride.
    if (bias != nullptr && !kernelspec::matmulBiasBindable(bias, output->dataType(), oC))
        return "BNNS convolution bias must be a dense rank-1 vector of the output's " + bnnsTypes() +
               " element type and the output channel count";
    if (depthwise && oC != input->sizeAt(1) * static_cast<sd::LongType>(contract.depthMultiplier))
        return "depthwise output channels must equal iC * mC";
    if (kernelspec::convolutionWeightsToFormat1(r, contract.wFormat).size() != static_cast<size_t>(r + 2))
        return "the contract's weight format has no OIHW repack";
    return "";
}

std::string bnnsConvolutionBackwardRejection(const kernelspec::ConvolutionContract& contract, const NDArray* input,
                                             const NDArray* weights, const NDArray* gradOutput,
                                             const NDArray* gradInput, const NDArray* gradWeights,
                                             const NDArray* gradBias) {
    if (!contract.supported()) return contract.reason;
    const bool depthwise = contract.expansion == kernelspec::ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM;
    if ((contract.expansion != kernelspec::ConvolutionExpansion::CONV_IM2COL_GEMM && !depthwise) ||
        contract.temporalHistory)
        return "the BNNS convolution backward runs only a dense or depthwise convolution gradient";
    const int r = static_cast<int>(contract.rank);
    if (r != 1 && r != 2)
        return "the BNNS ImageCHW convolution backward covers spatial rank 1 (as H = 1) and 2 only";
    if (input == nullptr || weights == nullptr || gradOutput == nullptr)
        return "the BNNS convolution backward needs its data, weights and upstream gradient operands";
    if (gradInput == nullptr && gradWeights == nullptr)
        return "the BNNS convolution backward names no gradient output";
    if (input->rankOf() != r + 2 || weights->rankOf() != r + 2 || gradOutput->rankOf() != r + 2)
        return "data, weights and the upstream gradient must all have rank spatialRank + 2";
    const std::string window = channelFirstWindowRejection(contract);
    if (!window.empty()) return window;
    if (!denseBnns(input) || !denseBnns(gradOutput))
        return "BNNS convolution backward data and upstream gradient must be non-empty dense c-order " + bnnsTypes() +
               " (one ImageCHW per batch element)";
    if (!bnnsOperandLike(weights, input) || !bnnsOperandLike(gradOutput, input))
        return "BNNS convolution backward weights and upstream gradient must be non-empty and share the data "
               "operand's " +
               bnnsTypes() + " element type";
    const sd::LongType oC = gradOutput->sizeAt(1);
    if (depthwise && oC != input->sizeAt(1) * static_cast<sd::LongType>(contract.depthMultiplier))
        return "depthwise output channels must equal iC * mC";
    if (kernelspec::convolutionWeightsToFormat1(r, contract.wFormat).size() != static_cast<size_t>(r + 2))
        return "the contract's weight format has no OIHW repack";
    if (gradInput != nullptr) {
        if (!denseBnns(gradInput) || !bnnsOperandLike(gradInput, input))
            return "BNNS convolution backward gradInput must be non-empty dense c-order " + bnnsTypes() +
                   " of the data operand's element type";
        if (!const_cast<NDArray*>(gradInput)->isSameShape(const_cast<NDArray*>(input)))
            return "gradInput must be shaped like the data operand";
    }
    if (gradWeights != nullptr) {
        if (!bnnsOperandLike(gradWeights, input))
            return "BNNS convolution backward gradWeights must be non-empty " + bnnsTypes() +
                   " of the data operand's element type";
        if (!isContiguous(*gradWeights)) return "BNNS convolution backward gradWeights must be dense c-order";
        if (!const_cast<NDArray*>(gradWeights)->isSameShape(const_cast<NDArray*>(weights)))
            return "gradWeights must be shaped like weights";
    }
    if (gradBias != nullptr && !kernelspec::matmulBiasBindable(gradBias, gradOutput->dataType(), oC))
        return "BNNS convolution backward gradBias must be a dense rank-1 vector of the upstream gradient's " +
               bnnsTypes() + " element type and the output channel count";
    return "";
}

std::string bnnsPooling2dRejection(const kernelspec::ConvolutionContract& contract, const NDArray* input,
                                   const NDArray* output) {
    if (!contract.supported()) return contract.reason;
    const bool avg = contract.expansion == kernelspec::ConvolutionExpansion::AVG_POOL;
    if (contract.expansion != kernelspec::ConvolutionExpansion::MAX_POOL && !avg)
        return "the BNNS pooling runs only forward max or average pooling";
    if (contract.rank != kernelspec::ConvSpatialRank::RANK_2D) return "the BNNS pooling covers spatial rank 2 only";
    if (input == nullptr || output == nullptr || input->rankOf() != 4 || output->rankOf() != 4)
        return "BNNS pooling needs rank-4 data and output";
    const std::string window = channelFirstWindowRejection(contract);
    if (!window.empty()) return window;
    if (!denseBnns(input) || !denseBnns(output))
        return "BNNS pooling data and output must be non-empty dense c-order " + bnnsTypes() +
               " (one ImageCHW per batch element)";
    if (output->dataType() != input->dataType()) return "BNNS pooling data and output must share one element type";
    if (output->sizeAt(1) != input->sizeAt(1)) return "pooling keeps the channel count";
    if (avg && !contract.avgPoolDivides)
        return "BNNS has no window-SUM pooling function (avgpool extraParam0 other than 0 or 1)";
    if (!avg && (contract.padBefore[0] != 0 || contract.padBefore[1] != 0))
        return "BNNS max pooling does not specify the value it reads in the padded border; native max pooling reads "
               "only real elements";
    return "";
}

#ifdef HAVE_ACCELERATE
namespace {

// One batch element of a channel-first operand: rank 3 (NCW) is an image with H = 1, rank 4 is NCHW.
struct BnnsImage {
    sd::LongType n = 0, c = 0, h = 1, w = 0;
    sd::LongType plane() const { return c * h * w; }
};

BnnsImage channelFirstImage(const NDArray* a) {
    BnnsImage g;
    g.n = a->sizeAt(0);
    g.c = a->sizeAt(1);
    if (a->rankOf() == 4) {
        g.h = a->sizeAt(2);
        g.w = a->sizeAt(3);
    } else {
        g.h = 1;
        g.w = a->sizeAt(2);
    }
    return g;
}

// The contract's per-dim window as BNNS's (H, W) pair; spatial rank 1 is W alone with a trivial H.
struct BnnsWindow {
    sd::LongType kH = 1, kW = 1, sH = 1, sW = 1, pH = 0, pW = 0;
};

BnnsWindow windowOf(const kernelspec::ConvolutionContract& c) {
    const int r = static_cast<int>(c.rank);
    BnnsWindow w;
    w.kW = c.kernel[r - 1];
    w.sW = c.stride[r - 1];
    w.pW = c.padBefore[r - 1];
    if (r == 2) {
        w.kH = c.kernel[0];
        w.sH = c.stride[0];
        w.pH = c.padBefore[0];
    }
    return w;
}

// Packed ImageCHW descriptor of one batch element (W fastest, then H, then C).
BNNSNDArrayDescriptor imageDescriptor(const BnnsImage& g) {
    BNNSNDArrayDescriptor d;
    memset(&d, 0, sizeof(d));
    d.layout = BNNSDataLayoutImageCHW;
    d.size[0] = static_cast<size_t>(g.w);
    d.size[1] = static_cast<size_t>(g.h);
    d.size[2] = static_cast<size_t>(g.c);
    d.stride[0] = 1;
    d.stride[1] = static_cast<size_t>(g.w);
    d.stride[2] = static_cast<size_t>(g.h * g.w);
    d.data_type = BNNSDataTypeFloat32;
    return d;
}

// The permutation from a convolution weight's own wFormat axis order to BNNS's packed
// [O][I per group][kH][kW] order -- bnnsConvolutionForward's dense repack and
// bnnsConvolutionBackward's weight-gradient unpack share this EXACT permutation (computed once
// here instead of twice) so the two directions cannot silently drift apart.
std::vector<sd::LongType> weightFormat1Axes(int spatialRank, int wFormat, bool depthwise) {
  std::vector<int> axes = kernelspec::convolutionWeightsToFormat1(spatialRank, wFormat);
  if (depthwise) std::swap(axes[0], axes[1]);
  return std::vector<sd::LongType>(axes.begin(), axes.end());
}

// The inverse of weightFormat1Axes: permuting a packed-format1 array by this axis vector recovers
// the original wFormat axis order (permute composed with its inverse is the identity).
std::vector<sd::LongType> inverseAxes(const std::vector<sd::LongType>& axes) {
  std::vector<sd::LongType> inverse(axes.size());
  for (size_t j = 0; j < axes.size(); ++j) inverse[static_cast<size_t>(axes[j])] = static_cast<sd::LongType>(j);
  return inverse;
}

// Applies `filter` to every batch element of dense channel-first `input`/`output`, then destroys it.
void applyPerBatch(BNNSFilter filter, const char* what, NDArray* input, NDArray* output) {
    if (filter == nullptr) THROW_EXCEPTION(what);
    const BnnsImage in = channelFirstImage(input), out = channelFirstImage(output);
    const float* x = input->bufferAsT<float>();
    float* z = output->bufferAsT<float>();
    for (sd::LongType b = 0; b < in.n; ++b) {
        if (BNNSFilterApply(filter, x + b * in.plane(), z + b * out.plane()) != 0) {
            BNNSFilterDestroy(filter);
            THROW_EXCEPTION(what);
        }
    }
    BNNSFilterDestroy(filter);
}

}  // namespace

void bnnsConvolutionForward(const kernelspec::ConvolutionContract& contract, NDArray* input, NDArray* weights,
                            NDArray* bias, NDArray* output) {
    const std::string why = bnnsConvolutionRejection(contract, input, weights, bias, output);
    if (!why.empty()) THROW_EXCEPTION(("ACCELERATE BNNS convolution: " + why).c_str());
    const int r = static_cast<int>(contract.rank);
    const bool depthwise = contract.expansion == kernelspec::ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM;
    const BnnsImage in = channelFirstImage(input), out = channelFirstImage(output);
    const BnnsWindow win = windowOf(contract);

    // Repack the weights into BNNS's packed OIHW ([O][I per group][kH][kW]). Format 1 is [oC, iC, k...]
    // for a dense convolution and [mC, iC, k...] for a depthwise one, whose BNNS groups (one per input
    // channel, output channel ic*mC + m) need [iC][mC] instead.
    // NDArray::permute takes its axes by non-const lvalue reference, so the axis vectors are not const.
    std::vector<sd::LongType> permutation = weightFormat1Axes(r, contract.wFormat, depthwise);
    NDArray* view = weights->permute(permutation, false, false);
    std::vector<sd::LongType> packedShape(view->shapeOf(), view->shapeOf() + view->rankOf());
    NDArray packed('c', packedShape, sd::DataType::FLOAT32, weights->getContext());
    packed.assign(view);
    delete view;

    const sd::LongType inPerGroup = depthwise ? 1 : in.c;
    BNNSNDArrayDescriptor wDesc;
    memset(&wDesc, 0, sizeof(wDesc));
    wDesc.layout = BNNSDataLayoutConvolutionWeightsOIHW;
    wDesc.size[0] = static_cast<size_t>(win.kW);
    wDesc.size[1] = static_cast<size_t>(win.kH);
    wDesc.size[2] = static_cast<size_t>(inPerGroup);
    wDesc.size[3] = static_cast<size_t>(out.c);
    wDesc.stride[0] = 1;
    wDesc.stride[1] = static_cast<size_t>(win.kW);
    wDesc.stride[2] = static_cast<size_t>(win.kW * win.kH);
    wDesc.stride[3] = static_cast<size_t>(win.kW * win.kH * inPerGroup);
    wDesc.data_type = BNNSDataTypeFloat32;
    wDesc.data = packed.buffer();

    BNNSLayerParametersConvolution params;
    memset(&params, 0, sizeof(params));
    params.i_desc = imageDescriptor(in);
    params.w_desc = wDesc;
    params.o_desc = imageDescriptor(out);
    params.x_stride = static_cast<size_t>(win.sW);
    params.y_stride = static_cast<size_t>(win.sH);
    params.x_padding = static_cast<size_t>(win.pW);
    params.y_padding = static_cast<size_t>(win.pH);
    params.groups = static_cast<size_t>(depthwise ? in.c : 1);
    if (bias != nullptr) {
        params.bias.layout = BNNSDataLayoutVector;
        params.bias.size[0] = static_cast<size_t>(out.c);
        params.bias.stride[0] = 1;
        params.bias.data_type = BNNSDataTypeFloat32;
        params.bias.data = bias->buffer();
    }

    applyPerBatch(BNNSFilterCreateLayerConvolution(&params, nullptr), "ACCELERATE BNNS convolution failed", input,
                  output);
}

void bnnsPooling2dForward(const kernelspec::ConvolutionContract& contract, NDArray* input, NDArray* output) {
    const std::string why = bnnsPooling2dRejection(contract, input, output);
    if (!why.empty()) THROW_EXCEPTION(("ACCELERATE BNNS pooling: " + why).c_str());
    const BnnsWindow win = windowOf(contract);

    BNNSLayerParametersPooling params;
    memset(&params, 0, sizeof(params));
    params.i_desc = imageDescriptor(channelFirstImage(input));
    params.o_desc = imageDescriptor(channelFirstImage(output));
    // avgPoolIncludePad: native extraParam0 == 1 divides by the nominal kernel area, 0 by the real-element
    // count -- BNNS's two average counting modes (bnnsPooling2dRejection declines the window-SUM mode).
    if (contract.expansion == kernelspec::ConvolutionExpansion::AVG_POOL)
        params.pooling_function = contract.avgPoolIncludePad ? BNNSPoolingFunctionAverageCountIncludePadding
                                                             : BNNSPoolingFunctionAverageCountExcludePadding;
    else
        params.pooling_function = BNNSPoolingFunctionMax;
    params.k_width = static_cast<size_t>(win.kW);
    params.k_height = static_cast<size_t>(win.kH);
    params.x_stride = static_cast<size_t>(win.sW);
    params.y_stride = static_cast<size_t>(win.sH);
    params.x_padding = static_cast<size_t>(win.pW);
    params.y_padding = static_cast<size_t>(win.pH);

    applyPerBatch(BNNSFilterCreateLayerPooling(&params, nullptr), "ACCELERATE BNNS pooling failed", input, output);
}

void bnnsConvolutionBackward(const kernelspec::ConvolutionContract& contract, NDArray* input, NDArray* weights,
                             NDArray* gradOutput, NDArray* gradInput, NDArray* gradWeights, NDArray* gradBias) {
    const std::string why =
        bnnsConvolutionBackwardRejection(contract, input, weights, gradOutput, gradInput, gradWeights, gradBias);
    if (!why.empty()) THROW_EXCEPTION(("ACCELERATE BNNS convolution backward: " + why).c_str());
    const int r = static_cast<int>(contract.rank);
    const bool depthwise = contract.expansion == kernelspec::ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM;
    const BnnsImage in = channelFirstImage(input), out = channelFirstImage(gradOutput);
    const BnnsWindow win = windowOf(contract);
    const sd::LongType inPerGroup = depthwise ? 1 : in.c;

    // The SAME format1 ([O][I per group][kH][kW]) repack bnnsConvolutionForward packs `weights`
    // into: BNNSFilterApplyBackwardBatch reads the filter through the identical
    // BNNSLayerParametersConvolution/BNNSFilter the forward call builds, so weights_delta comes
    // back in that same packed layout; the inverse permutation below unpacks it into gradWeights'
    // own wFormat order.
    std::vector<sd::LongType> axes = weightFormat1Axes(r, contract.wFormat, depthwise);
    NDArray* view = weights->permute(axes, false, false);
    std::vector<sd::LongType> packedShape(view->shapeOf(), view->shapeOf() + view->rankOf());
    NDArray packed('c', packedShape, sd::DataType::FLOAT32, weights->getContext());
    packed.assign(view);
    delete view;

    BNNSNDArrayDescriptor wDesc;
    memset(&wDesc, 0, sizeof(wDesc));
    wDesc.layout = BNNSDataLayoutConvolutionWeightsOIHW;
    wDesc.size[0] = static_cast<size_t>(win.kW);
    wDesc.size[1] = static_cast<size_t>(win.kH);
    wDesc.size[2] = static_cast<size_t>(inPerGroup);
    wDesc.size[3] = static_cast<size_t>(out.c);
    wDesc.stride[0] = 1;
    wDesc.stride[1] = static_cast<size_t>(win.kW);
    wDesc.stride[2] = static_cast<size_t>(win.kW * win.kH);
    wDesc.stride[3] = static_cast<size_t>(win.kW * win.kH * inPerGroup);
    wDesc.data_type = BNNSDataTypeFloat32;
    wDesc.data = packed.buffer();

    BNNSLayerParametersConvolution params;
    memset(&params, 0, sizeof(params));
    params.i_desc = imageDescriptor(in);
    params.w_desc = wDesc;
    params.o_desc = imageDescriptor(out);
    params.x_stride = static_cast<size_t>(win.sW);
    params.y_stride = static_cast<size_t>(win.sH);
    params.x_padding = static_cast<size_t>(win.pW);
    params.y_padding = static_cast<size_t>(win.pH);
    params.groups = static_cast<size_t>(depthwise ? in.c : 1);
    // No params.bias: BNNSFilterApplyBackwardBatch reads the bias gradient only through its own
    // separate bias_delta descriptor below, never through the forward-only params.bias field.

    BNNSFilter filter = BNNSFilterCreateLayerConvolution(&params, nullptr);
    if (filter == nullptr) THROW_EXCEPTION("ACCELERATE BNNS convolution backward filter create failed");

    BNNSNDArrayDescriptor inDelta = imageDescriptor(in);
    BNNSNDArrayDescriptor outDelta = imageDescriptor(out);
    if (gradInput != nullptr) inDelta.data = gradInput->bufferAsT<float>();
    outDelta.data = gradOutput->bufferAsT<float>();

    NDArray packedGradWeights;
    BNNSNDArrayDescriptor packedWeightsDelta = wDesc;
    if (gradWeights != nullptr) {
        packedGradWeights = NDArray('c', packedShape, sd::DataType::FLOAT32, weights->getContext());
        packedWeightsDelta.data = packedGradWeights.buffer();
    }

    BNNSNDArrayDescriptor biasDelta;
    memset(&biasDelta, 0, sizeof(biasDelta));
    if (gradBias != nullptr) {
        biasDelta.layout = BNNSDataLayoutVector;
        biasDelta.size[0] = static_cast<size_t>(out.c);
        biasDelta.stride[0] = 1;
        biasDelta.data_type = BNNSDataTypeFloat32;
        biasDelta.data = gradBias->bufferAsT<float>();
    }

    const float* x = input->bufferAsT<float>();
    // `out`/`out_stride` (the forward layer OUTPUT) are the one optional raw-pointer pair this
    // call takes besides `in` -- convolution's backward math is linear in x/w (no fused
    // activation this primitive claims, see AccelerateConvolutionPrimitive's own class comment),
    // so the forward output is never read; BNNSFilterApplyBackwardBatch's own `out` parameter is
    // UnsafeRawPointer? (optional), and nullptr/0 is its documented "unused" form.
    const int status = BNNSFilterApplyBackwardBatch(
        filter, static_cast<size_t>(in.n), x, static_cast<size_t>(in.plane()),
        gradInput != nullptr ? &inDelta : nullptr, static_cast<size_t>(in.plane()), nullptr, 0, &outDelta,
        static_cast<size_t>(out.plane()), gradWeights != nullptr ? &packedWeightsDelta : nullptr,
        gradBias != nullptr ? &biasDelta : nullptr);
    BNNSFilterDestroy(filter);
    if (status != 0) THROW_EXCEPTION("ACCELERATE BNNS convolution backward failed");

    if (gradWeights != nullptr) {
        std::vector<sd::LongType> inverse = inverseAxes(axes);
        NDArray* gradWeightsView = packedGradWeights.permute(inverse, false, false);
        gradWeights->assign(gradWeightsView);
        delete gradWeightsView;
    }
}
#endif

}  // namespace accelerateUtils
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
