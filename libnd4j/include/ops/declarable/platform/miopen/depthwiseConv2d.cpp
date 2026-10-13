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
// MIOpen depthwise_conv2d / depthwise_conv2d_bp for ZLUDA AMD.
//
// Native semantics (helpers/cuda/convolutions_depthwiseConv2d{,BP}.cu):
//  - IArgs: kH, kW, sH, sW, pH, pW, dH, dW, paddingMode, [isNHWC], [wFormat];
//    kH/kW <= 0 take weights->sizeAt(0)/sizeAt(1);
//  - weights [kH, kW, iC, mC] (wFormat 0), [mC, iC, kH, kW] (1), [mC, kH, kW, iC] (2);
//  - output channel ic * mC + m is input channel ic convolved with weights (ic, m);
//  - SAME pads with calcPadding2D (leading pad, the remainder trails); VALID
//    uses the padding arguments.
// MIOpen runs a grouped convolution with groups = iC over weights packed as
// [iC, mC, kH, kW] and described as [iC * mC, 1, kH, kW]: filter g * mC + m of
// group g reads input channel g, which is exactly the native channel layout
// for every multiplier mC.
//

#include <system/common.h>

#if defined(HAVE_MIOPEN)

#include "miopenUtils.h"
#include <ops/declarable/helpers/convolutions.h>

namespace sd {
namespace ops {
namespace platforms {

namespace {

struct MIOpenDepthwiseArgs {
  LongType kH = 0, kW = 0, sH = 1, sW = 1, pH = 0, pW = 0, dH = 1, dW = 1;
  int paddingMode = 0;
  bool isNCHW = true;
  int wFormat = 0;
};

static bool readDepthwiseArgs(graph::Context& block, NDArray* weights, MIOpenDepthwiseArgs& args) {
  auto iArgs = block.getIArguments();
  if (iArgs->size() < 9 || weights->rankOf() != 4) return false;
  args.kH = iArgs->at(0) > 0 ? iArgs->at(0) : weights->sizeAt(0);
  args.kW = iArgs->at(1) > 0 ? iArgs->at(1) : weights->sizeAt(1);
  args.sH = iArgs->at(2);
  args.sW = iArgs->at(3);
  args.pH = iArgs->at(4);
  args.pW = iArgs->at(5);
  args.dH = iArgs->at(6);
  args.dW = iArgs->at(7);
  args.paddingMode = static_cast<int>(iArgs->at(8));
  args.isNCHW = iArgs->size() > 9 ? !iArgs->at(9) : true;
  args.wFormat = iArgs->size() > 10 ? static_cast<int>(iArgs->at(10)) : 0;
  return args.wFormat >= 0 && args.wFormat <= 2;
}

// weights axes in [iC, mC, kH, kW] order
static std::vector<LongType> depthwiseWeightsOrder(int wFormat) {
  if (wFormat == 0) return {2, 3, 0, 1};
  if (wFormat == 1) return {1, 0, 2, 3};
  return {3, 0, 1, 2};
}

static LongType depthwiseMultiplier(NDArray* weights, int wFormat) {
  // getSizesAndIndexesConv2d's output-channel weights index is the multiplier axis
  return weights->sizeAt(wFormat == 0 ? 3 : 0);
}

static bool depthwiseGeometry(const MIOpenDepthwiseArgs& args, NDArray* input, NDArray* outputOrGradO,
                              MIOpenConvolutionGeometry& geometry) {
  if (args.paddingMode != 0 && args.paddingMode != 1) return false;
  if (input->rankOf() != 4 || outputOrGradO->rankOf() != 4) return false;
  const int first = args.isNCHW ? 2 : 1;
  const LongType iH = input->sizeAt(first), iW = input->sizeAt(first + 1);
  const LongType oH = outputOrGradO->sizeAt(first), oW = outputOrGradO->sizeAt(first + 1);
  LongType pH = args.pH, pW = args.pW;
  if (args.paddingMode == 1)
    ConvolutionUtils::calcPadding2D(pH, pW, oH, oW, iH, iW, args.kH, args.kW, args.sH, args.sW, args.dH, args.dW);

  const LongType in[2] = {iH, iW}, out[2] = {oH, oW}, k[2] = {args.kH, args.kW}, s[2] = {args.sH, args.sW},
                 d[2] = {args.dH, args.dW}, p[2] = {pH, pW};
  geometry = MIOpenConvolutionGeometry{};
  geometry.spatialDims = 2;
  for (int i = 0; i < 2; ++i) {
    // negative SAME padding (kernel shorter than stride) shifts windows right: not expressible
    const LongType extra = miopenConvTrailingInputPadding(in[i], out[i], k[i], s[i], p[i], d[i]);
    if (extra < 0) return false;
    geometry.stride[i] = s[i];
    geometry.pad[i] = p[i];
    geometry.dilation[i] = d[i];
    geometry.inputPadding[i] = extra;
  }
  geometry.groups = input->sizeAt(args.isNCHW ? 1 : 3);
  return true;
}

static bool depthwiseUsable(const char* name, graph::Context& block, NDArray* input, NDArray* weights,
                            NDArray* bias, NDArray* outputOrGradO, NDArray* gradI, NDArray* gradW, NDArray* gradB) {
  Requirements req(name);
  MIOpenDepthwiseArgs args;
  if (!req.expectTrue(makeInfoVariable(readDepthwiseArgs(block, weights, args), "IARGS_AND_WEIGHTS_FORMAT"),
                      "depthwise_conv2d needs 9 IArgs, rank-4 weights and wFormat 0, 1 or 2"))
    return false;
  if (!req.expectIn(makeInfoVariable(args.paddingMode, "paddingMode"), {0, 1})) return false;

  MIOpenConvolutionGeometry geometry;
  const bool resolved = depthwiseGeometry(args, input, outputOrGradO, geometry);
  const LongType iC = input->rankOf() == 4 ? input->sizeAt(args.isNCHW ? 1 : 3) : 0;
  const LongType mC = depthwiseMultiplier(weights, args.wFormat);
  const auto expectedWeights = ConvolutionUtils::expectWeightsShape(args.wFormat, args.kH, args.kW, iC, mC);
  if (!miopenConvolutionOperandsUsable(req, 4, args.isNCHW, input, weights, bias, outputOrGradO, gradI, gradW,
                                       gradB, expectedWeights, iC * mC, resolved, geometry))
    return false;
  req.logTheSuccess();
  return req;
}

static std::vector<LongType> depthwiseDescriptorDims(NDArray* weights, const MIOpenDepthwiseArgs& args,
                                                     LongType iC) {
  return {iC * depthwiseMultiplier(weights, args.wFormat), 1, args.kH, args.kW};
}

}  // namespace

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(depthwise_conv2d, ENGINE_ZLUDA_AMD) {
  auto input = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto bias = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;
  auto output = OUTPUT_VARIABLE(0);

  MIOpenDepthwiseArgs args;
  MIOpenConvolutionGeometry geometry;
  if (!readDepthwiseArgs(block, weights, args) || !depthwiseGeometry(args, input, output, geometry))
    THROW_EXCEPTION("MIOpen depthwise_conv2d: geometry not expressible (PLATFORM_CHECK must admit the call first)");

  miopenConvolutionForwardNd(block.launchContext(), input, weights, bias, output, args.isNCHW,
                             depthwiseWeightsOrder(args.wFormat),
                             depthwiseDescriptorDims(weights, args, geometry.groups), geometry,
                             "depthwise_conv2d convolutionForwardNd");
  return Status::OK;
}

PLATFORM_CHECK(depthwise_conv2d, ENGINE_ZLUDA_AMD) {
  auto input = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto bias = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;
  auto output = OUTPUT_VARIABLE(0);
  return depthwiseUsable("MIOPEN DEPTHWISE_CONV2D OP", block, input, weights, bias, output, nullptr, nullptr,
                         nullptr);
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(depthwise_conv2d_bp, ENGINE_ZLUDA_AMD) {
  auto input = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto gradO = block.width() > 3 ? INPUT_VARIABLE(3) : INPUT_VARIABLE(2);

  auto gradI = OUTPUT_VARIABLE(0);
  auto gradW = OUTPUT_VARIABLE(1);
  auto gradB = block.width() > 3 ? OUTPUT_VARIABLE(2) : nullptr;

  MIOpenDepthwiseArgs args;
  MIOpenConvolutionGeometry geometry;
  if (!readDepthwiseArgs(block, weights, args) || !depthwiseGeometry(args, input, gradO, geometry))
    THROW_EXCEPTION(
        "MIOpen depthwise_conv2d_bp: geometry not expressible (PLATFORM_CHECK must admit the call first)");

  miopenConvolutionBackwardNd(block.launchContext(), input, weights, gradO, gradI, gradW, gradB, args.isNCHW,
                              depthwiseWeightsOrder(args.wFormat),
                              depthwiseDescriptorDims(weights, args, geometry.groups), geometry,
                              "depthwise_conv2d_bp convolutionBackwardNd");
  return Status::OK;
}

PLATFORM_CHECK(depthwise_conv2d_bp, ENGINE_ZLUDA_AMD) {
  auto input = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto bias = block.width() > 3 ? INPUT_VARIABLE(2) : nullptr;
  auto gradO = block.width() > 3 ? INPUT_VARIABLE(3) : INPUT_VARIABLE(2);
  auto gradI = OUTPUT_VARIABLE(0);
  auto gradW = OUTPUT_VARIABLE(1);
  auto gradB = block.width() > 3 ? OUTPUT_VARIABLE(2) : nullptr;
  return depthwiseUsable("MIOPEN DEPTHWISE_CONV2D_BP OP", block, input, weights, bias, gradO, gradI, gradW, gradB);
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // HAVE_MIOPEN
