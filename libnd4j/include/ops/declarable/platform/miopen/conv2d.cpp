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
// MIOpen conv2d / conv2d_bp for ZLUDA AMD.
//
// Native semantics (helpers/cuda/convolutions_conv2d.cu, convolutions_conv2dBP.cu):
//  - IArgs: kH, kW, sH, sW, pH, pW, dH, dW, paddingMode, [isNHWC], [wFormat];
//    kH/kW <= 0 take the kernel size from the weights for wFormat;
//  - weights [kH, kW, iC, oC] (wFormat 0), [oC, iC, kH, kW] (1), [oC, kH, kW, iC] (2);
//  - SAME: total = max(0, (o - 1) * s + eK - i), leading pad = total / 2, the
//    rest trails; VALID uses the padding arguments as given;
//  - out[o] = sum in[o * s - p + k * d] with out-of-range input reading zero.
// MIOpen receives NCHW packed operands, weights as [oC, iC, kH, kW], symmetric
// leading padding, and an input zero-extended at the end of each spatial
// dimension by exactly the trailing padding native implies.
//

#include <system/common.h>

#if defined(HAVE_MIOPEN)

#include "miopenUtils.h"
#include <ops/declarable/helpers/convolutions.h>

namespace sd {
namespace ops {
namespace platforms {

namespace {

struct MIOpenConv2dArgs {
  LongType kH = 0, kW = 0, sH = 1, sW = 1, pH = 0, pW = 0, dH = 1, dW = 1;
  int paddingMode = 0;
  bool isNCHW = true;
  int wFormat = 0;
};

static bool readConv2dArgs(graph::Context& block, NDArray* weights, MIOpenConv2dArgs& args) {
  auto iArgs = block.getIArguments();
  if (iArgs->size() < 9 || weights->rankOf() != 4) return false;
  args.isNCHW = iArgs->size() > 9 ? iArgs->at(9) == 0 : true;
  args.wFormat = iArgs->size() > 10 ? static_cast<int>(iArgs->at(10)) : 0;
  if (args.wFormat < 0 || args.wFormat > 2) return false;
  args.kH = iArgs->at(0) > 0 ? iArgs->at(0) : ConvolutionUtils::sizeOfKh(weights->shapeInfo(), args.wFormat);
  args.kW = iArgs->at(1) > 0 ? iArgs->at(1) : ConvolutionUtils::sizeOfKw(weights->shapeInfo(), args.wFormat);
  args.sH = iArgs->at(2);
  args.sW = iArgs->at(3);
  args.pH = iArgs->at(4);
  args.pW = iArgs->at(5);
  args.dH = iArgs->at(6);
  args.dW = iArgs->at(7);
  args.paddingMode = static_cast<int>(iArgs->at(8));
  return true;
}

// weights axes in [oC, iC, kH, kW] order
static std::vector<LongType> conv2dWeightsOrder(int wFormat) {
  if (wFormat == 0) return {3, 2, 0, 1};
  if (wFormat == 1) return {0, 1, 2, 3};
  return {0, 3, 1, 2};
}

// outputOrGradO supplies the output extents (native backward reads them from
// gradO; the forward output was allocated with calcOutDimConv, checked
// separately). CAUSAL (paddingMode 2) pads only in front and is not expressible.
static bool conv2dGeometry(const MIOpenConv2dArgs& args, NDArray* input, NDArray* outputOrGradO,
                           MIOpenConvolutionGeometry& geometry) {
  if (args.paddingMode != 0 && args.paddingMode != 1) return false;
  if (input->rankOf() != 4 || outputOrGradO->rankOf() != 4) return false;
  const int first = args.isNCHW ? 2 : 1;
  const LongType in[2] = {input->sizeAt(first), input->sizeAt(first + 1)};
  const LongType out[2] = {outputOrGradO->sizeAt(first), outputOrGradO->sizeAt(first + 1)};
  const LongType k[2] = {args.kH, args.kW};
  const LongType s[2] = {args.sH, args.sW};
  const LongType d[2] = {args.dH, args.dW};
  LongType p[2] = {args.pH, args.pW};
  geometry = MIOpenConvolutionGeometry{};
  geometry.spatialDims = 2;
  for (int i = 0; i < 2; ++i) {
    if (k[i] < 1 || s[i] < 1 || d[i] < 1) return false;
    if (args.paddingMode == 1) {
      const LongType effectiveKernel = (k[i] - 1) * d[i] + 1;
      p[i] = std::max<LongType>(0, (out[i] - 1) * s[i] + effectiveKernel - in[i]) / 2;
    }
    const LongType extra = miopenConvTrailingInputPadding(in[i], out[i], k[i], s[i], p[i], d[i]);
    if (extra < 0) return false;
    geometry.stride[i] = s[i];
    geometry.pad[i] = p[i];
    geometry.dilation[i] = d[i];
    geometry.inputPadding[i] = extra;
  }
  geometry.groups = 1;
  return true;
}

static bool conv2dUsable(const char* name, graph::Context& block, NDArray* input, NDArray* weights, NDArray* bias,
                         NDArray* outputOrGradO, NDArray* gradI, NDArray* gradW, NDArray* gradB) {
  Requirements req(name);
  MIOpenConv2dArgs args;
  if (!req.expectTrue(makeInfoVariable(readConv2dArgs(block, weights, args), "IARGS_AND_WEIGHTS_FORMAT"),
                      "conv2d needs 9 IArgs, rank-4 weights and wFormat 0, 1 or 2"))
    return false;
  if (!req.expectIn(makeInfoVariable(args.paddingMode, "paddingMode"), {0, 1})) return false;

  const bool forward = gradI == nullptr && gradW == nullptr;
  MIOpenConvolutionGeometry geometry;
  const bool resolved = conv2dGeometry(args, input, outputOrGradO, geometry);

  LongType iC = 0, oC = 0;
  if (input->rankOf() == 4 && outputOrGradO->rankOf() == 4) {
    iC = input->sizeAt(args.isNCHW ? 1 : 3);
    oC = outputOrGradO->sizeAt(args.isNCHW ? 1 : 3);
  }
  const auto expectedWeights = ConvolutionUtils::expectWeightsShape(args.wFormat, args.kH, args.kW, iC, oC);
  if (!miopenConvolutionOperandsUsable(req, 4, args.isNCHW, input, weights, bias, outputOrGradO, gradI, gradW,
                                       gradB, expectedWeights, oC, resolved, geometry))
    return false;

  if (forward) {
    // the forward helper computes the output extents with calcOutDimConv
    const int first = args.isNCHW ? 2 : 1;
    const LongType oH = ConvolutionUtils::calcOutDimConv(input->sizeAt(first), args.kH, args.sH, args.pH, args.dH,
                                                         args.paddingMode);
    const LongType oW = ConvolutionUtils::calcOutDimConv(input->sizeAt(first + 1), args.kW, args.sW, args.pW,
                                                         args.dW, args.paddingMode);
    req.expectEq(makeInfoVariable(outputOrGradO->sizeAt(first), "output height"), makeInfoVariable(oH, "oH")) &&
        req.expectEq(makeInfoVariable(outputOrGradO->sizeAt(first + 1), "output width"), makeInfoVariable(oW, "oW"));
  }
  req.logTheSuccess();
  return req;
}

}  // namespace

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(conv2d, ENGINE_ZLUDA_AMD) {
  auto input = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto bias = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;
  auto output = OUTPUT_VARIABLE(0);

  MIOpenConv2dArgs args;
  MIOpenConvolutionGeometry geometry;
  if (!readConv2dArgs(block, weights, args) || !conv2dGeometry(args, input, output, geometry))
    THROW_EXCEPTION("MIOpen conv2d: geometry not expressible (PLATFORM_CHECK must admit the call first)");

  const auto weightsOrder = conv2dWeightsOrder(args.wFormat);
  miopenConvolutionForwardNd(block.launchContext(), input, weights, bias, output, args.isNCHW, weightsOrder,
                             miopenOrderedDims(weights, weightsOrder), geometry, "conv2d convolutionForwardNd");
  return Status::OK;
}

PLATFORM_CHECK(conv2d, ENGINE_ZLUDA_AMD) {
  auto input = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto bias = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;
  auto output = OUTPUT_VARIABLE(0);
  return conv2dUsable("MIOPEN CONV2D OP", block, input, weights, bias, output, nullptr, nullptr, nullptr);
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(conv2d_bp, ENGINE_ZLUDA_AMD) {
  auto input = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto gradO = block.width() > 3 ? INPUT_VARIABLE(3) : INPUT_VARIABLE(2);

  auto gradI = OUTPUT_VARIABLE(0);
  auto gradW = OUTPUT_VARIABLE(1);
  auto gradB = block.width() > 3 ? OUTPUT_VARIABLE(2) : nullptr;

  MIOpenConv2dArgs args;
  MIOpenConvolutionGeometry geometry;
  if (!readConv2dArgs(block, weights, args) || !conv2dGeometry(args, input, gradO, geometry))
    THROW_EXCEPTION("MIOpen conv2d_bp: geometry not expressible (PLATFORM_CHECK must admit the call first)");

  const auto weightsOrder = conv2dWeightsOrder(args.wFormat);
  miopenConvolutionBackwardNd(block.launchContext(), input, weights, gradO, gradI, gradW, gradB, args.isNCHW,
                              weightsOrder, miopenOrderedDims(weights, weightsOrder), geometry,
                              "conv2d_bp convolutionBackwardNd");
  return Status::OK;
}

PLATFORM_CHECK(conv2d_bp, ENGINE_ZLUDA_AMD) {
  auto input = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto bias = block.width() > 3 ? INPUT_VARIABLE(2) : nullptr;
  auto gradO = block.width() > 3 ? INPUT_VARIABLE(3) : INPUT_VARIABLE(2);
  auto gradI = OUTPUT_VARIABLE(0);
  auto gradW = OUTPUT_VARIABLE(1);
  auto gradB = block.width() > 3 ? OUTPUT_VARIABLE(2) : nullptr;
  return conv2dUsable("MIOPEN CONV2D_BP OP", block, input, weights, bias, gradO, gradI, gradW, gradB);
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // HAVE_MIOPEN
