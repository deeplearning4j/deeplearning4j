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
// MIOpen conv3dnew / conv3dnew_bp for ZLUDA AMD.
//
// Native semantics (generic/nn/convo/conv3d.cpp, vol2col/col2vol):
//  - IArgs: kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW, paddingMode,
//    [isNDHWC], [wFormat]; kD/kH/kW <= 0 take weights->sizeAt(0..2);
//  - weights [kD, kH, kW, iC, oC] (wFormat 0), [oC, iC, kD, kH, kW] (1),
//    [oC, kD, kH, kW, iC] (2);
//  - padding = calcPadding3D(..., paddingMode) with the output (forward) or
//    gradO (backward) extents: VALID (mode 0) passes the caller's explicit
//    pD/pH/pW through unchanged, SAME (mode 1) uses the leading padding
//    calcPadding3D derives;
//  - out[o] = sum in[o * s - p + k * d] with out-of-range input reading zero.
// MIOpen receives NCDHW packed operands, weights as [oC, iC, kD, kH, kW],
// symmetric leading padding and an input zero-extended at the end of each
// spatial dimension by the trailing amount native implies.
//

#include <system/common.h>

#if defined(HAVE_MIOPEN)

#include "miopenUtils.h"
#include <ops/declarable/helpers/convolutions.h>

namespace sd {
namespace ops {
namespace platforms {

namespace {

struct MIOpenConv3dArgs {
  LongType k[3] = {0, 0, 0}, s[3] = {1, 1, 1}, p[3] = {0, 0, 0}, d[3] = {1, 1, 1};
  int paddingMode = 0;
  bool isNCDHW = true;
  int wFormat = 0;
};

static bool readConv3dArgs(graph::Context& block, NDArray* weights, MIOpenConv3dArgs& args) {
  auto iArgs = block.getIArguments();
  if (iArgs->size() < 13 || weights->rankOf() != 5) return false;
  for (int i = 0; i < 3; ++i) {
    args.k[i] = iArgs->at(i) > 0 ? iArgs->at(i) : weights->sizeAt(i);
    args.s[i] = iArgs->at(3 + i);
    args.p[i] = iArgs->at(6 + i);
    args.d[i] = iArgs->at(9 + i);
  }
  args.paddingMode = static_cast<int>(iArgs->at(12));
  args.isNCDHW = iArgs->size() > 13 ? !iArgs->at(13) : true;
  args.wFormat = iArgs->size() > 14 ? static_cast<int>(iArgs->at(14)) : 0;
  return args.wFormat >= 0 && args.wFormat <= 2;
}

// weights axes in [oC, iC, kD, kH, kW] order
static std::vector<LongType> conv3dWeightsOrder(int wFormat) {
  if (wFormat == 0) return {4, 3, 0, 1, 2};
  if (wFormat == 1) return {0, 1, 2, 3, 4};
  return {0, 4, 1, 2, 3};
}

static bool conv3dGeometry(const MIOpenConv3dArgs& args, NDArray* input, NDArray* outputOrGradO,
                           MIOpenConvolutionGeometry& geometry) {
  if (args.paddingMode != 0 && args.paddingMode != 1) return false;
  if (input->rankOf() != 5 || outputOrGradO->rankOf() != 5) return false;
  const int first = args.isNCDHW ? 2 : 1;
  LongType in[3], out[3];
  for (int i = 0; i < 3; ++i) {
    in[i] = input->sizeAt(first + i);
    out[i] = outputOrGradO->sizeAt(first + i);
  }
  LongType p[3] = {args.p[0], args.p[1], args.p[2]};
  ConvolutionUtils::calcPadding3D(p[0], p[1], p[2], out[0], out[1], out[2], in[0], in[1], in[2], args.k[0],
                                  args.k[1], args.k[2], args.s[0], args.s[1], args.s[2], args.d[0], args.d[1],
                                  args.d[2], args.paddingMode);
  geometry = MIOpenConvolutionGeometry{};
  geometry.spatialDims = 3;
  for (int i = 0; i < 3; ++i) {
    const LongType extra = miopenConvTrailingInputPadding(in[i], out[i], args.k[i], args.s[i], p[i], args.d[i]);
    if (extra < 0) return false;
    geometry.stride[i] = args.s[i];
    geometry.pad[i] = p[i];
    geometry.dilation[i] = args.d[i];
    geometry.inputPadding[i] = extra;
  }
  geometry.groups = 1;
  return true;
}

static bool conv3dUsable(const char* name, graph::Context& block, NDArray* input, NDArray* weights, NDArray* bias,
                         NDArray* outputOrGradO, NDArray* gradI, NDArray* gradW, NDArray* gradB) {
  Requirements req(name);
  MIOpenConv3dArgs args;
  if (!req.expectTrue(makeInfoVariable(readConv3dArgs(block, weights, args), "IARGS_AND_WEIGHTS_FORMAT"),
                      "conv3dnew needs 13 IArgs, rank-5 weights and wFormat 0, 1 or 2"))
    return false;
  if (!req.expectIn(makeInfoVariable(args.paddingMode, "paddingMode"), {0, 1})) return false;

  MIOpenConvolutionGeometry geometry;
  const bool resolved = conv3dGeometry(args, input, outputOrGradO, geometry);
  LongType iC = 0, oC = 0;
  if (input->rankOf() == 5 && outputOrGradO->rankOf() == 5) {
    iC = input->sizeAt(args.isNCDHW ? 1 : 4);
    oC = outputOrGradO->sizeAt(args.isNCDHW ? 1 : 4);
  }
  const auto expectedWeights =
      ConvolutionUtils::expectWeightsShape(args.wFormat, args.k[0], args.k[1], args.k[2], iC, oC);
  if (!miopenConvolutionOperandsUsable(req, 5, args.isNCDHW, input, weights, bias, outputOrGradO, gradI, gradW,
                                       gradB, expectedWeights, oC, resolved, geometry))
    return false;

  if (gradI != nullptr) {
    // the backward op requires gradO to have the extents calcOutSizePool3D derives
    LongType oD = 0, oH = 0, oW = 0;
    const int first = args.isNCDHW ? 2 : 1;
    ConvolutionUtils::calcOutSizePool3D(oD, oH, oW, args.k[0], args.k[1], args.k[2], args.s[0], args.s[1],
                                        args.s[2], args.p[0], args.p[1], args.p[2], args.d[0], args.d[1], args.d[2],
                                        input->sizeAt(first), input->sizeAt(first + 1), input->sizeAt(first + 2),
                                        args.paddingMode);
    req.expectEq(makeInfoVariable(outputOrGradO->sizeAt(first), "gradO depth"), makeInfoVariable(oD, "oD")) &&
        req.expectEq(makeInfoVariable(outputOrGradO->sizeAt(first + 1), "gradO height"), makeInfoVariable(oH, "oH")) &&
        req.expectEq(makeInfoVariable(outputOrGradO->sizeAt(first + 2), "gradO width"), makeInfoVariable(oW, "oW"));
  }
  req.logTheSuccess();
  return req;
}

}  // namespace

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(conv3dnew, ENGINE_ZLUDA_AMD) {
  auto input = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto bias = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;
  auto output = OUTPUT_VARIABLE(0);

  MIOpenConv3dArgs args;
  MIOpenConvolutionGeometry geometry;
  if (!readConv3dArgs(block, weights, args) || !conv3dGeometry(args, input, output, geometry))
    THROW_EXCEPTION("MIOpen conv3dnew: geometry not expressible (PLATFORM_CHECK must admit the call first)");

  const auto weightsOrder = conv3dWeightsOrder(args.wFormat);
  miopenConvolutionForwardNd(block.launchContext(), input, weights, bias, output, args.isNCDHW, weightsOrder,
                             miopenOrderedDims(weights, weightsOrder), geometry, "conv3dnew convolutionForwardNd");
  return Status::OK;
}

PLATFORM_CHECK(conv3dnew, ENGINE_ZLUDA_AMD) {
  auto input = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto bias = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;
  auto output = OUTPUT_VARIABLE(0);
  return conv3dUsable("MIOPEN CONV3DNEW OP", block, input, weights, bias, output, nullptr, nullptr, nullptr);
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(conv3dnew_bp, ENGINE_ZLUDA_AMD) {
  auto input = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto gradO = block.width() > 3 ? INPUT_VARIABLE(3) : INPUT_VARIABLE(2);

  auto gradI = OUTPUT_VARIABLE(0);
  auto gradW = OUTPUT_VARIABLE(1);
  auto gradB = block.width() > 3 ? OUTPUT_VARIABLE(2) : nullptr;

  MIOpenConv3dArgs args;
  MIOpenConvolutionGeometry geometry;
  if (!readConv3dArgs(block, weights, args) || !conv3dGeometry(args, input, gradO, geometry))
    THROW_EXCEPTION("MIOpen conv3dnew_bp: geometry not expressible (PLATFORM_CHECK must admit the call first)");

  const auto weightsOrder = conv3dWeightsOrder(args.wFormat);
  miopenConvolutionBackwardNd(block.launchContext(), input, weights, gradO, gradI, gradW, gradB, args.isNCDHW,
                              weightsOrder, miopenOrderedDims(weights, weightsOrder), geometry,
                              "conv3dnew_bp convolutionBackwardNd");
  return Status::OK;
}

PLATFORM_CHECK(conv3dnew_bp, ENGINE_ZLUDA_AMD) {
  auto input = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto bias = block.width() > 3 ? INPUT_VARIABLE(2) : nullptr;
  auto gradO = block.width() > 3 ? INPUT_VARIABLE(3) : INPUT_VARIABLE(2);
  auto gradI = OUTPUT_VARIABLE(0);
  auto gradW = OUTPUT_VARIABLE(1);
  auto gradB = block.width() > 3 ? OUTPUT_VARIABLE(2) : nullptr;
  return conv3dUsable("MIOPEN CONV3DNEW_BP OP", block, input, weights, bias, gradO, gradI, gradW, gradB);
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // HAVE_MIOPEN
