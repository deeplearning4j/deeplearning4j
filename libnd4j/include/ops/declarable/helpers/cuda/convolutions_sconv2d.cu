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
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <ops/declarable/helpers/convolutions.h>
#include <ops/declarable/helpers/matmul.h>
#include <ops/declarable/helpers/convolution_compute_target.h>


namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Y>
static void sconv2d_(graph::Context& block, NDArray* input, NDArray* weightsDepth,
                     NDArray* weightsPoint, NDArray* bias, NDArray* output, const LongType kH, const LongType kW,
                     const LongType sH, const LongType sW, LongType pH, LongType pW, const LongType dH, const LongType dW, const int paddingMode,
                     const int isNCHW, const int wFormat) {
  // input         [bS, iH, iW, iC]  (NHWC) or [bS, iC, iH, iW]  (NCHW)
  // weightsDepth  [kH, kW, iC, mC], [mC, iC, kH, kW], [mC, kH, kW, iC]
  // weightsPoint  [1, 1, iC*mC, oC], [oC, iC*mC, 1, 1], [oC, 1, 1, iC*mC]
  // bias          [oC], oC = iC*mC if weightsPoint=nullptr
  // output is     [bS, oH, oW, oC]  (NHWC) or [bS, oC, oH, oW]  (NCHW)

  //  kH         filter(kernel) height
  //  kW         filter(kernel) width
  //  sH         strides height
  //  sW         strides width
  //  pH         paddings height
  //  pW         paddings width
  //  dH         dilations height
  //  dW         dilations width
  //  paddingMode 0-VALID, 1-SAME
  //  isNCHW     1-NCHW,  0-NHWC

  LongType bS, iC, iH, iW, mC, oC, oH,
      oW;  // batch size, input channels, input height/width, channels multiplier, output channels, output height/width
  LongType indIOioC, indIiH, indWmC, indWiC, indWkH, indOoH;  // corresponding indexes
  ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, wFormat, *input, *output, bS, iC, iH, iW, oC, oH, oW, indIOioC,
                                             indIiH, indWiC, indWmC, indWkH, indOoH);
  mC = weightsDepth->sizeAt(indWmC);  // channels multiplier

  NDArray* outputDepth = output;
  if (weightsPoint) {  // if pointwise convolution is expected
    std::vector<sd::LongType> shape1 = {bS, oH, oW, iC * mC};
    std::vector<sd::LongType> shape2 = {bS, iC * mC, oH, oW};
    // The depthwise stage's MmulHelper::tensorDot contracts input against weightsDepth and assigns the
    // product into this caller-supplied intermediate (tensorDot never re-allocates its destination), so
    // this array's own dtype is what the product is finally stored as. Allocating it in
    // input->dataType() truncated the depthwise product back to an integer before the pointwise stage
    // ever saw it; hardcoding weightsDepth->dataType() instead would narrow a FLOAT input paired with
    // HALF/BFLOAT16 depthwise weights. Use helpers::matmulOutputType(input, weightsDepth)
    // (helpers/matmul.h) -- the same authority MmulHelper uses for its own output allocation -- joined, when that
    // product is floating, with the pointwise weights and the bias (convolution_compute_target.h): the pointwise stage
    // then computes at their precision and rounds into the output once, instead of reading a depthwise product already
    // rounded to a narrower output type. An integer product stays exact in its own type.
    outputDepth = new NDArray(
        output->ordering(), !isNCHW ? shape1 : shape2,
        helpers::convolutionComputeType(helpers::matmulOutputType(input->dataType(), weightsDepth->dataType()),
                                        {weightsPoint, bias}),
        input->getContext());
  }
  // ----- perform depthwise convolution (if weightsPoint is absent then oC = iC*mC) ----- //
  ConvolutionUtils::depthwiseConv2d(block, input, weightsDepth, weightsPoint ? nullptr : bias, outputDepth, kH, kW, sH,
                                    sW, pH, pW, dH, dW, paddingMode, isNCHW, wFormat);

  // ----- perform pointwise convolution (oH = iH, oW = iW) ----- //
  if (weightsPoint) {
    ConvolutionUtils::conv2d(block, outputDepth, weightsPoint, bias, output, 1, 1, 1, 1, 0, 0, 1, 1, paddingMode,
                             isNCHW, wFormat);  // in this case oH=iH, oW=iW
    delete outputDepth;
  }
}

//////////////////////////////////////////////////////////////////////////
void ConvolutionUtils::sconv2d(graph::Context& block, NDArray* input, NDArray* weightsDepth,
                               NDArray* weightsPoint, NDArray* bias, NDArray* output, const LongType kH,
                               const LongType kW, const LongType sH, const LongType sW, LongType pH, LongType pW, const LongType dH, const LongType dW,
                               const int paddingMode, const int isNCHW, const int wFormat) {
  // sconv2d_ never touches X/Y: both stages run through ConvolutionUtils::depthwiseConv2d/conv2d, which
  // already admit an integer input via mixedGemmComputeType. The op's own descriptor admits ANY input 0
  // (sconv2d.cpp), so widen the dispatch to every common type (BOOL added), matching those two stages.
  BUILD_SINGLE_SELECTOR_TWICE(input->dataType(), sconv2d_,
                              (block, input, weightsDepth, weightsPoint, bias, output, kH, kW, sH, sW, pH, pW, dH, dW,
                                  paddingMode, isNCHW, wFormat),
                              SD_COMMON_TYPES);
}

}  // namespace ops
}  // namespace sd
