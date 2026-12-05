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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 18.09.2018
//
#include <array/NDArrayFactory.h>
#include <execution/Threads.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/helpers/addBias.h>
#include <ops/declarable/helpers/col2im.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/declarable/helpers/convolution_compute_target.h>
#include <ops/declarable/helpers/im2col.h>
#include <system/Environment.h>
#if NOT_EXCLUDED(OP_depthwise_conv2d) || NOT_EXCLUDED(OP_sconv2d)
namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Y>
static void depthwiseConv2d_(sd::graph::Context& block, NDArray* input, NDArray* weights,
                             NDArray* bias, NDArray* output, const LongType kH, const LongType kW, const LongType sH,
                             const LongType sW, LongType pH, LongType pW, const LongType dH, const LongType dW, const int paddingMode,
                             const int isNCHW, const int wFormat) {
  // input     [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCHW)
  // weights   [kH, kW, iC, mC], [mC, iC, kH, kW], [mC, kH, kW, iC]
  // bias      [oC] = iC*mC
  // output    [bS, oH, oW, iC*mC] (NHWC) or [bS, iC*mC, oH, oW] (NCHW)

  // kH           filter(kernel) height
  // kW           filter(kernel) width
  // sH           strides height
  // sW           strides width
  // pH           paddings height
  // pW           paddings width
  // dH           dilations height
  // dW           dilations width
  // paddingMode  0-VALID, 1-SAME
  // isNCHW       0-NCHW,  1-NHWC

  LongType bS, iC, iH, iW, mC, oC, oH, oW;  // batch size, input channels, input height/width, channels multiplier(oC =
  // iC*mC), output channels, output height/width
  LongType indIOioC, indIiH, indWmC, indWiC, indWkH, indOoH;  // corresponding indexes
  ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, wFormat, *input, *output, bS, iC, iH, iW, oC, oH, oW, indIOioC,
                                             indIiH, indWiC, indWmC, indWkH, indOoH);
  mC = weights->sizeAt(indWmC);  // channels multiplier

  std::vector<std::vector<sd::LongType>> modifColumns = {
      {1, 0, 4, 5, 2, 3},
      {iC, bS * oH * oW, kH * kW}};  // [bS,iC,kH,kW,oH,oW] -> [iC,bS,oH,oW,kH,kW] -> [iC,bS*oH*oW,kH*kW]
  std::vector<std::vector<sd::LongType>> modifOutput, modifWeights;
  std::vector<sd::LongType> outReShape;

  if (!isNCHW) {
    outReShape = {bS, oH, oW, iC, mC};  // [bS,oH,oW,iC*mC] -> [bS,oH,oW,iC,mC]
    modifOutput = {{3, 0, 1, 2, 4},
                   {iC, bS * oH * oW, mC}};             // [bS,oH,oW,iC,mC] -> [iC,bS,oH,oW,mC] -> [iC,bS*oH*oW,mC]
    std::vector<sd::LongType> perm = {0, 3, 1, 2};  // [bS,iH,iW,iC]    -> [bS,iC,iH,iW]
    input = input->permute(perm, false, false);  // [bS,iH,iW,iC]    -> [bS,iC,iH,iW]
  } else {
    outReShape = {bS, iC, mC, oH, oW};  // [bS,iC*mC,oH,oW] -> [bS,iC,mC,oH,oW]
    modifOutput = {{1, 0, 3, 4, 2},
                   {iC, bS * oH * oW, mC}};  // [bS,iC,mC,oH,oW] -> [iC,bS,oH,oW,mC] -> [iC,bS*oH*oW,mC]
  }

  if (0 == wFormat)
    modifWeights = {{2, 0, 1, 3}, {iC, kH * kW, mC}};
  else if (1 == wFormat)
    modifWeights = {{1, 2, 3, 0}, {iC, kH * kW, mC}};
  else
    modifWeights = {{3, 1, 2, 0}, {iC, kH * kW, mC}};

  // For SAME/CAUSAL padding modes, compute padding values using the TF formula.
  // NOTE: Do NOT use calcPadding2D's SAME branch here -- its symmetry adjustment
  // can produce negative padding values for stride>1 cases. Compute directly,
  // mirroring convolutions_conv2d.cpp/convolutions_conv2dBP.cpp.
  if (paddingMode == 1 || paddingMode == 2) {
    const LongType eKH = (kH - 1) * dH + 1;
    const LongType eKW = (kW - 1) * dW + 1;
    LongType totalPadH = std::max((LongType)0, (oH - 1) * sH + eKH - iH);
    LongType totalPadW = std::max((LongType)0, (oW - 1) * sW + eKW - iW);
    if (paddingMode == 1) {
      // SAME: centered padding, extra goes to bottom/right (TF convention)
      pH = totalPadH / 2;
      pW = totalPadW / 2;
    } else {
      // CAUSAL: explicit left-only padding = (kernel-1) * dilation
      pH = (kH - 1) * dH;
      pW = (kW - 1) * dW;
    }
  }

  std::vector<sd::LongType> colShape = {bS, iC, kH, kW, oH, oW};
  // Output channel c * mC + m is filter m of input channel c: the output's channels split in logical
  // (C) order whatever its memory order (splitting one axis always gives a view)
  NDArray columns('c', colShape, input->dataType(), input->getContext());
  // The GEMM writes the compute target (convolution_compute_target.h): the output's type joined with the data, the
  // weights and the bias, so a bias wider than the output is added at its own precision and the sum is rounded into
  // the output once. It has the output's shape and order, so the channel split below is a view of it as of output.
  helpers::ConvolutionComputeTarget target(
      output, helpers::convolutionComputeType(output->dataType(), {input, weights, bias}));
  NDArray *outputReshaped = target.get()->reshape('c', outReShape, false);
  NDArray *zero = NDArrayFactory::create(0.f, input->getContext());

  // CAUSAL (paddingMode==2) and SAME (paddingMode==1) both hand pH/pW straight to im2col, exactly
  // like VALID (paddingMode==0) does -- im2col's own index arithmetic (helpers/cpu/im2col.cpp)
  // applies the left-only/centered padding by bounds-checking each window read and writing *zero
  // for any out-of-range coordinate, with no floating-point operation of its own. There is no
  // materialized padded copy here: do not reintroduce one as a way to influence downstream
  // allocation/alignment -- that masks a real MmulHelper/tensorDot determinism bug (or a genuine
  // im2col content bug) instead of fixing it. See the DEPTHWISE_CONV2D_COLUMNS dump below (enabled
  // via Nd4j.getEnvironment().setDebug(true)) for bit-level comparison against the pad-then-VALID
  // reference when chasing non-bit-exact CAUSAL results.
  helpers::im2col(*output->getContext(), *input, columns, kH, kW, sH, sW, pH, pW, dH, dW,
                  *zero);  // [bS, iC, iH, iW] is convoluted to [bS, iC, kH, kW, oH, oW]

  if (sd::Environment::getInstance().isDebug()) {
    columns.printIndexedBuffer(("DEPTHWISE_CONV2D_COLUMNS paddingMode=" + std::to_string(paddingMode) +
                                 " pH=" + std::to_string(pH) + " pW=" + std::to_string(pW)).c_str());
  }

  MmulHelper::tensorDot(&columns, weights, outputReshaped, modifColumns, modifWeights,
                        modifOutput);  // [iC, bS*oH*oW, kW*kH] x [iC, kH*kW, mC] = [iC, bS*oH*oW, mC]
   delete zero;

  helpers::addConvolutionBias(block, *target.get(), bias, isNCHW);
  target.roundIntoOutput();

  delete outputReshaped;
  if (!isNCHW) delete input;
}

void ConvolutionUtils::depthwiseConv2d(sd::graph::Context& block, NDArray* input, NDArray* weights,
                                       NDArray* bias, NDArray* output, const LongType kH, const LongType kW, const LongType sH,
                                       const LongType sW, LongType pH, LongType pW, const LongType dH, const LongType dW, const int paddingMode,
                                       const int isNCHW, const int wFormat) {
  // depthwiseConv2d_ never touches X/Y either: columns/output flow through MmulHelper::tensorDot,
  // which already promotes mixed int/float operands (ops::helpers::mixedGemmComputeType -- BOOL
  // included, cast() covers BOOL->FLOAT32). The op's own descriptor admits ANY input 0 and its
  // DECLARE_SHAPE_FN allocates output in the weights' floating type, so only the dispatch here
  // needs widening: every common type (BOOL added to the numeric types), matching conv2d above.
  BUILD_SINGLE_SELECTOR_TWICE(
      input->dataType(), depthwiseConv2d_,
      (block, input, weights, bias, output, kH, kW, sH, sW, pH, pW, dH, dW, paddingMode, isNCHW, wFormat),
      SD_COMMON_TYPES);
}

}  // namespace ops
}  // namespace sd
#endif