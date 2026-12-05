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
// Backend-neutral half of the quantized convolution contract (convolutions_quantized.h): geometry/padding
// resolution, shared by the CPU and CUDA kernels. Dtype admission, the term count and the int32 accumulation bound
// are the central contract's (graph/kernelspec/QuantizedConvolutionContract.h); this file only throws its reason.
//
#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_conv2d) || NOT_EXCLUDED(OP_depthwise_conv2d) || NOT_EXCLUDED(OP_deconv2d) || \
    NOT_EXCLUDED(OP_sconv2d)

#include <graph/kernelspec/QuantizedConvolutionContract.h>
#include <ops/declarable/helpers/convolutions_quantized.h>

#include <algorithm>
#include <string>

namespace sd {
namespace ops {
namespace helpers {

bool isQuantizedConvolutionInput(DataType input, DataType weights) {
  return kernelspec::isQuantizedConvolutionPair(input, weights);
}

namespace {

DataType dataTypeOrUnknown(NDArray* array) { return array != nullptr ? array->dataType() : DataType::UNKNOWN; }

// Throws the central contract's decline, if any. Every term count and bound comes from describeQuantizedConvolution.
void requireQuantizedContract(const char* op, kernelspec::ConvolutionExpansion expansion, LongType inputChannels,
                              LongType groups, LongType kernelElements, NDArray* input, NDArray* weights,
                              NDArray* bias, NDArray* pointwise, NDArray* output) {
  const kernelspec::QuantizedConvolutionAccumulation q = kernelspec::describeQuantizedConvolution(
      op, expansion, inputChannels, groups, kernelElements, input->dataType(), weights->dataType(),
      dataTypeOrUnknown(bias), dataTypeOrUnknown(pointwise), output->dataType());
  if (!q.quantized) {
    const std::string message = std::string(op) + ": the quantized path needs UINT8|INT8 data x INT8 weights";
    THROW_EXCEPTION(message.c_str());
  }
  if (!q.supported()) THROW_EXCEPTION(q.reason.c_str());
}

}  // namespace

#if NOT_EXCLUDED(OP_conv2d) || NOT_EXCLUDED(OP_depthwise_conv2d) || NOT_EXCLUDED(OP_sconv2d)
QuantizedConvGeometry groupedConv2dQuantizedGeometry(const char* op, QuantizedConvKind kind, NDArray* input,
                                                     NDArray* weights, NDArray* bias, NDArray* pointwise,
                                                     NDArray* output, LongType kH, LongType kW, LongType sH,
                                                     LongType sW, LongType pH, LongType pW, LongType dH, LongType dW,
                                                     int paddingMode, int isNCHW, int wFormat) {
  QuantizedConvGeometry g;
  g.kH = kH;
  g.kW = kW;
  g.sH = sH;
  g.sW = sW;
  g.dH = dH;
  g.dW = dW;
  g.inputNCHW = isNCHW;
  g.outputNCHW = isNCHW;
  g.wFormat = wFormat;
  g.iC = input->sizeAt(isNCHW ? 1 : 3);
  g.iH = input->sizeAt(isNCHW ? 2 : 1);
  g.iW = input->sizeAt(isNCHW ? 3 : 2);
  // Both layouts keep the out-channel slot at 3 (format 0) or 0 (formats 1, 2) and the in-channel slot at 2, 1, 3.
  const LongType weightsIn = weights->sizeAt(wFormat == 0 ? 2 : (wFormat == 1 ? 1 : 3));
  const LongType weightsOut = weights->sizeAt(wFormat == 0 ? 3 : 0);
  g.depthwiseWeights = kind != QuantizedConvKind::CONV2D;
  g.groups = g.depthwiseWeights ? g.iC : 1;
  g.oC = g.depthwiseWeights ? g.iC * weightsOut : weightsOut;
  // The depthwise layout's in-channel slot spans every input channel; conv2d's spans one group's (all of them at
  // groups == 1).
  if (weightsIn * (g.depthwiseWeights ? 1 : g.groups) != g.iC) {
    const std::string message = std::string(op) + ": quantized weights carry " + std::to_string(weightsIn) +
                                " input channels for an input with " + std::to_string(g.iC);
    THROW_EXCEPTION(message.c_str());
  }
  const LongType outputChannels = output->sizeAt(isNCHW ? 1 : 3);
  // With pointwise weights wired, `output` is the pointwise stage's and the depthwise stage writes an intermediate
  // the caller shapes from this geometry; otherwise the kernel writes `output`, so its channels must be oC.
  if (pointwise == nullptr && outputChannels != g.oC) {
    const std::string message = std::string(op) + ": a quantized call writes " + std::to_string(g.oC) +
                                " output channels, the output has " + std::to_string(outputChannels);
    THROW_EXCEPTION(message.c_str());
  }
  const LongType oH = output->sizeAt(isNCHW ? 2 : 1);
  const LongType oW = output->sizeAt(isNCHW ? 3 : 2);
  // SAME (1) / CAUSAL (2): the same TF-formula padding the floating conv2d_ / depthwiseConv2d_ resolve
  // (helpers/{cpu,cuda}/convolutions_conv2d.*, convolutions_depthwiseConv2d.*), so both dtype families see one
  // geometry.
  if (paddingMode == 1 || paddingMode == 2) {
    const LongType eKH = (kH - 1) * dH + 1;
    const LongType eKW = (kW - 1) * dW + 1;
    const LongType totalPadH = std::max(static_cast<LongType>(0), (oH - 1) * sH + eKH - g.iH);
    const LongType totalPadW = std::max(static_cast<LongType>(0), (oW - 1) * sW + eKW - g.iW);
    if (paddingMode == 1) {
      pH = totalPadH / 2;
      pW = totalPadW / 2;
    } else {
      pH = (kH - 1) * dH;
      pW = (kW - 1) * dW;
    }
  }
  g.pH = pH;
  g.pW = pW;
  const kernelspec::ConvolutionExpansion expansion =
      kind == QuantizedConvKind::CONV2D      ? kernelspec::ConvolutionExpansion::CONV_IM2COL_GEMM
      : kind == QuantizedConvKind::DEPTHWISE ? kernelspec::ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM
                                             : kernelspec::ConvolutionExpansion::SEPARABLE_IM2COL_GEMM;
  requireQuantizedContract(op, expansion, g.iC, g.groups, kH * kW, input, weights, bias, pointwise, output);
  return g;
}
#endif

#if NOT_EXCLUDED(OP_deconv2d)
QuantizedConvGeometry deconv2dQuantizedGeometry(NDArray* input, NDArray* weights, NDArray* bias, NDArray* output,
                                                LongType kH, LongType kW, LongType sH, LongType sW, LongType pH,
                                                LongType pW, LongType dH, LongType dW, int isNCHW, int wFormat) {
  QuantizedConvGeometry g;
  g.kH = kH;
  g.kW = kW;
  g.sH = sH;
  g.sW = sW;
  g.pH = pH;
  g.pW = pW;
  g.dH = dH;
  g.dW = dW;
  g.inputNCHW = isNCHW;
  g.outputNCHW = 1;
  g.wFormat = wFormat;
  g.iC = input->sizeAt(isNCHW ? 1 : 3);
  g.iH = input->sizeAt(isNCHW ? 2 : 1);
  g.iW = input->sizeAt(isNCHW ? 3 : 2);
  requireQuantizedContract("deconv2d", kernelspec::ConvolutionExpansion::DECONV_GEMM_COL2IM, g.iC, 1, kH * kW, input,
                           weights, bias, nullptr, output);
  return g;
}
#endif

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
