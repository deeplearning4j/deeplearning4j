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

#include <graph/kernelspec/QuantizedConvolutionContract.h>
#include <array/DataTypeUtils.h>

#include <limits>
#include <string>

namespace sd {
namespace kernelspec {

bool isQuantizedConvolutionPair(DataType input, DataType weights) {
  return (input == DataType::UINT8 || input == DataType::INT8) && weights == DataType::INT8;
}

int32_t quantizedMaxAbsProduct(DataType input) {
  if (input == DataType::UINT8) return 255 * 128;
  if (input == DataType::INT8) return 128 * 128;
  return 0;
}

LongType quantizedConvolutionTermBound(DataType input) {
  const int32_t perTerm = quantizedMaxAbsProduct(input);
  return perTerm == 0 ? 0 : static_cast<LongType>(std::numeric_limits<int32_t>::max()) / perTerm;
}

namespace {

}  // namespace

bool isQuantizableForwardExpansion(ConvolutionExpansion e) {
  return e == ConvolutionExpansion::CONV_IM2COL_GEMM || e == ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM ||
         e == ConvolutionExpansion::SEPARABLE_IM2COL_GEMM || e == ConvolutionExpansion::DECONV_GEMM_COL2IM;
}

QuantizedConvolutionAccumulation describeQuantizedConvolution(const char* op, ConvolutionExpansion expansion,
                                                              LongType inputChannels, LongType groups,
                                                              LongType kernelElements, DataType input,
                                                              DataType weights, DataType bias, DataType pointwise,
                                                              DataType output) {
  QuantizedConvolutionAccumulation q;
  if (!isQuantizedConvolutionPair(input, weights)) return q;
  q.quantized = true;
  q.accumulatorType = DataType::INT32;
  q.outputType = DataType::FLOAT32;
  q.maxAbsProduct = quantizedMaxAbsProduct(input);
  q.termBound = quantizedConvolutionTermBound(input);
  q.zeroPointShift = input == DataType::UINT8 ? kQuantizedU8ZeroPoint : 0;

  const std::string name = op != nullptr ? op : "convolution";
  const std::string pair = std::string("(") + DataTypeUtils::asString(input) + " x INT8)";
  if (!isQuantizableForwardExpansion(expansion)) {
    q.reason = name + ": a quantized " + pair +
               " call is defined only for the forward conv2d, depthwise_conv2d, sconv2d and deconv2d expansions";
    return q;
  }
  // Depthwise/separable: one input channel per output (groups == iC). Deconv contracts every input channel
  // (groups == 1). Plain conv: any groups that divide iC (native conv2d passes 1).
  const LongType expectedGroups = isDepthwiseLike(expansion)                               ? inputChannels
                                  : expansion == ConvolutionExpansion::DECONV_GEMM_COL2IM ? 1
                                                                                          : groups;
  if (inputChannels <= 0 || kernelElements <= 0 || groups <= 0 || inputChannels % groups != 0 ||
      groups != expectedGroups) {
    q.reason = name + ": a quantized " + pair + " call needs positive channels (" + std::to_string(inputChannels) +
               "), kernel elements (" + std::to_string(kernelElements) + ") and channel groups (" +
               std::to_string(groups) + ") that divide the channels as the expansion requires";
    return q;
  }
  if (expansion == ConvolutionExpansion::SEPARABLE_IM2COL_GEMM && pointwise != DataType::UNKNOWN &&
      pointwise != DataType::FLOAT32) {
    q.reason = name + ": a quantized " + pair +
               " depthwise stage writes FLOAT32, so the pointwise stage is a FLOAT32 1x1 convolution and its "
               "pointwise weights must be FLOAT32, got " +
               DataTypeUtils::asString(pointwise);
    return q;
  }
  if (output != DataType::UNKNOWN && output != DataType::FLOAT32) {
    q.reason = name + ": a quantized " + pair +
               " call writes a FLOAT32 output (int32 accumulation dequantized to f32), got " +
               DataTypeUtils::asString(output);
    return q;
  }
  if (bias != DataType::UNKNOWN && bias != DataType::FLOAT32) {
    q.reason = name + ": a quantized call adds a FLOAT32 bias, got " + DataTypeUtils::asString(bias);
    return q;
  }
  q.terms = (inputChannels / groups) * kernelElements;
  if (q.terms > q.termBound) {
    q.reason = name + ": int32 accumulation over " + std::to_string(q.terms) + " terms of |x*w| <= " +
               std::to_string(q.maxAbsProduct) + " " + pair + " can exceed INT32_MAX; at most " +
               std::to_string(q.termBound) + " terms per output are exact";
  }
  return q;
}

QuantizedConvolutionAccumulation describeQuantizedConvolution(const ConvolutionContract& contract, const char* op,
                                                              const std::vector<LongType>& inputShape, DataType bias,
                                                              DataType pointwise) {
  if (isQuantizedConvolutionPair(contract.inputType, contract.weightType) &&
      contract.rank != ConvSpatialRank::RANK_2D) {
    QuantizedConvolutionAccumulation q;
    q.quantized = true;
    q.reason = std::string(op != nullptr ? op : "convolution") +
               ": a quantized (UINT8|INT8 x INT8) convolution is defined for 2D rows only";
    return q;
  }
  LongType inputChannels = 0;
  if (inputShape.size() == 4) inputChannels = inputShape[contract.isNCHW ? 1 : 3];
  const LongType groups = isDepthwiseLike(contract.expansion) ? inputChannels : 1;
  const LongType kernelElements = contract.kernel[0] * contract.kernel[1];
  return describeQuantizedConvolution(op, contract.expansion, inputChannels, groups, kernelElements,
                                      contract.inputType, contract.weightType, bias, pointwise, contract.outputType);
}

}  // namespace kernelspec
}  // namespace sd
