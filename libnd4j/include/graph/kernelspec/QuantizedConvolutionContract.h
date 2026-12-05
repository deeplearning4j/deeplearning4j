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

#ifndef LIBND4J_KERNELSPEC_QUANTIZEDCONVOLUTIONCONTRACT_H
#define LIBND4J_KERNELSPEC_QUANTIZEDCONVOLUTIONCONTRACT_H

#include <graph/kernelspec/ConvolutionContract.h>
#include <system/common.h>

#include <cstdint>
#include <string>

// The integer-accumulation convolution contract: UINT8 or INT8 data x INT8
// weights, int32 accumulation, FLOAT32 output. One decode shared by native
// (helpers/impl/convolutions_quantized.cpp), the catalog admission
// (describeConvolutionContract, which states a decline through its own
// `reason`) and every compiled lane (Vulkan, Triton), so the term count and the
// overflow bound a lane lowers with are the very numbers native validated.
//
// Dtype layers:
//   storage     x: UINT8 | INT8, w: INT8, bias (optional): FLOAT32, z: FLOAT32
//   compute     every product x*w is exact in int32: |x*w| <= 255*128 (UINT8 x INT8) or 128*128 (INT8 x INT8)
//   accumulator int32, one per output element; the sum is converted to FLOAT32 ONCE (round to nearest), then the
//               FLOAT32 bias is added (oneDNN's s32 -> f32 dequantization with unit scales)
//   bound       terms * max|x*w| <= INT32_MAX, checked before any kernel runs: no silent wrap or saturation
//
// Terms per output element, for the forward 2D expansions only:
//   CONV_IM2COL_GEMM        (iC / groups) * kH * kW   (native conv2d has groups == 1)
//   DEPTHWISE_IM2COL_GEMM   kH * kW                   (groups == iC: one input channel per output)
//   SEPARABLE_IM2COL_GEMM   kH * kW                   (the depthwise stage; a wired pointwise stage is a FLOAT32
//                                                      1x1 convolution of that stage's FLOAT32 result)
//   DECONV_GEMM_COL2IM      iC * kH * kW              (an upper bound: stride/padding can only drop taps)
// Term bound = floor(INT32_MAX / max|x*w|): 65793 for UINT8 data (65793 * 32640 = 2147483520), 131071 for INT8
// data (131071 * 16384 = 2147467264). If terms <= bound then |sum| <= terms * max|x*w| <= INT32_MAX, and every
// partial sum obeys the same inequality, so no accumulation order can wrap.
//
// UINT8 zero-point identity (for integer-dot lanes whose dot instruction takes signed 8-bit operands on both
// sides, e.g. Triton tl.dot int8 or a Vulkan signed int8 dot product):
//     x_u8 * w = (x_u8 - 128) * w + 128 * w
// so  sum(x_u8 * w) = dot(x_u8 - 128, w) + 128 * sum(w)
// where x_u8 - 128 lies in [-128, 127] and is exactly representable as INT8, computed in int32 over the SAME taps,
// plus quantizedZeroPointCorrection(sum(w)). The result is the identical integer, so the bound above is unchanged.
// Intermediates cannot overflow either, given terms <= 65793 (the UINT8 term bound):
//     |dot(x_u8 - 128, w)| <= 128 * 128 * terms <= 16384 * 65793 = 1077952512 <= INT32_MAX
//     |128 * sum(w)|       <= 128 * 128 * terms <= 1077952512                  <= INT32_MAX
// and their sum is the original value, |sum| <= 32640 * 65793 = 2147483520 <= INT32_MAX, so the final int32 add
// does not overflow. "The same taps" matters at borders: a lane that skips padded / non-contributing taps must sum
// w over exactly the taps it accumulated; a lane that loads padded taps as x_u8 = 0 must shift them too (0 - 128 =
// -128), and may then use one per-output-channel sum(w) over every kernel tap. INT8 data needs no shift
// (zeroPointShift == 0).
namespace sd {
namespace kernelspec {

// INT8 data has no zero point; UINT8 data is shifted by this amount for a signed integer dot.
constexpr int32_t kQuantizedU8ZeroPoint = 128;
// max|(x_u8 - 128) * w| = max|x_i8 * w|: the shifted dot's per-term bound.
constexpr int32_t kQuantizedShiftedMaxAbsProduct = 128 * 128;

// Whether (x, w) is the quantized pair: UINT8 or INT8 data, INT8 weights.
bool isQuantizedConvolutionPair(DataType input, DataType weights);
// The expansions the integer-accumulation decode serves: the forward conv2d,
// depthwise_conv2d, sconv2d and deconv2d ones (QuantizedConvolutionContract.cpp
// states the reason every other expansion declines with). The catalog admission
// gates its quantized-pair hijack on this, so an INT8 x INT8 call on any other
// row (the _bp forms, conv3d, deconv3d, the _tf rows) falls through to the GEMM
// promotion's integer schedule -- native's own AggregateType accumulation and
// join-type output -- instead of a quantized decline native does not make.
bool isQuantizableForwardExpansion(ConvolutionExpansion e);
// Largest |x * w| for the data dtype (UINT8: [0, 255], INT8: [-128, 127], weights INT8): 32640, 16384, else 0.
int32_t quantizedMaxAbsProduct(DataType input);
// floor(INT32_MAX / quantizedMaxAbsProduct(input)): 65793 for UINT8, 131071 for INT8, 0 for any other dtype.
LongType quantizedConvolutionTermBound(DataType input);

// The zero-point identity's two halves (header comment): the signed operand a lane feeds its int8 dot, and the
// per-output correction added to that dot's int32 result.
SD_HOST_DEVICE SD_INLINE int32_t quantizedZeroPointShift(uint8_t x) {
  return static_cast<int32_t>(x) - kQuantizedU8ZeroPoint;
}
SD_HOST_DEVICE SD_INLINE int32_t quantizedZeroPointCorrection(int32_t weightSum) {
  return kQuantizedU8ZeroPoint * weightSum;
}

// The integer-accumulation decode of one quantized convolution call.
struct QuantizedConvolutionAccumulation {
  // Empty when admitted (or when the pair is not quantized at all); otherwise the throw / decline text, naming
  // the op.
  std::string reason;
  // Whether (input, weights) is the quantized pair; false leaves every other field at its default.
  bool quantized = false;
  // Products summed into one output element's int32 accumulator.
  LongType terms = 0;
  // floor(INT32_MAX / maxAbsProduct): the most terms an output can have and stay exact.
  LongType termBound = 0;
  int32_t maxAbsProduct = 0;
  // kQuantizedU8ZeroPoint for UINT8 data (the signed-dot lanes' shift), 0 for INT8 data.
  int32_t zeroPointShift = 0;
  DataType accumulatorType = DataType::UNKNOWN;  // INT32 when quantized
  DataType outputType = DataType::UNKNOWN;       // FLOAT32 when quantized
  bool supported() const { return reason.empty(); }
};

// THE place the term count and the bound are computed. `op` names the op in every reason. `expansion` must be one
// of the four forward 2D expansions above; `inputChannels` is the input's channel extent (the contracted extent
// for deconv), `groups` the channel groups (1 for conv/deconv, inputChannels for depthwise/separable),
// `kernelElements` kH * kW. `bias` and `pointwise` are the wired operands' dtypes, UNKNOWN when not wired or not
// known at the caller (the catalog admission knows neither); `output` likewise UNKNOWN when not known. `pointwise`
// is only meaningful for SEPARABLE_IM2COL_GEMM. A non-quantized pair returns quantized == false and no reason.
QuantizedConvolutionAccumulation describeQuantizedConvolution(const char* op, ConvolutionExpansion expansion,
                                                              LongType inputChannels, LongType groups,
                                                              LongType kernelElements, DataType input,
                                                              DataType weights, DataType bias, DataType pointwise,
                                                              DataType output);

// The same decode from a described convolution contract: inputChannels from `inputShape`'s channel axis
// (contract.isNCHW; 0 unless the input is rank 4), groups from the expansion, kernelElements from contract.kernel,
// dtypes from the contract. Declines (reason) a quantized pair on a non-2D row. Delegates to the primitive form above.
QuantizedConvolutionAccumulation describeQuantizedConvolution(const ConvolutionContract& contract, const char* op,
                                                              const std::vector<LongType>& inputShape, DataType bias,
                                                              DataType pointwise);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_QUANTIZEDCONVOLUTIONCONTRACT_H
