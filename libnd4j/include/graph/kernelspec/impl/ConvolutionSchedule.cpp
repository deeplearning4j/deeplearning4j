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

#include <graph/kernelspec/ConvolutionSchedule.h>
#include <graph/kernelspec/ConvolutionTemplates.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/ExprGraphLane.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/NativeFloatStorage.h>
#include <graph/kernelspec/ReduceContract.h>
#include <array/DataTypeUtils.h>
#include <ops/declarable/helpers/convolution_output_type.h>
#include <ops/declarable/helpers/matmul.h>

#include <limits>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

// The integers native contracts in when every operand holds the same one: MmulHelper's usualGemm<T, T, T> over
// SD_NUMERIC_TYPES, which has no BOOL.
bool isScheduledInteger(DataType t) { return elementTypeInfo(t).isInteger(); }

// A bias native adds at its own value into the compute target: a float or an integer, or a bool that
// addConvolutionBias converts exactly (ops/declarable/helpers/convolution_compute_target.h).
bool isScheduledBias(DataType t) { return isNativeFloatStorage(t) || isScheduledInteger(t) || t == DataType::BOOL; }

// The type a schedule whose products are in the storage `type` folds in. Float: HALF/BFLOAT16 widen to FLOAT32.
// Integer: usualGemm's simdOps::AggregateType -- INT32/UINT32 for the 8- and 16-bit types, the type itself for the
// wider ones -- so a narrow result wraps at the store exactly as native's static_cast does.
DataType foldTypeOf(DataType type) {
  return floatAccumulatorOf(type, isScheduledInteger(type) ? FloatAccumulatorPolicy::NATIVE_AGGREGATE
                                                           : FloatAccumulatorPolicy::WIDEN_HALF_BF16);
}

// The two graphs of a UINT8 data operand's zero-point identity (QuantizedConvolutionContract.h): the shift
// x - 128 every gathered element takes into the INT32 accumulator, and the correction acc + 128 * sum(w) applied
// after the fold. One definition for every quantized schedule, forward and transposed.
void attachZeroPointGraphs(ConvolutionSchedule& s) {
  s.shift = exprGraphOf([](ExprGraph& g) { return g.input(0) - static_cast<double>(kQuantizedU8ZeroPoint); });
  s.correction = exprGraphOf(
      [](ExprGraph& g) { return g.input(0) + g.input(1) * static_cast<double>(kQuantizedU8ZeroPoint); });
}

// C-order coordinates of `flat` within `dims` (truncating INT64 division, the
// same decomposition convolutionColumnProgramOf uses).
std::vector<Expr> coordinatesOf(ExprGraph& g, Expr flat, const std::vector<LongType>& dims) {
  std::vector<Expr> result(dims.size(), g.c(0.0));
  for (int d = static_cast<int>(dims.size()) - 1; d >= 0; --d) {
    const Expr q = flat / static_cast<double>(dims[static_cast<size_t>(d)]);
    result[static_cast<size_t>(d)] = flat - q * static_cast<double>(dims[static_cast<size_t>(d)]);
    flat = q;
  }
  return result;
}

Expr flatOf(ExprGraph& g, const std::vector<Expr>& coords, const std::vector<LongType>& dims) {
  Expr offset = g.c(0.0);
  for (size_t d = 0; d < dims.size(); ++d) offset = offset * static_cast<double>(dims[d]) + coords[d];
  return offset;
}

bool elementCount(const std::vector<LongType>& dims, LongType& n) {
  n = 1;
  for (LongType d : dims) {
    if (d < 0 || (d != 0 && n > std::numeric_limits<LongType>::max() / d)) return false;
    n *= d;
  }
  return true;
}

// The output position's decoded roles.
struct OutputRoles {
  Expr batch, channel;
  std::vector<Expr> spatial;
};

OutputRoles outputRolesOf(ExprGraph& g, Expr position, const std::vector<LongType>& output, int spatial,
                          bool channelsFirst) {
  const auto out = coordinatesOf(g, position, output);
  OutputRoles roles{out[0], channelsFirst ? out[1] : out[static_cast<size_t>(1 + spatial)], {}};
  for (int d = 0; d < spatial; ++d)
    roles.spatial.push_back(out[static_cast<size_t>(channelsFirst ? 2 + d : 1 + d)]);
  return roles;
}

// The flat position of (batch, channel, spatial...) in an activation laid out channel-first or
// channel-last: the inverse of outputRolesOf.
Expr activationFlatOf(ExprGraph& g, Expr batch, Expr channel, const std::vector<Expr>& spatial,
                      const std::vector<LongType>& dims, bool channelsFirst) {
  std::vector<Expr> coords{batch};
  if (channelsFirst) coords.push_back(channel);
  coords.insert(coords.end(), spatial.begin(), spatial.end());
  if (!channelsFirst) coords.push_back(channel);
  return flatOf(g, coords, dims);
}

// The two digits of a forward round k: the channel within its group and the kernel tap. A float
// fold is order-sensitive, so k follows the native kernel of the row's own spatial rank:
// conv1d/conv2d contract im2col's columns with the channel innermost -- col [bS, oH, oW, kH, kW, iC]
// against weights [kH*kW*iC, oC] (helpers/{cpu,cuda}/convolutions_conv2d.*; conv1d runs conv2d) --
// and conv3dnew contracts vol2col's [bS, iC, kD, kH, kW, ...] with the channel outermost
// (conv3d.cpp's tensorDot over axes {1, 2, 3, 4}).
struct RoundDigits {
  Expr channelInGroup;
  std::vector<Expr> tap;
};

RoundDigits roundDigitsOf(ExprGraph& g, Expr k, int spatial, LongType inPerGroup, LongType taps,
                          const std::vector<LongType>& kernel) {
  if (spatial <= 2) {
    const Expr flatTap = k / static_cast<double>(inPerGroup);
    return {k - flatTap * static_cast<double>(inPerGroup), coordinatesOf(g, flatTap, kernel)};
  }
  const Expr channelInGroup = k / static_cast<double>(taps);
  return {channelInGroup, coordinatesOf(g, k - channelInGroup * static_cast<double>(taps), kernel)};
}

// The weight coordinates of (tap..., in slot, out slot) under the contract's wFormat -- 0
// [k.., in, out], 1 [out, in, k..], 2 [out, k.., in] -- and their inverse. The one layout rule
// the forward and gradient address graphs read.
std::vector<Expr> weightCoordinatesOf(int wFormat, const std::vector<Expr>& tap, Expr in, Expr out) {
  std::vector<Expr> coords;
  switch (wFormat) {
    case 0: coords = tap; coords.push_back(in); coords.push_back(out); break;
    case 1: coords = {out, in}; coords.insert(coords.end(), tap.begin(), tap.end()); break;
    default: coords = {out}; coords.insert(coords.end(), tap.begin(), tap.end()); coords.push_back(in); break;
  }
  return coords;
}

struct WeightRoles {
  std::vector<Expr> tap;
  Expr in, out;
};

WeightRoles weightRolesOf(ExprGraph& g, Expr position, const std::vector<LongType>& weights, int spatial,
                          int wFormat) {
  const auto at = coordinatesOf(g, position, weights);
  const auto from = [&](size_t begin) {
    return std::vector<Expr>(at.begin() + static_cast<std::ptrdiff_t>(begin),
                             at.begin() + static_cast<std::ptrdiff_t>(begin + static_cast<size_t>(spatial)));
  };
  const size_t s = static_cast<size_t>(spatial);
  switch (wFormat) {
    case 0: return {from(0), at[s], at[s + 1]};
    case 1: return {from(2), at[1], at[0]};
    default: return {from(1), at[s + 1], at[0]};
  }
}

// The forward schedule (input, weights[, bias]) -> output under the contract's geometry, past the
// expansion check: a forward convolution, and a transposed convolution's data gradient (native
// deconv*_bp runs conv2d/conv3dnew over its upstream gradient for gradI).
ConvolutionSchedule forwardScheduleOf(const ConvolutionContract& c, bool depthwise, const std::vector<LongType>& input,
                                      const std::vector<LongType>& weights, const std::vector<LongType>& output,
                                      const std::vector<LongType>& bias, DataType inputType, DataType weightType,
                                      DataType biasType, DataType outputType) {
  ConvolutionSchedule s;
  s.expansion = c.expansion;
  auto reject = [&](const std::string& reason) {
    s.rejection = reason;
    return s;
  };

  // 2. geometry
  const int spatial = static_cast<int>(c.rank);
  s.spatial = spatial;
  if (spatial < 1 || spatial > kConvMaxSpatialDims) return reject("convolution schedule needs spatial rank 1..3");
  if (c.temporalHistory)
    return reject("a causal convolution carries a history state; temporalConvolutionScheduleOf schedules each of its "
                  "written outputs");
  const size_t rank = static_cast<size_t>(2 + spatial);
  if (input.size() != rank || output.size() != rank || weights.size() != rank)
    return reject("convolution schedule needs input, weights and output of rank " + std::to_string(rank));
  LongType taps = 1;
  for (int d = 0; d < spatial; ++d) {
    if (c.kernel[d] <= 0 || c.stride[d] <= 0 || c.dilation[d] <= 0)
      return reject("convolution schedule needs positive kernel, stride and dilation");
    if (taps > std::numeric_limits<LongType>::max() / c.kernel[d]) return reject("convolution kernel volume overflows");
    taps *= c.kernel[d];
  }
  LongType outputElements = 0, inputElements = 0;
  if (!elementCount(output, outputElements) || !elementCount(input, inputElements))
    return reject("convolution schedule has a negative extent or an overflowing element count");
  if (outputElements == 0 || inputElements == 0) return reject("convolution schedule has an empty operand");
  const bool channelsFirst = c.isNCHW;
  s.channelAxis = channelsFirst ? 1 : 1 + spatial;
  const LongType inChannels = channelsFirst ? input[1] : input[rank - 1];
  const LongType outChannels = channelsFirst ? output[1] : output[rank - 1];
  if (input[0] != output[0]) return reject("convolution input and output batch extents differ");
  std::vector<LongType> inSpatial;
  for (int d = 0; d < spatial; ++d)
    inSpatial.push_back(channelsFirst ? input[static_cast<size_t>(2 + d)] : input[static_cast<size_t>(1 + d)]);

  // 4. groups (decided before the dtype bound, which needs them)
  const LongType groups = depthwise ? inChannels : 1;
  if (groups <= 0 || inChannels % groups != 0 || outChannels % groups != 0)
    return reject("convolution channels do not divide into " + std::to_string(groups) + " groups");
  const LongType inPerGroup = inChannels / groups;
  const LongType outPerGroup = outChannels / groups;
  if (depthwise && outPerGroup != c.depthMultiplier)
    return reject("depthwise output channels are not iC * depthMultiplier");
  s.groups = static_cast<int>(groups);

  // Weight extents: kernel dims, the in slot and the out slot, ordered by wFormat.
  const LongType weightIn = depthwise ? inChannels : inPerGroup;
  const LongType weightOut = depthwise ? outPerGroup : outChannels;
  std::vector<LongType> expected;
  auto appendKernel = [&]() {
    for (int d = 0; d < spatial; ++d) expected.push_back(c.kernel[d]);
  };
  switch (c.wFormat) {
    case 0: appendKernel(); expected.push_back(weightIn); expected.push_back(weightOut); break;
    case 1: expected.push_back(weightOut); expected.push_back(weightIn); appendKernel(); break;
    case 2: expected.push_back(weightOut); appendKernel(); expected.push_back(weightIn); break;
    default: return reject("convolution schedule has no weight layout for wFormat " + std::to_string(c.wFormat));
  }
  if (weights != expected) return reject("convolution weights do not have the shape its kernel, channels and wFormat give");

  // 5. epilogue
  if (c.activation != 0) return reject("a fused activation epilogue on a convolution is not scheduled yet");

  // 3. dtype
  s.inputType = inputType;
  s.weightType = weightType;
  s.biasType = biasType;
  s.outputType = outputType;
  s.hasBias = biasType != DataType::UNKNOWN;
  if (s.hasBias) {
    LongType biasElements = 0;
    if (!elementCount(bias, biasElements) || biasElements != outChannels)
      return reject("a convolution bias holds one element per output channel (" + std::to_string(outChannels) +
                    ")");
  }
  // The quantized pair into a floating output is the int32 contract (native conv2d.cpp takes it on the same
  // condition); into an integer output it is the one-integer-type product below.
  if (isQuantizedConvolutionPair(inputType, weightType) && isNativeFloatStorage(outputType)) {
    const auto q = describeQuantizedConvolution(c.row != nullptr ? c.row->name.c_str() : "convolution", c.expansion,
                                                inChannels, groups, taps, inputType, weightType, biasType,
                                                DataType::UNKNOWN, outputType);
    if (!q.supported()) return reject(q.reason);
    s.quantized = true;
    s.zeroPointShift = inputType == DataType::UINT8;
    s.accumulator = DataType::INT32;
  } else if (!DataTypeUtils::isR(inputType) && inputType != DataType::QINT8 && inputType != DataType::QINT16 &&
            isNativeFloatStorage(weightType) && weightType == outputType) {
    // Integer input with float weights/output: conv3dnew's own CUSTOM_OP_IMPL never calls a
    // same-dtype-only template at all -- it runs vol2col (input->dataType(), ANY) then
    // MmulHelper::tensorDot(&columns, weights, output, ...) (conv3d.cpp:108-117), which is
    // MmulHelper::mmul's ordinary mixed left/right/result-dtype contraction (MmulHelper.cpp:852-
    // 873), the exact mixed-GEMM MatmulContract.cpp's gemmAccumulator already proves native
    // dispatches for a matmul row (ADR-0127 "Mixed-storage GEMV"). This schedule's groups==1 GEMM
    // (ConvolutionGemmTemplates.h) and MAC loop both read the input through the SAME value.widen
    // a mixed-dtype matmul's left operand goes through, so admitting it costs no new primitive --
    // the input's own storage is read unchanged and only widened at the gather, never narrowed
    // and never re-typed to the weight's storage.
    //
    // conv1d/conv2d reach it too: conv1d.cpp's CUSTOM_OP_IMPL reshapes and calls conv2d.execute()
    // with the input untouched, and ConvolutionUtils::conv2d dispatches SD_COMMON_TYPES on CPU and
    // CUDA (convolutions_conv2d.cpp / .cu), building its columns in the input's type and contracting
    // through the same MmulHelper::matmul mixed-type GEMM.
    if (s.hasBias && !isScheduledBias(biasType))
      return reject("a convolution schedule adds a float, integer or bool bias, got " +
                    DataTypeUtils::asString(biasType));
    s.accumulator = floatAccumulatorOf(weightType, FloatAccumulatorPolicy::WIDEN_HALF_BF16);
  } else {
    // A float product: float data and float weights into a float output. Two float types are native's mixed GEMM
    // (MmulHelper, ADR-0127) -- a separable convolution's pointwise stage reads native sconv2d's depth type beside
    // narrower pointwise weights -- and both templates read each operand through its own storage (the MAC loop's
    // value.widen, the GEMM's (left, right) signature). A float product may write a float output of another type --
    // the depthwise stage writes the depth type, and a caller may supply any float output -- and computes in the stage
    // below. An integer product keeps its one type throughout (usualGemm<T, T, T>).
    const bool floatProduct =
        isNativeFloatStorage(inputType) && isNativeFloatStorage(weightType) && isNativeFloatStorage(outputType);
    // An integer product writes an integer output or a float one (native's shape function joins a floating bias into
    // it); the stage below decides where it computes.
    const bool integerProduct = isScheduledInteger(inputType) && weightType == inputType &&
                                (isScheduledInteger(outputType) || isNativeFloatStorage(outputType));
    if (!floatProduct && !integerProduct)
      return reject("a convolution schedule needs float input and weights into a float output, or one "
                    "integer type for input and weights into an integer or float output, got " +
                    DataTypeUtils::asString(inputType) + "/" + DataTypeUtils::asString(weightType) + " -> " +
                    DataTypeUtils::asString(outputType));
    if (s.hasBias && !isScheduledBias(biasType))
      return reject("a convolution schedule adds a float, integer or bool bias, got " +
                    DataTypeUtils::asString(biasType));
    // One type folds in its own fold type; two float types accumulate as native's mixed GEMM does, over the pair into
    // the stage (the expression the stage block below uses for a wider stage).
    s.accumulator = weightType == inputType
                        ? foldTypeOf(inputType)
                        : matmulGemmAccumulator(inputType, weightType,
                                                ops::helpers::convolutionComputeType(outputType,
                                                                                     {inputType, weightType, biasType}));
  }
  // The stage native computes in before its one rounding into the output (convolution_output_type.h
  // convolutionComputeType: conv2d / conv3dnew / depthwise_conv2d's ConvolutionComputeTarget): the output's type joined
  // with the data, the weights and the bias. The GEMM result rounds to it, the bias adds at its own value in it, and the
  // stage rounds into the output once; the GEMM accumulates as native's into that wider result (MmulHelper's mixed
  // storage, matmulGemmAccumulator). When no operand is wider than the output the stage is the output's type and the
  // schedule is the one it was. The quantized contract keeps its FLOAT32 output and FLOAT32 bias.
  if (!s.quantized) {
    s.computeType = ops::helpers::convolutionComputeType(outputType, {inputType, weightType, biasType});
    // An integer product computed in a floating stage accumulates in that stage too: MmulHelper casts both operands
    // to mixedGemmComputeType, so native never sums those integers exactly.
    const bool integerIntoFloat =
        isScheduledInteger(inputType) && isScheduledInteger(weightType) && DataTypeUtils::isR(s.computeType);
    if (s.computeType != outputType || integerIntoFloat)
      s.accumulator = matmulGemmAccumulator(inputType, weightType, s.computeType);
  }
  s.epilogue = foldTypeOf(s.stageType());

  s.positions = outputElements;
  s.rounds = inPerGroup * taps;
  const std::vector<LongType> kernel(c.kernel, c.kernel + spatial);

  // (position, k) -> (safe input flat position, in-range)
  {
    ExprGraph& g = s.inputAddress;
    const Expr position = g.input(0);
    const Expr k = g.input(1);
    const OutputRoles out = outputRolesOf(g, position, output, spatial, channelsFirst);
    const RoundDigits round = roundDigitsOf(g, k, spatial, inPerGroup, taps, kernel);
    const std::vector<Expr>& tap = round.tap;
    const Expr group = out.channel / static_cast<double>(outPerGroup);
    const Expr inputChannel = group * static_cast<double>(inPerGroup) + round.channelInGroup;
    ExprGraphLane lane{g};
    Expr valid = eq(g.c(0.0), g.c(0.0));
    std::vector<Expr> source;
    source.push_back(out.batch);
    if (channelsFirst) source.push_back(inputChannel);
    for (int d = 0; d < spatial; ++d) {
      const Expr base = forwardTapBase(lane, out.spatial[static_cast<size_t>(d)], c.stride[d], c.padBefore[d]);
      const Expr at = forwardTapPosition(lane, base, tap[static_cast<size_t>(d)], c.dilation[d]);
      valid = logicalAnd(valid, logicalAnd(at >= 0.0, at < static_cast<double>(inSpatial[static_cast<size_t>(d)])));
      source.push_back(at);
    }
    if (!channelsFirst) source.push_back(inputChannel);
    // TAKE never observes an invalid position: the safe address is selected
    // before the load, not after it (convolutionColumnProgramOf's rule).
    g.setRoot(select(valid, flatOf(g, source, input), g.c(0.0)));
    g.addOutput(valid);
  }

  // (position, k) -> weight flat position
  {
    ExprGraph& g = s.weightAddress;
    const Expr position = g.input(0);
    const Expr k = g.input(1);
    const OutputRoles out = outputRolesOf(g, position, output, spatial, channelsFirst);
    const RoundDigits round = roundDigitsOf(g, k, spatial, inPerGroup, taps, kernel);
    const std::vector<Expr>& tap = round.tap;
    const Expr group = out.channel / static_cast<double>(outPerGroup);
    const Expr in = depthwise ? group : round.channelInGroup;
    const Expr outSlot = depthwise ? out.channel - group * static_cast<double>(outPerGroup) : out.channel;
    g.setRoot(flatOf(g, weightCoordinatesOf(c.wFormat, tap, in, outSlot), weights));
  }

  if (s.hasBias) {
    ExprGraph& g = s.biasAddress;
    g.setRoot(outputRolesOf(g, g.input(0), output, spatial, channelsFirst).channel);
  }

  s.fold = exprGraphOf([](ExprGraph& g) { return g.input(0) * g.input(1) + g.input(2); });
  s.add = exprGraphOf([](ExprGraph& g) { return g.input(0) + g.input(1); });
  if (s.zeroPointShift) attachZeroPointGraphs(s);
  return s;
}

// A convolution as its gradients and its transpose read it: the data side (the forward
// convolution's input), the weights and the upstream side (the forward convolution's output),
// each a slot operand (-1 when only its geometry is known) with its shape.
struct ConvolutionView {
  int data = -1, weights = -1, upstream = -1;
  std::vector<LongType> dataShape, weightShape, upstreamShape;
};

// What a view schedule sums into each output element: the upstream side gathered back through
// the weights onto the data side (DATA), the weight gradient (WEIGHTS), or one side's
// per-channel sum (a bias gradient).
enum class ViewForm : uint8_t { DATA, WEIGHTS, DATA_CHANNEL_SUM, UPSTREAM_CHANNEL_SUM };

// The MAC loop of `form` over view `v` under the contract's geometry, in one float `type`, into
// `output`. A DATA form may add a bias (`bias` >= 0, one element per data-side channel).
ConvolutionSchedule viewScheduleOf(const ConvolutionContract& c, bool depthwise, ViewForm form,
                                   const ConvolutionView& v, const std::vector<LongType>& output, DataType type,
                                   int bias, const std::vector<LongType>& biasShape) {
  ConvolutionSchedule s;
  s.expansion = c.expansion;
  s.macOnly = true;
  auto reject = [&](const std::string& reason) {
    s.rejection = reason;
    return s;
  };
  const std::vector<LongType>& input = v.dataShape;
  const std::vector<LongType>& weights = v.weightShape;
  const std::vector<LongType>& gradOut = v.upstreamShape;

  // The forward convolution's geometry, with the upstream side as its output.
  const int spatial = static_cast<int>(c.rank);
  s.spatial = spatial;
  if (spatial < 1 || spatial > kConvMaxSpatialDims) return reject("convolution gradient schedule needs spatial rank 1..3");
  if (c.temporalHistory)
    return reject("a causal convolution has no gradient view: its carried history is a forward-only state");
  if (c.activation != 0) return reject("a fused activation epilogue on a convolution is not scheduled yet");
  const size_t rank = static_cast<size_t>(2 + spatial);
  if (input.size() != rank || gradOut.size() != rank || weights.size() != rank)
    return reject("convolution gradient schedule needs data, weights and upstream gradient of rank " +
                  std::to_string(rank));
  LongType taps = 1;
  for (int d = 0; d < spatial; ++d) {
    if (c.kernel[d] <= 0 || c.stride[d] <= 0 || c.dilation[d] <= 0)
      return reject("convolution schedule needs positive kernel, stride and dilation");
    if (taps > std::numeric_limits<LongType>::max() / c.kernel[d]) return reject("convolution kernel volume overflows");
    taps *= c.kernel[d];
  }
  LongType inputElements = 0, gradElements = 0, outputElements = 0;
  if (!elementCount(input, inputElements) || !elementCount(gradOut, gradElements) ||
      !elementCount(output, outputElements))
    return reject("convolution gradient schedule has a negative extent or an overflowing element count");
  if (inputElements == 0 || gradElements == 0 || outputElements == 0)
    return reject("convolution gradient schedule has an empty operand");
  const bool channelsFirst = c.isNCHW;
  s.channelAxis = channelsFirst ? 1 : 1 + spatial;
  const LongType batch = input[0];
  const LongType inChannels = channelsFirst ? input[1] : input[rank - 1];
  const LongType outChannels = channelsFirst ? gradOut[1] : gradOut[rank - 1];
  if (gradOut[0] != batch) return reject("convolution data and upstream gradient batch extents differ");
  std::vector<LongType> inSpatial, outSpatial;
  LongType outSpatialElements = 1;
  for (int d = 0; d < spatial; ++d) {
    const size_t axis = static_cast<size_t>(channelsFirst ? 2 + d : 1 + d);
    inSpatial.push_back(input[axis]);
    outSpatial.push_back(gradOut[axis]);
    outSpatialElements *= gradOut[axis];
  }
  const LongType groups = depthwise ? inChannels : 1;
  if (groups <= 0 || inChannels % groups != 0 || outChannels % groups != 0)
    return reject("convolution channels do not divide into " + std::to_string(groups) + " groups");
  const LongType inPerGroup = inChannels / groups;
  const LongType outPerGroup = outChannels / groups;
  if (depthwise && outPerGroup != c.depthMultiplier) return reject("depthwise output channels are not iC * depthMultiplier");
  s.groups = static_cast<int>(groups);
  const std::vector<LongType> kernel(c.kernel, c.kernel + spatial);
  {
    std::vector<LongType> expected;
    const LongType weightIn = depthwise ? inChannels : inPerGroup;
    const LongType weightOut = depthwise ? outPerGroup : outChannels;
    switch (c.wFormat) {
      case 0: expected = kernel; expected.push_back(weightIn); expected.push_back(weightOut); break;
      case 1: expected = {weightOut, weightIn}; expected.insert(expected.end(), kernel.begin(), kernel.end()); break;
      case 2: expected = {weightOut}; expected.insert(expected.end(), kernel.begin(), kernel.end()); expected.push_back(weightIn); break;
      default: return reject("convolution schedule has no weight layout for wFormat " + std::to_string(c.wFormat));
    }
    if (weights != expected)
      return reject("convolution weights do not have the shape its kernel, channels and wFormat give");
  }
  switch (form) {
    case ViewForm::DATA:
      if (output != input) return reject("a convolution data gradient has the data operand's shape");
      break;
    case ViewForm::WEIGHTS:
      if (output != weights) return reject("a convolution weight gradient has the weights' shape");
      break;
    case ViewForm::DATA_CHANNEL_SUM:
      if (outputElements != inChannels)
        return reject("a channel sum holds one element per channel (" + std::to_string(inChannels) + ")");
      break;
    case ViewForm::UPSTREAM_CHANNEL_SUM:
      if (outputElements != outChannels)
        return reject("a convolution bias gradient holds one element per output channel (" +
                      std::to_string(outChannels) + ")");
      break;
  }
  if (bias >= 0) {
    LongType biasElements = 0;
    if (form != ViewForm::DATA) return reject("only a data-side convolution schedule adds a bias");
    if (!elementCount(biasShape, biasElements) || biasElements != inChannels)
      return reject("a transposed convolution's bias holds one element per output channel (" +
                    std::to_string(inChannels) + ")");
  }

  s.inputType = s.weightType = s.outputType = type;
  s.accumulator = foldTypeOf(type);
  s.epilogue = s.accumulator;
  s.positions = outputElements;
  s.fold = exprGraphOf([](ExprGraph& g) { return g.input(0) * g.input(1) + g.input(2); });
  s.add = exprGraphOf([](ExprGraph& g) { return g.input(0) + g.input(1); });
  // k over (b, o...) for the weight and bias gradients: the upstream gradient's own batch and
  // spatial extents, ascending.
  std::vector<LongType> batchSpatial{batch};
  batchSpatial.insert(batchSpatial.end(), outSpatial.begin(), outSpatial.end());

  switch (form) {
    case ViewForm::DATA: {
      s.rounds = outPerGroup * taps;
      s.leftOperand = v.upstream;
      s.rightOperand = v.weights;
      if (bias >= 0) {
        // The data side's channel: a transposed convolution adds its bias to its own output.
        s.hasBias = true;
        s.biasType = type;
        s.biasOperand = bias;
        ExprGraph& g = s.biasAddress;
        g.setRoot(outputRolesOf(g, g.input(0), input, spatial, channelsFirst).channel);
      }
      // Native computes this in two steps: a GEMM over the upstream channel j (ascending) into
      // columns of the storage type, one per (tap, window), then col2im / col2vol's gather of the
      // columns over the windows in row-major order -- which, for one data position, is the taps
      // in DESCENDING row-major order. So k = (window, j): `window` counts the taps from the last
      // one down, and each window's j run is one segment (ConvolutionSchedule::segment).
      s.segment = outPerGroup;
      // (position over the data, k = (window, j)) -> the upstream gradient element whose forward
      // window read this position through that tap, whether one did, and whether j is the
      // segment's last.
      {
        ExprGraph& g = s.inputAddress;
        const OutputRoles at = outputRolesOf(g, g.input(0), input, spatial, channelsFirst);
        const Expr k = g.input(1);
        const Expr window = k / static_cast<double>(outPerGroup);
        const Expr j = k - window * static_cast<double>(outPerGroup);
        const auto tap = coordinatesOf(g, g.c(static_cast<double>(taps - 1)) - window, kernel);
        const Expr group = at.channel / static_cast<double>(inPerGroup);
        const Expr oc = group * static_cast<double>(outPerGroup) + j;
        ExprGraphLane lane{g};
        Expr valid = eq(g.c(0.0), g.c(0.0));
        std::vector<Expr> source;
        for (int d = 0; d < spatial; ++d) {
          const size_t ds = static_cast<size_t>(d);
          source.push_back(backwardTapPosition(lane, at.spatial[ds], tap[ds], c.stride[d], c.padBefore[d],
                                               c.dilation[d], outSpatial[ds], valid));
        }
        g.setRoot(select(valid, activationFlatOf(g, at.batch, oc, source, gradOut, channelsFirst), g.c(0.0)));
        g.addOutput(valid);
        g.addOutput(eq(j, g.c(static_cast<double>(outPerGroup - 1))));
      }
      {
        ExprGraph& g = s.weightAddress;
        const OutputRoles at = outputRolesOf(g, g.input(0), input, spatial, channelsFirst);
        const Expr k = g.input(1);
        const Expr window = k / static_cast<double>(outPerGroup);
        const Expr j = k - window * static_cast<double>(outPerGroup);
        const auto tap = coordinatesOf(g, g.c(static_cast<double>(taps - 1)) - window, kernel);
        const Expr group = at.channel / static_cast<double>(inPerGroup);
        const Expr in = depthwise ? group : at.channel - group * static_cast<double>(inPerGroup);
        const Expr out = depthwise ? j : group * static_cast<double>(outPerGroup) + j;
        g.setRoot(flatOf(g, weightCoordinatesOf(c.wFormat, tap, in, out), weights));
      }
      break;
    }
    case ViewForm::WEIGHTS: {
      s.rounds = batch * outSpatialElements;
      s.leftOperand = v.data;
      s.rightOperand = v.upstream;
      // (position over the weights, k = (b, o...)) -> the data element tap (position) of output
      // position o read, and whether it is inside the image (a padded tap reads zero).
      {
        ExprGraph& g = s.inputAddress;
        const WeightRoles w = weightRolesOf(g, g.input(0), weights, spatial, c.wFormat);
        const auto bo = coordinatesOf(g, g.input(1), batchSpatial);
        const Expr group = depthwise ? w.in : w.out / static_cast<double>(outPerGroup);
        const Expr ic = depthwise ? w.in : group * static_cast<double>(inPerGroup) + w.in;
        ExprGraphLane lane{g};
        Expr valid = eq(g.c(0.0), g.c(0.0));
        std::vector<Expr> source;
        for (int d = 0; d < spatial; ++d) {
          const size_t ds = static_cast<size_t>(d);
          const Expr base = forwardTapBase(lane, bo[ds + 1], c.stride[d], c.padBefore[d]);
          const Expr at = forwardTapPosition(lane, base, w.tap[ds], c.dilation[d]);
          valid = logicalAnd(valid, logicalAnd(at >= 0.0, at < static_cast<double>(inSpatial[ds])));
          source.push_back(at);
        }
        g.setRoot(select(valid, activationFlatOf(g, bo[0], ic, source, input, channelsFirst), g.c(0.0)));
        g.addOutput(valid);
      }
      {
        ExprGraph& g = s.weightAddress;
        const WeightRoles w = weightRolesOf(g, g.input(0), weights, spatial, c.wFormat);
        const auto bo = coordinatesOf(g, g.input(1), batchSpatial);
        const Expr oc = depthwise ? w.in * static_cast<double>(outPerGroup) + w.out : w.out;
        g.setRoot(activationFlatOf(g, bo[0], oc, std::vector<Expr>(bo.begin() + 1, bo.end()), gradOut,
                                   channelsFirst));
      }
      break;
    }
    case ViewForm::DATA_CHANNEL_SUM:
    case ViewForm::UPSTREAM_CHANNEL_SUM: {
      // (position = channel, k = (b, spatial...)) -> the summed side's element.
      const bool upstream = form == ViewForm::UPSTREAM_CHANNEL_SUM;
      const std::vector<LongType>& summed = upstream ? gradOut : input;
      std::vector<LongType> extents{batch};
      extents.insert(extents.end(), upstream ? outSpatial.begin() : inSpatial.begin(),
                     upstream ? outSpatial.end() : inSpatial.end());
      LongType rounds = 1;
      for (LongType e : extents) rounds *= e;
      s.rounds = rounds;
      s.leftOperand = upstream ? v.upstream : v.data;
      s.weighted = false;
      ExprGraph& g = s.inputAddress;
      const auto bo = coordinatesOf(g, g.input(1), extents);
      g.setRoot(activationFlatOf(g, bo[0], g.input(0), std::vector<Expr>(bo.begin() + 1, bo.end()), summed,
                                 channelsFirst));
      g.addOutput(eq(g.c(0.0), g.c(0.0)));
      break;
    }
  }
  return s;
}

// One type throughout a gradient or transposed-convolution schedule, float or integer: what native conv*_bp's and
// deconv*_bp's contractions compute when gradO, the weights and the gradient written share a type.
std::string oneFloatRejection(const char* what, const std::vector<DataType>& types) {
  const DataType type = types.front();
  for (DataType t : types)
    if (!(isNativeFloatStorage(t) || isScheduledInteger(t)) || t != type) {
      std::string got;
      for (DataType each : types) got += (got.empty() ? "" : "/") + DataTypeUtils::asString(each);
      return std::string("a ") + what +
             " convolution schedule needs one float type or one integer type for every operand, got " + got;
    }
  return "";
}

// The data operand of a gradient schedule whose products are in `type`: that type itself, or -- under a float
// `type` -- an integer or bool storage read at its own type and widened at the gather: forwardScheduleOf's
// integer-input rule, and what native does (the data's columns keep the data's type and MmulHelper::tensorDot
// contracts them with the float gradient into the float result). Only the gradient that READS the data asks this:
// the others take nothing but its geometry.
bool isGradientDataType(DataType data, DataType type) {
  return data == type || (isNativeFloatStorage(type) && !DataTypeUtils::isR(data) && data != DataType::QINT8 &&
                          data != DataType::QINT16);
}

const char* kTransposedRejection =
    "a transposed convolution (deconvolution) is scheduled by deconvolutionScheduleOf";

}  // namespace

ConvolutionSchedule convolutionScheduleOf(const ConvolutionContract& c, const std::vector<LongType>& input,
                                          const std::vector<LongType>& weights,
                                          const std::vector<LongType>& output, const std::vector<LongType>& bias,
                                          DataType inputType, DataType weightType, DataType biasType,
                                          DataType outputType) {
  ConvolutionSchedule declined;
  declined.expansion = c.expansion;
  auto reject = [&](const std::string& reason) {
    declined.rejection = reason;
    return declined;
  };
  if (!c.supported()) return reject(c.reason);
  switch (c.expansion) {
    case ConvolutionExpansion::CONV_IM2COL_GEMM:
    case ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM:
      return forwardScheduleOf(c, c.expansion == ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM, input, weights, output,
                               bias, inputType, weightType, biasType, outputType);
    case ConvolutionExpansion::SEPARABLE_IM2COL_GEMM:
      return reject("separable convolution chains a pointwise GEMM after its depthwise stage; ConvolutionSchedule "
                    "schedules one stage");
    case ConvolutionExpansion::DECONV_GEMM_COL2IM:
      return reject(kTransposedRejection);
    case ConvolutionExpansion::IM2COL:
    case ConvolutionExpansion::COL2IM:
      return reject("im2col/col2im is a column program (convolutionColumnProgramOf), not a convolution schedule");
    default:
      return reject(std::string(convolutionExpansionName(c.expansion)) +
                    " is not a forward convolution ConvolutionSchedule serves");
  }
}

ConvolutionSchedule convolutionGradientScheduleOf(const ConvolutionContract& c, ConvolutionGradient gradient,
                                                  const std::vector<std::vector<LongType>>& inputs,
                                                  const std::vector<DataType>& inputTypes,
                                                  const std::vector<std::vector<LongType>>& outputs,
                                                  const std::vector<DataType>& outputTypes) {
  ConvolutionSchedule declined;
  declined.expansion = c.expansion;
  auto reject = [&](const std::string& reason) {
    declined.rejection = reason;
    return declined;
  };
  if (!c.supported()) return reject(c.reason);
  const ConvolutionBindings& b = c.bindings;
  if (!b.supported()) return reject(b.reason);
  const bool depthwise = c.expansion == ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM_BP;
  if (!depthwise && c.expansion != ConvolutionExpansion::CONV_IM2COL_GEMM_BP)
    return reject(std::string(convolutionExpansionName(c.expansion)) + " has no convolution gradient schedule");
  if (inputs.size() != inputTypes.size() || outputs.size() != outputTypes.size())
    return reject("convolution gradient operand shapes and types do not pair up");
  const auto isInput = [&](int i) { return i >= 0 && static_cast<size_t>(i) < inputs.size(); };
  const auto isOutput = [&](int i) { return i >= 0 && static_cast<size_t>(i) < outputs.size(); };
  const int slot = gradient == ConvolutionGradient::DATA      ? b.dataGradientOutput
                   : gradient == ConvolutionGradient::WEIGHTS ? b.weightGradientOutput
                                                               : b.biasGradientOutput;
  if (!isInput(b.weights) || !isInput(b.gradient) || !isOutput(slot))
    return reject("the convolution gradient's weights, upstream gradient or gradient output names no slot operand");
  // A shape-only row (conv2d_input_bp) carries the data geometry as its data-gradient output.
  const bool hasData = isInput(b.data);
  if (!hasData && (gradient == ConvolutionGradient::WEIGHTS || !isOutput(b.dataGradientOutput)))
    return reject("a convolution weight gradient reads a data operand the row does not wire");
  // gradO, the weights and the gradient written share one float type (native types every gradient by gradO).
  // The data is read by the weight gradient alone, at its own type; the data and bias gradients fold gradO
  // (through the weights) and take the data's geometry only, so its type does not constrain them.
  std::vector<DataType> types{inputTypes[static_cast<size_t>(b.gradient)], inputTypes[static_cast<size_t>(b.weights)],
                              outputTypes[static_cast<size_t>(slot)]};
  const std::string mixed = oneFloatRejection("gradient", types);
  if (!mixed.empty()) return reject(mixed);
  const DataType dataType = hasData ? inputTypes[static_cast<size_t>(b.data)] : types.front();
  if (gradient == ConvolutionGradient::WEIGHTS && !isGradientDataType(dataType, types.front())) {
    types.push_back(dataType);
    return reject(oneFloatRejection("gradient", types));
  }
  ConvolutionView v;
  v.data = hasData ? b.data : -1;
  v.weights = b.weights;
  v.upstream = b.gradient;
  v.dataShape = hasData ? inputs[static_cast<size_t>(b.data)] : outputs[static_cast<size_t>(b.dataGradientOutput)];
  v.weightShape = inputs[static_cast<size_t>(b.weights)];
  v.upstreamShape = inputs[static_cast<size_t>(b.gradient)];
  const ViewForm form = gradient == ConvolutionGradient::DATA      ? ViewForm::DATA
                        : gradient == ConvolutionGradient::WEIGHTS ? ViewForm::WEIGHTS
                                                                    : ViewForm::UPSTREAM_CHANNEL_SUM;
  ConvolutionSchedule s =
      viewScheduleOf(c, depthwise, form, v, outputs[static_cast<size_t>(slot)], types.front(), -1, {});
  // The weight gradient's left stream is the data: read at its own type and widened.
  if (s.ok() && form == ViewForm::WEIGHTS) s.inputType = dataType;
  s.output = slot;
  return s;
}

ConvolutionSchedule deconvolutionScheduleOf(const ConvolutionContract& c, int output,
                                            const std::vector<std::vector<LongType>>& inputs,
                                            const std::vector<DataType>& inputTypes,
                                            const std::vector<std::vector<LongType>>& outputs,
                                            const std::vector<DataType>& outputTypes) {
  ConvolutionSchedule declined;
  declined.expansion = c.expansion;
  auto reject = [&](const std::string& reason) {
    declined.rejection = reason;
    return declined;
  };
  if (!c.supported()) return reject(c.reason);
  const ConvolutionBindings& b = c.bindings;
  if (!b.supported()) return reject(b.reason);
  const bool backward = c.expansion == ConvolutionExpansion::DECONV_GEMM_COL2IM_BP;
  if (!backward && c.expansion != ConvolutionExpansion::DECONV_GEMM_COL2IM)
    return reject(std::string(convolutionExpansionName(c.expansion)) + " is not a transposed convolution");
  if (inputs.size() != inputTypes.size() || outputs.size() != outputTypes.size())
    return reject("transposed convolution operand shapes and types do not pair up");
  const auto isInput = [&](int i) { return i >= 0 && static_cast<size_t>(i) < inputs.size(); };
  const auto isOutput = [&](int i) { return i >= 0 && static_cast<size_t>(i) < outputs.size(); };
  if (!isInput(b.data) || !isInput(b.weights) || (b.bias >= 0 && !isInput(b.bias)) || !isOutput(output))
    return reject("the transposed convolution's input, weights, bias or output names no slot operand");
  const auto shapeOf = [&](int i) -> const std::vector<LongType>& { return inputs[static_cast<size_t>(i)]; };
  const auto typeOf = [&](int i) { return inputTypes[static_cast<size_t>(i)]; };

  if (!backward) {
    // y = the data-side gather of x through the weights: the transposed convolution is the
    // forward convolution y -> x read backwards, so y is that convolution's data side and x its
    // upstream side; the bias adds per y channel.
    if (output != 0) return reject("a transposed convolution writes only output 0");
    // Native deconv2d/deconv3d: x of any numeric type or bool (deconv3d.cpp types the columns by the output "because
    // the data's type would truncate the product of an integer or bool input and floating weights"), float weights,
    // y in matmulOutputType(x, w) (its columns' type), the bias added in y. Each stream is read at its own type and
    // widened.
    const DataType x = typeOf(b.data), w = typeOf(b.weights), y = outputTypes[0];
    const DataType biasType = b.bias >= 0 ? typeOf(b.bias) : DataType::UNKNOWN;
    // UINT8/INT8 data x INT8 weights is deconv2d's quantized contract (deconv2dQuantized, helpers/
    // convolutions_quantized.h's deconvQuantizedElement): ONE INT32 sum over every (tap, input channel) that lands on
    // the output element, converted to FLOAT32 once, then the FLOAT32 bias. QuantizedConvolutionContract.h owns the
    // contract and its term bound (DECONV_GEMM_COL2IM: iC * kH * kW, an upper bound: stride/padding only drop taps).
    const bool quantized = isQuantizedConvolutionPair(x, w);
    if (quantized) {
      if (c.rank != ConvSpatialRank::RANK_2D)
        return reject("a quantized (UINT8|INT8 x INT8) transposed convolution is defined for 2D rows only");
      const std::vector<LongType>& xShape = shapeOf(b.data);
      if (xShape.size() != 4) return reject("a quantized transposed convolution reads a rank-4 input");
      const LongType inputChannels = c.isNCHW ? xShape[1] : xShape[3];
      const auto q = describeQuantizedConvolution(c.row != nullptr ? c.row->name.c_str() : "deconv2d", c.expansion,
                                                  inputChannels, 1, c.kernel[0] * c.kernel[1], x, w, biasType,
                                                  DataType::UNKNOWN, y);
      if (!q.supported()) return reject(q.reason);
    }
    // One integer type throughout is the same contraction in that type (usualGemm<T, T, T>), its bias included.
    const bool oneInteger = !quantized && isScheduledInteger(y) && x == y && w == y;
    if (!quantized && !oneInteger &&
        (!(isNativeFloatStorage(x) || DataTypeUtils::isZ(x) || x == DataType::BOOL) || !isNativeFloatStorage(w) ||
         !isNativeFloatStorage(y) || ops::helpers::matmulOutputType(x, w) != y ||
         (b.bias >= 0 && !isScheduledBias(biasType))))
      return reject("a transposed convolution schedule reads a numeric input and float weights into their "
                    "matmulOutputType with a float, integer or bool bias, or one integer type throughout, got " +
                    DataTypeUtils::asString(x) + "/" + DataTypeUtils::asString(w) + " -> " +
                    DataTypeUtils::asString(y));
    // A bias of another type joins the stage (computeType below); the one rounding into y is the lane's NARROW, the
    // saturating float-to-int conversion native's assign makes (ConversionCompositions.h).
    if (oneInteger && b.bias >= 0 && !isScheduledBias(biasType))
      return reject("a transposed convolution schedule adds a float, integer or bool bias, got " +
                    DataTypeUtils::asString(biasType));
    ConvolutionView v;
    v.weights = b.weights;
    v.upstream = b.data;
    v.dataShape = outputs[0];
    v.weightShape = shapeOf(b.weights);
    v.upstreamShape = shapeOf(b.data);
    ConvolutionSchedule s = viewScheduleOf(c, false, ViewForm::DATA, v, outputs[0], y, b.bias,
                                           b.bias >= 0 ? shapeOf(b.bias) : std::vector<LongType>{});
    s.inputType = x;
    s.weightType = w;
    if (s.hasBias) s.biasType = biasType;
    if (!quantized && s.ok()) {
      // The columns and col2im / col2vol's image are native's compute target (deconv2d.cpp / deconv3d.cpp's
      // ConvolutionComputeTarget): y's type joined with x, the weights and the bias. Each window's columns round to
      // it, the bias adds in it, and it rounds into y once; the columns' GEMM accumulates as native's into that type.
      // A y no operand is wider than keeps the schedule it had.
      s.computeType = ops::helpers::convolutionComputeType(y, {x, w, biasType});
      if (s.computeType != y) {
        s.accumulator = matmulGemmAccumulator(w, x, s.computeType);
        s.epilogue = foldTypeOf(s.computeType);
      }
    }
    if (quantized && s.ok()) {
      // The exact INT32 fold over every round (the float form's segments round each window's channel run to the
      // columns' storage type; integer sums are exact, so there are no columns and no storage rounding), converted
      // to FLOAT32 once by the epilogue and then biased. A UINT8 datum is read through the zero-point shift of
      // QuantizedConvolutionContract.h, which the weight sum corrects over every round.
      s.segment = 0;
      s.quantized = true;
      s.zeroPointShift = x == DataType::UINT8;
      s.accumulator = DataType::INT32;
      s.epilogue = foldTypeOf(y);
      if (s.zeroPointShift) attachZeroPointGraphs(s);
    }
    s.output = 0;
    return s;
  }

  // deconv*_bp: x, weights, [bias], gradO (y-shaped) -> gradI, gradW, [gradB].
  if (!isInput(b.gradient)) return reject("the transposed convolution gradient wires no upstream gradient");
  // gradO, the weights and the gradient written share one float type (native types every gradient by gradO).
  // x is read by the weight gradient alone, at its own type; gradI is the forward convolution of gradO and gradB
  // gradO's channel sum, so x's type does not constrain them.
  std::vector<DataType> types{typeOf(b.gradient), typeOf(b.weights), outputTypes[static_cast<size_t>(output)]};
  const std::string mixed = oneFloatRejection("transposed gradient", types);
  if (!mixed.empty()) return reject(mixed);
  const DataType type = types.front();
  const DataType dataType = typeOf(b.data);
  if (output == b.weightGradientOutput && !isGradientDataType(dataType, type)) {
    types.push_back(dataType);
    return reject(oneFloatRejection("transposed gradient", types));
  }
  ConvolutionSchedule s;
  if (output == b.dataGradientOutput) {
    // gradI = the forward convolution of gradO through the weights (native runs conv2d/conv3dnew
    // on gradO). That convolution solves SAME padding itself, clamped at zero, from the same
    // extents the transposed padding was solved from.
    ConvolutionContract forward = c;
    if (forward.padMode == ConvPadMode::SAME)
      for (int d = 0; d < kConvMaxSpatialDims; ++d)
        if (forward.padBefore[d] < 0) forward.padBefore[d] = 0;
    s = forwardScheduleOf(forward, false, shapeOf(b.gradient), shapeOf(b.weights), outputs[static_cast<size_t>(output)],
                          {}, type, type, DataType::UNKNOWN, type);
    s.leftOperand = b.gradient;
    s.rightOperand = b.weights;
    s.macOnly = true;
  } else {
    ConvolutionView v;
    v.data = b.gradient;
    v.weights = b.weights;
    v.upstream = b.data;
    v.dataShape = shapeOf(b.gradient);
    v.weightShape = shapeOf(b.weights);
    v.upstreamShape = shapeOf(b.data);
    if (output == b.weightGradientOutput) {
      s = viewScheduleOf(c, false, ViewForm::WEIGHTS, v, outputs[static_cast<size_t>(output)], type, -1, {});
      // x is this form's upstream side, the right stream: read at its own type and widened.
      if (s.ok()) s.weightType = dataType;
    } else if (output == b.biasGradientOutput)
      s = viewScheduleOf(c, false, ViewForm::DATA_CHANNEL_SUM, v, outputs[static_cast<size_t>(output)], type, -1, {});
    else
      return reject("output " + std::to_string(output) + " is none of the transposed convolution's gradient outputs");
  }
  s.output = output;
  return s;
}

ConvolutionSchedule temporalConvolutionScheduleOf(const ConvolutionContract& c, int output,
                                                  const std::vector<std::vector<LongType>>& inputs,
                                                  const std::vector<DataType>& inputTypes,
                                                  const std::vector<std::vector<LongType>>& outputs,
                                                  const std::vector<DataType>& outputTypes) {
  ConvolutionSchedule s;
  s.expansion = c.expansion;
  auto reject = [&](const std::string& reason) {
    s.rejection = reason;
    return s;
  };

  // 1. the contract and the slot's operands
  if (!c.supported()) return reject(c.reason);
  if (!c.temporalHistory) return reject("only a causal convolution has a carried-input schedule");
  const ConvolutionBindings& b = c.bindings;
  if (!b.supported()) return reject(b.reason);
  if (inputs.size() != inputTypes.size() || outputs.size() != outputTypes.size())
    return reject("temporal convolution operand shapes and types do not pair up");
  const auto isInput = [&](int i) { return i >= 0 && static_cast<size_t>(i) < inputs.size(); };
  const auto isOutput = [&](int i) { return i >= 0 && static_cast<size_t>(i) < outputs.size(); };
  if (!isInput(b.data) || !isInput(b.weights) || (b.bias >= 0 && !isInput(b.bias)) ||
      (b.history >= 0 && !isInput(b.history)) || (b.length >= 0 && !isInput(b.length)) || !isOutput(0) ||
      (b.historyOutput >= 0 && !isOutput(b.historyOutput)) || (c.prefixCapture && !isOutput(b.prefixOutput)))
    return reject("the temporal convolution's data, weights, bias, history, length, state or snapshot names no slot "
                  "operand");
  if (output == 0) s.carry = ConvolutionCarry::OUTPUT;
  else if (output == b.historyOutput) s.carry = ConvolutionCarry::STATE;
  else if (c.prefixCapture && output == b.prefixOutput) s.carry = ConvolutionCarry::PREFIX;
  else return reject("output " + std::to_string(output) + " is none of the temporal convolution's outputs");
  const bool fold = s.carry == ConvolutionCarry::OUTPUT;

  // 2. geometry: x [B,L,D]; weights [D,K] / [K,D]; bias [D]; history [B,D,K-1]; actualLen a rank-0 INT64 scalar
  const std::vector<LongType>& x = inputs[static_cast<size_t>(b.data)];
  const std::vector<LongType>& w = inputs[static_cast<size_t>(b.weights)];
  if (x.size() != 3 || w.size() != 2) return reject("temporal convolution needs [B,L,D] data and rank-2 weights");
  const LongType batch = x[0], steps = x[1], channels = x[2], kernel = c.kernel[0], dilation = c.dilation[0];
  // A zero-length sequence (L == 0) is declined, so native runs it: the STATE output of such a call is the history
  // carried through unchanged and the PREFIX output depends on actualLen, and neither path is stated by the carried
  // program yet (a decline, never a wrong value; admitting it needs those two contracts read from native).
  if (batch <= 0 || steps <= 0 || channels <= 0 || kernel <= 0 || dilation <= 0)
    return reject("temporal convolution has an empty operand");
  const LongType stateLen = (kernel - 1) * dilation;
  const std::vector<LongType> weightShape =
      c.wFormat == 0 ? std::vector<LongType>{channels, kernel} : std::vector<LongType>{kernel, channels};
  if (w != weightShape)
    return reject("temporal convolution weights do not have the [D,K] / [K,D] shape its wFormat gives");
  const std::vector<LongType> stateShape{batch, channels, stateLen};
  const std::vector<LongType> biasShape{channels};
  if (b.bias >= 0) {
    if (inputs[static_cast<size_t>(b.bias)] != biasShape)
      return reject("a temporal convolution bias holds one element per channel (" + std::to_string(channels) + ")");
    if (inputTypes[static_cast<size_t>(b.bias)] != inputTypes[static_cast<size_t>(b.data)])
      return reject("a temporal convolution bias must have its data's dtype (native requires it), got " +
                    DataTypeUtils::asString(inputTypes[static_cast<size_t>(b.bias)]) + " for " +
                    DataTypeUtils::asString(inputTypes[static_cast<size_t>(b.data)]));
  }
  if (b.history >= 0 && inputs[static_cast<size_t>(b.history)] != stateShape)
    return reject("a temporal convolution history is the [B,D,K-1] state an earlier call retained");
  if (b.length >= 0 && (!inputs[static_cast<size_t>(b.length)].empty() ||
                        inputTypes[static_cast<size_t>(b.length)] != DataType::INT64))
    return reject("a temporal convolution's actualLen is a rank-0 INT64 scalar");
  if (outputs[0] != x) return reject("temporal convolution's output must match its data's shape");
  if (outputTypes[0] != c.inputCompute)
    return reject("temporal convolution's output must be its data's floating compute type " +
                  DataTypeUtils::asString(c.inputCompute) + ", got " + DataTypeUtils::asString(outputTypes[0]));
  if (b.historyOutput >= 0 && outputs[static_cast<size_t>(b.historyOutput)] != stateShape)
    return reject("a temporal convolution's retained state is [B,D,K-1]");
  if (b.historyOutput >= 0 && outputTypes[static_cast<size_t>(b.historyOutput)] != c.stateCompute)
    return reject("a temporal convolution's retained state must be its state's floating compute type " +
                  DataTypeUtils::asString(c.stateCompute) + ", got " +
                  DataTypeUtils::asString(outputTypes[static_cast<size_t>(b.historyOutput)]));
  if (c.prefixCapture) {
    const std::vector<LongType>& prefix = outputs[static_cast<size_t>(b.prefixOutput)];
    if (prefix.size() != 4 || prefix[1] != batch || prefix[2] != channels || prefix[3] != stateLen ||
        prefix[0] < steps)
      return reject("a temporal convolution's prefix snapshot is [W,B,D,(K-1)*dilation] with W >= L");
    if (outputTypes[static_cast<size_t>(b.prefixOutput)] != c.stateCompute)
      return reject("a temporal convolution's prefix snapshot must be its state's floating compute type " +
                    DataTypeUtils::asString(c.stateCompute) + ", got " +
                    DataTypeUtils::asString(outputTypes[static_cast<size_t>(b.prefixOutput)]));
  }
  const std::vector<LongType>& written = outputs[static_cast<size_t>(output)];
  LongType elements = 0;
  if (!elementCount(written, elements) || elements == 0)
    return reject("the temporal convolution's output " + std::to_string(output) + " holds no element");

  // 3. streams, dtypes and the one schedule this output is. Every stream is read at its storage; an integer
  // operand is rounded through the compute type native's cast gives it (carriedElement).
  s.spatial = 1;
  s.channelAxis = 2;
  s.macOnly = true;
  s.weighted = fold;
  s.output = output;
  s.positions = elements;
  s.leftOperand = b.data;
  s.rightOperand = fold ? b.weights : -1;
  s.inputType = inputTypes[static_cast<size_t>(b.data)];
  s.weightType = inputTypes[static_cast<size_t>(b.weights)];
  s.outputType = outputTypes[static_cast<size_t>(output)];
  s.inputCompute = c.inputCompute;
  s.weightCompute = c.weightCompute;
  s.accumulator = c.accumulatorType;
  s.epilogue = c.accumulatorType;
  s.hasBias = fold && b.bias >= 0;
  if (s.hasBias) {
    s.biasOperand = b.bias;
    s.biasType = inputTypes[static_cast<size_t>(b.bias)];
  }
  // A history wired with stateLen == 0 (K == 1) holds no element: no window reaches back into it.
  const bool history = b.history >= 0 && stateLen > 0;
  if (history) {
    s.historyOperand = b.history;
    s.historyType = inputTypes[static_cast<size_t>(b.history)];
    s.historyCompute = c.stateCompute;
  }
  // A 64-bit integer stream cast through a floating compute type that is not the accumulator: the stored value is
  // not exact in the accumulator, so the emitted cast would round twice where native's NDArray::cast rounds once
  // (carriedElementIsSingleRounding). Declined, so native runs it.
  if (!carriedElementIsSingleRounding(s.inputType, s.inputCompute, s.accumulator))
    return reject("the data stream " + DataTypeUtils::asString(s.inputType) + " rounds through " +
                  DataTypeUtils::asString(s.inputCompute) + " from a " + DataTypeUtils::asString(s.accumulator) +
                  " widening that is not exact: the cast would round twice");
  if (fold && !carriedElementIsSingleRounding(s.weightType, s.weightCompute, s.accumulator))
    return reject("the weights stream " + DataTypeUtils::asString(s.weightType) + " rounds through " +
                  DataTypeUtils::asString(s.weightCompute) + " from a " + DataTypeUtils::asString(s.accumulator) +
                  " widening that is not exact: the cast would round twice");
  if (history && !carriedElementIsSingleRounding(s.historyType, s.historyCompute, s.accumulator))
    return reject("the history stream " + DataTypeUtils::asString(s.historyType) + " rounds through " +
                  DataTypeUtils::asString(s.historyCompute) + " from a " + DataTypeUtils::asString(s.accumulator) +
                  " widening that is not exact: the cast would round twice");
  if (!fold && b.length >= 0) {
    s.lengthOperand = b.length;
    s.lengthType = DataType::INT64;
  }
  const bool hasLength = !fold && b.length >= 0;
  if (fold) s.activation = c.epilogue;

  // The window coordinate every source address reads (the `src` of ConvolutionCarry's contract), over the written
  // output's own position: OUTPUT [B,L,D] at lag round k reads t - k; STATE [B,D,K-1] reads effLen - (K-1) + j;
  // PREFIX [W,B,D,K-1] reads (w+1) - (K-1) + j and covers the slots w < effLen. effLen is the clamped actualLen the
  // address graphs read from input 1 (L when no actualLen operand is wired).
  struct Window {
    Expr batch, channel, source, covered;
  };
  const auto windowOf = [&](ExprGraph& g) -> Window {
    const Expr position = g.input(0);
    const Expr k = g.input(1);
    const std::vector<Expr> at = coordinatesOf(g, position, written);
    const Expr always = eq(g.c(0.0), g.c(0.0));
    if (fold) return {at[0], at[2], at[1] - k * static_cast<double>(dilation), always};
    // effLen = clamp(actualLen, 0, L): a comparison-and-select chain, the vocabulary every address graph uses.
    Expr length = g.c(static_cast<double>(steps));
    if (hasLength) {
      const Expr atMost = select(k > static_cast<double>(steps), g.c(static_cast<double>(steps)), k);
      length = select(atMost < 0.0, g.c(0.0), atMost);
    }
    if (s.carry == ConvolutionCarry::STATE)
      return {at[0], at[1], length - static_cast<double>(stateLen) + at[2], always};
    const Expr consumed = at[0] + 1.0;
    return {at[1], at[2], consumed - static_cast<double>(stateLen) + at[3], consumed <= length};
  };

  // (position, k) -> (safe data flat position, in-range[, covered by actualLen])
  {
    ExprGraph& g = s.inputAddress;
    const Window window = windowOf(g);
    const Expr inside = logicalAnd(window.covered, window.source >= 0.0);
    g.setRoot(select(inside, flatOf(g, {window.batch, window.source, window.channel}, x), g.c(0.0)));
    g.addOutput(inside);
    if (s.carry == ConvolutionCarry::PREFIX) g.addOutput(window.covered);
  }

  // (position, k) -> (safe history flat position, in-range): the retained state at stateLen + src, for the lags
  // that reach back before this call's first row.
  if (history) {
    ExprGraph& g = s.historyAddress;
    const Window window = windowOf(g);
    const Expr slot = window.source + static_cast<double>(stateLen);
    const Expr inside = logicalAnd(window.covered, logicalAnd(window.source < 0.0, slot >= 0.0));
    g.setRoot(select(inside, flatOf(g, {window.batch, window.channel, slot}, stateShape), g.c(0.0)));
    g.addOutput(inside);
  }

  if (fold) {
    s.rounds = kernel;
    // (position, k) -> weight flat position: lag k multiplies w[d, K-1-k], the newest input the last tap.
    {
      ExprGraph& g = s.weightAddress;
      const std::vector<Expr> at = coordinatesOf(g, g.input(0), written);
      const Expr tap = g.c(static_cast<double>(kernel - 1)) - g.input(1);
      g.setRoot(c.wFormat == 0 ? flatOf(g, {at[2], tap}, weightShape) : flatOf(g, {tap, at[2]}, weightShape));
    }
    if (s.hasBias) {
      ExprGraph& g = s.biasAddress;
      g.setRoot(coordinatesOf(g, g.input(0), written)[2]);
    }
    // Native's `sum = reproducible::add(sum, reproducible::multiply(w, x))`: the product rounds before it adds,
    // never an FMA. The bias add is one more rounded add in the accumulator.
    s.fold = exprGraphOf([](ExprGraph& g) { return materializedSum(g.input(2), g.input(0) * g.input(1)); });
    s.add = exprGraphOf([](ExprGraph& g) { return g.input(0) + g.input(1); });
  }
  return s;
}

}  // namespace kernelspec
}  // namespace sd
