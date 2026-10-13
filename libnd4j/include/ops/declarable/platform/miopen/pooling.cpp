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
// MIOpen 2-D/3-D max and average pooling (forward and backward) for ZLUDA AMD.
//
// Native semantics reproduced here (helpers/cuda/convolutions_pooling{2d,2dBP,3d}.cu):
//  - window o covers input positions [o*s - p, o*s - p + k) clipped to [0, in);
//    padding never contributes a value;
//  - max: maximum of the real elements; backward routes gradO to that element;
//  - avg, extraParam0 == 0: divide by the count of real elements
//    (MIOpen miopenPoolingAverage), extraParam0 == 1: divide by the kernel
//    volume (miopenPoolingAverageInclusive).
// MIOpen pools over a symmetrically padded input and derives its output extent
// as floor((in + 2p - k) / s) + 1, so the CHECK only admits geometries whose
// allocated output extent equals that value. With 0 <= p < k this keeps every
// window starting inside the input and ending inside in + p, which makes the
// clipped real-element windows and both divisors identical to native.
//

#include <system/common.h>

#if defined(HAVE_MIOPEN)

#include "miopenUtils.h"
#include <ops/declarable/helpers/convolutions.h>

namespace sd {
namespace ops {
namespace platforms {

namespace {

struct MIOpenPoolingArgs {
  int spatialDims = 2;
  LongType kernel[3] = {1, 1, 1};
  LongType stride[3] = {1, 1, 1};
  LongType pad[3] = {0, 0, 0};
  LongType dilation[3] = {1, 1, 1};
  bool isSame = false;
  LongType extraParam0 = 0;
  bool channelsFirst = true;
};

// IArgs, 2-D: kH, kW, sH, sW, pH, pW, dH, dW, isSame, extraParam0, isNHWC
//        3-D: kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW, isSame, extraParam0, isNDHWC
// The minimum counts are the arguments the native op reads unconditionally.
static bool readPoolingArgs(graph::Context& block, const int spatialDims, const bool isAvg,
                            MIOpenPoolingArgs& args) {
  auto iArgs = block.getIArguments();
  const size_t n = static_cast<size_t>(spatialDims);
  const size_t required = spatialDims == 2 ? (isAvg ? 10 : 9) : (isAvg ? 14 : 13);
  if (iArgs->size() < required) return false;
  args.spatialDims = spatialDims;
  for (size_t i = 0; i < n; ++i) {
    args.kernel[i] = iArgs->at(i);
    args.stride[i] = iArgs->at(n + i);
    args.pad[i] = iArgs->at(2 * n + i);
    args.dilation[i] = iArgs->at(3 * n + i);
  }
  args.isSame = iArgs->at(4 * n) != 0;
  args.extraParam0 = iArgs->size() > 4 * n + 1 ? iArgs->at(4 * n + 1) : 0;
  args.channelsFirst = iArgs->size() > 4 * n + 2 ? !iArgs->at(4 * n + 2) : true;
  return true;
}

static void spatialExtents(NDArray* array, const MIOpenPoolingArgs& args, LongType* extents) {
  const int first = args.channelsFirst ? 2 : 1;
  for (int i = 0; i < args.spatialDims; ++i) extents[i] = array->sizeAt(first + i);
}

static LongType channelsOf(NDArray* array, const MIOpenPoolingArgs& args) {
  return array->sizeAt(args.channelsFirst ? 1 : array->rankOf() - 1);
}

// SAME padding exactly as the native op derives it (calcPadding2D/3D with the
// allocated output extents; dilation is 1 whenever the helper is admitted).
static void resolvePadding(MIOpenPoolingArgs& args, const LongType* in, const LongType* out) {
  if (!args.isSame) return;
  if (args.spatialDims == 2) {
    ConvolutionUtils::calcPadding2D(args.pad[0], args.pad[1], out[0], out[1], in[0], in[1], args.kernel[0],
                                    args.kernel[1], args.stride[0], args.stride[1], args.dilation[0],
                                    args.dilation[1]);
  } else {
    ConvolutionUtils::calcPadding3D(args.pad[0], args.pad[1], args.pad[2], out[0], out[1], out[2], in[0], in[1],
                                    in[2], args.kernel[0], args.kernel[1], args.kernel[2], args.stride[0],
                                    args.stride[1], args.stride[2], args.dilation[0], args.dilation[1],
                                    args.dilation[2]);
  }
}

static bool windowsMatchMIOpen(const MIOpenPoolingArgs& args, const LongType* in, const LongType* out) {
  for (int i = 0; i < args.spatialDims; ++i) {
    const LongType k = args.kernel[i], s = args.stride[i], p = args.pad[i];
    if (k < 1 || s < 1 || args.dilation[i] != 1) return false;
    if (!miopenFitsInt(k) || !miopenFitsInt(s) || !miopenFitsInt(p)) return false;
    // MIOpen pads symmetrically; a window may not lie entirely in padding
    if (p < 0 || p >= k) return false;
    const LongType span = in[i] + 2 * p - k;
    if (span < 0 || span / s + 1 != out[i]) return false;
  }
  return true;
}

static bool windowsOverlap(const MIOpenPoolingArgs& args) {
  for (int i = 0; i < args.spatialDims; ++i)
    if (args.stride[i] < args.kernel[i]) return true;
  return false;
}

// output is the forward output (forward) or gradO (backward); gradI is null
// for the forward pass.
static bool poolingUsable(const char* name, graph::Context& block, const int spatialDims, const bool isAvg,
                          NDArray* input, NDArray* output, NDArray* gradI) {
  Requirements req(name);
  MIOpenPoolingArgs args;
  if (!req.expectTrue(makeInfoVariable(readPoolingArgs(block, spatialDims, isAvg, args), "IARGS_PRESENT"),
                      "pooling needs kernel/stride/padding/dilation/mode arguments"))
    return false;

  const int rank = spatialDims + 2;
  if (!(req.expectEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT0), rank) &&
        req.expectEq(makeInfoVariable(output->rankOf(), "rank of output/gradO"), rank) &&
        req.expectTrue(makeInfoVariable(gradI == nullptr || gradI->rankOf() == rank, "rank of gradI"))))
    return false;

  if (!req.expectTrue(makeInfoVariable(miopenArrayAddressable(input) && miopenArrayAddressable(output) &&
                                           miopenArrayAddressable(gradI),
                                       "NON_EMPTY_INT_ADDRESSABLE")))
    return false;

  // dtypes. Max pooling selects an element, so FLOAT32 and HALF are exact;
  // the backward pass sums gradients only where windows overlap, and HALF is
  // admitted only without overlap because native accumulates HALF atomically
  // in HALF while MIOpen accumulates in float. Native average pooling
  // accumulates in the storage type, MIOpen in float: only FLOAT32 shares
  // the accumulator. BFLOAT16 and DOUBLE are not admitted.
  const DataType type = input->dataType();
  const bool backward = gradI != nullptr;
  bool typeOk;
  if (isAvg)
    typeOk = type == FLOAT32;
  else if (backward)
    typeOk = type == FLOAT32 || (type == HALF && !windowsOverlap(args));
  else
    typeOk = type == FLOAT32 || type == HALF;
  req.expectTrue(makeInfoVariable(typeOk, TYPE_MSG_INPUT0), "MIOpen pooling dtype contract") &&
      req.expectEq(makeInfoVariable(output->dataType(), "type of output/gradO"),
                   makeInfoVariable(type, TYPE_MSG_INPUT0)) &&
      req.expectTrue(makeInfoVariable(gradI == nullptr || gradI->dataType() == type, "type of gradI"));

  // the native average divisor modes MIOpen has (other values change the
  // native divisor per pass and direction)
  req.expectTrue(makeInfoVariable(!isAvg || args.extraParam0 == 0 || args.extraParam0 == 1,
                                  "AVG_DIVISOR_MODE_0_OR_1"));

  if (!req) return false;

  // N and C must agree; gradI must have the input's shape
  req.expectEq(makeInfoVariable(output->sizeAt(0), "batch of output/gradO"),
               makeInfoVariable(input->sizeAt(0), "batch of input")) &&
      req.expectEq(makeInfoVariable(channelsOf(output, args), "channels of output/gradO"),
                   makeInfoVariable(channelsOf(input, args), "channels of input")) &&
      req.expectTrue(makeInfoVariable(gradI == nullptr || gradI->isSameShape(input), "SHAPE_GRADI_EQ_INPUT"));
  if (!req) return false;

  LongType in[3], out[3];
  spatialExtents(input, args, in);
  spatialExtents(output, args, out);
  for (int i = 0; i < spatialDims; ++i)
    if (args.dilation[i] != 1) {
      req.expectTrue(makeInfoVariable(false, "DILATION_IS_1"), "MIOpen pooling has no dilation");
      return false;
    }
  resolvePadding(args, in, out);
  req.expectTrue(makeInfoVariable(windowsMatchMIOpen(args, in, out), "SYMMETRIC_WINDOWS_MATCH_OUTPUT"),
                 "0 <= pad < kernel and out == floor((in + 2 * pad - kernel) / stride) + 1 in every dimension");
  req.logTheSuccess();
  return req;
}

static miopen_bridge::PoolingND poolingDescriptor(const MIOpenPoolingArgs& args, const bool isAvg) {
  miopen_bridge::PoolingND pooling{};
  pooling.mode = !isAvg ? miopen_bridge::PoolingMode::MAX
                        : (args.extraParam0 == 1 ? miopen_bridge::PoolingMode::AVERAGE_INCLUDE_PADDING
                                                 : miopen_bridge::PoolingMode::AVERAGE_EXCLUDE_PADDING);
  pooling.spatialDims = args.spatialDims;
  for (int i = 0; i < args.spatialDims; ++i) {
    pooling.kernel[i] = static_cast<int>(args.kernel[i]);
    pooling.pads[i] = static_cast<int>(args.pad[i]);
    pooling.strides[i] = static_cast<int>(args.stride[i]);
  }
  return pooling;
}

static void poolingForwardMIOpen(graph::Context& block, const int spatialDims, const bool isAvg, NDArray* input,
                                 NDArray* output, const char* operation) {
  using Access = MIOpenOperand::Access;
  MIOpenPoolingArgs args;
  if (!readPoolingArgs(block, spatialDims, isAvg, args)) THROW_EXCEPTION("MIOpen pooling: missing arguments");
  LongType in[3], out[3];
  spatialExtents(input, args, in);
  spatialExtents(output, args, out);
  resolvePadding(args, in, out);
  const auto pooling = poolingDescriptor(args, isAvg);

  auto context = block.launchContext();
  const auto order = miopenChannelsFirstOrder(input->rankOf(), args.channelsFirst);
  NDArray::prepareSpecialUse({output}, {input});
  MIOpenOperand x(input, order, Access::READ);
  MIOpenOperand y(output, order, Access::WRITE);
  const auto inputTensor = x.tensor();
  const auto outputTensor = y.tensor();

  checkMIOpenBridge(miopen_bridge::poolingForward(context->getDeviceID(), miopenOpStream(context), inputTensor,
                                                  outputTensor, pooling, x.buffer(), y.buffer()),
                    operation);
  y.markWritten();
  NDArray::registerSpecialUse({output}, {input});
  y.writeBack();
}

static void poolingBackwardMIOpen(graph::Context& block, const int spatialDims, const bool isAvg, NDArray* input,
                                  NDArray* gradO, NDArray* gradI, const char* operation) {
  using Access = MIOpenOperand::Access;
  MIOpenPoolingArgs args;
  if (!readPoolingArgs(block, spatialDims, isAvg, args)) THROW_EXCEPTION("MIOpen pooling: missing arguments");
  LongType in[3], out[3];
  spatialExtents(input, args, in);
  spatialExtents(gradO, args, out);
  resolvePadding(args, in, out);
  const auto pooling = poolingDescriptor(args, isAvg);

  auto context = block.launchContext();
  const auto order = miopenChannelsFirstOrder(input->rankOf(), args.channelsFirst);
  NDArray::prepareSpecialUse({gradI}, {input, gradO});
  MIOpenOperand x(input, order, Access::READ);
  MIOpenOperand dy(gradO, order, Access::READ);
  // gradI arrives nullified (as native); a staged gradI starts zeroed too
  MIOpenOperand dx(gradI, order, Access::WRITE_ZEROED);
  const auto inputTensor = x.tensor();
  const auto outputTensor = dy.tensor();

  checkMIOpenBridge(miopen_bridge::poolingBackward(context->getDeviceID(), miopenOpStream(context), inputTensor,
                                                   outputTensor, pooling, x.buffer(), dy.buffer(), dx.buffer()),
                    operation);
  dx.markWritten();
  NDArray::registerSpecialUse({gradI}, {input, gradO});
  dx.writeBack();
}

}  // namespace

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(avgpool2d, ENGINE_ZLUDA_AMD) {
  poolingForwardMIOpen(block, 2, true, INPUT_VARIABLE(0), OUTPUT_VARIABLE(0), "avgpool2d poolingForward");
  return Status::OK;
}

PLATFORM_CHECK(avgpool2d, ENGINE_ZLUDA_AMD) {
  return poolingUsable("MIOPEN AVGPOOL2D OP", block, 2, true, INPUT_VARIABLE(0), OUTPUT_VARIABLE(0), nullptr);
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(avgpool2d_bp, ENGINE_ZLUDA_AMD) {
  poolingBackwardMIOpen(block, 2, true, INPUT_VARIABLE(0), INPUT_VARIABLE(1), OUTPUT_NULLIFIED(0),
                        "avgpool2d_bp poolingBackward");
  return Status::OK;
}

PLATFORM_CHECK(avgpool2d_bp, ENGINE_ZLUDA_AMD) {
  return poolingUsable("MIOPEN AVGPOOL2D_BP OP", block, 2, true, INPUT_VARIABLE(0), INPUT_VARIABLE(1),
                       OUTPUT_VARIABLE(0));
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(maxpool2d, ENGINE_ZLUDA_AMD) {
  poolingForwardMIOpen(block, 2, false, INPUT_VARIABLE(0), OUTPUT_VARIABLE(0), "maxpool2d poolingForward");
  return Status::OK;
}

PLATFORM_CHECK(maxpool2d, ENGINE_ZLUDA_AMD) {
  return poolingUsable("MIOPEN MAXPOOL2D OP", block, 2, false, INPUT_VARIABLE(0), OUTPUT_VARIABLE(0), nullptr);
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(maxpool2d_bp, ENGINE_ZLUDA_AMD) {
  poolingBackwardMIOpen(block, 2, false, INPUT_VARIABLE(0), INPUT_VARIABLE(1), OUTPUT_NULLIFIED(0),
                        "maxpool2d_bp poolingBackward");
  return Status::OK;
}

PLATFORM_CHECK(maxpool2d_bp, ENGINE_ZLUDA_AMD) {
  return poolingUsable("MIOPEN MAXPOOL2D_BP OP", block, 2, false, INPUT_VARIABLE(0), INPUT_VARIABLE(1),
                       OUTPUT_VARIABLE(0));
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(avgpool3dnew, ENGINE_ZLUDA_AMD) {
  poolingForwardMIOpen(block, 3, true, INPUT_VARIABLE(0), OUTPUT_VARIABLE(0), "avgpool3dnew poolingForward");
  return Status::OK;
}

PLATFORM_CHECK(avgpool3dnew, ENGINE_ZLUDA_AMD) {
  return poolingUsable("MIOPEN AVGPOOL3DNEW OP", block, 3, true, INPUT_VARIABLE(0), OUTPUT_VARIABLE(0), nullptr);
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(avgpool3dnew_bp, ENGINE_ZLUDA_AMD) {
  poolingBackwardMIOpen(block, 3, true, INPUT_VARIABLE(0), INPUT_VARIABLE(1), OUTPUT_NULLIFIED(0),
                        "avgpool3dnew_bp poolingBackward");
  return Status::OK;
}

PLATFORM_CHECK(avgpool3dnew_bp, ENGINE_ZLUDA_AMD) {
  return poolingUsable("MIOPEN AVGPOOL3DNEW_BP OP", block, 3, true, INPUT_VARIABLE(0), INPUT_VARIABLE(1),
                       OUTPUT_VARIABLE(0));
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(maxpool3dnew, ENGINE_ZLUDA_AMD) {
  poolingForwardMIOpen(block, 3, false, INPUT_VARIABLE(0), OUTPUT_VARIABLE(0), "maxpool3dnew poolingForward");
  return Status::OK;
}

PLATFORM_CHECK(maxpool3dnew, ENGINE_ZLUDA_AMD) {
  return poolingUsable("MIOPEN MAXPOOL3DNEW OP", block, 3, false, INPUT_VARIABLE(0), OUTPUT_VARIABLE(0), nullptr);
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(maxpool3dnew_bp, ENGINE_ZLUDA_AMD) {
  poolingBackwardMIOpen(block, 3, false, INPUT_VARIABLE(0), INPUT_VARIABLE(1), OUTPUT_NULLIFIED(0),
                        "maxpool3dnew_bp poolingBackward");
  return Status::OK;
}

PLATFORM_CHECK(maxpool3dnew_bp, ENGINE_ZLUDA_AMD) {
  return poolingUsable("MIOPEN MAXPOOL3DNEW_BP OP", block, 3, false, INPUT_VARIABLE(0), INPUT_VARIABLE(1),
                       OUTPUT_VARIABLE(0));
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // HAVE_MIOPEN
