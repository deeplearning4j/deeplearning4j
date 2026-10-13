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
// @author Adam Gibson
//
// cuDNN-based biasadd operation: output = input + bias broadcast along the channel axis (native: channel axis 1 when
// B_ARG(0) is true, else the last axis), as one cuDNN call on the real input/output strides.
//
// No biasadd_bp helper: the former IMPL was gradI.assign(gradO) plus reduceAlongDimension(Sum), i.e. the native
// biasadd_bp body itself with no cuDNN call, so it could never be faster than native.
//

#include "cudnnUtils.h"

#include <system/BackendNamespace.h>

#include <algorithm>
#include <limits>
#include <vector>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

//////////////////////////////////////////////////////////////////////////
// Descriptor axis order: [axis 0, channel axis, remaining axes in order]; for a rank-1 input the only axis is the
// channel. The bias descriptor puts its C elements on the channel position and 1 everywhere else, so cuDNN broadcasts
// it exactly as native addBias does.
static std::vector<int> biasaddAxes(int rank, int channelDim) {
  std::vector<int> axes;
  axes.push_back(0);
  if (channelDim != 0) axes.push_back(channelDim);
  for (int i = 1; i < rank; ++i)
    if (i != channelDim) axes.push_back(i);
  return axes;
}

static void setBiasDescriptor(CudnnTensor& desc, cudnnDataType_t dataType, NDArray* bias, int channelPos,
                              int nbDims) {
  const int numChannels = static_cast<int>(bias->lengthOf());
  const int biasStride = numChannels == 1 ? 1 : static_cast<int>(bias->strideAt(0));
  std::vector<int> dims(static_cast<size_t>(nbDims), 1);
  // unit positions take the extent of the whole bias view as their stride: positive and never aliasing an element
  std::vector<int> strides(static_cast<size_t>(nbDims), numChannels * biasStride);
  dims[channelPos] = numChannels;
  strides[channelPos] = biasStride;
  desc.set(dataType, nbDims, dims.data(), strides.data());
}

static void biasaddCUDNN(const LaunchContext* context, NDArray* input, NDArray* bias, NDArray* output, bool isNCHW) {
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(context->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  const cudnnDataType_t dataType = cudnnDataType(input->dataType());
  const int rank = input->rankOf();
  const int channelDim = isNCHW ? 1 : rank - 1;
  const std::vector<int> axes = biasaddAxes(rank, channelDim);
  const int channelPos = channelDim == 0 ? 0 : 1;
  const int nbDims = std::max(static_cast<int>(axes.size()), 4);

  CudnnTensor xDesc, zDesc, bDesc;
  setCudnnTensorFromArray(xDesc, dataType, *input, axes);
  setCudnnTensorFromArray(zDesc, dataType, *output, axes);
  setBiasDescriptor(bDesc, dataType, bias, channelPos, nbDims);

  // float scaling factors for HALF/FLOAT data, double for DOUBLE data
  static const float one32 = 1.0f, zero32 = 0.0f;
  static const double one64 = 1.0, zero64 = 0.0;
  const bool useDouble = dataType == CUDNN_DATA_DOUBLE;
  const void* one = useDouble ? reinterpret_cast<const void*>(&one64) : reinterpret_cast<const void*>(&one32);
  const void* zero = useDouble ? reinterpret_cast<const void*>(&zero64) : reinterpret_cast<const void*>(&zero32);

  NDArray::prepareSpecialUse({output}, {input, bias});

  if (output->specialBuffer() == input->specialBuffer()) {
    // in place (the CHECK admits aliasing only with identical layouts): output += bias
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnAddTensor),
                            cudnnAddTensor(*handle, one, bDesc, bias->specialBuffer(), one, zDesc,
                                           output->specialBuffer()));
  } else {
    // output = input + bias in one pass: B broadcasts over every non-channel axis, C is written, never read (beta 0)
    OpTensorDesc opDesc;
    opDesc.set(CUDNN_OP_TENSOR_ADD, useDouble ? CUDNN_DATA_DOUBLE : CUDNN_DATA_FLOAT, CUDNN_PROPAGATE_NAN);
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnOpTensor),
                            cudnnOpTensor(*handle, opDesc, one, xDesc, input->specialBuffer(), one, bDesc,
                                          bias->specialBuffer(), zero, zDesc, output->specialBuffer()));
  }

  NDArray::registerSpecialUse({output}, {input, bias});
}

// Op macros below open SD_NS themselves (platform_boilerplate.h) — the
// file-level wrap must end before them or SD_NS nests inside itself.
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(biasadd, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto bias = INPUT_VARIABLE(1);
  auto output = OUTPUT_VARIABLE(0);

  const bool isNCHW = !block.getBArguments()->empty() ? B_ARG(0) : false;

  biasaddCUDNN(block.launchContext(), input, bias, output, isNCHW);

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
// cudnnOpTensor / cudnnAddTensor: one dtype for every operand, at most 5 descriptor dimensions, B dims equal to C's or
// 1, real strides. Aliasing input and output is admitted only as an exact in-place call (same strides and offset).
PLATFORM_CHECK(biasadd, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto bias = INPUT_VARIABLE(1);
  auto output = OUTPUT_VARIABLE(0);

  const bool isNCHW = !block.getBArguments()->empty() ? B_ARG(0) : false;
  const int rank = input->rankOf();
  const int channelDim = isNCHW ? 1 : rank - 1;
  const bool aliased = !input->isEmpty() && !output->isEmpty() && input->specialBuffer() == output->specialBuffer();
  const bool exactAlias = !aliased || (input->offset() == output->offset() && input->isSameShapeStrict(*output));

  Requirements req("CUDNN BIASADD OP");
  req.expectIn(makeInfoVariable(input->dataType(), TYPE_MSG_INPUT0), {HALF, FLOAT32, DOUBLE}) &&
      req.expectEq(makeInfoVariable(input->dataType(), TYPE_MSG_INPUT0),
                   makeInfoVariable(bias->dataType(), TYPE_MSG_INPUT1)) &&
      req.expectEq(makeInfoVariable(input->dataType(), TYPE_MSG_INPUT0),
                   makeInfoVariable(output->dataType(), TYPE_MSG_OUTPUT0)) &&
      req.expectIn(makeInfoVariable(rank, RANK_MSG_INPUT0), {1, 2, 3, 4, 5}) &&
      req.expectLess(makeInfoVariable(channelDim, "channel axis"), makeInfoVariable(rank, RANK_MSG_INPUT0)) &&
      req.expectEq(makeInfoVariable(bias->rankOf(), RANK_MSG_INPUT1), 1) &&
      req.expectEq(makeInfoVariable(bias->sizeAt(0), "bias size"),
                   makeInfoVariable(input->sizeAt(channelDim), "input channel size")) &&
      req.expectTrue(makeInfoVariable(input->isSameShape(output), "SAME_SHAPE_OUTPUT")) &&
      req.expectTrue(makeInfoVariable(cudnnStridesRepresentable(input), "STRIDES_INPUT0")) &&
      req.expectTrue(makeInfoVariable(cudnnStridesRepresentable(bias), "STRIDES_INPUT1")) &&
      req.expectTrue(makeInfoVariable(cudnnStridesRepresentable(output), "STRIDES_OUTPUT0")) &&
      req.expectLessEq(makeInfoVariable(bias->lengthOf() * std::max<LongType>(bias->strideAt(0), 1), "bias extent"),
                       makeInfoVariable(static_cast<LongType>(std::numeric_limits<int>::max()), "INT_MAX")) &&
      req.expectTrue(makeInfoVariable(exactAlias, "EXACT_IN_PLACE"),
                     "an output sharing the input buffer must have the input's offset and strides");

  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
