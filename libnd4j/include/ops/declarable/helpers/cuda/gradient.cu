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
//  @author sgazeos@gmail.com
//
#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/axis.h>
#include <ops/declarable/helpers/cuda/elementwise_grad.cuh>
#include <ops/declarable/helpers/gradient.h>
#include <system/op_boilerplate.h>

namespace sd {
namespace ops {
namespace helpers {

///////////////////////////////////////////////////////////////////////////////
// One grid-stride pass: out[i] = x[i] - y[i] * weight, the arithmetic of cpu/gradient.cpp's LAMBDA_TT
// (`_x - (_y * weight)`, weight a double). The widened operands, the product and the difference are double and the
// output narrows once to T. Each operand is addressed through its own logical coordinates and strides, so views,
// F-order and offset buffers are handled. Each element is read before its own output element is written, so the
// output may be the input array (in place). No pointer is restrict-qualified.
///////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void applyGradientDescentKernel(const T* x, const LongType* xShapeInfo, const T* y,
                                          const LongType* yShapeInfo, T* z, const LongType* zShapeInfo,
                                          const double weight) {
  const auto xRank = shape::rank(xShapeInfo);
  const auto xShape = shape::shapeOf(xShapeInfo);
  const auto xStride = shape::stride(xShapeInfo);
  const auto yRank = shape::rank(yShapeInfo);
  const auto yShape = shape::shapeOf(yShapeInfo);
  const auto yStride = shape::stride(yShapeInfo);
  const auto zRank = shape::rank(zShapeInfo);
  const auto zShape = shape::shapeOf(zShapeInfo);
  const auto zStride = shape::stride(zShapeInfo);
  const auto length = shape::length(xShapeInfo);
  const LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;

  for (LongType linearIndex = start; linearIndex < length; linearIndex += step) {
    LongType coords[SD_MAX_RANK] = {};
    LongType xOffset = 0;
    LongType yOffset = 0;
    LongType zOffset = 0;

    INDEX2COORDS(linearIndex, xRank, xShape, coords);
    COORDS2INDEX(xRank, xStride, coords, xOffset);
    INDEX2COORDS(linearIndex, yRank, yShape, coords);
    COORDS2INDEX(yRank, yStride, coords, yOffset);
    INDEX2COORDS(linearIndex, zRank, zShape, coords);
    COORDS2INDEX(zRank, zStride, coords, zOffset);

    z[zOffset] = static_cast<T>(static_cast<double>(x[xOffset]) - static_cast<double>(y[yOffset]) * weight);
  }
}

///////////------------------------------------------------------------------------------------------------------------
// Typed launcher: validates the operand contract, then launches on the context stream. No temporary device
// allocation is made, so the call is stream-ordered and capturable.
///////////------------------------------------------------------------------------------------------------------------
template <typename T>
static void applyGradientDescent_(LaunchContext* context, NDArray* input, NDArray* step, double weight,
                                  NDArray* output) {
  if (input->dataType() != step->dataType() || input->dataType() != output->dataType()) {
    THROW_EXCEPTION("apply_sgd: input, gradient and output must have the same data type");
  }
  if (step->lengthOf() != input->lengthOf() || output->lengthOf() != input->lengthOf()) {
    THROW_EXCEPTION("apply_sgd: gradient and output must have the input's length");
  }
  if (input->lengthOf() == 0) return;

  const auto dims = validatedLaunchDims(context, "pairwiseTransforms", "apply_sgd");
  auto stream = context->getCudaStream();
  NDArray::prepareSpecialUse({output}, {input, step});
  applyGradientDescentKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(
      static_cast<const T*>(input->specialBuffer()), input->specialShapeInfo(),
      static_cast<const T*>(step->specialBuffer()), step->specialShapeInfo(),
      static_cast<T*>(output->specialBuffer()), output->specialShapeInfo(), weight);
  DebugHelper::checkErrorCode(stream, "apply_sgd");
  NDArray::registerSpecialUse({output}, {input, step});
}

void applyGradientDescent(LaunchContext* context, NDArray* input, NDArray* step, double weight, NDArray* output) {
  BUILD_SINGLE_SELECTOR(input->dataType(), applyGradientDescent_, (context, input, step, weight, output),
                        SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
