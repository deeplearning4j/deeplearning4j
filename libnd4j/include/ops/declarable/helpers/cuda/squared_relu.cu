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
// Squared ReLU CUDA implementation
// Forward:  out = max(0, x)^2
// Backward: dIn = x > 0 ? dOut * 2 * x : 0
//

#include <cuda_runtime.h>
#include <helpers/DebugHelper.h>
#include <helpers/shape.h>
#include <array/NDArray.h>
#include <execution/cuda/LaunchDims.h>
#include <types/float16.h>
#include <ops/declarable/helpers/cuda/elementwise_grad.cuh>
#include <ops/declarable/helpers/squared_relu.h>

#if NOT_EXCLUDED(OP_squared_relu)
namespace sd {
namespace ops {
namespace helpers {

///////////////////////////////////////////////////////////////////////////////
// Forward kernel: out = max(0, x)^2
// The op is in-place capable, so input and output may alias: no restrict qualifiers.
///////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void squaredReluKernel(const T* input, const LongType* xShapeInfo, T* output, const LongType* zShapeInfo) {
  const auto xRank = shape::rank(xShapeInfo);
  const auto xShape = shape::shapeOf(xShapeInfo);
  const auto xStrides = shape::stride(xShapeInfo);
  const auto zRank = shape::rank(zShapeInfo);
  const auto zShape = shape::shapeOf(zShapeInfo);
  const auto zStrides = shape::stride(zShapeInfo);
  const auto length = shape::length(xShapeInfo);
  const LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;

  for (LongType linearIndex = start; linearIndex < length; linearIndex += step) {
    LongType coords[SD_MAX_RANK];
    LongType xOffset = 0;
    LongType zOffset = 0;

    INDEX2COORDS(linearIndex, xRank, xShape, coords);
    COORDS2INDEX(xRank, xStrides, coords, xOffset);

    INDEX2COORDS(linearIndex, zRank, zShape, coords);
    COORDS2INDEX(zRank, zStrides, coords, zOffset);

    T val = input[xOffset];
    T relu = val > static_cast<T>(0) ? val : static_cast<T>(0);
    output[zOffset] = relu * relu;
  }
}

// The CPU lambda body (cpu/squared_relu.cpp): a select, so x <= 0 or NaN gives +0 whatever dOut holds.
template <typename T>
struct SquaredReluGrad {
  SD_DEVICE SD_INLINE T operator()(T val, T gradOut) const {
    return val > static_cast<T>(0) ? gradOut * static_cast<T>(2) * val : static_cast<T>(0);
  }
};

///////////////////////////////////////////////////////////////////////////////
// Forward launcher (typed)
///////////////////////////////////////////////////////////////////////////////
template <typename T>
static void squaredRelu_(LaunchContext* context, NDArray* input, NDArray* output) {
  if (input->dataType() != output->dataType() || input->lengthOf() != output->lengthOf()) {
    THROW_EXCEPTION("squared_relu: output must have the input's data type and length");
  }
  if (input->lengthOf() == 0) return;
  const auto dims = validatedLaunchDims(context, "squared_relu", "squared_relu");
  auto stream = context->getCudaStream();
  NDArray::prepareSpecialUse({output}, {input});
  squaredReluKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(
      static_cast<const T*>(input->specialBuffer()), input->specialShapeInfo(), static_cast<T*>(output->specialBuffer()),
      output->specialShapeInfo());
  DebugHelper::checkErrorCode(stream, "squared_relu");
  NDArray::registerSpecialUse({output}, {input});
}

///////////////////////////////////////////////////////////////////////////////
// Backward launcher (typed)
///////////////////////////////////////////////////////////////////////////////
template <typename T>
static void squaredReluBp_(LaunchContext* context, NDArray* input, NDArray* dLdO, NDArray* dLdI) {
  elementwiseGrad<T>(context, input, dLdO, dLdI, SquaredReluGrad<T>{}, "squared_relu_bp");
}

///////////////////////////////////////////////////////////////////////////////
// Public interface -- forward
///////////////////////////////////////////////////////////////////////////////
void squaredRelu(LaunchContext* context, NDArray* input, NDArray* output) {
  BUILD_SINGLE_SELECTOR(input->dataType(), squaredRelu_, (context, input, output), SD_FLOAT_TYPES);
}

///////////////////////////////////////////////////////////////////////////////
// Public interface -- backward
///////////////////////////////////////////////////////////////////////////////
void squaredReluBp(LaunchContext* context, NDArray* input, NDArray* dLdO, NDArray* dLdI) {
  BUILD_SINGLE_SELECTOR(input->dataType(), squaredReluBp_, (context, input, dLdO, dLdI), SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
