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
// Created by GS <sgazeos@gmail.com> on 4/6/2018.
//
#include <array/ResultSet.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/StringMovement.h>
#include <ops/declarable/helpers/diag.h>

#include "helpers/DebugHelper.h"

#include <vector>


namespace sd {
namespace ops {
namespace helpers {
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// diag functor cuda kernel
// outputBuffer - output tensor buffer
// outputShape - output tensor shape
// inputBuffer - input tensor buffer - this tensor should be placed on diagonal position of output
// inputShape - input tensor shape
// inputLength - length for input tensor
//
template <typename T>
static SD_KERNEL void diagFunctorKernel(void* outputBuffer, const LongType* outputShape, void const* inputBuffer,
                                        const LongType* inputShape, LongType inputLength) {
  __shared__ T* z;
  __shared__ T const* x;
  __shared__ LongType outputRank, inputRank, outputLength;
  __shared__ const LongType *outputShapePtr, *outputStridePtr;
  __shared__ const LongType *inputShapePtr, *inputStridePtr;

  if (threadIdx.x == 0) {
    z = reinterpret_cast<T*>(outputBuffer);
    x = reinterpret_cast<T const*>(inputBuffer);

    outputRank = shape::rank(outputShape);
    inputRank = shape::rank(inputShape);
    outputLength = shape::length(outputShape);

    outputShapePtr = shape::shapeOf(outputShape);
    outputStridePtr = shape::stride(outputShape);
    inputShapePtr = shape::shapeOf(inputShape);
    inputStridePtr = shape::stride(inputShape);
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;

  LongType zCoords[SD_MAX_RANK];
  LongType xCoords[SD_MAX_RANK];
  LongType zOffset;
  LongType xOffset;

  for (LongType t = tid; t < inputLength; t += step) {
    // Compute coordinates and offsets for output
    INDEX2COORDS(t * (inputLength + 1), outputRank, outputShapePtr, zCoords);
    COORDS2INDEX(outputRank, outputStridePtr, zCoords, zOffset);

    // Compute coordinates and offsets for input
    INDEX2COORDS(t, inputRank, inputShapePtr, xCoords);
    COORDS2INDEX(inputRank, inputStridePtr, xCoords, xOffset);

    // Assign the value to the diagonal position
    z[zOffset] = x[xOffset];
  }
}


////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// diag part functor cuda kernel
// outputBuffer - output tensor buffer - linear sequence of diagonal values
// outputShape - output tensor shape
// inputBuffer - input tensor buffer - this tensor should be placed on diagonal position of output
// inputShape - input tensor shape
// outputLength - given length of output
// inputLength - given length for input tensor
//
template <typename T>
static SD_KERNEL void diagPartFunctorKernel(void* outputBuffer, const LongType* outputShape,
                                            void const* inputBuffer, const LongType* inputShape, LongType outputLength, LongType inputLength) {
  __shared__ T* z;
  __shared__ T const* x;
  __shared__ LongType outputRank, inputRank;
  __shared__ const LongType *outputShapePtr, *outputStridePtr;
  __shared__ const LongType *inputShapePtr, *inputStridePtr;

  if (threadIdx.x == 0) {
    z = reinterpret_cast<T*>(outputBuffer);
    x = reinterpret_cast<T const*>(inputBuffer);

    outputRank = shape::rank(outputShape);
    inputRank = shape::rank(inputShape);

    outputShapePtr = shape::shapeOf(outputShape);
    outputStridePtr = shape::stride(outputShape);
    inputShapePtr = shape::shapeOf(inputShape);
    inputStridePtr = shape::stride(inputShape);
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;

  LongType zCoords[SD_MAX_RANK];
  LongType xCoords[SD_MAX_RANK];
  LongType zOffset;
  LongType xOffset;

  for (LongType t = tid; t < outputLength; t += step) {
    // Output element t is the input's diagonal element t: linear index t * (outputLength + 1) of the input read as the
    // square [outputLength, outputLength] matrix in logical C order. Derived from t on every grid-stride step.
    const LongType inIndex = t * (outputLength + 1);
    if (inIndex >= inputLength) break;

    INDEX2COORDS(t, outputRank, outputShapePtr, zCoords);
    COORDS2INDEX(outputRank, outputStridePtr, zCoords, zOffset);

    INDEX2COORDS(inIndex, inputRank, inputShapePtr, xCoords);
    COORDS2INDEX(inputRank, inputStridePtr, xCoords, xOffset);

    z[zOffset] = x[xOffset];
  }
}

//////////////////////////////////////////////////////////////////////////
// Returns a batched matrix tensor with new batched diagonal values.
// for detailed explanations please take a look on web page:
// https://www.tensorflow.org/api_docs/python/tf/matrix_set_diag
template <typename T>
static void _diagFunctor(LaunchContext* context, NDArray* input, NDArray* output) {
  auto stream = context->getCudaStream();
  auto inputLength = input->isScalar() ? 1 : input->lengthOf();
  dim3 launchDims = getLaunchDims("diagPart");
  // Synchronize output to device too so a host-actual output keeps its off-diagonal zeros/values before diagonal writes.
  NDArray::prepareSpecialUse({output}, {input}, true);
  diagFunctorKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
      output->specialBuffer(), output->specialShapeInfo(), input->specialBuffer(), input->specialShapeInfo(),
      inputLength);
  DebugHelper::checkErrorCode(stream,"diagFunctorKernel failed");
  NDArray::registerSpecialUse({output}, {input});
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// diagFunctor - caller for diag functor processor
void diagFunctor(LaunchContext* context, NDArray* input, NDArray* output) {
  if (input->isS()) {
    const LongType inLen = input->isScalar() ? 1 : input->lengthOf();
    const LongType outLen = output->lengthOf();
    std::vector<sd::strings::SourceElement> map(static_cast<size_t>(outLen));
    for (LongType i = 0; i < inLen; ++i) {
      const LongType outIdx = i * (inLen + 1);
      if (outIdx < outLen) map[static_cast<size_t>(outIdx)] = {0, i};
    }
    sd::strings::writeMapped("diag", {input}, *output, map);
    return;
  }
  auto xType = input->dataType();

  BUILD_SINGLE_SELECTOR(xType, _diagFunctor, (context, input, output), SD_COMMON_TYPES);
}

BUILD_SINGLE_TEMPLATE( void _diagFunctor, (sd::LaunchContext * context, NDArray* input, NDArray* output);
                      , SD_COMMON_TYPES);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// diagPartFunctor - caller for diag part functor kernel
// The element moves in its own type: an FP8 STORAGE_COPY call (ADR-0203 section 6) hands both operands as UINT8 views
// of their own bytes, so they move bit for bit.
template <typename T>
void _diagPartFunctor(LaunchContext* context, NDArray * input, NDArray* output) {
  const LongType outLen = output->lengthOf();
  const LongType inLen = input->isScalar() ? 1 : input->lengthOf();
  if (outLen == 0) return;
  auto stream = context->getCudaStream();

  dim3 launchDims = getLaunchDims("diagPart");
  NDArray::prepareSpecialUse({output}, {input});
  diagPartFunctorKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
      output->specialBuffer(), output->specialShapeInfo(), input->specialBuffer(), input->specialShapeInfo(), outLen,
      inLen);
  DebugHelper::checkErrorCode(stream, "diagPartFunctorKernel failed");
  NDArray::registerSpecialUse({output}, {input});
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// diagPartFunctor - caller for diag part functor processor
void diagPartFunctor(LaunchContext* context, NDArray * input, NDArray* output) {
  if (input->dataType() != output->dataType()) {
    const std::string message = std::string("diag_part: output type ") + DataTypeUtils::asString(output->dataType()) +
                                " differs from input type " + DataTypeUtils::asString(input->dataType());
    THROW_EXCEPTION(message.c_str());
  }
  const LongType outLen = output->lengthOf();
  if (outLen == 0) return;
  if (input->isS()) {
    std::vector<LongType> map(static_cast<size_t>(outLen));
    for (LongType outIndex = 0; outIndex < outLen; ++outIndex)
      map[static_cast<size_t>(outIndex)] = outIndex * (outLen + 1);
    sd::strings::writeMapped("diag_part", *input, *output, map);
    return;
  }
  auto zType = output->dataType();
  BUILD_SINGLE_SELECTOR(zType, _diagPartFunctor, (context, input, output), SD_COMMON_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
