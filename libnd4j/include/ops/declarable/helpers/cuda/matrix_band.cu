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
//  @author George A. Shulinok <sgazeos@gmail.com>
//
#include <execution/KernelStatusRecord.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/ShapeUtils.h>

#include <ops/declarable/helpers/matrix_band.h>

#include <vector>

#include "helpers/DebugHelper.h"

#if NOT_EXCLUDED(OP_matrix_band_part)
namespace sd {
namespace ops {
namespace helpers {
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// matrix band kernel
//
// inputBuffer - buffer of input tensor
// inputShape - shape of input tensor
// outputBuffer - buffer of output tensor
// outputShape - shape of output tensor
// lowerValue, upperValue - the bands given as integer arguments (used when the bound tensor is null)
// lowerBound, upperBound - the bound tensors' element 0 on the device, of dtypes lowerType / upperType, or null
// status - the device's kernel status record when the bounds are tensors, else null
// tadInputOffsets - TAD offsets for input
// tadOutputOffsets - TAD output offsets
// numTads - number of subarrays
//
// Every thread grid-strides over the C-order elements of all matrices, like an
// element-wise kernel, so wide, narrow and batched matrices all keep the whole
// grid busy and adjacent threads touch adjacent columns. The TAD offsets
// locate each matrix; the full arrays' last two strides address its rows and
// columns, so views, F-order and in-place (input == output) take the same path.
//
// Bound tensors are read here on every launch, through their own dtype, so a
// CUDA-graph replay applies the bounds of that replay. Thread 0 of block 0
// records a bound its limit refuses (lower first, as the op's host check); the
// band is still written as given, since a bound above its limit keeps every
// diagonal on its side and indexes nothing.
template <typename T>
static SD_KERNEL void matrixBandKernel(const void* inputBuffer, const LongType* inputShape, void* outputBuffer,
                                       const LongType* outputShape, LongType lowerValue, LongType upperValue,
                                       const void* lowerBound, DataType lowerType, const void* upperBound,
                                       DataType upperType, int32_t* status, const LongType* tadInputOffsets,
                                       const LongType* tadOutputOffsets, LongType numTads) {
  const int rank = shape::rank(inputShape);
  const LongType rows = shape::sizeAt(inputShape, -2);
  const LongType cols = shape::sizeAt(inputShape, -1);
  const LongType lowerBand = lowerBound == nullptr ? lowerValue : integerScalarAsLong(lowerBound, lowerType);
  const LongType upperBand = upperBound == nullptr ? upperValue : integerScalarAsLong(upperBound, upperType);
  if (status != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
    if (!matrixBandBoundAdmits(lowerBand, rows)) {
      recordKernelStatus(status, KERNEL_STATUS_MATRIX_BAND_LOWER, lowerBand, rows);
    } else if (!matrixBandBoundAdmits(upperBand, cols)) {
      recordKernelStatus(status, KERNEL_STATUS_MATRIX_BAND_UPPER, upperBand, cols);
    }
  }

  const LongType total = numTads * rows * cols;
  if (total == 0) return;
  const LongType xRowStride = shape::stride(inputShape)[rank - 2];
  const LongType xColumnStride = shape::stride(inputShape)[rank - 1];
  const LongType zRowStride = shape::stride(outputShape)[rank - 2];
  const LongType zColumnStride = shape::stride(outputShape)[rank - 1];
  auto z = reinterpret_cast<T*>(outputBuffer);
  auto x = reinterpret_cast<T const*>(inputBuffer);

  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType linear = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linear < total;
       linear += step) {
    const LongType j = linear % cols;
    const LongType task = linear / cols;
    const LongType i = task % rows;
    const LongType e = task / rows;
    const bool outsideLower = lowerBand >= 0 && (i - j) > lowerBand;
    const bool outsideUpper = upperBand >= 0 && (j - i) > upperBand;
    z[tadOutputOffsets[e] + i * zRowStride + j * zColumnStride] =
        outsideLower || outsideUpper ? T(0) : x[tadInputOffsets[e] + i * xRowStride + j * xColumnStride];
  }
}
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// matrixBandPart_ - main algorithm caller
//
// lowerBound / upperBound null: the bands are lowerValue / upperValue. Otherwise the kernel reads both bound tensors
// on the device and records a refused one; an empty input still launches then, so the record holds for it too.
template <typename T>
void matrixBandPart_(LaunchContext* context, NDArray* input, NDArray* output, LongType lowerValue, LongType upperValue,
                     NDArray* lowerBound, NDArray* upperBound) {
  const bool tensors = lowerBound != nullptr && upperBound != nullptr;
  if (input->lengthOf() == 0 && !tensors) return;
  dim3 launchDims = getLaunchDims("matrixBand");
  auto stream = context->getCudaStream();

  const LongType* xOffsets = nullptr;
  const LongType* zOffsets = nullptr;
  LongType numTads = 0;
  if (input->lengthOf() > 0) {
    std::vector<LongType> lastDims({input->rankOf() - 2, input->rankOf() - 1});
    auto packX = ConstantTadHelper::getInstance().tadForDimensions(input->shapeInfo(), &lastDims);
    auto packZ = ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), &lastDims);
    xOffsets = packX->specialOffsets();
    zOffsets = packZ->specialOffsets();
    numTads = packX->numberOfTads();
  }

  // The device's record exists from its first LaunchContext::defaultContext(), so this allocates nothing (and never
  // under capture).
  int32_t* status = tensors ? kernelStatusDeviceWords(context) : nullptr;
  std::vector<NDArray*> reads{input};
  if (tensors) {
    reads.push_back(lowerBound);
    reads.push_back(upperBound);
  }
  NDArray::prepareSpecialUse({output}, reads);
  matrixBandKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
      input->specialBuffer(), input->specialShapeInfo(), output->specialBuffer(), output->specialShapeInfo(),
      lowerValue, upperValue, tensors ? lowerBound->specialBuffer() : nullptr,
      tensors ? lowerBound->dataType() : DataType::INT64, tensors ? upperBound->specialBuffer() : nullptr,
      tensors ? upperBound->dataType() : DataType::INT64, status, xOffsets, zOffsets, numTads);
  sd::DebugHelper::checkErrorCode(stream, "matrixBandKernel failed");

  NDArray::registerSpecialUse({output}, reads);
  // No host wait: a recorded bound reaches the host mirror asynchronously. publishKernelStatus skips itself under
  // capture; a replay publishes at the plan exit.
  if (tensors) publishKernelStatus(context, static_cast<void*>(stream));
}
BUILD_SINGLE_TEMPLATE(void matrixBandPart_,
                      (LaunchContext * context, NDArray* input, NDArray* output, LongType lowerValue,
                       LongType upperValue, NDArray* lowerBound, NDArray* upperBound),
                      SD_COMMON_TYPES);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
void matrixBandPart(LaunchContext* context, NDArray* input, NDArray* output, LongType lowerBand, LongType upperBand) {
  NDArray* noBound = nullptr;
  BUILD_SINGLE_SELECTOR(input->dataType(), matrixBandPart_,
                        (context, input, output, lowerBand, upperBand, noBound, noBound), SD_COMMON_TYPES);
}

void matrixBandPart(LaunchContext* context, NDArray* input, NDArray* output, NDArray* lowerBand, NDArray* upperBand) {
  const LongType unused = 0;
  BUILD_SINGLE_SELECTOR(input->dataType(), matrixBandPart_,
                        (context, input, output, unused, unused, lowerBand, upperBand), SD_COMMON_TYPES);
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
