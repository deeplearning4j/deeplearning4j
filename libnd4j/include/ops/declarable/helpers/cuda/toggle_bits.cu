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
// @author raver119@gmail.com
//
#include <cuda_runtime.h>
#include <array/NDArray.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/BitwiseUtils.h>
#include <helpers/DebugHelper.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/cuda/elementwise_grad.cuh>
#include <ops/declarable/helpers/toggle_bits.h>

#if NOT_EXCLUDED(OP_toggle_bits)
namespace sd {
namespace ops {
namespace helpers {

// out = ~in over logical coordinates: each operand is addressed through its own shape and strides, so views,
// F order and a differently-ordered output are exact. toggle_bits is in-place capable (OP_IMPL(toggle_bits, -1,
// -1, true)), so input and output may alias: no restrict qualifiers. The 64-bit grid-stride index is kept from
// the previous kernel.
template <typename T>
SD_KERNEL void toggleBitsKernel(const T* input, const LongType* xShapeInfo, T* output, const LongType* zShapeInfo) {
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

    // ~ promotes a sub-int width to int; the cast stores the same storage-width bits back.
    output[zOffset] = static_cast<T>(~input[xOffset]);
  }
}

template <typename T>
static void toggle_bits__(LaunchContext* context, NDArray* in, NDArray* out) {
  if (in->dataType() != out->dataType() || in->lengthOf() != out->lengthOf()) {
    THROW_EXCEPTION("toggle_bits: output must have the input's data type and length");
  }
  const LongType length = in->lengthOf();
  if (length == 0) return;
  // "toggle_bits" (LaunchDims.h): x = grid cap, y = block, z = shared bytes. The grid is the number of blocks the
  // length needs, capped at x -- the geometry this launcher always had (block 256, at most 1024 blocks).
  const auto dims = validatedLaunchDims(context, "toggle_bits", "toggle_bits");
  const LongType needed = (length + dims.y - 1) / dims.y;
  const unsigned int grid = static_cast<unsigned int>(needed < static_cast<LongType>(dims.x) ? needed : dims.x);
  auto stream = context->getCudaStream();
  NDArray::prepareSpecialUse({out}, {in});
  toggleBitsKernel<T><<<grid, dims.y, dims.z, *stream>>>(static_cast<const T*>(in->specialBuffer()),
                                                         in->specialShapeInfo(), static_cast<T*>(out->specialBuffer()),
                                                         out->specialShapeInfo());
  DebugHelper::checkErrorCode(stream, "toggle_bits");
  NDArray::registerSpecialUse({out}, {in});
}

void __toggle_bits(LaunchContext* context, NDArray* in, NDArray* out) {
  BUILD_SINGLE_SELECTOR(in->dataType(), toggle_bits__, (context, in, out), SD_INTEGER_TYPES);
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
