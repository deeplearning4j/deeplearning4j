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

#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/log10.h>
#include <system/common.h>
#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_Log10)

namespace sd {
namespace ops {
namespace helpers {

// The CPU helper's contract per element: T(sd_log10_raw(double(x))), each logical index mapped through x's and z's
// own shapes and strides over a 64-bit grid-stride loop. x and z may alias (in-place), so neither is restrict.
template <typename T>
static SD_KERNEL void base10LogarithmKernel(const void* vx, const LongType* xShapeInfo, void* vz,
                                            const LongType* zShapeInfo, LongType length) {
  const auto x = reinterpret_cast<const T*>(vx);
  auto z = reinterpret_cast<T*>(vz);
  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  const auto xRank = shape::rank(xShapeInfo);
  const auto zRank = shape::rank(zShapeInfo);

  for (LongType linearIndex = tid; linearIndex < length; linearIndex += step) {
    LongType xCoords[SD_MAX_RANK];
    LongType zCoords[SD_MAX_RANK];
    LongType xOffset;
    LongType zOffset;
    INDEX2COORDS(linearIndex, xRank, shape::shapeOf(xShapeInfo), xCoords);
    COORDS2INDEX(xRank, shape::stride(xShapeInfo), xCoords, xOffset);
    INDEX2COORDS(linearIndex, zRank, shape::shapeOf(zShapeInfo), zCoords);
    COORDS2INDEX(zRank, shape::stride(zShapeInfo), zCoords, zOffset);
    z[zOffset] = static_cast<T>(sd::math::sd_log10_raw(static_cast<double>(x[xOffset])));
  }
}

template <typename T>
static void base10Logarithm_(LaunchContext* context, NDArray* x, NDArray* z) {
  const LongType length = x->lengthOf();
  if (length == 0) return;
  auto stream = context->getCudaStream();
  dim3 dims = getLaunchDims("log10");
  base10LogarithmKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(x->specialBuffer(), x->specialShapeInfo(),
                                                                  z->specialBuffer(), z->specialShapeInfo(), length);
  // Non-blocking: z is registered as written on this stream by the caller, so readers order on it.
  DebugHelper::checkErrorCode(stream, "Log10 CUDA kernel failed");
}

void base10Logarithm(LaunchContext* context, NDArray* x, NDArray* z) {
  NDArray::prepareSpecialUse({z}, {x});
  BUILD_SINGLE_SELECTOR(x->dataType(), base10Logarithm_, (context, x, z), SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({z}, {x});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
