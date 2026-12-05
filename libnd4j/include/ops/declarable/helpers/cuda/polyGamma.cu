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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 26.04.2019
//
#include <array/NDArrayFactory.h>
#include <ops/declarable/helpers/gammaMathFunc.h>
#include <ops/declarable/helpers/zeta.h>

#include "execution/cuda/LaunchDims.h"


namespace sd {
namespace ops {
namespace helpers {

///////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL static void polyGammaCuda(const void *vn, const LongType *nShapeInfo, const void *vx,
                                    const LongType *xShapeInfo, void *vz, const LongType *zShapeInfo) {
  const auto n = reinterpret_cast<const T *>(vn);
  const auto x = reinterpret_cast<const T *>(vx);
  auto z = reinterpret_cast<T *>(vz);

  __shared__ LongType len;
  __shared__ LongType nRank, xRank, zRank;
  __shared__ const LongType *nShape, *nStride, *xShape, *xStride, *zShape, *zStride;

  if (threadIdx.x == 0) {
    len = shape::length(nShapeInfo);
    nRank = shape::rank(nShapeInfo);
    nShape = shape::shapeOf(nShapeInfo);
    nStride = shape::stride(nShapeInfo);
    xRank = shape::rank(xShapeInfo);
    xShape = shape::shapeOf(xShapeInfo);
    xStride = shape::stride(xShapeInfo);
    zRank = shape::rank(zShapeInfo);
    zShape = shape::shapeOf(zShapeInfo);
    zStride = shape::stride(zShapeInfo);
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType totalThreads = static_cast<LongType>(gridDim.x) * blockDim.x;

  // One coordinate buffer, reused for each operand in turn. polyGammaScalar
  // recurses through diGammaScalarAcc (order 0) and calls zetaScalar, all on
  // the default 1 KB per-thread device stack; three SD_MAX_RANK buffers
  // (768 B) left too little of it and overflowed the stack.
  LongType coords[SD_MAX_RANK];

  for (LongType i = tid; i < len; i += totalThreads) {
    LongType nOffset, xOffset, zOffset;

    INDEX2COORDS(i, nRank, nShape, coords);
    COORDS2INDEX(nRank, nStride, coords, nOffset);

    INDEX2COORDS(i, xRank, xShape, coords);
    COORDS2INDEX(xRank, xStride, coords, xOffset);

    INDEX2COORDS(i, zRank, zShape, coords);
    COORDS2INDEX(zRank, zStride, coords, zOffset);

    z[zOffset] = polyGammaScalar<T>(n[nOffset], x[xOffset]);
  }
}


///////////////////////////////////////////////////////////////////
template <typename T>
static void polyGammaCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMemory,
                                  const cudaStream_t *stream, const void *vn, const LongType *nShapeInfo,
                                  const void *vx, const LongType *xShapeInfo, void *vz,
                                  const LongType *zShapeInfo) {
  polyGammaCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMemory, *stream>>>(vn, nShapeInfo, vx, xShapeInfo, vz, zShapeInfo);
  sd::DebugHelper::checkErrorCode(const_cast<cudaStream_t *>(stream), "polyGammaCuda failed");

}

///////////////////////////////////////////////////////////////////
void polyGamma(LaunchContext *context, NDArray&n, NDArray&x, NDArray &z) {
  NDArray::prepareSpecialUse({&z}, {&n, &x});

  dim3 launchDims = polygammaDims(z.lengthOf());
  // Pin device shape pointers in named locals before the async kernel launch.
  // specialShapeInfo() returns _shapeInfoD whose backing ConstantShapeBuffer is
  // reference-counted and can be freed if evaluated lazily inside the
  // BUILD_SINGLE_SELECTOR argument list (C++ argument evaluation order is
  // unspecified).  Storing in locals keeps the device pointer valid through
  // the launcher call (checkErrorCode is a non-blocking error check, not a sync).
  const LongType* nShapeInfoD = n.specialShapeInfo();
  const LongType* xShapeInfoD = x.specialShapeInfo();
  const LongType* zShapeInfoD = z.specialShapeInfo();
  BUILD_SINGLE_SELECTOR(
      n.dataType(), polyGammaCudaLauncher,
      (launchDims.y,launchDims.x,launchDims.z, context->getCudaStream(), n.specialBuffer(), nShapeInfoD,
       x.specialBuffer(), xShapeInfoD, z.specialBuffer(), zShapeInfoD),
      SD_FLOAT_TYPES);

  NDArray::registerSpecialUse({&z}, {&n, &x});
}

BUILD_SINGLE_TEMPLATE( void polyGammaCudaLauncher,
                      (const int blocksPerGrid, const int threadsPerBlock, const int sharedMemory,const cudaStream_t *stream, const void *vn,
                       const sd::LongType *nShapeInfo, const void *vx, const sd::LongType *xShapeInfo, void *vz,
                       const sd::LongType *zShapeInfo),
                      SD_FLOAT_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
