/******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// @author Yurii Shyrma (iuriish@yahoo.com), created on 08.11.2018
// @author raver119@gmail.com
//
#ifndef SCALAR_INT_CU
#define SCALAR_INT_CU

#include <system/op_boilerplate.h>
#include <types/types.h>

#include "../legacy_ops.h"
#include "../scalar_int.h"
#include <helpers/DebugHelper.h>
#include <system/env_functions.h>

    using namespace simdOps;

////////////////////////////////////////////////////////////////////////
// A kernel to handle shaped transforms: x is "scalar," y is "array," but
// we store shape data in shared memory.
template <typename X, typename OpType>
SD_KERNEL SD_INLINE void scalarSimpleShapedCachedKernel(
    void const* x,
    void const* y,
    sd::LongType const* xShapeInfo,
    void* params,
    void* z,
    sd::LongType const* zShapeInfo,
    sd::LongType* allocationBuffer)
{
  // We'll call the transformCuda method (which will do caching).
  functions::scalar::ScalarIntTransform<X>::template transformCuda<OpType>(
      y,
      x,
      xShapeInfo,
      params,
      z,
      zShapeInfo,
      allocationBuffer
  );
}

namespace functions {
namespace scalar {

////////////////////////////////////////////////////////////////////////
template <typename X>
template <typename OpType>
SD_DEVICE void ScalarIntTransform<X>::transformCuda(
    void const* vscalar,
    void const* vy,
    sd::LongType const* yShapeInfo,
    void* vparams,
    void* vz,
    sd::LongType const* zShapeInfo,
    sd::LongType* allocationBuffer)
{
  auto scalar = reinterpret_cast<const X*>(vscalar)[0];
  auto yTyped = reinterpret_cast<const X*>(vy);
  auto zTyped = reinterpret_cast<X*>(vz);
  auto extra  = reinterpret_cast<X*>(vparams);

  // cache shape info in shared memory
  __shared__ sd::LongType length;

  __shared__ int yRank;
  __shared__ const sd::LongType* yShapePtr;
  __shared__ const sd::LongType* yStridePtr;

  __shared__ int zRank;
  __shared__ const sd::LongType* zShapePtr;
  __shared__ const sd::LongType* zStridePtr;

  if (threadIdx.x == 0) {
    length    = shape::length(yShapeInfo);

    yRank     = shape::rank(yShapeInfo);
    yShapePtr = shape::shapeOf(yShapeInfo);
    yStridePtr= shape::stride(yShapeInfo);

    zRank     = shape::rank(zShapeInfo);
    zShapePtr = shape::shapeOf(zShapeInfo);
    zStridePtr= shape::stride(zShapeInfo);
  }
  __syncthreads();

  const sd::LongType tid          = static_cast<sd::LongType>(blockDim.x) * blockIdx.x + threadIdx.x;
  const sd::LongType totalThreads = static_cast<sd::LongType>(gridDim.x) * blockDim.x;

  // now we do the transform
  for (sd::LongType i = tid; i < length; i += totalThreads) {
    sd::LongType coordsY[SD_MAX_RANK];
    sd::LongType coordsZ[SD_MAX_RANK];

    sd::LongType offsetY;
    sd::LongType offsetZ;

    INDEX2COORDS(i, yRank, yShapePtr, coordsY);
    COORDS2INDEX(yRank, yStridePtr, coordsY, offsetY);

    INDEX2COORDS(i, zRank, zShapePtr, coordsZ);
    COORDS2INDEX(zRank, zStridePtr, coordsZ, offsetZ);

    zTyped[offsetZ] = OpType::op(yTyped[offsetY], scalar, extra);
  }
}

////////////////////////////////////////////////////////////////////////
template <typename X>
template <typename OpType>
SD_DEVICE void ScalarIntTransform<X>::transformCuda(
    sd::LongType len,
    void const* vx,
    void const* vy,
    sd::LongType yEWS,
    void* vparams,
    void* vz,
    sd::LongType zEWS,
    sd::LongType* allocationBuffer)
{
  auto x     = reinterpret_cast<const X*>(vx)[0];  // scalar
  auto yTyped= reinterpret_cast<const X*>(vy);
  auto zTyped= reinterpret_cast<X*>(vz);
  auto extra = reinterpret_cast<X*>(vparams);

  const sd::LongType tid          = static_cast<sd::LongType>(blockDim.x) * blockIdx.x + threadIdx.x;
  const sd::LongType totalThreads = static_cast<sd::LongType>(blockDim.x) * gridDim.x;

  for (sd::LongType i = tid; i < len; i += totalThreads) {
    zTyped[i * zEWS] = OpType::op(yTyped[i * yEWS], x, extra);
  }
}

////////////////////////////////////////////////////////////////////////
template <typename X>
template <typename OpType>
SD_HOST void ScalarIntTransform<X>::intermediateShaped(
    dim3& launchDims,
    cudaStream_t* stream,
    void const* vx,
    sd::LongType const* xShapeInfo,
    void* vz,
    sd::LongType const* zShapeInfo,
    void const* vscalar,
    void* vextraParams,
    sd::LongType* allocPointer)
{
  // call the new cached kernel
  scalarSimpleShapedCachedKernel<X,OpType>
      <<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
          vx,
          vscalar,
          xShapeInfo,
          vextraParams,
          vz,
          zShapeInfo,
          allocPointer);

  sd::DebugHelper::checkGlobalErrorCode("scalarSimpleShapedCachedKernel(...) failed");
}

////////////////////////////////////////////////////////////////////////
template <typename X>
SD_HOST void ScalarIntTransform<X>::executeCudaShaped(
    dim3& launchDims,
    cudaStream_t* stream,
    int opNum,
    void const* vx,
    sd::LongType const* xShapeInfo,
    void* vz,
    sd::LongType const* zShapeInfo,
    void const* vscalar,
    void* vextraParams)
{
  if (sd::env_isDebugAndVerbose()) {
    printf("H14 scalar int transform opNum:[%i]\n", opNum);
  }

  DISPATCH_BY_OPNUM_T(
      intermediateShaped,
      PARAMS(launchDims, stream, vx, xShapeInfo, vz, zShapeInfo, vscalar, vextraParams, nullptr),
      SCALAR_INT_OPS);

  sd::DebugHelper::checkErrorCode(stream, "ScalarIntTransform executeCudaShaped(...) failed");
}

BUILD_SINGLE_TEMPLATE( class ScalarIntTransform, , SD_INTEGER_TYPES);

}  // namespace scalar
}  // namespace functions

#endif  // SCALAR_INT_CU
