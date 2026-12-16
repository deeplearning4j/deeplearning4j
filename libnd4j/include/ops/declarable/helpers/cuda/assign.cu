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
#include <helpers/PointersManager.h>
#include <legacy/NativeOpExecutioner.h>
#include <ops/declarable/helpers/assign.h>
#include <types/saturating_cast.h>

#include "helpers/DebugHelper.h"
#include "helpers/ShapeUtils.h"

namespace sd {
namespace ops {
namespace helpers {

template <typename X, typename Z>
SD_KERNEL static void assignKernel(const void* vx, const LongType* xShapeInfo, void* vz, const LongType* zShapeInfo,
                                   const LongType xOffset, const LongType zOffset) {
  const auto x = reinterpret_cast<const X*>(vx);
  auto z = reinterpret_cast<Z*>(vz);

  __shared__ LongType len, totalThreads;
  __shared__ int rank;
  __shared__ const LongType *xShape;
  __shared__ const LongType *zShape;
  __shared__ const LongType *xStride;
  __shared__ const LongType *zStride;

  if (threadIdx.x == 0) {
    len = shape::length(zShapeInfo);
    totalThreads = static_cast<LongType>(gridDim.x) * blockDim.x;
    rank = shape::rank(zShapeInfo);

    // Cache shapes and strides
    xShape = shape::shapeOf(xShapeInfo);
    zShape = shape::shapeOf(zShapeInfo);
    xStride = shape::stride(xShapeInfo);
    zStride = shape::stride(zShapeInfo);
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

  LongType xCoords[SD_MAX_RANK], zCoords[SD_MAX_RANK];

  for (LongType i = tid; i < len; i += totalThreads) {
    INDEX2COORDS(i, rank, zShape, zCoords);
    INDEX2COORDS(i, rank, xShape, xCoords);

    LongType xIndex, zIndex;
    COORDS2INDEX(rank, xStride, xCoords, xIndex);
    COORDS2INDEX(rank, zStride, zCoords, zIndex);

    z[zIndex] = sd::sd_cast<X, Z>(x[xIndex]);
  }
}
template <typename T>
SD_HOST static void assignSameTypeCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                               const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                                               void* vz, const LongType* zShapeInfo, const LongType xOffset,
                                               const LongType zOffset) {
  assignKernel<T, T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, vz, zShapeInfo, xOffset, zOffset);
  DebugHelper::checkGlobalErrorCode("assignKernel(...) failed");
}

void assign(sd::LaunchContext* context, sd::NDArray* target, sd::NDArray* source) {
  if (target->lengthOf() != source->lengthOf()) {
    std::string errorMsg = "assign helper: Source and target arrays must have the same length. ";
    errorMsg += "Source shape: " + ShapeUtils::shapeAsString(source) + ", ";
    errorMsg += "Target shape: " + ShapeUtils::shapeAsString(target) + ", ";
    errorMsg += "Source datatype: " + DataTypeUtils::asString(source->dataType()) + ", ";
    errorMsg += "Target datatype: " + DataTypeUtils::asString(target->dataType());
    THROW_EXCEPTION(errorMsg.c_str());
  }

  if (target->lengthOf() == 0) {
    return;
  }

  // Mixed-dtype casts execute directly on the caller's stream via TransformAny<X, Z>
  // (simdOps::Assign -> sd_cast<X, Z>, ADR-0154 compliant, supporting SD_COMMON_TYPES plus
  // FLOAT8/FLOAT8_E5M2). Eliminates temporary NDArray GPU allocation, second copy kernel,
  // and temporary teardown on every cast op.
  const auto zType = target->dataType();
  if (source->dataType() != zType) {
    NDArray::prepareSpecialUse({target}, {source});
    NativeOpExecutioner::execTransformAny(context, transform::Assign,
                                          LegacyTensorArg::fromArray(source),
                                          LegacyTensorArg::fromArray(target),
                                          nullptr, true);
    NDArray::registerSpecialUse({target}, {source});
    return;
  }

  NDArray* src = source;
  NDArray::prepareSpecialUse({target}, {src});

  dim3 launchDims = traceDims(target->lengthOf());

  if (zType == DataType::FLOAT8) {
    assignSameTypeCudaLauncher<float8>(launchDims.x, launchDims.y, launchDims.z, context->getCudaStream(),
                                       src->specialBuffer(), src->specialShapeInfo(),
                                       target->specialBuffer(), target->specialShapeInfo(),
                                       src->offset(), target->offset());
  } else if (zType == DataType::FLOAT8_E5M2) {
    assignSameTypeCudaLauncher<float8_e5m2>(launchDims.x, launchDims.y, launchDims.z, context->getCudaStream(),
                                            src->specialBuffer(), src->specialShapeInfo(),
                                            target->specialBuffer(), target->specialShapeInfo(),
                                            src->offset(), target->offset());
  } else {
    BUILD_SINGLE_SELECTOR(zType, assignSameTypeCudaLauncher,
                          (launchDims.x, launchDims.y, launchDims.z, context->getCudaStream(),
                           src->specialBuffer(), src->specialShapeInfo(),
                           target->specialBuffer(), target->specialShapeInfo(),
                           src->offset(), target->offset()),
                          SD_COMMON_TYPES);
  }

  NDArray::registerSpecialUse({target}, {src});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd