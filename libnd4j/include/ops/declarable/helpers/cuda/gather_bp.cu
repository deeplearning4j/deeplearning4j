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
// CUDA gather_bp helper.
//
// Each CUDA thread processes one element of gradOut.  After locating the
// corresponding dInput element via the gather-axis mapping, it accumulates
// using sd::math::atomics::sd_atomicAdd so that duplicate indices are handled
// correctly (their contributions are summed, not overwritten).
//

#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/ShapeUtils.h>
#include <math/templatemath.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <ops/declarable/helpers/gather_bp.h>
#include <ops/declarable/helpers/cuda/gather_index_cast.cuh>
#include <system/op_boilerplate.h>
#include <types/types.h>

#include "execution/cuda/LaunchDims.h"

#if NOT_EXCLUDED(OP_gather_bp)

namespace sd {
namespace ops {
namespace helpers {

////////////////////////////////////////////////////////////////////////
// gatherBpCudaKernel
// One CUDA thread per element of gradOut.
// Computes the destination in dInput and does an atomic-add.
//
// Template params:
//   X  – float element type (gradOut / dInput)
//   Y  – integer index type (indices)
//
template <typename X, typename Y>
SD_KERNEL static void gatherBpCudaKernel(
    const void*    vGradOut,     const LongType* gradOutShapeInfo,
    const void*    vIndices,     const LongType* indicesShapeInfo,
          void*    vDInput,      const LongType* dInputShapeInfo,
    LongType       axis,
    LongType       gradLen,
    LongType       dimSize)      // valid range of gather index along axis
{
  const X* gradBuf = reinterpret_cast<const X*>(vGradOut);
  const Y* idxBuf  = reinterpret_cast<const Y*>(vIndices);
        X* dinBuf  = reinterpret_cast<X*>(vDInput);

  // Cache shape/stride pointers in shared memory to reduce repeated global reads
  __shared__ LongType       zRank, xRank, yRank;
  __shared__ const LongType *zShape, *zStride;
  __shared__ const LongType *xShape, *xStride;
  __shared__ const LongType *yShape, *yStride;

  if (threadIdx.x == 0) {
    zRank  = shape::rank(gradOutShapeInfo);
    xRank  = shape::rank(dInputShapeInfo);
    yRank  = shape::rank(indicesShapeInfo);

    zShape  = shape::shapeOf(gradOutShapeInfo);
    zStride = shape::stride(gradOutShapeInfo);
    xShape  = shape::shapeOf(dInputShapeInfo);
    xStride = shape::stride(dInputShapeInfo);
    yShape  = shape::shapeOf(indicesShapeInfo);
    yStride = shape::stride(indicesShapeInfo);
  }
  __syncthreads();

  const LongType indicesRank = yRank;

  for (LongType j = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; j < gradLen;
       j += static_cast<LongType>(blockDim.x) * gridDim.x) {
    // ---- 1. Decompose flat index j into gradOut coordinates ----
    LongType zCoords[SD_MAX_RANK] = {};
    INDEX2COORDS(j, zRank, zShape, zCoords);
    LongType zOffset;
    COORDS2INDEX(zRank, zStride, zCoords, zOffset);

    // ---- 2. Extract indices sub-coordinates: zCoords[axis .. axis+indicesRank-1] ----
    LongType yCoords[SD_MAX_RANK] = {};
    for (LongType r = 0; r < indicesRank; ++r) {
      yCoords[r] = zCoords[axis + r];
    }
    LongType yOffset;
    COORDS2INDEX(yRank, yStride, yCoords, yOffset);
    const LongType gatherIdx = static_cast<LongType>(idxBuf[yOffset]);

    // ADR 0128 adjoint: the forward gather zero-fills an out-of-range index instead of reading
    // dInput, so its gradient contribution is skipped here -- never accumulated, never clamped
    // onto another slice's gradient.
    if (gatherIdx < 0 || gatherIdx >= dimSize) continue;

    // ---- 3. Build dInput coordinates ----
    // pre-axis:  zCoords[0..axis-1]                 → xCoords[0..axis-1]
    // at axis:   gatherIdx                           → xCoords[axis]
    // post-axis: zCoords[axis+indicesRank..zRank-1]  → xCoords[axis+1..xRank-1]
    LongType xCoords[SD_MAX_RANK] = {};
    for (LongType r = 0;        r < axis;   ++r) xCoords[r] = zCoords[r];
    xCoords[axis] = gatherIdx;
    for (LongType r = axis + 1; r < xRank; ++r) xCoords[r] = zCoords[r + indicesRank - 1];

    LongType xOffset;
    COORDS2INDEX(xRank, xStride, xCoords, xOffset);

    // ---- 4. Atomic scatter-add: handles duplicate indices correctly ----
    sd::math::atomics::sd_atomicAdd<X>(&dinBuf[xOffset], gradBuf[zOffset]);
  }
}

////////////////////////////////////////////////////////////////////////
template <typename X, typename Y>
SD_HOST static void gatherBpCudaLauncher(cudaStream_t* stream,
                                         const void*    vGradOut,     const LongType* gradOutShapeInfo,
                                         const void*    vIndices,     const LongType* indicesShapeInfo,
                                               void*    vDInput,      const LongType* dInputShapeInfo,
                                         LongType axis, LongType gradLen, LongType dimSize) {
  if (gradLen <= 0) return;
  // x = min(GRID_SIZE_GATHER_LINEAR cap, ceil(gradLen / threads)), y = threads, z = shared; all
  // validated (env overrides included) by getGridStrideLaunchDims. The kernel is grid-strided.
  const dim3 launchDims = getGridStrideLaunchDims("gather_linear", gradLen);
  gatherBpCudaKernel<X, Y><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
      vGradOut, gradOutShapeInfo, vIndices, indicesShapeInfo, vDInput, dInputShapeInfo,
      axis, gradLen, dimSize);
  // capture-aware sticky launch-error check (checkErrorCode would synchronize the stream)
  if (!DebugHelper::streamIsBeingCaptured(stream)) {
    DebugHelper::checkGlobalErrorCode("gatherBpCudaKernel failed");
  }
}

////////////////////////////////////////////////////////////////////////
void gatherBp(LaunchContext* context, NDArray* indices,
              NDArray* gradOut, NDArray* dInput, LongType axis) {
  const LongType gradLen = gradOut->lengthOf();
  const LongType dimSize = dInput->sizeAt(axis);

  NDArray::prepareSpecialUse({dInput}, {indices, gradOut});

  // Zero dInput before atomicAdd accumulation. A dense array (exact c/f strides; specialBuffer()
  // starts at its origin) is exactly lengthOf() elements, so an on-stream memset is exact; any other
  // layout must be zeroed through its own strides (nullify -> view-aware assign) so memory outside
  // it is never touched. The strides decide, not the view flag: a strided array need not carry it.
  if (!shape::strideDescendingCAscendingF(dInput->shapeInfo())) {
    dInput->nullify();
  } else {
    const cudaError_t memsetStatus = sd::memory::CudaMemoryPool::memsetAsync(
        dInput->specialBuffer(), 0, static_cast<size_t>(dInput->lengthOf()) * dInput->sizeOfT(),
        *context->getCudaStream());
    if (memsetStatus != cudaSuccess) {
      std::string error = "gather_bp: zeroing dInput failed: ";
      error += cudaGetErrorString(memsetStatus);
      THROW_EXCEPTION(error.c_str());
    }
  }

  // Indices: INT32/INT64 are used in place; every other declared integer dtype is widened
  // on-stream into a dense INT64 temporary owned by `manager` (released stream-ordered after the
  // launch below; no synchronization, no host copy). See gather_index_cast.cuh.
  PointersManager manager(context, "gather_bp");
  const void* yBuffer = nullptr;
  const LongType* yShapeInfo = nullptr;
  DataType yType = INT64;
  gatherResolveDeviceIndices(context, manager, indices, yBuffer, yShapeInfo, yType, "gather_bp");

  // specialShapeInfo() is already device-resident — pass it straight to the kernel
  // (do NOT replicatePointer it: that API expects a HOST source pointer).
  BUILD_DOUBLE_SELECTOR(
      gradOut->dataType(), yType, gatherBpCudaLauncher,
      (context->getCudaStream(),
       gradOut->specialBuffer(), gradOut->specialShapeInfo(),
       yBuffer, yShapeInfo,
       dInput->specialBuffer(),  dInput->specialShapeInfo(),
       axis, gradLen, dimSize),
      SD_COMMON_TYPES, SD_INDEXING_TYPES);

  // registerSpecialUse: marks device buffer as the authoritative copy for dInput
  NDArray::registerSpecialUse({dInput}, {indices, gradOut});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_gather_bp)
