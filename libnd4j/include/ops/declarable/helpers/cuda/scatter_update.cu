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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 20.04.2018
//

#include <array/NDArrayFactory.h>
#include <array/ResultSet.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/ShapeUtils.h>
#include <math/templatemath.h>

#include <ops/declarable/helpers/transforms.h>

#include <numeric>

#include "execution/cuda/LaunchDims.h"


namespace sd {
namespace ops {
namespace helpers {
///////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL static void scatterUpdateCuda(const LongType opCode, const LongType numOfInd, void* vx, const LongType* xShapeInfo,
                                        const LongType* xOffsets, void* vy, const LongType* yShapeInfo,
                                        const LongType* yOffsets, const LongType* indexes) {
  // Shared memory caching for shape and pointers
  __shared__ T *x, *y;
  __shared__ LongType arrLenX, arrLenY;
  __shared__ LongType xRank, yRank;
  __shared__ const LongType* xShape;
  __shared__ const LongType* yShape;
  __shared__ const LongType* xStride;
  __shared__ const LongType* yStride;

  // Initialize shared variables
  if (threadIdx.x == 0) {
    xRank = shape::rank(xShapeInfo);
    yRank = shape::rank(yShapeInfo);
    xShape = shape::shapeOf(xShapeInfo);
    yShape = shape::shapeOf(yShapeInfo);
    xStride = shape::stride(xShapeInfo);
    yStride = shape::stride(yShapeInfo);
    arrLenX = shape::length(xShapeInfo);
    arrLenY = shape::length(yShapeInfo);
  }
  __syncthreads();

  // Iterate through the number of indices
  for (LongType e = 0; e < numOfInd; e++) {
    const auto xIndex = indexes[e];
    const bool isOwner = xIndex < gridDim.x ? blockIdx.x == xIndex : blockIdx.x == xIndex % gridDim.x;

    if (!isOwner) continue;

    // Initialize x and y pointers
    if (threadIdx.x == 0) {
      x = reinterpret_cast<T*>(vx) + xOffsets[xIndex];
      y = reinterpret_cast<T*>(vy) + yOffsets[e];
    }
    __syncthreads();

    // Validate array lengths
    if (arrLenX != arrLenY) return;

    // Process the elements
    for (LongType i = threadIdx.x; i < arrLenX; i += blockDim.x) {
      LongType xCoords[SD_MAX_RANK];
      LongType yCoords[SD_MAX_RANK];
      LongType xOffset, yOffset;

      // Compute coordinates and offsets for x and y
      INDEX2COORDS(i, xRank, xShape, xCoords);
      COORDS2INDEX(xRank, xStride, xCoords, xOffset);
      INDEX2COORDS(i, yRank, yShape, yCoords);
      COORDS2INDEX(yRank, yStride, yCoords, yOffset);

      // Perform the specified operation
      switch (opCode) {
        case 0:
          x[xOffset] += y[yOffset];
          break;
        case 1:
          x[xOffset] -= y[yOffset];
          break;
        case 2:
          x[xOffset] *= y[yOffset];
          break;
        // sd_quotient, as the CPU helper: integer x / 0 = 0 and MIN / -1 = MIN.
        case 3:
          x[xOffset] = sd::math::sd_quotient<T>(x[xOffset], y[yOffset]);
          break;
        case 4:
          x[xOffset] = y[yOffset] - x[xOffset];
          break;
        case 5:
          x[xOffset] = sd::math::sd_quotient<T>(y[yOffset], x[xOffset]);
          break;
        case 6:
          x[xOffset] = y[yOffset];
          break;
        default:
          break;
      }
    }
    __syncthreads();
  }
}


template <typename T>
SD_HOST static void scatterUpdateCudaLauncher(const cudaStream_t* stream, const LongType opCode, const LongType numOfInd,
                                              void* vx, const LongType* xShapeInfo, const LongType* xOffsets,
                                              void* vy, const LongType* yShapeInfo, const LongType* yOffsets,
                                              const LongType* indexes) {
  dim3 launchDims = getLaunchDims("scatter_update");
  scatterUpdateCuda<T><<<launchDims.x, launchDims.y, SD_MAX_NUM_THREADS, *stream>>>(opCode, numOfInd, vx, xShapeInfo, xOffsets, vy,
                                                                  yShapeInfo, yOffsets, indexes);
  // capture-aware sticky launch-error check (checkErrorCode would synchronize the stream)
  if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream))) {
    DebugHelper::checkGlobalErrorCode("scatterUpdateCuda failed");
  }
}

//////////////////////////////////////////////////////////////////////////
void scatterUpdate(LaunchContext* context, NDArray& input, NDArray& updates, const std::vector<LongType>* intArgs) {
  // The IArgs are LongType: read them at full width (an int narrowing would
  // alias out-of-range counts / op codes onto valid ones) and only after the
  // vector is known to hold them.
  const LongType numArgs = static_cast<LongType>(intArgs->size());
  if (numArgs < 2) THROW_EXCEPTION("scatterUpdate: IArgs need an op code and a TAD dimension count");
  const LongType opCode = (*intArgs)[0];
  const LongType numOfDims = (*intArgs)[1];
  if (numOfDims < 0 || numOfDims > numArgs - 3) {
    THROW_EXCEPTION("scatterUpdate: IArgs do not hold the declared TAD dimensions and the index count");
  }
  const LongType numOfInd = (*intArgs)[2 + numOfDims];

  std::vector<LongType> tadDimensions(intArgs->begin() + 2, intArgs->begin() + 2 + numOfDims);

  auto packX = ConstantTadHelper::getInstance().tadForDimensions(input.shapeInfo(), &tadDimensions);
  auto packY = ConstantTadHelper::getInstance().tadForDimensions(updates.shapeInfo(), &tadDimensions);

  if (numOfInd <= 0) return;
  // The indices live in the host IArgs: validate them here (no device read) so
  // the kernel never indexes xOffsets/yOffsets out of range.
  if (numOfInd > numArgs - 3 - numOfDims) {
    THROW_EXCEPTION("scatterUpdate: IArgs hold fewer indices than declared");
  }
  const LongType* hostIndices = intArgs->data() + numOfDims + 3;
  if (packY->numberOfTads() < numOfInd) {
    THROW_EXCEPTION("scatterUpdate: updates have fewer sub-arrays than indices");
  }
  for (LongType e = 0; e < numOfInd; e++) {
    if (hostIndices[e] < 0 || hostIndices[e] >= packX->numberOfTads()) {
      THROW_EXCEPTION("scatterUpdate: index is outside the operand's sub-array range");
    }
  }

  // IArgs are LongType and the kernel reads LongType: upload them as-is.
  // replicatePointer is stream-ordered (pool allocation/free on the context
  // stream, pinned staging under capture), so no post-launch sync is needed to
  // keep the device copy alive for the kernel.
  PointersManager manager(context, "scatterUpdate");
  auto deviceIndices = reinterpret_cast<LongType*>(
      manager.replicatePointer(hostIndices, static_cast<size_t>(numOfInd) * sizeof(LongType)));

  NDArray::prepareSpecialUse({&input}, {&input, &updates});
  BUILD_SINGLE_SELECTOR(input.dataType(), scatterUpdateCudaLauncher,
                        (context->getCudaStream(), opCode, numOfInd, input.specialBuffer(), packX->platformShapeInfo(),
                         packX->platformOffsets(), updates.specialBuffer(), packY->platformShapeInfo(),
                         packY->platformOffsets(), deviceIndices),
                        SD_COMMON_TYPES);
  NDArray::registerSpecialUse({&input}, {&input, &updates});
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
