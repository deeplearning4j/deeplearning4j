/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <array/NDArrayFactory.h>
#include <array/ResultSet.h>
#include <execution/cuda/LaunchDims.h>

#include <helpers/ConstantTadHelper.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/ShapeUtils.h>
#include <memory/cuda/CudaMemoryPool.h>

#include <ops/declarable/helpers/transforms.h>

#include <numeric>

namespace sd {
namespace ops {
namespace helpers {

///////////////////////////////////////////////////////////////////
// Every thread grid-strides over the input's logical C-order elements. Output
// s receives the elements whose split-axis coordinate lies in
// [s * zDim, (s + 1) * zDim), at that coordinate minus s * zDim, addressed
// through its own shape info, so outputs with different layouts (views,
// F-order) each use their own strides. Coordinates live in registers, so any
// rank up to SD_MAX_RANK launches without shared memory.
template <typename T>
SD_KERNEL static void splitCuda(const void* vx, const LongType* xShapeInfo, void* const* outBuffers,
                                const LongType* const* outShapeInfos, const LongType axis, const LongType zDim) {
  const T* x = reinterpret_cast<const T*>(vx);
  const int xRank = shape::rank(xShapeInfo);
  const LongType* xShape = shape::shapeOf(xShapeInfo);
  const LongType* xStride = shape::stride(xShapeInfo);
  const LongType xLen = shape::length(xShapeInfo);
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  LongType coords[SD_MAX_RANK];

  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < xLen; i += step) {
    INDEX2COORDS(i, xRank, xShape, coords);
    LongType xOffset;
    COORDS2INDEX(xRank, xStride, coords, xOffset);

    const LongType split = coords[axis] / zDim;
    coords[axis] -= split * zDim;
    LongType zOffset;
    COORDS2INDEX(xRank, shape::stride(outShapeInfos[split]), coords, zOffset);
    reinterpret_cast<T*>(outBuffers[split])[zOffset] = x[xOffset];
  }
}

///////////////////////////////////////////////////////////////////
template <typename T>
SD_HOST static void splitCudaLauncher(const dim3& launchDims, const cudaStream_t* stream, const void* vx,
                                      const LongType* xShapeInfo, void* const* outBuffers,
                                      const LongType* const* outShapeInfos, const LongType axis, const LongType zDim) {
  splitCuda<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(vx, xShapeInfo, outBuffers, outShapeInfos, axis,
                                                                      zDim);
  sd::DebugHelper::checkErrorCode(const_cast<cudaStream_t *>(stream), "splitCuda failed");
}
BUILD_SINGLE_TEMPLATE(void splitCudaLauncher,
                      (const dim3& launchDims, const cudaStream_t* stream, const void* vx,
                       const sd::LongType* xShapeInfo, void* const* outBuffers,
                       const sd::LongType* const* outShapeInfos, const sd::LongType axis, const sd::LongType zDim),
                      SD_COMMON_TYPES);

//////////////////////////////////////////////////////////////////////////
void split(LaunchContext* context, NDArray& input, std::vector<NDArray*>& outArrs, const LongType axis) {
  const int numOfSubArrs = outArrs.size();
  const auto sizeofT = input.sizeOfT();

  // Prepare input and outputs for device access
  NDArray::prepareSpecialUse(outArrs, {&input});

  const bool inputContiguous = shape::strideDescendingCAscendingF(input.shapeInfo());
  const int xRank = input.rankOf();
  bool luckCase1 = ((axis == 0 && input.ordering() == 'c') ||
                    (axis == xRank - 1 && input.ordering() == 'f')) &&
                   inputContiguous;

  if (luckCase1) {
    for (LongType i = 0; i < numOfSubArrs; ++i) {
      const bool outContiguous = shape::strideDescendingCAscendingF(outArrs[i]->shapeInfo());
      luckCase1 &= outArrs[i]->ordering() == input.ordering() && outContiguous;
      if (!luckCase1) break;
    }
  }

  if (luckCase1) {  // for example {1,10} + {2,10} + {3,10} = {6, 10} order c; or {10,1} + {10,2} + {10,3} = {10, 6}
                    // order f

    auto x = static_cast<const int8_t*>(input.specialBuffer());

    for (LongType i = 0; i < numOfSubArrs; ++i) {
      const auto memAmountToCopy = outArrs[i]->lengthOf() * sizeofT;
      const cudaError_t copyStatus = sd::memory::CudaMemoryPool::memcpyAsync(
          static_cast<int8_t*>(outArrs[i]->specialBuffer()), x, memAmountToCopy, cudaMemcpyDeviceToDevice,
          *context->getCudaStream());
      if (copyStatus != cudaSuccess)
        THROW_EXCEPTION(("split cuda: luckCase1 device copy failed: " +
                         std::string(cudaGetErrorString(copyStatus))).c_str());
      x = static_cast<const int8_t*>(x) + memAmountToCopy;
    }

    // No sync: stream ordering already guarantees the copies complete before any downstream
    // work on the same stream; nothing is read on the host here.

    // Register that outputs were written on device
    NDArray::registerSpecialUse(outArrs, {&input});

    return;
  }



  const dim3 launchDims = getLaunchDims("split");

  // device tables of every output's buffer and shape info
  std::vector<void*> hOutBuffers(numOfSubArrs);
  std::vector<const LongType*> hOutShapeInfos(numOfSubArrs);
  for (int i = 0; i < numOfSubArrs; ++i) {
    hOutBuffers[i] = outArrs[i]->specialBuffer();
    hOutShapeInfos[i] = outArrs[i]->specialShapeInfo();
  }

  PointersManager manager(context, "helpers::split");

  auto dOutBuffers =
      static_cast<void* const*>(manager.replicatePointer(hOutBuffers.data(), hOutBuffers.size() * sizeof(void*)));
  auto dOutShapeInfos = static_cast<const LongType* const*>(
      manager.replicatePointer(hOutShapeInfos.data(), hOutShapeInfos.size() * sizeof(LongType*)));

  BUILD_SINGLE_SELECTOR(input.dataType(), splitCudaLauncher,
                        (launchDims, context->getCudaStream(), input.specialBuffer(), input.specialShapeInfo(),
                         dOutBuffers, dOutShapeInfos, axis, outArrs[0]->sizeAt(axis)),
                        SD_COMMON_TYPES);

  // The replicated pointer table is freed stream-ordered by the manager at scope exit.

  // Register that outputs were written on device
  NDArray::registerSpecialUse(outArrs, {&input});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
