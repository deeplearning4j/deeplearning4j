/* ******************************************************************************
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
// Split from NativeOps_sort.cu to avoid MSVC C1060 heap exhaustion on Windows CUDA
// (6x BUILD_DOUBLE_SELECTOR(..., SD_COMMON_TYPES, SD_COMMON_TYPES) in one TU).
// Contains: sortByValue
//

#include <cuda.h>
#include <array/ArrayOptions.h>
#include <array/NDArray.h>
#include <execution/LaunchContext.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <helpers/shape.h>
#include <legacy/NativeOps.h>
#include <legacy/cuda/NativeOps_sort_helpers.h>
#include <loops/special_kernels.h>
#include <ops/specials_cuda.h>
#include <system/common.h>

using sd::legacy_sort_detail::allocateOriginalIndex;
using sd::legacy_sort_detail::freeOriginalIndex;
using sd::legacy_sort_detail::isPowerOfTwo;
using sd::legacy_sort_detail::SORT_BITONIC_MAX_LENGTH;
using sd::legacy_sort_detail::sortStream;
using sd::legacy_sort_detail::windowBound;

void sortByValue(sd::Pointer *extraPointers, OpaqueNDArray x, OpaqueNDArray y, bool descending) {
  try {
    cudaStream_t *stream = sortStream(extraPointers);

    const sd::LongType *xShapeInfo = x->shapeInfo();
    const sd::LongType *yShapeInfo = y->shapeInfo();

    auto xLength = shape::length(xShapeInfo);
    auto yLength = shape::length(yShapeInfo);
    // the step kernels read the first buffer as X and the second as Y: the types follow the buffers
    auto xType = sd::ArrayOptions::dataType(xShapeInfo);
    auto yType = sd::ArrayOptions::dataType(yShapeInfo);

    if (shape::isEmptyConst(xShapeInfo) || shape::isEmptyConst(yShapeInfo)) return;
    if (xLength != yLength) THROW_EXCEPTION("sortByValue: keys and values must have the same size");
    if (xLength <= 1) return;

    sd::NDArray::prepareSpecialUse({x, y}, {x, y});
    const sd::LongType *dXShapeInfo = x->specialShapeInfo();
    const sd::LongType *dyShapeInfo = y->specialShapeInfo();
    dim3 launchDims = getSortFullDims(xLength);

    int vidxDeviceId = 0;
    sd::LongType *vidx = allocateOriginalIndex(stream, xLength, &vidxDeviceId);

    if (isPowerOfTwo(xLength) && xLength <= SORT_BITONIC_MAX_LENGTH) {
      for (sd::LongType k = 2; k <= xLength; k <<= 1) {
        for (sd::LongType j = k >> 1; j > 0; j >>= 1) {
          BUILD_DOUBLE_SELECTOR(xType, yType, bitonicSortStepGenericValue,
                                (launchDims, stream, x->specialBuffer(), dXShapeInfo, y->specialBuffer(), dyShapeInfo,
                                 vidx, j, k, xLength, descending),
                                SD_COMMON_TYPES, SD_COMMON_TYPES);
        }
      }
    } else {
      const sd::LongType max = windowBound(xLength);

      for (sd::LongType window = 2; window < max; window <<= 1) {
        sd::LongType n = window;
        int rev = 0;
        do {
          BUILD_DOUBLE_SELECTOR(xType, yType, bitonicArbitraryStepGenericValue,
                                (launchDims, stream, x->specialBuffer(), dXShapeInfo, y->specialBuffer(), dyShapeInfo,
                                 vidx, n, xLength, rev, descending),
                                SD_COMMON_TYPES, SD_COMMON_TYPES);
          n >>= 1;
          rev = 1;
        } while (n > 1);
      }
    }

    freeOriginalIndex(vidx, vidxDeviceId, stream);
    sd::DebugHelper::checkErrorCode(stream, "sortByValue(...) failed");
    sd::NDArray::registerSpecialUse({x, y}, {x, y});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}
