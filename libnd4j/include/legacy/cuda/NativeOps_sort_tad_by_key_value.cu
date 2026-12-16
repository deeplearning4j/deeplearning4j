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
// Split from NativeOps_sort.cu to avoid MSVC C1060 heap exhaustion on Windows CUDA.
// Contains: sortTadByKey, sortTadByValue (sharing a single oesTadGenericKey selector).
//

#include <cuda.h>
#include <array/ArrayOptions.h>
#include <array/NDArray.h>
#include <execution/LaunchContext.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/DebugHelper.h>
#include <helpers/shape.h>
#include <legacy/NativeOps.h>
#include <legacy/cuda/NativeOps_sort_helpers.h>
#include <loops/special_kernels.h>
#include <ops/specials_cuda.h>
#include <system/common.h>

using sd::legacy_sort_detail::allocateOriginalIndex;
using sd::legacy_sort_detail::freeOriginalIndex;
using sd::legacy_sort_detail::sortStream;

namespace {

void launchOesTadGenericKey(sd::DataType keyType, sd::DataType valType, dim3 &launchDims, cudaStream_t *stream,
                            void *keyBuf, const sd::LongType *keyShapeInfo, void *valBuf,
                            const sd::LongType *valShapeInfo, sd::LongType *vidx, sd::LongType *dimensionPtr,
                            sd::LongType dimensionLength, const sd::LongType *tadShapeInfo,
                            const sd::LongType *tadOffsets, bool descending) {
  BUILD_DOUBLE_SELECTOR(keyType, valType, oesTadGenericKey,
                        (launchDims, stream, keyBuf, keyShapeInfo, valBuf, valShapeInfo, vidx, dimensionPtr,
                         dimensionLength, tadShapeInfo, tadOffsets, descending),
                        SD_COMMON_TYPES, SD_COMMON_TYPES);
}

}  // namespace

void sortTadByKey(sd::Pointer *extraPointers, OpaqueNDArray x, OpaqueNDArray y, OpaqueNDArray dimension, bool descending) {
  try {
    cudaStream_t *stream = sortStream(extraPointers);

    sd::LongType *xShapeInfo = x->shapeInfo();
    const sd::LongType *yShapeInfo = y->shapeInfo();

    auto xType = sd::ArrayOptions::dataType(xShapeInfo);
    auto yType = sd::ArrayOptions::dataType(yShapeInfo);

    // no TAD to sort, and no launch of no blocks
    if (shape::isEmptyConst(xShapeInfo) || shape::length(xShapeInfo) == 0) return;
    // the kernel addresses both arrays through the keys' TAD shape and offsets
    if (!shape::haveSameShapeAndStrides(xShapeInfo, yShapeInfo))
      THROW_EXCEPTION("sortTadByKey: keys and values must have the same shape and strides");

    auto dimensionPtr = reinterpret_cast<sd::LongType *>(dimension->buffer());
    sd::LongType dimensionLength = static_cast<sd::LongType>(shape::length(dimension->shapeInfo()));

    auto tadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(xShapeInfo, dimensionPtr, dimensionLength);
    auto numTads = tadPack->numberOfTads();
    if (numTads == 0) return;

    sd::NDArray::prepareSpecialUse({x, y}, {x, y});
    const sd::LongType *dXShapeInfo = x->specialShapeInfo();
    const sd::LongType *dyShapeInfo = y->specialShapeInfo();
    dim3 launchDims = getSortTadDims(numTads);

    // Dense logical scratch: execOesTadKernelKey addresses row r at
    // vidx + r * tadLength, never through the operand's physical view strides.
    sd::LongType xFlatLength = shape::length(xShapeInfo);
    int vidxDeviceId = 0;
    sd::LongType *vidx = allocateOriginalIndex(stream, xFlatLength, &vidxDeviceId);

    launchOesTadGenericKey(xType, yType, launchDims, stream, x->specialBuffer(), dXShapeInfo, y->specialBuffer(),
                           dyShapeInfo, vidx, dimensionPtr, dimensionLength, tadPack->platformShapeInfo(),
                           tadPack->platformOffsets(), descending);

    freeOriginalIndex(vidx, vidxDeviceId, stream);
    sd::DebugHelper::checkErrorCode(stream, "sortTadByKey(...) failed");
    sd::NDArray::registerSpecialUse({x, y}, {x, y});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void sortTadByValue(sd::Pointer *extraPointers, OpaqueNDArray x, OpaqueNDArray y, OpaqueNDArray dimension, bool descending) {
  try {
    cudaStream_t *stream = sortStream(extraPointers);

    sd::LongType *xShapeInfo = x->shapeInfo();
    const sd::LongType *yShapeInfo = y->shapeInfo();

    // the values are the keys of the kernel: it reads the second array first
    auto xType = sd::ArrayOptions::dataType(yShapeInfo);
    auto yType = sd::ArrayOptions::dataType(xShapeInfo);

    // no TAD to sort, and no launch of no blocks
    if (shape::isEmptyConst(xShapeInfo) || shape::length(xShapeInfo) == 0) return;
    // the kernel addresses both arrays through one TAD shape and offsets (x's)
    if (!shape::haveSameShapeAndStrides(xShapeInfo, yShapeInfo))
      THROW_EXCEPTION("sortTadByValue: keys and values must have the same shape and strides");

    auto dimensionPtr = reinterpret_cast<sd::LongType *>(dimension->buffer());
    sd::LongType dimensionLength = static_cast<sd::LongType>(shape::length(dimension->shapeInfo()));

    auto tadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(xShapeInfo, dimensionPtr, dimension->lengthOf());
    auto numTads = tadPack->numberOfTads();
    if (numTads == 0) return;

    sd::NDArray::prepareSpecialUse({x, y}, {x, y});
    const sd::LongType *dXShapeInfo = x->specialShapeInfo();
    const sd::LongType *dyShapeInfo = y->specialShapeInfo();
    dim3 launchDims = getSortTadDims(numTads);

    // Dense logical scratch covers every TAD in either operand order; only
    // the x/y data, never vidx, is addressed through tadOffsets/strides.
    sd::LongType xFlatLength = shape::length(xShapeInfo);
    int vidxDeviceId = 0;
    sd::LongType *vidx = allocateOriginalIndex(stream, xFlatLength, &vidxDeviceId);

    launchOesTadGenericKey(xType, yType, launchDims, stream, y->specialBuffer(), dyShapeInfo, x->specialBuffer(),
                           dXShapeInfo, vidx, dimensionPtr, dimensionLength, tadPack->platformShapeInfo(),
                           tadPack->platformOffsets(), descending);

    freeOriginalIndex(vidx, vidxDeviceId, stream);
    sd::DebugHelper::checkErrorCode(stream, "sortTadByValue(...) failed");
    sd::NDArray::registerSpecialUse({x, y}, {x, y});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}
