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
// Split from NativeOps.cu to reduce object file size for SD_GCC_FUNCTRACE builds
// Contains: sort, sortByKey, sortByValue, sortTad, sortTadByKey, sortTadByValue
//

#include <cuda.h>
#include <array/NDArray.h>

#include <execution/LaunchContext.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/DebugHelper.h>
#include <legacy/NativeOps.h>
#include <loops/special_kernels.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <ops/specials_cuda.h>
#include <system/common.h>
#include <array/ArrayOptions.h>
#include <helpers/shape.h>
#include <execution/cuda/LaunchDims.h>

#include <string>

namespace {

// Power-of-two arrays up to this length run the power-of-two bitonic network, any other length the arbitrary-length one.
constexpr sd::LongType SORT_BITONIC_MAX_LENGTH = static_cast<sd::LongType>(1024) * 1024 * 10;

// the stream a sort runs on: the caller's, else the default context's
cudaStream_t *sortStream(sd::Pointer *extraPointers) {
  if (extraPointers != nullptr && extraPointers[1] != nullptr) {
    return reinterpret_cast<cudaStream_t *>(extraPointers[1]);
  }
  return sd::LaunchContext::defaultContext()->getCudaStream();
}

bool isPowerOfTwo(sd::LongType length) { return length > 0 && (length & (length - 1)) == 0; }

// the next power of two at or above length (length > 1), doubled: the bound of the window loop of the arbitrary-length
// network, whose last window is the next power of two itself
sd::LongType windowBound(sd::LongType length) {
  sd::LongType bound = 2;
  while (bound < length) bound <<= 1;
  return bound << 1;
}

}  // namespace

// ADR-0141 ORDER stability fix. sortByKey/sortByValue/sortTadByKey/sortTadByValue's
// compare-exchange kernels (loops/cuda/specials/bitonicSortStep.cu, bitonicArbitraryStep.cu,
// oesTad.cu) swap the paired value array in lockstep with the key array but tracked no
// original-index, so a chain of swaps through unequal neighbors could reorder two elements
// sharing an equal key relative to each other, even though equal keys are never swapped
// directly against each other -- confirmed by construction with a 4-element duplicate-key
// trace. Every step kernel now takes an extra `vidx` scratch buffer, seeded with each
// element's own original position once by this kernel before the first compare-exchange step
// and carried in lockstep with every swap; the step kernels fall back to it (ascending,
// regardless of `descending`) only when two keys compare bit-equal, which is a strict total
// order once combined with the dtype compare, independent of the swap network's own traversal.
static SD_KERNEL void legacySortOriginalIndexInitKernel(sd::LongType *vidx, sd::LongType length) {
  const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;
  for (sd::LongType i = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < length; i += step) {
    vidx[i] = i;
  }
}

namespace {

// Allocates the tie-break buffer above on sd::memory::CudaMemoryPool -- the same pool-based,
// stream-ordered allocator PointersManager::allocateDevMem falls back to when no workspace is
// attached (see helpers/cuda/PointersManager.cu), called directly here (not through
// PointersManager) so the allocation is ordered on the EXACT stream the step kernels already
// launch on (`stream`, resolved by sortStream() above from the caller's extraPointers), rather
// than on whatever stream a LaunchContext might separately resolve. Never a per-call
// cudaMalloc: a raw cudaMalloc here would also be unsafe under CUDA graph capture, which this
// sort can run inside (legacy_sort_by_key/_by_value are ordinary SameDiff ops).
sd::LongType *allocateOriginalIndex(cudaStream_t *stream, sd::LongType length, int *outDeviceId) {
  int deviceId = 0;
  cudaGetDevice(&deviceId);

  // actualDeviceId: allocate() may fail over this request to a different device (or to
  // pinned host memory, surfaced as a device id too) under memory pressure -- the AGENTS.md
  // multi-GPU failover contract this pool already implements. free() must be told whichever
  // device the allocation actually landed on, not the one requested, or it looks up the wrong
  // per-device pool bookkeeping. The step kernels below only ever dereference `vidx` through
  // the stream it was ordered on, never assume a specific device, so failover placement is safe.
  int actualDeviceId = deviceId;
  auto &pool = sd::memory::CudaMemoryPool::getInstance();
  auto vidx = reinterpret_cast<sd::LongType *>(
      pool.allocate(static_cast<size_t>(length) * sizeof(sd::LongType), deviceId, *stream, &actualDeviceId));
  if (vidx == nullptr) THROW_EXCEPTION("legacy sort: failed to allocate the original-index tie-break buffer");
  *outDeviceId = actualDeviceId;

  dim3 initDims = getSortFullDims(length);
  legacySortOriginalIndexInitKernel<<<initDims.x, initDims.y, 0, *stream>>>(vidx, length);
  // checkErrorCode already no-ops under graph capture (streamIsBeingCaptured is its
  // ground-truth authority) -- no separate guard needed here, matching every other launch in this file.
  sd::DebugHelper::checkErrorCode(stream, "legacySortOriginalIndexInitKernel failed");
  return vidx;
}

void freeOriginalIndex(sd::LongType *vidx, int deviceId, cudaStream_t *stream) {
  if (vidx == nullptr) return;
  sd::memory::CudaMemoryPool::getInstance().free(vidx, deviceId, *stream);
}

}  // namespace

void sort(sd::Pointer *extraPointers, OpaqueNDArray x, bool descending) {
  try {
    cudaStream_t *stream = sortStream(extraPointers);

    const sd::LongType *xShapeInfo = x->shapeInfo();
    auto xLength = shape::length(xShapeInfo);
    auto xType = sd::ArrayOptions::dataType(xShapeInfo);

    // nothing to order: no step kernel could be launched for it (and getSortFullDims divides by the length)
    if (xLength <= 1) return;

    sd::NDArray::prepareSpecialUse({x}, {x});
    const sd::LongType *dXShapeInfo = x->specialShapeInfo();
    dim3 launchDims = getSortFullDims(xLength);

    // A sort is a move, so equal keys (+0/-0, NaN payloads, duplicates) must land in the composite
    // (key, original index) order the CPU's sortInLegacyOrder produces. sort() therefore runs the same
    // paired networks as sortByKey, with the original-index tie-break `vidx` and NO carried payload:
    // y == nullptr makes the Key kernels skip the y exchange (and never read yShapeInfo), so x and
    // vidx are all a sort moves. The Key kernels' Y slot is X only to name an existing instantiation.
    int vidxDeviceId = 0;
    sd::LongType *vidx = allocateOriginalIndex(stream, xLength, &vidxDeviceId);

    if (isPowerOfTwo(xLength) && xLength <= SORT_BITONIC_MAX_LENGTH) {
      for (sd::LongType k = 2; k <= xLength; k <<= 1) {
        for (sd::LongType j = k >> 1; j > 0; j >>= 1) {
          BUILD_SINGLE_SELECTOR_TWICE(xType, bitonicSortStepGenericKey,
                                      (launchDims, stream, x->specialBuffer(), dXShapeInfo, nullptr, nullptr,
                                       vidx, j, k, xLength, descending),
                                      SD_COMMON_TYPES);
        }
      }
    } else {
      const sd::LongType max = windowBound(xLength);

      for (sd::LongType window = 2; window < max; window <<= 1) {
        sd::LongType n = window;
        int rev = 0;
        do {
          BUILD_SINGLE_SELECTOR_TWICE(xType, bitonicArbitraryStepGenericKey,
                                      (launchDims, stream, x->specialBuffer(), dXShapeInfo, nullptr, nullptr,
                                       vidx, n, xLength, rev, descending),
                                      SD_COMMON_TYPES);
          n >>= 1;
          rev = 1;
        } while (n > 1);
      }
    }

    freeOriginalIndex(vidx, vidxDeviceId, stream);
    sd::DebugHelper::checkErrorCode(stream, "sort(...) failed");
    sd::NDArray::registerSpecialUse({x}, {x});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void sortByKey(sd::Pointer *extraPointers, OpaqueNDArray x, OpaqueNDArray y, bool descending) {
  try {
    cudaStream_t *stream = sortStream(extraPointers);

    const sd::LongType *xShapeInfo = x->shapeInfo();
    const sd::LongType *yShapeInfo = y->shapeInfo();

    auto xLength = shape::length(xShapeInfo);
    auto yLength = shape::length(yShapeInfo);
    auto xType = sd::ArrayOptions::dataType(xShapeInfo);
    auto yType = sd::ArrayOptions::dataType(yShapeInfo);

    if (shape::isEmptyConst(xShapeInfo) || shape::isEmptyConst(yShapeInfo)) return;
    if (xLength != yLength) THROW_EXCEPTION("sortByKey: keys and values must have the same size");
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
          BUILD_DOUBLE_SELECTOR(xType, yType, bitonicSortStepGenericKey,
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
          BUILD_DOUBLE_SELECTOR(xType, yType, bitonicArbitraryStepGenericKey,
                                (launchDims, stream, x->specialBuffer(), dXShapeInfo, y->specialBuffer(), dyShapeInfo,
                                 vidx, n, xLength, rev, descending),
                                SD_COMMON_TYPES, SD_COMMON_TYPES);
          n >>= 1;
          rev = 1;
        } while (n > 1);
      }
    }

    freeOriginalIndex(vidx, vidxDeviceId, stream);
    sd::DebugHelper::checkErrorCode(stream, "sortByKey(...) failed");
    sd::NDArray::registerSpecialUse({x, y}, {x, y});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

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

    BUILD_DOUBLE_SELECTOR(xType, yType, oesTadGenericKey,
                          (launchDims, stream, x->specialBuffer(), dXShapeInfo, y->specialBuffer(), dyShapeInfo, vidx,
                           dimensionPtr, dimensionLength, tadPack->platformShapeInfo(), tadPack->platformOffsets(), descending),
                          SD_COMMON_TYPES, SD_COMMON_TYPES);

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

    BUILD_DOUBLE_SELECTOR(xType, yType, oesTadGenericKey,
                          (launchDims, stream, y->specialBuffer(), dyShapeInfo, x->specialBuffer(), dXShapeInfo, vidx,
                           dimensionPtr, dimensionLength, tadPack->platformShapeInfo(), tadPack->platformOffsets(), descending),
                          SD_COMMON_TYPES, SD_COMMON_TYPES);

    freeOriginalIndex(vidx, vidxDeviceId, stream);
    sd::DebugHelper::checkErrorCode(stream, "sortTadByValue(...) failed");
    sd::NDArray::registerSpecialUse({x, y}, {x, y});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void sortTad(sd::Pointer *extraPointers, OpaqueNDArray x,
             sd::LongType *dimension, sd::LongType dimensionLength,
             sd::LongType *tadShapeInfo, sd::LongType *tadOffsets, bool descending) {
  try {
    cudaStream_t *stream = sortStream(extraPointers);

    sd::LongType *xShapeInfo = x->shapeInfo();
    auto xType = sd::ArrayOptions::dataType(xShapeInfo);

    // no TAD to sort, and no launch of no blocks
    if (shape::isEmptyConst(xShapeInfo) || shape::length(xShapeInfo) == 0) return;

    // Ensure data is synced to device before sorting
    x->prepareSpecialUse({x}, {x});
    sd::LongType *dXShapeInfo = x->specialShapeInfo();

    auto tadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(xShapeInfo, dimension, dimensionLength);
    auto numTads = tadPack->numberOfTads();
    if (numTads == 0) return;

    dim3 launchDims = getSortTadLarge(numTads);
    BUILD_SINGLE_SELECTOR(
        xType, oesTadGeneric,
        (launchDims, stream, x->specialBuffer(), dXShapeInfo, dimension, dimensionLength,
         tadPack->specialShapeInfo(), tadPack->specialOffsets(), descending),
        SD_COMMON_TYPES);

    sd::DebugHelper::checkErrorCode(stream, "sortTad(...) failed");

    x->registerSpecialUse({x}, {x});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}
