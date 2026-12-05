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
// @author Eclipse Deeplearning4j
//

#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/relative_position_bias.h>
#include <system/selective_rendering.h>

#if NOT_EXCLUDED(OP_relative_position_bias) || NOT_EXCLUDED(OP_apply_alibi)

namespace sd {
namespace ops {
namespace helpers {

// Launch geometry: the named entry "relative_position_bias" (default 256 threads per block, one
// block per 256 elements, grid capped at 2^31 - 1, no dynamic shared memory). The kernels are
// grid-stride, so any grid covers the full logical range; getGridStrideLaunchDims validates the
// GRID/BLOCK/SHARED_MEM_SIZE_RELATIVE_POSITION_BIAS overrides and never truncates the block count.
static dim3 relativePositionBiasLaunchDims(sd::LongType total) {
    return getGridStrideLaunchDims("relative_position_bias", total);
}

// The ALiBi bias of apply_alibi and of relative_position_bias's ALiBi mode, over the logical (C-order)
// index of output ([..., seq, kv], rank >= 2): row r = index / (seq * kv) takes coefficient r % heads
// while r < biasedRows and stores T(alibiBiasedValue(base, coefficient, sq, sk, symmetric)); every other
// row stores T(base). base is the score at the element's coordinate, or 0 without scores. scores (when
// present) has output's shape and each array is addressed through its own strides. scores and output
// may be one array (each element is read and then written by the one thread that owns it), so neither
// pointer is restrict-qualified.
template <typename T>
SD_KERNEL static void alibiBiasKernel(const T* scores, const sd::LongType* scoresShapeInfo, T* output,
                                      const sd::LongType* outputShapeInfo, const float* coefficients,
                                      const sd::LongType heads, const sd::LongType biasedRows,
                                      const bool symmetric) {
    const int rank = shape::rank(outputShapeInfo);
    const sd::LongType* zShape = shape::shapeOf(outputShapeInfo);
    const sd::LongType* zStrides = shape::stride(outputShapeInfo);
    const sd::LongType* xStrides = scores != nullptr ? shape::stride(scoresShapeInfo) : nullptr;
    const sd::LongType length = shape::length(outputShapeInfo);
    const sd::LongType plane = zShape[rank - 2] * zShape[rank - 1];
    const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;

    for (sd::LongType linearIndex = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
         linearIndex < length; linearIndex += step) {
        sd::LongType coords[SD_MAX_RANK];
        INDEX2COORDS(linearIndex, rank, zShape, coords);
        sd::LongType zOffset = 0;
        COORDS2INDEX(rank, zStrides, coords, zOffset);
        double value = 0.0;
        if (scores != nullptr) {
            sd::LongType xOffset = 0;
            COORDS2INDEX(rank, xStrides, coords, xOffset);
            value = static_cast<double>(scores[xOffset]);
        }
        const sd::LongType row = linearIndex / plane;
        if (row < biasedRows) {
            value = alibiBiasedValue(value, coefficients[row % heads], coords[rank - 2], coords[rank - 1], symmetric);
        }
        output[zOffset] = static_cast<T>(value);
    }
}

template <typename T>
static void alibiBiasCuda_(sd::LaunchContext* context, NDArray* scores, NDArray* output, const float* coefficients,
                           sd::LongType heads, sd::LongType biasedRows, bool symmetric) {
    const sd::LongType length = output->lengthOf();
    const T* scoresBuffer = scores != nullptr ? scores->specialBufferasT<T>() : nullptr;
    const sd::LongType* scoresShapeInfo = scores != nullptr ? scores->specialShapeInfo() : nullptr;
    T* outputBuffer = output->specialBufferasT<T>();
    const sd::LongType* outputShapeInfo = output->specialShapeInfo();

    auto* stream = context->getCudaStream();
    const dim3 launchDims = relativePositionBiasLaunchDims(length);
    alibiBiasKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
        scoresBuffer, scoresShapeInfo, outputBuffer, outputShapeInfo, coefficients, heads, biasedRows, symmetric);
    if (!DebugHelper::streamIsBeingCaptured(stream)) {
        DebugHelper::checkGlobalErrorCode("alibiBiasKernel failed");
    }
}

BUILD_SINGLE_TEMPLATE(void alibiBiasCuda_,
                      (sd::LaunchContext* context, NDArray* scores, NDArray* output, const float* coefficients,
                       sd::LongType heads, sd::LongType biasedRows, bool symmetric),
                      SD_FLOAT_TYPES);

// The coefficients are host-computed metadata: PointersManager uploads them on the context stream
// (from pinned staging outside capture, from the capture host workspace inside it, so a captured graph
// replays the upload from memory that outlives the call) and frees them stream-ordered. Nothing here
// synchronizes or touches a host tensor buffer.
static void alibiBias(sd::LaunchContext* context, NDArray* scores, NDArray* output,
                      const std::vector<float>& coefficients, sd::LongType heads, sd::LongType biasedRows,
                      bool symmetric) {
    if (output->rankOf() < 2) THROW_EXCEPTION("ALiBi bias: the biased array must have rank >= 2 ([..., seq, kv])");
    if (scores != nullptr && (!scores->isSameShape(output) || scores->dataType() != output->dataType())) {
        THROW_EXCEPTION("ALiBi bias: the scores and the output must have one shape and one data type");
    }
    if (heads < 0 || biasedRows < 0 || static_cast<sd::LongType>(coefficients.size()) != heads ||
        (biasedRows > 0 && heads == 0)) {
        THROW_EXCEPTION("ALiBi bias: one coefficient per head, and a head for every biased row, are required");
    }
    if (output->lengthOf() == 0) return;

    PointersManager manager(context, "alibiBias");
    const auto* deviceCoefficients = reinterpret_cast<const float*>(
        manager.replicatePointer(coefficients.data(), coefficients.size() * sizeof(float)));

    NDArray::prepareSpecialUse({output}, {scores});
    BUILD_SINGLE_SELECTOR(output->dataType(), alibiBiasCuda_,
                          (context, scores, output, deviceCoefficients, heads, biasedRows, symmetric),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({output}, {scores});
}

#if NOT_EXCLUDED(OP_relative_position_bias)
// Gather-family out-of-range contract: clamp into [0, rows - 1]; negative ids
// are not wrapped. The generic op guarantees rows > 0 in learned mode.
static SD_INLINE SD_HOST_DEVICE sd::LongType clampRelativePositionRow(sd::LongType value, sd::LongType rows) {
    return value < 0 ? 0 : (value >= rows ? rows - 1 : value);
}

// I is the relative-position index storage type (SD_INDEXING_TYPES). When
// hasIndex is false the ids are computed on the fly and the index pointer is null.
template <typename T, typename I>
SD_KERNEL static void relativePositionBiasLearnedKernel(
    const T* biasTable,
    const I* relativePositionIndex,
    T* output,
    const sd::LongType numHeads,
    const sd::LongType windowSize,
    const sd::LongType windowArea,
    const sd::LongType numRelPos,
    const bool hasIndex,
    const sd::LongType biasTableStride0,
    const sd::LongType biasTableStride1,
    const sd::LongType indexStride0,
    const sd::LongType indexStride1,
    const sd::LongType outHeadStride,
    const sd::LongType outRowStride,
    const sd::LongType outColStride) {

    const sd::LongType planeSize = windowArea * windowArea;
    const sd::LongType total = numHeads * planeSize;
    const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;

    for (sd::LongType linearIndex = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
         linearIndex < total; linearIndex += step) {
        const sd::LongType h = linearIndex / planeSize;
        const sd::LongType i = (linearIndex / windowArea) % windowArea;
        const sd::LongType j = linearIndex % windowArea;

        sd::LongType relIdx;
        if (hasIndex && relativePositionIndex != nullptr) {
            relIdx = static_cast<sd::LongType>(relativePositionIndex[i * indexStride0 + j * indexStride1]);
        } else {
            // Compute on the fly
            const sd::LongType maxRelDist = 2 * windowSize - 1;
            const sd::LongType iRow = i / windowSize;
            const sd::LongType iCol = i % windowSize;
            const sd::LongType jRow = j / windowSize;
            const sd::LongType jCol = j % windowSize;
            const sd::LongType rowDiff = iRow - jRow + windowSize - 1;
            const sd::LongType colDiff = iCol - jCol + windowSize - 1;
            relIdx = rowDiff * maxRelDist + colDiff;
        }
        relIdx = clampRelativePositionRow(relIdx, numRelPos);

        output[h * outHeadStride + i * outRowStride + j * outColStride] =
            biasTable[relIdx * biasTableStride0 + h * biasTableStride1];
    }
}

template <typename T, typename I>
static void relativePositionBiasLearnedCuda_(sd::LaunchContext* context,
                                              NDArray* biasTable,
                                              NDArray* relativePositionIndex,
                                              NDArray* output,
                                              int numHeads,
                                              int windowSize) {
    const sd::LongType windowArea = static_cast<sd::LongType>(windowSize) * windowSize;
    const sd::LongType total = static_cast<sd::LongType>(numHeads) * windowArea * windowArea;
    if (total <= 0) return;

    const bool hasIndex = relativePositionIndex != nullptr;
    const T* biasBuffer = biasTable->specialBufferasT<T>();
    T* outputBuffer = output->specialBufferasT<T>();
    const I* indexBuffer = hasIndex ? relativePositionIndex->specialBufferasT<I>() : nullptr;

    const sd::LongType numRelPos = biasTable->sizeAt(0);
    const auto biasTableStride0 = biasTable->strideAt(0);
    const auto biasTableStride1 = biasTable->strideAt(1);

    sd::LongType indexStride0 = 0, indexStride1 = 0;
    if (hasIndex) {
        indexStride0 = relativePositionIndex->strideAt(0);
        indexStride1 = relativePositionIndex->strideAt(1);
    }

    const auto outHeadStride = output->strideAt(0);
    const auto outRowStride = output->strideAt(1);
    const auto outColStride = output->strideAt(2);

    auto* stream = context->getCudaStream();
    const dim3 launchDims = relativePositionBiasLaunchDims(total);
    relativePositionBiasLearnedKernel<T, I>
        <<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
            biasBuffer, indexBuffer, outputBuffer,
            numHeads, windowSize, windowArea, numRelPos, hasIndex,
            biasTableStride0, biasTableStride1,
            indexStride0, indexStride1,
            outHeadStride, outRowStride, outColStride);
    if (!DebugHelper::streamIsBeingCaptured(stream)) {
        DebugHelper::checkGlobalErrorCode("relativePositionBiasLearnedKernel failed");
    }
}

void relativePositionBias(sd::LaunchContext* context,
                           NDArray* biasTable,
                           NDArray* relativePositionIndex,
                           NDArray* output,
                           int numHeads,
                           int windowSize,
                           bool useAlibi) {

    if (useAlibi) {
        // Head h is row h of the [numHeads, seq, seq] output: slope[h] * (j - i), with no scores.
        if (numHeads < 0) THROW_EXCEPTION("relative_position_bias: the ALiBi head count must be nonnegative");
        alibiBias(context, nullptr, output, alibiSlopes(numHeads), numHeads, numHeads, false);
        return;
    }

    // Dispatch on the real index storage type; the computed-id path (no index
    // tensor) runs with the INT64 instantiation and never reads an index buffer.
    NDArray* index =
        (relativePositionIndex != nullptr && !relativePositionIndex->isEmpty()) ? relativePositionIndex : nullptr;
    const auto indexType = index != nullptr ? index->dataType() : sd::DataType::INT64;

    NDArray::prepareSpecialUse({output}, {biasTable, index});
    BUILD_DOUBLE_SELECTOR(output->dataType(), indexType, relativePositionBiasLearnedCuda_,
                          (context, biasTable, index, output, numHeads, windowSize),
                          SD_FLOAT_TYPES, SD_INDEXING_TYPES);
    NDArray::registerSpecialUse({output}, {biasTable, index});
}

BUILD_DOUBLE_TEMPLATE(void relativePositionBiasLearnedCuda_,
                      (sd::LaunchContext* context, NDArray* biasTable, NDArray* relativePositionIndex,
                       NDArray* output, int numHeads, int windowSize),
                      SD_FLOAT_TYPES, SD_INDEXING_TYPES);
#endif

#if NOT_EXCLUDED(OP_apply_alibi)
// The generic op validated the [batch, heads, seq, kv] scores and numHeads in [0, heads].
void applyAlibi(sd::LaunchContext* context, NDArray* scores, NDArray* output, sd::LongType numHeads) {
    std::vector<float> negativeSlopes = alibiSlopes(numHeads);
    for (auto& slope : negativeSlopes) slope = -slope;
    alibiBias(context, scores, output, negativeSlopes, numHeads, scores->sizeAt(0) * numHeads, true);
}
#endif

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
