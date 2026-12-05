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

#include <execution/Threads.h>
#include <helpers/LoopsCoordsHelper.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/relative_position_bias.h>

#include <cmath>
#include <system/selective_rendering.h>

#if NOT_EXCLUDED(OP_relative_position_bias) || NOT_EXCLUDED(OP_apply_alibi)

namespace sd {
namespace ops {
namespace helpers {

// The ALiBi bias of apply_alibi and of relative_position_bias's ALiBi mode, over the logical (C-order) index of
// output ([..., seq, kv], rank >= 2): row r = index / (seq * kv) takes coefficient r % heads while r < biasedRows
// and stores T(alibiBiasedValue(base, coefficient, sq, sk, symmetric)); every other row stores T(base). base is
// the score at the element's coordinate, or 0 without scores. scores (when present) has output's shape and each
// array is addressed through its own strides; scores and output may be one array, since every element is read
// before the same iteration writes it.
template <typename T>
static void alibiBias_(NDArray* scores, NDArray* output, const std::vector<float>& coefficients,
                       sd::LongType heads, sd::LongType biasedRows, bool symmetric) {
    const sd::LongType length = output->lengthOf();
    if (length == 0) return;

    const int rank = output->rankOf();
    const sd::LongType* zShape = shape::shapeOf(output->shapeInfo());
    const sd::LongType* zStrides = shape::stride(output->shapeInfo());
    const sd::LongType* xStrides = scores != nullptr ? shape::stride(scores->shapeInfo()) : nullptr;
    const T* x = scores != nullptr ? scores->bufferAsT<T>() : nullptr;
    T* z = output->bufferAsT<T>();
    const float* coefficient = coefficients.data();
    const sd::LongType plane = zShape[rank - 2] * zShape[rank - 1];

    auto func = PRAGMA_THREADS_FOR {
        sd::LongType coords[SD_MAX_RANK];
        for (sd::LongType linearIndex = start; linearIndex < stop; linearIndex += increment) {
            INDEX2COORDS(linearIndex, rank, zShape, coords);
            sd::LongType zOffset = 0;
            COORDS2INDEX(rank, zStrides, coords, zOffset);
            double value = 0.0;
            if (x != nullptr) {
                sd::LongType xOffset = 0;
                COORDS2INDEX(rank, xStrides, coords, xOffset);
                value = static_cast<double>(x[xOffset]);
            }
            const sd::LongType row = linearIndex / plane;
            if (row < biasedRows) {
                value = alibiBiasedValue(value, coefficient[row % heads], coords[rank - 2], coords[rank - 1],
                                         symmetric);
            }
            z[zOffset] = static_cast<T>(value);
        }
    };

    samediff::Threads::parallel_for(func, 0, length);
}

BUILD_SINGLE_TEMPLATE(void alibiBias_,
                      (NDArray* scores, NDArray* output, const std::vector<float>& coefficients,
                       sd::LongType heads, sd::LongType biasedRows, bool symmetric),
                      SD_FLOAT_TYPES);

static void alibiBias(NDArray* scores, NDArray* output, const std::vector<float>& coefficients,
                      sd::LongType heads, sd::LongType biasedRows, bool symmetric) {
    if (output->rankOf() < 2) THROW_EXCEPTION("ALiBi bias: the biased array must have rank >= 2 ([..., seq, kv])");
    if (scores != nullptr && (!scores->isSameShape(output) || scores->dataType() != output->dataType())) {
        THROW_EXCEPTION("ALiBi bias: the scores and the output must have one shape and one data type");
    }
    if (heads < 0 || biasedRows < 0 || static_cast<sd::LongType>(coefficients.size()) != heads ||
        (biasedRows > 0 && heads == 0)) {
        THROW_EXCEPTION("ALiBi bias: one coefficient per head, and a head for every biased row, are required");
    }

    NDArray::preparePrimaryUse({output}, {scores});
    BUILD_SINGLE_SELECTOR(output->dataType(), alibiBias_, (scores, output, coefficients, heads, biasedRows, symmetric),
                          SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({output}, {scores});
}

#if NOT_EXCLUDED(OP_relative_position_bias)
// Gather-family out-of-range contract: clamp into [0, rows - 1]; negative ids
// are not wrapped. The generic op guarantees rows > 0 in learned mode.
static SD_INLINE sd::LongType clampRelativePositionRow(sd::LongType value, sd::LongType rows) {
    return value < 0 ? 0 : (value >= rows ? rows - 1 : value);
}

// I is the relative-position index storage type (SD_INDEXING_TYPES). When no
// index tensor is supplied the ids are computed on the fly and I is unused.
template <typename T, typename I>
static void relativePositionBiasLearned_(sd::LaunchContext* context,
                                          NDArray* biasTable,
                                          NDArray* relativePositionIndex,
                                          NDArray* output,
                                          int numHeads,
                                          int windowSize) {

    const T* biasBuffer = biasTable->bufferAsT<T>();
    T* outputBuffer = output->bufferAsT<T>();

    const sd::LongType numRelPos = biasTable->sizeAt(0);
    const sd::LongType windowArea = static_cast<sd::LongType>(windowSize) * windowSize;

    // Get strides
    const auto biasTableStride0 = biasTable->strideAt(0);
    const auto biasTableStride1 = biasTable->strideAt(1);

    const auto outHeadStride = output->strideAt(0);
    const auto outRowStride = output->strideAt(1);
    const auto outColStride = output->strideAt(2);

    if (relativePositionIndex != nullptr && !relativePositionIndex->isEmpty()) {
        // Use precomputed relative position index
        const I* indexBuffer = relativePositionIndex->bufferAsT<I>();
        const auto indexStride0 = relativePositionIndex->strideAt(0);
        const auto indexStride1 = relativePositionIndex->strideAt(1);

        auto func = [&](uint64_t thread_id, int64_t start, int64_t stop, int64_t increment) {
            for (sd::LongType h = start; h < stop; h += increment) {
                T* outHead = outputBuffer + h * outHeadStride;

                for (sd::LongType i = 0; i < windowArea; i++) {
                    for (sd::LongType j = 0; j < windowArea; j++) {
                        const sd::LongType relIdx = clampRelativePositionRow(
                            static_cast<sd::LongType>(indexBuffer[i * indexStride0 + j * indexStride1]),
                            numRelPos);
                        T biasVal = biasBuffer[relIdx * biasTableStride0 + h * biasTableStride1];
                        outHead[i * outRowStride + j * outColStride] = biasVal;
                    }
                }
            }
        };

        samediff::Threads::parallel_for(func, 0, numHeads, 1);
    } else {
        // Compute relative position index on-the-fly
        // For 2D window: relative position = (row_diff + windowSize - 1) * (2*windowSize - 1) + (col_diff + windowSize - 1)
        const sd::LongType maxRelDist = 2 * static_cast<sd::LongType>(windowSize) - 1;

        auto func = [&](uint64_t thread_id, int64_t start, int64_t stop, int64_t increment) {
            for (sd::LongType h = start; h < stop; h += increment) {
                T* outHead = outputBuffer + h * outHeadStride;

                for (sd::LongType i = 0; i < windowArea; i++) {
                    const sd::LongType iRow = i / windowSize;
                    const sd::LongType iCol = i % windowSize;

                    for (sd::LongType j = 0; j < windowArea; j++) {
                        const sd::LongType jRow = j / windowSize;
                        const sd::LongType jCol = j % windowSize;

                        const sd::LongType rowDiff = iRow - jRow + windowSize - 1;
                        const sd::LongType colDiff = iCol - jCol + windowSize - 1;
                        // A table with fewer than (2*windowSize-1)^2 rows is clamped, not overrun.
                        const sd::LongType relIdx =
                            clampRelativePositionRow(rowDiff * maxRelDist + colDiff, numRelPos);

                        T biasVal = biasBuffer[relIdx * biasTableStride0 + h * biasTableStride1];
                        outHead[i * outRowStride + j * outColStride] = biasVal;
                    }
                }
            }
        };

        samediff::Threads::parallel_for(func, 0, numHeads, 1);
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
        alibiBias(nullptr, output, alibiSlopes(numHeads), numHeads, numHeads, false);
        return;
    }

    // Dispatch on the real index storage type; the computed-id path (no index
    // tensor) runs with the INT64 instantiation and never reads an index buffer.
    NDArray* index =
        (relativePositionIndex != nullptr && !relativePositionIndex->isEmpty()) ? relativePositionIndex : nullptr;
    const auto indexType = index != nullptr ? index->dataType() : sd::DataType::INT64;

    NDArray::preparePrimaryUse({output}, {biasTable, index});
    BUILD_DOUBLE_SELECTOR(output->dataType(), indexType, relativePositionBiasLearned_,
                          (context, biasTable, index, output, numHeads, windowSize),
                          SD_FLOAT_TYPES, SD_INDEXING_TYPES);
    NDArray::registerPrimaryUse({output}, {biasTable, index});
}
#endif

#if NOT_EXCLUDED(OP_apply_alibi)
// The generic op validated the [batch, heads, seq, kv] scores and numHeads in [0, heads].
void applyAlibi(sd::LaunchContext* context, NDArray* scores, NDArray* output, sd::LongType numHeads) {
    std::vector<float> negativeSlopes = alibiSlopes(numHeads);
    for (auto& slope : negativeSlopes) slope = -slope;
    alibiBias(scores, output, negativeSlopes, numHeads, scores->sizeAt(0) * numHeads, true);
}
#endif

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
