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
#include <system/Environment.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <system/selective_rendering.h>

#if NOT_EXCLUDED(OP_relative_position_bias) || NOT_EXCLUDED(OP_apply_alibi)

namespace sd {
namespace detail {
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
}  // namespace sd

namespace sd {
namespace ops {
namespace helpers {

namespace {

static bool rpbIsDenseC_(NDArray* arr) {
    if (arr == nullptr || arr->ordering() != 'c') return false;
    sd::LongType* info = arr->shapeInfo();
    if (!shape::strideDescendingCAscendingF(info)) return false;
    const int rank = shape::rank(info);
    const sd::LongType* shp = shape::shapeOf(info);
    const sd::LongType* str = shape::stride(info);
    sd::LongType expected = 1;
    for (int d = rank - 1; d >= 0; --d) {
        if (shp[d] > 1 && str[d] != expected) return false;
        expected *= shp[d];
    }
    return true;
}

template <typename Fn>
static void rpbRunSpinOrParallel_(sd::LongType numItems, sd::LongType workElems, Fn&& runRange) {
    if (numItems <= 0) return;
    if (numItems == 1 || workElems < 4096) {
        runRange(0, numItems);
        return;
    }
    const bool preferWide = workElems > 65536;
    const sd::LongType physMax = std::min<sd::LongType>(
        preferWide ? 16 : 8,
        std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::Environment::getInstance().maxMasterThreads())));
    const int nW = static_cast<int>(std::min<sd::LongType>(physMax, numItems));
    if (nW >= 2) {
        struct SpinCtx {
            Fn* fn;
            sd::LongType total;
            int workers;
        } ctx{&runRange, numItems, nW};
        auto spinFn = +[](int taskId, void* raw) {
            auto* c = static_cast<SpinCtx*>(raw);
            const sd::LongType r0 = (static_cast<sd::LongType>(taskId) * c->total) / c->workers;
            const sd::LongType r1 = (static_cast<sd::LongType>(taskId + 1) * c->total) / c->workers;
            if (r0 < r1) (*c->fn)(r0, r1);
        };
        const bool ran = preferWide
                             ? (nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                                sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx))
                             : sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
        if (ran) return;
    }
    auto work = PRAGMA_THREADS_FOR { runRange(start, stop); };
    samediff::Threads::parallel_tad(work, 0, numItems, 1, std::min<sd::LongType>(numItems, physMax));
}

}  // namespace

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
    const sd::LongType seq = zShape[rank - 2];
    const sd::LongType kv = zShape[rank - 1];
    const sd::LongType plane = seq * kv;

    if (rpbIsDenseC_(output) && (scores == nullptr || rpbIsDenseC_(scores))) {
        const sd::LongType totalSeqRows = length / kv;
        rpbRunSpinOrParallel_(totalSeqRows, length, [&](sd::LongType sr0, sd::LongType sr1) {
            for (sd::LongType sr = sr0; sr < sr1; ++sr) {
                const sd::LongType row = sr / seq;
                const sd::LongType sq = sr % seq;
                const T* xRow = x != nullptr ? x + sr * kv : nullptr;
                T* zRow = z + sr * kv;
                if (row < biasedRows) {
                    const float coeff = coefficient[row % heads];
                    if (xRow != nullptr) {
                        for (sd::LongType sk = 0; sk < kv; ++sk) {
                            zRow[sk] = static_cast<T>(
                                alibiBiasedValue(static_cast<double>(xRow[sk]), coeff, sq, sk, symmetric));
                        }
                    } else {
                        for (sd::LongType sk = 0; sk < kv; ++sk) {
                            zRow[sk] = static_cast<T>(alibiBiasedValue(0.0, coeff, sq, sk, symmetric));
                        }
                    }
                } else {
                    if (xRow != nullptr) {
                        if (zRow != xRow) std::memcpy(zRow, xRow, static_cast<size_t>(kv) * sizeof(T));
                    } else {
                        std::fill_n(zRow, kv, static_cast<T>(0));
                    }
                }
            }
        });
        return;
    }

    rpbRunSpinOrParallel_(length, length, [&](sd::LongType i0, sd::LongType i1) {
        sd::LongType coords[SD_MAX_RANK];
        for (sd::LongType linearIndex = i0; linearIndex < i1; ++linearIndex) {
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
    });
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

        rpbRunSpinOrParallel_(numHeads, static_cast<sd::LongType>(numHeads) * windowArea * windowArea,
                              [&](sd::LongType h0, sd::LongType h1) {
                                  for (sd::LongType h = h0; h < h1; ++h) {
                                      T* outHead = outputBuffer + h * outHeadStride;
                                      const T* biasCol = biasBuffer + h * biasTableStride1;

                                      for (sd::LongType i = 0; i < windowArea; i++) {
                                          T* outRow = outHead + i * outRowStride;
                                          const I* idxRow = indexBuffer + i * indexStride0;
                                          for (sd::LongType j = 0; j < windowArea; j++) {
                                              const sd::LongType relIdx = clampRelativePositionRow(
                                                  static_cast<sd::LongType>(idxRow[j * indexStride1]),
                                                  numRelPos);
                                              outRow[j * outColStride] = biasCol[relIdx * biasTableStride0];
                                          }
                                      }
                                  }
                              });
    } else {
        // Compute relative position index on-the-fly
        // For 2D window: relative position = (row_diff + windowSize - 1) * (2*windowSize - 1) + (col_diff + windowSize - 1)
        const sd::LongType maxRelDist = 2 * static_cast<sd::LongType>(windowSize) - 1;

        rpbRunSpinOrParallel_(numHeads, static_cast<sd::LongType>(numHeads) * windowArea * windowArea,
                              [&](sd::LongType h0, sd::LongType h1) {
                                  for (sd::LongType h = h0; h < h1; ++h) {
                                      T* outHead = outputBuffer + h * outHeadStride;
                                      const T* biasCol = biasBuffer + h * biasTableStride1;

                                      for (sd::LongType i = 0; i < windowArea; i++) {
                                          const sd::LongType iRow = i / windowSize;
                                          const sd::LongType iCol = i % windowSize;
                                          T* outRow = outHead + i * outRowStride;

                                          for (sd::LongType j = 0; j < windowArea; j++) {
                                              const sd::LongType jRow = j / windowSize;
                                              const sd::LongType jCol = j % windowSize;

                                              const sd::LongType rowDiff = iRow - jRow + windowSize - 1;
                                              const sd::LongType colDiff = iCol - jCol + windowSize - 1;
                                              // A table with fewer than (2*windowSize-1)^2 rows is clamped, not overrun.
                                              const sd::LongType relIdx =
                                                  clampRelativePositionRow(rowDiff * maxRelDist + colDiff, numRelPos);

                                              outRow[j * outColStride] = biasCol[relIdx * biasTableStride0];
                                          }
                                      }
                                  }
                              });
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
