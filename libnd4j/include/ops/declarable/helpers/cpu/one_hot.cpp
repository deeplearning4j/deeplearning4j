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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 30.05.2019
//
// CPU implementation of one_hot helper
//

#include <execution/Threads.h>
#include <ops/declarable/helpers/one_hot.h>
#include <system/Environment.h>
#include <system/op_boilerplate.h>
#include <types/saturating_cast.h>
#include <algorithm>
#include <type_traits>

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
template <typename Fn>
static void ohRunSpinOrParallel_(LongType numItems, LongType totalElems, Fn&& fn) {
    if (numItems <= 1 || totalElems <= 8192) {
        if (numItems > 0) fn(0, numItems);
        return;
    }
    const LongType envMax = std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
    const LongType physMax = std::min<LongType>(16, envMax);
    using FnT = typename std::remove_reference<Fn>::type;
    struct SpinCtx {
        FnT* fn;
        LongType numItems;
        int numTasks;
    };
    auto spinFn = +[](int taskId, void* raw) {
        const auto* c = static_cast<const SpinCtx*>(raw);
        const LongType base = c->numItems / c->numTasks;
        const LongType rem = c->numItems % c->numTasks;
        const LongType st = taskId * base + (taskId < rem ? taskId : rem);
        const LongType en = st + base + (taskId < rem ? 1 : 0);
        if (st < en) (*c->fn)(st, en);
    };
    if (totalElems <= 65536) {
        const int numTasks = static_cast<int>(std::min<LongType>({numItems, physMax, 8}));
        if (numTasks > 1) {
            SpinCtx ctx{&fn, numItems, numTasks};
            if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
        }
    } else {
        const int numTasks = static_cast<int>(std::min<LongType>(numItems, physMax));
        if (numTasks > 1) {
            SpinCtx ctx{&fn, numItems, numTasks};
            if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
        }
    }
    auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
    samediff::Threads::parallel_tad(work, 0, numItems, 1, std::min<LongType>(numItems, physMax));
}
}  // namespace

template <typename X, typename Z>
static void onehotImpl_(NDArray* indices, NDArray* output,
                        const LongType axis, const LongType depth,
                        const double on, const double off) {
    auto xBuffer = indices->bufferAsT<X>();
    auto zBuffer = output->bufferAsT<Z>();

    auto xShapeInfo = indices->shapeInfo();
    auto zShapeInfo = output->shapeInfo();

    const int xRank = shape::rank(xShapeInfo);
    const int zRank = shape::rank(zShapeInfo);
    const sd::LongType* xShape = shape::shapeOf(xShapeInfo);
    const sd::LongType* zShape = shape::shapeOf(zShapeInfo);
    const sd::LongType* xStride = shape::stride(xShapeInfo);
    const sd::LongType* zStride = shape::stride(zShapeInfo);
    const sd::LongType zLen = output->lengthOf();
    if (zLen <= 0) return;

    const Z onVal = static_cast<Z>(on);
    const Z offVal = static_cast<Z>(off);

    // Fast path for dense C-contiguous last-axis one_hot (avoids INDEX2COORDS/COORDS2INDEX per output element).
    const bool denseX = indices->ordering() == 'c' && shape::strideDescendingCAscendingF(const_cast<LongType*>(xShapeInfo));
    const bool denseZ = output->ordering() == 'c' && shape::strideDescendingCAscendingF(const_cast<LongType*>(zShapeInfo));
    if (denseX && denseZ && axis == zRank - 1 && depth > 0 && (zLen % depth) == 0) {
        const LongType numRows = zLen / depth;
        ohRunSpinOrParallel_(numRows, zLen, [&](LongType start, LongType stop) {
            for (LongType r = start; r < stop; ++r) {
                Z* row = zBuffer + r * depth;
                std::fill(row, row + depth, offVal);
                const LongType idx = sd::sd_cast<X, LongType>(xBuffer[r]);
                if (idx >= 0 && idx < depth) {
                    row[idx] = onVal;
                }
            }
        });
        return;
    }

    ohRunSpinOrParallel_(zLen, zLen, [&](LongType start, LongType stop) {
        for (LongType i = start; i < stop; i++) {
            sd::LongType coord[SD_MAX_RANK];

            // Compute output coordinate and offset
            INDEX2COORDS(i, zRank, zShape, coord);
            sd::LongType zOffset;
            COORDS2INDEX(zRank, zStride, coord, zOffset);

            // Extract depth coordinate and shift axis
            const auto depthCoord = coord[axis];
            for (int j = axis; j < zRank - 1; ++j) {
                coord[j] = coord[j + 1];
            }

            // Compute input offset
            sd::LongType xOffset;
            COORDS2INDEX(xRank, xStride, coord, xOffset);

            // Check if the depth matches the index. A floating index converts through the
            // saturating rule every lane shares (NaN -> 0, truncate toward zero, +-inf
            // saturate); a raw static_cast of NaN or an out-of-range value is undefined.
            const LongType idx = sd::sd_cast<X, LongType>(xBuffer[xOffset]);
            zBuffer[zOffset] = (depthCoord == idx) ? onVal : offVal;
        }
    });
}

void onehot(const LaunchContext* context, NDArray* indices, NDArray* output,
            const LongType axis, const LongType depth, const double on, const double off) {
    const auto xType = indices->dataType();
    const auto zType = output->dataType();

    NDArray::prepareSpecialUse({output}, {indices});

    BUILD_DOUBLE_SELECTOR(xType, zType, onehotImpl_, (indices, output, axis, depth, on, off),
                          SD_COMMON_TYPES, SD_COMMON_TYPES);

    NDArray::registerSpecialUse({output}, {indices});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
