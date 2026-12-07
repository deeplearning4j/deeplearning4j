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
// INT8 scaled GEMM — CPU implementation.
// Reference implementation for correctness verification.
//

#include <array/DataTypeUtils.h>
#include <execution/Threads.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <helpers/shape.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/int8_gemm.h>
#include <system/Environment.h>
#include <system/type_boilerplate.h>
#include <algorithm>
#include <cstring>
#include <type_traits>

namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
static inline bool i8gIsDenseC_(NDArray* arr) {
    if (arr == nullptr || arr->isEmpty()) return false;
    if (arr->ordering() != 'c') return false;
    return shape::strideDescendingCAscendingF(const_cast<LongType*>(arr->shapeInfo()));
}

template <typename Fn>
static void i8gRunSpinOrParallel_(LongType workItems, LongType totalOps, Fn&& fn) {
    if (workItems <= 0) return;
    if (workItems <= 1 || totalOps <= 8192) {
        fn(0, workItems);
        return;
    }
    const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
    const int physMax = std::min(16, envMax);
    using FnT = typename std::remove_reference<Fn>::type;
    struct SpinCtx {
        FnT* fn;
        LongType total;
        int workers;
    };
    auto spinFn = +[](int taskId, void* raw) {
        const auto* c = static_cast<const SpinCtx*>(raw);
        const LongType base = c->total / c->workers;
        const LongType rem = c->total % c->workers;
        const LongType st = taskId * base + (taskId < rem ? taskId : rem);
        const LongType en = st + base + (taskId < rem ? 1 : 0);
        if (st < en) (*c->fn)(st, en);
    };
    if (totalOps <= 131072) {
        const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
        const int workers = static_cast<int>(std::min<LongType>(
            {workItems, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 8192)}));
        if (workers > 1) {
            SpinCtx ctx{&fn, workItems, workers};
            if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
        }
    } else {
        const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
        const int workers = static_cast<int>(std::min<LongType>(
            {workItems, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 32768)}));
        if (workers > 1) {
            SpinCtx ctx{&fn, workItems, workers};
            if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
        }
    }
    auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
    samediff::Threads::parallel_for(work, 0, workItems, 1, std::min<LongType>(workItems, physMax));
}
}  // namespace

//////////////////////////////////////////////////////////////////////////////
// INT8 scaled GEMM (CPU)
// C = (A_int8 * B_int8) * scaleA * scaleB + bias
//////////////////////////////////////////////////////////////////////////////
template <typename AccT, typename Z>
static void int8ScaledGemm_(NDArray* A, NDArray* B, NDArray* scaleA, NDArray* scaleB, NDArray* output,
                            NDArray* bias) {
    const LongType M = A->sizeAt(0);
    const LongType K = A->sizeAt(1);
    const LongType N = B->sizeAt(1);
    if (M <= 0 || N <= 0) return;

    const DataType accumulator = DataTypeUtils::fromT<AccT>();
    NDArray* accScaleA = scaleA->cast(accumulator);
    NDArray* accScaleB = scaleB->cast(accumulator);
    NDArray* accBias = (bias != nullptr) ? bias->cast(accumulator) : nullptr;

    const int8_t* aPtr = reinterpret_cast<const int8_t*>(A->buffer());
    const int8_t* bPtr = reinterpret_cast<const int8_t*>(B->buffer());
    const AccT* sAPtr = reinterpret_cast<const AccT*>(accScaleA->buffer());
    const AccT* sBPtr = reinterpret_cast<const AccT*>(accScaleB->buffer());
    const AccT* biasPtr = (accBias != nullptr) ? reinterpret_cast<const AccT*>(accBias->buffer()) : nullptr;

    const bool perTokenA = (scaleA->lengthOf() > 1);
    const bool perChannelB = (scaleB->lengthOf() > 1);

    Z* outPtr = output->bufferAsT<Z>();
    const LongType outBase = output->offset();
    const bool outDense = i8gIsDenseC_(output);

    // Tile across (m, nBlock) with k outer and 64-wide contiguous n inner so B reads are stride-1 SIMD
    // and decode (M == 1) still parallelizes across all physical cores on the spin pool.
    constexpr LongType kNTile = 64;
    const LongType nBlocks = (N + kNTile - 1) / kNTile;
    const LongType totalTiles = M * nBlocks;
    const LongType totalOps = M * N * std::max<LongType>(1, K);

    i8gRunSpinOrParallel_(totalTiles, totalOps, [=](LongType start, LongType stop) {
        int32_t acc[kNTile];
        for (LongType tile = start; tile < stop; ++tile) {
            const LongType m = tile / nBlocks;
            const LongType nb = tile % nBlocks;
            const LongType n0 = nb * kNTile;
            const LongType nLen = std::min<LongType>(kNTile, N - n0);
            const AccT sA = perTokenA ? sAPtr[m] : sAPtr[0];
            const int8_t* aRow = aPtr + m * K;

            std::memset(acc, 0, static_cast<size_t>(nLen) * sizeof(int32_t));
            for (LongType k = 0; k < K; ++k) {
                const int32_t aVal = static_cast<int32_t>(aRow[k]);
                const int8_t* bRow = bPtr + k * N + n0;
                PRAGMA_OMP_SIMD
                for (LongType j = 0; j < nLen; ++j) {
                    acc[j] += aVal * static_cast<int32_t>(bRow[j]);
                }
            }

            if (outDense) {
                Z* oRow = outPtr + m * N + n0;
                for (LongType j = 0; j < nLen; ++j) {
                    const LongType n = n0 + j;
                    const AccT sB = perChannelB ? sBPtr[n] : sBPtr[0];
                    AccT val = static_cast<AccT>(acc[j]) * sA * sB;
                    if (biasPtr != nullptr) val += biasPtr[n];
                    oRow[j] = static_cast<Z>(val);
                }
            } else {
                for (LongType j = 0; j < nLen; ++j) {
                    const LongType n = n0 + j;
                    const AccT sB = perChannelB ? sBPtr[n] : sBPtr[0];
                    AccT val = static_cast<AccT>(acc[j]) * sA * sB;
                    if (biasPtr != nullptr) val += biasPtr[n];
                    outPtr[output->getOffset(m * N + n) - outBase] = static_cast<Z>(val);
                }
            }
        }
    });

    delete accScaleA;
    delete accScaleB;
    delete accBias;
}

void int8ScaledGemm(LaunchContext* context,
                     NDArray* A,
                     NDArray* B,
                     NDArray* scaleA,
                     NDArray* scaleB,
                     NDArray* output,
                     NDArray* bias) {
    if (A->dataType() != DataType::INT8 || B->dataType() != DataType::INT8) {
        THROW_EXCEPTION("int8ScaledGemm: A and B must be INT8");
    }

    const DataType accumulator = kernelspec::doubleOrFloat32Accumulator(
        {scaleA->dataType(), scaleB->dataType(), bias != nullptr ? bias->dataType() : output->dataType(),
         output->dataType()});
    NDArray::preparePrimaryUse({output}, {A, B, scaleA, scaleB, bias});
    BUILD_DOUBLE_SELECTOR(accumulator, output->dataType(), int8ScaledGemm_,
                          (A, B, scaleA, scaleB, output, bias), SD_NATIVE_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({output}, {A, B, scaleA, scaleB, bias});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
