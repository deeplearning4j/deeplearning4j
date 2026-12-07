/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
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
// CPU implementation of segment_gemm.
//
// input, weights and output share one floating type T; the segment tables are INT64 (the op converts operands of
// any other admitted type before calling in). Products and sums run in AccT = AggregateType<T> (double for double,
// float for the half-width types) and are cast to T once, at the store.
//
// Row ownership, identical to the CUDA kernel for every segment table, valid or not: a segment is the half-open
// token range [offset, offset + size) clipped to [0, totalTokens); a token belongs to the FIRST expert (in expert
// order) whose segment holds it, so overlapping segments never write the same row twice, and a segment reaching
// outside the token range touches no row outside it. A token no segment holds gets a zero row, so the whole
// output is written (the op is FULLY_WRITING).
//

#include <execution/Threads.h>
#include <ops/declarable/helpers/segment_gemm.h>
#include <ops/ops.h>
#include <system/Environment.h>
#include <system/op_boilerplate.h>
#include <system/selective_rendering.h>
#include <algorithm>
#include <type_traits>
#include <vector>

#if NOT_EXCLUDED(OP_segment_gemm)

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
template <typename Fn>
static void sgRunSpinOrParallel_(LongType totalTokens, LongType workOps, Fn&& fn) {
    if (totalTokens <= 1 || workOps <= 16384) {
        if (totalTokens > 0) fn(0, totalTokens);
        return;
    }
    const LongType envMax = std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
    const LongType physMax = std::min<LongType>(16, envMax);
    using FnT = typename std::remove_reference<Fn>::type;
    struct SpinCtx {
        FnT* fn;
        LongType totalTokens;
        int numTasks;
    };
    auto spinFn = +[](int taskId, void* raw) {
        const auto* c = static_cast<const SpinCtx*>(raw);
        const LongType base = c->totalTokens / c->numTasks;
        const LongType rem = c->totalTokens % c->numTasks;
        const LongType st = taskId * base + (taskId < rem ? taskId : rem);
        const LongType en = st + base + (taskId < rem ? 1 : 0);
        if (st < en) (*c->fn)(st, en);
    };
    if (workOps <= 262144) {
        const int numTasks = static_cast<int>(std::min<LongType>({totalTokens, physMax, 8}));
        if (numTasks > 1) {
            SpinCtx ctx{&fn, totalTokens, numTasks};
            if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
        }
    } else {
        const int numTasks = static_cast<int>(std::min<LongType>(totalTokens, physMax));
        if (numTasks > 1) {
            SpinCtx ctx{&fn, totalTokens, numTasks};
            if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
        }
    }
    auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
    samediff::Threads::parallel_tad(work, 0, totalTokens, 1, std::min<LongType>(totalTokens, physMax));
}
}  // namespace

// The token rows [lo, hi) that the segment {offset, size} holds: empty (lo == hi) when the segment is empty or lies
// outside [0, totalTokens). No bound is computed by an addition that can overflow, whatever offset and size are.
static void segmentGemmRows(LongType offset, LongType size, LongType totalTokens, LongType& lo, LongType& hi) {
    lo = 0;
    hi = 0;
    if (size <= 0 || offset >= totalTokens) return;

    LongType end;
    if (offset < 0) {
        end = offset + size;  // opposite signs: cannot overflow
    } else {
        end = size > totalTokens - offset ? totalTokens : offset + size;  // 0 <= offset < totalTokens
    }
    if (end > totalTokens) end = totalTokens;

    const LongType begin = offset < 0 ? 0 : offset;
    if (end <= begin) return;
    lo = begin;
    hi = end;
}

template <typename T>
static void segmentGemmCpu_(LaunchContext* context,
                             NDArray* input, NDArray* weights,
                             NDArray* segmentOffsets, NDArray* segmentSizes,
                             NDArray* output) {
    using AccT = typename simdOps::AggregateType<T>::type;

    const LongType numExperts = weights->sizeAt(0);
    const LongType inDim = weights->sizeAt(1);
    const LongType outDim = weights->sizeAt(2);
    const LongType totalTokens = input->sizeAt(0);

    const T* inPtr = input->bufferAsT<T>();
    const T* wPtr = weights->bufferAsT<T>();
    T* outPtr = output->bufferAsT<T>();
    const LongType* offsets = segmentOffsets->bufferAsT<LongType>();
    const LongType* sizes = segmentSizes->bufferAsT<LongType>();

    const LongType inStrideRow = input->strideAt(0);
    const LongType inStrideK = input->strideAt(1);
    const LongType wStrideE = weights->strideAt(0);
    const LongType wStrideK = weights->strideAt(1);
    const LongType wStrideJ = weights->strideAt(2);
    const LongType outStrideRow = output->strideAt(0);
    const LongType outStrideCol = output->strideAt(1);
    const LongType offsetsStride = segmentOffsets->strideAt(0);
    const LongType sizesStride = segmentSizes->strideAt(0);

    // owner[t] = the first expert whose segment holds token t, or -1.
    std::vector<LongType> owner(static_cast<size_t>(totalTokens), -1);
    for (LongType e = 0; e < numExperts; e++) {
        LongType lo, hi;
        segmentGemmRows(offsets[e * offsetsStride], sizes[e * sizesStride], totalTokens, lo, hi);
        for (LongType t = lo; t < hi; t++) {
            if (owner[static_cast<size_t>(t)] < 0) owner[static_cast<size_t>(t)] = e;
        }
    }

    // output[t, :] = input[t, :] @ weights[owner[t], :, :], or zeros for a token no segment holds. Every row is
    // written by exactly one iteration, so tokens are independent.
    sgRunSpinOrParallel_(totalTokens, totalTokens * inDim * outDim, [&](LongType start, LongType stop) {
        std::vector<AccT> acc(static_cast<size_t>(outDim));

        for (LongType t = start; t < stop; ++t) {
            T* outRow = outPtr + t * outStrideRow;
            const LongType e = owner[static_cast<size_t>(t)];

            if (e < 0) {
                for (LongType j = 0; j < outDim; j++) outRow[j * outStrideCol] = static_cast<T>(static_cast<AccT>(0));
                continue;
            }

            const T* inRow = inPtr + t * inStrideRow;
            const T* wExpert = wPtr + e * wStrideE;

            std::fill(acc.begin(), acc.end(), static_cast<AccT>(0));
            for (LongType k = 0; k < inDim; k++) {
                const AccT a = static_cast<AccT>(inRow[k * inStrideK]);
                const T* wRow = wExpert + k * wStrideK;
                for (LongType j = 0; j < outDim; j++) {
                    acc[static_cast<size_t>(j)] += a * static_cast<AccT>(wRow[j * wStrideJ]);
                }
            }

            for (LongType j = 0; j < outDim; j++) outRow[j * outStrideCol] = static_cast<T>(acc[static_cast<size_t>(j)]);
        }
    });
}

void segmentGemm(LaunchContext* context,
                     NDArray* input, NDArray* weights,
                     NDArray* segmentOffsets, NDArray* segmentSizes,
                     NDArray* output) {
    // The kernels address every operand as raw elements of one type: refuse anything else instead of misreading it.
    if (weights->dataType() != input->dataType() || output->dataType() != input->dataType()) {
        THROW_EXCEPTION("segment_gemm: input, weights and output must share one floating type");
    }
    if (segmentOffsets->dataType() != sd::DataType::INT64 || segmentSizes->dataType() != sd::DataType::INT64) {
        THROW_EXCEPTION("segment_gemm: segmentOffsets and segmentSizes must be INT64");
    }

    BUILD_SINGLE_SELECTOR(input->dataType(), segmentGemmCpu_,
                          (context, input, weights, segmentOffsets, segmentSizes, output),
                          SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_segment_gemm)
