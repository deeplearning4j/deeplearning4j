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
// @author Adam Gibson
//
// CPU implementation of vision_embedding_merge.
// Scatters vision embeddings into text embeddings at target token positions.
//

#include <array/NDArray.h>
#include <execution/Threads.h>
#include <ops/declarable/helpers/fused_llm_ops.h>
#include <system/Environment.h>
#include <system/op_boilerplate.h>
#include <system/type_boilerplate.h>
#include <algorithm>
#include <cstring>
#include <type_traits>
#include <vector>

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
template <typename Fn>
static void visionMergeRunSpinOrParallel_(sd::LongType totalTasks, sd::LongType totalWork, Fn&& fn) {
    if (totalTasks <= 0) return;
    const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
    const int physMax = std::min(16, envMax);
    if (totalTasks <= 1 || physMax <= 1 || totalWork < 16384) {
        fn(0, totalTasks);
        return;
    }
    using FnT = typename std::remove_reference<Fn>::type;
    struct SpinCtx {
        FnT* fn;
        sd::LongType total;
        int workers;
    };
    auto spinFn = +[](int tid, void* raw) {
        const auto* c = static_cast<const SpinCtx*>(raw);
        const sd::LongType base = c->total / c->workers;
        const sd::LongType rem = c->total % c->workers;
        const sd::LongType s = tid * base + (tid < rem ? tid : rem);
        const sd::LongType e = s + base + (tid < rem ? 1 : 0);
        if (s < e) (*c->fn)(s, e);
    };
    if (totalWork < 262144) {
        const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
        const int workers = static_cast<int>(std::min<sd::LongType>(
            {totalTasks, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalWork / 16384)}));
        if (workers > 1) {
            SpinCtx ctx{&fn, totalTasks, workers};
            if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
        }
    } else {
        const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
        const int workers = static_cast<int>(std::min<sd::LongType>(
            {totalTasks, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalWork / 32768)}));
        if (workers > 1) {
            SpinCtx ctx{&fn, totalTasks, workers};
            if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
        }
    }
    auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
    samediff::Threads::parallel_for(work, 0, totalTasks, 1, std::min<sd::LongType>(totalTasks, physMax));
}
}  // namespace

template <typename T, typename V, typename I>
static void visionEmbeddingMergeImpl(
    NDArray* textEmbeddings,
    NDArray* visionEmbeddings,
    NDArray* tokenIds,
    NDArray* output,
    sd::LongType targetTokenId) {

    const sd::LongType batch = textEmbeddings->sizeAt(0);
    const sd::LongType seqLen = textEmbeddings->sizeAt(1);
    const sd::LongType hiddenDim = textEmbeddings->sizeAt(2);
    const sd::LongType visionTokens = visionEmbeddings->sizeAt(1);
    if (batch <= 0 || seqLen <= 0 || hiddenDim <= 0) return;

    const auto* textBuf = textEmbeddings->bufferAsT<T>();
    const auto* visBuf = visionEmbeddings->bufferAsT<V>();
    const auto* tidBuf = tokenIds->bufferAsT<I>();
    auto* outBuf = output->bufferAsT<T>();

    const sd::LongType textS0 = textEmbeddings->strideAt(0), textS1 = textEmbeddings->strideAt(1), textS2 = textEmbeddings->strideAt(2);
    const sd::LongType visS0 = visionEmbeddings->strideAt(0), visS1 = visionEmbeddings->strideAt(1), visS2 = visionEmbeddings->strideAt(2);
    const sd::LongType outS0 = output->strideAt(0), outS1 = output->strideAt(1), outS2 = output->strideAt(2);
    const sd::LongType tidS0 = tokenIds->strideAt(0), tidS1 = tokenIds->strideAt(1);

    // Pre-scan tokenIds per batch to map each (b, s) to its visionIdx (or -1 for text), enabling full parallel scatter.
    const sd::LongType totalRows = batch * seqLen;
    std::vector<sd::LongType> rowVisIdx(static_cast<size_t>(totalRows), -1);
    for (sd::LongType b = 0; b < batch; ++b) {
        sd::LongType visionIdx = 0;
        const I* tidRow = tidBuf + b * tidS0;
        sd::LongType* dstMap = rowVisIdx.data() + b * seqLen;
        for (sd::LongType s = 0; s < seqLen; ++s) {
            const sd::LongType tid = static_cast<sd::LongType>(tidRow[s * tidS1]);
            if (tid == targetTokenId && visionIdx < visionTokens) {
                dstMap[s] = visionIdx++;
            }
        }
    }
    const sd::LongType* mapPtr = rowVisIdx.data();
    const bool textMemcpy = (outS2 == 1 && textS2 == 1);
    const bool visUnit = (outS2 == 1 && visS2 == 1);
    const size_t rowBytes = static_cast<size_t>(hiddenDim) * sizeof(T);

    visionMergeRunSpinOrParallel_(totalRows, totalRows * hiddenDim, [=](sd::LongType start, sd::LongType stop) {
        for (sd::LongType row = start; row < stop; ++row) {
            const sd::LongType b = row / seqLen;
            const sd::LongType s = row % seqLen;
            const sd::LongType vIdx = mapPtr[row];
            T* dst = outBuf + b * outS0 + s * outS1;

            if (vIdx >= 0) {
                const V* src = visBuf + b * visS0 + vIdx * visS1;
                if (visUnit) {
                    if constexpr (std::is_same<T, V>::value) {
                        std::memcpy(dst, src, rowBytes);
                    } else {
                        for (sd::LongType h = 0; h < hiddenDim; ++h) dst[h] = static_cast<T>(src[h]);
                    }
                } else {
                    for (sd::LongType h = 0; h < hiddenDim; ++h) dst[h * outS2] = static_cast<T>(src[h * visS2]);
                }
            } else {
                const T* src = textBuf + b * textS0 + s * textS1;
                if (textMemcpy) {
                    if (dst != src) std::memcpy(dst, src, rowBytes);
                } else {
                    for (sd::LongType h = 0; h < hiddenDim; ++h) dst[h * outS2] = src[h * textS2];
                }
            }
        }
    });
}

void visionEmbeddingMerge(
    NDArray* textEmbeddings,
    NDArray* visionEmbeddings,
    NDArray* tokenIds,
    NDArray* output,
    sd::LongType targetTokenId,
    LaunchContext* context) {

    BUILD_TRIPLE_SELECTOR(textEmbeddings->dataType(), visionEmbeddings->dataType(), tokenIds->dataType(),
        visionEmbeddingMergeImpl,
        (textEmbeddings, visionEmbeddings, tokenIds, output, targetTokenId),
        SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_INTEGER_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
