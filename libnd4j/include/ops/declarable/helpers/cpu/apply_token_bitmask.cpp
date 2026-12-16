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
// Grammar/constrained decoding token bitmask — CPU implementation.
// Applies packed uint32 bitmask to logits: bit=0 → logit = -inf.
//

#include <execution/Threads.h>
#include <ops/declarable/helpers/apply_token_bitmask.h>
#include <system/Environment.h>

#include <algorithm>
#include <cmath>
#include <limits>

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

template <typename T>
static void applyTokenBitmaskWordRange_(T* batchLogits, const uint32_t* batchMask,
                                        LongType w0, LongType w1, LongType vocabSize, T negInf) {
    for (LongType w = w0; w < w1; ++w) {
        const uint32_t word = batchMask[w];
        if (word == 0xFFFFFFFFu) continue;
        const LongType vBase = w * 32;
        const LongType vEnd = std::min<LongType>(vocabSize, vBase + 32);
        if (word == 0u) {
            std::fill(batchLogits + vBase, batchLogits + vEnd, negInf);
        } else {
            uint32_t disallowed = ~word;
#if defined(__GNUC__) || defined(__clang__)
            const LongType limit = vEnd - vBase;
            while (disallowed != 0u) {
                const int bit = __builtin_ctz(disallowed);
                if (bit >= limit) break;
                batchLogits[vBase + bit] = negInf;
                disallowed &= disallowed - 1u;
            }
#else
            for (LongType v = vBase; v < vEnd; ++v) {
                if (disallowed & 1u) batchLogits[v] = negInf;
                disallowed >>= 1;
            }
#endif
        }
    }
}

template <typename T>
static void applyTokenBitmaskCpu_(NDArray* logits, NDArray* bitmask, NDArray* indices) {
    const LongType batchSize = logits->sizeAt(0);
    const LongType vocabSize = logits->sizeAt(1);
    const LongType bitmaskWords = bitmask->sizeAt(1);  // ceil(vocabSize / 32)
    if (batchSize <= 0 || vocabSize <= 0 || bitmaskWords <= 0) return;

    T* logitsPtr = logits->bufferAsT<T>();
    const uint32_t* maskPtr = reinterpret_cast<const uint32_t*>(bitmask->buffer());
    const int32_t* idxPtr = (indices != nullptr) ?
        reinterpret_cast<const int32_t*>(indices->buffer()) : nullptr;

    const T negInf = static_cast<T>(-std::numeric_limits<float>::infinity());
    const LongType totalElems = batchSize * vocabSize;
    const LongType activeWords = std::min<LongType>(bitmaskWords, (vocabSize + 31) / 32);

    if (totalElems < 32768) {
        for (LongType b = 0; b < batchSize; ++b) {
            const LongType maskRow = (idxPtr != nullptr) ? static_cast<LongType>(idxPtr[b]) : b;
            applyTokenBitmaskWordRange_(logitsPtr + b * vocabSize, maskPtr + maskRow * bitmaskWords,
                                        0, activeWords, vocabSize, negInf);
        }
        return;
    }

    const LongType physMax = std::min<LongType>(
        16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
    const bool useWide = totalElems > 262144;
    const LongType totalWork = (batchSize >= 4) ? batchSize : (batchSize * activeWords);
    const int nW = static_cast<int>(std::min<LongType>(
        totalWork, useWide ? std::min<LongType>(physMax, sd::detail::cpuWideSpinPoolMaxThreads())
                           : std::min<LongType>(8, physMax)));

    auto runRange = [&](LongType s0, LongType s1) {
        if (batchSize >= 4) {
            for (LongType b = s0; b < s1; ++b) {
                const LongType maskRow = (idxPtr != nullptr) ? static_cast<LongType>(idxPtr[b]) : b;
                applyTokenBitmaskWordRange_(logitsPtr + b * vocabSize, maskPtr + maskRow * bitmaskWords,
                                            0, activeWords, vocabSize, negInf);
            }
        } else {
            // Contiguous word-range dispatch per batch row eliminates per-word div/mod overhead.
            LongType item = s0;
            while (item < s1) {
                const LongType b = item / activeWords;
                const LongType w0 = item - b * activeWords;
                const LongType rowRem = activeWords - w0;
                const LongType chunk = std::min<LongType>(s1 - item, rowRem);
                const LongType maskRow = (idxPtr != nullptr) ? static_cast<LongType>(idxPtr[b]) : b;
                applyTokenBitmaskWordRange_(logitsPtr + b * vocabSize, maskPtr + maskRow * bitmaskWords,
                                            w0, w0 + chunk, vocabSize, negInf);
                item += chunk;
            }
        }
    };

    if (nW >= 2) {
        struct SpinCtx {
            decltype(runRange)* fn;
            LongType total;
            int workers;
        } ctx{&runRange, totalWork, nW};
        auto spinFn = +[](int taskId, void* raw) {
            auto* c = static_cast<SpinCtx*>(raw);
            const LongType s0 = (static_cast<LongType>(taskId) * c->total) / c->workers;
            const LongType s1 = (static_cast<LongType>(taskId + 1) * c->total) / c->workers;
            if (s0 < s1) (*c->fn)(s0, s1);
        };
        const bool ran = useWide ? sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx)
                                 : sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
        if (ran) return;
    }
    auto func = PRAGMA_THREADS_FOR { runRange(static_cast<LongType>(start), static_cast<LongType>(stop)); };
    samediff::Threads::parallel_tad(func, 0, totalWork, 1, std::min<LongType>(totalWork, physMax));
}

//////////////////////////////////////////////////////////////////////////////
// Public interface
//////////////////////////////////////////////////////////////////////////////
void applyTokenBitmaskInplace(LaunchContext* context,
                               NDArray* logits,
                               NDArray* bitmask,
                               NDArray* indices) {
    BUILD_SINGLE_SELECTOR(logits->dataType(), applyTokenBitmaskCpu_,
                          (logits, bitmask, indices), SD_FLOAT_TYPES);

    logits->tickWriteHost();
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
