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
// Multi-head Latent Attention (MLA) CPU implementation
//
// Decompresses a shared latent KV cache per-layer via kvDownProj,
// then performs standard scaled dot-product attention with GQA support.
//

#include <execution/Threads.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/mla_attention.h>
#include <system/Environment.h>
#include <algorithm>
#include <type_traits>

#if NOT_EXCLUDED(OP_mla_attention)
namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
template <typename Fn>
static void mlaRunSpinOrParallel_(LongType totalWork, LongType workOps, Fn&& fn) {
    if (totalWork <= 1 || workOps <= 4096) {
        if (totalWork > 0) fn(0, totalWork);
        return;
    }
    const LongType envMax = std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
    const LongType physMax = std::min<LongType>(16, envMax);
    using FnT = typename std::remove_reference<Fn>::type;
    struct SpinCtx {
        FnT* fn;
        LongType totalWork;
        int numTasks;
    };
    auto spinFn = +[](int taskId, void* raw) {
        const auto* c = static_cast<const SpinCtx*>(raw);
        const LongType base = c->totalWork / c->numTasks;
        const LongType rem = c->totalWork % c->numTasks;
        const LongType st = taskId * base + (taskId < rem ? taskId : rem);
        const LongType en = st + base + (taskId < rem ? 1 : 0);
        if (st < en) (*c->fn)(st, en);
    };
    if (workOps <= 262144) {
        const int numTasks = static_cast<int>(std::min<LongType>({totalWork, physMax, 8}));
        if (numTasks > 1) {
            SpinCtx ctx{&fn, totalWork, numTasks};
            if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
        }
    } else {
        const int numTasks = static_cast<int>(std::min<LongType>(totalWork, physMax));
        if (numTasks > 1) {
            SpinCtx ctx{&fn, totalWork, numTasks};
            if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
        }
    }
    auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
    samediff::Threads::parallel_tad(work, 0, totalWork, 1, std::min<LongType>(totalWork, physMax));
}
}  // namespace

template <typename T>
static void mlaAttentionCpu_(NDArray* query, NDArray* latentKVCache, NDArray* kvDownProj,
                              NDArray* ropeCache, NDArray* output, int seqLen,
                              const MLAConfig& config) {
    const int batchSize = static_cast<int>(query->sizeAt(0));
    const int numHeads = config.numHeads;
    const int numKvHeads = config.numKvHeads;
    const int headDim = config.headDim;
    const int latentDim = config.latentDim;
    const int ropeHeadDim = config.ropeHeadDim;
    const int headsPerGroup = numHeads / numKvHeads;

    // Compute attention scale
    const T scale = config.attScale > 0.0f
        ? static_cast<T>(config.attScale)
        : static_cast<T>(1.0) / sd::math::sd_sqrt<T, T>(static_cast<T>(headDim));

    const T* qBuf = query->bufferAsT<T>();
    const T* latentBuf = latentKVCache->bufferAsT<T>();
    const T* projBuf = kvDownProj->bufferAsT<T>();
    T* outBuf = output->bufferAsT<T>();

    // kvDownProj layout: [latentDim, 2 * numKvHeads * headDim]
    // First half columns are K projection, second half are V projection
    const int kvProjectedDim = numKvHeads * headDim;

    // Process each (batch, head) pair in parallel
    const int totalWork = batchSize * numHeads;
    const LongType workOps = static_cast<LongType>(totalWork) * static_cast<LongType>(seqLen) *
                             static_cast<LongType>(headDim) * static_cast<LongType>(std::max(1, latentDim));

    mlaRunSpinOrParallel_(static_cast<LongType>(totalWork), workOps, [&](LongType start, LongType stop) {
        // Allocate thread-local scratch buffers
        // Decompressed K: [seqLen, headDim]  (for the relevant KV head)
        // Decompressed V: [seqLen, headDim]
        // Attention scores: [seqLen]
        std::vector<T> kBuf(seqLen * headDim);
        std::vector<T> vBuf(seqLen * headDim);
        std::vector<T> scores(seqLen);

        for (LongType idx = start; idx < stop; ++idx) {
            const int b = static_cast<int>(idx) / numHeads;
            const int h = static_cast<int>(idx) % numHeads;
            const int kvHead = h / headsPerGroup;  // GQA mapping

            // Step 1: Decompress latent KV cache for this batch and KV head
            // latentKVCache[b, s, :] @ kvDownProj[:, kvHead*headDim : (kvHead+1)*headDim] -> K[s, headDim]
            // latentKVCache[b, s, :] @ kvDownProj[:, kvProjectedDim + kvHead*headDim : ...] -> V[s, headDim]
            for (int s = 0; s < seqLen; ++s) {
                const T* latentRow = latentBuf + (b * latentKVCache->sizeAt(1) + s) * latentDim;

                for (int d = 0; d < headDim; ++d) {
                    // K decompression: dot product of latent row with K projection column
                    T kVal = static_cast<T>(0);
                    const int kColIdx = kvHead * headDim + d;
                    for (int l = 0; l < latentDim; ++l) {
                        kVal += latentRow[l] * projBuf[l * (2 * kvProjectedDim) + kColIdx];
                    }
                    kBuf[s * headDim + d] = kVal;

                    // V decompression: dot product of latent row with V projection column
                    T vVal = static_cast<T>(0);
                    const int vColIdx = kvProjectedDim + kvHead * headDim + d;
                    for (int l = 0; l < latentDim; ++l) {
                        vVal += latentRow[l] * projBuf[l * (2 * kvProjectedDim) + vColIdx];
                    }
                    vBuf[s * headDim + d] = vVal;
                }
            }

            // Step 2: Compute attention scores: Q[b, 0, h, :] @ K[s, :]^T * scale
            // Query pointer for this batch and head
            const T* qRow = qBuf + (b * numHeads + h) * headDim;

            T maxScore = -std::numeric_limits<T>::max();
            for (int s = 0; s < seqLen; ++s) {
                T dot = static_cast<T>(0);
                for (int d = 0; d < headDim; ++d) {
                    dot += qRow[d] * kBuf[s * headDim + d];
                }
                scores[s] = dot * scale;
                if (scores[s] > maxScore) {
                    maxScore = scores[s];
                }
            }

            // Step 3: Softmax
            T sumExp = static_cast<T>(0);
            for (int s = 0; s < seqLen; ++s) {
                scores[s] = sd::math::sd_exp<T, T>(scores[s] - maxScore);
                sumExp += scores[s];
            }
            const T invSum = static_cast<T>(1) / sumExp;
            for (int s = 0; s < seqLen; ++s) {
                scores[s] *= invSum;
            }

            // Step 4: Weighted sum of V: attention_weights @ V -> output[b, 0, h, :]
            T* outRow = outBuf + (b * numHeads + h) * headDim;
            for (int d = 0; d < headDim; ++d) {
                T val = static_cast<T>(0);
                for (int s = 0; s < seqLen; ++s) {
                    val += scores[s] * vBuf[s * headDim + d];
                }
                outRow[d] = val;
            }
        }
    });
}

void mlaAttention(NDArray* query, NDArray* latentKVCache, NDArray* kvDownProj,
                   NDArray* ropeCache, NDArray* output, int seqLen,
                   const MLAConfig& config,
                   LaunchContext* /*context*/) {
    BUILD_SINGLE_SELECTOR(query->dataType(), mlaAttentionCpu_,
                           (query, latentKVCache, kvDownProj, ropeCache, output, seqLen, config),
                           SD_FLOAT_TYPES);

    output->tickWriteHost();
    output->syncToDevice();
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
