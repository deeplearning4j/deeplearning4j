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
// Merge attention states — CPU implementation.
// Merges partial attention outputs from chunked prefill using
// numerically-stable log-sum-exp weighting.
//

#include <array/NDArrayFactory.h>
#include <execution/Threads.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/merge_attention_states.h>
#include <system/type_boilerplate.h>

#include <cmath>

namespace sd {
namespace ops {
namespace helpers {

//////////////////////////////////////////////////////////////////////////////
// Two-chunk merge (CPU)
// For each position: merge using LSE weights
//   m = max(lseA, lseB)
//   wA = exp(lseA - m),  wB = exp(lseB - m)
//   output = (wA * attnA + wB * attnB) / (wA + wB)
//   lseOut = m + log(wA + wB)
//
// The attention states hold T and the log-sum-exp arrays hold L (any floating storage each; the three
// LSE arrays share one dtype). The merge runs in AccT, the DOUBLE_OR_FLOAT32 accumulator over both
// storages (kernelspec/AccumulatorPolicyTypes.h) -- the accumulator cuda/merge_attention_states.cu
// takes -- and converts into T / L once, at the stores.
//////////////////////////////////////////////////////////////////////////////
template <typename T, typename L>
static void mergeAttentionStatesCpu_(NDArray* attnA, NDArray* lseA,
                                      NDArray* attnB, NDArray* lseB,
                                      NDArray* output, NDArray* lseOutput) {
    using AccT = kernelspec::DoubleOrFloat32AccT<T, L>;
    const LongType batch = attnA->sizeAt(0);
    const LongType numHeads = attnA->sizeAt(1);
    const LongType seqLen = attnA->sizeAt(2);
    const LongType headDim = attnA->sizeAt(3);
    const LongType totalPositions = batch * numHeads * seqLen;

    const T* aPtr = attnA->bufferAsT<T>();
    const L* lseAPtr = lseA->bufferAsT<L>();
    const T* bPtr = attnB->bufferAsT<T>();
    const L* lseBPtr = lseB->bufferAsT<L>();
    T* outPtr = output->bufferAsT<T>();
    L* lseOutPtr = (lseOutput != nullptr) ? lseOutput->bufferAsT<L>() : nullptr;

    auto func = PRAGMA_THREADS_FOR {
        for (auto pos = start; pos < stop; ++pos) {
            AccT lA = static_cast<AccT>(lseAPtr[pos]);
            AccT lB = static_cast<AccT>(lseBPtr[pos]);

            // Numerically stable merge
            AccT m = sd::math::sd_max<AccT>(lA, lB);
            AccT wA = sd::math::sd_exp<AccT, AccT>(lA - m);
            AccT wB = sd::math::sd_exp<AccT, AccT>(lB - m);
            AccT wSum = wA + wB;
            AccT invWSum = static_cast<AccT>(1) / wSum;

            const T* aSrc = aPtr + pos * headDim;
            const T* bSrc = bPtr + pos * headDim;
            T* dst = outPtr + pos * headDim;

            for (LongType d = 0; d < headDim; ++d) {
                AccT valA = static_cast<AccT>(aSrc[d]);
                AccT valB = static_cast<AccT>(bSrc[d]);
                AccT merged = (wA * valA + wB * valB) * invWSum;
                dst[d] = static_cast<T>(merged);
            }

            if (lseOutPtr != nullptr) {
                lseOutPtr[pos] = static_cast<L>(m + sd::math::sd_log<AccT, AccT>(wSum));
            }
        }
    };
    samediff::Threads::parallel_tad(func, 0, totalPositions);
}

//////////////////////////////////////////////////////////////////////////////
// Public: mergeAttentionStates (two chunks)
//////////////////////////////////////////////////////////////////////////////
void mergeAttentionStates(LaunchContext* context,
                           NDArray* attnPrefix,
                           NDArray* lsePrefix,
                           NDArray* attnSuffix,
                           NDArray* lseSuffix,
                           NDArray* output,
                           NDArray* lseOutput) {
    if (attnSuffix->dataType() != attnPrefix->dataType() || output->dataType() != attnPrefix->dataType() ||
        lseSuffix->dataType() != lsePrefix->dataType() ||
        (lseOutput != nullptr && lseOutput->dataType() != lsePrefix->dataType())) {
        THROW_EXCEPTION("mergeAttentionStates: the attention states share one dtype and the LSE arrays share one dtype");
    }

    NDArray::preparePrimaryUse({output, lseOutput}, {attnPrefix, lsePrefix, attnSuffix, lseSuffix});
    BUILD_DOUBLE_SELECTOR(attnPrefix->dataType(), lsePrefix->dataType(), mergeAttentionStatesCpu_,
                          (attnPrefix, lsePrefix, attnSuffix, lseSuffix, output, lseOutput),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({output, lseOutput}, {attnPrefix, lsePrefix, attnSuffix, lseSuffix});
}

//////////////////////////////////////////////////////////////////////////////
// Public: mergeAttentionStatesMulti (N chunks)
// Iteratively merges chunks using two-chunk merge.
//////////////////////////////////////////////////////////////////////////////
void mergeAttentionStatesMulti(LaunchContext* context,
                                const std::vector<NDArray*>& attnChunks,
                                const std::vector<NDArray*>& lseChunks,
                                NDArray* output,
                                NDArray* lseOutput) {
    if (attnChunks.empty()) {
        THROW_EXCEPTION("mergeAttentionStatesMulti: empty chunk list");
    }

    if (attnChunks.size() == 1) {
        output->assign(attnChunks[0]);
        if (lseOutput != nullptr) {
            lseOutput->assign(lseChunks[0]);
        }
        return;
    }

    if (attnChunks.size() == 2) {
        mergeAttentionStates(context, attnChunks[0], lseChunks[0],
                             attnChunks[1], lseChunks[1], output, lseOutput);
        return;
    }

    // N > 2: iterative pairwise merge
    const auto shape4d = attnChunks[0]->shapeOf();
    const auto shape3d = lseChunks[0]->shapeOf();

    std::vector<sd::LongType> attnShape = {shape4d[0], shape4d[1], shape4d[2], shape4d[3]};
    std::vector<sd::LongType> lseShape = {shape3d[0], shape3d[1], shape3d[2]};
    auto tempAttn = NDArrayFactory::create_(attnChunks[0]->ordering(),
        attnShape, attnChunks[0]->dataType(), context);
    auto tempLse = NDArrayFactory::create_(lseChunks[0]->ordering(),
        lseShape, lseChunks[0]->dataType(), context);

    mergeAttentionStates(context, attnChunks[0], lseChunks[0],
                         attnChunks[1], lseChunks[1], tempAttn, tempLse);

    for (size_t i = 2; i < attnChunks.size(); i++) {
        if (i == attnChunks.size() - 1) {
            mergeAttentionStates(context, tempAttn, tempLse,
                                 attnChunks[i], lseChunks[i], output, lseOutput);
        } else {
            auto tempAttn2 = NDArrayFactory::create_(tempAttn->ordering(),
                attnShape, tempAttn->dataType(), context);
            auto tempLse2 = NDArrayFactory::create_(tempLse->ordering(),
                lseShape, tempLse->dataType(), context);
            mergeAttentionStates(context, tempAttn, tempLse,
                                 attnChunks[i], lseChunks[i], tempAttn2, tempLse2);
            delete tempAttn;
            delete tempLse;
            tempAttn = tempAttn2;
            tempLse = tempLse2;
        }
    }

    delete tempAttn;
    delete tempLse;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
