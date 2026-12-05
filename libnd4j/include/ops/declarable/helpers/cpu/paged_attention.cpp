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
// CPU fallback implementations of paged attention ops.
// Primary target is CUDA; these provide correctness on CPU for testing.
//

#include <ops/declarable/helpers/paged_attention.h>
#include <ops/declarable/helpers/attention_mask_semantics.h>
#include <execution/Threads.h>
#include <array/NDArrayFactory.h>
#include <math/templatemath.h>
#include <ops/ops.h>
#include <system/op_boilerplate.h>
#include <cfloat>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

template <typename T>
static void pagedAttentionForward_(
    NDArray* query,
    NDArray* keyBlockPool,
    NDArray* valueBlockPool,
    NDArray* pageTables,
    NDArray* contextLens,
    NDArray* output,
    const PagedAttentionConfig& config,
    LaunchContext* context) {

    // The dot products, the softmax statistics and the P.V sum run in AccT (FLOAT for HALF/BFLOAT16, T
    // otherwise): the same accumulator the CUDA kernel uses (AccType<T>). A T-typed running sum of exps or
    // dot products loses the tail of a long context in HALF/BFLOAT16, and a T-typed 1e-8 denominator
    // epsilon underflows to zero in HALF.
    using AccT = typename simdOps::AggregateType<T>::type;

    int batch = static_cast<int>(query->sizeAt(0));
    int numHeads = config.numHeads > 0 ? config.numHeads : static_cast<int>(query->sizeAt(2));
    int headDim = config.headDim > 0 ? config.headDim : static_cast<int>(query->sizeAt(3));
    int numKvHeads = config.numKvHeads > 0 ? config.numKvHeads : numHeads;
    int blockSize = config.blockSize;
    int maxBlocksPerSeq = static_cast<int>(pageTables->sizeAt(1));
    // Physical blocks the key/value pools hold: a page-table entry at or past it addresses no block.
    const LongType numBlocks = keyBlockPool->sizeAt(0);

    AccT scale = static_cast<AccT>(config.scale);
    if (config.scale <= 0.0) {
        scale = static_cast<AccT>(1.0 / sd::math::sd_sqrt<double, double>(static_cast<double>(headDim)));
    }

    // Finite masked score at the ACCUMULATOR's range (attention_mask_semantics.h): -FLT_MAX for FLOAT and
    // for HALF/BFLOAT16 (accumulated in FLOAT), -DBL_MAX for DOUBLE. The former (T)(-FLT_MAX) was -inf in
    // HALF/BFLOAT16 and turned an all-unmapped row into (-inf) - (-inf) == NaN. It is taken at AccT, not
    // T, because a HALF-range sentinel (-65504) would sit above a legitimate large negative FLOAT score.
    const AccT maskedScore = attentionMaskedScore<AccT>();

    // Simple CPU implementation: iterate over batch, heads, compute attention.
    // Collapse (batch, head) so decode (batch=1) still parallelizes across heads —
    // a batch-only parallel-for is single-threaded at batch=1.
    auto heads = PRAGMA_THREADS_FOR_2D {
    for (int b = static_cast<int>(start_x); b < stop_x; b++) {
        for (int h = static_cast<int>(start_y); h < stop_y; h++) {
            // Same contract as the CUDA reference: a context longer than the page table can
            // address is clamped to it, and an empty context yields a zero output (never stale).
            int ctxLen = contextLens->e<int>(b);
            if (ctxLen > maxBlocksPerSeq * blockSize) ctxLen = maxBlocksPerSeq * blockSize;
            if (ctxLen <= 0) {
                for (int d = 0; d < headDim; d++) output->p<T>(b, 0, h, d, static_cast<T>(0));
                continue;
            }

            int kvHead = (numKvHeads > 0 && numKvHeads < numHeads)
                ? (h * numKvHeads / numHeads) : h;

            // Compute attention scores
            std::vector<AccT> scores(ctxLen);
            AccT maxScore = maskedScore;

            for (int pos = 0; pos < ctxLen; pos++) {
                int logicalBlock = pos / blockSize;
                int offsetInBlock = pos % blockSize;
                int physicalBlock = pageTables->e<int>(b, logicalBlock);

                // A page-table entry that addresses no pool block (negative padding, or an index at or
                // past the pool's block count) is an unmapped position: masked out of the softmax and
                // skipped in P.V. Dereferencing it would read past the key/value pools (the append path
                // already skips the same entries).
                if (physicalBlock < 0 || physicalBlock >= numBlocks) {
                    scores[pos] = maskedScore;
                    continue;
                }

                AccT score = static_cast<AccT>(0);
                for (int d = 0; d < headDim; d++) {
                    const AccT q = static_cast<AccT>(query->e<T>(b, 0, h, d));
                    const AccT k = static_cast<AccT>(keyBlockPool->e<T>(physicalBlock, offsetInBlock, kvHead, d));
                    score += q * k;
                }
                scores[pos] = score * scale;
                if (scores[pos] > maxScore) maxScore = scores[pos];
            }

            // Softmax, in AccT. The 1e-8 denominator epsilon is the documented contract of this op
            // (KernelSpecRowsAT.cpp paged_attention row) and is applied at the accumulator's precision.
            AccT sumExp = static_cast<AccT>(0);
            for (int pos = 0; pos < ctxLen; pos++) {
                scores[pos] = sd::math::sd_exp<AccT, AccT>(scores[pos] - maxScore);
                sumExp += scores[pos];
            }
            const AccT invSum = static_cast<AccT>(1) / (sumExp + static_cast<AccT>(1e-8));
            // NOTE: no nested PARALLEL pragmas here — we are already inside the
            // collapsed (b,h) parallel region; nested parallelism is disabled by
            // default so an inner omp-parallel-for is dead weight. SIMD only.
            PRAGMA_OMP_SIMD
            for (int pos = 0; pos < ctxLen; pos++) {
                scores[pos] *= invSum;
            }

            // Weighted sum of values
            for (int d = 0; d < headDim; d++) {
                AccT acc = static_cast<AccT>(0);
                for (int pos = 0; pos < ctxLen; pos++) {
                    int logicalBlock = pos / blockSize;
                    int offsetInBlock = pos % blockSize;
                    int physicalBlock = pageTables->e<int>(b, logicalBlock);
                    if (physicalBlock < 0 || physicalBlock >= numBlocks) continue;

                    const AccT v = static_cast<AccT>(valueBlockPool->e<T>(physicalBlock, offsetInBlock, kvHead, d));
                    acc += scores[pos] * v;
                }
                output->p<T>(b, 0, h, d, static_cast<T>(acc));
            }
        }
    }
    };
    samediff::Threads::parallel_for(heads, 0, batch, 1, 0, numHeads, 1);
}

void pagedAttentionForward(
    NDArray* query,
    NDArray* keyBlockPool,
    NDArray* valueBlockPool,
    NDArray* pageTables,
    NDArray* contextLens,
    NDArray* output,
    const PagedAttentionConfig& config,
    LaunchContext* context) {

    BUILD_SINGLE_SELECTOR(query->dataType(), pagedAttentionForward_,
                          (query, keyBlockPool, valueBlockPool, pageTables, contextLens, output, config, context),
                          SD_FLOAT_TYPES);
}

static void assignPagedToken(NDArray* pool, NDArray* entries, LongType batch, LongType token,
                             LongType physicalBlock, LongType offsetInBlock) {
    const std::vector<LongType> sourceRanges{batch, batch + 1, token, token + 1,
                                             0, entries->sizeAt(2), 0, entries->sizeAt(3)};
    const std::vector<LongType> poolRanges{physicalBlock, physicalBlock + 1, offsetInBlock, offsetInBlock + 1,
                                           0, pool->sizeAt(2), 0, pool->sizeAt(3)};
    NDArray* source = (*entries)(sourceRanges, true);
    NDArray* destination = (*pool)(poolRanges, true);
    destination->assign(source, false);
    delete destination;
    delete source;
}

void pagedKvCacheAppend(
    NDArray* keyBlockPool,
    NDArray* valueBlockPool,
    NDArray* newKeys,
    NDArray* newValues,
    NDArray* pageTables,
    NDArray* contextLens,
    int blockSize,
    LaunchContext* context) {

    const LongType batch = newKeys->sizeAt(0);
    const LongType newLen = newKeys->sizeAt(1);
    const LongType maxBlocksPerSeq = pageTables->sizeAt(1);

    auto appendRows = PRAGMA_THREADS_FOR {
    for (auto b = start; b < stop; b++) {
        const LongType startPos = contextLens->e<int>(b);

        for (LongType t = 0; t < newLen; t++) {
            const LongType pos = startPos + t;
            // Negative positions and page-table misses address no cache slot.
            if (pos < 0) continue;
            const LongType logicalBlock = pos / blockSize;
            const LongType offsetInBlock = pos % blockSize;
            if (logicalBlock >= maxBlocksPerSeq) continue;

            const LongType physicalBlock = pageTables->e<int>(b, logicalBlock);
            if (physicalBlock < 0 || physicalBlock >= keyBlockPool->sizeAt(0)) continue;

            // NDArray view assignment performs dtype conversion and honours the
            // independent strides/offsets of each source and destination tensor.
            assignPagedToken(keyBlockPool, newKeys, b, t, physicalBlock, offsetInBlock);
            assignPagedToken(valueBlockPool, newValues, b, t, physicalBlock, offsetInBlock);
        }
    }
    };
    samediff::Threads::parallel_tad(appendRows, 0, batch);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
