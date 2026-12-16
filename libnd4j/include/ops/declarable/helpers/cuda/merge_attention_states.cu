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
// Merge attention states CUDA kernel.
// Merges partial attention outputs from chunked/disaggregated prefill
// using numerically-stable log-sum-exp weighting.
//

#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <array/NDArray.h>
#include <array/NDArrayFactory.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <system/type_boilerplate.h>
#include <types/float16.h>
#include <ops/declarable/helpers/merge_attention_states.h>

namespace sd {
namespace ops {
namespace helpers {

// Named geometry for a one-block-per-item kernel: x = grid cap, y = block, z = shared-memory floor (LaunchDims.h).
// The kernel does not stride over blocks and block-reduces, so an environment-overridden axis it cannot honour is
// rejected here (fail closed, never clamped) -- before any prepareSpecialUse bracket opens.
static dim3 namedBlockDims(const char* key, LongType blocks, int minBlock, int maxBlock, int quantum) {
  const dim3 named = getLaunchDims(key);
  const int block = static_cast<int>(named.y);
  if (block < minBlock || block > maxBlock || block % quantum != 0)
    THROW_EXCEPTION((std::string(key) + ": block " + std::to_string(block) + " must be a multiple of " +
                     std::to_string(quantum) + " in [" + std::to_string(minBlock) + ", " + std::to_string(maxBlock) +
                     "]").c_str());
  if (static_cast<int>(named.z) < 0 || named.z > 48u * 1024u)
    THROW_EXCEPTION((std::string(key) + ": shared-memory floor " + std::to_string(static_cast<int>(named.z)) +
                     " must be in [0, 49152]").c_str());
  if (blocks > static_cast<LongType>(named.x))
    THROW_EXCEPTION((std::string(key) + ": grid cap " + std::to_string(named.x) + " does not cover " +
                     std::to_string(blocks) + " blocks; the kernel maps one block per item and does not stride")
                        .c_str());
  return dim3(static_cast<unsigned int>(blocks), named.y, named.z);
}

// The attention states hold T and the log-sum-exp arrays hold L (any floating storage each; the three LSE
// arrays share one dtype). The merge runs in AccT, the DOUBLE_OR_FLOAT32 accumulator over both storages
// (kernelspec/AccumulatorPolicyTypes.h) -- the accumulator cpu/merge_attention_states.cpp takes -- and
// converts into T / L once, at the stores. A FLOAT32 accumulator keeps the single-precision intrinsics,
// a DOUBLE one the double-precision functions.
SD_DEVICE SD_INLINE float mergeMax(float a, float b) { return fmaxf(a, b); }
SD_DEVICE SD_INLINE double mergeMax(double a, double b) { return fmax(a, b); }
SD_DEVICE SD_INLINE float mergeExp(float x) { return __expf(x); }
SD_DEVICE SD_INLINE double mergeExp(double x) { return exp(x); }
SD_DEVICE SD_INLINE float mergeLog(float x) { return logf(x); }
SD_DEVICE SD_INLINE double mergeLog(double x) { return log(x); }

//////////////////////////////////////////////////////////////////////////////
// Two-chunk merge kernel
// Grid: (batch*numHeads*seqLen), Block: threads over headDim
//
// For numerical stability, computes:
//   m = max(lse_a, lse_b)
//   w_a = exp(lse_a - m),  w_b = exp(lse_b - m)
//   output = (w_a * attn_a + w_b * attn_b) / (w_a + w_b)
//   lse_out = m + log(w_a + w_b)
//////////////////////////////////////////////////////////////////////////////
template <typename T, typename L>
SD_KERNEL __launch_bounds__(128, 4) void mergeAttentionStatesKernel(
    const T* __restrict__ attnA,      // [B, H, S, D]
    const L* __restrict__ lseA,       // [B, H, S]
    const T* __restrict__ attnB,      // [B, H, S, D]
    const L* __restrict__ lseB,       // [B, H, S]
    T* __restrict__ output,           // [B, H, S, D]
    L* __restrict__ lseOut,           // [B, H, S] (may be nullptr)
    const LongType numHeads,
    const LongType seqLen,
    const LongType headDim,
    const LongType totalPositions) {  // B * H * S
    using AccT = kernelspec::DoubleOrFloat32AccT<T, L>;

    const LongType posIdx = blockIdx.x;
    if (posIdx >= totalPositions) return;

    // Decode position into (batch, head, seq) indices
    // Layout: [B, H, S, D]
    const LongType HS = numHeads * seqLen;
    const LongType batchIdx = posIdx / HS;
    const LongType remainder = posIdx % HS;
    const LongType headIdx = remainder / seqLen;
    const LongType seqIdx = remainder % seqLen;

    // LSE layout: [B, H, S]
    const LongType lseOffset = posIdx;
    const AccT lA = static_cast<AccT>(lseA[lseOffset]);
    const AccT lB = static_cast<AccT>(lseB[lseOffset]);

    // Numerically stable merge weights
    const AccT m = mergeMax(lA, lB);
    const AccT wA = mergeExp(lA - m);
    const AccT wB = mergeExp(lB - m);
    const AccT wSum = wA + wB;
    const AccT invWSum = static_cast<AccT>(1) / wSum;

    // Attention data layout: [B, H, S, D]
    const LongType dataOffset = posIdx * headDim;
    const T* aPtr = attnA + dataOffset;
    const T* bPtr = attnB + dataOffset;
    T* outPtr = output + dataOffset;

    // Merge head dimensions in parallel
    for (LongType d = threadIdx.x; d < headDim; d += blockDim.x) {
        AccT valA = static_cast<AccT>(aPtr[d]);
        AccT valB = static_cast<AccT>(bPtr[d]);
        AccT merged = (wA * valA + wB * valB) * invWSum;
        outPtr[d] = static_cast<T>(merged);
    }

    // Write merged LSE if output buffer provided
    if (lseOut != nullptr && threadIdx.x == 0) {
        lseOut[lseOffset] = static_cast<L>(m + mergeLog(wSum));
    }
}

//////////////////////////////////////////////////////////////////////////////
// Half-precision optimized variant using half2 vectorized loads
//////////////////////////////////////////////////////////////////////////////
SD_KERNEL __launch_bounds__(128, 4) void mergeAttentionStatesHalf2Kernel(
    const half* __restrict__ attnA,
    const float* __restrict__ lseA,
    const half* __restrict__ attnB,
    const float* __restrict__ lseB,
    half* __restrict__ output,
    float* __restrict__ lseOut,
    const LongType numHeads,
    const LongType seqLen,
    const LongType headDim,
    const LongType totalPositions) {

    const LongType posIdx = blockIdx.x;
    if (posIdx >= totalPositions) return;

    const LongType lseOffset = posIdx;
    const float lA = lseA[lseOffset];
    const float lB = lseB[lseOffset];

    const float m = fmaxf(lA, lB);
    const float wA = __expf(lA - m);
    const float wB = __expf(lB - m);
    const float invWSum = 1.0f / (wA + wB);

    const LongType dataOffset = posIdx * headDim;
    const half2* aPtr = reinterpret_cast<const half2*>(attnA + dataOffset);
    const half2* bPtr = reinterpret_cast<const half2*>(attnB + dataOffset);
    half2* outPtr = reinterpret_cast<half2*>(output + dataOffset);

    const LongType halfDim = headDim / 2;

    for (LongType d = threadIdx.x; d < halfDim; d += blockDim.x) {
        half2 vA = aPtr[d];
        half2 vB = bPtr[d];

        float2 fA = __half22float2(vA);
        float2 fB = __half22float2(vB);

        float2 merged;
        merged.x = (wA * fA.x + wB * fB.x) * invWSum;
        merged.y = (wA * fA.y + wB * fB.y) * invWSum;

        outPtr[d] = __float22half2_rn(merged);
    }

    // Handle odd headDim
    if (headDim % 2 != 0 && threadIdx.x == 0) {
        LongType lastIdx = headDim - 1;
        float valA = __half2float(*(attnA + dataOffset + lastIdx));
        float valB = __half2float(*(attnB + dataOffset + lastIdx));
        float merged = (wA * valA + wB * valB) * invWSum;
        *(output + dataOffset + lastIdx) = __float2half(merged);
    }

    if (lseOut != nullptr && threadIdx.x == 0) {
        lseOut[lseOffset] = m + logf(wA + wB);
    }
}

//////////////////////////////////////////////////////////////////////////////
// Public: mergeAttentionStates (two chunks)
//////////////////////////////////////////////////////////////////////////////
template <typename T, typename L>
static void mergeAttentionStatesLaunch_(cudaStream_t* stream, NDArray* attnPrefix, NDArray* lsePrefix,
                                        NDArray* attnSuffix, NDArray* lseSuffix, NDArray* output,
                                        NDArray* lseOutput, dim3 dims) {
    // attnPrefix: [B, H, S, D]
    const LongType batch = attnPrefix->sizeAt(0);
    const LongType numHeads = attnPrefix->sizeAt(1);
    const LongType seqLen = attnPrefix->sizeAt(2);
    const LongType headDim = attnPrefix->sizeAt(3);
    const LongType totalPositions = batch * numHeads * seqLen;

    // Cap at 128 (validated by namedBlockDims): both mergeAttentionStatesKernel and mergeAttentionStatesHalf2Kernel
    // use __launch_bounds__(128, 4). Launching with more threads exceeds register budget.
    const int threads = static_cast<int>(dims.y);

    L* lseOutPtr = (lseOutput != nullptr) ? reinterpret_cast<L*>(lseOutput->specialBuffer()) : nullptr;

    // HALF states with FLOAT32 LSE and an even head dimension merge through the half2 vector loads.
#if defined(HAS_FLOAT16)
    if constexpr (std::is_same<T, float16>::value && std::is_same<L, float>::value) {
        if (headDim % 2 == 0) {
            mergeAttentionStatesHalf2Kernel<<<dims.x, threads, dims.z, *stream>>>(
                reinterpret_cast<const half*>(attnPrefix->specialBuffer()),
                reinterpret_cast<const float*>(lsePrefix->specialBuffer()),
                reinterpret_cast<const half*>(attnSuffix->specialBuffer()),
                reinterpret_cast<const float*>(lseSuffix->specialBuffer()),
                reinterpret_cast<half*>(output->specialBuffer()),
                lseOutPtr,
                numHeads, seqLen, headDim, totalPositions);
            return;
        }
    }
#endif

    mergeAttentionStatesKernel<T, L><<<dims.x, threads, dims.z, *stream>>>(
        reinterpret_cast<const T*>(attnPrefix->specialBuffer()),
        reinterpret_cast<const L*>(lsePrefix->specialBuffer()),
        reinterpret_cast<const T*>(attnSuffix->specialBuffer()),
        reinterpret_cast<const L*>(lseSuffix->specialBuffer()),
        reinterpret_cast<T*>(output->specialBuffer()),
        lseOutPtr,
        numHeads, seqLen, headDim, totalPositions);
}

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

    const LongType totalPositions = attnPrefix->sizeAt(0) * attnPrefix->sizeAt(1) * attnPrefix->sizeAt(2);

    // Validated before the bracket opens.
    const dim3 dims = namedBlockDims("merge_attention_states", totalPositions, 1, 128, 1);

    NDArray::prepareSpecialUse({output}, {attnPrefix, lsePrefix, attnSuffix, lseSuffix});
    if (lseOutput != nullptr) {
        NDArray::prepareSpecialUse({lseOutput}, {});
    }

    auto stream = context->getCudaStream();

    BUILD_DOUBLE_SELECTOR(attnPrefix->dataType(), lsePrefix->dataType(), mergeAttentionStatesLaunch_,
                          (stream, attnPrefix, lsePrefix, attnSuffix, lseSuffix, output, lseOutput, dims),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES);

    DebugHelper::checkGlobalErrorCode("mergeAttentionStates failed");
    NDArray::registerSpecialUse({output}, {attnPrefix, lsePrefix, attnSuffix, lseSuffix});
    if (lseOutput != nullptr) {
        NDArray::registerSpecialUse({lseOutput}, {});
    }
}

//////////////////////////////////////////////////////////////////////////////
// Public: mergeAttentionStatesMulti (N chunks)
// Iteratively merges chunks using the two-chunk kernel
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
        // Single chunk: just copy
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
    // Start with chunk 0, merge with chunk 1 into output, then merge output with chunk 2, etc.
    const auto shape4d = attnChunks[0]->shapeOf();
    const auto shape3d = lseChunks[0]->shapeOf();

    // Temporary buffers for intermediate results
    std::vector<sd::LongType> tempAttnShape = {shape4d[0], shape4d[1], shape4d[2], shape4d[3]};
    std::vector<sd::LongType> tempLseShape = {shape3d[0], shape3d[1], shape3d[2]};
    auto tempAttn = NDArrayFactory::create_(attnChunks[0]->ordering(), tempAttnShape,
                                            attnChunks[0]->dataType(), context);
    auto tempLse = NDArrayFactory::create_(lseChunks[0]->ordering(), tempLseShape,
                                           lseChunks[0]->dataType(), context);

    // First merge: chunks[0] + chunks[1] -> temp
    mergeAttentionStates(context, attnChunks[0], lseChunks[0],
                         attnChunks[1], lseChunks[1], tempAttn, tempLse);

    // Subsequent merges: temp + chunks[i] -> output/temp
    for (size_t i = 2; i < attnChunks.size(); i++) {
        if (i == attnChunks.size() - 1) {
            // Last merge goes to final output
            mergeAttentionStates(context, tempAttn, tempLse,
                                 attnChunks[i], lseChunks[i], output, lseOutput);
        } else {
            // Intermediate merges: swap temp buffers
            std::vector<sd::LongType> tempAttn2Shape = {shape4d[0], shape4d[1], shape4d[2], shape4d[3]};
            std::vector<sd::LongType> tempLse2Shape = {shape3d[0], shape3d[1], shape3d[2]};
            auto tempAttn2 = NDArrayFactory::create_(tempAttn->ordering(), tempAttn2Shape,
                                                      tempAttn->dataType(), context);
            auto tempLse2 = NDArrayFactory::create_(tempLse->ordering(), tempLse2Shape,
                                                     tempLse->dataType(), context);
            mergeAttentionStates(context, tempAttn, tempLse,
                                 attnChunks[i], lseChunks[i], tempAttn2, tempLse2);

            // The merge just enqueued reads tempAttn and tempLse: retire them on the stream, where a plain delete
            // would free their storage under it.
            MmulHelper::deleteTemporary(tempAttn);
            MmulHelper::deleteTemporary(tempLse);
            tempAttn = tempAttn2;
            tempLse = tempLse2;
        }
    }

    if (attnChunks.size() == 2) {
        // Already handled above, but clean up anyway
    }

    MmulHelper::deleteTemporary(tempAttn);
    MmulHelper::deleteTemporary(tempLse);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
