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
// Grammar/constrained decoding bitmask CUDA kernel.
// Applies a packed uint32 bitmask to logits in-place: disallowed tokens -> -inf.
//

#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <array/NDArray.h>
#include <types/float16.h>
#include <ops/declarable/helpers/apply_token_bitmask.h>
#include <math/templatemath.h>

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

//////////////////////////////////////////////////////////////////////////////
// Bitmask kernel: each thread handles 32 token positions (one uint32 word)
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void applyTokenBitmaskKernel(
    T* __restrict__ logits,
    const uint32_t* __restrict__ bitmask,
    const int32_t* __restrict__ indices,
    const LongType batchSize,
    const LongType vocabSize,
    const LongType bitmaskWordsPerRow) {

    // blockIdx.x = batch index, threads handle bitmask words
    const LongType batchIdx = blockIdx.x;
    if (batchIdx >= batchSize) return;

    // Resolve which bitmask row to use
    const LongType maskRow = (indices != nullptr) ? static_cast<LongType>(indices[batchIdx]) : batchIdx;

    T* batchLogits = logits + batchIdx * vocabSize;
    const uint32_t* batchMask = bitmask + maskRow * bitmaskWordsPerRow;

    const T negInf = static_cast<T>(-1e30f);

    for (LongType wordIdx = threadIdx.x; wordIdx < bitmaskWordsPerRow; wordIdx += blockDim.x) {
        uint32_t maskWord = batchMask[wordIdx];

        // If all bits set, all tokens allowed -- skip
        if (maskWord == 0xFFFFFFFF) continue;

        // If no bits set, all tokens disallowed -- bulk set
        LongType tokenBase = wordIdx * 32;
        if (maskWord == 0) {
            for (int bit = 0; bit < 32 && (tokenBase + bit) < vocabSize; bit++) {
                batchLogits[tokenBase + bit] = negInf;
            }
            continue;
        }

        // Sparse case: check each bit
        for (int bit = 0; bit < 32; bit++) {
            LongType tokenPos = tokenBase + bit;
            if (tokenPos >= vocabSize) break;

            if ((maskWord & (1u << bit)) == 0) {
                // Bit is 0 = disallowed
                batchLogits[tokenPos] = negInf;
            }
        }
    }
}

//////////////////////////////////////////////////////////////////////////////
// Vectorized variant using float4 for coalesced memory access
//////////////////////////////////////////////////////////////////////////////
SD_KERNEL void applyTokenBitmaskFloat4Kernel(
    float* __restrict__ logits,
    const uint32_t* __restrict__ bitmask,
    const int32_t* __restrict__ indices,
    const LongType batchSize,
    const LongType vocabSize,
    const LongType bitmaskWordsPerRow) {

    const LongType batchIdx = blockIdx.x;
    if (batchIdx >= batchSize) return;

    const LongType maskRow = (indices != nullptr) ? static_cast<LongType>(indices[batchIdx]) : batchIdx;

    float* batchLogits = logits + batchIdx * vocabSize;
    const uint32_t* batchMask = bitmask + maskRow * bitmaskWordsPerRow;

    const float negInf = -1e30f;
    const float4 negInf4 = make_float4(negInf, negInf, negInf, negInf);

    for (LongType wordIdx = threadIdx.x; wordIdx < bitmaskWordsPerRow; wordIdx += blockDim.x) {
        uint32_t maskWord = batchMask[wordIdx];

        if (maskWord == 0xFFFFFFFF) continue;

        LongType tokenBase = wordIdx * 32;

        // Write-only fast path when all 32 tokens in this word are disallowed (common in grammar/JSON decoding).
        if (maskWord == 0) {
            if (tokenBase + 31 < vocabSize) {
                float4* ptr = reinterpret_cast<float4*>(batchLogits + tokenBase);
#pragma unroll
                for (int group = 0; group < 8; group++) {
                    ptr[group] = negInf4;
                }
            } else {
                for (int group = 0; group < 8; group++) {
                    LongType groupBase = tokenBase + group * 4;
                    if (groupBase + 3 < vocabSize) {
                        *reinterpret_cast<float4*>(batchLogits + groupBase) = negInf4;
                    } else {
                        for (int bit = group * 4; bit < 32 && (tokenBase + bit) < vocabSize; bit++) {
                            batchLogits[tokenBase + bit] = negInf;
                        }
                        break;
                    }
                }
            }
            continue;
        }

        // Process 4 floats at a time (128 bits = float4)
        for (int group = 0; group < 8; group++) {
            LongType groupBase = tokenBase + group * 4;
            if (groupBase + 3 >= vocabSize) {
                // Handle tail elements individually
                for (int bit = group * 4; bit < 32 && (tokenBase + bit) < vocabSize; bit++) {
                    if ((maskWord & (1u << bit)) == 0) {
                        batchLogits[tokenBase + bit] = negInf;
                    }
                }
                break;
            }

            // Check if any of the 4 bits are cleared
            uint32_t groupBits = (maskWord >> (group * 4)) & 0xF;
            if (groupBits == 0xF) continue;  // All 4 allowed

            float4* ptr = reinterpret_cast<float4*>(batchLogits + groupBase);
            if (groupBits == 0) {
                // All 4 disallowed: write-only store avoids unnecessary DRAM read.
                *ptr = negInf4;
                continue;
            }

            // Load, mask, store
            float4 vals = *ptr;

            if ((groupBits & 1) == 0) vals.x = negInf;
            if ((groupBits & 2) == 0) vals.y = negInf;
            if ((groupBits & 4) == 0) vals.z = negInf;
            if ((groupBits & 8) == 0) vals.w = negInf;

            *ptr = vals;
        }
    }
}

template <typename T>
static void launchApplyTokenBitmask_(dim3 dims, int threads, cudaStream_t stream,
                                     void* logitsBuf, const uint32_t* bitmaskBuf,
                                     const int32_t* indicesPtr,
                                     LongType batchSize, LongType vocabSize,
                                     LongType bitmaskWordsPerRow) {
    if constexpr (std::is_same<T, float>::value) {
        if ((vocabSize & 3) == 0 && (reinterpret_cast<uintptr_t>(logitsBuf) & 15u) == 0) {
            applyTokenBitmaskFloat4Kernel<<<dims.x, threads, dims.z, stream>>>(
                reinterpret_cast<float*>(logitsBuf),
                bitmaskBuf, indicesPtr, batchSize, vocabSize, bitmaskWordsPerRow);
            return;
        }
    }
    applyTokenBitmaskKernel<T><<<dims.x, threads, dims.z, stream>>>(
        reinterpret_cast<T*>(logitsBuf),
        bitmaskBuf, indicesPtr, batchSize, vocabSize, bitmaskWordsPerRow);
}

//////////////////////////////////////////////////////////////////////////////
// Public interface
//////////////////////////////////////////////////////////////////////////////
void applyTokenBitmaskInplace(LaunchContext* context,
                               NDArray* logits,
                               NDArray* bitmask,
                               NDArray* indices) {
    const LongType batchSize = logits->sizeAt(0);
    const LongType vocabSize = logits->sizeAt(1);
    const LongType bitmaskWordsPerRow = (vocabSize + 31) / 32;

    auto stream = context->getCudaStream();
    auto dtype = logits->dataType();

    // Every THROW happens before the bracket opens: nothing is prepared, so nothing is left unregistered.
    if (!DataTypeUtils::isR(dtype)) {
        THROW_EXCEPTION("applyTokenBitmaskInplace: unsupported data type (need floating-point type)");
    }

    const dim3 dims = namedBlockDims("apply_token_bitmask", batchSize, 32, 1024, 32);

    // Each thread handles one uint32 word (32 tokens); the block cap is the named y.
    int threads = static_cast<int>(dims.y);
    if (bitmaskWordsPerRow < threads) {
        threads = ((bitmaskWordsPerRow + 31) / 32) * 32;
        if (threads < 32) threads = 32;
    }

    // logits is read-modify-write (only the masked-out elements are stored), so it is in BOTH lists: the read side uploads
    // a host-written array before the kernel runs. A null `indices` entry is skipped by prepare/register.
    NDArray::prepareSpecialUse({logits}, {logits, bitmask, indices});

    const int32_t* indicesPtr = (indices != nullptr) ?
        reinterpret_cast<const int32_t*>(indices->specialBuffer()) : nullptr;

    BUILD_SINGLE_SELECTOR(dtype, launchApplyTokenBitmask_,
                          (dims, threads, *stream, logits->specialBuffer(),
                           reinterpret_cast<const uint32_t*>(bitmask->specialBuffer()),
                           indicesPtr, batchSize, vocabSize, bitmaskWordsPerRow),
                          SD_FLOAT_TYPES);

    DebugHelper::checkGlobalErrorCode("applyTokenBitmaskInplace failed");
    NDArray::registerSpecialUse({logits}, {logits, bitmask, indices});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
